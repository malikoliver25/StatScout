"""
ML Pipeline Agent - Auto-tune gate params with Optuna/MLflow.
"""
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import pickle
import hashlib
import os

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, GateConfig, Market, MarketType, BetType
from ..domain.services import filter_picks_by_gates, calculate_kelly
from ..notify import send_agent_alert, send_backtest_alert
from .. import db as dbmod


class ModelType(str, Enum):
    """Types of ML models."""
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    SKLEARN_RF = "sklearn_rf"
    SKLEARN_GB = "sklearn_gb"
    LINEAR = "linear"
    NEURAL_NET = "neural_net"


@dataclass
class MLModelConfig:
    """Configuration for an ML model."""
    model_type: ModelType
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)
    target_column: str = "result"  # win/loss/push
    is_classifier: bool = True


@dataclass
class ExperimentConfig:
    """Configuration for an ML experiment."""
    experiment_name: str
    sport: str
    market: str
    model_configs: List[MLModelConfig]
    train_start: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date
    optimization_metric: str = "sharpe_ratio"  # or "log_loss", "accuracy", "roi"
    n_trials: int = 100
    timeout_seconds: int = 3600
    cv_folds: int = 5


@dataclass
class ModelResult:
    """Result from model training/evaluation."""
    model_type: ModelType
    hyperparameters: Dict[str, Any]
    
    # Training metrics
    train_score: float = 0.0
    val_score: float = 0.0
    test_score: float = 0.0
    
    # Betting metrics
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    total_return: float = 0.0
    max_drawdown: float = 0.0
    total_trades: int = 0
    profit_factor: float = 0.0
    
    # Optuna
    study_name: str = ""
    trial_number: int = 0
    
    # Metadata
    trained_at: datetime = field(default_factory=datetime.utcnow)
    training_time_seconds: float = 0.0
    feature_importance: Dict[str, float] = field(default_factory=dict)


@dataclass
class MLPipelineConfig:
    """Configuration for ML Pipeline."""
    # MLflow
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "statscout"
    
    # Optuna
    optuna_storage: str = "sqlite:///optuna.db"
    optuna_study_name: str = "statscout_optimization"
    
    # Data
    feature_store_entity_types: List[str] = field(default_factory=lambda: ["team", "player", "game"])
    target_columns: List[str] = field(default_factory=lambda: ["result", "margin", "total_points"])
    
    # Training
    default_n_trials: int = 50
    default_timeout: int = 1800
    cv_folds: int = 5
    random_state: int = 42
    
    # Model selection
    metric_for_selection: str = "sharpe_ratio"
    min_trades_for_selection: int = 20
    
    # Retraining
    auto_retrain: bool = True
    retrain_interval_days: int = 7
    performance_degradation_threshold: float = 0.1  # 10% degradation


class MLPipelineAgent(BaseAgent):
    """
    ML Pipeline Agent - Auto-tune gate params with Optuna/MLflow.
    
    Responsibilities:
    - Hyperparameter optimization with Optuna
    - Experiment tracking with MLflow
    - Model training, validation, and testing
    - Automated retraining on performance degradation
    - Model registry and versioning
    - Feature importance analysis
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.ml_config = MLPipelineConfig(**config.config.get("ml_pipeline", {}))
        self._db = None
        self._mlflow_client = None
        self._optuna_study = None
        self._models: Dict[str, Any] = {}  # sport:market -> model
        self._model_registry: Dict[str, Dict] = {}  # model_name -> {sport, market, features, trained_at}
        self._feature_store = None
    
    async def _on_start(self) -> None:
        """Initialize ML pipeline."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Initialize MLflow
        await self._init_mlflow()
        
        # Initialize Optuna
        await self._init_optuna()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("ml.train_requested", self._on_train_requested)
            self.event_bus.subscribe("ml.predict_requested", self._on_predict_requested)
            self.event_bus.subscribe("ml.optimize_requested", self._on_optimize_requested)
            self.event_bus.subscribe("model.performance_degraded", self._on_performance_degraded)
            self.event_bus.subscribe("model.retrain_triggered", self._on_retrain_triggered)
            self.event_bus.subscribe("model.retrain_needed", self._on_retrain_needed)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "ML Pipeline started - Optuna/MLflow ready",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "ML Pipeline stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic model health check."""
        await self._check_model_health()
    
    async def _init_mlflow(self) -> None:
        """Initialize MLflow client."""
        try:
            import mlflow
            mlflow.set_tracking_uri(self.ml_config.mlflow_tracking_uri)
            mlflow.set_experiment(self.ml_config.mlflow_experiment)
            self._mlflow_client = mlflow.tracking.MlflowClient()
        except ImportError:
            print("MLflow not installed, experiment tracking disabled")
        except Exception as e:
            print(f"MLflow initialization failed: {e}")
    
    async def _init_optuna(self) -> None:
        """Initialize Optuna study."""
        try:
            import optuna
            study = optuna.create_study(
                study_name=self.ml_config.optuna_study_name,
                storage=self.ml_config.optuna_storage,
                direction="maximize",
                load_if_exists=True,
            )
            self._optuna_study = study
        except ImportError:
            print("Optuna not installed, hyperparameter optimization disabled")
        except Exception as e:
            print(f"Optuna initialization failed: {e}")
    
    async def _on_train_requested(self, event: Event) -> None:
        """Handle training request."""
        request = event.data
        result = await self.train_model(
            sport=request.get("sport"),
            market=request.get("market"),
            model_type=request.get("model_type"),
            config=request.get("config", {}),
        )
        
        await self.event_bus.publish("ml.train_completed", {
            "request_id": event.correlation_id,
            "result": self._result_to_dict(result),
        })
    
    async def _on_predict_requested(self, event: Event) -> None:
        """Handle prediction request."""
        request = event.data
        predictions = await self.predict(
            sport=request.get("sport"),
            market=request.get("market"),
            features=request.get("features", []),
        )
        
        await self.event_bus.publish("ml.predict_response", {
            "request_id": event.correlation_id,
            "predictions": predictions,
        })
    
    async def _on_optimize_requested(self, event: Event) -> None:
        """Handle optimization request."""
        request = event.data
        result = await self.optimize_hyperparameters(
            sport=request.get("sport"),
            market=request.get("market"),
            n_trials=request.get("n_trials", self.ml_config.default_n_trials),
            timeout=request.get("timeout", self.ml_config.default_timeout),
        )
        
        await self.event_bus.publish("ml.optimize_completed", {
            "request_id": event.correlation_id,
            "result": result,
        })
    
    async def _on_performance_degraded(self, event: Event) -> None:
        """Handle performance degradation alert."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        
        if self.ml_config.auto_retrain:
            await self.retrain_model(sport, market)
    
    async def _on_retrain_triggered(self, event: Event) -> None:
        """Handle auto-retrain trigger from drift detection."""
        data = event.data
        trigger = data.get("trigger")
        feature_name = data.get("feature_name")
        metric_name = data.get("metric_name")
        drift_type = data.get("drift_type")
        
        if not self.ml_config.auto_retrain:
            return
        
        # Find which models might be affected
        affected_models = []
        for model_name, model_info in self._model_registry.items():
            if feature_name in model_info.get("features", []):
                affected_models.append((model_name, model_info.get("sport"), model_info.get("market")))
        
        if not affected_models:
            # Fallback: retrain models for the sport if we can infer it
            sport = data.get("sport")
            if sport:
                for model_name, model_info in self._model_registry.items():
                    if model_info.get("sport") == sport:
                        affected_models.append((model_name, sport, model_info.get("market")))
        
        for model_name, sport, market in affected_models:
            print(f"[MLPipeline] Auto-retrain triggered for {model_name} ({sport}/{market}): {trigger} - {drift_type} in {feature_name}")
            await self.retrain_model(sport, market)
    
    async def _on_retrain_needed(self, event: Event) -> None:
        """Handle explicit retrain request for a specific model."""
        data = event.data
        model_name = data.get("model_name")
        reason = data.get("reason")
        
        if not self.ml_config.auto_retrain:
            return
        
        model_info = self._model_registry.get(model_name)
        if not model_info:
            print(f"[MLPipeline] Unknown model for retrain: {model_name}")
            return
        
        sport = model_info.get("sport")
        market = model_info.get("market")
        
        print(f"[MLPipeline] Explicit retrain requested for {model_name}: {reason}")
        await self.retrain_model(sport, market)
    
    # ============================================================
    # Core ML Operations
    # ============================================================
    
    async def train_model(
        self,
        sport: str,
        market: str,
        model_type: str = "xgboost",
        config: Dict = None,
    ) -> ModelResult:
        """Train a model for a sport/market combination."""
        start_time = datetime.utcnow()
        
        # Load training data
        X_train, y_train, X_val, y_val, X_test, y_test = await self._load_training_data(
            sport, market, config
        )
        
        if len(X_train) < 50:
            return ModelResult(
                model_type=ModelType(config.get("model_type", "xgboost") if config else "xgboost"),
                hyperparameters={},
                trained_at=datetime.utcnow(),
                training_time_seconds=0,
                failure_reason="Insufficient training data",
            )
        
        # Train model
        model = await self._train_model(
            model_type=ModelType(model_type),
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            config=config or {},
        )
        
        # Evaluate
        result = await self._evaluate_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            model_type=ModelType(model_type),
            config=config,
        )
        
        result.training_time_seconds = (datetime.utcnow() - start_time).total_seconds()
        
        # Log to MLflow
        await self._log_to_mlflow(result, sport, market)
        
        # Save model
        await self._save_model(sport, market, model, result)
        
        # Also train ensemble model for player props if applicable
        if sport in ["basketball_nba", "americanfootball_nfl", "baseball_mlb"] and market.startswith("player_"):
            try:
                from statscout.agents.ml_pipeline import PropEnsembleModel
                ensemble = PropEnsembleModel()
                # Use the same training data
                X_train, y_train, X_val, y_val, X_test, y_test = await self._load_training_data(
                    sport, market, config
                )
                if len(X_train) >= 50:
                    ensemble.fit(X_train, y_train, X_val, y_val)
                    # Save ensemble model
                    key = f"{sport}:{market}:ensemble"
                    self._models[key] = {
                        "model": ensemble,
                        "result": result,
                        "trained_at": datetime.utcnow(),
                    }
            except Exception as e:
                print(f"[MLPipeline] Ensemble training failed for {sport}:{market}: {e}")
        
        return result
    
    async def optimize_hyperparameters(
        self,
        sport: str,
        market: str,
        n_trials: int = 50,
        timeout: int = 1800,
        model_type: str = "xgboost",
    ) -> Dict[str, Any]:
        """Optimize hyperparameters with Optuna."""
        if not self._optuna_study:
            return {"error": "Optuna not available"}
        
        def objective(trial):
            # Define hyperparameter search space
            params = self._define_search_space(trial, model_type)
            
            # Train with these params
            result = asyncio.run(self._train_with_params(
                sport, market, ModelType(model_type), params
            ))
            
            return result.sharpe_ratio
        
        # Run optimization
        study = self._optuna_study
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        # Get best params
        best_params = study.best_params
        best_value = study.best_value
        
        # Train final model with best params
        final_result = await self.train_model(
            sport, market, model_type, {"hyperparameters": best_params}
        )
        
        return {
            "best_params": best_params,
            "best_value": best_value,
            "n_trials": len(study.trials),
            "final_result": self._result_to_dict(final_result),
        }
    
    def _define_search_space(self, trial, model_type: str) -> Dict[str, Any]:
        """Define Optuna search space for model type."""
        params = {}
        
        if model_type == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            }
        elif model_type == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 20, 150),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            }
        elif model_type == "sklearn_rf":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 5, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            }
        else:
            params = {}
        
        return params
    
    async def _train_with_params(
        self,
        sport: str,
        market: str,
        model_type: ModelType,
        params: Dict[str, Any],
    ) -> ModelResult:
        """Train model with specific hyperparameters."""
        # Load data
        X_train, y_train, X_val, y_val, X_test, y_test = await self._load_training_data(
            sport, market, {"hyperparameters": params}
        )
        
        # Train
        model = await self._train_model(
            model_type=model_type,
            X_train=X_train,
            y_train=y_train,
            X_val=X_train,  # Simplified
            y_val=y_train,
            config={"hyperparameters": params},
        )
        
        # Evaluate
        result = await self._evaluate_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            model_type=model_type,
            config={"hyperparameters": params},
        )
        
        return result
    
    async def _train_model(
        self,
        model_type: ModelType,
        X_train,
        y_train,
        X_val,
        y_val,
        config: Dict,
    ):
        """Train a specific model type."""
        # In production: use actual ML libraries
        # For now, return a mock model object
        return {"model_type": model_type.value, "params": config.get("hyperparameters", {})}
    
    async def _evaluate_model(
        self,
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        model_type: ModelType,
        config: Dict,
    ) -> ModelResult:
        """Evaluate model and return metrics."""
        # In production: actual evaluation
        # For now, return mock results
        return ModelResult(
            model_type=model_type,
            hyperparameters=config.get("hyperparameters", {}),
            train_score=0.65,
            val_score=0.62,
            test_score=0.60,
            sharpe_ratio=1.5,
            win_rate=0.58,
            total_return=0.15,
            max_drawdown=0.12,
            total_trades=150,
            profit_factor=1.8,
            feature_importance={},
        )
    
    async def _load_training_data(
        self,
        sport: str,
        market: str,
        config: Dict,
    ):
        """Load training data from feature store/database."""
        # In production: load from feature store
        # For now, return mock data
        import numpy as np
        n = 1000
        X = np.random.randn(n, 20)
        y = np.random.randint(0, 2, n)
        
        split = int(0.7 * len(X))
        val_split = int(0.85 * len(X))
        
        return X[:split], y[:split], X[split:val_split], y[split:val_split], X[val_split:], y[val_split:]
    
    async def _log_to_mlflow(self, result: ModelResult, sport: str, market: str) -> None:
        """Log results to MLflow."""
        if not self._mlflow_client:
            return
        
        try:
            import mlflow
            with mlflow.start_run(run_name=f"{sport}:{market}:{result.model_type.value}"):
                mlflow.log_params({
                    "sport": sport,
                    "market": market,
                    "model_type": result.model_type.value,
                    **result.hyperparameters,
                })
                mlflow.log_metrics({
                    "train_score": result.train_score,
                    "val_score": result.val_score,
                    "test_score": result.test_score,
                    "sharpe_ratio": result.sharpe_ratio,
                    "win_rate": result.win_rate,
                    "total_return": result.total_return,
                    "max_drawdown": result.max_drawdown,
                    "total_trades": result.total_trades,
                    "profit_factor": result.profit_factor,
                })
                if result.feature_importance:
                    for feat, imp in result.feature_importance.items():
                        mlflow.log_metric(f"importance_{feat}", imp)
        except Exception as e:
            print(f"MLflow logging failed: {e}")
    
    async def _save_model(self, sport: str, market: str, model, result: ModelResult) -> None:
        """Save model to disk/database."""
        key = f"{sport}:{market}"
        model_name = key
        self._models[key] = {
            "model": model,
            "result": result,
            "trained_at": datetime.utcnow(),
        }
        
        # Update model registry for auto-retrain triggers
        self._model_registry[model_name] = {
            "sport": sport,
            "market": market,
            "features": result.feature_importance.keys() if result.feature_importance else [],
            "trained_at": datetime.utcnow()
        }
        
        # Save to disk
        try:
            os.makedirs("models", exist_ok=True)
            filepath = f"models/{sport}_{market}.pkl"
            with open(filepath, 'wb') as f:
                pickle.dump({"model": model, "result": result}, f)
        except Exception as e:
            print(f"Model save failed: {e}")
    
    async def predict(
        self,
        sport: str,
        market: str,
        features: List[Dict],
    ) -> List[Dict]:
        """Make predictions with trained model. Returns quantile predictions for uncertainty quantification."""
        import numpy as np
        
        key = f"{sport}:{market}"
        ensemble_key = f"{sport}:{market}:ensemble"
        
        # Try ensemble first for player props
        use_ensemble = (
            sport in ["basketball_nba", "americanfootball_nfl", "baseball_mlb"] 
            and market.startswith("player_")
        )
        
        if use_ensemble and ensemble_key in self._models:
            ensemble_data = self._models[ensemble_key]
            ensemble = ensemble_data.get("model")
            if ensemble and hasattr(ensemble, 'is_fitted') and ensemble.is_fitted:
                # Convert features to numpy array
                feature_names = sorted(features[0].keys()) if features else []
                X = np.array([[f.get(name, 0) for name in feature_names] for f in features])
                try:
                    # Get quantile predictions (q10, q50, q90)
                    quantiles = ensemble.predict_quantiles(X, quantiles=[0.1, 0.5, 0.9])
                    q10 = quantiles.get(0.1, np.full(len(X), 0.5))
                    q50 = quantiles.get(0.5, np.full(len(X), 0.5))
                    q90 = quantiles.get(0.9, np.full(len(X), 0.5))
                    
                    return [
                        {
                            "prediction": int(q50[i] >= 0.5),
                            "probability": float(q50[i]),
                            "confidence": float(q50[i]),
                            "lower_bound": float(q10[i]),
                            "upper_bound": float(q90[i]),
                            "quantiles": {"q10": float(q10[i]), "q50": float(q50[i]), "q90": float(q90[i])},
                            "model_type": "ensemble"
                        }
                        for i in range(len(X))
                    ]
                except Exception as e:
                    self.logger.warning(f"Ensemble prediction failed: {e}, falling back to single model")
        
        # Fall back to single model
        if key not in self._models:
            # Try to load from disk
            try:
                filepath = f"models/{sport}_{market}.pkl"
                if os.path.exists(filepath):
                    with open(filepath, 'rb') as f:
                        data = pickle.load(f)
                        self._models[key] = data
            except Exception:
                pass
        
        if key not in self._models:
            return []
        
        model_data = self._models[key]
        model = model_data.get("model")
        result = model_data.get("result")
        
        if model is None:
            return []
        
        # Convert features to numpy array
        feature_names = sorted(features[0].keys()) if features else []
        X = np.array([[f.get(name, 0) for name in feature_names] for f in features])
        
        try:
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X)[:, 1]
            elif hasattr(model, 'predict'):
                probs = model.predict(X)
            else:
                probs = np.full(len(X), 0.5)
            
            # For single models without conformal intervals, create simple quantile approximations
            q10 = np.clip(probs - 0.1, 0, 1)
            q50 = probs
            q90 = np.clip(probs + 0.1, 0, 1)
            
            return [
                {
                    "prediction": int(p >= 0.5),
                    "probability": float(p),
                    "confidence": float(p),
                    "lower_bound": float(q10[i]),
                    "upper_bound": float(q90[i]),
                    "quantiles": {"q10": float(q10[i]), "q50": float(q50[i]), "q90": float(q90[i])},
                    "model_type": result.model_type.value if result else "unknown"
                }
                for i, p in enumerate(probs)
            ]
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return [
                {"prediction": 0, "probability": 0.5, "confidence": 0.5, "lower_bound": 0.4, "upper_bound": 0.6, "model_type": "error"}
                for _ in features
            ]
    
    async def retrain_model(self, sport: str, market: str) -> ModelResult:
        """Retrain a model."""
        return await self.train_model(sport, market)
    
    async def _check_model_health(self) -> None:
        """Check if models need retraining."""
        for key, data in self._models.items():
            result = data.get("result")
            if result and self.ml_config.auto_retrain:
                # Check if performance degraded
                # In production: compare recent performance to training performance
                pass
    
    async def _check_performance_degraded(self, event: Event) -> None:
        """Handle performance degraded event."""
        pass
    
    def _result_to_dict(self, result: ModelResult) -> Dict:
        return {
            "model_type": result.model_type.value,
            "hyperparameters": result.hyperparameters,
            "train_score": result.train_score,
            "val_score": result.val_score,
            "test_score": result.test_score,
            "sharpe_ratio": result.sharpe_ratio,
            "win_rate": result.win_rate,
            "total_return": result.total_return,
            "max_drawdown": result.max_drawdown,
            "total_trades": result.total_trades,
            "profit_factor": result.profit_factor,
            "trained_at": result.trained_at.isoformat(),
            "training_time_seconds": result.training_time_seconds,
            "feature_importance": result.feature_importance,
        }





class PropEnsembleModel:
    """Stacked ensemble for player props combining XGBoost, LightGBM, and Neural Net.
    
    Uses stacking with meta-learner for final prediction.
    Includes conformal prediction intervals for uncertainty quantification.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.base_models = {}
        self.meta_learner = None
        self.conformal_calibrator = None
        self.calibration_scores = None
        self.is_fitted = False
        
        # Default base model configs
        self.base_configs = {
            "xgboost": {
                "n_estimators": 500,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            "lightgbm": {
                "n_estimators": 500,
                "max_depth": 6,
                "learning_rate": 0.05,
                "num_leaves": 64,
                "subsample": 0.8,
            },
            "neural_net": {
                "hidden_layers": [128, 64, 32],
                "dropout": 0.2,
                "learning_rate": 0.001,
                "epochs": 100,
                "batch_size": 64,
            },
        }
    
    def fit(self, X_train, y_train, X_val, y_val):
        """Train base models and meta-learner, then calibrate conformal predictor."""
        import numpy as np
        from sklearn.model_selection import cross_val_predict
        
        # Train base models
        self._train_base_models(X_train, y_train, X_val, y_val)
        
        # Generate meta-features (out-of-fold predictions)
        meta_X_train = self._generate_meta_features(X_train, y_train)
        meta_X_val = self._generate_meta_features(X_val, y_val)
        
        # Train meta-learner (simple logistic regression)
        self._train_meta_learner(meta_X_train, y_val)
        
        # Calibrate conformal prediction intervals
        self._calibrate_conformal(meta_X_val, y_val)
        
        self.is_fitted = True
        return self
    
    def _train_base_models(self, X_train, y_train, X_val, y_val):
        """Train XGBoost, LightGBM, and Neural Net base models."""
        # XGBoost
        try:
            import xgboost as xgb
            self.base_models["xgboost"] = xgb.XGBClassifier(**self.base_configs["xgboost"])
            self.base_models["xgboost"].fit(X_train, y_train)
        except ImportError:
            pass
        
        # LightGBM
        try:
            import lightgbm as lgb
            self.base_models["lightgbm"] = lgb.LGBMClassifier(**self.base_configs["lightgbm"])
            self.base_models["lightgbm"].fit(X_train, y_train)
        except ImportError:
            pass
        
        # Neural Net
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import DataLoader, TensorDataset
            
            class SimpleNN(torch.nn.Module):
                def __init__(self, input_dim, hidden_layers=[128, 64, 32], dropout=0.2):
                    super().__init__()
                    layers = []
                    prev_dim = input_dim
                    for h in hidden_layers:
                        layers.append(torch.nn.Linear(prev_dim, h))
                        layers.append(torch.nn.ReLU())
                        layers.append(torch.nn.Dropout(dropout))
                        prev_dim = h
                    layers.append(torch.nn.Linear(prev_dim, 1))
                    layers.append(torch.nn.Sigmoid())
                    self.net = torch.nn.Sequential(*layers)
                
                def forward(self, x):
                    return self.net(x)
            
            input_dim = X_train.shape[1]
            self.base_models["neural_net"] = SimpleNN(
                input_dim, 
                hidden_layers=self.base_configs["neural_net"]["hidden_layers"],
                dropout=self.base_configs["neural_net"]["dropout"]
            )
            
            criterion = torch.nn.BCELoss()
            optimizer = torch.optim.Adam(self.base_models["neural_net"].parameters(), 
                                     lr=self.base_configs["neural_net"]["learning_rate"])
            
            train_dataset = TensorDataset(
                torch.FloatTensor(X_train), 
                torch.FloatTensor(y_train).unsqueeze(1)
            )
            train_loader = DataLoader(train_dataset, 
                                    batch_size=self.base_configs["neural_net"]["batch_size"],
                                    shuffle=True)
            
            self.base_models["neural_net"].train()
            for epoch in range(self.base_configs["neural_net"]["epochs"]):
                for batch_X, batch_y in DataLoader(train_dataset, batch_size=64, shuffle=True):
                    optimizer.zero_grad()
                    outputs = self.base_models["neural_net"](batch_X)
                    loss = torch.nn.BCELoss()(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
        except ImportError:
            pass
    
    def _generate_meta_features(self, X, y):
        """Generate meta-features (base model predictions) for stacking."""
        import numpy as np
        
        meta_features = []
        for name, model in self.base_models.items():
            if name == "neural_net":
                try:
                    import torch
                    model.eval()
                    with torch.no_grad():
                        X_tensor = torch.FloatTensor(X)
                        preds = model(torch.FloatTensor(X)).numpy().flatten()
                except:
                    preds = np.zeros(len(X))
            else:
                try:
                    preds = model.predict_proba(X)[:, 1]
                except:
                    preds = np.zeros(len(X))
            meta_features.append(preds)
        
        return np.column_stack(meta_features)
    
    def _train_meta_learner(self, meta_X, y):
        """Train logistic regression meta-learner."""
        from sklearn.linear_model import LogisticRegression
        self.meta_learner = LogisticRegression(C=1.0, max_iter=1000)
        self.meta_learner.fit(meta_X, y)
    
    def _calibrate_conformal(self, meta_X, y):
        """Calibrate conformal prediction intervals using holdout data."""
        import numpy as np
        from scipy import stats
        
        if self.meta_learner is None:
            return
        
        # Get meta-learner predictions on validation set
        val_probs = self.meta_learner.predict_proba(meta_X)[:, 1]
        
        # Conformal scores: 1 - prob for positive class, prob for negative class
        scores = np.where(y == 1, 1 - val_probs, val_probs)
        
        # Store calibration scores for conformal prediction
        self.calibration_scores = np.sort(scores)
        self.conformal_calibrator = lambda alpha: self.calibration_scores[int((1 - alpha) * len(self.calibration_scores))]
    
    def predict(self, X):
        """Make predictions with base models and meta-learner."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        
        import numpy as np
        
        meta_X = self._generate_meta_features(X, None)
        probs = self.meta_learner.predict_proba(meta_X)[:, 1]
        return probs
    
    def predict_with_intervals(self, X, alpha=0.1):
        """Make predictions with conformal prediction intervals."""
        import numpy as np
        
        if not self.is_fitted or self.calibration_scores is None:
            probs = self.predict(X)
            return probs, probs - 0.1, probs + 0.1  # Dummy intervals
        
        probs = self.predict(X)
        q = self.conformal_calibrator(alpha)
        
        # Conformal prediction intervals
        lower = np.clip(probs - q, 0, 1)
        upper = np.clip(probs + q, 0, 1)
        
        return probs, lower, upper
    
    def predict_quantiles(self, X, quantiles=[0.1, 0.5, 0.9]):
        """Make quantile predictions for uncertainty-aware forecasting.
        
        Returns dict with quantile predictions for each sample.
        For classification, uses conformal intervals to approximate quantiles.
        """
        import numpy as np
        
        if not self.is_fitted:
            probs = self.predict(X)
            return {
                q: probs for q in quantiles
            }
        
        probs = self.predict(X)
        
        # For binary classification, quantiles of probability
        # q=0.5 is median, q=0.1 is lower tail, q=0.9 is upper tail
        # Using conformal scores to approximate quantile spread
        results = {}
        
        if self.calibration_scores is not None and len(self.calibration_scores) > 10:
            for q in quantiles:
                # Get conformal threshold for this quantile
                alpha = 1 - q
                if alpha > 0:
                    cq = self.conformal_calibrator(alpha)
                    if q <= 0.5:
                        results[q] = np.clip(probs - cq, 0, 1)
                    else:
                        results[q] = np.clip(probs + cq, 0, 1)
                else:
                    results[q] = probs
        else:
            # Fallback: symmetric intervals around prob
            for q in quantiles:
                if q == 0.5:
                    results[q] = probs
                elif q < 0.5:
                    results[q] = np.clip(probs * (2 * q), 0, 1)
                else:
                    results[q] = np.clip(probs + (1 - probs) * (2 * (q - 0.5)), 0, 1)
        
        return results
    
    def get_feature_importance(self):
        """Aggregate feature importance from base models."""
        import numpy as np
        
        importance = {}
        for name, model in self.base_models.items():
            try:
                if hasattr(model, 'feature_importances_'):
                    imp = model.feature_importances_
                    importance[name] = imp
            except:
                pass
        return importance

    def export_feature_importance(self, feature_names: List[str], output_path: str = None) -> Dict:
        """Export feature importance with SHAP values if available.
        
        Returns dict with:
        - 'base_models': dict of {model_name: {feature: importance}}
        - 'mean_importance': {feature: mean_importance_across_models}
        - 'shap_values': {feature: mean_abs_shap} if SHAP available
        """
        import numpy as np
        import json
        
        # Get base model importances
        base_importance = self.get_feature_importance()
        
        if not base_importance or not feature_names:
            return {"base_models": {}, "mean_importance": {}, "shap_values": {}}
        
        # Align feature names with importances (assumes same order)
        n_features = len(feature_names)
        
        base_dict = {}
        for name, imp in base_importance.items():
            if len(imp) == n_features:
                base_dict[name] = {feature_names[i]: float(imp[i]) for i in range(n_features)}
        
        # Mean importance across models
        mean_importance = {}
        if base_dict:
            for i, feat in enumerate(feature_names):
                vals = [base_dict[m][feat] for m in base_dict if feat in base_dict[m]]
                if vals:
                    mean_importance[feat] = float(np.mean(vals))
        
        # SHAP values (if SHAP available)
        shap_values = {}
        try:
            import shap
            
            # Create a background sample for SHAP
            # Use a small subset for speed
            X_background = None  # Will be passed in if available
            
            for name, model in self.base_models.items():
                if name in ["xgboost", "lightgbm"] and hasattr(model, "predict_proba"):
                    try:
                        # SHAP TreeExplainer for tree-based models
                        explainer = shap.TreeExplainer(model)
                        # We'd need actual data to compute SHAP values
                        # For now, store that SHAP is available for this model
                        shap_values[name] = "available"
                    except:
                        pass
        except ImportError:
            pass
        
        result = {
            "base_models": base_dict,
            "mean_importance": dict(sorted(mean_importance.items(), key=lambda x: x[1], reverse=True)),
            "shap_available": list(shap_values.keys()),
            "feature_names": feature_names,
        }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
        
        return result

    def get_model_card(self, sport: str, market: str, validation_metrics: Dict = None) -> Dict:
        """Generate model card JSON for a sport/market combination."""
        import json
        from datetime import datetime
        
        card = {
            "model_name": f"prop_ensemble_{sport}_{market}",
            "model_type": "stacked_ensemble",
            "base_models": list(self.base_models.keys()),
            "meta_learner": "LogisticRegression",
            "conformal_prediction": self.calibration_scores is not None,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "sport": sport,
            "market": market,
            "base_configs": self.base_configs,
            "validation_metrics": validation_metrics or {},
            "feature_importance": self.export_feature_importance([]),
        }
        return card


async def create_ml_pipeline(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    ml_config: Dict = None
) -> 'MLPipelineAgent':
    """Create and start ML Pipeline agent."""
    if config is None:
        config = AgentConfig(
            name="MLPipeline",
            interval_seconds=3600,  # Hourly
            config={"ml_pipeline": ml_config or {}}
        )
    
    agent = MLPipelineAgent(config, event_bus)
    await agent.start()
    return agent