"""
ML Pipeline Agent - Auto-tune gate params with Optuna/MLflow.
"""
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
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
        
        send_agent_alert(
            self.config.name, "started",
            "ML Pipeline started - Optuna/MLflow ready",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "ML Pipeline stopped",
            priority=2
        )
    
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
        """Make predictions with trained model."""
        key = f"{sport}:{market}"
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
        
        # In production: actual prediction
        # For now, return mock predictions
        return [
            {"prediction": 1, "probability": 0.65, "confidence": 0.7}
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