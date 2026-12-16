"""
Ensemble Stacking Agent
=======================

Model stacking for sports betting predictions.
Combines multiple base models with a meta-learner for improved predictions.

Based on model stacking literature (Wolpert 1992, Breiman 1996, Kaggle competitions).

Key features:
- Multiple base models (XGBoost, LightGBM, CatBoost, Neural Nets, Linear)
- Meta-learner: Ridge, XGBoost, or Neural Net
- Cross-validation for out-of-fold predictions
- Sport/market-specific stacking
- Regime-aware: different ensembles per regime
- Online updates for meta-learner
"""

from __future__ import annotations

import asyncio
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Base Model Wrappers
# ============================================================

class BaseModel:
    """Base class for all models in the ensemble."""
    
    def __init__(self, name: str, model_type: str):
        self.name = name
        self.model_type = model_type
        self.is_trained = False
        self.feature_importance = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        raise NotImplementedError
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> 'BaseModel':
        with open(path, 'rb') as f:
            return pickle.load(f)


class LinearModel(BaseModel):
    """Ridge/Logistic Regression baseline."""
    
    def __init__(self, name: str = "linear", task: str = "regression", alpha: float = 1.0):
        super().__init__(name, "linear")
        self.task = task
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        from sklearn.linear_model import Ridge, LogisticRegression
        if self.task == "regression":
            self.model = Ridge(alpha=self.alpha)
        else:
            self.model = LogisticRegression(C=1/self.alpha, max_iter=1000)
        self.model.fit(X, y)
        self.is_trained = True
        self.coef_ = self.model.coef_
        self.intercept_ = self.model.intercept_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        return np.column_stack([1 - self.predict(X), self.predict(X)])


class TreeModel(BaseModel):
    """XGBoost/LightGBM/CatBoost wrapper."""
    
    def __init__(self, name: str, library: str = "xgboost", params: Dict = None):
        super().__init__(name, f"tree_{library}")
        self.library = library
        self.params = params or {}
        self.model = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        if self.library == "xgboost":
            import xgboost as xgb
            dtrain = xgb.DMatrix(X, label=y)
            self.model = xgb.train(self.params, dtrain, **kwargs)
        elif self.library == "lightgbm":
            import lightgbm as lgb
            self.model = lgb.LGBMModel(**self.params)
            self.model.fit(X, y, **kwargs)
        elif self.library == "catboost":
            from catboost import CatBoostRegressor, CatBoostClassifier
            if len(np.unique(y)) == 2:
                self.model = CatBoostClassifier(**self.params)
            else:
                self.model = CatBoostRegressor(**self.params)
            self.model.fit(X, y, **kwargs)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.library == "xgboost":
            import xgboost as xgb
            dtest = xgb.DMatrix(X)
            return self.model.predict(dtest)
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        preds = self.predict(X)
        return np.column_stack([1 - preds, preds])


class NeuralNetModel(BaseModel):
    """Simple MLP for stacking."""
    
    def __init__(self, name: str = "nn", hidden_dims: List[int] = None, 
                 task: str = "regression", lr: float = 1e-3):
        super().__init__(name, "neural_net")
        self.hidden_dims = hidden_dims or [128, 64]
        self.task = task
        self.lr = lr
        self.weights = []
    
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, batch_size: int = 32, **kwargs):
        # Simplified - use PyTorch/TensorFlow in production
        from sklearn.neural_network import MLPRegressor, MLPClassifier
        if self.task == "regression":
            self.model = MLPRegressor(hidden_layer_sizes=tuple(self.hidden_dims), 
                                       max_iter=epochs, learning_rate_init=self.lr)
        else:
            self.model = MLPClassifier(hidden_layer_sizes=tuple(self.hidden_dims),
                                        max_iter=epochs, learning_rate_init=self.lr)
        self.model.fit(X, y)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        preds = self.predict(X)
        return np.column_stack([1 - preds, preds])


# ============================================================
# Meta-Learner
# ============================================================

class MetaLearner:
    """Meta-learner that combines base model predictions."""
    
    def __init__(self, learner_type: str = "ridge", task: str = "regression"):
        self.learner_type = learner_type
        self.task = task
        self.model = None
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray, group: np.ndarray = None):
        """X: (n_samples, n_base_models) - base model predictions
        
        Args:
            X: Base model predictions (n_samples, n_base_models)
            y: True labels
            group: Group sizes for ranking (required for LightGBM Ranker)
        """
        if self.learner_type == "ridge":
            from sklearn.linear_model import Ridge, LogisticRegression
            if self.task == "regression":
                self.model = Ridge(alpha=1.0)
            else:
                self.model = LogisticRegression(C=1.0, max_iter=1000)
        elif self.learner_type == "xgboost":
            import xgboost as xgb
            if self.task == "regression":
                self.model = xgb.XGBRegressor(n_estimators=100, max_depth=3)
            else:
                self.model = xgb.XGBClassifier(n_estimators=100, max_depth=3)
        elif self.learner_type == "nn":
            from sklearn.neural_network import MLPRegressor, MLPClassifier
            if self.task == "regression":
                self.model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200)
            else:
                self.model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200)
        elif self.learner_type == "lightgbm_ranker":
            import lightgbm as lgb
            if self.task == "regression":
                self.model = lgb.LGBMRanker(
                    objective="lambdarank",
                    metric="ndcg",
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    min_child_samples=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    verbosity=-1
                )
            else:
                self.model = lgb.LGBMRanker(
                    objective="lambdarank",
                    metric="ndcg",
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    min_child_samples=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    verbosity=-1
                )
        
        # Fit with group info for ranking
        if self.learner_type == "lightgbm_ranker" and group is not None:
            self.model.fit(X, y, group=group)
        else:
            self.model.fit(X, y)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        preds = self.predict(X)
        return np.column_stack([1 - preds, preds])


# ============================================================
# Ensemble Stacking Agent
# ============================================================

@dataclass
class EnsembleConfig:
    """Configuration for a sport/market/regime ensemble."""
    sport: str
    market: str
    regime: str
    base_models: List[str]  # Model names
    meta_learner: str  # "ridge", "xgboost", "nn"
    n_folds: int = 5
    task: str = "regression"
    target_metric: str = "rmse"


class EnsembleStackingAgent(Agent):
    """
    Model stacking ensemble for sports betting predictions.
    
    Features:
    - Multiple base models (Linear, XGBoost, LightGBM, CatBoost, NN)
    - Cross-validation for out-of-fold predictions
    - Meta-learner combines base predictions
    - Per sport/market/regime ensembles
    - Online meta-learner updates
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("ensemble_stacking", event_bus, config)
        
        self.config = config or {}
        self.n_folds = config.get("n_folds", 5)
        
        # Base model library
        self.base_model_classes = {
            "linear": lambda: LinearModel("linear"),
            "ridge": lambda: LinearModel("ridge"),
            "xgboost": lambda: TreeModel("xgboost", "xgboost", 
                                         {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05}),
            "lightgbm": lambda: TreeModel("lightgbm", "lightgbm",
                                          {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05}),
            "catboost": lambda: TreeModel("catboost", "catboost",
                                          {"iterations": 200, "depth": 6, "learning_rate": 0.05}),
            "nn": lambda: NeuralNetModel("nn", [128, 64]),
            "lightgbm_ranker": lambda: TreeModel("lightgbm_ranker", "lightgbm",
                                                 {"objective": "lambdarank", "metric": "ndcg",
                                                  "n_estimators": 200, "max_depth": 4,
                                                   "learning_rate": 0.05, "min_child_samples": 10}),
        }
        
        # Ensemble configurations per sport/market/regime
        self.ensemble_configs: Dict[str, EnsembleConfig] = {}
        self._build_default_configs()
        
        # Trained ensembles
        self.ensembles: Dict[str, Dict] = {}  # key -> {base_models, meta_learner, cv_scores}
        
        # Training data buffers
        self.training_data: Dict[str, Dict] = defaultdict(lambda: {"X": [], "y": []})
        
        # Metrics
        self.metrics = {
            "ensembles_trained": 0,
            "predictions_made": 0,
            "cv_scores": {},
        }
    
    def _build_default_configs(self):
        """Build default ensemble configs for all sport/market/regime combinations."""
        sports = ["soccer", "basketball", "football", "hockey", "baseball"]
        markets = ["h2h", "spread", "total", "props"]
        regimes = ["normal", "high_vol", "low_vol", "trending", "mean_reverting", "crisis"]
        
        for sport in sports:
            for market in markets:
                for regime in regimes:
                    key = f"{sport}:{market}:{regime}"
                    # Different model mixes per regime
                    if regime in ["crisis", "high_vol"]:
                        base_models = ["linear", "ridge", "xgboost"]  # Simpler models
                        meta_learner = "ridge"
                    elif regime in ["low_vol", "mean_reverting"]:
                        base_models = ["xgboost", "lightgbm", "catboost", "nn"]
                        meta_learner = "xgboost"
                    elif regime in ["trending"]:
                        base_models = ["xgboost", "lightgbm", "catboost", "nn"]
                        meta_learner = "lightgbm_ranker"  # Use ranker for trending
                    else:
                        base_models = ["linear", "xgboost", "lightgbm", "nn"]
                        meta_learner = "xgboost"
                    
                    self.ensemble_configs[key] = EnsembleConfig(
                        sport=sport,
                        market=market,
                        regime=regime,
                        base_models=base_models,
                        meta_learner=meta_learner,
                        task="classification" if market == "h2h" else "regression",
                    )
    
    async def start(self) -> None:
        await super().start()
        
        # Load trained ensembles
        for key in self.ensemble_configs:
            try:
                with open(f"models/ensemble_{key}.pkl", "rb") as f:
                    self.ensembles[key] = pickle.load(f)
                self.logger.info(f"Loaded ensemble for {key}")
            except FileNotFoundError:
                pass
        
        # Subscribe to events
        self.event_bus.subscribe("model.training_data", self._on_training_data)
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("ensemble.train_request", self._on_train_request)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        self.logger.info("Ensemble Stacking Agent started")
    
    async def walk_forward_retrain(self, key: str, min_train_days: int = 30, min_test_days: int = 10):
        """Walk-forward retraining for ensemble.
        
        Similar to calibrate.walk_forward_cert but for ensemble models.
        Uses time-based splitting to avoid look-ahead bias.
        """
        if key not in self.ensemble_configs:
            return {"error": f"Unknown ensemble key: {key}"}
        
        config = self.ensemble_configs[key]
        data = self.training_data[key]
        
        if len(data["X"]) < min_train_days + min_test_days:
            return {"error": f"Insufficient data: {len(data['X'])} samples"}
        
        X = np.array(data["X"])
        y = np.array(data["y"])
        timestamps = np.array(data.get("timestamps", np.arange(len(X))))
        
        # Sort by timestamp
        sort_idx = np.argsort(timestamps)
        X = X[sort_idx]
        y = y[sort_idx]
        timestamps = timestamps[sort_idx]
        
        # Walk-forward splits
        n_splits = 5
        split_size = len(X) // n_splits
        results = []
        
        for i in range(n_splits - 1):
            train_end = (i + 1) * split_size
            test_start = train_end
            test_end = (i + 2) * split_size
            
            X_train, y_train = X[:train_end], y[:train_end]
            X_test, y_test = X[test_start:test_end], y[test_start:test_end]
            
            if len(X_train) < 20 or len(X_test) < 5:
                continue
            
            # Train base models
            base_models = []
            for model_name in config.base_models:
                if model_name in self.base_model_classes:
                    base_models.append(self.base_model_classes[model_name]())
            
            if not base_models:
                continue
            
            # Train on train set
            for model in base_models:
                model.fit(X_train, y_train)
            
            # Get base predictions
            base_preds = np.column_stack([m.predict_proba(X_test)[:, 1] if config.task == "classification" else m.predict(X_test) for m in base_models])
            
            # Train meta-learner on train OOF
            oof_preds = np.zeros((len(X_train), len(config.base_models)))
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=config.n_folds, shuffle=True, random_state=42)
            
            oof_train = np.zeros((len(X_train), len(config.base_models)))
            for fold, (tr_idx, val_idx) in enumerate(KFold(n_splits=config.n_folds, shuffle=True, random_state=42).split(X_train)):
                X_tr, X_val = X_train[tr_idx], X_train[val_idx]
                y_tr, y_val = y[tr_idx], y[val_idx]
                for i, model in enumerate(base_models):
                    model.fit(X_tr, y_tr)
                    oof_train[val_idx, i] = model.predict_proba(X_val)[:, 1] if config.task == "classification" else model.predict(X_val)
            
            meta_learner = MetaLearner(config.meta_learner, config.task)
            meta_learner.fit(oof_train, y[train_idx])
            
            # Predict on test
            base_preds_test = np.column_stack([m.predict_proba(X_test)[:, 1] if config.task == "classification" else m.predict(X_test) for m in base_models])
            meta_pred = meta_learner.predict(base_preds_test)
            
            # Evaluate
            if config.task == "classification":
                from sklearn.metrics import log_loss, roc_auc_score
                score = -log_loss(y[test_start:test_end], meta_pred)
                auc = roc_auc_score(y[test_start:test_end], meta_pred)
            else:
                from sklearn.metrics import mean_squared_error
                score = -np.sqrt(mean_squared_error(y[test_start:test_end], meta_pred))
            
            results.append({
                "fold": i,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "score": score,
                "train_end": timestamps[train_end-1] if timestamps is not None else train_end,
                "test_start": timestamps[test_start] if timestamps is not None else test_start,
            })
        
        # Final retrain on all data
        # ... (re-train final ensemble on all data)
        
        return {
            "key": key,
            "n_folds": len(results),
            "scores": [r["score"] for r in results],
            "avg_score": np.mean([r["score"] for r in results]) if results else None,
            "results": results,
        }

    async def stop(self, timeout: float = 30.0) -> None:
        # Save ensembles
        for key, ensemble in self.ensembles.items():
            with open(f"models/ensemble_{key}.pkl", "wb") as f:
                pickle.dump(ensemble, f)
        
        await super().stop(timeout)
        self.logger.info("Ensemble Stacking Agent stopped")
    
    async def _on_training_data(self, event: Event) -> None:
        """Receive training data for a sport/market/regime."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        features = data.get("features")
        targets = data.get("targets")
        
        if not all([sport, market, features, targets]):
            return
        
        key = f"{sport}:{market}:{regime}"
        self.training_data[key]["X"].extend(features)
        self.training_data[key]["y"].extend(targets)
        
        # Auto-train when enough data
        if len(self.training_data[key]["X"]) >= 1000:
            await self._train_ensemble(key)
    
    async def _train_ensemble(self, key: str):
        """Train ensemble with cross-validation."""
        if key not in self.ensemble_configs:
            return
        
        config = self.ensemble_configs[key]
        data = self.training_data[key]
        
        if len(data["X"]) < config.n_folds * 20:
            return
        
        X = np.array(data["X"])
        y = np.array(data["y"])
        
        self.logger.info(f"Training ensemble for {key} with {len(X)} samples")
        
        # Initialize base models
        base_models = []
        for model_name in config.base_models:
            if model_name in self.base_model_classes:
                base_models.append(self.base_model_classes[model_name]())
        
        if not base_models:
            return
        
        # Cross-validation for out-of-fold predictions
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=config.n_folds, shuffle=True, random_state=42)
        
        oof_predictions = np.zeros((len(X), len(base_models)))
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            for i, model in enumerate(base_models):
                model.fit(X_train, y_train)
                if config.task == "classification":
                    oof_predictions[val_idx, i] = model.predict_proba(X_val)[:, 1]
                else:
                    oof_predictions[val_idx, i] = model.predict(X_val)
        
        # Train meta-learner on OOF predictions
        meta_learner = MetaLearner(config.meta_learner, config.task)
        meta_learner.fit(oof_predictions, y)
        
        # Retrain base models on full data
        for model in base_models:
            model.fit(X, y)
        
        # Evaluate
        if config.task == "classification":
            from sklearn.metrics import log_loss, roc_auc_score
            meta_pred = meta_learner.predict_proba(oof_predictions)[:, 1]
            cv_score = -log_loss(y, meta_pred)
            auc = roc_auc_score(y, meta_pred)
        else:
            from sklearn.metrics import mean_squared_error, mean_absolute_error
            meta_pred = meta_learner.predict(oof_predictions)
            cv_score = -np.sqrt(mean_squared_error(y, meta_pred))
            mae = mean_absolute_error(y, meta_pred)
        
        # Save ensemble
        self.ensembles[key] = {
            "base_models": base_models,
            "meta_learner": meta_learner,
            "config": config,
            "cv_score": cv_score,
            "trained_at": datetime.utcnow().isoformat(),
        }
        
        with open(f"models/ensemble_{key}.pkl", "wb") as f:
            pickle.dump(self.ensembles[key], f)
        
        self.metrics["ensembles_trained"] += 1
        self.metrics["cv_scores"][key] = cv_score
        
        self.logger.info(f"Ensemble {key} trained: CV score = {cv_score:.4f}")
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Handle prediction request with ensemble."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        features = data.get("features")
        request_id = data.get("request_id")
        
        if not all([sport, market, features is not None]):
            return
        
        key = f"{sport}:{market}:{regime}"
        
        if key not in self.ensembles:
            # Fallback to default regime
            fallback_key = f"{sport}:{market}:normal"
            if fallback_key not in self.ensembles:
                return
            key = fallback_key
        
        ensemble = self.ensembles[key]
        base_models = ensemble["base_models"]
        meta_learner = ensemble["meta_learner"]
        
        X = np.array(features).reshape(1, -1)
        
        # Get base model predictions
        base_preds = []
        for model in base_models:
            if config.task == "classification":
                pred = model.predict_proba(X)[:, 1]
            else:
                pred = model.predict(X)
            base_preds.append(pred[0])
        
        # Meta-learner prediction
        base_preds = np.array(base_preds).reshape(1, -1)
        
        if config.task == "classification":
            prediction = meta_learner.predict_proba(base_preds)[:, 1][0]
        else:
            prediction = meta_learner.predict(base_preds)[0]
        
        await self.event_bus.publish("model.prediction_response", {
            "request_id": request_id,
            "prediction": float(prediction),
            "model": "ensemble_stacking",
            "ensemble_key": key,
            "base_predictions": base_preds.tolist()[0],
        })
        
        self.metrics["predictions_made"] += 1
    
    async def _on_train_request(self, event: Event) -> None:
        """Manual train request."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        
        key = f"{sport}:{market}:{regime}"
        await self._train_ensemble(key)
    
    async def _on_regime_change(self, event: Event) -> None:
        """Handle regime change."""
        data = event.data
        regime = data.get("regime", "normal")
        self.logger.info(f"Regime changed to {regime}")
    
    def get_metrics(self) -> Dict:
        return {
            **self.metrics,
            "active_ensembles": len(self.ensembles),
            "training_buffer_sizes": {k: len(v["X"]) for k, v in self.training_data.items()},
        }


def create_ensemble_stacking_agent(event_bus: EventBus, config: Dict = None) -> EnsembleStackingAgent:
    return EnsembleStackingAgent(event_bus, config or {})