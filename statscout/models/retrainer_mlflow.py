"""
MLflow Integration for Model Retrainer.
Wraps the existing retrainer with MLflow experiment tracking.
"""

from __future__ import annotations
import asyncio
import logging
import json
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd

from .retrainer import ModelRetrainer, RetrainConfig, RetrainResult
from .mlflow_adapter import MLflowAdapter, MLflowRetrainerWrapper, get_mlflow_adapter
from .registry import ModelRegistry, ModelStatus, ModelMetadata, get_model_registry

logger = logging.getLogger(__name__)


class MLflowTrackedRetrainer(ModelRetrainer):
    """
    MLflow-tracked version of ModelRetrainer.
    Wraps all retraining operations with MLflow experiment tracking.
    """

    def __init__(
        self,
        config: RetrainConfig = None,
        db=None,
        registry: ModelRegistry = None,
        mlflow_adapter: Any = None,
    ):
        super().__init__(config, db, registry)
        self.mlflow = get_mlflow_adapter()
        self._mlflow_enabled = self.mlflow.is_available()

    async def check_and_retrain_all(self, *args, **kwargs) -> List:
        """Override with MLflow tracking."""
        if not self._mlflow_enabled:
            return await super().check_and_retrain_all(*args, **kwargs)

        results = []

        # Start parent run for this retraining cycle
        run_name = f"retrain_cycle_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        
        # Use MLflow adapter's run context
        with self.mlflow.run(run_name=run_name, tags={
            "pipeline": "retrainer",
            "trigger": "scheduled",
            "retrainer_version": "1.0",
        }) as run:
            # Log retrainer config
            self.mlflow.log_params({
                "retrain_min_samples": self.config.min_samples_per_retrain,
                "retrain_lookback_days": self.config.retrain_lookback_days,
                "shadow_eval_days": self.config.shadow_eval_days,
                "canary_threshold": self.config.canary_promotion_threshold,
                "retrain_cooldown_days": self.config.retrain_cooldown_days,
                "drift_threshold": self.config.drift_threshold,
            })

            # Call parent method
            results = await super().check_and_retrain_all()

            # Log aggregate results
            models_checked = len([r for r in results if r.model_version])
            models_retrained = len([r for r in results if r.success and r.model_version != r.old_version])
            models_promoted = len([r for r in results if r.promoted])

            self.mlflow.log_metric("models_checked", len(results))
            self.mlflow.log_metric("models_retrained", models_retrained)
            self.mlflow.log_metric("models_promoted", models_promoted)

            # Log per-model results
            for result in results:
                if result.model_version:
                    self.mlflow.log_metric(f"model/{result.model_version}/retrained", 
                                          1 if result.model_version != result.old_version else 0)
                    self.mlflow.log_metric(f"model/{result.model_version}/promoted", 
                                          1 if result.promoted else 0)
                    
                    if result.metrics_before:
                        for k, v in result.metrics_before.items():
                            self.mlflow.log_metric(f"model/{result.model_version}/before/{k}", v)
                    
                    if result.metrics_after:
                        for k, v in result.metrics_after.items():
                            self.mlflow.log_metric(f"model/{result.model_version}/after/{k}", v)

            # Log feature importance if available
            if hasattr(self, "_last_feature_importance"):
                self.mlflow.log_feature_importance(
                    self._last_feature_importance["features"],
                    self._last_feature_importance["importances"],
                )

            # Log ablation if available
            if hasattr(self, "_last_ablation"):
                self.mlflow.log_ablation_study(
                    self._last_ablation["baseline"],
                    self._last_ablation["results"],
                    self._last_ablation["features"],
                )

        return results

    async def _check_and_retrain(self, meta) -> Any:
        """Override with MLflow tracking for individual model retraining."""
        result = await super()._check_and_retrain(meta)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log individual model retraining details
                self.mlflow.log_metric(f"model/{meta.version}/drift_detected", 
                                      1 if result.success and meta.version != result.model_version else 0)
                
                if hasattr(result, 'shadow_improvement'):
                    self.mlflow.log_metric(f"model/{meta.version}/shadow_improvement", 
                                          getattr(result, 'shadow_improvement', 0))
        
        return result

    async def _evaluate_model(self, meta) -> Dict[str, float]:
        """Override with MLflow tracking."""
        metrics = await super()._evaluate_model(meta)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log evaluation metrics
                for k, v in metrics.items():
                    self.mlflow.log_metric(f"eval/{meta.version}/{k}", v)
        
        return metrics

    async def _retrain_model(self, meta) -> str:
        """Override with MLflow tracking for retraining."""
        new_version = await super()._retrain_model(meta)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log retraining event
                self.mlflow.log_metric(f"model/{meta.version}/retrained", 1)
                self.mlflow.set_tag(f"model/{meta.version}/new_version", new_version)
        
        return new_version

    async def _evaluate_shadow(self, shadow_version: str, prod_version: str) -> Dict:
        """Override with MLflow tracking."""
        metrics = await super()._evaluate_shadow(shadow_version, prod_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log shadow evaluation metrics
                for k, v in metrics.items():
                    self.mlflow.log_metric(f"shadow/{shadow_version}/vs_{prod_version}/{k}", v)
                
                self.mlflow.log_metric(f"shadow/{shadow_version}/evaluated", 1)
        
        return metrics

    async def _deploy_canary(self, new_version: str, prod_version: str) -> None:
        """Override with MLflow tracking."""
        await super()._deploy_canary(new_version, prod_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                self.mlflow.log_metric(f"canary/{new_version}/deployed", 1)
                self.mlflow.set_tag(f"canary/{new_version}/base_version", prod_version)

    async def _evaluate_canary(self, canary_version: str) -> Dict:
        """Override with MLflow tracking."""
        metrics = await super()._evaluate_canary(canary_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                for k, v in metrics.items():
                    self.mlflow.log_metric(f"canary/{canary_version}/{k}", v)
                
                self.mlflow.log_metric(f"canary/{canary_version}/evaluated", 1)
        
        return metrics

    async def _prepare_training_data(self, meta) -> Tuple:
        """Override to log training data characteristics."""
        X, y, feature_names = await super()._prepare_training_data(meta)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log training data stats
                self.mlflow.log_metric(f"train_data/{self.mlflow.get_active_run().info.run_id}/n_samples", len(X))
                self.mlflow.log_metric(f"train_data/{self.mlflow.get_active_run().info.run_id}/n_features", X.shape[1])
                self.mlflow.log_metric(f"train_data/{self.mlflow.get_active_run().info.run_id}/target_rate", float(y.mean()))
                
                # Log dataset
                train_df = pd.DataFrame(X, columns=feature_names)
                train_df["target"] = y
                self.mlflow.log_dataset(train_df, name=f"train_{meta.version}", targets=["target"])

        return X, y, feature_names

    async def _train_xgboost(self, X: np.ndarray, y: np.ndarray, config: Dict) -> Tuple[Any, Dict]:
        """Override with MLflow tracking."""
        model, metrics = await super()._train_xgboost(X, y, config)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                # Log training metrics
                self.mlflow.log_metrics(metrics)
                self.mlflow.log_params({"model_type": "xgboost", **config})
                
                # Log feature importance
                if hasattr(model, "feature_importances_"):
                    self.mlflow.log_feature_importance(
                        feature_names=getattr(self, "_last_feature_names", []),
                        importances=model.feature_importances_.tolist(),
                        method="xgboost",
                    )
                
                # Log model
                self.mlflow.log_model(
                    model,
                    artifact_path="model",
                    flavor="xgboost",
                )

        return model, metrics

    async def _train_lightgbm(self, X: np.ndarray, y: np.ndarray, config: Dict) -> Tuple[Any, Dict]:
        """Override with MLflow tracking."""
        model, metrics = await super()._train_lightgbm(X, y, config)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                self.mlflow.log_metrics(metrics)
                self.mlflow.log_params({"model_type": "lightgbm", **config})
                
                if hasattr(model, "feature_importances_"):
                    self.mlflow.log_feature_importance(
                        feature_names=getattr(self, "_last_feature_names", []),
                        importances=model.feature_importances_.tolist(),
                        method="lightgbm",
                    )
                
                self.mlflow.log_model(
                    model,
                    artifact_path="model",
                    flavor="lightgbm",
                )

        return model, metrics

    async def _evaluate_canary(self, canary_version: str) -> Dict:
        """Override with MLflow tracking."""
        metrics = await super()._evaluate_canary(canary_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                for k, v in metrics.items():
                    self.mlflow.log_metric(f"canary/{canary_version}/{k}", v)
        
        return metrics

    async def _deploy_canary(self, new_version: str, prod_version: str) -> None:
        """Override with MLflow tracking."""
        await super()._deploy_canary(new_version, prod_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                self.mlflow.log_metric(f"canary/{new_version}/promoted_to_canary", 1)
                self.mlflow.set_tag(f"canary/{new_version}/prod_version", prod_version)

    async def _evaluate_shadow(self, shadow_version: str, prod_version: str) -> Dict:
        """Override with MLflow tracking."""
        metrics = await super()._evaluate_shadow(shadow_version, prod_version)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                for k, v in metrics.items():
                    self.mlflow.log_metric(f"shadow/{shadow_version}/vs_{prod_version}/{k}", v)
        
        return metrics

    def _needs_retrain(self, meta, metrics_before: Dict) -> bool:
        """Override to log drift detection."""
        needs = super()._needs_retrain(meta, metrics_before)
        
        if self._mlflow_enabled and self.mlflow.is_available():
            import mlflow
            if mlflow.active_run():
                self.mlflow.log_metric(f"drift/{meta.version}/detected", 1 if needs else 0)
                # Log drift metrics
                for k, v in metrics_before.items():
                    self.mlflow.log_metric(f"drift/{meta.version}/{k}", v)
        
        return needs


# ============================================================
# FACTORY FUNCTIONS
# ============================================================

def get_mlflow_retrainer(
    config: RetrainConfig = None,
    db=None,
    registry: Any = None,
) -> Any:
    """Get MLflow-tracked retrainer instance."""
    return MLflowTrackedRetrainer(config=config, db=db, registry=registry)


def initialize_mlflow_retrainer(
    config: RetrainConfig = None,
    db=None,
    registry: Any = None,
) -> Any:
    """Initialize MLflow-tracked retrainer."""
    retrainer = MLflowTrackedRetrainer(config=config, db=db, registry=registry)
    return retrainer