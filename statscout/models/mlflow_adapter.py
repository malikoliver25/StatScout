"""
MLflow Adapter for Statscout Model Tracking.
Integrates MLflow experiment tracking with existing retrainer pipeline.
"""

from __future__ import annotations
import logging
import os
import json
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MLflowAdapter:
    """
    Adapter to bridge Statscout's retrainer with MLflow experiment tracking.
    """

    def __init__(
        self,
        tracking_uri: str = "file:///Users/malikoliver/statscout/mlruns",
        experiment_name: str = "statscout-model-training",
        artifact_root: str = "s3://statscout-mlflow/artifacts",
        registry_uri: str = "sqlite:///Users/malikoliver/statscout/mlflow_registry.db",
    ):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.artifact_root = artifact_root
        self.registry_uri = registry_uri
        self._client = None
        self._initialized = False
        self._current_run = None

    def initialize(self) -> bool:
        """Initialize MLflow client and experiment."""
        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_registry_uri(self.registry_uri)

            self._client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.registry_uri)

            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    self.experiment_name,
                    artifact_location=self.artifact_root,
                )
            else:
                experiment_id = experiment.experiment_id

            mlflow.set_experiment(self.experiment_name)
            self._initialized = True
            logger.info(f"MLflow initialized: experiment={self.experiment_name}, uri={self.tracking_uri}")
            return True
        except Exception as e:
            logger.warning(f"MLflow initialization failed: {e}")
            return False

    @property
    def client(self):
        if not self._initialized:
            self.initialize()
        return self._client

    def is_available(self) -> bool:
        return self._initialized and self._client is not None

    # ============================================================
    # EXPERIMENT TRACKING
    # ============================================================

    @contextmanager
    def run(
        self,
        run_name: str = None,
        tags: Dict[str, str] = None,
        nested: bool = False,
    ):
        """Context manager for MLflow run."""
        import mlflow

        if not self.is_available():
            yield None
            return

        run_name = run_name or f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        tags = tags or {}

        with mlflow.start_run(run_name=run_name, tags=tags, nested=nested) as run:
            self._current_run = run
            try:
                yield run
            except Exception as e:
                mlflow.set_tag("error", str(e))
                raise
            finally:
                self._current_run = None

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to current run."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float], step: int = None) -> None:
        """Log metrics to current run."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_metrics(metrics, step=step)

    def log_metric(self, key: str, value: float, step: int = None) -> None:
        """Log single metric."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_metric(key, value, step=step)

    def log_artifact(self, local_path: str, artifact_path: str = None) -> None:
        """Log artifact to current run."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_artifact(local_path, artifact_path)

    def log_artifacts(self, local_dir: str, artifact_path: str = None) -> None:
        """Log directory of artifacts."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_artifacts(local_dir, artifact_path)

    def log_model(
        self,
        model,
        artifact_path: str,
        flavor: str = "sklearn",
        registered_model_name: str = None,
        **kwargs,
    ) -> None:
        """Log model to MLflow."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            if flavor == "sklearn":
                mlflow.sklearn.log_model(model, artifact_path, **kwargs)
            elif flavor == "xgboost":
                mlflow.xgboost.log_model(model, artifact_path, **kwargs)
            elif flavor == "lightgbm":
                mlflow.lightgbm.log_model(model, artifact_path, **kwargs)
            elif flavor == "pytorch":
                mlflow.pytorch.log_model(model, artifact_path, **kwargs)
            elif flavor == "onnx":
                mlflow.onnx.log_model(model, artifact_path, **kwargs)
            else:
                mlflow.pyfunc.log_model(artifact_path, python_model=model, **kwargs)

            if registered_model_name:
                model_uri = f"runs:/{mlflow.active_run().info.run_id}/{artifact_path}"
                mlflow.register_model(model_uri, registered_model_name)

    def log_figure(self, figure, artifact_file: str) -> None:
        """Log matplotlib figure."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_figure(figure, artifact_file)

    def log_dict(self, dict_obj: Dict, artifact_file: str) -> None:
        """Log dictionary as JSON artifact."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.log_dict(dict_obj, artifact_file)

    def set_tags(self, tags: Dict[str, str]) -> None:
        """Set tags on current run."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.set_tags(tags)

    def set_tag(self, key: str, value: str) -> None:
        """Set single tag."""
        import mlflow
        if self.is_available() and mlflow.active_run():
            mlflow.set_tag(key, value)

    # ============================================================
    # MODEL REGISTRY
    # ============================================================

    def register_model(
        self,
        model_uri: str,
        name: str,
        tags: Dict[str, str] = None,
        description: str = None,
    ) -> Any:
        """Register model in MLflow Model Registry."""
        if not self.is_available():
            return None

        try:
            mv = self.client.create_model_version(
                name=name,
                source=model_uri,
                run_id=model_uri.split("/")[-2] if "runs:/" in model_uri else None,
                tags=tags,
                description=description,
            )
            return mv
        except Exception as e:
            logger.warning(f"Model registration failed: {e}")
            return None

    def transition_model_stage(
        self,
        name: str,
        version: int,
        stage: str,  # "Staging", "Production", "Archived"
        archive_existing: bool = True,
    ) -> bool:
        """Transition model version to a stage."""
        if not self.is_available():
            return False

        try:
            self.client.transition_model_version_stage(
                name=name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing,
            )
            return True
        except Exception as e:
            logger.warning(f"Model stage transition failed: {e}")
            return False

    def get_latest_model_version(self, name: str, stages: List[str] = None) -> Optional[Any]:
        """Get latest model version in given stages."""
        if not self.is_available():
            return None

        stages = stages or ["Production", "Staging"]
        try:
            for stage in stages:
                versions = self.client.get_latest_versions(name, stages=[stage])
                if versions:
                    return versions[0]
        except Exception:
            pass
        return None

    def promote_to_production(self, name: str, version: int) -> bool:
        """Promote model version to Production."""
        return self.transition_model_stage(name, version, "Production")

    def archive_model(self, name: str, version: int) -> bool:
        """Archive model version."""
        return self.transition_model_stage(name, version, "Archived")

    # ============================================================
    # EXPERIMENT QUERIES
    # ============================================================

    def get_experiment_runs(
        self,
        filter_string: str = None,
        order_by: List[str] = None,
        max_results: int = 100,
    ) -> List[Any]:
        """Get runs for current experiment."""
        if not self.is_available():
            return []

        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if not experiment:
            return []

        return self.client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=filter_string,
            order_by=order_by or ["attributes.start_time DESC"],
            max_results=max_results,
        )

    def get_best_run(
        self,
        metric: str = "val_auc",
        ascending: bool = False,
    ) -> Optional[Any]:
        """Get best run by metric."""
        runs = self.get_experiment_runs(
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1,
        )
        return runs[0] if runs else None

    def compare_runs(self, run_ids: List[str]) -> pd.DataFrame:
        """Compare multiple runs as DataFrame."""
        import mlflow
        runs_data = []
        for run_id in run_ids:
            run = self.client.get_run(run_id)
            runs_data.append({
                "run_id": run_id,
                "start_time": run.info.start_time,
                "status": run.info.status,
                **run.data.params,
                **run.data.metrics,
                **run.data.tags,
            })
        return pd.DataFrame(runs_data)

    # ============================================================
    # FEATURE IMPORTANCE & ABLATION
    # ============================================================

    def log_feature_importance(
        self,
        feature_names: List[str],
        importances: List[float],
        method: str = "shap",
        top_k: int = 20,
    ) -> None:
        """Log feature importance as artifact."""
        import mlflow
        import matplotlib.pyplot as plt

        if not self.is_available() or not mlflow.active_run():
            return

        # Create DataFrame
        df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        # Log top-k as JSON
        top_df = df.head(top_k)
        mlflow.log_dict(top_df.to_dict("records"), "feature_importance.json")

        # Create and log plot
        fig, ax = plt.subplots(figsize=(10, 8))
        top_df.iloc[::-1].plot.barh(x="feature", y="importance", ax=ax, legend=False)
        ax.set_title(f"Top {top_k} Feature Importance ({method})")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)

        # Log as metrics for tracking
        for _, row in top_df.head(10).iterrows():
            mlflow.log_metric(f"importance/{row['feature']}", row['importance'])

    def log_ablation_study(
        self,
        baseline_metrics: Dict[str, float],
        ablation_results: Dict[str, Dict[str, float]],
        feature_names: List[str],
    ) -> None:
        """Log ablation study results."""
        import mlflow

        if not self.is_available() or not mlflow.active_run():
            return

        # Log baseline
        for k, v in baseline_metrics.items():
            mlflow.log_metric(f"baseline/{k}", v)

        # Log ablation results
        for feature, metrics in ablation_results.items():
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"ablation/{feature}/{metric_name}", value)

            # Compute drop from baseline
            for metric_name in baseline_metrics:
                if metric_name in metrics:
                    drop = baseline_metrics[metric_name] - metrics[metric_name]
                    mlflow.log_metric(f"ablation_drop/{feature}/{metric_name}", drop)

        # Log summary as artifact
        summary = {
            "baseline": baseline_metrics,
            "ablations": ablation_results,
            "features_tested": feature_names,
        }
        mlflow.log_dict(summary, "ablation_study.json")

    def log_hyperparameter_search(
        self,
        study_name: str,
        best_params: Dict,
        best_value: float,
        n_trials: int,
    ) -> None:
        """Log Optuna/hyperparameter search results."""
        import mlflow

        if not self.is_available() or not mlflow.active_run():
            return

        mlflow.log_params({f"hparam/{k}": v for k, v in best_params.items()})
        mlflow.log_metric("hparam/best_value", best_value)
        mlflow.log_metric("hparam/n_trials", n_trials)
        mlflow.set_tag("hparam/study_name", study_name)

    # ============================================================
    # DATASET LOGGING
    # ============================================================

    def log_dataset(
        self,
        df: pd.DataFrame,
        name: str,
        source: str = "statscout",
        targets: List[str] = None,
    ) -> None:
        """Log dataset as MLflow dataset (requires MLflow 2.9+)."""
        import mlflow

        if not self.is_available() or not mlflow.active_run():
            return

        try:
            from mlflow.data.pandas_dataset import PandasDataset
            dataset = PandasDataset.from_pandas(
                df,
                source=source,
                name=name,
                targets=targets,
            )
            mlflow.log_input(dataset, context="training")
        except Exception as e:
            logger.debug(f"Dataset logging failed (may need MLflow 2.9+): {e}")

    # ============================================================
    # MODEL SIGNATURE & SCHEMA
    # ============================================================

    def infer_and_log_signature(
        self,
        model,
        X_sample: pd.DataFrame,
        y_sample: pd.Series = None,
    ) -> Any:
        """Infer and log model signature."""
        import mlflow
        from mlflow.models import infer_signature

        if not self.is_available() or not mlflow.active_run():
            return None

        try:
            signature = infer_signature(X_sample, model.predict(X_sample))
            mlflow.active_run().info.model_signature = signature
            return signature
        except Exception as e:
            logger.debug(f"Signature inference failed: {e}")
            return None


# ============================================================
# RETRAINER INTEGRATION
# ============================================================

class MLflowRetrainerWrapper:
    """
    Wraps Statscout's ModelRetrainer with MLflow tracking.
    """

    def __init__(
        self,
        retrainer,
        mlflow_adapter: MLflowAdapter,
    ):
        self.retrainer = retrainer
        self.mlflow = mlflow_adapter

    async def check_and_retrain_all(self, db, *args, **kwargs) -> Dict[str, Any]:
        """Run retraining with full MLflow tracking."""
        if not self.mlflow.is_available():
            return await self.retrainer.check_and_retrain_all(db, *args, **kwargs)

        results = {}

        with self.mlflow.run(run_name=f"retrain_{datetime.utcnow().strftime('%Y%m%d')}", tags={
            "pipeline": "retrainer",
            "trigger": "scheduled",
        }) as run:
            # Log retrainer config
            self.mlflow.log_params({
                "retrain_min_samples": getattr(self.retrainer.config, "min_samples_per_retrain", 1000),
                "retrain_lookback_days": getattr(self.retrainer.config, "retrain_lookback_days", 30),
                "shadow_eval_days": getattr(self.retrainer.config, "shadow_eval_days", 7),
                "canary_threshold": getattr(self.retrainer.config, "canary_promotion_threshold", 0.01),
            })

            # Run retraining
            result = await self.retrainer.check_and_retrain_all(db, *args, **kwargs)

            # Log results
            self.mlflow.log_metric("models_checked", result.get("models_checked", 0))
            self.mlflow.log_metric("models_retrained", result.get("models_retrained", 0))
            self.mlflow.log_metric("models_promoted", result.get("models_promoted", 0))

            # Log per-model results
            for model_result in result.get("details", []):
                model_name = model_result.get("model", "unknown")
                self.mlflow.log_metric(f"model/{model_name}/retrained", 1 if model_result.get("retrained") else 0)
                self.mlflow.log_metric(f"model/{model_name}/promoted", 1 if model_result.get("promoted") else 0)
                self.mlflow.log_metric(f"model/{model_name}/shadow_improvement", model_result.get("shadow_improvement", 0))

                if model_result.get("metrics"):
                    for k, v in model_result["metrics"].items():
                        self.mlflow.log_metric(f"model/{model_name}/{k}", v)

            # Log feature importance if available
            if hasattr(self.retrainer, "_last_feature_importance"):
                self.mlflow.log_feature_importance(
                    self.retrainer._last_feature_importance["features"],
                    self.retrainer._last_feature_importance["importances"],
                )

            # Log ablation if available
            if hasattr(self.retrainer, "_last_ablation"):
                self.mlflow.log_ablation_study(
                    self.retrainer._last_ablation["baseline"],
                    self.retrainer._last_ablation["results"],
                    self.retrainer._last_ablation["features"],
                )

            results = result

        return results

    def log_model_training(
        self,
        model_name: str,
        model,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        params: Dict,
        metrics: Dict[str, float],
        feature_names: List[str] = None,
        importances: List[float] = None,
        registered_name: str = None,
    ) -> str:
        """Log complete model training to MLflow."""
        if not self.mlflow.is_available():
            return ""

        with self.mlflow.run(run_name=f"train_{model_name}", tags={
            "model": model_name,
            "stage": "training",
        }) as run:
            # Log params
            self.mlflow.log_params(params)

            # Log metrics
            self.mlflow.log_metrics(metrics)

            # Log dataset
            train_df = X_train.copy()
            if y_train is not None:
                train_df["target"] = y_train
            self.mlflow.log_dataset(train_df, name=f"{model_name}_train", targets=["target"] if y_train is not None else None)

            # Log feature importance
            if feature_names and importances:
                self.mlflow.log_feature_importance(feature_names, importances)

            # Log model
            artifact_path = f"model/{model_name}"
            self.mlflow.log_model(
                model,
                artifact_path,
                flavor="sklearn",  # or detect automatically
                registered_model_name=registered_name,
            )

            return run.info.run_id if run else ""

        return ""


# ============================================================
# FACTORY
# ============================================================

_mlflow_adapter: Optional[MLflowAdapter] = None
_mlflow_wrapper: Optional[MLflowRetrainerWrapper] = None


def get_mlflow_adapter(
    tracking_uri: str = "file:///Users/malikoliver/statscout/mlruns",
    experiment_name: str = "statscout-model-training",
    artifact_root: str = "s3://statscout-mlflow/artifacts",
    registry_uri: str = "sqlite:///Users/malikoliver/statscout/mlflow_registry.db",
) -> MLflowAdapter:
    """Get or create global MLflow adapter."""
    global _mlflow_adapter
    if _mlflow_adapter is None:
        _mlflow_adapter = MLflowAdapter(tracking_uri, experiment_name, artifact_root, registry_uri)
    return _mlflow_adapter


def get_mlflow_wrapper(
    retrainer,
    mlflow_adapter: Optional[MLflowAdapter] = None,
) -> MLflowRetrainerWrapper:
    """Get or create global MLflow retrainer wrapper."""
    global _mlflow_wrapper
    if _mlflow_wrapper is None:
        _mlflow_wrapper = MLflowRetrainerWrapper(retrainer, mlflow_adapter or get_mlflow_adapter())
    return _mlflow_wrapper


def initialize_mlflow(
    tracking_uri: str = "file:///Users/malikoliver/statscout/mlruns",
    experiment_name: str = "statscout-model-training",
    artifact_root: str = "s3://statscout-mlflow/artifacts",
    registry_uri: str = "sqlite:///Users/malikoliver/statscout/mlflow_registry.db",
) -> bool:
    """Initialize MLflow globally."""
    adapter = get_mlflow_adapter(tracking_uri, experiment_name, artifact_root, registry_uri)
    return adapter.initialize()