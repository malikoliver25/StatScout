"""
Model Registry & Serving - Versioned model registry with canary deployments and shadow mode.

Features:
- Model versioning with semantic versioning
- Canary deployments with traffic splitting
- A/B testing for model comparison
- Shadow mode for risk-free validation
- Model artifacts storage (MLflow compatible)
- Automated rollback on performance degradation
- Model signature validation
- Feature store integration
"""
from .registry import ModelRegistry, ModelMetadata, ModelVersion
from .serving import ModelServer, ModelEndpoint, ServingConfig, ABTestManager
from .deployment import DeploymentManager, DeploymentStrategy, DeploymentConfig
from .monitoring import ModelMonitor, DriftDetector, PerformanceTracker
from .storage import ModelStorage, ArtifactStore

__all__ = [
    "ModelRegistry",
    "ModelMetadata",
    "ModelVersion",
    "ModelServer",
    "ModelEndpoint",
    "ServingConfig",
    "DeploymentManager",
    "DeploymentStrategy",
    "DeploymentConfig",
    "ABTestManager",
    "ModelMonitor",
    "DriftDetector",
    "PerformanceTracker",
    "ModelStorage",
    "ArtifactStore",
]

__version__ = "1.0.0"