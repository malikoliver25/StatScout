"""
Model Registry - Model versioning, metadata, and lifecycle management.
"""
import json
import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from enum import Enum
from abc import ABC, abstractmethod
import asyncio


class ModelStatus(str, Enum):
    """Model lifecycle status."""
    DRAFT = "draft"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    DEPRECATED = "deprecated"


class ModelStage(str, Enum):
    """Deployment stage."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    SHADOW = "shadow"
    CANARY = "canary"


class ModelFramework(str, Enum):
    """Supported ML frameworks."""
    SKLEARN = "sklearn"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    TENSORFLOW = "tensorflow"
    PYTORCH = "pytorch"
    ONNX = "onnx"
    CUSTOM = "custom"


@dataclass
class ModelSignature:
    """Model input/output signature."""
    inputs: List[Dict[str, Any]]  # name, type, shape
    outputs: List[Dict[str, Any]]  # name, type, shape
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelMetrics:
    """Model performance metrics."""
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    auc: Optional[float] = None
    log_loss: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    custom: Dict[str, float] = field(default_factory=dict)


@dataclass
class ModelMetadata:
    """Complete model metadata."""
    name: str
    version: str
    framework: ModelFramework
    status: ModelStatus = ModelStatus.DRAFT
    stage: ModelStage = ModelStage.DEVELOPMENT
    
    # Description
    description: str = ""
    tags: List[str] = field(default_factory=list)
    
    # Signature
    signature: Optional[ModelSignature] = None
    
    # Metrics
    metrics: ModelMetrics = field(default_factory=ModelMetrics)
    training_metrics: ModelMetrics = field(default_factory=ModelMetrics)
    validation_metrics: ModelMetrics = field(default_factory=ModelMetrics)
    
    # Artifacts
    artifact_uri: str = ""
    artifact_hash: str = ""
    artifact_size_bytes: int = 0
    
    # Training info
    training_data_hash: str = ""
    training_duration_seconds: float = 0.0
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)
    target_name: str = ""
    
    # Lineage
    parent_model_id: Optional[str] = None
    experiment_id: str = ""
    run_id: str = ""
    
    # Deployment
    deployed_at: Optional[datetime] = None
    deployed_by: str = ""
    deployment_config: Dict[str, Any] = field(default_factory=dict)
    
    # Timestamps
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    
    # Custom metadata
    custom_metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def model_id(self) -> str:
        return f"{self.name}:{self.version}"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "framework": self.framework.value,
            "status": self.status.value,
            "stage": self.stage.value,
            "description": self.description,
            "tags": self.tags,
            "signature": self.signature.__dict__ if self.signature else None,
            "metrics": self.metrics.__dict__,
            "training_metrics": self.training_metrics.__dict__,
            "validation_metrics": self.validation_metrics.__dict__,
            "artifact_uri": self.artifact_uri,
            "artifact_hash": self.artifact_hash,
            "artifact_size_bytes": self.artifact_size_bytes,
            "training_data_hash": self.training_data_hash,
            "training_duration_seconds": self.training_duration_seconds,
            "hyperparameters": self.hyperparameters,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "parent_model_id": self.parent_model_id,
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "deployed_at": self.deployed_at.isoformat() if self.deployed_at else None,
            "deployed_by": self.deployed_by,
            "deployment_config": self.deployment_config,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "created_by": self.created_by,
            "custom_metadata": self.custom_metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        signature = None
        if data.get("signature"):
            signature = ModelSignature(**data["signature"])
        
        return cls(
            name=data["name"],
            version=data["version"],
            framework=ModelFramework(data["framework"]),
            status=ModelStatus(data["status"]),
            stage=ModelStage(data["stage"]),
            description=data.get("description", ""),
            tags=data.get("tags", []),
            signature=signature,
            metrics=ModelMetrics(**data.get("metrics", {})),
            training_metrics=ModelMetrics(**data.get("training_metrics", {})),
            validation_metrics=ModelMetrics(**data.get("validation_metrics", {})),
            artifact_uri=data.get("artifact_uri", ""),
            artifact_hash=data.get("artifact_hash", ""),
            artifact_size_bytes=data.get("artifact_size_bytes", 0),
            training_data_hash=data.get("training_data_hash", ""),
            training_duration_seconds=data.get("training_duration_seconds", 0.0),
            hyperparameters=data.get("hyperparameters", {}),
            feature_names=data.get("feature_names", []),
            target_name=data.get("target_name", ""),
            parent_model_id=data.get("parent_model_id"),
            experiment_id=data.get("experiment_id", ""),
            run_id=data.get("run_id", ""),
            deployed_at=datetime.fromisoformat(data["deployed_at"]) if data.get("deployed_at") else None,
            deployed_by=data.get("deployed_by", ""),
            deployment_config=data.get("deployment_config", {}),
            created_at=datetime.fromisoformat(data["created_at"]) if isinstance(data.get("created_at"), str) else data.get("created_at", datetime.utcnow()),
            updated_at=datetime.fromisoformat(data["updated_at"]) if isinstance(data.get("updated_at"), str) else data.get("updated_at", datetime.utcnow()),
            created_by=data.get("created_by", ""),
            custom_metadata=data.get("custom_metadata", {}),
        )


@dataclass
class ModelVersion:
    """A specific version of a model."""
    model_name: str
    version: str
    metadata: ModelMetadata
    artifacts: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def model_id(self) -> str:
        return f"{self.model_name}:{self.version}"


class ModelRegistry:
    """Model registry with versioning and lifecycle management."""
    
    def __init__(self, storage_backend=None):
        self._models: Dict[str, List[ModelVersion]] = {}  # name -> versions
        self._storage = storage_backend
        self._latest_versions: Dict[str, str] = {}
    
    async def register(self, metadata: ModelMetadata, artifacts: List[str] = None) -> ModelVersion:
        """Register a new model version."""
        model_name = metadata.name
        
        if model_name not in self._models:
            self._models[model_name] = []
        
        version = ModelVersion(
            model_name=model_name,
            version=metadata.version,
            metadata=metadata,
            artifacts=artifacts or [],
        )
        
        self._models[model_name].append(version)
        self._latest_versions[model_name] = metadata.version
        
        # Persist if storage backend available
        if self._storage:
            await self._persist_version(version)
        
        return version
    
    async def get_model(self, name: str, version: str = None) -> Optional[ModelVersion]:
        """Get model version."""
        if name not in self._models:
            return None
        
        versions = self._models[model_name]
        if version is None:
            # Return latest
            return max(versions, key=lambda v: v.metadata.version)
        
        for v in versions:
            if v.version == version:
                return v
        return None
    
    async def get_latest_version(self, name: str) -> Optional[str]:
        """Get latest version string for a model."""
        return self._latest_versions.get(name)
    
    async def list_models(self, status: str = None, stage: str = None) -> List[ModelMetadata]:
        """List all models with optional filters."""
        results = []
        for model_name, versions in self._models.items():
            latest = max(versions, key=lambda v: v.metadata.version)
            metadata = latest.metadata
            
            if status and metadata.status.value != status:
                continue
            if stage and metadata.stage.value != stage:
                continue
            results.append(metadata)
        
        return sorted(results, key=lambda m: m.updated_at, reverse=True)
    
    async def transition_stage(self, name: str, version: str, new_stage: ModelStage, 
                              deployed_by: str = "") -> bool:
        """Transition model to new stage."""
        version_obj = await self.get_model(name, version)
        if not version_obj:
            return False
        
        version_obj.metadata.stage = new_stage
        version_obj.metadata.updated_at = datetime.utcnow()
        
        if new_stage == ModelStage.PRODUCTION:
            version_obj.metadata.status = ModelStatus.PRODUCTION
            version_obj.metadata.deployed_at = datetime.utcnow()
            version_obj.metadata.deployed_by = deployed_by
        elif new_stage == ModelStage.STAGING:
            version_obj.metadata.status = ModelStatus.STAGING
        elif new_stage == ModelStage.SHADOW:
            version_obj.metadata.status = ModelStatus.STAGING
        elif new_stage == ModelStage.CANARY:
            version_obj.metadata.status = ModelStatus.STAGING
        
        if self._storage:
            await self._persist_version(version_obj)
        
        return True
    
    async def promote_to_production(self, name: str, version: str, 
                                   deployed_by: str = "") -> bool:
        """Promote model to production."""
        return await self.transition_stage(name, version, ModelStage.PRODUCTION, deployed_by)
    
    async def rollback(self, name: str, target_version: str = None) -> bool:
        """Rollback to previous version."""
        versions = self._models.get(name, [])
        if len(versions) < 2:
            return False
        
        # Find current production
        current_prod = None
        for v in versions:
            if v.metadata.stage == ModelStage.PRODUCTION:
                current_prod = v
                break
        
        if not current_prod:
            return False
        
        # Archive current
        current_prod.metadata.stage = ModelStage.ARCHIVED
        current_prod.metadata.status = ModelStatus.ARCHIVED
        
        # Promote target
        if target_version:
            target = await self.get_model(name, target_version)
        else:
            # Find previous production
            prod_versions = [v for v in versions if v.metadata.stage == ModelStage.PRODUCTION]
            if len(prod_versions) > 1:
                target = sorted(prod_versions, key=lambda v: v.metadata.version)[-2]
            else:
                return False
        
        if target:
            await self.transition_stage(name, target.version, ModelStage.PRODUCTION)
            return True
        return False
    
    async def archive_model(self, name: str, version: str) -> bool:
        """Archive a model version."""
        return await self.transition_stage(name, version, ModelStage.ARCHIVED)
    
    async def _persist_version(self, version: ModelVersion) -> None:
        """Persist version to storage backend."""
        if self._storage:
            await self._storage.save(version)
    
    async def get_model_lineage(self, name: str, version: str = None) -> Dict:
        """Get model lineage information."""
        version_obj = await self.get_model(name, version)
        if not version_obj:
            return {}
        
        metadata = version_obj.metadata
        return {
            "model_id": version.model_id,
            "parent_model_id": metadata.parent_model_id,
            "experiment_id": metadata.experiment_id,
            "run_id": metadata.run_id,
            "feature_names": metadata.feature_names,
            "training_data_hash": metadata.training_data_hash,
            "hyperparameters": metadata.hyperparameters,
        }
    
    def compare_versions(self, name: str, version_a: str, version_b: str) -> Dict:
        """Compare two model versions."""
        v_a = asyncio.run(self.get_model(name, version_a))
        v_b = asyncio.run(self.get_model(name, version_b))
        
        if not v_a or not v_b:
            return {}
        
        m_a = v_a.metadata
        m_b = v_b.metadata
        
        return {
            "model_a": {
                "version": version_a,
                "metrics": m_a.metrics.__dict__,
                "stage": m_a.stage.value,
            },
            "model_b": {
                "version": version_b,
                "metrics": m_b.metrics.__dict__,
                "stage": m_b.stage.value,
            },
            "metrics_diff": {
                k: m_b.metrics.__dict__.get(k, 0) - m_a.metrics.__dict__.get(k, 0)
                for k in set(m_a.metrics.__dict__.keys()) | set(m_b.metrics.__dict__.keys())
            },
        }


# ============================================================
# Convenience
# ============================================================

async def create_model_registry(storage_backend=None) -> ModelRegistry:
    """Create and initialize model registry."""
    return ModelRegistry(storage_backend=storage_backend)