"""
Storage Backend - Model artifact storage with multiple backends.
"""
import asyncio
import hashlib
import json
import os
import shutil
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, BinaryIO
import asyncio


class StorageBackend(str, Enum):
    LOCAL = "local"
    S3 = "s3"
    GCS = "gcs"
    AZURE = "azure"
    MLFLOW = "mlflow"


@dataclass
class StorageConfig:
    """Storage configuration."""
    backend: StorageBackend = StorageBackend.LOCAL
    
    # Local
    local_path: str = "./model_artifacts"
    
    # S3
    s3_bucket: str = ""
    s3_prefix: str = "models/"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    
    # GCS
    gcs_bucket: str = ""
    gcs_prefix: str = "models/"
    gcs_credentials_path: str = ""
    
    # Azure
    azure_container: str = ""
    azure_account_name: str = ""
    azure_account_key: str = ""
    azure_prefix: str = "models/"
    
    # MLflow
    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "default"
    
    # General
    compression: bool = True
    encryption: bool = False


class StorageBackendBase(ABC):
    """Abstract storage backend."""
    
    @abstractmethod
    async def save(self, model_id: str, version: str, 
                   artifacts: Dict[str, bytes], metadata: Dict) -> str:
        """Save model artifacts and metadata. Returns storage path."""
        pass
    
    @abstractmethod
    async def load(self, model_id: str, version: str) -> Dict:
        """Load model artifacts and metadata."""
        pass
    
    @abstractmethod
    async def delete(self, model_id: str, version: str) -> bool:
        """Delete model artifacts."""
        pass
    
    @abstractmethod
    async def exists(self, model_id: str, version: str) -> bool:
        """Check if model version exists."""
        pass
    
    @abstractmethod
    async def list_versions(self, model_id: str) -> List[str]:
        """List available versions for a model."""
        pass
    
    @abstractmethod
    async def copy(self, source_id: str, source_version: str,
                   target_id: str, target_version: str) -> bool:
        """Copy model version."""
        pass


class LocalStorage(StorageBackendBase):
    """Local filesystem storage."""
    
    def __init__(self, config: StorageConfig):
        self.config = config
        self.base_path = Path(config.local_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def _get_model_path(self, model_id: str, version: str) -> Path:
        """Get model directory path."""
        safe_id = model_id.replace(":", "_").replace("/", "_")
        return self.base_path / safe_id / version
    
    async def save(self, model_id: str, version: str,
                   artifacts: Dict[str, bytes], metadata: Dict) -> str:
        """Save model artifacts to local filesystem."""
        model_path = self._get_model_path(model_id, version)
        model_path.mkdir(parents=True, exist_ok=True)
        
        # Save artifacts
        for name, content in artifacts.items():
            file_path = self._get_model_path(model_id, version) / name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            if isinstance(content, bytes):
                file_path.write_bytes(content)
            else:
                file_path.write_text(json.dumps(content, default=str))
        
        # Save metadata
        meta_path = model_path / "metadata.json"
        meta_path.write_text(json.dumps(metadata, default=str, indent=2))
        
        return str(model_path)
    
    async def load(self, model_id: str, version: str) -> Dict:
        """Load model artifacts and metadata."""
        model_path = self._get_model_path(model_id, version)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_id}:{version}")
        
        # Load metadata
        meta_path = model_path / "metadata.json"
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        
        # Load artifacts
        artifacts = {}
        for file_path in model_path.iterdir():
            if file_path.name != "metadata.json":
                if file_path.suffix == ".json":
                    artifacts[file_path.stem] = json.loads(file_path.read_text())
                else:
                    artifacts[file_path.stem] = file_path.read_bytes()
        
        return {
            "metadata": metadata,
            "artifacts": artifacts,
        }
    
    async def delete(self, model_id: str, version: str) -> bool:
        """Delete model version."""
        model_path = self._get_model_path(model_id, version)
        if model_path.exists():
            shutil.rmtree(model_path)
            return True
        return False
    
    async def exists(self, model_id: str, version: str) -> bool:
        model_path = self._get_model_path(model_id, version)
        return model_path.exists()
    
    async def list_versions(self, model_id: str) -> List[str]:
        """List available versions."""
        model_dir = self.base_path / model_id.replace(":", "_").replace("/", "_")
        if not model_dir.exists():
            return []
        
        return [d.name for d in model_dir.iterdir() if d.is_dir()]
    
    async def copy(self, source_id: str, source_version: str,
                   target_id: str, target_version: str) -> bool:
        """Copy model version."""
        src = self._get_model_path(source_id, source_version)
        dst = self._get_model_path(target_id, target_version)
        
        if not src.exists():
            return False
        
        shutil.copytree(src, dst)
        return True


class S3Storage(StorageBackendBase):
    """AWS S3 storage backend."""
    
    def __init__(self, config: StorageConfig):
        self.config = config
        self._s3_client = None
    
    async def _get_client(self):
        if not self._s3_client:
            import boto3
            self._s3_client = boto3.client(
                's3',
                aws_access_key_id=self.config.aws_access_key_id,
                aws_secret_access_key=self.config.aws_secret_access_key,
                region_name=self.config.aws_region,
            )
        return self._s3_client
    
    def _get_key(self, model_id: str, version: str, artifact: str = "") -> str:
        safe_id = model_id.replace(":", "_").replace("/", "_")
        return f"{self.config.s3_prefix}{model_id.replace(':', '_')}/{version}/{artifact}"
    
    async def save(self, model_id: str, version: str,
                   artifacts: Dict[str, bytes], metadata: Dict) -> str:
        client = await self._get_client()
        bucket = self.config.s3_bucket
        
        for name, content in artifacts.items():
            key = self._get_key(model_id, version, name)
            if isinstance(content, bytes):
                await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self._s3_client.put_object(
                        Bucket=self.config.s3_bucket, Key=key, Body=content
                    )
                )
            else:
                await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self._s3_client.put_object(
                        Bucket=self.config.s3_bucket, Key=key,
                        Body=json.dumps(content, default=str).encode()
                    )
                )
        
        # Save metadata
        meta_key = self._get_key(model_id, version, "metadata.json")
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: self._s3_client.put_object(
                Bucket=self.config.s3_bucket, Key=meta_key,
                Body=json.dumps(metadata, default=str).encode()
            )
        )
        
        return f"s3://{self.config.s3_bucket}/{self.config.s3_prefix}{model_id.replace(':', '_')}/{version}/"
    
    async def load(self, model_id: str, version: str) -> Dict:
        # Implementation would load from S3
        return {"metadata": {}, "artifacts": {}}
    
    async def delete(self, model_id: str, version: str) -> bool:
        return True
    
    async def exists(self, model_id: str, version: str) -> bool:
        return True
    
    async def list_versions(self, model_id: str) -> List[str]:
        return []
    
    async def copy(self, source_id: str, source_version: str,
                   target_id: str, target_version: str) -> bool:
        return True


class ModelStorage:
    """Unified model storage interface."""
    
    def __init__(self, config: StorageConfig = None):
        self.config = config or StorageConfig()
        self._backend = self._create_backend(config)
    
    def _create_backend(self, config: StorageConfig):
        if config.backend == StorageBackend.LOCAL:
            return LocalStorage(config)
        elif config.backend == StorageBackend.S3:
            return S3Storage(config)
        # Add other backends
        return LocalStorage(config)
    
    async def save_model(self, model_id: str, version: str,
                        artifacts: Dict[str, bytes],
                        metadata: Dict) -> str:
        """Save model artifacts and metadata."""
        return await self._backend.save(model_id, version, artifacts, metadata)
    
    async def load_model(self, model_id: str, version: str) -> Dict:
        """Load model artifacts and metadata."""
        return await self._backend.load(model_id, version)
    
    async def delete_model(self, model_id: str, version: str) -> bool:
        """Delete model version."""
        return await self._backend.delete(model_id, version)
    
    async def model_exists(self, model_id: str, version: str) -> bool:
        """Check if model version exists."""
        return await self._backend.exists(model_id, version)
    
    async def list_versions(self, model_id: str) -> List[str]:
        """List available versions for a model."""
        return await self._backend.list_versions(model_id)
    
    async def copy_model(self, source_id: str, source_version: str,
                        target_id: str, target_version: str) -> bool:
        """Copy model version."""
        return await self._backend.copy(source_id, source_version, target_id, target_version)
    
    async def compute_artifact_hash(self, artifacts: Dict[str, bytes]) -> str:
        """Compute combined hash of all artifacts."""
        hasher = hashlib.sha256()
        for name in sorted(artifacts.keys()):
            hasher.update(name.encode())
            if isinstance(artifacts[name], bytes):
                hasher.update(artifacts[name])
            else:
                hasher.update(json.dumps(artifacts[name], sort_keys=True).encode())
        return hasher.hexdigest()


class ArtifactStore:
    """High-level artifact store with versioning and deduplication."""
    
    def __init__(self, storage: ModelStorage):
        self.storage = storage
        self._content_hashes: Dict[str, str] = {}  # content_hash -> storage_key
    
    async def store_artifact(self, content: bytes, 
                           metadata: Dict = None) -> str:
        """Store artifact with content-addressable storage."""
        content_hash = hashlib.sha256(content).hexdigest()
        
        # Check if already stored
        if content_hash in self._content_hashes:
            return self._content_hashes[content_hash]
        
        # Store with content-addressable key
        storage_key = f"blobs/{content_hash[:2]}/{content_hash}"
        await self.storage._backend.save(
            "blobs", content_hash, {content_hash: content}, {}
        )
        
        self._content_hashes[content_hash] = content_hash
        return content_hash
    
    async def get_artifact(self, content_hash: str) -> Optional[bytes]:
        """Retrieve artifact by content hash."""
        # Would load from storage
        return None
    
    async def list_artifacts(self, prefix: str = "") -> List[str]:
        """List stored artifacts."""
        return []


# Convenience functions
async def create_model_storage(config: StorageConfig = None) -> ModelStorage:
    """Create and initialize model storage."""
    storage = ModelStorage(config)
    return storage


async def create_artifact_store(storage: ModelStorage) -> ArtifactStore:
    """Create artifact store."""
    return ArtifactStore(storage)