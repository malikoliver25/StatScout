"""
Feature Registry - Feature definitions, metadata, and discovery.
"""
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union, Callable
from enum import Enum
import hashlib


class FeatureType(str, Enum):
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    TEXT = "text"
    EMBEDDING = "embedding"
    TIMESTAMP = "timestamp"
    BOOLEAN = "boolean"


class FeatureStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


@dataclass
class FeatureDefinition:
    """Feature definition with metadata."""
    name: str
    feature_type: FeatureType
    description: str
    owner: str
    tags: List[str] = field(default_factory=list)
    
    # Versioning
    version: int = 1
    status: FeatureStatus = FeatureStatus.DRAFT
    
    # Transformation
    transformation_fn: Optional[Callable] = None
    dependencies: List[str] = field(default_factory=list)  # Other feature names
    
    # Validation
    validation_rules: List[Dict] = field(default_factory=list)
    
    # Serving
    serving_ttl_seconds: int = 3600  # 1 hour default
    is_online: bool = True
    is_offline: bool = True
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    
    # Lineage
    source_tables: List[str] = field(default_factory=list)
    transformation_sql: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "feature_type": self.feature_type.value,
            "description": self.description,
            "owner": self.owner,
            "tags": self.tags,
            "version": self.version,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "validation_rules": self.validation_rules,
            "serving_ttl_seconds": self.serving_ttl_seconds,
            "is_online": self.is_online,
            "is_offline": self.is_offline,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "created_by": self.created_by,
            "source_tables": self.source_tables,
            "transformation_sql": self.transformation_sql,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "FeatureDefinition":
        return cls(
            name=data["name"],
            feature_type=FeatureType(data["feature_type"]),
            description=data["description"],
            owner=data["owner"],
            tags=data.get("tags", []),
            version=data.get("version", 1),
            status=FeatureStatus(data.get("status", "draft")),
            dependencies=data.get("dependencies", []),
            validation_rules=data.get("validation_rules", []),
            serving_ttl_seconds=data.get("serving_ttl_seconds", 3600),
            is_online=data.get("is_online", True),
            is_offline=data.get("is_offline", True),
            created_at=datetime.fromisoformat(data["created_at"]) if isinstance(data.get("created_at"), str) else data.get("created_at", datetime.utcnow()),
            updated_at=datetime.fromisoformat(data["updated_at"]) if isinstance(data.get("updated_at"), str) else data.get("updated_at", datetime.utcnow()),
            created_by=data.get("created_by", ""),
            source_tables=data.get("source_tables", []),
            transformation_sql=data.get("transformation_sql", ""),
        )


class FeatureRegistry:
    """Registry for feature definitions with versioning and discovery."""
    
    def __init__(self, redis_client=None):
        self._features: Dict[str, List] = {}  # name -> list of versions
        self._redis = redis_client
    
    def register(self, feature: FeatureDefinition) -> FeatureDefinition:
        """Register a new feature or new version."""
        if feature.name not in self._features:
            self._features[feature.name] = []
        
        # Check if version already exists
        existing_versions = [f.version for f in self._features[feature.name]]
        if feature.version in existing_versions:
            # Update existing
            for i, f in enumerate(self._features[feature.name]):
                if f.version == feature.version:
                    self._features[feature.name][i] = feature
                    break
        else:
            self._features[feature.name].append(feature)
        
        return feature
    
    def get(self, name: str, version: int = None) -> Optional[FeatureDefinition]:
        """Get feature definition by name and version."""
        if name not in self._features:
            return None
        
        features = self._features[name]
        if version is None:
            return max(features, key=lambda f: f.version)
        
        for f in features:
            if f.version == version:
                return f
        return None
    
    def get_latest(self, name: str) -> Optional[FeatureDefinition]:
        """Get latest version of feature."""
        if name not in self._features or not self._features[name]:
            return None
        return max(self._features[name], key=lambda f: f.version)
    
    def list_features(self, status: str = None, tags: List[str] = None) -> List[FeatureDefinition]:
        """List all features with optional filters."""
        results = []
        for features in self._features.values():
            for f in features:
                if status and f.status.value != status:
                    continue
                if tags and not all(tag in f.tags for tag in tags):
                    continue
                results.append(f)
        return results
    
    def get_lineage(self, name: str, version: int = None) -> Dict:
        """Get feature lineage (dependencies and dependents)."""
        feature = self.get(name)
        if not feature:
            return {}
        
        # Find dependents
        dependents = []
        for name, features in self._features.items():
            for f in features:
                if name in f.dependencies:
                    dependents.append(f.name)
        
        return {
            "feature": name,
            "dependencies": feature.dependencies,
            "dependents": dependents,
        }
    
    def search(self, query: str) -> List[FeatureDefinition]:
        """Search features by name, description, or tags."""
        query_lower = query.lower()
        results = []
        for features in self._features.values():
            for f in features:
                if (query_lower in f.name.lower() or 
                    query_lower in f.description.lower() or
                    any(query_lower in tag.lower() for tag in f.tags)):
                    results.append(f)
        return results


# Global registry instance
default_registry = FeatureRegistry()


async def create_feature_registry(redis_client=None) -> FeatureRegistry:
    """Create and initialize feature registry."""
    return FeatureRegistry(redis_client)