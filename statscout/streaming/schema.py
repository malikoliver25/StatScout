"""
Schema Registry - Schema evolution and validation for streaming.
"""
import json
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union, Type
from enum import Enum
import copy

try:
    import jsonschema
    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False

try:
    import avro.schema
    AVRO_AVAILABLE = True
except ImportError:
    AVRO_AVAILABLE = False


class SchemaFormat(str, Enum):
    JSON_SCHEMA = "json_schema"
    AVRO = "avro"
    PROTOBUF = "protobuf"


class CompatibilityMode(str, Enum):
    BACKWARD = "BACKWARD"
    FORWARD = "FORWARD"
    FULL = "FULL"
    NONE = "NONE"


@dataclass
class SchemaVersion:
    """A specific version of a schema."""
    version: int
    schema: Dict[str, Any]
    created_at: datetime
    created_by: str = ""
    compatibility: CompatibilityMode = CompatibilityMode.BACKWARD
    description: str = ""
    checksum: str = ""
    
    def __post_init__(self):
        if not self.checksum:
            self.checksum = self._compute_checksum()
    
    def _compute_checksum(self) -> str:
        """Compute SHA256 checksum of schema."""
        content = json.dumps(self.schema, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class Schema:
    """Schema with versioning and evolution support."""
    subject: str
    format: str  # SchemaFormat value
    versions: List[SchemaVersion] = field(default_factory=list)
    default_version: int = 1
    compatibility: CompatibilityMode = CompatibilityMode.BACKWARD
    owner: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def latest_version(self) -> SchemaVersion:
        """Get latest schema version."""
        if not self.versions:
            return None
        return max(self.versions, key=lambda v: v.version)
    
    def get_version(self, version: int) -> Optional[SchemaVersion]:
        """Get specific version."""
        for v in self.versions:
            if v.version == version:
                return v
        return None
    
    def add_version(self, schema: Dict[str, Any], created_by: str = "", 
                    description: str = "") -> SchemaVersion:
        """Add a new schema version."""
        new_version = SchemaVersion(
            version=len(self.versions) + 1,
            schema=schema,
            created_at=datetime.utcnow(),
            created_by=created_by,
            description=description,
            compatibility=self.compatibility,
        )
        
        # Validate compatibility
        if self.versions:
            if not self._check_compatibility(self.latest_version.schema, schema):
                raise ValueError(
                    f"Schema incompatible with version {self.latest_version.version}"
                )
        
        self.versions.append(new_version)
        self.updated_at = datetime.utcnow()
        return new_version
    
    def _check_compatibility(self, old_schema: Dict, new_schema: Dict) -> bool:
        """Check schema compatibility."""
        if self.compatibility == CompatibilityMode.NONE:
            return True
        
        if not JSONSCHEMA_AVAILABLE:
            return True  # Skip validation if jsonschema not available
        
        # Simplified compatibility check
        # In production, would use proper schema compatibility library
        
        if self.compatibility in [CompatibilityMode.BACKWARD, CompatibilityMode.FULL]:
            # Backward: new schema can read data written with old schema
            # New fields must be optional or have defaults
            old_props = old_schema.get("properties", {})
            new_props = new_schema.get("properties", {})
            old_required = set(old_schema.get("required", []))
            new_required = set(new_schema.get("required", []))
            
            # Check removed required fields
            removed_required = old_required - new_required
            if removed_required:
                return False
            
            # Check removed fields (if strict)
            for prop in old_props:
                if prop not in new_props and prop in old_required:
                    return False
        
        if self.compatibility in [CompatibilityMode.FORWARD, CompatibilityMode.FULL]:
            # Forward: old schema can read data written with new schema
            # New fields must be optional
            old_props = old_schema.get("properties", {})
            new_props = new_schema.get("properties", {})
            new_required = set(new_schema.get("required", []))
            
            for prop in new_props:
                if prop not in old_props and prop in new_required:
                    return False
        
        return True
    
    def validate(self, data: Dict[str, Any], version: int = None) -> bool:
        """Validate data against schema version."""
        if not JSONSCHEMA_AVAILABLE:
            return True
        
        version_obj = self.get_version(version) or self.latest_version
        if not version_obj:
            return True
        
        try:
            jsonschema.validate(data, version_obj.schema)
            return True
        except Exception:
            return False
    
    def to_dict(self) -> Dict:
        return {
            "subject": self.subject,
            "format": self.format,
            "versions": [v.__dict__ for v in self.versions],
            "default_version": self.default_version,
            "compatibility": self.compatibility.value,
            "owner": self.owner,
            "tags": self.tags,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class SchemaRegistry(ABC):
    """Abstract schema registry."""
    
    @abstractmethod
    async def register(self, schema: Schema) -> Schema:
        pass
    
    @abstractmethod
    async def get_schema(self, subject: str, version: int = None) -> Schema:
        pass
    
    @abstractmethod
    async def get_latest_version(self, subject: str) -> int:
        pass
    
    @abstractmethod
    async def check_compatibility(self, subject: str, schema: Dict) -> bool:
        pass
    
    @abstractmethod
    async def get_all_subjects(self) -> List[str]:
        pass


class InMemorySchemaRegistry(SchemaRegistry):
    """In-memory schema registry for development/testing."""
    
    def __init__(self):
        self._schemas: Dict[str, Schema] = {}
    
    async def register(self, schema: Schema) -> Schema:
        self._schemas[schema.subject] = schema
        return schema
    
    async def get_schema(self, subject: str, version: int = None) -> Schema:
        schema = self._schemas.get(subject)
        if not schema:
            raise KeyError(f"Schema not found: {subject}")
        
        if version:
            # Return specific version (would need to reconstruct)
            pass
        return schema
    
    async def get_latest_version(self, subject: str) -> int:
        schema = self._schemas.get(subject)
        if not schema:
            return 0
        return schema.latest_version.version
    
    async def check_compatibility(self, subject: str, schema: Dict) -> bool:
        existing = self._schemas.get(subject)
        if not existing:
            return True
        return existing._check_compatibility(existing.latest_version.schema, schema)
    
    async def get_all_subjects(self) -> List[str]:
        return list(self._schemas.keys())


class SchemaRegistryClient:
    """Client for schema registry with caching."""
    
    def __init__(self, registry: SchemaRegistry, cache_ttl: int = 300):
        self._registry = registry
        self._cache: Dict[str, Schema] = {}
        self._cache_ttl = cache_ttl
        self._cache_times: Dict[str, datetime] = {}
    
    async def get_schema(self, subject: str, version: int = None) -> Schema:
        """Get schema with caching."""
        cache_key = f"{subject}:{version or 'latest'}"
        
        # Check cache
        if cache_key in self._cache:
            cache_time = self._cache_times.get(cache_key)
            if cache_time and (datetime.utcnow() - cache_time).total_seconds() < self._cache_ttl:
                return self._cache[cache_key]
        
        # Fetch from registry
        schema = await self._registry.get_schema(subject, version)
        
        # Cache
        self._cache[cache_key] = schema
        self._cache_times[cache_key] = datetime.utcnow()
        
        return schema
    
    async def register_schema(self, schema: Schema) -> Schema:
        result = await self._registry.register(schema)
        # Invalidate cache
        self._cache.pop(schema.subject, None)
        self._cache_times.pop(schema.subject, None)
        return result
    
    async def validate(self, subject: str, data: Dict, version: int = None) -> bool:
        schema = await self.get_schema(subject, version)
        return schema.validate(data)


# Schema evolution helpers
class SchemaEvolution:
    """Utilities for schema evolution."""
    
    @staticmethod
    def add_field(schema: Dict, field_name: str, field_type: str, 
                  default: Any = None, required: bool = False) -> Dict:
        """Add a field to schema."""
        new_schema = copy.deepcopy(schema)
        
        if "properties" not in new_schema:
            new_schema["properties"] = {}
        
        field_schema = {"type": field_type}
        if default is not None:
            field_schema["default"] = default
        
        new_schema["properties"][field_name] = field_schema
        
        if required:
            required = new_schema.get("required", [])
            if field_name not in required:
                required.append(field_name)
            new_schema["required"] = required
        
        return new_schema
    
    @staticmethod
    def remove_field(schema: Dict, field_name: str) -> Dict:
        """Remove a field from schema (creates new version)."""
        new_schema = copy.deepcopy(schema)
        
        if "properties" in new_schema:
            new_schema["properties"].pop(field_name, None)
        
        if "required" in new_schema:
            new_schema["required"] = [
                f for f in new_schema["required"] if f != field_name
            ]
        
        return new_schema
    
    @staticmethod
    def change_field_type(schema: Dict, field_name: str, new_type: str) -> Dict:
        """Change field type."""
        new_schema = copy.deepcopy(schema)
        
        if "properties" in new_schema and field_name in new_schema["properties"]:
            new_schema["properties"][field_name]["type"] = new_type
        
        return new_schema
    
    @staticmethod
    def make_optional(schema: Dict, field_name: str) -> Dict:
        """Make a required field optional."""
        new_schema = copy.deepcopy(schema)
        
        if "required" in new_schema:
            new_schema["required"] = [
                f for f in new_schema["required"] if f != field_name
            ]
        
        if "properties" in new_schema and field_name in new_schema["properties"]:
            new_schema["properties"][field_name]["default"] = None
        
        return new_schema
    
    @staticmethod
    def make_required(schema: Dict, field_name: str) -> Dict:
        """Make an optional field required."""
        new_schema = copy.deepcopy(schema)
        
        if "required" not in new_schema:
            new_schema["required"] = []
        
        if field_name not in new_schema["required"]:
            new_schema["required"].append(field_name)
        
        return new_schema


# Schema builder for fluent API
class SchemaBuilder:
    """Fluent schema builder."""
    
    def __init__(self, title: str = "", description: str = ""):
        self._schema = {
            "type": "object",
            "title": title,
            "description": description,
            "properties": {},
            "required": [],
        }
    
    def field(self, name: str, field_type: str, 
              description: str = "", default: Any = None,
              required: bool = False, **kwargs) -> "SchemaBuilder":
        """Add a field."""
        field_schema = {"type": field_type, "description": description}
        
        if default is not None:
            self._schema["properties"][name]["default"] = default
        
        for k, v in kwargs.items():
            if v is not None:
                field_schema[k] = v
        
        if required:
            if "required" not in self._schema:
                self._schema["required"] = []
            if name not in self._schema["required"]:
                self._schema["required"].append(name)
        
        return self
    
    def string(self, name: str, required: bool = False, **kwargs) -> "SchemaBuilder":
        return self.field(name, "string", required=required, **kwargs)
    
    def integer(self, name: str, required: bool = False, **kwargs) -> "SchemaBuilder":
        return self.field(name, "integer", required=required, **kwargs)
    
    def number(self, name: str, required: bool = False, **kwargs) -> "SchemaBuilder":
        return self.field(name, "number", required=required, **kwargs)
    
    def boolean(self, name: str, required: bool = False, **kwargs) -> "SchemaBuilder":
        return self.field(name, "boolean", required=required, **kwargs)
    
    def array(self, name: str, items_type: str = "string", required: bool = False, **kwargs) -> "SchemaBuilder":
        field_schema = {"type": "array", "items": {"type": items_type}}
        if "properties" not in self._schema:
            self._schema["properties"] = {}
        self._schema["properties"][name] = field_schema
        
        if required:
            if "required" not in self._schema:
                self._schema["required"] = []
            if name not in self._schema["required"]:
                self._schema["required"].append(name)
        return self
    
    def object(self, name: str, required: bool = False, **kwargs) -> "SchemaBuilder":
        field_schema = {"type": "object"}
        self._schema["properties"][name] = field_schema
        if required:
            if "required" not in self._schema:
                self._schema["required"] = []
            if name not in self._schema["required"]:
                self._schema["required"].append(name)
        return self
    
    def build(self) -> Dict:
        return copy.deepcopy(self._schema)


# Predefined schemas for common events
class EventSchemas:
    """Predefined schemas for common StatScout events."""
    
    @staticmethod
    def odds_event() -> Dict:
        builder = SchemaBuilder("OddsEvent", "Sports betting odds update")
        return (builder
            .string("event_id", required=True)
            .string("sport", required=True)
            .string("market_type", required=True)
            .string("home_team", required=True)
            .string("away_team", required=True)
            .string("bookmaker", required=True)
            .number("price", required=True)
            .number("point", required=False)
            .string("side", required=True)
            .string("timestamp", required=True)
            .build())
    
    @staticmethod
    def signal_event() -> Dict:
        builder = SchemaBuilder("SignalEvent", "Trading signal")
        return (builder
            .string("signal_id", required=True)
            .string("signal_type", required=True)
            .string("sport", required=True)
            .string("market", required=True)
            .number("edge", required=True)
            .number("confidence", required=True)
            .number("kelly_units", required=True)
            .string("timestamp", required=True)
            .build())
    
    @staticmethod
    def fill_event() -> Dict:
        builder = SchemaBuilder("FillEvent", "Order fill")
        return (builder
            .string("fill_id", required=True)
            .string("order_id", required=True)
            .string("event_id", required=True)
            .number("size", required=True)
            .number("price", required=True)
            .number("fee", required=False)
            .string("timestamp", required=True)
            .build())
    
    @staticmethod
    def risk_event() -> Dict:
        builder = SchemaBuilder("RiskEvent", "Risk alert")
        return (builder
            .string("alert_id", required=True)
            .string("risk_type", required=True)
            .string("severity", required=True)
            .string("message", required=True)
            .string("timestamp", required=True)
            .build())
    
    @staticmethod
    def metric_event() -> Dict:
        builder = SchemaBuilder("MetricEvent", "System metric")
        return (builder
            .string("metric_name", required=True)
            .number("value", required=True)
            .object("tags", required=False)
            .string("timestamp", required=True)
            .build())


# Schema registry factory
def create_schema_registry(backend: str = "memory", **kwargs) -> SchemaRegistry:
    """Create schema registry instance."""
    if backend == "memory":
        return InMemorySchemaRegistry()
    # Could add: postgresql, redis, http, etc.
    raise ValueError(f"Unknown backend: {backend}")


# Global registry instance
default_registry = InMemorySchemaRegistry()


async def get_schema_registry() -> SchemaRegistry:
    """Get global schema registry."""
    return default_registry


# Convenience functions
async def register_schema(schema: Schema) -> Schema:
    return await default_registry.register(schema)


async def get_schema(subject: str, version: int = None) -> Schema:
    return await default_registry.get_schema(subject, version)


async def validate_data(subject: str, data: Dict, version: int = None) -> bool:
    schema = await get_schema(subject, version)
    return schema.validate(data)


# Pre-register common schemas
async def initialize_schemas():
    """Initialize common schemas."""
    for name, schema_func in [
        ("odds_event", EventSchemas.odds_event),
        ("signal_event", EventSchemas.signal_event),
        ("fill_event", EventSchemas.fill_event),
        ("risk_event", EventSchemas.risk_event),
        ("metric_event", EventSchemas.metric_event),
    ]:
        schema = Schema(
            subject=name,
            format="json_schema",
            versions=[SchemaVersion(
                version=1,
                schema=schema_func(),
                created_at=datetime.utcnow(),
                description=f"Auto-generated {name} schema",
            )],
        )
        await default_registry.register(schema)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .stream import Stream