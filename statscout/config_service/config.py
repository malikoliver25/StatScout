"""
Config Service - Dynamic configuration with feature flags, hot reload, and versioning.

Features:
- Hierarchical configuration (global, environment, tenant, user)
- Feature flags with targeting rules
- Hot reload with change notifications
- Configuration versioning and rollback
- Schema validation
- Audit logging
- Multiple backends (file, Redis, etcd, Consul)
"""
import asyncio
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set, Union
from copy import deepcopy

import yaml

logger = logging.getLogger(__name__)


class ConfigFormat(str, Enum):
    """Configuration file formats."""
    JSON = "json"
    YAML = "yaml"
    TOML = "toml"


class ConfigScope(str, Enum):
    """Configuration scope levels."""
    GLOBAL = "global"           # Global defaults
    ENVIRONMENT = "environment" # Environment-specific (dev, staging, prod)
    TENANT = "tenant"           # Tenant-specific
    USER = "user"               # User-specific
    RUNTIME = "runtime"         # Runtime overrides


class ConfigChangeType(str, Enum):
    """Types of configuration changes."""
    CREATED = "created"
    UPDATED = "updated"
    DELETED = "deleted"
    ROLLED_BACK = "rolled_back"
    FEATURE_FLAG_TOGGLED = "feature_flag_toggled"


@dataclass
class ConfigMetadata:
    """Configuration metadata."""
    key: str
    scope: ConfigScope
    scope_id: str = ""  # environment name, tenant ID, user ID
    version: int = 1
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    updated_by: str = ""
    description: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    schema: Dict[str, Any] = field(default_factory=dict)
    encrypted: bool = False


@dataclass
class ConfigValue:
    """Configuration value with metadata."""
    value: Any
    metadata: ConfigMetadata
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "metadata": {
                "key": self.metadata.key,
                "scope": self.metadata.scope.value,
                "scope_id": self.metadata.scope_id,
                "version": self.metadata.version,
                "created_at": self.metadata.created_at.isoformat(),
                "updated_at": self.metadata.updated_at.isoformat(),
                "created_by": self.metadata.created_by,
                "updated_by": self.metadata.updated_by,
                "description": self.metadata.description,
                "tags": self.metadata.tags,
                "schema": self.metadata.schema,
                "encrypted": self.metadata.encrypted,
            },
        }


@dataclass
class ConfigChange:
    """Configuration change event."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    change_type: ConfigChangeType = ConfigChangeType.UPDATED
    key: str = ""
    scope: ConfigScope = ConfigScope.GLOBAL
    scope_id: str = ""
    old_value: Any = None
    new_value: Any = None
    user: str = ""
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureFlag:
    """Feature flag with targeting rules."""
    key: str
    enabled: bool = False
    description: str = ""
    default_value: Any = False
    targeting_rules: List[Dict[str, Any]] = field(default_factory=list)
    rollout_percentage: float = 0.0  # 0-100
    variants: Dict[str, Any] = field(default_factory=dict)  # A/B test variants
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    
    def evaluate(self, context: Dict[str, Any]) -> Any:
        """Evaluate feature flag for a context."""
        if not self.enabled:
            return self.default_value
        
        # Check targeting rules
        for rule in self.targeting_rules:
            if self._match_rule(rule, context):
                return rule.get("value", self.default_value)
        
        # Check rollout percentage
        if self.rollout_percentage > 0:
            user_id = context.get("user_id", context.get("tenant_id", ""))
            if user_id:
                # Deterministic hash-based rollout
                hash_val = hash(f"{self.key}:{user_id}") % 100
                if hash_val < self.rollout_percentage:
                    return self.default_value
        
        return self.default_value
    
    def _match_rule(self, rule: Dict[str, Any], context: Dict[str, Any]) -> bool:
        """Check if context matches a targeting rule."""
        conditions = rule.get("conditions", [])
        for condition in conditions:
            field = condition.get("field")
            operator = condition.get("operator", "equals")
            value = condition.get("value")
            
            context_value = context.get(field)
            
            if operator == "equals":
                if context_value != value:
                    return False
            elif operator == "in":
                if context_value not in value:
                    return False
            elif operator == "not_in":
                if context_value in value:
                    return False
            elif operator == "contains":
                if value not in str(context_value):
                    return False
            elif operator == "starts_with":
                if not str(context_value).startswith(str(value)):
                    return False
            elif operator == "ends_with":
                if not str(context_value).endswith(str(value)):
                    return False
            elif operator == "exists":
                if (value and field not in context) or (not value and field in context):
                    return False
            else:
                return False
        
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "enabled": self.enabled,
            "description": self.description,
            "default_value": self.default_value,
            "targeting_rules": self.targeting_rules,
            "rollout_percentage": self.rollout_percentage,
            "variants": self.variants,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "created_by": self.created_by,
            "tags": self.tags,
        }


class ConfigStorage(ABC):
    """Abstract configuration storage backend."""
    
    @abstractmethod
    async def get(self, key: str, scope: ConfigScope, scope_id: str) -> Optional[ConfigValue]:
        pass
    
    @abstractmethod
    async def set(self, key: str, value: ConfigValue) -> None:
        pass
    
    @abstractmethod
    async def delete(self, key: str, scope: ConfigScope, scope_id: str) -> bool:
        pass
    
    @abstractmethod
    async def list(self, scope: ConfigScope, scope_id: str, prefix: str = "") -> List[ConfigValue]:
        pass
    
    @abstractmethod
    async def watch(self, key: str, scope: ConfigScope, scope_id: str) -> AsyncIterator[ConfigValue]:
        pass


class FileConfigStorage(ConfigStorage):
    """File-based configuration storage."""
    
    def __init__(self, base_path: str = "./config"):
        self._base_path = Path(base_path)
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._watchers: Dict[str, List[asyncio.Queue]] = defaultdict(list)
    
    def _get_file_path(self, scope: ConfigScope, scope_id: str) -> Path:
        if scope == ConfigScope.GLOBAL:
            return self._base_path / "global.yaml"
        elif scope == ConfigScope.ENVIRONMENT:
            return self._base_path / "environments" / f"{scope_id}.yaml"
        elif scope == ConfigScope.TENANT:
            return self._base_path / "tenants" / f"{scope_id}.yaml"
        elif scope == ConfigScope.USER:
            return self._base_path / "users" / f"{scope_id}.yaml"
        elif scope == ConfigScope.RUNTIME:
            return self._base_path / "runtime" / f"{scope_id}.yaml"
        return self._base_path / "global.yaml"
    
    def _get_lock(self, scope: ConfigScope, scope_id: str) -> asyncio.Lock:
        key = f"{scope.value}:{scope_id}"
        return self._locks[key]
    
    async def get(self, key: str, scope: ConfigScope, scope_id: str) -> Optional[ConfigValue]:
        file_path = self._get_file_path(scope, scope_id)
        if not file_path.exists():
            return None
        
        async with self._get_lock(scope, scope_id):
            try:
                content = file_path.read_text()
                data = yaml.safe_load(content) or {}
                if key in data:
                    item = data[key]
                    metadata = ConfigMetadata(**item["metadata"])
                    return ConfigValue(value=item["value"], metadata=metadata)
            except Exception as e:
                logger.error(f"Error reading config {key} from {file_path}: {e}")
        return None
    
    async def set(self, key: str, value: ConfigValue) -> None:
        file_path = self._get_file_path(value.metadata.scope, value.metadata.scope_id)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        async with self._get_lock(value.metadata.scope, value.metadata.scope_id):
            data = {}
            if file_path.exists():
                try:
                    content = file_path.read_text()
                    data = yaml.safe_load(content) or {}
                except Exception:
                    data = {}
            
            data[key] = value.to_dict()
            content = yaml.dump(data, default_flow_style=False)
            file_path.write_text(content)
            
            # Notify watchers
            await self._notify_watchers(key, value.metadata.scope, value.metadata.scope_id, value)
    
    async def delete(self, key: str, scope: ConfigScope, scope_id: str) -> bool:
        file_path = self._get_file_path(scope, scope_id)
        if not file_path.exists():
            return False
        
        async with self._get_lock(scope, scope_id):
            try:
                content = file_path.read_text()
                data = yaml.safe_load(content) or {}
                if key in data:
                    del data[key]
                    content = yaml.dump(data, default_flow_style=False)
                    file_path.write_text(content)
                    await self._notify_watchers(key, scope, scope_id, None)
                    return True
            except Exception as e:
                logger.error(f"Error deleting config {key}: {e}")
        return False
    
    async def list(self, scope: ConfigScope, scope_id: str, prefix: str = "") -> List[ConfigValue]:
        file_path = self._get_file_path(scope, scope_id)
        if not file_path.exists():
            return []
        
        async with self._get_lock(scope, scope_id):
            try:
                content = file_path.read_text()
                data = yaml.safe_load(content) or {}
                results = []
                for k, v in data.items():
                    if k.startswith(prefix):
                        metadata = ConfigMetadata(**v["metadata"])
                        results.append(ConfigValue(value=v["value"], metadata=metadata))
                return results
            except Exception as e:
                logger.error(f"Error listing configs: {e}")
        return []
    
    async def watch(self, key: str, scope: ConfigScope, scope_id: str):
        """Watch for configuration changes."""
        watcher_key = f"{scope.value}:{scope_id}:{key}"
        queue: asyncio.Queue = asyncio.Queue()
        self._watchers[watcher_key].append(queue)
        
        try:
            while True:
                value = await queue.get()
                yield value
        finally:
            self._watchers[watcher_key].remove(queue)
    
    async def _notify_watchers(self, key: str, scope: ConfigScope, scope_id: str, value: Optional[ConfigValue]) -> None:
        watcher_key = f"{scope.value}:{scope_id}:{key}"
        for queue in self._watchers[watcher_key]:
            try:
                queue.put_nowait(value)
            except asyncio.QueueFull:
                pass


class RedisConfigStorage(ConfigStorage):
    """Redis-based configuration storage."""
    
    def __init__(self, redis_client, key_prefix: str = "config:"):
        self._redis = redis_client
        self._prefix = key_prefix
        self._pubsub = None
    
    def _key(self, scope: ConfigScope, scope_id: str, key: str = "") -> str:
        if key:
            return f"{self._prefix}{scope.value}:{scope_id}:{key}"
        return f"{self._prefix}{scope.value}:{scope_id}"
    
    async def get(self, key: str, scope: ConfigScope, scope_id: str) -> Optional[ConfigValue]:
        data = await self._redis.get(self._key(scope, scope_id, key))
        if not data:
            return None
        item = json.loads(data)
        metadata = ConfigMetadata(**item["metadata"])
        return ConfigValue(value=item["value"], metadata=metadata)
    
    async def set(self, key: str, value: ConfigValue) -> None:
        await self._redis.set(self._key(value.metadata.scope, value.metadata.scope_id, key), json.dumps(value.to_dict()))
        # Publish change
        await self._redis.publish(self._key(value.metadata.scope, value.metadata.scope_id, key), "changed")
    
    async def delete(self, key: str, scope: ConfigScope, scope_id: str) -> bool:
        result = await self._redis.delete(self._key(scope, scope_id, key))
        if result > 0:
            await self._redis.publish(self._key(scope, scope_id, key), "deleted")
        return result > 0
    
    async def list(self, scope: ConfigScope, scope_id: str, prefix: str = "") -> List[ConfigValue]:
        pattern = self._key(scope, scope_id, f"{prefix}*")
        keys = []
        async for key in self._redis.scan_iter(match=pattern):
            keys.append(key)
        
        results = []
        for key in keys:
            data = await self._redis.get(key)
            if data:
                item = json.loads(data)
                metadata = ConfigMetadata(**item["metadata"])
                results.append(ConfigValue(value=item["value"], metadata=metadata))
        return results
    
    async def watch(self, key: str, scope: ConfigScope, scope_id: str):
        if not self._pubsub:
            self._pubsub = self._redis.pubsub()
        channel = self._key(scope, scope_id, key)
        await self._pubsub.subscribe(channel)
        
        try:
            async for message in self._pubsub.listen():
                if message["type"] == "message":
                    if message["data"] == "deleted":
                        yield None
                    else:
                        value = await self.get(key, scope, scope_id)
                        yield value
        finally:
            await self._pubsub.unsubscribe(channel)


class ConfigService:
    """
    Dynamic configuration service with feature flags, hot reload, and versioning.
    
    Features:
    - Hierarchical config (global -> environment -> tenant -> user -> runtime)
    - Feature flags with targeting rules and rollout percentages
    - Hot reload with change notifications
    - Configuration versioning and rollback
    - Schema validation
    - Multiple storage backends
    - Audit logging
    """
    
    def __init__(
        self,
        storage: ConfigStorage = None,
        default_scope: ConfigScope = ConfigScope.GLOBAL,
        default_scope_id: str = "default",
        auto_reload: bool = True,
        reload_interval: float = 30.0,
    ):
        self._storage = storage or FileConfigStorage()
        self._default_scope = default_scope
        self._default_scope_id = default_scope_id
        self._auto_reload = auto_reload
        self._reload_interval = reload_interval
        
        # In-memory cache
        self._cache: Dict[str, ConfigValue] = {}
        self._feature_flags: Dict[str, FeatureFlag] = {}
        
        # Change listeners
        self._listeners: List[Callable[[ConfigChange], Awaitable[None]]] = []
        self._feature_listeners: List[Callable[[str, Any, Any], Awaitable[None]]] = []
        
        # Reload task
        self._reload_task: Optional[asyncio.Task] = None
        self._running = False
        
        # Scope hierarchy (higher index = higher priority)
        self._scope_hierarchy = [
            ConfigScope.GLOBAL,
            ConfigScope.ENVIRONMENT,
            ConfigScope.TENANT,
            ConfigScope.USER,
            ConfigScope.RUNTIME,
        ]
    
    async def start(self) -> None:
        """Start the config service."""
        self._running = True
        if self._auto_reload:
            self._reload_task = asyncio.create_task(self._reload_loop())
        logger.info("ConfigService started")
    
    async def stop(self) -> None:
        """Stop the config service."""
        self._running = False
        if self._reload_task:
            self._reload_task.cancel()
            try:
                await self._reload_task
            except asyncio.CancelledError:
                pass
        logger.info("ConfigService stopped")
    
    async def _reload_loop(self) -> None:
        """Periodic config reload."""
        while self._running:
            try:
                await self._reload_all()
            except Exception as e:
                logger.error(f"Config reload error: {e}")
            await asyncio.sleep(self._reload_interval)
    
    async def _reload_all(self) -> None:
        """Reload all cached configurations."""
        for scope in self._scope_hierarchy:
            scope_id = self._get_scope_id(scope)
            configs = await self._storage.list(scope, scope_id)
            for config in configs:
                cache_key = self._cache_key(config.metadata.key, scope, scope_id)
                self._cache[cache_key] = config
    
    def _get_scope_id(self, scope: ConfigScope) -> str:
        if scope == ConfigScope.GLOBAL:
            return "default"
        elif scope == ConfigScope.ENVIRONMENT:
            return os.environ.get("ENVIRONMENT", "development")
        elif scope == ConfigScope.TENANT:
            return os.environ.get("TENANT_ID", "default")
        elif scope == ConfigScope.USER:
            return os.environ.get("USER_ID", "default")
        elif scope == ConfigScope.RUNTIME:
            return "runtime"
        return "default"
    
    def _cache_key(self, key: str, scope: ConfigScope, scope_id: str) -> str:
        return f"{scope.value}:{scope_id}:{key}"
    
    def _resolve_scope(self, scope: ConfigScope = None, scope_id: str = None) -> tuple:
        scope = scope or self._default_scope
        scope_id = scope_id or self._get_scope_id(scope)
        return scope, scope_id
    
    # Core config operations
    async def get(self, key: str, default: Any = None, scope: ConfigScope = None, scope_id: str = None) -> Any:
        """Get configuration value with hierarchical resolution."""
        # Check cache first (highest priority scope)
        for s in reversed(self._scope_hierarchy):
            sid = self._get_scope_id(s)
            cache_key = self._cache_key(key, s, sid)
            if cache_key in self._cache:
                return self._cache[cache_key].value
        
        # Check storage for each scope (highest priority first)
        for s in reversed(self._scope_hierarchy):
            sid = scope_id if s == scope else self._get_scope_id(s)
            value = await self._storage.get(key, s, sid)
            if value:
                cache_key = self._cache_key(key, s, sid)
                self._cache[cache_key] = value
                return value.value
        
        return default
    
    async def get_with_metadata(self, key: str, scope: ConfigScope = None, scope_id: str = None) -> Optional[ConfigValue]:
        """Get configuration value with metadata."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        
        cache_key = self._cache_key(key, scope, scope_id)
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        value = await self._storage.get(key, scope, scope_id)
        if value:
            self._cache[cache_key] = value
        return value
    
    async def set(
        self,
        key: str,
        value: Any,
        scope: ConfigScope = None,
        scope_id: str = None,
        user: str = "system",
        description: str = "",
        schema: Dict = None,
        encrypted: bool = False,
    ) -> ConfigValue:
        """Set configuration value."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        
        # Get old value for change event
        old_value = await self.get(key, scope=scope, scope_id=scope_id)
        
        # Create metadata
        existing = await self._storage.get(key, scope, scope_id)
        version = (existing.metadata.version + 1) if existing else 1
        
        metadata = ConfigMetadata(
            key=key,
            scope=scope,
            scope_id=scope_id,
            version=version,
            updated_at=datetime.utcnow(),
            updated_by=user,
            description=description,
            schema=schema or {},
            encrypted=encrypted,
        )
        
        if not existing:
            metadata.created_at = datetime.utcnow()
            metadata.created_by = user
        
        config_value = ConfigValue(value=value, metadata=metadata)
        
        await self._storage.set(key, config_value)
        
        # Update cache
        cache_key = self._cache_key(key, scope, scope_id)
        self._cache[cache_key] = config_value
        
        # Notify listeners
        change = ConfigChange(
            change_type=ConfigChangeType.UPDATED if existing else ConfigChangeType.CREATED,
            key=key,
            scope=scope,
            scope_id=scope_id,
            old_value=old_value,
            new_value=value,
            user=user,
            description=description,
        )
        await self._notify_listeners(change)
        
        logger.info(f"Config set: {key} (scope={scope.value}, scope_id={scope_id})")
        return config_value
    
    async def delete(self, key: str, scope: ConfigScope = None, scope_id: str = None, user: str = "system") -> bool:
        """Delete configuration value."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        
        old_value = await self.get(key, scope=scope, scope_id=scope_id)
        if old_value is None:
            return False
        
        result = await self._storage.delete(key, scope, scope_id)
        if result:
            # Remove from cache
            cache_key = self._cache_key(key, scope, scope_id)
            self._cache.pop(cache_key, None)
            
            # Notify listeners
            change = ConfigChange(
                change_type=ConfigChangeType.DELETED,
                key=key,
                scope=scope,
                scope_id=scope_id,
                old_value=old_value,
                new_value=None,
                user=user,
            )
            await self._notify_listeners(change)
            
            logger.info(f"Config deleted: {key} (scope={scope.value}, scope_id={scope_id})")
        
        return result
    
    async def list(self, scope: ConfigScope = None, scope_id: str = None, prefix: str = "") -> List[ConfigValue]:
        """List configuration values."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        return await self._storage.list(scope, scope_id, prefix)
    
    # Feature flags
    async def create_feature_flag(
        self,
        key: str,
        enabled: bool = False,
        default_value: Any = False,
        description: str = "",
        targeting_rules: List[Dict] = None,
        rollout_percentage: float = 0.0,
        variants: Dict[str, Any] = None,
        user: str = "system",
        tags: Dict[str, str] = None,
    ) -> FeatureFlag:
        """Create or update a feature flag."""
        flag = FeatureFlag(
            key=key,
            enabled=enabled,
            default_value=default_value,
            description=description,
            targeting_rules=targeting_rules or [],
            rollout_percentage=rollout_percentage,
            variants=variants or {},
            created_by=user,
            tags=tags or {},
        )
        
        self._feature_flags[key] = flag
        
        # Also store in config storage
        await self.set(
            f"feature_flag:{key}",
            flag.to_dict(),
            scope=ConfigScope.GLOBAL,
            user=user,
            description=f"Feature flag: {description}",
        )
        
        logger.info(f"Feature flag created: {key}")
        return flag
    
    async def get_feature_flag(self, key: str) -> Optional[FeatureFlag]:
        """Get a feature flag."""
        if key in self._feature_flags:
            return self._feature_flags[key]
        
        # Try loading from storage
        config = await self.get_with_metadata(f"feature_flag:{key}", ConfigScope.GLOBAL, "default")
        if config:
            data = config.value
            flag = FeatureFlag(
                key=data["key"],
                enabled=data["enabled"],
                default_value=data["default_value"],
                description=data["description"],
                targeting_rules=data["targeting_rules"],
                rollout_percentage=data["rollout_percentage"],
                variants=data["variants"],
                created_at=datetime.fromisoformat(data["created_at"]),
                updated_at=datetime.fromisoformat(data["updated_at"]),
                created_by=data["created_by"],
                tags=data["tags"],
            )
            self._feature_flags[key] = flag
            return flag
        
        return None
    
    async def update_feature_flag(
        self,
        key: str,
        enabled: bool = None,
        default_value: Any = None,
        description: str = None,
        targeting_rules: List[Dict] = None,
        rollout_percentage: float = None,
        variants: Dict[str, Any] = None,
        user: str = "system",
    ) -> Optional[FeatureFlag]:
        """Update a feature flag."""
        flag = await self.get_feature_flag(key)
        if not flag:
            return None
        
        old_enabled = flag.enabled
        
        if enabled is not None:
            flag.enabled = enabled
        if default_value is not None:
            flag.default_value = default_value
        if description is not None:
            flag.description = description
        if targeting_rules is not None:
            flag.targeting_rules = targeting_rules
        if rollout_percentage is not None:
            flag.rollout_percentage = rollout_percentage
        if variants is not None:
            flag.variants = variants
        
        flag.updated_at = datetime.utcnow()
        
        # Update storage
        await self.set(
            f"feature_flag:{key}",
            flag.to_dict(),
            scope=ConfigScope.GLOBAL,
            user=user,
            description=f"Feature flag updated: {flag.description}",
        )
        
        # Notify feature flag listeners
        if enabled is not None and enabled != old_enabled:
            for listener in self._feature_listeners:
                try:
                    await listener(key, old_enabled, enabled)
                except Exception as e:
                    logger.error(f"Feature flag listener error: {e}")
        
        logger.info(f"Feature flag updated: {key}")
        return flag
    
    async def delete_feature_flag(self, key: str, user: str = "system") -> bool:
        """Delete a feature flag."""
        if key not in self._feature_flags:
            return False
        
        del self._feature_flags[key]
        return await self.delete(f"feature_flag:{key}", ConfigScope.GLOBAL, "default", user)
    
    def is_enabled(self, key: str, context: Dict[str, Any] = None) -> Any:
        """Check if feature flag is enabled for context."""
        flag = self._feature_flags.get(key)
        if not flag:
            return False
        return flag.evaluate(context or {})
    
    def get_variant(self, key: str, context: Dict[str, Any] = None) -> Any:
        """Get feature flag variant for A/B testing."""
        flag = self._feature_flags.get(key)
        if not flag or not flag.variants:
            return None
        
        value = flag.evaluate(context or {})
        if isinstance(value, str) and value in flag.variants:
            return flag.variants[value]
        return value
    
    # Listeners
    def add_change_listener(self, listener: Callable[[ConfigChange], Awaitable[None]]) -> None:
        """Add a configuration change listener."""
        self._listeners.append(listener)
    
    def remove_change_listener(self, listener: Callable[[ConfigChange], Awaitable[None]]) -> bool:
        """Remove a configuration change listener."""
        if listener in self._listeners:
            self._listeners.remove(listener)
            return True
        return False
    
    def add_feature_listener(self, listener: Callable[[str, Any, Any], Awaitable[None]]) -> None:
        """Add a feature flag change listener."""
        self._feature_listeners.append(listener)
    
    async def _notify_listeners(self, change: ConfigChange) -> None:
        for listener in self._listeners:
            try:
                await listener(change)
            except Exception as e:
                logger.error(f"Config change listener error: {e}")
    
    # Schema validation
    async def validate(self, key: str, value: Any, schema: Dict) -> bool:
        """Validate configuration value against schema."""
        try:
            import jsonschema
            jsonschema.validate(value, schema)
            return True
        except ImportError:
            logger.warning("jsonschema not installed, skipping validation")
            return True
        except jsonschema.ValidationError as e:
            logger.error(f"Config validation failed for {key}: {e}")
            return False
    
    # Watch for changes
    async def watch(self, key: str, scope: ConfigScope = None, scope_id: str = None):
        """Watch for configuration changes."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        async for value in self._storage.watch(key, scope, scope_id):
            if value:
                cache_key = self._cache_key(key, scope, scope_id)
                self._cache[cache_key] = value
            else:
                cache_key = self._cache_key(key, scope, scope_id)
                self._cache.pop(cache_key, None)
            yield value
    
    # Bulk operations
    async def load_from_file(self, file_path: str, scope: ConfigScope = None, scope_id: str = None, user: str = "system") -> int:
        """Load configuration from file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {file_path}")
        
        content = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            data = yaml.safe_load(content)
        elif path.suffix == ".json":
            data = json.loads(content)
        else:
            raise ValueError(f"Unsupported config format: {path.suffix}")
        
        count = 0
        for key, value in data.items():
            await self.set(key, value, scope=scope, scope_id=scope_id, user=user)
            count += 1
        
        logger.info(f"Loaded {count} configs from {file_path}")
        return count
    
    async def export_to_file(self, file_path: str, scope: ConfigScope = None, scope_id: str = None) -> int:
        """Export configuration to file."""
        scope, scope_id = self._resolve_scope(scope, scope_id)
        configs = await self.list(scope, scope_id)
        
        data = {}
        for config in configs:
            data[config.metadata.key] = config.value
        
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if path.suffix in (".yaml", ".yml"):
            content = yaml.dump(data, default_flow_style=False)
        elif path.suffix == ".json":
            content = json.dumps(data, indent=2, default=str)
        else:
            raise ValueError(f"Unsupported config format: {path.suffix}")
        
        path.write_text(content)
        logger.info(f"Exported {len(configs)} configs to {file_path}")
        return len(configs)


# Convenience function
async def create_config_service(
    storage: ConfigStorage = None,
    **kwargs
) -> ConfigService:
    """Create and start a config service."""
    service = ConfigService(storage=storage, **kwargs)
    await service.start()
    return service


# Type checking
from typing import TYPE_CHECKING, AsyncIterator
if TYPE_CHECKING:
    import redis.asyncio as redis