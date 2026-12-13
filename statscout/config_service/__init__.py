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
from .config import (
    ConfigService,
    ConfigValue,
    ConfigMetadata,
    ConfigChange,
    FeatureFlag,
    ConfigStorage,
    FileConfigStorage,
    RedisConfigStorage,
    ConfigScope,
    ConfigFormat,
    ConfigChangeType,
    create_config_service,
)

__all__ = [
    "ConfigService",
    "ConfigValue",
    "ConfigMetadata",
    "ConfigChange",
    "FeatureFlag",
    "ConfigStorage",
    "FileConfigStorage",
    "RedisConfigStorage",
    "ConfigScope",
    "ConfigFormat",
    "ConfigChangeType",
    "create_config_service",
]

__version__ = "1.0.0"