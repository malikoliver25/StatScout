"""
Secrets Manager - Vault-like secret storage with rotation, audit, and dynamic secrets.

Features:
- Secure secret storage with encryption
- Secret versioning and rotation
- Audit logging for all secret operations
- Dynamic secret generation (database credentials, API keys)
- TTL-based automatic expiration
- Access policies and permissions
- Rotation policies and scheduling
- Compliance-ready audit trails
"""
from .secrets import (
    SecretsManager,
    Secret,
    SecretMetadata,
    SecretVersion,
    SecretType,
    SecretStatus,
    AuditAction,
    AuditEntry,
    DynamicSecretConfig,
    EncryptionProvider,
    FernetEncryptionProvider,
    SecretStorage,
    InMemorySecretStorage,
    RedisSecretStorage,
    AuditLogger,
    create_secrets_manager,
    generate_database_credentials,
    generate_api_key,
    generate_jwt_secret,
)

from .rotation import (
    RotationPolicy,
    RotationStrategy,
    RotationStatus,
    RotationJob,
    RotationExecutor,
    DefaultRotationExecutor,
    RotationScheduler,
    create_standard_rotation_policy,
    create_usage_based_policy,
    create_high_security_policy,
)

from .audit import (
    AuditEvent,
    AuditLevel,
    AuditCategory,
    AuditSink,
    MemoryAuditSink,
    FileAuditSink,
    SyslogAuditSink,
    ElasticsearchAuditSink,
    AuditLogger,
    get_audit_logger,
    set_audit_logger,
    ComplianceAuditor,
)

__all__ = [
    # Secrets
    "SecretsManager",
    "Secret",
    "SecretMetadata",
    "SecretVersion",
    "SecretType",
    "SecretStatus",
    "AuditAction",
    "AuditEntry",
    "DynamicSecretConfig",
    "EncryptionProvider",
    "FernetEncryptionProvider",
    "SecretStorage",
    "InMemorySecretStorage",
    "RedisSecretStorage",
    "AuditLogger",
    "create_secrets_manager",
    "generate_database_credentials",
    "generate_api_key",
    "generate_jwt_secret",
    # Rotation
    "RotationPolicy",
    "RotationStrategy",
    "RotationStatus",
    "RotationJob",
    "RotationExecutor",
    "DefaultRotationExecutor",
    "RotationScheduler",
    "create_standard_rotation_policy",
    "create_usage_based_policy",
    "create_high_security_policy",
    # Audit
    "AuditEvent",
    "AuditLevel",
    "AuditCategory",
    "AuditSink",
    "MemoryAuditSink",
    "FileAuditSink",
    "SyslogAuditSink",
    "ElasticsearchAuditSink",
    "AuditLogger",
    "get_audit_logger",
    "set_audit_logger",
    "ComplianceAuditor",
]

__version__ = "1.0.0"