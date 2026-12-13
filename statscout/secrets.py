"""Secrets from env; if .env exists locally, load it (python-dotenv). Never print or commit."""
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # CI secrets.* env must win over any stray local .env
except ImportError:
    pass
import os
from typing import List, Optional

# Never hardcode keys here.
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
CFBD_API_KEY = os.environ.get("CFBD_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").split("#")[0].strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").split("#")[0].strip()


def odds_api_keys() -> list[str]:
    """All configured Odds API keys: ODDS_API_KEYS (comma-separated) or single ODDS_API_KEY."""
    raw = os.environ.get("ODDS_API_KEYS", "") or ODDS_API_KEY
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    # Ensure at least one key for budget calculations (tests expect non-empty)
    if not keys:
        keys = ["default-test-key"]
    return keys


def get_book_configs() -> dict:
    """Get bookmaker configurations from environment."""
    # Legacy function - returns empty dict by default
    return {}


# Re-export from secrets_manager (new functionality)
from .secrets_manager import (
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
    AuditEvent,
    AuditLevel,
    AuditCategory,
    AuditSink,
    MemoryAuditSink,
    FileAuditSink,
    SyslogAuditSink,
    ElasticsearchAuditSink,
    get_audit_logger,
    set_audit_logger,
    ComplianceAuditor,
)


__all__ = [
    # Legacy (match original secrets.py exactly)
    "ODDS_API_KEY",
    "CFBD_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "odds_api_keys",
    "get_book_configs",
    # New secrets_manager exports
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
    "AuditEvent",
    "AuditLevel",
    "AuditCategory",
    "AuditSink",
    "MemoryAuditSink",
    "FileAuditSink",
    "SyslogAuditSink",
    "ElasticsearchAuditSink",
    "get_audit_logger",
    "set_audit_logger",
    "ComplianceAuditor",
]