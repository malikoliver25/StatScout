"""
Secrets Manager - Vault-like secret storage with rotation, audit, and dynamic secrets.

Features:
- Secure secret storage with encryption
- Secret versioning and rotation
- Audit logging for all secret operations
- Dynamic secret generation (database credentials, API keys)
- TTL-based automatic expiration
- Access policies and permissions
- Integration with existing config system
"""
import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set
from collections import defaultdict

import cryptography.fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


logger = logging.getLogger(__name__)


class SecretType(str, Enum):
    """Types of secrets."""
    STATIC = "static"           # User-provided static secret
    GENERATED = "generated"     # Auto-generated secret (API key, password)
    DYNAMIC = "dynamic"         # Dynamic secret (DB creds, cloud tokens)
    CERTIFICATE = "certificate" # TLS certificate/key pair
    SSH_KEY = "ssh_key"         # SSH key pair


class SecretStatus(str, Enum):
    """Secret status."""
    ACTIVE = "active"
    EXPIRED = "expired"
    REVOKED = "revoked"
    PENDING_ROTATION = "pending_rotation"
    ROTATING = "rotating"


class AuditAction(str, Enum):
    """Audit log actions."""
    CREATE = "create"
    READ = "read"
    UPDATE = "update"
    DELETE = "delete"
    ROTATE = "rotate"
    ACCESS = "access"
    GENERATE = "generate"
    EXPIRE = "expire"
    REVOKE = "revoke"


@dataclass
class SecretMetadata:
    """Secret metadata (non-sensitive)."""
    name: str
    secret_type: SecretType
    status: SecretStatus = SecretStatus.ACTIVE
    version: int = 1
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    rotation_interval: Optional[timedelta] = None
    last_rotated_at: Optional[datetime] = None
    next_rotation_at: Optional[datetime] = None
    tags: Dict[str, str] = field(default_factory=dict)
    description: str = ""
    owner: str = ""
    access_policies: List[str] = field(default_factory=list)  # Policy names
    ttl_seconds: Optional[int] = None


@dataclass
class SecretVersion:
    """A version of a secret."""
    version: int
    value: bytes
    created_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Secret:
    """Complete secret with metadata and versions."""
    metadata: SecretMetadata
    versions: List[SecretVersion] = field(default_factory=list)
    current_version: int = 1
    
    def get_current_value(self) -> Optional[bytes]:
        """Get current secret value."""
        for v in self.versions:
            if v.version == self.current_version:
                return v.value
        return None
    
    def get_version(self, version: int) -> Optional[SecretVersion]:
        """Get specific version."""
        for v in self.versions:
            if v.version == version:
                return v
        return None


@dataclass
class AuditEntry:
    """Audit log entry."""
    id: str
    timestamp: datetime
    action: AuditAction
    secret_name: str
    user: str
    version: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)
    ip_address: str = ""
    user_agent: str = ""
    success: bool = True
    error_message: str = ""


@dataclass
class DynamicSecretConfig:
    """Configuration for dynamic secret generation."""
    secret_type: SecretType
    generator: Callable[[], Awaitable[Dict[str, Any]]]
    ttl: timedelta
    revoke_on_read: bool = False
    max_uses: Optional[int] = None


class EncryptionProvider(ABC):
    """Abstract encryption provider."""
    
    @abstractmethod
    def encrypt(self, data: bytes) -> bytes:
        pass
    
    @abstractmethod
    def decrypt(self, data: bytes) -> bytes:
        pass


class FernetEncryptionProvider(EncryptionProvider):
    """Fernet-based encryption provider."""
    
    def __init__(self, key: bytes = None):
        if key is None:
            # Generate key from environment or create new
            env_key = os.environ.get("SECRETS_ENCRYPTION_KEY")
            if env_key:
                key = base64.urlsafe_b64decode(env_key)
            else:
                key = Fernet.generate_key()
                logger.warning("Using ephemeral encryption key. Set SECRETS_ENCRYPTION_KEY for persistence.")
        
        self._fernet = cryptography.fernet.Fernet(key)
    
    def encrypt(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)
    
    def decrypt(self, data: bytes) -> bytes:
        return self._fernet.decrypt(data)
    
    @classmethod
    def generate_key(cls) -> bytes:
        return Fernet.generate_key()
    
    @classmethod
    def derive_key_from_password(cls, password: str, salt: bytes = None) -> bytes:
        if salt is None:
            salt = secrets.token_bytes(16)
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        return key


class SecretStorage(ABC):
    """Abstract secret storage backend."""
    
    @abstractmethod
    async def put(self, name: str, secret: Secret) -> None:
        pass
    
    @abstractmethod
    async def get(self, name: str) -> Optional[Secret]:
        pass
    
    @abstractmethod
    async def delete(self, name: str) -> bool:
        pass
    
    @abstractmethod
    async def list(self, prefix: str = "") -> List[str]:
        pass
    
    @abstractmethod
    async def exists(self, name: str) -> bool:
        pass


class InMemorySecretStorage(SecretStorage):
    """In-memory secret storage for development/testing."""
    
    def __init__(self):
        self._secrets: Dict[str, Secret] = {}
        self._lock = asyncio.Lock()
    
    async def put(self, name: str, secret: Secret) -> None:
        async with self._lock:
            self._secrets[name] = secret
    
    async def get(self, name: str) -> Optional[Secret]:
        async with self._lock:
            return self._secrets.get(name)
    
    async def delete(self, name: str) -> bool:
        async with self._lock:
            if name in self._secrets:
                del self._secrets[name]
                return True
            return False
    
    async def list(self, prefix: str = "") -> List[str]:
        async with self._lock:
            return [k for k in self._secrets.keys() if k.startswith(prefix)]
    
    async def exists(self, name: str) -> bool:
        async with self._lock:
            return name in self._secrets


class RedisSecretStorage(SecretStorage):
    """Redis-based secret storage for production."""
    
    def __init__(self, redis_client, key_prefix: str = "secrets:"):
        self._redis = redis_client
        self._prefix = key_prefix
    
    def _key(self, name: str) -> str:
        return f"{self._prefix}{name}"
    
    async def put(self, name: str, secret: Secret) -> None:
        data = {
            "metadata": {
                "name": secret.metadata.name,
                "secret_type": secret.metadata.secret_type.value,
                "status": secret.metadata.status.value,
                "version": secret.metadata.version,
                "created_at": secret.metadata.created_at.isoformat(),
                "updated_at": secret.metadata.updated_at.isoformat(),
                "expires_at": secret.metadata.expires_at.isoformat() if secret.metadata.expires_at else None,
                "rotation_interval": secret.metadata.rotation_interval.total_seconds() if secret.metadata.rotation_interval else None,
                "last_rotated_at": secret.metadata.last_rotated_at.isoformat() if secret.metadata.last_rotated_at else None,
                "next_rotation_at": secret.metadata.next_rotation_at.isoformat() if secret.metadata.next_rotation_at else None,
                "tags": secret.metadata.tags,
                "description": secret.metadata.description,
                "owner": secret.metadata.owner,
                "access_policies": secret.metadata.access_policies,
                "ttl_seconds": secret.metadata.ttl_seconds,
            },
            "versions": [
                {
                    "version": v.version,
                    "value": base64.b64encode(v.value).decode(),
                    "created_at": v.created_at.isoformat(),
                    "created_by": v.created_by,
                    "metadata": v.metadata,
                }
                for v in secret.versions
            ],
            "current_version": secret.current_version,
        }
        await self._redis.set(self._key(name), json.dumps(data))
    
    async def get(self, name: str) -> Optional[Secret]:
        data = await self._redis.get(self._key(name))
        if not data:
            return None
        
        d = json.loads(data)
        metadata = SecretMetadata(
            name=d["metadata"]["name"],
            secret_type=SecretType(d["metadata"]["secret_type"]),
            status=SecretStatus(d["metadata"]["status"]),
            version=d["metadata"]["version"],
            created_at=datetime.fromisoformat(d["metadata"]["created_at"]),
            updated_at=datetime.fromisoformat(d["metadata"]["updated_at"]),
            expires_at=datetime.fromisoformat(d["metadata"]["expires_at"]) if d["metadata"]["expires_at"] else None,
            rotation_interval=timedelta(seconds=d["metadata"]["rotation_interval"]) if d["metadata"]["rotation_interval"] else None,
            last_rotated_at=datetime.fromisoformat(d["metadata"]["last_rotated_at"]) if d["metadata"]["last_rotated_at"] else None,
            next_rotation_at=datetime.fromisoformat(d["metadata"]["next_rotation_at"]) if d["metadata"]["next_rotation_at"] else None,
            tags=d["metadata"]["tags"],
            description=d["metadata"]["description"],
            owner=d["metadata"]["owner"],
            access_policies=d["metadata"]["access_policies"],
            ttl_seconds=d["metadata"]["ttl_seconds"],
        )
        
        versions = [
            SecretVersion(
                version=v["version"],
                value=base64.b64decode(v["value"]),
                created_at=datetime.fromisoformat(v["created_at"]),
                created_by=v["created_by"],
                metadata=v["metadata"],
            )
            for v in d["versions"]
        ]
        
        return Secret(metadata=metadata, versions=versions, current_version=d["current_version"])
    
    async def delete(self, name: str) -> bool:
        result = await self._redis.delete(self._key(name))
        return result > 0
    
    async def list(self, prefix: str = "") -> List[str]:
        pattern = f"{self._prefix}{prefix}*"
        keys = []
        async for key in self._redis.scan_iter(match=pattern):
            keys.append(key.decode().replace(self._prefix, ""))
        return keys
    
    async def exists(self, name: str) -> bool:
        return await self._redis.exists(self._key(name)) > 0


class AuditLogger:
    """Audit logger for secret operations."""
    
    def __init__(self, storage: SecretStorage = None):
        self._storage = storage
        self._entries: List[AuditEntry] = []
        self._lock = asyncio.Lock()
        self._handlers: List[Callable[[AuditEntry], Awaitable[None]]] = []
    
    def add_handler(self, handler: Callable[[AuditEntry], Awaitable[None]]) -> None:
        """Add an async handler for audit entries."""
        self._handlers.append(handler)
    
    async def log(self, entry: AuditEntry) -> None:
        """Log an audit entry."""
        async with self._lock:
            self._entries.append(entry)
        
        # Call handlers
        for handler in self._handlers:
            try:
                await handler(entry)
            except Exception as e:
                logger.error(f"Audit handler error: {e}")
    
    async def log_action(
        self,
        action: AuditAction,
        secret_name: str,
        user: str,
        version: int = None,
        details: Dict = None,
        ip_address: str = "",
        user_agent: str = "",
        success: bool = True,
        error_message: str = "",
    ) -> AuditEntry:
        """Create and log an audit entry."""
        entry = AuditEntry(
            id=str(uuid.uuid4()),
            timestamp=datetime.utcnow(),
            action=action,
            secret_name=secret_name,
            user=user,
            version=version,
            details=details or {},
            ip_address=ip_address,
            user_agent=user_agent,
            success=success,
            error_message=error_message,
        )
        await self.log(entry)
        return entry
    
    def get_entries(
        self,
        secret_name: str = None,
        user: str = None,
        action: AuditAction = None,
        since: datetime = None,
        limit: int = 100,
    ) -> List[AuditEntry]:
        """Get audit entries with filters."""
        entries = self._entries
        
        if secret_name:
            entries = [e for e in entries if e.secret_name == secret_name]
        if user:
            entries = [e for e in entries if e.user == user]
        if action:
            entries = [e for e in entries if e.action == action]
        if since:
            entries = [e for e in entries if e.timestamp >= since]
        
        return sorted(entries, key=lambda e: e.timestamp, reverse=True)[:limit]


class SecretsManager:
    """
    Vault-like secrets manager with rotation, audit, and dynamic secrets.
    
    Features:
    - Encrypted secret storage (memory or Redis)
    - Versioned secrets with rotation
    - Dynamic secret generation (DB creds, API keys)
    - Full audit logging
    - TTL-based expiration
    - Access policies
    """
    
    def __init__(
        self,
        storage: SecretStorage = None,
        encryption: EncryptionProvider = None,
        audit_logger: AuditLogger = None,
        default_ttl: timedelta = timedelta(days=90),
        default_rotation_interval: timedelta = timedelta(days=30),
    ):
        self._storage = storage or InMemorySecretStorage()
        self._encryption = encryption or FernetEncryptionProvider()
        self._audit = audit_logger or AuditLogger(self._storage)
        self._default_ttl = default_ttl
        self._default_rotation_interval = default_rotation_interval
        
        # Dynamic secret generators
        self._dynamic_generators: Dict[str, DynamicSecretConfig] = {}
        
        # Access policies
        self._policies: Dict[str, Dict] = {}
        
        # Rotation task
        self._rotation_task: Optional[asyncio.Task] = None
        self._running = False
    
    async def start(self) -> None:
        """Start background tasks."""
        self._running = True
        self._rotation_task = asyncio.create_task(self._rotation_loop())
        logger.info("SecretsManager started")
    
    async def stop(self) -> None:
        """Stop background tasks."""
        self._running = False
        if self._rotation_task:
            self._rotation_task.cancel()
            try:
                await self._rotation_task
            except asyncio.CancelledError:
                pass
        logger.info("SecretsManager stopped")
    
    async def _rotation_loop(self) -> None:
        """Background rotation checker."""
        while self._running:
            try:
                await self._check_rotations()
            except Exception as e:
                logger.error(f"Rotation check error: {e}")
            await asyncio.sleep(3600)  # Check every hour
    
    async def _check_rotations(self) -> None:
        """Check and rotate secrets that need rotation."""
        secret_names = await self._storage.list()
        for name in secret_names:
            secret = await self._storage.get(name)
            if secret and secret.metadata.next_rotation_at:
                if datetime.utcnow() >= secret.metadata.next_rotation_at:
                    if secret.metadata.status == SecretStatus.ACTIVE:
                        await self.rotate_secret(name, user="system_rotation")
    
    # Policy management
    def add_policy(self, name: str, policy: Dict) -> None:
        """Add an access policy."""
        self._policies[name] = policy
    
    def check_policy(self, policy_name: str, user: str, action: str) -> bool:
        """Check if user has permission for action under policy."""
        policy = self._policies.get(policy_name)
        if not policy:
            return False
        
        # Simple policy: { "users": ["user1", "user2"], "actions": ["read", "write"] }
        allowed_users = policy.get("users", [])
        allowed_actions = policy.get("actions", [])
        
        if "*" in allowed_users or user in allowed_users:
            if "*" in allowed_actions or action in allowed_actions:
                return True
        
        return False
    
    # Secret operations
    async def create_secret(
        self,
        name: str,
        value: bytes,
        secret_type: SecretType = SecretType.STATIC,
        user: str = "system",
        description: str = "",
        tags: Dict[str, str] = None,
        ttl: timedelta = None,
        rotation_interval: timedelta = None,
        owner: str = "",
        access_policies: List[str] = None,
    ) -> Secret:
        """Create a new secret."""
        # Check if exists
        if await self._storage.exists(name):
            raise ValueError(f"Secret '{name}' already exists")
        
        now = datetime.utcnow()
        ttl = ttl or self._default_ttl
        rotation_interval = rotation_interval or self._default_rotation_interval
        
        metadata = SecretMetadata(
            name=name,
            secret_type=secret_type,
            status=SecretStatus.ACTIVE,
            version=1,
            created_at=now,
            updated_at=now,
            expires_at=now + ttl if ttl else None,
            rotation_interval=rotation_interval,
            next_rotation_at=now + rotation_interval if rotation_interval else None,
            tags=tags or {},
            description=description,
            owner=owner or user,
            access_policies=access_policies or [],
            ttl_seconds=int(ttl.total_seconds()) if ttl else None,
        )
        
        # Encrypt value
        encrypted_value = self._encryption.encrypt(value)
        
        version = SecretVersion(
            version=1,
            value=encrypted_value,
            created_at=now,
            created_by=user,
        )
        
        secret = Secret(
            metadata=metadata,
            versions=[version],
            current_version=1,
        )
        
        await self._storage.put(name, secret)
        await self._audit.log_action(
            AuditAction.CREATE, name, user, version=1,
            details={"secret_type": secret_type.value, "description": description}
        )
        
        logger.info(f"Created secret '{name}' (type: {secret_type.value})")
        return secret
    
    async def get_secret(
        self,
        name: str,
        user: str = "system",
        version: int = None,
        decrypt: bool = True,
    ) -> Optional[bytes]:
        """Get a secret value."""
        secret = await self._storage.get(name)
        if not secret:
            await self._audit.log_action(
                AuditAction.READ, name, user, success=False,
                error_message="Secret not found"
            )
            return None
        
        # Check expiration
        if secret.metadata.expires_at and datetime.utcnow() > secret.metadata.expires_at:
            secret.metadata.status = SecretStatus.EXPIRED
            await self._storage.put(name, secret)
            await self._audit.log_action(
                AuditAction.READ, name, user, success=False,
                error_message="Secret expired"
            )
            return None
        
        # Check status
        if secret.metadata.status != SecretStatus.ACTIVE:
            await self._audit.log_action(
                AuditAction.READ, name, user, success=False,
                error_message=f"Secret status: {secret.metadata.status.value}"
            )
            return None
        
        # Get version
        ver = version or secret.current_version
        secret_version = secret.get_version(ver)
        if not secret_version:
            await self._audit.log_action(
                AuditAction.READ, name, user, version=ver, success=False,
                error_message="Version not found"
            )
            return None
        
        value = secret_version.value
        if decrypt:
            value = self._encryption.decrypt(value)
        
        await self._audit.log_action(
            AuditAction.ACCESS, name, user, version=ver
        )
        
        return value
    
    async def get_secret_metadata(self, name: str) -> Optional[SecretMetadata]:
        """Get secret metadata without the value."""
        secret = await self._storage.get(name)
        return secret.metadata if secret else None
    
    async def update_secret(
        self,
        name: str,
        value: bytes,
        user: str = "system",
        description: str = "",
    ) -> Secret:
        """Update a secret (creates new version)."""
        secret = await self._storage.get(name)
        if not secret:
            raise ValueError(f"Secret '{name}' not found")
        
        if secret.metadata.status != SecretStatus.ACTIVE:
            raise ValueError(f"Secret '{name}' is not active")
        
        now = datetime.utcnow()
        new_version = secret.metadata.version + 1
        
        # Encrypt value
        encrypted_value = self._encryption.encrypt(value)
        
        version = SecretVersion(
            version=new_version,
            value=encrypted_value,
            created_at=now,
            created_by=user,
        )
        
        secret.versions.append(version)
        secret.current_version = new_version
        secret.metadata.version = new_version
        secret.metadata.updated_at = now
        
        if description:
            secret.metadata.description = description
        
        await self._storage.put(name, secret)
        await self._audit.log_action(
            AuditAction.UPDATE, name, user, version=new_version,
            details={"description": description}
        )
        
        logger.info(f"Updated secret '{name}' to version {new_version}")
        return secret
    
    async def delete_secret(self, name: str, user: str = "system") -> bool:
        """Delete a secret."""
        secret = await self._storage.get(name)
        if not secret:
            return False
        
        await self._storage.delete(name)
        await self._audit.log_action(
            AuditAction.DELETE, name, user
        )
        
        logger.info(f"Deleted secret '{name}'")
        return True
    
    async def rotate_secret(
        self,
        name: str,
        user: str = "system",
        new_value: bytes = None,
    ) -> Secret:
        """Rotate a secret."""
        secret = await self._storage.get(name)
        if not secret:
            raise ValueError(f"Secret '{name}' not found")
        
        if secret.metadata.status != SecretStatus.ACTIVE:
            raise ValueError(f"Secret '{name}' is not active")
        
        secret.metadata.status = SecretStatus.ROTATING
        await self._storage.put(name, secret)
        
        now = datetime.utcnow()
        new_version = secret.metadata.version + 1
        
        if new_value is None:
            # Auto-generate based on type
            new_value = await self._generate_secret_value(secret.metadata.secret_type)
        
        encrypted_value = self._encryption.encrypt(new_value)
        
        version = SecretVersion(
            version=new_version,
            value=encrypted_value,
            created_at=now,
            created_by=user,
            metadata={"rotated": True, "previous_version": secret.current_version},
        )
        
        secret.versions.append(version)
        secret.current_version = new_version
        secret.metadata.version = new_version
        secret.metadata.updated_at = now
        secret.metadata.last_rotated_at = now
        secret.metadata.next_rotation_at = (
            now + secret.metadata.rotation_interval 
            if secret.metadata.rotation_interval else None
        )
        secret.metadata.status = SecretStatus.ACTIVE
        
        await self._storage.put(name, secret)
        await self._audit.log_action(
            AuditAction.ROTATE, name, user, version=new_version,
            details={"auto_generated": new_value is None}
        )
        
        logger.info(f"Rotated secret '{name}' to version {new_version}")
        return secret
    
    async def _generate_secret_value(self, secret_type: SecretType) -> bytes:
        """Generate a secret value based on type."""
        if secret_type == SecretType.GENERATED:
            return secrets.token_bytes(32)
        elif secret_type == SecretType.STATIC:
            return secrets.token_bytes(32)
        return secrets.token_bytes(32)
    
    async def revoke_secret(self, name: str, user: str = "system") -> bool:
        """Revoke a secret."""
        secret = await self._storage.get(name)
        if not secret:
            return False
        
        secret.metadata.status = SecretStatus.REVOKED
        secret.metadata.updated_at = datetime.utcnow()
        
        await self._storage.put(name, secret)
        await self._audit.log_action(
            AuditAction.REVOKE, name, user
        )
        
        logger.info(f"Revoked secret '{name}'")
        return True
    
    async def list_secrets(self, prefix: str = "") -> List[SecretMetadata]:
        """List secret metadata."""
        names = await self._storage.list(prefix)
        results = []
        for name in names:
            secret = await self._storage.get(name)
            if secret:
                results.append(secret.metadata)
        return results
    
    # Dynamic secrets
    def register_dynamic_generator(self, config: DynamicSecretConfig) -> None:
        """Register a dynamic secret generator."""
        self._dynamic_generators[config.secret_type.value] = config
    
    async def generate_dynamic_secret(
        self,
        secret_type: SecretType,
        user: str = "system",
        ttl: timedelta = None,
    ) -> Dict[str, Any]:
        """Generate a dynamic secret."""
        config = self._dynamic_generators.get(secret_type.value)
        if not config:
            raise ValueError(f"No generator for secret type: {secret_type.value}")
        
        # Generate the secret
        generated = await config.generator()
        
        # Create secret entry
        name = f"dynamic/{secret_type.value}/{uuid.uuid4().hex[:8]}"
        ttl = ttl or config.ttl
        
        await self.create_secret(
            name=name,
            value=json.dumps(generated).encode(),
            secret_type=secret_type,
            user=user,
            description=f"Dynamic {secret_type.value} secret",
            ttl=ttl,
            rotation_interval=None,  # Dynamic secrets don't rotate
        )
        
        await self._audit.log_action(
            AuditAction.GENERATE, name, user,
            details={"secret_type": secret_type.value}
        )
        
        return {"name": name, "value": generated, "ttl_seconds": int(ttl.total_seconds())}
    
    # Audit
    def get_audit_log(
        self,
        secret_name: str = None,
        user: str = None,
        action: AuditAction = None,
        since: datetime = None,
        limit: int = 100,
    ) -> List[AuditEntry]:
        """Get audit log entries."""
        return self._audit.get_entries(secret_name, user, action, since, limit)
    
    # Convenience methods
    async def get_secret_string(self, name: str, user: str = "system") -> Optional[str]:
        """Get secret as string."""
        value = await self.get_secret(name, user)
        return value.decode() if value else None
    
    async def create_secret_string(
        self,
        name: str,
        value: str,
        **kwargs
    ) -> Secret:
        """Create secret from string."""
        return await self.create_secret(name, value.encode(), **kwargs)
    
    async def update_secret_string(
        self,
        name: str,
        value: str,
        **kwargs
    ) -> Secret:
        """Update secret from string."""
        return await self.update_secret(name, value.encode(), **kwargs)


# Built-in dynamic secret generators
async def generate_database_credentials() -> Dict[str, Any]:
    """Generate database credentials."""
    return {
        "username": f"user_{secrets.token_hex(8)}",
        "password": secrets.token_urlsafe(32),
        "host": "localhost",
        "port": 5432,
        "database": "app",
    }


async def generate_api_key() -> Dict[str, Any]:
    """Generate API key."""
    return {
        "api_key": f"sk_{secrets.token_urlsafe(32)}",
        "key_id": secrets.token_hex(16),
    }


async def generate_jwt_secret() -> Dict[str, Any]:
    """Generate JWT secret."""
    return {
        "secret": secrets.token_urlsafe(64),
        "algorithm": "HS256",
    }


# Convenience function
async def create_secrets_manager(
    storage: SecretStorage = None,
    encryption: EncryptionProvider = None,
    **kwargs
) -> SecretsManager:
    """Create and start a secrets manager."""
    manager = SecretsManager(storage=storage, encryption=encryption, **kwargs)
    await manager.start()
    
    # Register built-in generators
    manager.register_dynamic_generator(DynamicSecretConfig(
        secret_type=SecretType.DYNAMIC,
        generator=generate_database_credentials,
        ttl=timedelta(hours=1),
    ))
    manager.register_dynamic_generator(DynamicSecretConfig(
        secret_type=SecretType.GENERATED,
        generator=generate_api_key,
        ttl=timedelta(days=30),
    ))
    manager.register_dynamic_generator(DynamicSecretConfig(
        secret_type=SecretType.GENERATED,
        generator=generate_jwt_secret,
        ttl=timedelta(days=90),
    ))
    
    return manager


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import redis.asyncio as redis