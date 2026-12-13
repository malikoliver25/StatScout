"""
Secret Audit - Comprehensive audit logging for secrets operations.
"""
import asyncio
import json
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, AsyncIterator
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


class AuditLevel(str, Enum):
    """Audit log levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AuditCategory(str, Enum):
    """Audit event categories."""
    SECRET_LIFECYCLE = "secret_lifecycle"    # Create, update, delete, rotate
    SECRET_ACCESS = "secret_access"          # Read, list
    AUTHENTICATION = "authentication"        # Login, token validation
    AUTHORIZATION = "authorization"          # Permission checks
    CONFIGURATION = "configuration"          # Policy changes, config updates
    SYSTEM = "system"                        # Startup, shutdown, errors
    COMPLIANCE = "compliance"                # Compliance-related events


@dataclass
class AuditEvent:
    """Structured audit event."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    level: AuditLevel = AuditLevel.INFO
    category: AuditCategory = AuditCategory.SECRET_LIFECYCLE
    action: str = ""
    resource_type: str = "secret"
    resource_id: str = ""
    user_id: str = ""
    session_id: str = ""
    ip_address: str = ""
    user_agent: str = ""
    success: bool = True
    error_message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "level": self.level.value,
            "category": self.category.value,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "ip_address": self.ip_address,
            "user_agent": self.user_agent,
            "success": self.success,
            "error_message": self.error_message,
            "details": self.details,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AuditEvent":
        """Create from dictionary."""
        data = data.copy()
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        data["level"] = AuditLevel(data["level"])
        data["category"] = AuditCategory(data["category"])
        return cls(**data)


class AuditSink(ABC):
    """Abstract audit sink (output destination)."""
    
    @abstractmethod
    async def write(self, event: AuditEvent) -> None:
        """Write an audit event."""
        pass
    
    @abstractmethod
    async def flush(self) -> None:
        """Flush pending writes."""
        pass
    
    @abstractmethod
    async def close(self) -> None:
        """Close the sink."""
        pass


class MemoryAuditSink(AuditSink):
    """In-memory audit sink for development."""
    
    def __init__(self, max_events: int = 10000):
        self._events: List[AuditEvent] = []
        self._max_events = max_events
        self._lock = asyncio.Lock()
    
    async def write(self, event: AuditEvent) -> None:
        async with self._lock:
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]
    
    async def flush(self) -> None:
        pass
    
    async def close(self) -> None:
        pass
    
    def get_events(
        self,
        limit: int = 100,
        since: datetime = None,
        category: AuditCategory = None,
        user_id: str = None,
        resource_id: str = None,
    ) -> List[AuditEvent]:
        """Get filtered events."""
        events = self._events
        
        if since:
            events = [e for e in events if e.timestamp >= since]
        if category:
            events = [e for e in events if e.category == category]
        if user_id:
            events = [e for e in events if e.user_id == user_id]
        if resource_id:
            events = [e for e in events if e.resource_id == resource_id]
        
        return sorted(events, key=lambda e: e.timestamp, reverse=True)[:limit]


class FileAuditSink(AuditSink):
    """File-based audit sink with rotation."""
    
    def __init__(
        self,
        path: str,
        max_size_mb: int = 100,
        max_files: int = 10,
        buffer_size: int = 100,
    ):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_size = max_size_mb * 1024 * 1024
        self._max_files = max_files
        self._buffer_size = buffer_size
        self._buffer: List[AuditEvent] = []
        self._lock = asyncio.Lock()
        self._file_handle = None
        self._current_size = 0
    
    async def _ensure_file(self) -> None:
        """Ensure file handle is open."""
        if self._file_handle is None:
            self._file_handle = open(self._path, "a", encoding="utf-8")
            self._current_size = self._path.stat().st_size if self._path.exists() else 0
    
    async def _rotate_if_needed(self) -> None:
        """Rotate log file if needed."""
        if self._current_size >= self._max_size:
            await self._rotate()
    
    async def _rotate(self) -> None:
        """Rotate log files."""
        if self._file_handle:
            self._file_handle.close()
            self._file_handle = None
        
        # Rotate existing files
        for i in range(self._max_files - 1, 0, -1):
            src = self._path.with_suffix(f".{i}")
            dst = self._path.with_suffix(f".{i + 1}")
            if src.exists():
                if dst.exists():
                    dst.unlink()
                src.rename(dst)
        
        # Move current to .1
        if self._path.exists():
            dst = self._path.with_suffix(".1")
            if dst.exists():
                dst.unlink()
            self._path.rename(dst)
        
        # Open new file
        self._file_handle = open(self._path, "a", encoding="utf-8")
        self._current_size = 0
    
    async def write(self, event: AuditEvent) -> None:
        async with self._lock:
            await self._ensure_file()
            await self._rotate_if_needed()
            
            line = json.dumps(event.to_dict()) + "\n"
            self._file_handle.write(line)
            self._file_handle.flush()
            self._current_size += len(line.encode("utf-8"))
    
    async def flush(self) -> None:
        async with self._lock:
            if self._file_handle:
                self._file_handle.flush()
    
    async def close(self) -> None:
        async with self._lock:
            if self._file_handle:
                self._file_handle.close()
                self._file_handle = None


class SyslogAuditSink(AuditSink):
    """Syslog audit sink."""
    
    def __init__(self, facility: str = "local0", host: str = "localhost", port: int = 514):
        self._facility = facility
        self._host = host
        self._port = port
        self._transport = None
    
    async def write(self, event: AuditEvent) -> None:
        # Simplified - would use syslog protocol
        import syslog
        priority = syslog.LOG_INFO
        if event.level == AuditLevel.WARNING:
            priority = syslog.LOG_WARNING
        elif event.level == AuditLevel.ERROR:
            priority = syslog.LOG_ERR
        elif event.level == AuditLevel.CRITICAL:
            priority = syslog.LOG_CRIT
        
        message = f"audit:{event.category.value}:{event.action}:{event.resource_id}:user={event.user_id}:success={event.success}"
        syslog.syslog(priority, message)
    
    async def flush(self) -> None:
        pass
    
    async def close(self) -> None:
        pass


class ElasticsearchAuditSink(AuditSink):
    """Elasticsearch audit sink for centralized logging."""
    
    def __init__(
        self,
        hosts: List[str],
        index_prefix: str = "secrets-audit",
        username: str = "",
        password: str = "",
        use_ssl: bool = False,
        buffer_size: int = 100,
        flush_interval: float = 5.0,
    ):
        self._hosts = hosts
        self._index_prefix = index_prefix
        self._username = username
        self._password = password
        self._use_ssl = use_ssl
        self._buffer_size = buffer_size
        self._flush_interval = flush_interval
        self._buffer: List[AuditEvent] = []
        self._client = None
        self._flush_task = None
        self._running = False
        self._lock = asyncio.Lock()
    
    async def start(self) -> None:
        """Start the sink."""
        try:
            from elasticsearch import AsyncElasticsearch
            self._client = AsyncElasticsearch(
                hosts=self._hosts,
                basic_auth=(self._username, self._password) if self._username else None,
                use_ssl=self._use_ssl,
            )
            self._running = True
            self._flush_task = asyncio.create_task(self._flush_loop())
            logger.info("ElasticsearchAuditSink started")
        except ImportError:
            logger.warning("elasticsearch package not installed, ElasticsearchAuditSink disabled")
            self._running = False
    
    async def _flush_loop(self) -> None:
        """Periodic flush loop."""
        while self._running:
            await asyncio.sleep(self._flush_interval)
            await self.flush()
    
    async def write(self, event: AuditEvent) -> None:
        async with self._lock:
            self._buffer.append(event)
            if len(self._buffer) >= self._buffer_size:
                await self._flush_buffer()
    
    async def _flush_buffer(self) -> None:
        """Flush buffer to Elasticsearch."""
        if not self._buffer or not self._client:
            return
        
        events = self._buffer
        self._buffer = []
        
        try:
            index = f"{self._index_prefix}-{datetime.utcnow().strftime('%Y.%m.%d')}"
            body = []
            for event in events:
                body.append({"index": {"_index": index}})
                body.append(event.to_dict())
            
            await self._client.bulk(body=body)
        except Exception as e:
            logger.error(f"Elasticsearch bulk write failed: {e}")
            # Re-add to buffer
            async with self._lock:
                self._buffer = events + self._buffer
    
    async def flush(self) -> None:
        async with self._lock:
            await self._flush_buffer()
    
    async def close(self) -> None:
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        await self.flush()
        if self._client:
            await self._client.close()


class AuditLogger:
    """
    Centralized audit logger with multiple sinks.
    
    Features:
    - Multiple output sinks (memory, file, syslog, Elasticsearch)
    - Structured events with categories and levels
    - Filtering and querying
    - Async write with buffering
    - Compliance-ready formatting
    """
    
    def __init__(self, name: str = "secrets"):
        self._name = name
        self._sinks: List[AuditSink] = []
        self._filters: List[Callable[[AuditEvent], bool]] = []
        self._enrichers: List[Callable[[AuditEvent], AuditEvent]] = []
        self._lock = asyncio.Lock()
        self._running = False
    
    def add_sink(self, sink: AuditSink) -> None:
        """Add an audit sink."""
        self._sinks.append(sink)
        logger.info(f"Added audit sink: {sink.__class__.__name__}")
    
    def remove_sink(self, sink: AuditSink) -> bool:
        """Remove an audit sink."""
        if sink in self._sinks:
            self._sinks.remove(sink)
            return True
        return False
    
    def add_filter(self, filter_fn: Callable[[AuditEvent], bool]) -> None:
        """Add a filter function (return True to log)."""
        self._filters.append(filter_fn)
    
    def add_enricher(self, enricher_fn: Callable[[AuditEvent], AuditEvent]) -> None:
        """Add an enricher function to add context."""
        self._enrichers.append(enricher_fn)
    
    async def log(self, event: AuditEvent) -> None:
        """Log an event through all sinks."""
        # Apply enrichers
        for enricher in self._enrichers:
            event = enricher(event)
        
        # Apply filters
        for filter_fn in self._filters:
            if not filter_fn(event):
                return  # Filtered out
        
        # Write to all sinks
        for sink in self._sinks:
            try:
                await sink.write(event)
            except Exception as e:
                logger.error(f"Audit sink {sink.__class__.__name__} write failed: {e}")
    
    async def flush(self) -> None:
        """Flush all sinks."""
        for sink in self._sinks:
            try:
                await sink.flush()
            except Exception as e:
                logger.error(f"Audit sink {sink.__class__.__name__} flush failed: {e}")
    
    async def close(self) -> None:
        """Close all sinks."""
        for sink in self._sinks:
            try:
                await sink.close()
            except Exception as e:
                logger.error(f"Audit sink {sink.__class__.__name__} close failed: {e}")
    
    # Convenience methods
    async def log_secret_create(
        self,
        secret_name: str,
        user_id: str,
        secret_type: str,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.SECRET_LIFECYCLE,
            action="create",
            resource_id=secret_name,
            user_id=user_id,
            success=success,
            error_message=error,
            details={"secret_type": secret_type, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_secret_read(
        self,
        secret_name: str,
        user_id: str,
        version: int = None,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.SECRET_ACCESS,
            action="read",
            resource_id=secret_name,
            user_id=user_id,
            success=success,
            error_message=error,
            details={"version": version, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_secret_update(
        self,
        secret_name: str,
        user_id: str,
        version: int,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.SECRET_LIFECYCLE,
            action="update",
            resource_id=secret_name,
            user_id=user_id,
            success=success,
            error_message=error,
            details={"version": version, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_secret_delete(
        self,
        secret_name: str,
        user_id: str,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.SECRET_LIFECYCLE,
            action="delete",
            resource_id=secret_name,
            user_id=user_id,
            success=success,
            error_message=error,
            details=kwargs,
        )
        await self.log(event)
        return event
    
    async def log_secret_rotate(
        self,
        secret_name: str,
        user_id: str,
        old_version: int,
        new_version: int,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.SECRET_LIFECYCLE,
            action="rotate",
            resource_id=secret_name,
            user_id=user_id,
            success=success,
            error_message=error,
            details={"old_version": old_version, "new_version": new_version, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_authentication(
        self,
        user_id: str,
        success: bool,
        method: str,
        ip_address: str = "",
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.AUTHENTICATION,
            action="login" if success else "login_failed",
            resource_type="user",
            resource_id=user_id,
            user_id=user_id,
            ip_address=ip_address,
            success=success,
            error_message=error,
            details={"method": method, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_authorization(
        self,
        user_id: str,
        resource: str,
        action: str,
        allowed: bool,
        policy: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.AUTHORIZATION,
            action="check",
            resource_type=resource,
            resource_id=resource,
            user_id=user_id,
            success=allowed,
            error_message="" if allowed else "Access denied",
            details={"action": action, "policy": policy, **kwargs},
        )
        await self.log(event)
        return event
    
    async def log_config_change(
        self,
        user_id: str,
        config_type: str,
        change: str,
        success: bool = True,
        error: str = "",
        **kwargs
    ) -> AuditEvent:
        event = AuditEvent(
            category=AuditCategory.CONFIGURATION,
            action="change",
            resource_type=config_type,
            resource_id=change,
            user_id=user_id,
            success=success,
            error_message=error,
            details=kwargs,
        )
        await self.log(event)
        return event


# Global audit logger instance
_global_audit_logger: Optional[AuditLogger] = None


def get_audit_logger(name: str = "secrets") -> AuditLogger:
    """Get or create global audit logger."""
    global _global_audit_logger
    if _global_audit_logger is None:
        _global_audit_logger = AuditLogger(name)
        # Add default memory sink
        _global_audit_logger.add_sink(MemoryAuditSink())
    return _global_audit_logger


def set_audit_logger(logger: AuditLogger) -> None:
    """Set global audit logger."""
    global _global_audit_logger
    _global_audit_logger = logger


# Compliance helpers
class ComplianceAuditor:
    """Helper for compliance-specific audit requirements."""
    
    def __init__(self, audit_logger: AuditLogger):
        self._audit = audit_logger
    
    async def log_access_for_compliance(
        self,
        secret_name: str,
        user_id: str,
        reason: str,
        approval_id: str = "",
        ip_address: str = "",
    ) -> AuditEvent:
        """Log secret access for compliance (SOX, PCI, HIPAA, etc.)."""
        return await self._audit.log(
            AuditEvent(
                category=AuditCategory.COMPLIANCE,
                action="access_approved",
                resource_id=secret_name,
                user_id=user_id,
                ip_address=ip_address,
                details={
                    "reason": reason,
                    "approval_id": approval_id,
                    "compliance": True,
                },
            )
        )
    
    async def log_policy_violation(
        self,
        user_id: str,
        policy_name: str,
        violation: str,
        secret_name: str = "",
        ip_address: str = "",
    ) -> AuditEvent:
        """Log policy violation."""
        return await self._audit.log(
            AuditEvent(
                level=AuditLevel.WARNING,
                category=AuditCategory.COMPLIANCE,
                action="policy_violation",
                resource_id=secret_name or "unknown",
                user_id=user_id,
                ip_address=ip_address,
                success=False,
                details={
                    "policy": policy_name,
                    "violation": violation,
                },
            )
        )
    
    async def generate_compliance_report(
        self,
        since: datetime,
        until: datetime = None,
    ) -> Dict[str, Any]:
        """Generate compliance audit report."""
        # This would query the audit sinks for events
        # Implementation depends on sink capabilities
        return {
            "period": {
                "since": since.isoformat(),
                "until": (until or datetime.utcnow()).isoformat(),
            },
            "summary": {
                "total_events": 0,
                "access_events": 0,
                "lifecycle_events": 0,
                "violations": 0,
                "failed_authentications": 0,
            },
            "details": [],
        }