"""
Dead Letter Queue (DLQ) for failed message handling.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
from typing import TYPE_CHECKING

from .stream import Stream, Message, MessageHeaders

if TYPE_CHECKING:
    from .stream import Stream


class DLQReason(str, Enum):
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    PROCESSING_ERROR = "processing_error"
    VALIDATION_FAILED = "validation_failed"
    TIMEOUT = "timeout"
    CIRCUIT_BREAKER_OPEN = "circuit_breaker_open"
    SCHEMA_VALIDATION_FAILED = "schema_validation_failed"
    UNKNOWN = "unknown"


@dataclass
class DLQEntry:
    """Entry in the dead letter queue."""
    id: str
    original_stream: str
    reason: DLQReason
    message: Dict[str, Any]  # Serialized message
    error: str
    failed_at: datetime
    retry_count: int = 0
    last_retry: Optional[datetime] = None
    resolved: bool = False
    resolved_at: Optional[datetime] = None
    resolution: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DLQConfig:
    """Configuration for DLQ."""
    max_size: int = 100000
    max_age_days: int = 30
    auto_retry: bool = False
    retry_interval_seconds: int = 3600  # 1 hour
    max_auto_retries: int = 3
    alert_on_dlq: bool = True
    alert_threshold: int = 100  # Alert when DLQ size exceeds


class DeadLetterQueue:
    """Dead Letter Queue for failed messages."""
    
    def __init__(self, redis_client, config: DLQConfig = None):
        self.redis = redis_client
        self.config = config or DLQConfig()
        self._dlq_key = "stream:dlq"
        self._dlq_index_key = "stream:dlq:index"
        self._alert_callback: Optional[Callable] = None
    
    @property
    def dlq_key(self) -> str:
        return self._dlq_key
    
    def set_alert_callback(self, callback: Callable[[int], Awaitable[None]]) -> None:
        """Set callback for DLQ size alerts."""
        self._alert_callback = callback
    
    async def add(self, entry: DLQEntry) -> str:
        """Add entry to DLQ."""
        # Use Redis list for DLQ (LPUSH for newest first)
        entry_data = self._serialize_entry(entry)
        entry_id = await self.redis.lpush(self._dlq_key, entry_data)
        
        # Add to index for querying
        index_entry = {
            "id": entry.id,
            "original_stream": entry.original_stream,
            "reason": entry.reason.value,
            "failed_at": entry.failed_at.isoformat(),
        }
        await self.redis.zadd(self._dlq_index_key, {json.dumps(index_entry): entry.failed_at.timestamp()})
        
        # Trim if over max size
        await self._trim()
        
        # Check alert threshold
        await self._check_alert()
        
        return entry_id
    
    async def add_from_message(self, 
                              message: Dict,
                              original_stream: str,
                              reason: DLQReason,
                              error: str,
                              retry_count: int = 0) -> str:
        """Add a message to DLQ."""
        entry = DLQEntry(
            id=f"dlq_{uuid.uuid4().hex[:12]}",
            original_stream=original_stream,
            reason=reason,
            message=message,
            error=error,
            failed_at=datetime.utcnow(),
            retry_count=retry_count,
        )
        return await self.add(entry)
    
    async def get(self, entry_id: str) -> Optional[DLQEntry]:
        """Get DLQ entry by ID."""
        # Search in Redis list
        entries = await self.redis.lrange(self._dlq_key, 0, -1)
        for entry_data in entries:
            entry = self._deserialize_entry(entry_data)
            if entry.id == entry_id:
                return entry
        return None
    
    async def get_all(self, 
                      limit: int = 100,
                      offset: int = 0,
                      reason: Optional[DLQReason] = None,
                      original_stream: str = None,
                      resolved: bool = None,
                      since: Optional[datetime] = None) -> List[DLQEntry]:
        """Get DLQ entries with filters."""
        entries = await self.redis.lrange(self._dlq_key, offset, offset + limit - 1)
        
        results = []
        for entry_data in entries:
            entry = self._deserialize_entry(entry_data)
            
            # Apply filters
            if reason and entry.reason != reason:
                continue
            if original_stream and entry.original_stream != original_stream:
                continue
            if resolved is not None and entry.resolved != resolved:
                continue
            if since and entry.failed_at < since:
                continue
            
            results.append(entry)
        
        return results
    
    async def retry(self, entry_id: str, new_stream: Optional[str] = None) -> bool:
        """Retry a DLQ entry by re-publishing to stream."""
        entry = await self.get(entry_id)
        if not entry:
            return False
        
        # In production, would re-publish to stream
        # For now, mark as resolved
        entry.resolved = True
        entry.resolved_at = datetime.utcnow()
        entry.resolution = "retried"
        
        await self.update(entry)
        return True
    
    async def resolve(self, entry_id: str, resolution: str) -> bool:
        """Mark entry as resolved."""
        entry = await self.get(entry_id)
        if not entry:
            return False
        
        entry.resolved = True
        entry.resolved_at = datetime.utcnow()
        entry.resolution = resolution
        
        await self.update(entry)
        return True
    
    async def update(self, entry: DLQEntry) -> bool:
        """Update DLQ entry."""
        # Find and replace in Redis list
        entries = await self.redis.lrange(self._dlq_key, 0, -1)
        
        for i, entry_data in enumerate(entries):
            existing = self._deserialize_entry(entry_data)
            if existing.id == entry.id:
                # Replace at index
                new_data = self._serialize_entry(entry)
                await self.redis.lset(self._dlq_key, i, json.dumps(entry.__dict__, default=str))
                return True
        
        return False
    
    async def delete(self, entry_id: str) -> bool:
        """Delete entry from DLQ."""
        entries = await self.redis.lrange(self._dlq_key, 0, -1)
        
        for entry_data in entries:
            entry = self._deserialize_entry(entry_data)
            if entry.id == entry_id:
                await self.redis.lrem(self._dlq_key, 1, entry_data)
                # Remove from index
                index_entry = {
                    "id": entry.id,
                    "original_stream": entry.original_stream,
                    "reason": entry.reason.value,
                    "failed_at": entry.failed_at.isoformat(),
                }
                await self.redis.zrem(self._dlq_index_key, json.dumps(index_entry))
                return True
        
        return False
    
    async def purge_resolved(self, older_than: Optional[datetime] = None) -> int:
        """Remove resolved entries older than specified time."""
        cutoff = older_than or (datetime.utcnow() - timedelta(days=7))
        
        entries = await self.redis.lrange(self._dlq_key, 0, -1)
        removed = 0
        
        for entry_data in entries:
            entry = self._deserialize_entry(entry_data)
            if entry.resolved and entry.resolved_at and entry.resolved_at < older_than:
                await self.redis.lrem(self._dlq_key, 1, entry_data)
                # Remove from index
                index_entry = {
                    "id": entry.id,
                    "original_stream": entry.original_stream,
                    "reason": entry.reason.value,
                    "failed_at": entry.failed_at.isoformat(),
                }
                await self.redis.zrem(self._dlq_index_key, json.dumps(index_entry))
                removed += 1
        
        return removed
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get DLQ statistics."""
        length = await self.redis.llen(self._dlq_key)
        
        # Get counts by reason
        entries = await self.redis.lrange(self._dlq_key, 0, -1)
        
        stats = {
            "total": length,
            "by_reason": {},
            "resolved": 0,
            "unresolved": 0,
            "oldest": None,
            "newest": None,
        }
        
        for entry_data in entries:
            entry = self._deserialize_entry(entry_data)
            
            reason_key = entry.reason.value
            stats["by_reason"][reason_key] = stats["by_reason"].get(reason_key, 0) + 1
            
            if entry.resolved:
                stats["resolved"] += 1
            else:
                stats["unresolved"] += 1
            
            if not stats["oldest"] or entry.failed_at < stats["oldest"]:
                stats["oldest"] = entry.failed_at
            if not stats["newest"] or entry.failed_at > stats["newest"]:
                stats["newest"] = entry.failed_at
        
        return stats
    
    async def _trim(self) -> None:
        """Trim DLQ to max size."""
        length = await self.redis.llen(self._dlq_key)
        if length > self.config.max_size:
            # Remove oldest entries
            excess = length - self.config.max_size
            await self.redis.ltrim(self._dlq_key, excess, -1)
    
    async def _check_alert(self) -> None:
        """Check if alert threshold exceeded."""
        if not self.config.alert_on_dlq:
            return
        
        length = await self.redis.llen(self._dlq_key)
        if length > self.config.alert_threshold and self._alert_callback:
            await self._alert_callback(length)
    
    def _serialize_entry(self, entry: DLQEntry) -> str:
        """Serialize DLQ entry to JSON."""
        data = {
            "id": entry.id,
            "original_stream": entry.original_stream,
            "reason": entry.reason.value,
            "message": entry.message,
            "error": entry.error,
            "failed_at": entry.failed_at.isoformat(),
            "retry_count": entry.retry_count,
            "last_retry": entry.last_retry.isoformat() if entry.last_retry else None,
            "resolved": entry.resolved,
            "resolved_at": entry.resolved_at.isoformat() if entry.resolved_at else None,
            "resolution": entry.resolution,
            "metadata": entry.metadata,
        }
        return json.dumps(data, default=str)
    
    def _deserialize_entry(self, data: str) -> DLQEntry:
        """Deserialize DLQ entry from JSON."""
        data = json.loads(data)
        return DLQEntry(
            id=data["id"],
            original_stream=data["original_stream"],
            reason=DLQReason(data["reason"]),
            message=data["message"],
            error=data["error"],
            failed_at=datetime.fromisoformat(data["failed_at"]),
            retry_count=data.get("retry_count", 0),
            last_retry=datetime.fromisoformat(data["last_retry"]) if data.get("last_retry") else None,
            resolved=data.get("resolved", False),
            resolved_at=datetime.fromisoformat(data["resolved_at"]) if data.get("resolved_at") else None,
            resolution=data.get("resolution"),
            metadata=data.get("metadata", {}),
        )


class DLQManager:
    """High-level DLQ management."""
    
    def __init__(self, dlq: DeadLetterQueue):
        self.dlq = dlq
    
    async def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for DLQ dashboard."""
        stats = await self.dlq.get_stats()
        
        # Get recent entries
        recent = await self.dlq.get_all(limit=50)
        
        # Group by stream
        by_stream = {}
        for entry in (await self.dlq.get_all(limit=1000)):
            by_stream[entry.original_stream] = by_stream.get(entry.original_stream, 0) + 1
        
        # By reason
        by_reason = {}
        for entry in (await self.dlq.get_all(limit=1000)):
            reason = entry.reason.value
            by_reason[reason] = by_reason.get(reason, 0) + 1
        
        return {
            "stats": stats,
            "recent": [
                {
                    "id": e.id,
                    "stream": e.original_stream,
                    "reason": e.reason.value,
                    "error": e.error[:100],
                    "failed_at": e.failed_at.isoformat(),
                    "resolved": e.resolved,
                }
                for e in (await self.dlq.get_all(limit=50))
            ],
            "by_stream": by_stream,
            "by_reason": {
                reason: count for reason, count in (await self.dlq.get_all(limit=1000))
            },
        }
    
    async def bulk_retry(self, entry_ids: List[str]) -> Dict[str, bool]:
        """Retry multiple entries."""
        results = {}
        for entry_id in entry_ids:
            results[entry_id] = await self.dlq.retry(entry_id)
        return results
    
    async def bulk_resolve(self, entry_ids: List[str], resolution: str) -> Dict[str, bool]:
        """Resolve multiple entries."""
        results = {}
        for entry_id in entry_ids:
            results[entry_id] = await self.dlq.resolve(entry_id, resolution)
        return results
    
    async def export_dlq(self, format: str = "json") -> str:
        """Export DLQ for backup/analysis."""
        entries = await self.dlq.get_all(limit=10000)
        
        if format == "json":
            return json.dumps([{
                "id": e.id,
                "original_stream": e.original_stream,
                "reason": e.reason.value,
                "message": e.message,
                "error": e.error,
                "failed_at": e.failed_at.isoformat(),
                "retry_count": e.retry_count,
                "resolved": e.resolved,
                "resolution": e.resolution,
            } for e in entries], indent=2, default=str)
        
        return ""


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .stream import Stream