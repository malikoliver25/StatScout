"""
Core stream types and message definitions.
"""
import uuid
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union
from enum import Enum
import json


class StreamType(str, Enum):
    """Stream category."""
    RAW = "raw"              # Raw external data (odds, injuries, etc.)
    ENRICHED = "enriched"    # Enriched with features
    SIGNALS = "signals"      # Trading signals
    ORDERS = "orders"        # Order events
    FILLS = "fills"          # Fill events
    RISK = "risk"            # Risk events
    METRICS = "metrics"      # System metrics
    AUDIT = "audit"          # Audit events


class MessagePriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class MessageHeaders:
    """Standard message headers for tracing and routing."""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    causation_id: Optional[str] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    source: str = ""
    destination: str = ""
    stream_type: StreamType = StreamType.RAW
    priority: MessagePriority = MessagePriority.NORMAL
    schema_version: int = 1
    content_type: str = "application/json"
    timestamp: datetime = field(default_factory=datetime.utcnow)
    ttl_seconds: Optional[int] = None
    retry_count: int = 0
    max_retries: int = 3
    custom: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "correlation_id": self.correlation_id,
            "causation_id": self.causation_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "source": self.source,
            "destination": self.destination,
            "stream_type": self.stream_type.value,
            "priority": self.priority.value,
            "schema_version": self.schema_version,
            "content_type": self.content_type,
            "timestamp": self.timestamp.isoformat(),
            "ttl_seconds": self.ttl_seconds,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "custom": self.custom,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MessageHeaders":
        headers = cls()
        for key, value in data.items():
            if hasattr(headers, key):
                if key in ["stream_type", "priority"]:
                    setattr(headers, key, StreamType(value) if isinstance(value, str) else value)
                elif key == "timestamp" and isinstance(value, str):
                    setattr(headers, key, datetime.fromisoformat(value))
                else:
                    setattr(headers, key, value)
        return headers


@dataclass
class Message:
    """Immutable message with headers and payload."""
    headers: MessageHeaders
    payload: Dict[str, Any] = field(default_factory=dict)
    _idempotency_key: Optional[str] = None

    @property
    def idempotency_key(self) -> str:
        if self._idempotency_key is None:
            # Generate from correlation_id + payload hash
            import hashlib
            content = f"{self.headers.correlation_id}:{json.dumps(self.payload, sort_keys=True)}"
            self._idempotency_key = hashlib.sha256(content.encode()).hexdigest()[:32]
        return self._idempotency_key

    def to_bytes(self, serializer) -> bytes:
        """Serialize message using provided serializer."""
        data = {
            "headers": self.headers.to_dict(),
            "payload": self.payload,
        }
        return serializer.serialize(data)

    @classmethod
    def from_bytes(cls, data: bytes, serializer) -> "Message":
        """Deserialize message using provided serializer."""
        parsed = serializer.deserialize(data)
        headers = MessageHeaders.from_dict(parsed["headers"])
        return cls(headers=headers, payload=parsed["payload"])

    def with_correlation(self, correlation_id: str) -> "Message":
        """Create new message with updated correlation ID."""
        new_headers = MessageHeaders(**{
            **self.headers.__dict__,
            "correlation_id": correlation_id,
            "causation_id": self.headers.message_id,
        })
        return Message(headers=new_headers, payload=self.payload.copy())

    def with_priority(self, priority: MessagePriority) -> "Message":
        """Create new message with different priority."""
        new_headers = MessageHeaders(**{
            **self.headers.__dict__,
            "priority": priority,
        })
        return Message(headers=new_headers, payload=self.payload.copy())

    def to_redis_stream(self) -> Dict[str, str]:
        """Convert to Redis stream entry format."""
        return {
            "headers": json.dumps(self.headers.to_dict()),
            "payload": json.dumps(self.payload),
        }

    @classmethod
    def from_redis_stream(cls, entry_id: str, data: Dict[str, bytes]) -> "Message":
        """Create from Redis stream entry."""
        headers = json.loads(data[b"headers"].decode() if isinstance(data.get(b"headers"), bytes) else data.get("headers", "{}"))
        payload = json.loads(data[b"payload"].decode() if isinstance(data.get(b"payload"), bytes) else data.get("payload", "{}"))
        return cls(
            headers=MessageHeaders.from_dict(headers),
            payload=payload,
        )


@dataclass
class StreamConfig:
    """Configuration for a stream."""
    name: str
    stream_type: StreamType = StreamType.RAW
    max_length: int = 1000000  # Max messages to retain
    max_age_seconds: int = 86400 * 7  # 7 days
    partitions: int = 1  # Number of shards (for future scaling)
    consumer_groups: List[str] = field(default_factory=list)
    retention_policy: str = "maxlen"  # maxlen, maxage, both
    compression: bool = False
    encryption: bool = False
    schema_validation: bool = True
    allow_dlq: bool = True
    max_consumer_lag: int = 10000  # Alert threshold

    def to_redis_args(self) -> List[str]:
        """Convert to Redis XADD MAXLEN args."""
        args = ["MAXLEN", "~", str(self.max_length)]
        if self.max_age_seconds:
            args.extend(["MIN-ID", f"{int(time.time() * 1000) - self.max_age_seconds * 1000}-0"])
        return args


class Stream:
    """Redis Stream wrapper with advanced features."""
    
    def __init__(self, redis_client, config: StreamConfig, serializer=None):
        self.redis = redis_client
        self.config = config
        self.serializer = serializer
        self._stream_key = f"stream:{config.name}"
        self._dlq_key = f"stream:{config.name}:dlq"
        self._consumer_groups: Dict[str, str] = {}  # group_name -> last_id
    
    @property
    def stream_key(self) -> str:
        return self._stream_key
    
    @property
    def dlq_key(self) -> str:
        return self._dlq_key
    
    async def add(self, message: Message, max_length: int = None) -> str:
        """Add message to stream."""
        entry = message.to_redis_stream()
        args = self.config.to_redis_args()
        if max_length:
            args = ["MAXLEN", "~", str(max_length)]
        
        entry_id = await self.redis.xadd(self._stream_key, entry, *args)
        return entry_id
    
    async def add_batch(self, messages: List[Message]) -> List[str]:
        """Add multiple messages atomically using pipeline."""
        pipe = self.redis.pipeline()
        for msg in messages:
            entry = msg.to_redis_stream()
            pipe.xadd(self._stream_key, msg.to_redis_stream(), *self.config.to_redis_args())
        results = await pipe.execute()
        return results
    
    async def read(self, consumer_group: str, consumer_name: str, 
                   count: int = 100, block_ms: int = 5000) -> List[Message]:
        """Read messages using consumer group."""
        # Create consumer group if not exists
        await self._ensure_consumer_group(consumer_group)
        
        # Read from consumer group
        streams = {self._stream_key: ">"}
        results = await self.redis.xreadgroup(consumer_group, consumer_name, streams, count=count, block=block_ms)
        
        messages = []
        for stream_name, entries in results:
            for entry_id, data in entries:
                # Convert bytes to dict
                decoded = {k.decode() if isinstance(k, bytes) else k: 
                          v.decode() if isinstance(v, bytes) else v 
                          for k, v in data.items()}
                msg = Message.from_redis_stream(entry_id, decoded)
                msg.headers.retry_count = 0  # Reset for new processing
                messages.append(msg)
        
        return messages
    
    async def ack(self, consumer_group: str, entry_ids: List[str]) -> int:
        """Acknowledge processed messages."""
        return await self.redis.xack(self._stream_key, consumer_group, *entry_ids)
    
    async def nack(self, consumer_group: str, entry_ids: List[str], requeue: bool = True) -> int:
        """Negative acknowledgment - optionally requeue."""
        if requeue:
            # Re-add to stream with incremented retry count
            for entry_id in entry_ids:
                entry = await self.redis.xrange(self._stream_key, entry_id, entry_id, count=1)
                if entry:
                    msg = Message.from_redis_stream(entry_id, entry[0][1])
                    if msg.headers.retry_count < msg.headers.max_retries:
                        msg.headers.retry_count += 1
                        await self.add(msg)
                    else:
                        # Send to DLQ
                        await self._send_to_dlq(msg, "max_retries_exceeded")
        # Remove from pending
        return await self.redis.xack(self._stream_key, consumer_group, *entry_ids)
    
    async def _ensure_consumer_group(self, group_name: str) -> None:
        """Create consumer group if not exists."""
        if group_name in self._consumer_groups:
            return
        try:
            await self.redis.xgroup_create(self._stream_key, group_name, id="0", mkstream=True)
            self._consumer_groups[group_name] = "0"
        except Exception:
            # Group may already exist
            self._consumer_groups[group_name] = "0"
    
    async def _send_to_dlq(self, message: Message, reason: str) -> None:
        """Send message to dead letter queue."""
        if not self.config.allow_dlq:
            return
        dlq_entry = {
            "original_stream": self._stream_key,
            "reason": reason,
            "failed_at": datetime.utcnow().isoformat(),
            "message": json.dumps(message.to_redis_stream()),
        }
        await self.redis.xadd(self._dlq_key, dlq_entry)
    
    async def get_lag(self, consumer_group: str) -> int:
        """Get consumer group lag."""
        try:
            info = await self.redis.xinfo_groups(self._stream_key)
            for group in info:
                if group[b"name"].decode() == consumer_group:
                    return group[b"lag"]
        except Exception:
            pass
        return 0
    
    async def get_info(self) -> Dict:
        """Get stream info."""
        info = await self.redis.xinfo_stream(self._stream_key)
        return {
            "length": info.get(b"length", 0),
            "first_entry": info.get(b"first-entry"),
            "last_entry": info.get(b"last-entry"),
            "groups": info.get(b"groups", 0),
        }
    
    async def trim(self, max_length: int = None) -> int:
        """Trim stream to max length."""
        args = self.config.to_redis_args()
        if max_length:
            args = ["MAXLEN", "~", str(max_length)]
        # Use XTRIM with MAXLEN
        return await self.redis.execute_command("XTRIM", self._stream_key, *args)
    
    async def get_range(self, start: str = "-", end: str = "+", count: int = 100) -> List[Message]:
        """Get message range."""
        entries = await self.redis.xrange(self._stream_key, start, end, count=count)
        messages = []
        for entry_id, data in entries:
            decoded = {k.decode() if isinstance(k, bytes) else k: 
                      v.decode() if isinstance(v, bytes) else v 
                      for k, v in data.items()}
            msg = Message.from_redis_stream(entry_id, decoded)
            messages.append(msg)
        return messages
    
    async def delete(self, entry_ids: List[str]) -> int:
        """Delete specific entries."""
        return await self.redis.xdel(self._stream_key, *entry_ids)

