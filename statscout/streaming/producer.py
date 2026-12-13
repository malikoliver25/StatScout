"""
Producer for sending messages to streams.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable, Union
from typing import TYPE_CHECKING

from .stream import Stream, StreamConfig, Message, MessageHeaders, StreamType, MessagePriority

if TYPE_CHECKING:
    from .stream import Stream


@dataclass
class ProducerConfig:
    """Producer configuration."""
    default_stream: str
    default_priority: MessagePriority = MessagePriority.NORMAL
    default_ttl_seconds: int = 86400  # 24 hours
    max_batch_size: int = 100
    batch_timeout_ms: int = 100
    enable_batching: bool = True
    compression: bool = False
    retry_policy: Dict[str, Any] = field(default_factory=lambda: {
        "max_retries": 3,
        "base_delay": 0.1,
        "max_delay": 10.0,
        "exponential_base": 2,
    })
    idempotency: bool = True
    custom_headers: Dict[str, str] = field(default_factory=dict)


class Producer:
    """High-level producer for sending messages to streams."""
    
    def __init__(self, streams: Dict[str, 'Stream'], config: ProducerConfig = None, serializer=None):
        self._streams = streams
        self.config = config or ProducerConfig(default_stream="default")
        self.serializer = serializer
        self._batch_buffer: Dict[str, List] = {}
        self._batch_tasks: Dict[str, asyncio.Task] = {}
        self._closed = False
        self._metrics = {
            "messages_sent": 0,
            "bytes_sent": 0,
            "batches_sent": 0,
            "errors": 0,
            "retries": 0,
        }
    
    @property
    def default_stream(self) -> str:
        return self.config.default_stream
    
    def get_stream(self, stream_name: str = None) -> 'Stream':
        """Get stream by name."""
        name = stream_name or self.config.default_stream
        if name not in self._streams:
            raise ValueError(f"Stream not found: {name}")
        return self._streams[name]
    
    async def send(self, 
                   payload: Dict[str, Any],
                   stream: str = None,
                   correlation_id: str = None,
                   priority: MessagePriority = None,
                   headers: Dict[str, str] = None,
                   stream_type: str = None,
                   ttl_seconds: int = None,
                   idempotency_key: str = None) -> str:
        """Send a single message."""
        stream_name = stream or self.config.default_stream
        stream_obj = self.get_stream(stream_name)
        
        # Build headers
        headers = MessageHeaders(
            source=self.config.custom_headers.get("source", "statscout"),
            destination=stream,
            stream_type=StreamType(stream_type) if stream_type else StreamType.RAW,
            priority=priority or self.config.default_priority,
            ttl_seconds=ttl_seconds or self.config.default_ttl_seconds,
            correlation_id=correlation_id or str(uuid.uuid4()),
        )
        
        if headers:
            for k, v in headers.items():
                headers.custom[k] = v
        
        message = Message(headers=headers, payload=payload)
        
        # Set idempotency key if provided
        if idempotency_key:
            message._idempotency_key = idempotency_key
        
        # Check idempotency
        if self.config.idempotency:
            # Would check Redis for existing idempotency key
            pass
        
        # Send
        try:
            entry_id = await self._streams[stream].add(message)
            self._metrics["messages_sent"] += 1
            self._metrics["bytes_sent"] += len(str(message.payload))
            return entry_id
        except Exception as e:
            self._metrics["errors"] += 1
            raise
    
    async def send_batch(self, 
                        messages: List[Dict[str, Any]],
                        stream: str = None) -> List[str]:
        """Send multiple messages as a batch."""
        stream_name = stream or self.config.default_stream
        stream_obj = self.get_stream(stream_name)
        
        messages_objects = []
        for payload in messages:
            headers = MessageHeaders(
                source=self.config.custom_headers.get("source", "statscout"),
                stream_type=StreamType.RAW,
                priority=self.config.default_priority,
            )
            msg = Message(headers=headers, payload=payload)
            messages_objects.append(msg)
        
        try:
            entry_ids = await stream_obj.add_batch(messages_objects)
            self._metrics["messages_sent"] += len(messages_objects)
            self._metrics["batches_sent"] += 1
            return entry_ids
        except Exception as e:
            self._metrics["errors"] += len(messages_objects)
            raise
    
    async def send_signal(self,
                         signal_type: str,
                         payload: Dict[str, Any],
                         correlation_id: str = None,
                         priority: MessagePriority = MessagePriority.HIGH) -> str:
        """Send a trading signal."""
        return await self.send(
            payload={
                "signal_type": signal_type,
                "data": payload,
            },
            stream="signals",
            correlation_id=correlation_id,
            priority=priority,
            stream_type="signals",
        )
    
    async def send_order(self,
                        order_data: Dict[str, Any],
                        correlation_id: str = None) -> str:
        """Send an order."""
        return await self.send(
            payload=order_data,
            stream="orders",
            correlation_id=correlation_id,
            priority=MessagePriority.HIGH,
            stream_type="orders",
        )
    
    async def send_risk_event(self,
                             risk_type: str,
                             data: Dict[str, Any],
                             priority: MessagePriority = MessagePriority.CRITICAL) -> str:
        """Send a risk event."""
        return await self.send(
            payload={
                "risk_type": risk_type,
                "data": data,
            },
            stream="risk",
            priority=priority,
            stream_type="risk",
        )
    
    async def send_metric(self,
                         metric_name: str,
                         value: Union[int, float],
                         tags: Dict[str, str] = None) -> str:
        """Send a metric."""
        return await self.send(
            payload={
                "metric": metric_name,
                "value": value,
                "tags": tags or {},
            },
            stream="metrics",
            stream_type="metrics",
            priority=MessagePriority.LOW,
        )
    
    async def flush(self) -> None:
        """Flush any pending batches."""
        # In a real implementation, would flush pending batches
        pass
    
    async def close(self) -> None:
        """Close producer and flush."""
        self._closed = True
        await self.flush()
    
    def get_metrics(self) -> Dict[str, int]:
        """Get producer metrics."""
        return self._metrics.copy()


class AsyncProducer(Producer):
    """Async producer with background batching."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending: Dict[str, List] = {}
        self._lock = asyncio.Lock()
    
    async def send(self, *args, **kwargs) -> str:
        """Override send to use batching."""
        if not self.config.enable_batching:
            return await super().send(*args, **kwargs)
        
        stream = kwargs.get("stream") or self.config.default_stream
        
        async with self._lock:
            if stream not in self._pending:
                self._pending[stream] = []
            
            # Create message but don't send yet
            payload = kwargs.get("payload", {})
            stream_name = kwargs.get("stream") or self.config.default_stream
            correlation_id = kwargs.get("correlation_id")
            priority = kwargs.get("priority")
            headers = kwargs.get("headers")
            stream_type = kwargs.get("stream_type")
            ttl_seconds = kwargs.get("ttl_seconds")
            idempotency_key = kwargs.get("idempotency_key")
            
            headers_obj = MessageHeaders(
                source=self.config.custom_headers.get("source", "statscout"),
                destination=stream_name,
                stream_type=stream_type if isinstance(stream_type, str) else (StreamType(stream_type) if stream_type else StreamType.RAW),
                priority=kwargs.get("priority", self.config.default_priority),
                ttl_seconds=kwargs.get("ttl_seconds", self.config.default_ttl_seconds),
                correlation_id=correlation_id or str(uuid.uuid4()),
            )
            
            if headers:
                for k, v in headers.items():
                    headers_obj.custom[k] = v
            
            message = Message(headers=headers_obj, payload=payload)
            if kwargs.get("idempotency_key"):
                message._idempotency_key = kwargs["idempotency_key"]
            
            self._pending[stream].append(message)
            
            # Schedule flush if not already scheduled
            if stream not in self._batch_tasks:
                self._batch_tasks[stream] = asyncio.create_task(self._flush_after_delay(stream))
            
            # Return a fake entry ID for now
            return f"pending_{uuid.uuid4().hex[:12]}"
        
        # This shouldn't be reached
        return await super().send(*args, **kwargs)
    
    async def _flush_after_delay(self, stream: str) -> None:
        """Flush batch after delay."""
        await asyncio.sleep(self.config.batch_timeout_ms / 1000)
        
        async with self._lock:
            if stream not in self._pending or not self._pending[stream]:
                self._batch_tasks.pop(stream, None)
                return
            
            messages = self._pending.pop(stream)
            self._batch_tasks.pop(stream, None)
        
        # Send batch
        try:
            stream_obj = self._streams.get(stream)
            if stream_obj:
                await stream_obj.add_batch(messages)
                self._metrics["messages_sent"] += len(messages)
                self._metrics["batches_sent"] += 1
        except Exception as e:
            self._metrics["errors"] += len(messages)
            raise


class ProducerPool:
    """Pool of producers for different stream configurations."""
    
    def __init__(self, redis_client, serializer=None):
        self._redis = redis_client
        self._serializer = serializer
        self._producers: Dict[str, Producer] = {}
        self._stream_configs: Dict[str, StreamConfig] = {}
    
    def add_stream(self, name: str, config: StreamConfig, stream) -> None:
        """Register a stream."""
        self._stream_configs[name] = config
        self._streams[name] = stream
    
    def get_producer(self, config: ProducerConfig = None) -> Producer:
        """Get or create producer."""
        key = config.default_stream if config else "default"
        if key not in self._producers:
            streams = {name: stream for name, stream in self._streams.items()}
            self._producers[key] = Producer(streams, config)
        return self._producers[key]
    
    async def close_all(self) -> None:
        """Close all producers."""
        for producer in self._producers.values():
            await producer.close()
        self._producers.clear()


# Convenience functions
async def create_producer(redis_client, 
                         streams: Dict[str, Stream],
                         config: ProducerConfig = None,
                         serializer=None) -> Producer:
    """Create and configure a producer."""
    return Producer(streams, config, serializer)


def create_stream(redis_client, config: StreamConfig, serializer=None) -> Stream:
    """Create a stream."""
    return Stream(redis_client, config, serializer)


async def create_stream_system(redis_client, 
                              stream_configs: Dict[str, StreamConfig],
                              serializer=None) -> Dict[str, Stream]:
    """Create multiple streams at once."""
    streams = {}
    for name, config in stream_configs.items():
        streams[name] = Stream(redis_client, config, serializer)
    return streams

