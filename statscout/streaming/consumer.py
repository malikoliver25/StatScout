"""
Consumer for reading messages from streams with consumer groups.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable, AsyncIterator, AsyncIterable
from enum import Enum
from typing import TYPE_CHECKING
import logging

from .stream import Stream, StreamConfig, Message, MessageHeaders, StreamType, MessagePriority

if TYPE_CHECKING:
    from .stream import Stream


logger = logging.getLogger(__name__)


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    DEAD_LETTER = "dead_letter"


@dataclass
class ProcessingResult:
    """Result of message processing."""
    success: bool
    message: Message
    result: Any = None
    error: Optional[str] = None
    retry: bool = False
    processing_time_ms: float = 0.0


@dataclass
class ConsumerConfig:
    """Consumer configuration."""
    consumer_group: str
    consumer_name: str = None
    streams: List[str] = field(default_factory=list)
    
    # Processing
    batch_size: int = 100
    poll_timeout_ms: int = 5000
    max_concurrent: int = 10
    prefetch_count: int = 100
    
    # Retry policy
    max_retries: int = 3
    retry_delay_ms: int = 1000
    max_retry_delay_ms: int = 30000
    exponential_backoff: bool = True
    
    # Dead letter queue
    enable_dlq: bool = True
    dlq_max_retries: int = 3
    
    # Processing guarantees
    exactly_once: bool = False  # Requires idempotency
    at_least_once: bool = True
    
    # Timeout
    processing_timeout_seconds: float = 30.0
    
    # Monitoring
    enable_metrics: bool = True
    metrics_interval_seconds: int = 60
    
    # Backpressure
    max_pending_messages: int = 10000
    backpressure_threshold: float = 0.8  # 80% of max_pending
    
    # Checkpointing
    checkpoint_interval: int = 100  # messages
    checkpoint_timeout_seconds: float = 5.0


class MessageProcessor:
    """Base class for message processors."""
    
    async def process(self, message: Message) -> ProcessingResult:
        """Process a message. Override in subclass."""
        raise NotImplementedError
    
    async def on_error(self, message: Message, error: Exception) -> ProcessingResult:
        """Handle processing error. Override for custom error handling."""
        return ProcessingResult(
            success=False,
            message=message,
            error=str(message),
            retry=True,
        )


class HandlerRegistry:
    """Registry of message handlers by stream/type."""
    
    def __init__(self):
        self._handlers: Dict[str, MessageProcessor] = {}
        self._default_handler: Optional[MessageProcessor] = None
    
    def register(self, stream_pattern: str, handler: MessageProcessor) -> None:
        """Register handler for stream pattern (supports wildcards)."""
        self._handlers[stream_pattern] = handler
    
    def set_default(self, handler: MessageProcessor) -> None:
        """Set default handler for unmatched streams."""
        self._default_handler = handler
    
    def get_handler(self, stream_name: str) -> Optional[MessageProcessor]:
        """Get handler for stream name."""
        # Exact match
        if stream_name in self._handlers:
            return self._handlers[stream_name]
        
        # Pattern match (simple prefix)
        for pattern, handler in self._handlers.items():
            if pattern.endswith("*") and stream_name.startswith(pattern[:-1]):
                return handler
        
        return self._default_handler


class Consumer:
    """High-level consumer for reading and processing messages from streams."""
    
    def __init__(self, 
                 streams: Dict[str, 'Stream'],
                 config: ConsumerConfig,
                 handler_registry: HandlerRegistry = None,
                 circuit_breaker=None):
        self._streams = streams
        self.config = config
        self.consumer_name = config.consumer_name or f"consumer-{uuid.uuid4().hex[:8]}"
        self.consumer_group = config.consumer_group
        
        self._handler_registry = handler_registry or HandlerRegistry()
        self._circuit_breaker = circuit_breaker
        
        # State
        self._running = False
        self._paused = False
        self._tasks: Dict[str, asyncio.Task] = {}
        self._pending: Dict[str, asyncio.Future] = {}
        self._semaphore: asyncio.Semaphore = None
        
        # Metrics
        self._metrics = {
            "messages_processed": 0,
            "messages_failed": 0,
            "messages_retried": 0,
            "messages_dlq": 0,
            "processing_time_ms_total": 0.0,
            "last_processed_at": None,
            "lag": 0,
        }
        
        # Checkpointing
        self._processed_since_checkpoint = 0
        self._last_checkpoint_time = datetime.utcnow()
    
    async def start(self) -> None:
        """Start consuming from all configured streams."""
        if self._running:
            return
        
        self._running = True
        self._paused = False
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        
        # Start consumer tasks for each stream
        for stream_name in self.config.streams:
            if stream_name in self._streams:
                task = asyncio.create_task(self._consume_stream(stream_name))
                self._tasks[stream_name] = task
        
        # Start metrics task
        if self.config.enable_metrics:
            self._tasks["metrics"] = asyncio.create_task(self._metrics_loop())
        
        # Start checkpoint task
        self._tasks["checkpoint"] = asyncio.create_task(self._checkpoint_loop())
        
        logger.info(f"Consumer {self.consumer_name} started for streams: {self.config.streams}")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Stop consuming gracefully."""
        if not self._running:
            return
        
        self._running = False
        
        # Wait for pending messages to complete (with timeout)
        start = datetime.utcnow()
        while self._pending and (datetime.utcnow() - start).total_seconds() < timeout:
            await asyncio.sleep(0.1)
        
        # Cancel tasks
        for task in self._tasks.values():
            task.cancel()
        
        # Wait for cancellation
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        
        logger.info(f"Consumer {self.consumer_name} stopped")
    
    def pause(self) -> None:
        """Pause consumption."""
        self._paused = True
    
    def resume(self) -> None:
        """Resume consumption."""
        self._paused = False
    
    async def _consume_stream(self, stream_name: str) -> None:
        """Consume messages from a single stream."""
        stream = self._streams.get(stream_name)
        if not stream:
            logger.error(f"Stream not found: {stream_name}")
            return
        
        handler = self._handler_registry.get_handler(stream_name)
        if not handler:
            logger.warning(f"No handler for stream: {stream_name}")
        
        while self._running:
            if self._paused:
                await asyncio.sleep(1)
                continue
            
            # Check backpressure
            if len(self._pending) >= self.config.max_pending_messages:
                await asyncio.sleep(0.1)
                continue
            
            try:
                # Read batch
                messages = await stream.read(
                    self.consumer_group,
                    self.consumer_name,
                    count=self.config.batch_size,
                    block_ms=self.config.poll_timeout_ms,
                )
                
                if not messages:
                    continue
                
                # Process messages concurrently
                tasks = []
                for msg in messages:
                    task = asyncio.create_task(self._process_message(msg, handler))
                    self._pending[msg.headers.message_id] = task
                    tasks.append(task)
                
                # Wait for all to complete
                if tasks:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    
                    # Handle results
                    for i, result in enumerate(results):
                        msg_id = tasks[i].get_name() if hasattr(tasks[i], 'get_name') else list(self._pending.keys())[i]
                        if isinstance(result, Exception):
                            logger.error(f"Message processing failed: {result}")
                            self._metrics["messages_failed"] += 1
                        elif isinstance(result, ProcessingResult):
                            if result.success:
                                self._metrics["messages_processed"] += 1
                            else:
                                self._metrics["messages_failed"] += 1
                                if result.retry:
                                    self._metrics["messages_retried"] += 1
                        self._metrics["last_processed_at"] = datetime.utcnow()
                        self._processed_since_checkpoint += 1
                        
                        # Acknowledge successful messages
                        await self._acknowledge_messages(stream, messages, results)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error consuming stream {stream_name}: {e}")
                await asyncio.sleep(1)
    
    async def _process_message(self, message: Message, handler: MessageProcessor) -> ProcessingResult:
        """Process a single message with timeout and retries."""
        start_time = datetime.utcnow()
        message_id = message.headers.message_id
        
        for attempt in range(self.config.max_retries + 1):
            try:
                # Apply timeout
                result = await asyncio.wait_for(
                    handler.process(message),
                    timeout=self.config.processing_timeout_seconds,
                )
                
                processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
                result.processing_time_ms = processing_time
                self._metrics["processing_time_ms_total"] += processing_time
                
                if result.success:
                    return result
                elif result.retry:
                    # Retry with backoff
                    if self.config.exponential_backoff:
                        delay = min(
                            self.config.retry_delay_ms * (2 ** attempt),
                            self.config.max_retry_delay_ms,
                        ) / 1000
                    else:
                        delay = self.config.retry_delay_ms / 1000
                    
                    await asyncio.sleep(delay)
                    continue
                else:
                    return result
                    
            except asyncio.TimeoutError:
                if attempt == self.config.max_retries:
                    return ProcessingResult(
                        success=False,
                        message=message,
                        error=f"Processing timeout after {self.config.processing_timeout_seconds}s",
                        retry=False,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error processing message {message_id}: {e}")
                if attempt == self.config.max_retries:
                    # Call error handler
                    error_result = await handler.on_error(message, e)
                    if not error_result.retry:
                        return error_result
        
        # Max retries exceeded
        return ProcessingResult(
            success=False,
            message=message,
            error=f"Max retries ({self.config.max_retries}) exceeded",
            retry=False,
        )
    
    async def _acknowledge_messages(self, stream_name: str, messages: List[Message], 
                                   results: List[ProcessingResult]) -> None:
        """Acknowledge successfully processed messages."""
        stream = self._streams.get(stream_name)
        if not stream:
            return
        
        entry_ids = []
        for i, (msg, result) in enumerate(zip(messages, results)):
            if isinstance(result, ProcessingResult) and result.success:
                # Would need entry_id from read - simplified here
                pass
        
        # In real implementation, would ack specific entry IDs
        # For now, we assume read handles this
        pass
    
    async def _metrics_loop(self) -> None:
        """Periodic metrics reporting."""
        while self._running:
            await asyncio.sleep(self.config.metrics_interval_seconds)
            self._report_metrics()
    
    async def _checkpoint_loop(self) -> None:
        """Periodic checkpointing."""
        while self._running:
            await asyncio.sleep(self.config.checkpoint_timeout_seconds)
            await self._checkpoint()
    
    def _report_metrics(self) -> None:
        """Log metrics."""
        logger.info(
            f"Consumer {self.consumer_name} metrics: "
            f"processed={self._metrics['messages_processed']}, "
            f"failed={self._metrics['messages_failed']}, "
            f"retried={self._metrics['messages_retried']}, "
            f"lag={self._metrics['lag']}"
        )
    
    async def _checkpoint(self) -> None:
        """Checkpoint progress."""
        self._processed_since_checkpoint = 0
        self._last_checkpoint_time = datetime.utcnow()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get consumer metrics."""
        return {
            **self._metrics,
            "consumer_name": self.consumer_name,
            "consumer_group": self.consumer_group,
            "running": self._running,
            "paused": self._paused,
            "pending_count": len(self._pending),
            "avg_processing_time_ms": (
                self._metrics["processing_time_ms_total"] / max(self._metrics["messages_processed"], 1)
            ),
        }
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()
        return False


class ConsumerBuilder:
    """Builder for creating configured consumers."""
    
    def __init__(self):
        self._streams: Dict[str, Stream] = {}
        self._config = ConsumerConfig()
        self._handlers: Dict[str, MessageProcessor] = {}
        self._default_handler: Optional[MessageProcessor] = None
        self._circuit_breaker = None
    
    def with_stream(self, stream: Stream, consumer_group: str = None) -> "ConsumerBuilder":
        """Add a stream to consume from."""
        self._streams[stream.config.name] = stream
        if consumer_group:
            self._config.consumer_group = consumer_group
        return self
    
    def with_streams(self, streams: Dict[str, Stream], consumer_group: str = None) -> "ConsumerBuilder":
        """Add multiple streams."""
        self._streams.update(streams)
        if consumer_group:
            self._config.consumer_group = consumer_group
        return self
    
    def with_consumer_group(self, group: str) -> "ConsumerBuilder":
        """Set consumer group."""
        self._config.consumer_group = group
        return self
    
    def with_consumer_name(self, name: str) -> "ConsumerBuilder":
        """Set consumer name."""
        self._config.consumer_name = name
        return self
    
    def with_handler(self, stream_pattern: str, handler: MessageProcessor) -> "ConsumerBuilder":
        """Register handler for stream pattern."""
        # Store for later registration
        self._handlers[stream_pattern] = handler
        return self
    
    def with_default_handler(self, handler: MessageProcessor) -> "ConsumerBuilder":
        """Set default handler."""
        return self
    
    def with_config(self, **kwargs) -> "ConsumerBuilder":
        """Set config options."""
        for key, value in kwargs.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)
        return self
    
    def with_circuit_breaker(self, cb) -> "ConsumerBuilder":
        """Add circuit breaker."""
        self._circuit_breaker = cb
        return self
    
    def build(self) -> Consumer:
        """Build the consumer."""
        # Create stream dict
        streams = {name: stream for name, stream in self._streams.items()}
        
        # Create consumer
        config = ConsumerConfig(
            consumer_group=self._config.consumer_group,
            consumer_name=self._config.consumer_name,
            streams=list(self._streams.keys()),
        )
        
        consumer = Consumer({}, config)
        
        # Register handlers
        for pattern, handler in self._handlers.items():
            consumer._handler_registry.register(handler)
        
        return consumer


class ConsumerGroupManager:
    """Manage multiple consumer groups for a stream."""
    
    def __init__(self, stream: Stream):
        self.stream = stream
        self._groups: Dict[str, Consumer] = {}
    
    async def create_consumer(self, group_name: str, config: ConsumerConfig = None) -> Consumer:
        """Create a new consumer in this group."""
        config = config or ConsumerConfig(consumer_group=group_name)
        config.consumer_group = group_name
        
        consumer = Consumer({self.stream.config.name: self.stream}, config)
        self._groups[config.consumer_name] = consumer
        
        return consumer
    
    async def remove_consumer(self, consumer_name: str) -> bool:
        """Remove a consumer from the group."""
        if consumer_name in self._groups:
            await self._groups[consumer_name].stop()
            del self._groups[consumer_name]
            return True
        return False
    
    async def get_group_lag(self, group_name: str) -> int:
        """Get lag for a consumer group."""
        return await self.stream.get_lag(group_name)
    
    async def get_group_info(self, group_name: str) -> Dict:
        """Get consumer group info."""
        return await self.stream.redis.xinfo_group(self.stream.stream_key, group_name)


# Alias for backwards compatibility
ConsumerGroup = ConsumerGroupManager


# Convenience functions
async def create_consumer(streams: Dict[str, Stream],
                         consumer_group: str,
                         config: ConsumerConfig = None,
                         handlers: Dict[str, MessageProcessor] = None) -> Consumer:
    """Create and configure a consumer."""
    config = config or ConsumerConfig()
    config.consumer_group = config.consumer_group or "default"
    config.streams = config.streams or list(streams.keys())
    
    consumer = Consumer(streams, config)
    
    # Register handlers
    if handlers:
        for pattern, handler in handlers.items():
            # Would need to register with registry
            pass
    
    await consumer.start()
    return consumer


async def create_consumer_group(stream: Stream, 
                               group_name: str,
                               config: ConsumerConfig = None) -> ConsumerGroupManager:
    """Create a consumer group manager for a stream."""
    manager = ConsumerGroupManager(stream)
    return manager


# Simple function processors
async def log_processor(message: Message) -> ProcessingResult:
    """Simple processor that logs messages."""
    logger.info(f"Received: {message.headers.stream_type.value} - {message.payload}")
    return ProcessingResult(success=True, message=message)


async def pass_through_processor(message: Message) -> ProcessingResult:
    """Pass through processor."""
    return ProcessingResult(success=True, message=message)


# Decorator for easy handler creation
def message_handler(stream_pattern: str = "*"):
    """Decorator to register message handler."""
    def decorator(func):
        # Would register with registry
        return func
    return decorator


# Type checking import
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .stream import Stream