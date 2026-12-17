"""
Unified Streaming System - Main entry point for the streaming platform.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from typing import TYPE_CHECKING

# Optional redis import
REDIS_AVAILABLE = False
redis = None
try:
    import redis.asyncio as _redis
    redis = _redis
    REDIS_AVAILABLE = True
except ImportError:
    pass

from .stream import Stream, StreamConfig, StreamType, MessagePriority
from .producer import Producer, ProducerConfig, ProducerPool
from .consumer import Consumer, ConsumerConfig, ConsumerGroupManager, MessageProcessor
from .schema import SchemaRegistry, InMemorySchemaRegistry, Schema, SchemaVersion, SchemaFormat
from .dlq import DeadLetterQueue, DLQConfig, DLQManager
from .replay import ReplayManager, ReplayConfig, ReplayMode

if TYPE_CHECKING:
    from .stream import Stream
    from .producer import Producer
    from .consumer import Consumer


@dataclass
class StreamingSystemConfig:
    """Global streaming system configuration."""
    redis_url: str = "redis://localhost:6379"
    redis_pool_size: int = 20
    
    # Default stream configs
    default_stream_configs: Dict[str, Dict] = field(default_factory=lambda: {
        "raw": {"stream_type": "raw", "max_length": 1000000},
        "enriched": {"stream_type": "enriched", "max_length": 500000},
        "signals": {"stream_type": "signals", "max_length": 100000},
        "orders": {"stream_type": "orders", "max_length": 100000},
        "fills": {"stream_type": "fills", "max_length": 100000},
        "risk": {"stream_type": "risk", "max_length": 100000},
        "metrics": {"stream_type": "metrics", "max_length": 500000},
        "audit": {"stream_type": "audit", "max_length": 1000000},
    })
    
    # Serialization
    default_serialization: str = "json"
    
    # Schema registry
    schema_registry_type: str = "memory"
    
    # DLQ
    dlq_max_size: int = 10000
    
    # Replay
    replay_buffer_size: int = 100000


if REDIS_AVAILABLE:
    class StreamingSystem:
        """
        Unified Streaming System - Main entry point for the streaming platform.
        
        Integrates:
        - Redis Streams for durable messaging
        - Producer/Consumer with consumer groups
        - Schema Registry for schema evolution
        - Dead Letter Queue for failed messages
        - Replay Manager for debugging
        - Schema Registry for validation
        """
        
        def __init__(self, config: StreamingSystemConfig = None):
            self.config = config or StreamingSystemConfig()
            
            # Core components
            self._redis: Optional[redis.Redis] = None
            self._streams: Dict[str, Stream] = {}
            self._producers: Dict[str, Producer] = {}
            self._consumers: Dict[str, Consumer] = {}
            self._consumer_groups: Dict[str, ConsumerGroupManager] = {}
            
            # Infrastructure
            self._schema_registry = InMemorySchemaRegistry()
            self._dlq = None
            self._replay_manager = None
            
            # State
            self._running = False
            self._redis_pool = None
            
            # Metrics
            self._metrics = {
                "started_at": None,
                "messages_produced": 0,
                "messages_consumed": 0,
                "errors": 0,
            }
        
        async def start(self) -> None:
            """Start the streaming system."""
            if self._running:
                return
            
            # Create Redis connection pool
            self._redis_pool = redis.ConnectionPool.from_url(
                self.config.redis_url,
                max_connections=self.config.redis_pool_size,
                decode_responses=False,
            )
            self._redis = redis.Redis(connection_pool=self._redis_pool)
            
            # Test connection
            await self._redis.ping()
            
            # Create streams
            await self._create_streams()
            
            # Initialize infrastructure
            self._dlq = DeadLetterQueue(self._redis)
            self._replay_manager = ReplayManager(self._redis, {})
            
            # Initialize schema registry
            await self._initialize_schemas()
            
            # Update replay manager with streams
            self._replay_manager.streams = self._streams
            
            self._running = True
            self._metrics["started_at"] = datetime.utcnow()
            
            print(f"Streaming system started with {len(self._streams)} streams")
        
        async def stop(self) -> None:
            """Stop the streaming system."""
            if not self._running:
                return
            
            # Stop all consumers
            for consumer in self._consumers.values():
                await consumer.stop()
            
            # Close producers
            for producer in self._producers.values():
                await producer.stop()
            
            # Close Redis connections
            if self._redis:
                await self._redis.close()
            if self._redis_pool:
                await self._redis_pool.disconnect()
            
            self._running = False
            print("Streaming system stopped")
        
        async def _create_streams(self) -> None:
            """Create default streams."""
            for name, stream_config in self.config.default_stream_configs.items():
                config = StreamConfig(
                    name=name,
                    stream_type=stream_config.get("stream_type", "raw"),
                    max_length=stream_config.get("max_length", 1000000),
                )
                stream = Stream(config, self._redis)
                await stream.ensure_exists()
                self._streams[name] = stream
        
        async def _initialize_schemas(self) -> None:
            """Initialize default schemas."""
            pass
        
        def get_stream(self, name: str) -> Optional[Stream]:
            """Get stream by name."""
            return self._streams.get(name)
        
        def get_or_create_stream(self, name: str, stream_type: StreamType = None) -> Stream:
            """Get or create a stream."""
            if name in self._streams:
                return self._streams[name]
            
            config = StreamConfig(
                name=name,
                stream_type=stream_type or StreamType.RAW,
                max_length=1000000,
            )
            stream = Stream(config, self._redis)
            self._streams[name] = stream
            return stream
        
        def create_producer(self, name: str, config: ProducerConfig = None) -> Producer:
            """Create a producer."""
            if config is None:
                config = ProducerConfig()
            producer = Producer(config, self._redis)
            self._producers[name] = producer
            return producer
        
        def create_consumer(self, name: str, stream_name: str, config: ConsumerConfig = None) -> Consumer:
            """Create a consumer."""
            if stream_name not in self._streams:
                raise ValueError(f"Stream '{stream_name}' does not exist")
            if config is None:
                config = ConsumerConfig(stream=stream_name)
            consumer = Consumer(config, self._streams[stream_name], self._redis)
            self._consumers[name] = consumer
            return consumer
        
        async def register_schema(self, schema: Schema) -> None:
            """Register a schema."""
            await self._schema_registry.register(schema)
        
        async def validate_message(self, stream_name: str, message: Dict) -> bool:
            """Validate message against schema."""
            return await self._schema_registry.validate(stream_name, message)
        
        @property
        def metrics(self) -> Dict:
            """Get streaming metrics."""
            return self._metrics.copy()
        
        @property
        def is_running(self) -> bool:
            """Check if streaming system is running."""
            return self._running


    def create_streaming_system(config: StreamingSystemConfig = None):
        """Factory function for StreamingSystem."""
        return StreamingSystem(config)
else:
    # Placeholder when redis is not available
    class StreamingSystem:
        def __init__(self, *args, **kwargs):
            raise ImportError("redis not installed - Streaming system requires redis.asyncio")
        
        def __getattr__(self, name):
            raise ImportError("redis not installed - Streaming system requires redis.asyncio")
    
    def create_streaming_system(config=None):
        raise ImportError("redis not installed - Streaming system requires redis.asyncio")