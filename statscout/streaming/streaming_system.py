"""
Unified Streaming System - Main entry point for the streaming platform.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from typing import TYPE_CHECKING

import redis.asyncio as redis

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
    dlq_enabled: bool = True
    dlq_max_size: int = 100000
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9090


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
            await producer.close()
        
        # Close Redis
        if self._redis:
            await self._redis.close()
        if self._redis_pool:
            await self._redis_pool.disconnect()
        
        self._running = False
        print("Streaming system stopped")
    
    async def _create_streams(self) -> None:
        """Create all configured streams."""
        for name, config_dict in self.config.default_stream_configs.items():
            config = StreamConfig(name=name, **config_dict)
            stream = Stream(self._redis, config)
            self._streams[name] = stream
            
            # Initialize stream (create consumer groups, etc.)
            await stream.redis.xgroup_create(
                stream.config.name, "default", id="0", mkstream=True
            )
    
    async def _initialize_schemas(self) -> None:
        """Initialize common schemas."""
        from .schema import EventSchemas, initialize_schemas
        await initialize_schemas()
    
    # ============================================================
    # Stream Management
    # ============================================================
    
    def get_stream(self, name: str) -> Optional[Stream]:
        """Get stream by name."""
        return self._streams.get(name)
    
    def get_all_streams(self) -> Dict[str, Stream]:
        """Get all streams."""
        return self._streams.copy()
    
    async def create_stream(self, name: str, config: StreamConfig = None) -> Stream:
        """Create a new stream dynamically."""
        if config is None:
            config = StreamConfig(name=name)
        elif config.name != name:
            config = StreamConfig(name=name, **config.__dict__)
        
        stream = Stream(self._redis, config)
        self._streams[name] = stream
        
        # Create consumer group
        try:
            await self._redis.xgroup_create(stream.stream_key, "default", id="0", mkstream=True)
        except Exception:
            pass
        
        return stream
    
    async def delete_stream(self, name: str) -> bool:
        """Delete a stream."""
        if name not in self._streams:
            return False
        
        stream = self._streams[name]
        await self._redis.delete(stream.stream_key)
        await self._redis.delete(stream.dlq_key)
        
        del self._streams[name]
        return True
    
    # ============================================================
    # Producer Management
    # ============================================================
    
    def create_producer(self, config: ProducerConfig = None) -> Producer:
        """Create a producer."""
        producer = Producer(self._streams, config)
        self._producers[config.default_stream if config else "default"] = producer
        return producer
    
    def get_producer(self, stream_name: str = None) -> Producer:
        """Get or create producer for stream."""
        key = stream_name or "default"
        if key not in self._producers:
            config = ProducerConfig(default_stream=stream or "raw")
            self._producers[key] = Producer(self._streams, config)
        return self._producers[key]
    
    # ============================================================
    # Consumer Management
    # ============================================================
    
    def create_consumer(self, 
                       consumer_group: str,
                       streams: List[str],
                       handlers: Dict[str, 'MessageProcessor'] = None,
                       config: ConsumerConfig = None) -> Consumer:
        """Create a consumer."""
        consumer_config = config or ConsumerConfig(
            consumer_group=consumer_group,
            streams=streams,
        )
        
        streams_dict = {name: self._streams[name] for name in streams if name in self._streams}
        
        consumer = Consumer(streams_dict, config)
        
        # Register handlers
        # Would register with handler registry
        
        self._consumers[f"{consumer_group}:{config.consumer_name}"] = consumer
        return consumer
    
    def get_consumer(self, name: str) -> Optional[Consumer]:
        """Get consumer by name."""
        return self._consumers.get(name)
    
    async def start_consumer(self, consumer: Consumer) -> None:
        """Start a consumer."""
        await consumer.start()
        key = f"{consumer.config.consumer_group}:{consumer.consumer_name}"
        self._consumers[key] = consumer
    
    async def stop_consumer(self, name: str) -> bool:
        """Stop a consumer."""
        consumer = self._consumers.get(name)
        if consumer:
            await consumer.stop()
            del self._consumers[name]
            return True
        return False
    
    # ============================================================
    # Consumer Groups
    # ============================================================
    
    def get_consumer_group(self, stream_name: str) -> Optional[ConsumerGroupManager]:
        """Get consumer group manager for a stream."""
        stream = self._streams.get(stream_name)
        if stream:
            return ConsumerGroupManager(stream)
        return None
    
    # ============================================================
    # Schema Registry
    # ============================================================
    
    def get_schema_registry(self) -> SchemaRegistry:
        """Get schema registry."""
        return self._schema_registry
    
    async def register_schema(self, schema) -> None:
        """Register a schema."""
        await self._schema_registry.register(schema)
    
    async def get_schema(self, subject: str, version: int = None) -> Schema:
        return await self._schema_registry.get_schema(subject, version)
    
    # ============================================================
    # DLQ
    # ============================================================
    
    def get_dlq(self) -> 'DeadLetterQueue':
        """Get DLQ instance."""
        return self._dlq
    
    def get_dlq_manager(self) -> 'DLQManager':
        """Get DLQ manager."""
        from .dlq import DLQManager
        return DLQManager(self._dlq)
    
    # ============================================================
    # Replay
    # ============================================================
    
    def get_replay_manager(self) -> ReplayManager:
        """Get replay manager."""
        return self._replay_manager
    
    async def replay(self, config) -> None:
        """Execute replay."""
        return await self._replay_manager.replay(config)
    
    # ============================================================
    # Metrics & Health
    # ============================================================
    
    def get_metrics(self) -> Dict:
        """Get system metrics."""
        stream_metrics = {}
        for name, stream in self._streams.items():
            info = asyncio.create_task(stream.get_info())
            stream_metrics[name] = info
        
        producer_metrics = {}
        for name, prod in self._producers.items():
            producer_metrics[name] = prod.get_metrics()
        
        consumer_metrics = {}
        for name, consumer in self._consumers.items():
            consumer_metrics[name] = consumer.get_metrics()
        
        return {
            "system": self._metrics,
            "streams": stream_metrics,
            "producers": producer_metrics,
            "consumers": consumer_metrics,
            "dlq": self._dlq.get_stats() if self._dlq else {},
        }
    
    async def health_check(self) -> Dict:
        """Health check for all components."""
        health = {
            "status": "healthy",
            "redis": "unknown",
            "streams": {},
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        # Check Redis
        try:
            await self._redis.ping()
            health["redis"] = "healthy"
        except Exception:
            health["redis"] = "unhealthy"
            health["status"] = "degraded"
        
        # Check streams
        for name, stream in self._streams.items():
            try:
                info = await stream.get_info()
                health["streams"][name] = {
                    "status": "healthy",
                    "length": info.get("length", 0),
                }
            except Exception:
                health["streams"][name] = {"status": "unhealthy"}
                health["status"] = "degraded"
        
        return health
    
    # ============================================================
    # Context Manager
    # ============================================================
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()
        return False


# High-level convenience functions
async def create_streaming_system(config: StreamingSystemConfig = None) -> StreamingSystem:
    """Create and start streaming system."""
    system = StreamingSystem(config)
    await system.start()
    return system


async def create_streaming_system_with_config(redis_url: str = "redis://localhost:6379",
                                             stream_configs: Dict = None,
                                             **kwargs) -> StreamingSystem:
    """Create streaming system with simple config."""
    config = StreamingSystemConfig(
        redis_url=redis_url,
        **kwargs
    )
    
    if stream_configs:
        for name, sc in stream_configs.items():
            config.default_stream_configs[name] = sc
    
    return await create_streaming_system(config)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .stream import Stream
    from .producer import Producer
    from .consumer import Consumer, MessageProcessor