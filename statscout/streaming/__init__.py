"""
Unified Streaming Pipeline - Redis Streams based event streaming platform.

Features:
- Redis Streams for durable, ordered message delivery
- Consumer groups for parallel processing
- Exactly-once semantics with idempotency keys
- Dead letter queues for failed messages
- Stream partitioning for scalability
- Message replay and time-travel debugging
- Schema validation and evolution
- Backpressure handling
"""
from .stream import Stream, StreamConfig, StreamType, Message, MessageHeaders, MessagePriority
from .producer import Producer, ProducerConfig, ProducerConfig
from .consumer import Consumer, ConsumerConfig, ConsumerGroupManager, ConsumerGroup, MessageProcessor
from .serializer import Serializer, JsonSerializer, AvroSerializer, ProtobufSerializer
from .schema import SchemaRegistry, InMemorySchemaRegistry, Schema, SchemaVersion
from .dlq import DeadLetterQueue, DLQConfig, DLQManager
from .replay import ReplayManager, ReplayConfig, ReplayMode
from .streaming_system import StreamingSystem, StreamingSystemConfig, create_streaming_system

__all__ = [
    "Stream",
    "StreamConfig",
    "StreamType",
    "Message",
    "MessageHeaders",
    "MessagePriority",
    "Producer",
    "ProducerConfig",
    "Consumer",
    "ConsumerConfig",
    "ConsumerGroupManager",
    "ConsumerGroup",
    "MessageProcessor",
    "Serializer",
    "JsonSerializer",
    "AvroSerializer",
    "ProtobufSerializer",
    "SchemaRegistry",
    "InMemorySchemaRegistry",
    "Schema",
    "SchemaVersion",
    "DeadLetterQueue",
    "DLQConfig",
    "DLQManager",
    "ReplayManager",
    "ReplayConfig",
    "ReplayMode",
    "StreamingSystem",
    "StreamingSystemConfig",
    "create_streaming_system",
]

__version__ = "1.0.0"