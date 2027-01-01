"""
Serialization for stream messages.
"""
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Type, TypeVar, Union
from enum import Enum
import struct

try:
    import avro.schema
    import avro.io
    import avro.datafile
    AVRO_AVAILABLE = True
except ImportError:
    AVRO_AVAILABLE = False

try:
    import google.protobuf.message
    import google.protobuf.json_format
    PROTOBUF_AVAILABLE = True
except ImportError:
    PROTOBUF_AVAILABLE = False


T = TypeVar('T')


class SerializationFormat(str, Enum):
    JSON = "json"
    AVRO = "avro"
    PROTOBUF = "protobuf"
    MSGPACK = "msgpack"
    CBOR = "cbor"


class SerializationError(Exception):
    """Serialization error."""
    pass


class DeserializationError(Exception):
    """Deserialization error."""
    pass


class Serializer(ABC):
    """Abstract serializer interface."""
    
    @property
    @abstractmethod
    def format(self) -> SerializationFormat:
        """Return serialization format."""
        pass
    
    @abstractmethod
    def serialize(self, data: Any) -> bytes:
        """Serialize data to bytes."""
        pass
    
    @abstractmethod
    def deserialize(self, data: bytes, target_type: Type = None) -> Any:
        """Deserialize bytes to data."""
        pass
    
    @abstractmethod
    def get_content_type(self) -> str:
        """Get MIME content type."""
        pass


class JsonSerializer(Serializer):
    """JSON serializer with datetime support."""
    
    def __init__(self, ensure_ascii: bool = False, sort_keys: bool = True):
        self.ensure_ascii = ensure_ascii
        self.sort_keys = sort_keys
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.JSON
    
    def serialize(self, data: Any) -> bytes:
        def default(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, uuid.UUID):
                return str(obj)
            if hasattr(obj, '__dict__'):
                return obj.__dict__
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
        
        return json.dumps(
            data,
            ensure_ascii=self.ensure_ascii,
            sort_keys=self.sort_keys,
            default=default,
            separators=(',', ':'),  # Compact
        ).encode('utf-8')
    
    def deserialize(self, data: bytes, target_type: Type = None) -> Any:
        try:
            return json.loads(data.decode('utf-8'))
        except json.JSONDecodeError as e:
            raise DeserializationError(f"Invalid JSON: {e}")
    
    def get_content_type(self) -> str:
        return "application/json"


class MsgPackSerializer(Serializer):
    """MessagePack serializer."""
    
    def __init__(self):
        try:
            import msgpack
            self._msgpack = msgpack
        except ImportError:
            raise ImportError("msgpack not installed. Install with: pip install msgpack")
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.MSGPACK
    
    def serialize(self, data: Any) -> bytes:
        def default(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, uuid.UUID):
                return str(obj)
            if hasattr(obj, '__dict__'):
                return obj.__dict__
            raise TypeError(f"Object of type {type(obj)} is not msgpack serializable")
        
        return self._msgpack.packb(data, default=default, use_bin_type=True)
    
    def deserialize(self, data: bytes, target_type: Type = None) -> Any:
        try:
            return self._msgpack.unpackb(data, raw=False, timestamp=3)
        except Exception as e:
            raise DeserializationError(f"Invalid msgpack: {e}")
    
    def get_content_type(self) -> str:
        return "application/msgpack"


class CborSerializer(Serializer):
    """CBOR serializer."""
    
    def __init__(self):
        try:
            import cbor2
            self._cbor = cbor2
        except ImportError:
            raise ImportError("cbor2 not installed. Install with: pip install cbor2")
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.CBOR
    
    def serialize(self, data: Any) -> bytes:
        return self._cbor.dumps(data)
    
    def deserialize(self, data: bytes, target_type: Type = None) -> Any:
        try:
            return self._cbor.loads(data)
        except Exception as e:
            raise DeserializationError(f"Invalid CBOR: {e}")
    
    def get_content_type(self) -> str:
        return "application/cbor"


class AvroSerializer(Serializer):
    """Avro serializer with schema registry support."""
    
    def __init__(self, schema_registry=None):
        if not AVRO_AVAILABLE:
            raise ImportError("avro not installed. Install with: pip install avro")
        
        self._schema_registry = schema_registry
        self._schemas: Dict[str, avro.schema.Schema] = {}
        self._writers: Dict[str, avro.io.DatumWriter] = {}
        self._readers: Dict[str, avro.io.DatumReader] = {}
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.AVRO
    
    def register_schema(self, subject: str, schema: avro.schema.Schema) -> None:
        """Register a schema for a subject."""
        self._schemas[subject] = schema
        self._writers[subject] = avro.io.DatumWriter(schema)
        self._readers[subject] = avro.io.DatumReader(schema)
    
    def load_schema(self, subject: str, schema_json: str) -> None:
        """Load schema from JSON string."""
        schema = avro.schema.parse(schema_json)
        self.register_schema(subject, schema)
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.AVRO
    
    def serialize(self, data: Any, subject: str = None) -> bytes:
        if subject not in self._writers:
            raise SerializationError(f"No schema registered for subject: {subject}")
        
        writer = self._writers[subject]
        bytes_writer = avro.io.BytesIO()
        encoder = avro.io.BinaryEncoder(bytes_writer)
        writer.write(data, encoder)
        return bytes_writer.getvalue()
    
    def deserialize(self, data: bytes, subject: str = None, target_type: Type = None) -> Any:
        if subject not in self._readers:
            raise DeserializationError(f"No schema registered for subject: {subject}")
        
        reader = self._readers[subject]
        bytes_reader = avro.io.BytesIO(data)
        decoder = avro.io.BinaryDecoder(bytes_reader)
        return reader.read(decoder)
    
    def get_content_type(self) -> str:
        return "avro/binary"
    
    def get_schema_id(self, subject: str) -> Optional[int]:
        """Get schema ID from registry (if using schema registry)."""
        if self._schema_registry:
            return self._schema_registry.get_schema_id(subject)
        return None


class ProtobufSerializer(Serializer):
    """Protobuf serializer."""
    
    def __init__(self, message_class: Type = None):
        if not PROTOBUF_AVAILABLE:
            raise ImportError("protobuf not installed. Install with: pip install protobuf")
        
        self._message_class = message_class
        self._type_map: Dict[str, Type] = {}
        
        if message_class:
            self.register_type(message_class)
    
    def register_type(self, message_class: Type) -> None:
        """Register a protobuf message class."""
        if not PROTOBUF_AVAILABLE:
            raise ImportError("protobuf not installed")
        
        if not issubclass(message_class, google.protobuf.message.Message):
            raise ValueError("Class must be a protobuf Message subclass")
        
        self._type_map[message_class.DESCRIPTOR.full_name] = message_class
    
    @property
    def format(self) -> SerializationFormat:
        return SerializationFormat.PROTOBUF
    
    def serialize(self, data: Any) -> bytes:
        if hasattr(data, 'SerializeToString'):
            return data.SerializeToString()
        
        # Handle dict -> protobuf conversion
        if isinstance(data, dict) and self._message_class:
            message = self._message_class()
            google.protobuf.json_format.ParseDict(data, message)
            return message.SerializeToString()
        
        raise SerializationError("Data must be a protobuf Message or dict with registered message class")
    
    def deserialize(self, data: bytes, target_type: Type = None) -> Any:
        message_class = target_type or self._message_class
        
        if not message_class:
            raise DeserializationError("No target type specified for deserialization")
        
        message = message_class()
        message.ParseFromString(data)
        return message
    
    def to_dict(self, message) -> Dict:
        """Convert protobuf message to dict."""
        return google.protobuf.json_format.MessageToDict(
            message,
            preserving_proto_field_name=True,
            including_default_value_fields=True,
        )
    
    def get_content_type(self) -> str:
        return "application/protobuf"


class SerializerRegistry:
    """Registry of serializers by format."""
    
    def __init__(self):
        self._serializers: Dict[SerializationFormat, Serializer] = {}
        self._default = SerializationFormat.JSON
        
        # Register default serializers
        self.register(JsonSerializer())
        try:
            self.register(MsgPackSerializer())
        except ImportError:
            pass
        try:
            self.register(CborSerializer())
        except ImportError:
            pass
    
    def register(self, serializer: Serializer) -> None:
        """Register a serializer."""
        self._serializers[serializer.format] = serializer
    
    def get(self, format: Union[SerializationFormat, str]) -> Serializer:
        """Get serializer by format."""
        if isinstance(format, str):
            format = SerializationFormat(format)
        serializer = self._serializers.get(format)
        if not serializer:
            raise ValueError(f"No serializer for format: {format}")
        return serializer
    
    def get_default(self) -> Serializer:
        """Get default serializer."""
        return self._serializers[self._default]
    
    def set_default(self, format: SerializationFormat) -> None:
        """Set default serialization format."""
        if format not in self._serializers:
            raise ValueError(f"Format not registered: {format}")
        self._default = format
    
    def serialize(self, data: Any, format: SerializationFormat = None) -> bytes:
        """Serialize using specified or default format."""
        serializer = self.get(format or self._default)
        return serializer.serialize(data)
    
    def deserialize(self, data: bytes, format: SerializationFormat = None) -> Any:
        """Deserialize using specified or default format."""
        serializer = self.get(format or self._default)
        return serializer.deserialize(data)


# Default registry instance
default_registry = SerializerRegistry()


# Convenience functions
def serialize(data: Any, format: SerializationFormat = SerializationFormat.JSON) -> bytes:
    """Serialize using default registry."""
    return default_registry.serialize(data, format)


def deserialize(data: bytes, format: SerializationFormat = SerializationFormat.JSON) -> Any:
    """Deserialize using default registry."""
    return default_registry.deserialize(data, format)


def get_serializer(format: SerializationFormat) -> Serializer:
    """Get serializer from default registry."""
    return default_registry.get(format)


# Content type mapping
CONTENT_TYPE_MAP = {
    SerializationFormat.JSON: "application/json",
    SerializationFormat.AVRO: "avro/binary",
    SerializationFormat.PROTOBUF: "application/protobuf",
    SerializationFormat.MSGPACK: "application/msgpack",
    SerializationFormat.CBOR: "application/cbor",
}


def get_content_type(format: SerializationFormat) -> str:
    """Get MIME content type for format."""
    return CONTENT_TYPE_MAP.get(format, "application/octet-stream")


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import google.protobuf.message