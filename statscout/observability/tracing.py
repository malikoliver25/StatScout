"""
Distributed Tracing - OpenTelemetry-based distributed tracing.
"""
import contextvars
import uuid
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from contextlib import contextmanager
from abc import ABC, abstractmethod
import threading


class SpanKind(str, Enum):
    """Span kind for OpenTelemetry compatibility."""
    INTERNAL = "internal"
    SERVER = "server"
    CLIENT = "client"
    PRODUCER = "producer"
    CONSUMER = "consumer"


class SpanStatus(str, Enum):
    """Span status."""
    UNSET = "unset"
    OK = "ok"
    ERROR = "error"


@dataclass
class Span:
    """Distributed trace span."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    kind: SpanKind = SpanKind.INTERNAL
    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    status: SpanStatus = SpanStatus.UNSET
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict] = field(default_factory=list)
    links: List[Dict] = field(default_factory=list)
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds() * 1000
        return None
    
    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value
    
    def add_event(self, name: str, attributes: Dict = None) -> None:
        self.events.append({
            "name": name,
            "timestamp": datetime.utcnow().isoformat(),
            "attributes": attributes or {},
        })
    
    def set_status(self, status: SpanStatus, message: str = "") -> None:
        self.status = status
        if message:
            self.attributes["error.message"] = message
    
    def end(self, status: SpanStatus = SpanStatus.OK) -> None:
        self.end_time = datetime.utcnow()
        self.status = status


@dataclass
class TraceContext:
    """Trace context for propagation."""
    trace_id: str
    span_id: str
    trace_flags: int = 1  # sampled
    trace_state: str = ""
    
    def to_headers(self) -> Dict[str, str]:
        return {
            "traceparent": f"00-{self.trace_id}-{self.span_id}-{self.trace_flags:02x}",
            "tracestate": self.trace_state,
        }
    
    @classmethod
    def from_headers(cls, headers: Dict[str, str]) -> "TraceContext":
        traceparent = headers.get("traceparent", "")
        parts = traceparent.split("-")
        if len(parts) >= 3:
            return cls(
                trace_id=parts[1],
                span_id=parts[2],
                trace_flags=int(parts[3], 16) if len(parts) > 3 else 1,
                trace_state=headers.get("tracestate", ""),
            )
        return cls(
            trace_id=str(uuid.uuid4()).replace("-", ""),
            span_id=str(uuid.uuid4().hex[:16]),
        )


class TraceExporter(ABC):
    """Abstract trace exporter."""
    
    @abstractmethod
    async def export(self, spans: List) -> None:
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        pass


class ConsoleExporter(TraceExporter):
    """Console trace exporter for development."""
    
    async def export(self, spans: List) -> None:
        for span in spans:
            print(f"Span: {span.name} [{span.trace_id}:{span.span_id}] "
                  f"duration={span.duration_ms}ms status={span.status.value}")
    
    async def shutdown(self) -> None:
        pass


class OTLPExporter(TraceExporter):
    """OTLP trace exporter."""
    
    def __init__(self, endpoint: str = "http://localhost:4317", headers: Dict = None):
        self.endpoint = endpoint
        self.headers = headers or {}
    
    async def export(self, spans: List) -> None:
        # Would send to OTLP endpoint
        pass
    
    async def shutdown(self) -> None:
        pass


class Tracer:
    """
    Distributed tracer for creating and managing spans.
    
    Features:
    - OpenTelemetry-compatible API
    - Context propagation
    - Multiple exporters
    - Sampling
    - Baggage propagation
    """
    
    def __init__(self, service_name: str, exporters: List = None, sampler=None):
        self.service_name = service_name
        self.exporters = exporters or [ConsoleExporter()]
        self.sampler = sampler or (lambda _: True)
        self._spans: List = []
        self._current_span: contextvars.ContextVar = contextvars.ContextVar("current_span")
        self._current_context: contextvars.ContextVar = contextvars.ContextVar("current_context")
        self._lock = threading.Lock()
    
    def start_span(self, 
                   name: str, 
                   kind: SpanKind = SpanKind.INTERNAL,
                   parent_context: Optional[TraceContext] = None,
                   attributes: Dict = None,
                   links: List = None) -> Span:
        """Start a new span."""
        trace_id = str(uuid.uuid4()).replace("-", "")
        span_id = str(uuid.uuid4().hex[:16])
        
        # Get parent from context or parameter
        parent_context = parent_context or self._current_context.get()
        parent_span = self._current_span.get()
        
        if parent_context:
            trace_id = parent_context.trace_id
            parent_span_id = parent_context.span_id
        elif parent_span:
            trace_id = parent_span.trace_id
            parent_span_id = parent_span.span_id
        else:
            trace_id = trace_id
            parent_span_id = None
        
        span = Span(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=name,
            kind=kind,
        )
        
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        
        if links:
            span.links = links
        
        # Set as current span
        token = self._current_span.set(span)
        span._token = token
        
        # Create child context
        child_context = TraceContext(
            trace_id=trace_id,
            span_id=span_id,
        )
        context_token = self._current_context.set(child_context)
        span._context_token = context_token
        
        return span
    
    def end_span(self, span: Span, status: str = "ok") -> None:
        """End a span and export."""
        span.end(getattr(SpanStatus, status.upper(), SpanStatus.OK))
        
        with self._lock:
            self._spans.append(span)
        
        # Clear current span
        if hasattr(span, '_token'):
            self._current_span.reset(span._token)
        if hasattr(span, '_context_token'):
            self._current_context.reset(span._context_token)
        
        # Export if needed
        if len(self._spans) >= 100:
            self._export_spans()
    
    @contextmanager
    def span(self, name: str, **kwargs):
        """Context manager for creating spans."""
        span = self.start_span(name, **kwargs)
        try:
            yield span
        except Exception as e:
            span.set_status(SpanStatus.ERROR, str(e))
            raise
        finally:
            self.end_span(span)
    
    def get_current_span(self) -> Optional[Span]:
        """Get current active span."""
        return self._current_span.get()
    
    def get_current_context(self) -> Optional[TraceContext]:
        """Get current trace context."""
        return self._current_context.get()
    
    def inject_context(self, carrier: Dict[str, str]) -> None:
        """Inject trace context into carrier (headers)."""
        context = self._current_context.get()
        if context:
            for k, v in context.to_headers().items():
                carrier[k] = v
    
    def extract_context(self, carrier: Dict[str, str]) -> TraceContext:
        """Extract trace context from carrier (headers)."""
        return TraceContext.from_headers(carrier)
    
    def add_event(self, name: str, attributes: Dict = None) -> None:
        """Add event to current span."""
        span = self.get_current_span()
        if span:
            span.add_event(name, attributes)
    
    def set_attribute(self, key: str, value: Any) -> None:
        """Set attribute on current span."""
        span = self.get_current_span()
        if span:
            span.set_attribute(key, value)
    
    def record_exception(self, exc: Exception) -> None:
        """Record exception on current span."""
        span = self.get_current_span()
        if span:
            span.set_status(SpanStatus.ERROR, str(exc))
            span.add_event("exception", {
                "exception.type": type(exc).__name__,
                "exception.message": str(exc),
            })
    
    async def _export_spans(self) -> None:
        """Export spans to all exporters."""
        with self._lock:
            spans = self._spans[:]
            self._spans.clear()
        
        for exporter in self.exporters:
            try:
                await exporter.export(spans)
            except Exception as e:
                print(f"Exporter error: {e}")
    
    def force_flush(self) -> None:
        """Force flush all spans."""
        self._export_spans()
    
    async def shutdown(self) -> None:
        """Shutdown tracer."""
        self.force_flush()
        for exporter in self.exporters:
            await exporter.shutdown()
    
    def get_active_spans_count(self) -> int:
        return len(self._spans)


# Context management
_current_span = contextvars.ContextVar("current_span")
_current_context = contextvars.ContextVar("current_context")


def get_current_span() -> Optional[Span]:
    """Get current span from context."""
    return _current_span.get()


def get_current_context() -> Optional:
    """Get current trace context."""
    pass


# Global tracer instance
_global_tracer: Optional[Tracer] = None


def get_tracer(service_name: str = "statscout") -> Tracer:
    """Get or create global tracer."""
    global _global_tracer
    if _global_tracer is None:
        _global_tracer = Tracer(service_name)
    return _global_tracer


def init_tracing(service_name: str = "statscout", 
                 exporters: List = None,
                 sampler=None) -> Tracer:
    """Initialize global tracing."""
    global _global_tracer
    _global_tracer = Tracer(service_name, exporters, sampler)
    return _global_tracer


# Convenience decorators
def trace(name: str = None, **kwargs):
    """Decorator to trace a function."""
    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.span(name or func.__name__, **kwargs) as span:
                return await func(*args, **kwargs)
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.span(name or func.__name__, **kwargs) as span:
                return func(*args, **kwargs)
        
        import asyncio
        import functools
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    return decorator


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import threading
    import functools