"""
Structured Logging - Structured logging with correlation IDs and context.
"""
import logging
import json
import uuid
import sys
import threading
import contextvars
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Union
from contextlib import contextmanager
from contextvars import ContextVar
import json


@dataclass
class LogContext:
    """Log context with correlation ID and metadata."""
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = ""
    span_id: str = ""
    service_name: str = "statscout"
    environment: str = "development"
    version: str = ""
    custom_fields: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "correlation_id": self.correlation_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "service_name": self.service_name,
            "environment": self.environment,
            "version": self.version,
            **self.custom_fields,
        }
    
    def merge(self, other: "LogContext") -> "LogContext":
        """Merge with another context, keeping non-empty values from other."""
        return LogContext(
            correlation_id=other.correlation_id or self.correlation_id,
            trace_id=other.trace_id or self.trace_id,
            span_id=other.span_id or self.span_id,
            service_name=other.service_name or self.service_name,
            environment=other.environment or self.environment,
            version=other.version or self.version,
            custom_fields={**self.custom_fields, **other.custom_fields},
        )


# Context variables for logging
_log_context: contextvars.ContextVar = contextvars.ContextVar("log_context")


def get_log_context() -> "LogContext":
    """Get current log context."""
    return _log_context.get()


def set_log_context(context: "LogContext") -> None:
    """Set log context."""
    _log_context.set(context)


def get_correlation_id() -> str:
    """Get current correlation ID."""
    context = get_log_context()
    return context.correlation_id if context else str(uuid.uuid4())


def set_correlation_id(correlation_id: str) -> None:
    """Set correlation ID in current context."""
    context = get_log_context()
    context.correlation_id = context.correlation_id


class CorrelationIdFilter(logging.Filter):
    """Logging filter to add correlation ID to log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        context = get_log_context()
        if context:
            record.correlation_id = context.correlation_id
            record.trace_id = context.trace_id
            record.span_id = context.span_id
            record.service_name = context.service_name
            record.environment = context.environment
        else:
            record.correlation_id = str(uuid.uuid4())
            record.trace_id = ""
            record.span_id = ""
            record.service_name = "statscout"
            record.environment = "development"
        return True


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def __init__(self, include_extra: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.include_extra = include_extra
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", ""),
            "trace_id": getattr(record, "trace_id", ""),
            "span_id": getattr(record, "span_id", ""),
            "service_name": getattr(record, "service_name", "statscout"),
            "environment": getattr(record, "environment", "development"),
        }
        
        # Add exception info
        if record.exc_info:
            self.formatException(record.exc_info)
            log_data["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields
        extra_fields = {}
        for key, value in record.__dict__.items():
            if key not in {
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "lineno", "funcName", "created",
                "msecs", "relativeCreated", "thread", "threadName",
                "processName", "process", "exc_info", "exc_text",
                "stack_info", "msg", "message", "correlation_id",
                "trace_id", "span_id", "service_name", "environment"
            }:
                extra_fields[key] = value
        
        if self.include_extra and extra_fields:
            extra = {k: v for k, v in extra_fields.items() 
                    if not k.startswith("_")}
            if extra:
                log_data["extra"] = extra
        
        return json.dumps(log_data, default=str)


class StructuredLogger:
    """Structured logger with context support."""
    
    def __init__(self, name: str, service_name: str = "statscout"):
        self.logger = logging.getLogger(name)
        self.service_name = service_name
        self._context = LogContext(service_name=service_name)
        
        # Add correlation ID filter
        self.logger.addFilter(CorrelationIdFilter())
        
        # Set up handler if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(StructuredFormatter())
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    @property
    def context(self) -> LogContext:
        return self._context
    
    def set_context(self, context: LogContext) -> None:
        self._context = context
    
    def bind(self, **kwargs) -> "StructuredLogger":
        """Create new logger with additional context."""
        new_logger = StructuredLogger(self.logger.name, self.service_name)
        new_logger._context = self._context.merge(
            LogContext(custom_fields=kwargs)
        )
        new_logger.logger = self.logger
        return new_logger
    
    def _log(self, level: int, message: str, **kwargs) -> None:
        extra = {
            "correlation_id": self._context.correlation_id,
            "trace_id": self._context.trace_id,
            "span_id": self._context.span_id,
            "service_name": self._context.service_name,
            "environment": self._context.environment,
            **kwargs,
        }
        self.logger.log(logging.INFO, message, extra=extra)
    
    def debug(self, message: str, **kwargs) -> None:
        self._log(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs) -> None:
        self._log(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        self._log(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs) -> None:
        self._log(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs) -> None:
        self._log(logging.CRITICAL, message, **kwargs)
    
    def exception(self, message: str, **kwargs) -> None:
        self.logger.exception(message, extra={
            "correlation_id": self._context.correlation_id,
            "trace_id": self._context.trace_id,
            "span_id": self._context.span_id,
        })
    
    @contextmanager
    def context(self, **kwargs) -> "LogContext":
        """Temporary context manager."""
        old_context = self._context
        new_context = self._context.merge(LogContext(custom_fields=kwargs))
        self._context = new_context
        try:
            yield self._context
        finally:
            self._context = old_context


class LogContextManager:
    """Manager for log contexts."""
    
    def __init__(self):
        self._contexts: Dict[str, LogContext] = {}
    
    def create_context(self, 
                      correlation_id: str = None,
                      trace_id: str = "",
                      span_id: str = "",
                      service_name: str = "statscout",
                      environment: str = "development",
                      **kwargs) -> LogContext:
        """Create a new log context."""
        context = LogContext(
            correlation_id=correlation_id or str(uuid.uuid4()),
            trace_id=trace_id,
            span_id=span_id,
            service_name=service_name,
            environment=environment,
            custom_fields={},
        )
        return context
    
    def get_context(self, correlation_id: str) -> Optional[LogContext]:
        return self._contexts.get(correlation_id)
    
    def set_context(self, correlation_id: str, context: LogContext) -> None:
        self._contexts[correlation_id] = context
    
    def remove_context(self, correlation_id: str) -> bool:
        if correlation_id in self._contexts:
            del self._contexts[correlation_id]
            return True
        return False


# Global logger registry
_loggers: Dict[str, StructuredLogger] = {}
_log_context_manager = LogContextManager()


def get_logger(name: str) -> StructuredLogger:
    """Get or create structured logger."""
    if name not in _loggers:
        _loggers[name] = StructuredLogger(name)
    return _loggers[name]


def get_log_context_manager() -> LogContextManager:
    return _log_context_manager


def setup_logging(level: int = logging.INFO, 
                 format: str = "json",
                 service_name: str = "statscout") -> None:
    """Configure global logging."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Set up root logger with correlation ID filter
    root_logger = logging.getLogger()
    root_logger.addFilter(CorrelationIdFilter())
    
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(handler)
    
    root_logger.setLevel(level)


def get_logger(name: str) -> StructuredLogger:
    return get_logger(name)


def get_correlation_id() -> str:
    """Get current correlation ID from context."""
    from contextvars import ContextVar
    _log_context: ContextVar = ContextVar("log_context")
    context = _log_context.get()
    return context.correlation_id if context else str(uuid.uuid4())


@contextmanager
def log_context(**kwargs) -> LogContext:
    """Context manager for temporary log context."""
    old_context = _log_context.get()
    new_context = LogContext(custom_fields=kwargs)
    _log_context.set(new_context)
    try:
        yield new_context
    finally:
        _log_context.set(kwargs.get("_old_context"))


def with_correlation_id(correlation_id: str):
    """Decorator to set correlation ID for a function."""
    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            old_context = _log_context.get()
            context = LogContext(correlation_id=correlation_id)
            _log_context.set(context)
            try:
                return await func(*args, **kwargs)
            finally:
                _log_context.set(_log_context.get())
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            old_context = _log_context.get()
            context = LogContext(correlation_id=correlation_id)
            _log_context.set(context)
            try:
                return func(*args, **kwargs)
            finally:
                _log_context.set(_log_context.get())
        
        import asyncio
        import functools
        if asyncio.iscoroutinefunction(func):
            return functools.wraps(func)(async_wrapper)
        return functools.wraps(func)(sync_wrapper)
    
    return decorator


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import sys
    import functools