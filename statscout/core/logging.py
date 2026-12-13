"""
Structured logging for StatScout with graceful fallback.
Uses structlog if available, otherwise falls back to stdlib logging.
"""
import sys
import os
import logging
import uuid
import time
from typing import Any, Dict, Optional
from contextvars import ContextVar
from functools import wraps
from datetime import datetime


# Try to import structlog, gracefully degrade if unavailable
try:
    import structlog
    HAS_STRUCTLOG = True
except ImportError:
    HAS_STRUCTLOG = False
    structlog = None


# Context variables for correlation IDs
correlation_id_var: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)
request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_correlation_id() -> str:
    """Get or create correlation ID for current context."""
    cid = correlation_id_var.get()
    if cid is None:
        cid = str(uuid.uuid4())[:8]
        correlation_id_var.set(cid)
    return cid


def set_correlation_id(cid: str) -> None:
    """Set correlation ID for current context."""
    correlation_id_var.set(cid)


def get_request_id() -> str:
    """Get or create request ID for current context."""
    rid = request_id_var.get()
    if rid is None:
        rid = str(uuid.uuid4())[:8]
        request_id_var.set(rid)
    return rid


def set_request_id(rid: str) -> None:
    """Set request ID for current context."""
    request_id_var.set(rid)


def clear_context() -> None:
    """Clear correlation and request IDs."""
    correlation_id_var.set(None)
    request_id_var.set(None)


# Base logger class that works with or without structlog
class StatscoutLogger:
    """Unified logger interface."""
    
    def __init__(self, name: str = None):
        self._name = name or "statscout"
        if HAS_STRUCTLOG:
            self._logger = structlog.get_logger(name)
        else:
            self._logger = logging.getLogger(name)
            # Add correlation/request ID filter
            self._logger.addFilter(CorrelationFilter())
    
    def _get_extra(self, **kwargs) -> Dict:
        """Get extra dict with correlation IDs."""
        extra = {"correlation_id": get_correlation_id(), "request_id": get_request_id()}
        extra.update(kwargs)
        return extra
    
    def _format_msg(self, msg: str, **kwargs) -> str:
        """Format message with key=value pairs."""
        parts = [msg]
        for k, v in kwargs.items():
            parts.append(f"{k}={v}")
        return " ".join(parts)
    
    def debug(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.debug(msg, **kwargs)
        else:
            self._logger.debug(self._format_msg(msg, **self._get_extra(**kwargs)))
    
    def info(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.info(msg, **kwargs)
        else:
            self._logger.info(self._format_msg(msg, **self._get_extra(**kwargs)))
    
    def warning(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.warning(msg, **kwargs)
        else:
            self._logger.warning(self._format_msg(msg, **self._get_extra(**kwargs)))
    
    def error(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.error(msg, **kwargs)
        else:
            self._logger.error(self._format_msg(msg, **self._get_extra(**kwargs)))
    
    def critical(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.critical(msg, **kwargs)
        else:
            self._logger.critical(self._format_msg(msg, **self._get_extra(**kwargs)))
    
    def exception(self, msg: str, **kwargs) -> None:
        if HAS_STRUCTLOG:
            self._logger.exception(msg, **kwargs)
        else:
            self._logger.exception(self._format_msg(msg, **self._get_extra(**kwargs)))


class CorrelationFilter(logging.Filter):
    """Filter to add correlation IDs to stdlib log records."""
    
    def filter(self, record):
        record.correlation_id = get_correlation_id()
        record.request_id = get_request_id()
        return True


# Configure stdlib logging as fallback
def configure_logging(
    level: str = "INFO",
    json_output: bool = False,
    log_file: Optional[str] = None,
) -> None:
    """
    Configure logging for StatScout.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        json_output: If True and structlog available, output JSON
        log_file: Optional file path for log output
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    
    if HAS_STRUCTLOG and json_output:
        # Use structlog JSON renderer
        import structlog as sl
        formatter = sl.stdlib.ProcessorFormatter(
            processor=sl.processors.JSONRenderer(),
            foreign_pre_chain=[
                sl.stdlib.add_logger_name,
                sl.stdlib.add_log_level,
                add_service_name,
                add_timestamp,
                add_correlation_id,
            ],
        )
    else:
        # Use standard formatter with correlation IDs
        fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(correlation_id)s | %(request_id)s | %(message)s"
        formatter = logging.Formatter(fmt)
    
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # If structlog available, configure it too
    if HAS_STRUCTLOG:
        processors = [
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            add_service_name,
            add_timestamp,
            add_correlation_id,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
        ]
        
        if json_output:
            processors.append(structlog.processors.JSONRenderer())
        else:
            processors.append(structlog.dev.ConsoleRenderer(colors=True))
        
        structlog.configure(
            processors=processors,
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )


def add_service_name(logger, method_name, event_dict):
    """Add service name."""
    event_dict["service"] = "statscout"
    return event_dict


def add_timestamp(logger, method_name, event_dict):
    """Add ISO timestamp."""
    event_dict["timestamp"] = datetime.utcnow().isoformat() + "Z"
    return event_dict


def add_correlation_id(logger, method_name, event_dict):
    """Add correlation ID to log entries."""
    cid = correlation_id_var.get()
    if cid:
        event_dict["correlation_id"] = cid
    rid = request_id_var.get()
    if rid:
        event_dict["request_id"] = rid
    return event_dict


def get_logger(name: str = None) -> StatscoutLogger:
    """Get a structured logger instance."""
    return StatscoutLogger(name)


# Performance timing decorator
def timed(operation: str = None):
    """Decorator to time function execution and log duration."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger(func.__module__)
            op_name = operation or func.__name__
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                duration = time.perf_counter() - start
                logger.info(
                    f"{op_name} completed",
                    operation=op_name,
                    duration_ms=round(duration * 1000, 2),
                    status="success",
                )
                return result
            except Exception as e:
                duration = time.perf_counter() - start
                logger.error(
                    f"{op_name} failed",
                    operation=op_name,
                    duration_ms=round(duration * 1000, 2),
                    status="error",
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
        return wrapper
    return decorator


# Async version
def async_timed(operation: str = None):
    """Async decorator to time function execution and log duration."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            logger = get_logger(func.__module__)
            op_name = operation or func.__name__
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                duration = time.perf_counter() - start
                logger.info(
                    f"{op_name} completed",
                    operation=op_name,
                    duration_ms=round(duration * 1000, 2),
                    status="success",
                )
                return result
            except Exception as e:
                duration = time.perf_counter() - start
                logger.error(
                    f"{op_name} failed",
                    operation=op_name,
                    duration_ms=round(duration * 1000, 2),
                    status="error",
                    error=str(e),
                    error_type=type(e).__name__,
                )
                raise
        return wrapper
    return decorator


# Context manager for operation timing
class TimedOperation:
    """Context manager for timing operations."""
    
    def __init__(self, operation: str, logger: StatscoutLogger = None, **extra):
        self.operation = operation
        self.logger = logger or get_logger(__name__)
        self.extra = extra
        self.start = None
    
    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.perf_counter() - self.start
        if exc_type is None:
            self.logger.info(
                f"{self.operation} completed",
                operation=self.operation,
                duration_ms=round(duration * 1000, 2),
                status="success",
                **self.extra,
            )
        else:
            self.logger.error(
                f"{self.operation} failed",
                operation=self.operation,
                duration_ms=round(duration * 1000, 2),
                status="error",
                error=str(exc_val),
                error_type=exc_type.__name__,
                **self.extra,
            )
        return False  # Don't suppress exceptions


# Initialize logging on module import
_logging_configured = False

def ensure_logging_configured() -> None:
    """Ensure logging is configured (call once at startup)."""
    global _logging_configured
    if not _logging_configured:
        json_output = os.environ.get("STATSCOUT_LOG_JSON", "").lower() in ("1", "true", "yes")
        log_file = os.environ.get("STATSCOUT_LOG_FILE")
        level = os.environ.get("STATSCOUT_LOG_LEVEL", "INFO")
        configure_logging(level=level, json_output=json_output, log_file=log_file)
        _logging_configured = True


# Auto-configure on import
ensure_logging_configured()