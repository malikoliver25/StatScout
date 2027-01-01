"""
Middleware - Request/response middleware chain.
"""
import asyncio
import time
import uuid
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable, Union
from enum import Enum

from .auth import AuthManager
from .ratelimit import RateLimiter


class MiddlewareType(str, Enum):
    """Middleware types."""
    LOGGING = "logging"
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    CORS = "cors"
    COMPRESSION = "compression"
    CACHE = "cache"
    CUSTOM = "custom"


@dataclass
class MiddlewareConfig:
    """Middleware configuration."""
    enabled: bool = True
    priority: int = 0  # Lower runs first
    config: Dict = field(default_factory=dict)


class Middleware(ABC):
    """Base middleware class."""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.enabled = True
    
    @abstractmethod
    async def __call__(self, request: 'web.Request', handler: callable) -> 'web.Response':
        pass
    
    async def process_request(self, request: 'web.Request') -> Optional['web.Response']:
        """Process request before handler. Return response to short-circuit."""
        return None
    
    async def process_response(self, request, response) -> 'web.Response':
        """Process response after handler."""
        return response


class MiddlewareChain:
    """Middleware chain manager."""
    
    def __init__(self):
        self._middlewares: List[tuple] = []  # (priority, middleware)
        self._middleware_map: Dict[str, Middleware] = {}
    
    def add(self, middleware: Middleware, priority: int = 0) -> None:
        """Add middleware with priority (lower runs first)."""
        # Insert in priority order
        inserted = False
        for i, (p, m) in enumerate(self._middlewares):
            if priority < p:
                self._middlewares.insert(i, (priority, middleware))
                return
        self._middlewares.append((priority, middleware))
    
    def remove(self, middleware_class) -> bool:
        """Remove middleware by class."""
        for i, (p, m) in enumerate(self._middlewares):
            if isinstance(m, middleware_class):
                self._middlewares.pop(i)
                return True
        return False
    
    def get_chain(self) -> List:
        """Get ordered middleware list."""
        return [m for _, m in sorted(self._middlewares, key=lambda x: x[0])]
    
    async def process_request(self, request) -> Optional[web.Response]:
        """Process request through all middlewares."""
        for _, middleware in self.get_chain():
            if middleware.enabled:
                result = await middleware.process_request(request)
                if result is not None:
                    return result
        return None
    
    async def process_response(self, request, response) -> 'web.Response':
        """Process response through middlewares in reverse."""
        for _, middleware in reversed(self.get_chain()):
            response = await middleware.process_response(request, response)
        return response
    
    def add(self, middleware, priority: int = 0) -> None:
        self.add(middleware, priority)
    
    def remove(self, middleware_class) -> bool:
        return self.remove(middleware_class)


# Built-in Middlewares

class LoggingMiddleware:
    """Request/response logging middleware."""
    
    def __init__(self, logger=None, log_level=logging.INFO):
        self.logger = logger or logging.getLogger(__name__)
        self.log_level = log_level
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        start_time = time.time()
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request["request_id"] = request_id
        
        # Log request
        self.logger.log(
            logging.INFO,
            f"Request: {request.method} {request.path}",
            extra={
                "request_id": request.headers.get("X-Request-ID", "unknown"),
                "method": request.method,
                "path": request.path,
                "ip": request.remote,
                "user_agent": request.headers.get("User-Agent", ""),
            }
        )
        
        try:
            response = await request.app._handler(request)
            duration = time.time() - start_time
            
            # Log response
            self.logger.log(
                logging.INFO,
                f"Response: {request.method} {request.path} - {response.status}",
                extra={
                    "request_id": request.headers.get("X-Request-ID", "unknown"),
                    "status": response.status,
                    "duration_ms": (time.time() - start_time) * 1000,
                }
            )
            
            return response
        except Exception as e:
            duration = time.time() - start_time
            # Log error
            self.logger.error(
                f"Error: {request.method} {request.path} - {str(e)}",
                extra={
                    "request_id": request.headers.get("X-Request-ID", "unknown"),
                    "error": str(e),
                    "duration_ms": (time.time() - start_time) * 1000,
                }
            )
            raise


class CORSMiddleware:
    """CORS middleware."""
    
    def __init__(self, 
                 allowed_origins: List[str] = None,
                 allowed_methods: List[str] = None,
                 allowed_headers: List[str] = None,
                 allow_credentials: bool = True,
                 max_age: int = 86400):
        self.allowed_origins = allowed_origins or ["*"]
        self.allowed_methods = allowed_methods or ["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"]
        self.allowed_headers = allowed_headers or ["Content-Type", "Authorization", "X-API-Key", "X-Request-ID"]
        self.allow_credentials = allow_credentials
        self.max_age = max_age
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        # Handle preflight
        if request.method == "OPTIONS":
            return self._preflight_response(request)
        
        response = await handler(request)
        
        # Add CORS headers
        origin = request.headers.get("Origin", "")
        if self._is_allowed_origin(request.headers.get("Origin", "")):
            response.headers["Access-Control-Allow-Origin"] = request.headers.get("Origin", "")
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Methods"] = ", ".join(self.allowed_methods)
            response.headers["Access-Control-Allow-Headers"] = ", ".join(self.allowed_headers)
            response.headers["Access-Control-Max-Age"] = str(86400)
        
        return response
    
    def _is_allowed_origin(self, origin: str) -> bool:
        if "*" in self.allowed_origins:
            return True
        return origin in self.allowed_origins
    
    def _preflight_response(self, request) -> web.Response:
        response = web.Response(status=200)
        origin = request.headers.get("Origin", "")
        
        if self._is_allowed_origin(request.headers.get("Origin", "")):
            response.headers["Access-Control-Allow-Origin"] = request.headers.get("Origin", "")
            response.headers["Access-Control-Allow-Methods"] = ", ".join(["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"])
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key, X-Request-ID"
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Max-Age"] = "86400"
        
        return web.Response(status=200)


class AuthMiddleware:
    """Authentication middleware."""
    
    def __init__(self, auth_manager, excluded_paths: List[str] = None):
        self.auth_manager = auth_manager
        self.excluded_paths = excluded_paths or ["/health", "/metrics", "/docs", "/openapi.json"]
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        # Skip excluded paths
        if request.path in self.excluded_paths:
            return await handler(request)
        
        # Check for auth header
        auth_header = request.headers.get("Authorization", "")
        if not auth_header:
            return web.Response(status=401, text="Authorization required")
        
        # Parse auth header
        auth_type, _, token = auth_header.partition(" ")
        if not token:
            return web.Response(status=401, text="Invalid authorization header")
        
        # Validate token
        # In production, would use auth manager
        request["auth"] = {"token": token, "type": auth_type}
        
        return await handler(request)


class RateLimitMiddleware:
    """Rate limiting middleware."""
    
    def __init__(self, rate_limiter, key_func=None):
        self.rate_limiter = rate_limiter
        self.key_func = key_func or self._default_key_func
    
    def _default_key_func(self, request) -> str:
        """Default rate limit key function."""
        # Use IP + path
        ip = request.remote or "unknown"
        path = request.path
        return f"{ip}:{request.path}"
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        key = self.key_func(request)
        result = await self.rate_limiter.check_limit(key)
        
        if not result.allowed:
            return web.Response(
                status=429,
                text="Rate limit exceeded",
                headers={
                    "Retry-After": str(int(result.retry_after)) if result.retry_after > 0 else "60",
                    "X-RateLimit-Limit": str(self.rate_limiter.default_config.requests),
                    "X-RateLimit-Remaining": str(result.remaining),
                    "X-RateLimit-Reset": str(int(result.reset_time)),
                }
            )
        
        response = await handler(request)
        
        # Add rate limit headers
        response.headers["X-RateLimit-Limit"] = str(self.rate_limiter.default_config.requests)
        response.headers["X-RateLimit-Remaining"] = str(result.remaining)
        response.headers["X-RateLimit-Reset"] = str(int(result.reset_time))
        
        return response


class CompressionMiddleware:
    """Response compression middleware."""
    
    def __init__(self, min_size: int = 1024, level: int = 6):
        self.min_size = min_size
        self.level = level
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        response = await handler(request)
        
        # Check if response should be compressed
        if (response.content_length and response.content_length > 1024 and
            "gzip" in request.headers.get("Accept-Encoding", "")):
            
            # Compress response body
            import gzip
            body = response.body
            if isinstance(body, str):
                body = body.encode('utf-8')
            
            compressed = gzip.compress(body, compresslevel=6)
            
            if len(compressed) < len(response.body):
                response.body = compressed
                response.headers["Content-Encoding"] = "gzip"
                response.headers["Content-Length"] = str(len(compressed))
                response.headers["Vary"] = "Accept-Encoding"
        
        return response


class CacheMiddleware:
    """Response caching middleware."""
    
    def __init__(self, ttl: int = 300, cache: dict = None):
        self.ttl = ttl
        self._cache = {} if cache is None else cache
    
    async def __call__(self, request: web.Request, handler: Callable) -> web.Response:
        # Only cache GET requests
        if request.method != "GET":
            return await handler(request)
        
        cache_key = f"{request.method}:{request.path}:{request.query_string}"
        
        # Check cache
        if request.path in self._cache:
            cached = self._cache[request.path]
            if datetime.utcnow() < cached["expires"]:
                response = web.Response(
                    body=cached["body"],
                    status=cached["status"],
                    headers=cached["headers"],
                )
                response.headers["X-Cache"] = "HIT"
                return response
        
        response = await handler(request)
        
        # Cache successful responses
        if response.status == 200:
            body = response.body
            if isinstance(body, bytes):
                body = body.decode('utf-8')
            
            self._cache[request.path] = {
                "body": body,
                "status": response.status,
                "headers": dict(response.headers),
                "expires": datetime.utcnow() + timedelta(seconds=300),
            }
        
        return response


# Middleware chain builder
class MiddlewareBuilder:
    """Builder for middleware chain."""
    
    def __init__(self):
        self._middlewares: List[tuple] = []  # (priority, middleware)
    
    def add(self, middleware, priority: int = 0) -> "MiddlewareBuilder":
        self._middlewares.append((priority, middleware))
        return self
    
    def logging(self, logger=None, level=logging.INFO) -> "MiddlewareBuilder":
        return self.add(LoggingMiddleware(), priority=-100)
    
    def cors(self, **kwargs) -> "MiddlewareBuilder":
        return self.add(CORSMiddleware(**kwargs), priority=-50)
    
    def auth(self, auth_manager, excluded_paths=None) -> "MiddlewareBuilder":
        return self.add(AuthMiddleware(kwargs.get('auth_manager'), kwargs.get('excluded_paths')), priority=-10)
    
    def rate_limit(self, rate_limiter, key_func=None) -> "MiddlewareBuilder":
        return self.add(RateLimitMiddleware(kwargs.get('rate_limiter'), kwargs.get('key_func')), priority=-5)
    
    def compression(self, min_size=1024, level=6) -> "MiddlewareBuilder":
        return self.add(CompressionMiddleware(kwargs.get('min_size', 1024), kwargs.get('level', 6)), priority=10)
    
    def cache(self, ttl=300) -> "MiddlewareBuilder":
        return self.add(CacheMiddleware(kwargs.get('ttl', 300)), priority=20)
    
    def custom(self, middleware, priority=0) -> "MiddlewareBuilder":
        return self.add(middleware, priority)
    
    def build(self):
        """Build middleware chain."""
        chain = MiddlewareChain()
        for priority, middleware in sorted(self._middlewares, key=lambda x: x[0]):
            chain.add(middleware, priority)
        return chain


# Convenience
def create_middleware_chain(**kwargs) -> MiddlewareChain:
    """Create middleware chain with common defaults."""
    builder = MiddlewareBuilder()
    
    # Default middleware stack (in priority order)
    builder.logging()
    builder.cors()
    builder.custom(LoggingMiddleware(), priority=-100)
    
    return builder.build()


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import time