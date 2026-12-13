"""
API Gateway - REST/gRPC gateway with auth, rate limiting, and routing.

Features:
- REST and gRPC endpoints
- JWT/OAuth2/API Key authentication
- Rate limiting with token bucket
- Request/response validation
- Request routing and load balancing
- Circuit breaker integration
- Request/response transformation
- OpenAPI/Swagger documentation
"""
from .gateway import APIGateway, GatewayConfig, create_gateway
from .router import Router, Route, RouteMatcher, RouteBuilder, HTTPMethod
from .auth import AuthManager, JWTAuth, APIKeyAuth, OAuth2Auth, AuthResult
from .ratelimit import RateLimiter, TokenBucket, SlidingWindowLimiter, RateLimitConfig, RateLimitAlgorithm
from .validation import SchemaValidator, RequestValidator, ResponseValidator, ValidationResult, ValidationError
from .middleware import MiddlewareChain, LoggingMiddleware, CORSMiddleware, AuthMiddleware, RateLimitMiddleware, CompressionMiddleware, CacheMiddleware, MiddlewareBuilder, create_middleware_chain
from .docs import OpenAPIGenerator, OpenAPISpecBuilder, PathBuilder, OperationBuilder, create_openapi_spec, openapi_spec_builder

# Conditional gRPC imports
try:
    from .grpc import (
        GRPCGateway,
        GRPCGatewayConfig,
        GRPCService,
        HealthServicer,
        UnaryUnaryInterceptor,
        AuthInterceptor,
        LoggingInterceptor,
        RateLimitInterceptor,
        create_grpc_gateway,
    )
    GRPC_AVAILABLE = True
except ImportError:
    GRPC_AVAILABLE = False
    GRPCGateway = None
    GRPCGatewayConfig = None
    GRPCService = None
    HealthServicer = None
    UnaryUnaryInterceptor = None
    AuthInterceptor = None
    LoggingInterceptor = None
    RateLimitInterceptor = None
    create_grpc_gateway = None

__all__ = [
    "APIGateway",
    "GatewayConfig",
    "create_gateway",
    "Router",
    "Route",
    "RouteMatcher",
    "RouteBuilder",
    "HTTPMethod",
    "AuthManager",
    "JWTAuth",
    "APIKeyAuth",
    "OAuth2Auth",
    "AuthResult",
    "RateLimiter",
    "TokenBucket",
    "SlidingWindowLimiter",
    "RateLimitConfig",
    "RateLimitAlgorithm",
    "RateLimitResult",
    "SchemaValidator",
    "RequestValidator",
    "ResponseValidator",
    "ValidationResult",
    "ValidationError",
    "MiddlewareChain",
    "LoggingMiddleware",
    "CORSMiddleware",
    "AuthMiddleware",
    "RateLimitMiddleware",
    "CompressionMiddleware",
    "CacheMiddleware",
    "MiddlewareBuilder",
    "create_middleware_chain",
    "OpenAPIGenerator",
    "OpenAPISpecBuilder",
    "PathBuilder",
    "OperationBuilder",
    "create_openapi_spec",
    "openapi_spec_builder",
]

if GRPC_AVAILABLE:
    __all__.extend([
        "GRPCGateway",
        "GRPCGatewayConfig",
        "GRPCService",
        "HealthServicer",
        "UnaryUnaryInterceptor",
        "AuthInterceptor",
        "LoggingInterceptor",
        "RateLimitInterceptor",
        "create_grpc_gateway",
    ])

__version__ = "1.0.0"