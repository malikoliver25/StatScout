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
from .middleware import MiddlewareChain, LoggingMiddleware, CORSMiddleware, AuthMiddleware, RateLimitMiddleware, CompressionMiddleware, CacheMiddleware, MiddlewareBuilder
from .grpc import GRPCGateway, GRPCGatewayConfig, GRPCService, HealthServicer
from .docs import OpenAPIGenerator, OpenAPIGenerator, OpenAPISpecBuilder, PathBuilder, OperationBuilder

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
    "FixedWindowLimiter",
    "SlidingWindowLogLimiter",
    "RateLimiter",
    "RateLimitConfig",
    "RateLimitAlgorithm",
    "RateLimitResult",
    "SchemaValidator",
    "RequestValidator",
    "ResponseValidator",
    "ValidationResult",
    "ValidationError",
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
    "GRPCGateway",
    "GRPCGatewayConfig",
    "GRPCService",
    "HealthServicer",
    "UnaryUnaryInterceptor",
    "AuthInterceptor",
    "LoggingInterceptor",
    "RateLimitInterceptor",
    "OpenAPIGenerator",
    "OpenAPISpecBuilder",
    "PathBuilder",
    "OperationBuilder",
    "create_openapi_spec",
    "openapi_spec_builder",
    "GRPCGateway",
    "GRPCGatewayConfig",
    "GRPCService",
    "HealthServicer",
    "UnaryUnaryInterceptor",
    "AuthInterceptor",
    "LoggingInterceptor",
    "RateLimitInterceptor",
    "create_grpc_gateway",
    "create_openapi_spec",
    "openapi_spec_builder",
]

__version__ = "1.0.0"