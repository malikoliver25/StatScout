"""
API Gateway Core - Main gateway implementation.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import asyncio
from aiohttp import web, ClientSession

from .router import Router, Route
from .auth import AuthManager
from .ratelimit import RateLimiter
from .middleware import MiddlewareChain
from .validation import RequestValidator, ResponseValidator


class GatewayState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class GatewayConfig:
    """API Gateway configuration."""
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    
    # Request limits
    max_request_size: int = 10 * 1024 * 1024  # 10MB
    request_timeout: float = 30.0
    
    # SSL
    ssl_cert: str = ""
    ssl_key: str = ""
    
    # CORS
    cors_enabled: bool = True
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    
    # Health check
    health_check_path: str = "/health"
    health_check_interval: int = 30
    
    # Metrics
    metrics_enabled: bool = True
    metrics_path: str = "/metrics"
    
    # OpenAPI
    openapi_enabled: bool = True
    openapi_path: str = "/openapi.json"
    swagger_path: str = "/docs"


class APIGateway:
    """
    API Gateway - Main entry point for all API traffic.
    
    Features:
    - Request routing with pattern matching
    - Authentication and authorization
    - Rate limiting
    - Request/response validation
    - Middleware chain
    - Health checks
    - Metrics collection
    - OpenAPI/Swagger documentation
    """
    
    def __init__(self, config: GatewayConfig = None):
        self.config = config or GatewayConfig()
        self.router = Router()
        self.auth_manager = AuthManager()
        self.rate_limiter = RateLimiter()
        self.middleware_chain = MiddlewareChain()
        self.request_validator = RequestValidator()
        self.response_validator = ResponseValidator()
        
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._state = GatewayState.STOPPED
        self._routes: Dict[str, Any] = {}
        self._metrics = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_failed": 0,
            "latency_sum": 0.0,
            "latency_count": 0,
        }
    
    async def start(self) -> None:
        """Start the API gateway."""
        if self._state != GatewayState.STOPPED:
            return
        
        self._state = GatewayState.STARTING
        
        # Create aiohttp application
        self._app = web.Application(
            middlewares=[self._middleware_factory()],
            client_max_size=10 * 1024 * 1024,  # 10MB
        )
        
        # Setup routes
        self._setup_routes()
        
        # Setup middleware
        self._setup_middleware()
        
        # Create runner
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        
        # Create site
        ssl_context = None
        if self.config.ssl_cert and self.config.ssl_key:
            import ssl
            ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ssl_context.load_cert_chain(self.config.ssl_cert, self.config.ssl_key)
        
        self._site = web.TCPSite(
            self._runner,
            self.config.host,
            self.config.port,
            ssl_context=ssl_context,
        )
        
        await self._site.start()
        self._state = GatewayState.RUNNING
        
        print(f"API Gateway started on {self.config.host}:{self.config.port}")
    
    async def stop(self) -> None:
        """Stop the API gateway."""
        if self._state == GatewayState.STOPPED:
            return
        
        self._state = GatewayState.STOPPING
        
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()
        
        self._state = GatewayState.STOPPED
        print("API Gateway stopped")
    
    def _setup_routes(self) -> None:
        """Setup HTTP routes."""
        # Health check
        self._app.router.add_get(self.config.health_check_path, self._health_check)
        
        # Metrics
        if self.config.metrics_enabled:
            self._app.router.add_get(self.config.metrics_path, self._metrics_endpoint)
        
        # OpenAPI
        if self.config.openapi_enabled:
            self._app.router.add_get(self.config.openapi_path, self._openapi_endpoint)
            self._app.router.add_get(self.config.swagger_path, self._swagger_ui)
        
        # Register dynamic routes
        for route in self.router.get_routes():
            self._app.router.add_route(
                route.method,
                route.path,
                self._create_handler(route),
            )
    
    def _setup_middleware(self) -> None:
        """Setup middleware chain."""
        # CORS middleware
        if self.config.cors_enabled:
            self._app.middlewares.append(self._cors_middleware)
        
        # Request ID middleware
        self._app.middlewares.append(self._request_id_middleware)
        
        # Logging middleware
        self._app.middlewares.append(self._logging_middleware)
    
    def _middleware_factory(self) -> Callable:
        """Create middleware factory."""
        async def middleware(app: web.Application, handler: Callable) -> Callable:
            async def middleware_handler(request: web.Request) -> web.Response:
                return await handler(request)
            return middleware_handler
        return middleware
    
    def _create_handler(self, route: Route) -> Callable:
        """Create request handler for a route."""
        async def handler(request: web.Request) -> web.Response:
            start_time = time.time()
            
            try:
                # Rate limiting
                if not await self._check_rate_limit(request, route):
                    return web.Response(status=429, text="Rate limit exceeded")
                
                # Authentication
                if route.auth_required:
                    auth_result = await self.auth_manager.authenticate(request)
                    if not auth_result.success:
                        return web.Response(status=401, text=auth_result.error)
                    request["auth"] = auth_result
                
                # Request validation
                if route.request_schema:
                    validation_result = await self.request_validator.validate(
                        request, route.request_schema
                    )
                    if not validation_result.valid:
                        return web.Response(status=400, text=validation_result.error)
                
                # Execute route handler
                response = await route.handler(request)
                
                # Response validation
                if route.response_schema:
                    validation_result = self.response_validator.validate(
                        response, route.response_schema
                    )
                    if not validation_result.valid:
                        return web.Response(status=500, text="Response validation failed")
                
                return response
            except Exception as e:
                return web.Response(status=500, text=f"Internal server error: {str(e)}")
            finally:
                # Update metrics
                duration = time.time() - start_time
                self._update_metrics(duration, 200)
        
        return handler
    
    async def _check_rate_limit(self, request: web.Request, route: Route) -> bool:
        """Check rate limit for request."""
        if not route.rate_limit:
            return True
        
        key = self._get_rate_limit_key(request, route)
        return await self.rate_limiter.check_limit(key, route.rate_limit)
    
    def _get_rate_limit_key(self, request: web.Request, route: Route) -> str:
        """Generate rate limit key."""
        # Use IP + route path
        ip = request.remote or "unknown"
        return f"{ip}:{route.path}"
    
    def _update_metrics(self, duration: float, status: int) -> None:
        """Update request metrics."""
        self._metrics["requests_total"] += 1
        if 200 <= status < 400:
            self._metrics["requests_success"] += 1
        else:
            self._metrics["requests_failed"] += 1
        self._metrics["latency_sum"] += duration
        self._metrics["latency_count"] += 1
    
    async def _health_check(self, request: web.Request) -> web.Response:
        """Health check endpoint."""
        return web.json_response({
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "1.0.0",
        })
    
    async def _metrics_endpoint(self, request: web.Request) -> web.Response:
        """Prometheus metrics endpoint."""
        metrics_text = self._generate_metrics()
        return web.Response(text=metrics_text, content_type="text/plain")
    
    def _generate_metrics(self) -> str:
        """Generate Prometheus metrics."""
        lines = [
            f'gateway_requests_total {self._metrics["requests_total"]}',
            f'gateway_requests_success {self._metrics["requests_success"]}',
            f'gateway_requests_failed {self._metrics["requests_failed"]}',
        ]
        if self._metrics["latency_count"] > 0:
            avg_latency = self._metrics["latency_sum"] / self._metrics["latency_count"]
            lines.append(f'gateway_latency_avg_seconds {avg_latency}')
        return "\n".join(lines) + "\n"
    
    async def _openapi_endpoint(self, request: web.Request) -> web.Response:
        """OpenAPI specification endpoint."""
        spec = self._generate_openapi_spec()
        return web.json_response(spec)
    
    async def _swagger_ui(self, request: web.Request) -> web.Response:
        """Swagger UI endpoint."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>API Documentation</title>
            <link rel="stylesheet" type="text/css" 
                  href="https://unpkg.com/swagger-ui-dist@5.0.0/swagger-ui.css" />
        </head>
        <body>
            <div id="swagger-ui"></div>
            <script src="https://unpkg.com/swagger-ui-dist@5.0.0/swagger-ui-bundle.js"></script>
            <script>
                window.onload = function() {{
                    SwaggerUIBundle {{
                        url: '{self.config.openapi_path}',
                        dom_id: '#swagger-ui',
                    }};
                }};
            </script>
        </body>
        </html>
        """
        return web.Response(text=html, content_type="text/html")
    
    def _generate_openapi_spec(self) -> Dict:
        """Generate OpenAPI specification."""
        spec = {
            "openapi": "3.0.0",
            "info": {
                "title": "StatScout API",
                "version": "1.0.0",
                "description": "StatScout API Gateway",
            },
            "servers": [
                {"url": f"http://{self.config.host}:{self.config.port}", "description": "Development server"}
            ],
            "paths": {},
            "components": {
                "securitySchemes": {
                    "bearerAuth": {
                        "type": "http",
                        "scheme": "bearer",
                        "bearerFormat": "JWT",
                    },
                    "apiKeyAuth": {
                        "type": "apiKey",
                        "in": "header",
                        "name": "X-API-Key",
                    },
                },
            },
        }
        
        # Add routes to spec
        for route in self.router.get_routes():
            path = route.path
            method = route.method.lower()
            
            if path not in spec["paths"]:
                spec["paths"][path] = {}
            
            spec["paths"][path][method] = {
                "summary": route.summary or route.name,
                "description": route.description,
                "operationId": route.operation_id or f"{method}_{route.path.replace('/', '_')}",
                "security": [{"bearerAuth": []}] if route.auth_required else [],
                "responses": {
                    "200": {"description": "Successful response"},
                    "400": {"description": "Bad request"},
                    "401": {"description": "Unauthorized"},
                    "429": {"description": "Rate limit exceeded"},
                    "500": {"description": "Internal server error"},
                },
            }
            
            if route.request_schema:
                spec["paths"][path][method]["requestBody"] = {
                    "content": {"application/json": {"schema": route.request_schema}},
                    "required": True,
                }
        
        return spec
    
    # Middleware
    async def _cors_middleware(self, request: web.Request, handler: Callable) -> web.Response:
        """CORS middleware."""
        response = await handler(request)
        
        if self.config.cors_enabled:
            origin = request.headers.get("Origin", "")
            if origin in self.config.cors_origins or "*" in self.config.cors_origins:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key"
                response.headers["Access-Control-Allow-Credentials"] = "true"
        
        return response
    
    async def _request_id_middleware(self, request: web.Request, handler: Callable) -> web.Response:
        """Request ID middleware."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request["request_id"] = request_id
        
        response = await handler(request)
        response.headers["X-Request-ID"] = request_id
        return response
    
    async def _logging_middleware(self, request: web.Request, handler: Callable) -> web.Response:
        """Logging middleware."""
        start_time = time.time()
        try:
            response = await handler(request)
            return response
        finally:
            duration = time.time() - start_time
            print(f"{request.method} {request.path} - {duration:.3f}s")


# Convenience
async def create_gateway(config: GatewayConfig = None) -> APIGateway:
    """Create and start API gateway."""
    gateway = APIGateway(config)
    await gateway.start()
    return gateway