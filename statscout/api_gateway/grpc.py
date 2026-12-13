"""
gRPC Gateway - gRPC support for API Gateway.
"""
import asyncio
import grpc
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import asyncio

try:
    import grpc
    GRPC_AVAILABLE = True
except ImportError:
    GRPC_AVAILABLE = False


class GRPCService:
    """gRPC service wrapper."""
    
    def __init__(self, service_class, servicer):
        self.service_class = service_class
        self.servicer = servicer


@dataclass
class GRPCGatewayConfig:
    """gRPC Gateway configuration."""
    host: str = "0.0.0.0"
    port: int = 50051
    max_workers: int = 10
    max_message_size: int = 4 * 1024 * 1024  # 4MB
    enable_reflection: bool = True
    enable_health_check: bool = True
    ssl_cert: str = ""
    ssl_key: str = ""


class GRPCGateway:
    """
    gRPC Gateway - gRPC server integration.
    
    Features:
    - gRPC server with reflection
    - Health check endpoint
    - Interceptors for auth, logging, metrics
    - Service registration
    """
    
    def __init__(self, config: 'GRPCGatewayConfig' = None):
        self.config = config or GRPCGatewayConfig()
        self._server = None
        self._services: Dict[str, Any] = {}
        self._interceptors: List = []
        self._running = False
    
    def add_service(self, service_class, servicer) -> None:
        """Register a gRPC service."""
        self._services[service_class.__name__] = GRPCService(service_class, servicer)
    
    def add_interceptor(self, interceptor) -> None:
        """Add gRPC interceptor."""
        self._interceptors.append(interceptor)
    
    async def start(self) -> None:
        """Start gRPC server."""
        if not GRPC_AVAILABLE:
            raise RuntimeError("gRPC not available. Install grpcio.")
        
        self._server = grpc.aio.server(
            interceptors=self._interceptors,
            options=[
                ('grpc.max_send_message_length', self.config.max_message_size),
                ('grpc.max_receive_message_length', self.config.max_message_size),
            ]
        )
        
        # Register services
        for service_name, service in self._services.items():
            service_class.add_to_server(service.servicer, self._server)
        
        # Add health check service
        if self.config.enable_health_check:
            from grpc_health.v1 import health_pb2_grpc, health_pb2
            health_servicer = HealthServicer()
            health_pb2_grpc.add_HealthServicer_to_server(health_servicer, self._server)
        
        # Add reflection
        if self.config.enable_reflection:
            from grpc_reflection.v1alpha import reflection
            SERVICE_NAMES = (
                'grpc.health.v1.Health',
                reflection.SERVICE_NAME,
            )
            reflection.enable_server_reflection(SERVICE_NAMES, self._server)
        
        # Start server
        listen_addr = f"{self.config.host}:{self.config.port}"
        if self.config.ssl_cert and self.config.ssl_key:
            with open(self.config.ssl_cert, 'rb') as f:
                cert = f.read()
            with open(self.config.ssl_key, 'rb') as f:
                key = f.read()
            credentials = grpc.ssl_server_credentials([(key, cert)])
            self._server.add_secure_port(f"{self.config.host}:{self.config.port}", credentials)
        else:
            self._server.add_insecure_port(f"{self.config.host}:{self.config.port}")
        
        await self._server.start()
        print(f"gRPC Gateway started on {self.config.host}:{self.config.port}")
    
    async def stop(self, grace: float = 5.0) -> None:
        """Stop gRPC server."""
        if self._server:
            await self._server.stop(grace=5.0)
            await self._server.wait_for_termination()


class HealthServicer:
    """gRPC Health check servicer."""
    
    def __init__(self):
        self._serving_status = {}
    
    async def Check(self, request, context):
        from grpc_health.v1 import health_pb2
        service = request.service or ""
        status = self._serving_status.get(service, "SERVING")
        return health_pb2.HealthCheckResponse(status=status)
    
    async def Watch(self, request, context):
        from grpc_health.v1 import health_pb2
        while True:
            service = request.service or ""
            status = self._serving_status.get(service, "SERVING")
            yield health_pb2.HealthCheckResponse(status=status)
            await asyncio.sleep(1)


class UnaryUnaryInterceptor:
    """Base class for unary-unary interceptors."""
    
    async def intercept(self, continuation, client_call_details, request):
        return await continuation(client_call_details, request)


class AuthInterceptor:
    """gRPC authentication interceptor."""
    
    def __init__(self, auth_manager):
        self.auth_manager = auth_manager
    
    async def intercept(self, continuation, client_call_details, request):
        # Extract metadata
        metadata = dict(client_call_details.metadata) if client_call_details.metadata else {}
        
        # Extract auth token
        auth_header = metadata.get('authorization', '')
        if not auth_header:
            # Return unauthenticated error
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing authentication")
        
        # Validate token
        # In production, would use auth manager
        return await continuation(client_call_details, request)


class LoggingInterceptor:
    """Logging interceptor for gRPC."""
    
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
    
    async def intercept(self, continuation, client_call_details, request):
        start_time = time.time()
        method = client_call_details.method
        
        try:
            response = await continuation(client_call_details, request)
            duration = time.time() - start_time
            self.logger.info(f"gRPC {method} completed in {duration*1000:.2f}ms")
            return response
        except Exception as e:
            duration = time.time() - start_time
            logging.error(f"gRPC error: {e}")
            raise


class RateLimitInterceptor:
    """Rate limiting interceptor."""
    
    def __init__(self, rate_limiter, key_func=None):
        self.rate_limiter = rate_limiter
        self.key_func = key_func or self._default_key_func
    
    def _default_key_func(self, client_call_details) -> str:
        # Extract peer info
        return "default"
    
    async def intercept(self, continuation, client_call_details, request):
        key = self._default_key_func(client_call_details)
        result = await self.rate_limiter.check_limit(key)
        
        if not result.allowed:
            raise grpc.RpcError(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"Rate limit exceeded. Retry after {result.retry_after}s"
            )
        
        return await continuation(client_call_details, request)


# Convenience functions
async def create_grpc_gateway(config: 'GRPCGatewayConfig' = None) -> 'GRPCGateway':
    """Create and start gRPC gateway."""
    gateway = GRPCGateway(config)
    await gateway.start()
    return gateway


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import time