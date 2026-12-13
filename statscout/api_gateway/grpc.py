"""
gRPC Gateway - gRPC support for API Gateway.
"""
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
from abc import ABC, abstractmethod

# Optional gRPC import with fallback
try:
    import grpc
    from grpc import aio
    from grpc import health as grpc_health
    from grpc.health.v1 import health_pb2, health_pb2_grpc
    GRPC_AVAILABLE = True
except ImportError:
    grpc = None
    aio = None
    GRPC_AVAILABLE = False

    # Stub classes for when grpc is not available
    class GRPCService:
        def __init__(self, *args, **kwargs):
            pass
    
    class GRPCGatewayConfig:
        def __init__(self, *args, **kwargs):
            pass
    
    class GRPCGateway:
        def __init__(self, *args, **kwargs):
            pass
    
    class HealthServicer:
        def __init__(self, *args, **kwargs):
            pass
    
    class UnaryUnaryInterceptor:
        def __init__(self, *args, **kwargs):
            pass
    
    class AuthInterceptor:
        def __init__(self, *args, **kwargs):
            pass
    
    class LoggingInterceptor:
        def __init__(self, *args, **kwargs):
            pass
    
    class RateLimitInterceptor:
        def __init__(self, *args, **kwargs):
            pass
    
    async def create_grpc_gateway(*args, **kwargs):
        raise ImportError("grpc package not installed. Install with: pip install grpcio")
    
    # Export stubs
    GRPCService = GRPCService
    GRPCGatewayConfig = GRPCGatewayConfig
    GRPCGateway = GRPCGateway
    HealthServicer = HealthServicer
    UnaryUnaryInterceptor = UnaryUnaryInterceptor
    AuthInterceptor = AuthInterceptor
    LoggingInterceptor = LoggingInterceptor
    RateLimitInterceptor = RateLimitInterceptor
    create_grpc_gateway = create_grpc_gateway


if GRPC_AVAILABLE:
    class GRPCService:
        """gRPC service wrapper."""
        
        def __init__(self, name: str, servicer, add_to_server_fn):
            self.name = name
            self.servicer = servicer
            self.add_to_server_fn = add_to_server_fn
        
        def add_to_server(self, server):
            self.add_to_server_fn(self.servicer, server)

    @dataclass
    class GRPCGatewayConfig:
        """gRPC Gateway configuration."""
        host: str = "0.0.0.0"
        port: int = 50051
        max_workers: int = 10
        ssl_cert: str = ""
        ssl_key: str = ""
        enable_reflection: bool = True
        enable_health_check: bool = True

    class GRPCGateway:
        """
        gRPC Gateway server with health checks and reflection.
        """
        
        def __init__(self, config: GRPCGatewayConfig = None):
            self.config = config or GRPCGatewayConfig()
            self._server = None
            self._services: List[GRPCService] = []
            self._interceptors: List[Any] = []
        
        def add_service(self, service: GRPCService):
            """Add a gRPC service."""
            self._services.append(service)
        
        def add_interceptor(self, interceptor):
            """Add a gRPC interceptor."""
            self._interceptors.append(interceptor)
        
        async def start(self):
            """Start the gRPC server."""
            self._server = aio.server(
                interceptors=self._interceptors,
                options=[
                    ('grpc.max_send_message_length', 50 * 1024 * 1024),
                    ('grpc.max_receive_message_length', 50 * 1024 * 1024),
                ]
            )
            
            # Add services
            for service in self._services:
                service.add_to_server(self._server)
            
            # Add health check
            if self.config.enable_health_check:
                health_servicer = HealthServicer()
                health_pb2_grpc.add_HealthServicer_to_server(health_servicer, self._server)
            
            # Enable reflection
            if self.config.enable_reflection:
                try:
                    from grpc_reflection.v1alpha import reflection
                    SERVICE_NAMES = (
                        'grpc.health.v1.Health',
                        reflection.SERVICE_NAME,
                    )
                    reflection.enable_server_reflection(SERVICE_NAMES, self._server)
                except ImportError:
                    logging.warning("grpcio-reflection not installed, reflection disabled")
            
            # Bind
            addr = f"{self.config.host}:{self.config.port}"
            if self.config.ssl_cert and self.config.ssl_key:
                with open(self.config.ssl_cert, 'rb') as f:
                    cert = f.read()
                with open(self.config.ssl_key, 'rb') as f:
                    key = f.read()
                credentials = grpc.ssl_server_credentials([(key, cert)])
                self._server.add_secure_port(addr, credentials)
            else:
                self._server.add_insecure_port(addr)
            
            await self._server.start()
            logging.info(f"gRPC Gateway started on {addr}")
        
        async def stop(self, grace: float = 5.0):
            """Stop the gRPC server."""
            if self._server:
                await self._server.stop(grace)
                await self._server.wait_for_termination()
    
    class HealthServicer:
        """gRPC Health check servicer."""
        
        def __init__(self):
            self._status = {
                "": health_pb2.HealthCheckResponse.SERVING,
            }
        
        def set_status(self, service: str, status: health_pb2.HealthCheckResponse.ServingStatus):
            self._status[service] = status
        
        async def Check(self, request, context):
            return health_pb2.HealthCheckResponse(
                status=self._status.get(request.service, health_pb2.HealthCheckResponse.SERVICE_UNKNOWN)
            )
        
        async def Watch(self, request, context):
            while True:
                yield health_pb2.HealthCheckResponse(
                    status=self._status.get(request.service, health_pb2.HealthCheckResponse.SERVICE_UNKNOWN)
                )
                await asyncio.sleep(1)
    
    class UnaryUnaryInterceptor:
        """Base class for unary-unary interceptors."""
        
        async def intercept(self, continuation, client_call_details, request):
            return await continuation(client_call_details, request)
    
    class AuthInterceptor(UnaryUnaryInterceptor):
        """gRPC authentication interceptor."""
        
        def __init__(self, auth_manager=None):
            self.auth_manager = auth_manager
        
        async def intercept(self, continuation, client_call_details, request):
            if self.auth_manager:
                # Extract token from metadata
                metadata = dict(client_call_details.metadata) if client_call_details.metadata else {}
                auth_header = metadata.get('authorization', '')
                if auth_header.startswith('Bearer '):
                    token = auth_header[7:]
                    # Validate token (would call auth_manager)
                    pass
            return await continuation(client_call_details, request)
    
    class LoggingInterceptor(UnaryUnaryInterceptor):
        """Logging interceptor for gRPC."""
        
        def __init__(self, logger=None):
            self.logger = logger or logging.getLogger(__name__)
        
        async def intercept(self, continuation, client_call_details, request):
            start = datetime.now()
            method = client_call_details.method
            try:
                response = await continuation(client_call_details, request)
                duration = (datetime.now() - start).total_seconds()
                self.logger.info(f"gRPC {method} completed in {duration:.3f}s")
                return response
            except Exception as e:
                duration = (datetime.now() - start).total_seconds()
                self.logger.error(f"gRPC {method} failed in {duration:.3f}s: {e}")
                raise
    
    class RateLimitInterceptor(UnaryUnaryInterceptor):
        """Rate limiting interceptor."""
        
        def __init__(self, rate_limiter=None):
            self.rate_limiter = rate_limiter
        
        async def intercept(self, continuation, client_call_details, request):
            if self.rate_limiter:
                # Would implement rate limiting
                pass
            return await continuation(client_call_details, request)
    
    # Convenience functions
    async def create_grpc_gateway(config: GRPCGatewayConfig = None) -> GRPCGateway:
        """Create and start gRPC gateway."""
        gateway = GRPCGateway(config)
        await gateway.start()
        return gateway


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import time