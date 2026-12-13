"""
Dashboard Server - Main dashboard web server with REST API and WebSocket support.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import asyncio
from aiohttp import web

from .websocket import WebSocketManager
from .api import DashboardAPI
from .data import DashboardDataProvider


class ServerState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class DashboardConfig:
    """Dashboard server configuration."""
    host: str = "0.0.0.0"
    port: int = 8081
    ws_path: str = "/ws"
    api_path: str = "/api"
    static_path: str = "/static"
    
    # WebSocket
    ws_heartbeat_interval: int = 30
    ws_max_connections: int = 1000
    
    # API
    api_prefix: str = "/api/v1"
    api_rate_limit: int = 100  # requests per minute
    
    # Auth
    auth_enabled: bool = True
    jwt_secret: str = ""
    jwt_expiry_hours: int = 24
    
    # Static files
    static_dir: str = "./dashboard/static"
    index_file: str = "index.html"
    
    # CORS
    cors_enabled: bool = True
    cors_origins: List[str] = field(default_factory=lambda: ["*"])


class DashboardServer:
    """
    Dashboard Server - Main web server for the dashboard.
    
    Features:
    - WebSocket server for real-time updates
    - REST API for historical data
    - Static file serving for React frontend
    - JWT authentication
    - WebSocket connection management
    """
    
    def __init__(self, config: 'DashboardConfig' = None):
        self.config = config or DashboardConfig()
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._state = ServerState.STOPPED
        self._ws_manager = WebSocketManager()
        self._api = DashboardAPI()
        self._data_provider = DashboardDataProvider()
        self._running = False
    
    async def start(self) -> None:
        """Start the dashboard server."""
        if self._state != ServerState.STOPPED:
            return
        
        self._state = ServerState.STARTING
        
        # Create aiohttp application
        self._app = web.Application()
        
        # Setup routes
        self._setup_routes()
        
        # Setup middleware
        self._setup_middleware()
        
        # Create runner
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        
        # Create site
        self._site = web.TCPSite(
            self._runner,
            self.config.host,
            self.config.port,
        )
        
        await self._site.start()
        self._running = True
        print(f"Dashboard server started on {self.config.host}:{self.config.port}")
    
    async def stop(self) -> None:
        """Stop the dashboard server."""
        if self._state == ServerState.STOPPED:
            return
        
        self._running = False
        
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()
        
        print("Dashboard server stopped")
    
    def _setup_routes(self) -> None:
        """Setup HTTP routes."""
        # Static files
        if self.config.static_dir:
            self._app.router.add_static(
                self.config.static_path,
                self.config.static_dir,
            )
        
        # Index page
        self._app.router.add_get("/", self._index_handler)
        
        # WebSocket endpoint
        self._app.router.add_get(self.config.ws_path, self._websocket_handler)
        
        # API routes
        self._app.router.add_get(f"{self.config.api_path}/positions", self._positions_handler)
        self._app.router.add_get(f"{self.config.api_prefix}/pnl", self._pnl_handler)
        self._app.router.add_get(f"{self.config.api_prefix}/risk", self._risk_handler)
        self._app.router.add_get(f"{self.config.api_prefix}/alerts", self._alerts_handler)
        self._app.router.add_get(f"{self.config.api_prefix}/strategies", self._strategies_handler)
        self._app.router.add_get(f"{self.config.api_prefix}/portfolio", self._portfolio_handler)
        
        # Auth endpoints
        self._app.router.add_post(f"{self.config.api_prefix}/auth/login", self._login_handler)
        self._app.router.add_post(f"{self.config.api_prefix}/auth/refresh", self._refresh_handler)
    
    async def _index_handler(self, request: web.Request) -> web.Response:
        """Serve index.html for SPA."""
        return web.FileResponse(self.config.static_dir + "/index.html")
    
    async def _websocket_handler(self, request: web.Request) -> web.WebSocketResponse:
        """Handle WebSocket connections."""
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        
        # Register connection
        connection_id = str(uuid.uuid4())
        await self._ws_manager.add_connection(connection_id, ws)
        
        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    await self._handle_ws_message(connection_id, msg.data)
                elif msg.type == web.WSMsgType.ERROR:
                    print(f"WebSocket error: {ws.exception()}")
        finally:
            await self._ws_manager.remove_connection(connection_id)
        
        return ws
    
    async def _handle_ws_message(self, connection_id: str, data: str) -> None:
        """Handle incoming WebSocket message."""
        try:
            msg = json.loads(data)
            msg_type = msg.get("type")
            
            if msg_type == "subscribe":
                await self._handle_subscribe(connection_id, msg)
            elif msg_type == "unsubscribe":
                await self._handle_unsubscribe(connection_id, msg)
            elif msg_type == "ping":
                await self._send_ws_message(connection_id, {"type": "pong"})
        except Exception as e:
            print(f"Error handling WS message: {e}")
    
    async def _handle_subscribe(self, connection_id: str, msg: Dict) -> None:
        """Handle subscription request."""
        channels = msg.get("channels", [])
        await self._ws_manager.subscribe(connection_id, channels)
    
    async def _handle_unsubscribe(self, connection_id: str, msg: Dict) -> None:
        """Handle unsubscription request."""
        channels = msg.get("channels", [])
        await self._ws_manager.unsubscribe(connection_id, channels)
    
    async def _send_ws_message(self, connection_id: str, data: Dict) -> None:
        """Send message to WebSocket connection."""
        await self._ws_manager.send(connection_id, data)
    
    # API Handlers
    async def _positions_handler(self, request: web.Request) -> web.Response:
        """Get current positions."""
        positions = await self._data_provider.get_positions()
        return web.json_response({"positions": positions})
    
    async def _pnl_handler(self, request: web.Request) -> web.Response:
        """Get P&L data."""
        pnl = await self._data_provider.get_pnl()
        return web.json_response({"pnl": pnl})
    
    async def _risk_handler(self, request: web.Request) -> web.Response:
        """Get risk metrics."""
        risk = await self._data_provider.get_risk_metrics()
        return web.json_response({"risk": risk})
    
    async def _alerts_handler(self, request: web.Request) -> web.Response:
        """Get alerts."""
        alerts = await self._data_provider.get_alerts()
        return web.json_response({"alerts": alerts})
    
    async def _strategies_handler(self, request: web.Request) -> web.Response:
        """Get strategy performance."""
        strategies = await self._data_provider.get_strategies()
        return web.json_response({"strategies": strategies})
    
    async def _portfolio_handler(self, request: web.Request) -> web.Response:
        """Get portfolio summary."""
        portfolio = await self._data_provider.get_portfolio_summary()
        return web.json_response({"portfolio": portfolio})
    
    async def _login_handler(self, request: web.Request) -> web.Response:
        """Handle login."""
        # Simplified - would validate credentials and return JWT
        return web.json_response({"token": "mock-jwt-token", "expires_in": 3600})
    
    async def _refresh_handler(self, request: web.Request) -> web.Response:
        """Refresh JWT token."""
        return web.json_response({"token": "new-mock-jwt-token", "expires_in": 3600})


# ============================================================
# Server State
# ============================================================

class ServerState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


# ============================================================
# Convenience
# ============================================================

async def create_dashboard_server(config: 'DashboardConfig' = None) -> 'DashboardServer':
    """Create and start dashboard server."""
    from .config import DashboardConfig
    server = DashboardServer(config or DashboardConfig())
    await server.start()
    return server