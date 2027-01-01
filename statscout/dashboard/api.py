"""
Dashboard API - REST API for dashboard data.
"""
import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import asyncio

from aiohttp import web


class APIRouter:
    """API Router for dashboard endpoints."""
    
    def __init__(self, data_provider):
        self.data_provider = data_provider
        self.routes = []
    
    def add_route(self, method: str, path: str, handler: callable):
        """Add a route."""
        self.routes.append((method, path, handler))
    
    def get_routes(self):
        return self.routes


class DashboardAPI:
    """
    Dashboard REST API.
    
    Endpoints:
    - GET /api/v1/positions - Current positions
    - GET /api/v1/pnl - P&L data
    - GET /api/v1/risk - Risk metrics
    - GET /api/v1/alerts - Alerts
    - GET /api/v1/strategies - Strategy performance
    - GET /api/v1/portfolio - Portfolio summary
    - POST /api/v1/auth/login - Login
    - POST /api/v1/auth/refresh - Refresh token
    """
    
    def __init__(self, data_provider=None):
        self.data_provider = data_provider
        self.routes = []
    
    def register_routes(self, app):
        """Register routes with aiohttp app."""
        # This would be called by the server to register routes
        pass


class APIRouter:
    """API Router for dashboard endpoints."""
    
    def __init__(self, data_provider=None):
        self.data_provider = data_provider
        self.prefix = "/api/v1"
        self.routes = []
    
    def add_route(self, method: str, path: str, handler: callable):
        self.routes.append((method, path, handler))
    
    def register_routes(self, app):
        """Register all routes with aiohttp app."""
        routes = [
            ("GET", "/positions", self._positions_handler),
            ("GET", "/pnl", self._pnl_handler),
            ("GET", "/risk", self._risk_handler),
            ("GET", "/alerts", self._alerts_handler),
            ("GET", "/strategies", self._strategies_handler),
            ("GET", "/portfolio", self._portfolio_handler),
            ("POST", "/auth/login", self._login_handler),
            ("POST", "/auth/refresh", self._refresh_handler),
        ]
        
        for method, path, handler in [
            ("GET", "/positions", self._positions_handler),
            ("GET", "/pnl", self._pnl_handler),
            ("GET", "/risk", self._risk_handler),
            ("GET", "/alerts", self._alerts_handler),
            ("GET", "/strategies", self._strategies_handler),
            ("GET", "/portfolio", self._portfolio_handler),
            ("POST", "/auth/login", self._login_handler),
            ("POST", "/auth/refresh", self._refresh_handler),
        ]:
            self.routes.append((method, path, handler))
            # These would be registered with the app router
    
    # Handler implementations would be in the server module
    # This is just the router interface


class DashboardAPI:
    """
    Dashboard API - REST API for dashboard data.
    
    Provides endpoints for:
    - Positions
    - P&L
    - Risk metrics
    - Alerts
    - Strategy performance
    - Portfolio summary
    """
    
    def __init__(self, data_provider=None):
        self.data_provider = data_provider
        self.prefix = "/api/v1"
    
    async def get_positions(self, filters: Dict = None) -> List[Dict]:
        """Get current positions."""
        if self.data_provider:
            return await self.data_provider.get_positions(filters)
        return []
    
    async def get_pnl(self, period: str = "1d") -> Dict:
        """Get P&L data."""
        if self.data_provider:
            return await self.data_provider.get_pnl(period)
        return {"daily": 0, "total": 0, "unrealized": 0}
    
    async def get_risk(self) -> Dict:
        """Get risk metrics."""
        if self.data_provider:
            return await self.data_provider.get_risk_metrics()
        return {"var_95": 0, "var_99": 0, "max_drawdown": 0}
    
    async def get_alerts(self, severity: str = None, limit: int = 100) -> List[Dict]:
        """Get alerts."""
        if self.data_provider:
            return await self.data_provider.get_alerts(limit)
        return []
    
    async def get_strategies(self) -> List[Dict]:
        """Get strategy performance."""
        if self.data_provider:
            return await self.data_provider.get_strategies()
        return []
    
    async def get_portfolio_summary(self) -> Dict:
        """Get portfolio summary."""
        if self.data_provider:
            return await self.data_provider.get_portfolio_summary()
        return {
            "total_value": 0,
            "cash": 0,
            "positions_value": 0,
            "daily_pnl": 0,
            "total_pnl": 0,
        }
    
    async def login(self, username: str, password: str) -> Dict:
        """Handle login."""
        # Would validate credentials and return JWT
        return {"token": "mock-jwt-token", "expires_in": 3600}
    
    async def refresh_token(self, token: str) -> Dict:
        """Refresh JWT token."""
        return {"token": "new-mock-jwt-token", "expires_in": 3600}


# ============================================================
# Convenience
# ============================================================

def create_api_router(data_provider=None) -> 'APIRouter':
    """Create API router."""
    return APIRouter(data_provider)


def create_dashboard_api(data_provider=None) -> 'DashboardAPI':
    """Create dashboard API."""
    return DashboardAPI(data_provider)