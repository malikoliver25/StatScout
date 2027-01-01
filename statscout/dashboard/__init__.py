"""
Real-time Dashboard - Web UI for positions, P&L, risk, alerts.

Features:
- React + WebSockets real-time updates
- Positions, P&L, Risk, Alerts panels
- WebSocket server for real-time updates
- REST API for historical data
- Authentication and authorization
- Configurable dashboards
"""
from .server import DashboardServer, DashboardConfig
from .websocket import WebSocketManager, WebSocketHandler
from .api import DashboardAPI, APIRouter
from .components import PositionPanel, PnLPanel, RiskPanel, AlertsPanel
from .data import DashboardDataProvider, DataFeed

__all__ = [
    "DashboardServer",
    "DashboardConfig",
    "WebSocketManager",
    "WebSocketHandler",
    "DashboardAPI",
    "APIRouter",
    "PositionPanel",
    "PnLPanel",
    "RiskPanel",
    "AlertsPanel",
    "DashboardDataProvider",
    "DataFeed",
]

__version__ = "1.0.0"