"""
Dashboard Components - React-like component definitions for dashboard panels.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
import json


class PanelType(str, Enum):
    POSITIONS = "positions"
    PNL = "pnl"
    RISK = "risk"
    ALERTS = "alerts"
    STRATEGIES = "strategies"
    PORTFOLIO = "portfolio"
    CHART = "chart"
    TABLE = "table"
    METRIC = "metric"


@dataclass
class PanelConfig:
    """Configuration for a dashboard panel."""
    panel_id: str
    panel_type: PanelType
    title: str
    position: Dict[str, int]  # x, y, width, height
    refresh_interval: int = 30  # seconds
    config: Dict = field(default_factory=dict)
    visible: bool = True
    order: int = 0


@dataclass
class PanelData:
    """Data for a panel."""
    panel_id: str
    panel_type: str
    data: Dict
    last_updated: datetime
    metadata: Dict = field(default_factory=dict)


class Panel:
    """Base class for dashboard panels."""
    
    def __init__(self, config: 'PanelConfig'):
        self.config = config
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        """Fetch data for this panel."""
        raise NotImplementedError
    
    def render(self) -> Dict:
        """Render panel data for frontend."""
        return {
            "panel_id": self.config.panel_id,
            "type": self.config.panel_type.value,
            "title": self.config.title,
            "position": self.config.position,
            "data": self.data,
            "last_updated": self.last_updated.isoformat() if self.last_update else None,
            "config": self.config.config,
        }
    
    async def update(self, data_provider):
        """Update panel data."""
        try:
            self.data = await self.fetch_data(data_provider)
            self.last_update = datetime.utcnow()
        except Exception as e:
            print(f"Error updating panel {self.config.panel_id}: {e}")


class PositionPanel:
    """Positions panel - shows current positions."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="positions",
            panel_type=PanelType.POSITIONS,
            title="Positions",
            position={"x": 0, "y": 0, "width": 12, "height": 6},
            refresh_interval=10,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        """Fetch positions data."""
        positions = await data_provider.get_positions()
        return {
            "positions": positions,
            "total_value": sum(p.get("market_value", 0) for p in positions),
            "total_pnl": sum(p.get("unrealized_pnl", 0) for p in positions),
            "position_count": len(positions),
        }
    
    def render(self) -> Dict:
        return {
            "panel_id": "positions",
            "type": "positions",
            "title": "Positions",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class PnLPanel:
    """P&L Panel - Shows profit and loss."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="pnl",
            panel_type=PanelType.PNL,
            title="P&L",
            position={"x": 0, "y": 6, "width": 6, "height": 6},
            refresh_interval=5,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        pnl = await data_provider.get_pnl()
        return {
            "daily_pnl": pnl.get("daily", 0),
            "total_pnl": pnl.get("total", 0),
            "unrealized": pnl.get("unrealized", 0),
            "realized": pnl.get("realized", 0),
            "win_rate": pnl.get("win_rate", 0),
            "sharpe": pnl.get("sharpe", 0),
            "max_drawdown": pnl.get("max_drawdown", 0),
        }
    
    def render(self) -> Dict:
        return {
            "panel_id": "pnl",
            "type": "pnl",
            "title": "P&L",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class RiskPanel:
    """Risk Panel - Risk metrics and limits."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="risk",
            panel_type=PanelType.RISK,
            title="Risk",
            position={"x": 6, "y": 6, "width": 6, "height": 6},
            refresh_interval=10,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        return await data_provider.get_risk_metrics()
    
    def render(self) -> Dict:
        return {
            "panel_id": "risk",
            "type": "risk",
            "title": "Risk",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class AlertsPanel:
    """Alerts Panel - Shows active alerts."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="alerts",
            panel_type=PanelType.ALERTS,
            title="Alerts",
            position={"x": 0, "y": 12, "width": 12, "height": 4},
            refresh_interval=5,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        alerts = await data_provider.get_alerts(limit=50)
        return {
            "alerts": alerts,
            "total": len(alerts),
            "critical": len([a for a in alerts if a.get("severity") == "critical"]),
            "warning": len([a for a in alerts if a.get("severity") == "warning"]),
            "info": len([a for a in alerts if a.get("severity") == "info"]),
        }
    
    def render(self) -> Dict:
        return {
            "panel_id": "alerts",
            "type": "alerts",
            "title": "Alerts",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class StrategiesPanel:
    """Strategies Panel - Strategy performance."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="strategies",
            panel_type=PanelType.STRATEGIES,
            title="Strategies",
            position={"x": 0, "y": 16, "width": 12, "height": 6},
            refresh_interval=30,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        strategies = await data_provider.get_strategies()
        return {
            "strategies": strategies,
            "total": len(strategies),
            "active": len([s for s in strategies if s.get("active", False)]),
        }
    
    def render(self) -> Dict:
        return {
            "panel_id": "strategies",
            "type": "strategies",
            "title": "Strategies",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class PortfolioPanel:
    """Portfolio Panel - Overall portfolio summary."""
    
    def __init__(self, config: 'PanelConfig' = None):
        self.config = config or PanelConfig(
            panel_id="portfolio",
            panel_type=PanelType.PORTFOLIO,
            title="Portfolio",
            position={"x": 0, "y": 0, "width": 12, "height": 4},
            refresh_interval=10,
        )
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        return await data_provider.get_portfolio_summary()
    
    def render(self) -> Dict:
        return {
            "panel_id": "portfolio",
            "type": "portfolio",
            "title": "Portfolio",
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class ChartPanel:
    """Generic chart panel."""
    
    def __init__(self, config: 'PanelConfig'):
        self.config = config
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        # Would fetch chart data based on config
        return {"series": []}
    
    def render(self) -> Dict:
        return {
            "panel_id": self.config.panel_id,
            "type": "chart",
            "title": self.config.title,
            "data": self.data,
            "config": self.config.config,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class TablePanel:
    """Generic table panel."""
    
    def __init__(self, config: 'PanelConfig'):
        self.config = config
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        return {"rows": [], "columns": []}
    
    def render(self) -> Dict:
        return {
            "panel_id": self.config.panel_id,
            "type": "table",
            "title": self.config.title,
            "data": self.data,
            "columns": self.config.config.get("columns", []),
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


class MetricPanel:
    """Single metric display panel."""
    
    def __init__(self, config: 'PanelConfig'):
        self.config = config
        self.data = None
        self.last_update = None
    
    async def fetch_data(self, data_provider) -> Dict:
        metric_name = self.config.config.get("metric_name", "")
        value = await self._get_metric(data_provider, metric_name)
        return {"value": value, "metric": metric_name}
    
    async def _get_metric(self, data_provider, metric_name: str) -> Any:
        # Would fetch specific metric
        return 0
    
    def render(self) -> Dict:
        return {
            "panel_id": self.config.panel_id,
            "type": "metric",
            "title": self.config.title,
            "data": self.data,
            "last_updated": self.last_update.isoformat() if self.last_update else None,
        }


# Panel factory
class PanelFactory:
    """Factory for creating panel instances."""
    
    _panel_types = {
        PanelType.POSITIONS: PositionPanel,
        PanelType.PNL: PnLPanel,
        PanelType.RISK: RiskPanel,
        PanelType.ALERTS: AlertsPanel,
        PanelType.STRATEGIES: StrategiesPanel,
        PanelType.PORTFOLIO: PortfolioPanel,
        PanelType.CHART: ChartPanel,
        PanelType.TABLE: None,  # Would be TablePanel
        PanelType.METRIC: MetricPanel,
    }
    
    @classmethod
    def create(cls, config: 'PanelConfig') -> 'Panel':
        """Create panel instance from config."""
        panel_class = cls._panel_types.get(config.panel_type)
        if not panel_class:
            raise ValueError(f"Unknown panel type: {config.panel_type}")
        return panel_class(config)
    
    @classmethod
    def register_panel_type(cls, panel_type: PanelType, panel_class: type):
        """Register a new panel type."""
        cls._panel_types[panel_type] = panel_class
    
    @classmethod
    def get_available_types(cls) -> List[PanelType]:
        return list(cls._panel_types.keys())


# Dashboard layout
@dataclass
class DashboardLayout:
    """Dashboard layout configuration."""
    panels: List['PanelConfig'] = field(default_factory=list)
    grid_columns: int = 12
    row_height: int = 100
    margin: int = 10
    
    def to_dict(self) -> Dict:
        return {
            "panels": [p.__dict__ for p in self.panels],
            "grid_columns": self.grid_columns,
            "row_height": self.row_height,
            "margin": self.margin,
        }
    
    @classmethod
    def default(cls) -> 'DashboardLayout':
        """Create default dashboard layout."""
        return DashboardLayout(
            panels=[
                PanelConfig(
                    panel_id="portfolio",
                    panel_type=PanelType.PORTFOLIO,
                    title="Portfolio",
                    position={"x": 0, "y": 0, "width": 12, "height": 4},
                    refresh_interval=10,
                ),
                PanelConfig(
                    panel_id="positions",
                    panel_type=PanelType.POSITIONS,
                    title="Positions",
                    position={"x": 0, "y": 4, "width": 8, "height": 6},
                    refresh_interval=10,
                ),
                PanelConfig(
                    panel_id="pnl",
                    panel_type=PanelType.PNL,
                    title="P&L",
                    position={"x": 8, "y": 4, "width": 4, "height": 3},
                    refresh_interval=5,
                ),
                PanelConfig(
                    panel_id="risk",
                    panel_type=PanelType.RISK,
                    title="Risk",
                    position={"x": 8, "y": 7, "width": 4, "height": 3},
                    refresh_interval=10,
                ),
                PanelConfig(
                    panel_id="alerts",
                    panel_type=PanelType.ALERTS,
                    title="Alerts",
                    position={"x": 0, "y": 10, "width": 12, "height": 4},
                    refresh_interval=5,
                ),
                PanelConfig(
                    panel_id="strategies",
                    panel_type=PanelType.STRATEGIES,
                    title="Strategies",
                    position={"x": 0, "y": 14, "width": 12, "height": 6},
                    refresh_interval=30,
                ),
            ],
        )


# Convenience
def create_default_dashboard() -> 'DashboardLayout':
    """Create default dashboard layout."""
    return DashboardLayout.default()


def create_panel(panel_type: str, config: Dict = None) -> 'PanelConfig':
    """Create a panel config from dict."""
    panel_type = PanelType(panel_type)
    config = {
        "panel_id": config.get("panel_id", ""),
        "panel_type": panel_type,
        "title": config.get("title", ""),
        "position": config.get("position", {"x": 0, "y": 0, "width": 12, "height": 6}),
        "refresh_interval": config.get("refresh_interval", 30),
        "config": config.get("config", {}),
        "visible": config.get("visible", True),
        "order": config.get("order", 0),
    }
    return PanelConfig(**config)