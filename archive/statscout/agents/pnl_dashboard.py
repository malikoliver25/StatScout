"""
Real-time P&L Dashboard for StatScout.

Provides live positions, unrealized P&L, Greeks, scenario analysis,
and risk metrics for the portfolio.
"""
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable
import json

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.core.protocols import Position, Fill
from statscout import db as dbmod
from statscout.notify import send_agent_alert


@dataclass
class Greeks:
    """Option-style Greeks for positions."""
    delta: float = 0.0      # Directional exposure
    gamma: float = 0.0      # Delta change per point
    theta: float = 0.0      # Time decay per day
    vega: float = 0.0       # Volatility sensitivity
    rho: float = 0.0        # Interest rate sensitivity


@dataclass
class ScenarioResult:
    """Result of a what-if scenario."""
    scenario_name: str
    assumptions: Dict[str, Any]
    portfolio_pnl: float
    position_pnls: Dict[str, float]
    max_drawdown: float
    var_95: float  # Value at Risk 95%
    var_99: float  # Value at Risk 99%


@dataclass
class PortfolioSnapshot:
    """Complete portfolio snapshot."""
    timestamp: datetime
    total_bankroll: float
    total_exposure: float
    unrealized_pnl: float
    realized_pnl: float
    daily_pnl: float
    weekly_pnl: float
    monthly_pnl: float
    max_drawdown: float
    current_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    win_rate: float
    avg_win: float
    avg_loss: float
    positions: List[Position]
    greeks: Greeks
    risk_metrics: Dict[str, float]


class PnLDashboardAgent(BaseAgent):
    """
    Real-time P&L Dashboard Agent.
    
    Features:
    - Live position tracking with unrealized P&L
    - Greeks calculation for positions
    - Scenario analysis (what-if)
    - Risk metrics (VaR, Sharpe, drawdown)
    - Historical performance tracking
    - Real-time alerts on risk limits
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.pnl_config = config.config.get("pnl_dashboard", {})
        
        # State
        self._positions: Dict[str, Position] = {}
        self._fills: List[Fill] = []
        self._snapshots: List[PortfolioSnapshot] = []
        self._bankroll_history: List[Dict] = []
        
        # Configuration
        self.update_interval = self.pnl_config.get("update_interval_seconds", 30)
        self.snapshot_interval = self.pnl_config.get("snapshot_interval_seconds", 300)
        self.history_days = self.pnl_config.get("history_days", 90)
        self.enable_greeks = self.pnl_config.get("enable_greeks", True)
        self.enable_scenarios = self.pnl_config.get("enable_scenarios", True)
        
        # Risk limits
        self.max_drawdown_alert = self.pnl_config.get("max_drawdown_alert_pct", 0.10)
        self.max_exposure_alert = self.pnl_config.get("max_exposure_alert_pct", 0.50)
        self.var_95_limit = self.pnl_config.get("var_95_limit_pct", 0.05)
        
        # Database
        self._db = None
        
        # Scenario definitions
        self.scenarios = self._load_scenarios()
        
        # Callbacks
        self._on_snapshot_callbacks: List[Callable] = []
    
    def _load_scenarios(self) -> Dict[str, Dict]:
        """Load scenario definitions."""
        return {
            "base": {"name": "Base Case", "adjustments": {}},
            "bull_market": {"name": "Bull Market", "adjustments": {"market_move": 0.05}},
            "bear_market": {"name": "Bear Market", "adjustments": {"market_move": -0.05}},
            "crash": {"name": "Market Crash", "adjustments": {"market_move": -0.15, "vol_spike": 2.0}},
            "rate_hike": {"name": "Rate Hike", "adjustments": {"rate_change": 0.005}},
            "vol_spike": {"name": "Vol Spike", "adjustments": {"vol_change": 1.5}},
            "sports_specific": {"name": "Sports Specific", "adjustments": {}},
        }
    
    async def _on_start(self) -> None:
        """Initialize P&L dashboard."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id TEXT PRIMARY KEY,
                timestamp TIMESTAMP NOT NULL,
                snapshot_json TEXT NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS bankroll_history (
                date DATE PRIMARY KEY,
                bankroll REAL NOT NULL,
                peak_bankroll REAL NOT NULL,
                drawdown REAL NOT NULL,
                daily_pnl REAL NOT NULL
            )
        """)
        self._db.commit()
        
        # Load existing positions from fills
        await self._load_positions_from_fills()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("order.filled", self._on_fill)
            self.event_bus.subscribe("portfolio.rebalance", self._on_rebalance)
            self.event_bus.subscribe("position.update", self._on_position_update)
        
        # Start loops
        asyncio.create_task(self._update_loop())
        asyncio.create_task(self._snapshot_loop())
        asyncio.create_task(self._risk_monitor_loop())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "P&L Dashboard started - tracking positions, Greeks, scenarios",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "P&L Dashboard stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        await self._update_metrics()
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_fill(self, event: Event) -> None:
        """Handle fill event."""
        fill_data = event.data
        fill = Fill(**fill_data["fill"])
        self._fills.append(fill)
        
        # Update position
        await self._update_position_from_fill(fill)
        
        # Trigger immediate update
        await self._update_metrics()
    
    async def _on_rebalance(self, event: Event) -> None:
        """Handle rebalance."""
        await self._update_metrics()
    
    async def _on_position_update(self, event: Event) -> None:
        """Handle external position update."""
        pos_data = event.data
        position = Position(**pos_data)
        self._positions[position.id] = position
        await self._update_metrics()
    
    # ============================================================
    # Position Management
    # ============================================================
    
    async def _load_positions_from_fills(self) -> None:
        """Reconstruct positions from fill history."""
        cursor = self._db.execute("""
            SELECT fill_json FROM broker_fills
            ORDER BY created_at
        """)
        
        for row in cursor.fetchall():
            import json
            fill = Fill(**json.loads(row[0]))
            self._fills.append(fill)
        
        # Reconstruct positions
        positions = defaultdict(lambda: {
            "event_id": "",
            "sport": "",
            "market": "",
            "side": "",
            "line": 0.0,
            "entry_price": 0,
            "current_price": 0,
            "size": 0.0,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "opened_at": datetime.utcnow()
        })
        
        for fill in self._fills:
            # Get order info to reconstruct position
            cursor = self._db.execute(
                "SELECT order_json FROM broker_orders WHERE id = ?",
                (fill.order_id,)
            )
            row = cursor.fetchone()
            if row:
                import json
                order = json.loads(row[0])
                key = f"{order['event_id']}:{order['market']}:{order['side']}"
                pos = positions[key]
                pos["event_id"] = order["event_id"]
                pos["sport"] = order["sport"]
                pos["market"] = order["market"]
                pos["side"] = order["side"]
                pos["line"] = order["line"]
                pos["entry_price"] = fill.price
                pos["current_price"] = order.get("price", fill.price)
                pos["size"] += fill.size
                pos["opened_at"] = min(pos.get("opened_at", datetime.utcnow()), fill.timestamp)
        
        for key, data in positions.items():
            if data["size"] > 0:
                position = Position(id=key, **data)
                self._positions[key] = position
    
    async def _update_position_from_fill(self, fill: Fill) -> None:
        """Update position from new fill."""
        # Get order to determine position key
        cursor = self._db.execute(
            "SELECT order_json FROM broker_orders WHERE id = ?",
            (fill.order_id,)
        )
        row = cursor.fetchone()
        if not row:
            return
        
        import json
        order = json.loads(row[0])
        key = f"{order['event_id']}:{order['market']}:{order['side']}"
        
        if key not in self._positions:
            self._positions[key] = Position(
                id=key,
                event_id=order["event_id"],
                sport=order["sport"],
                market=order["market"],
                side=order["side"],
                line=order["line"],
                entry_price=fill.price,
                current_price=order.get("price", fill.price),
                size=0.0,
                opened_at=fill.timestamp
            )
        
        pos = self._positions[key]
        pos.size += fill.size
        pos.current_price = order.get("price", fill.price)
        pos.unrealized_pnl = self._calculate_unrealized_pnl(pos)
    
    def _calculate_unrealized_pnl(self, position: Position) -> float:
        """Calculate unrealized P&L for a position."""
        # For spreads/totals: P&L = size * (current_price - entry_price) / 100 * 100
        # Simplified: each unit = $1 per point
        price_diff = position.current_price - position.entry_price
        if position.side in ["away", "under"]:
            price_diff = -price_diff
        return position.size * price_diff * 1.0  # Simplified
    
    # ============================================================
    # Greeks Calculation
    # ============================================================
    
    def _calculate_greeks(self) -> Greeks:
        """Calculate portfolio Greeks."""
        if not self.enable_greeks:
            return Greeks()
        
        greeks = Greeks()
        
        for pos in self._positions.values():
            if pos.size == 0:
                continue
            
            # Delta: directional exposure (simplified for sports betting)
            # Long positions have positive delta, short have negative
            delta = pos.size * (1 if pos.side in ["home", "over"] else -1)
            greeks.delta += delta
            
            # Gamma: how delta changes with price (zero for linear bets)
            # But for parlays/SGPs, there's convexity
            if pos.market in ["sgp", "parlay"]:
                greeks.gamma += pos.size * 0.01
            
            # Theta: time decay (positions lose value as game approaches)
            hours_to_game = self._hours_to_game(pos.event_id)
            if hours_to_game > 0:
                greeks.theta += -pos.size * 0.001 * (24 / hours_to_game)
            
            # Vega: volatility sensitivity
            # Higher for props, live bets
            if pos.market in ["player_props", "live"]:
                greeks.vega += pos.size * 0.01
        
        return greeks
    
    def _hours_to_game(self, event_id: str) -> float:
        """Estimate hours until game starts."""
        # Would query game time from database
        return 24.0  # Placeholder
    
    # ============================================================
    # Scenario Analysis
    # ============================================================
    
    def _run_scenario(self, scenario_name: str) -> ScenarioResult:
        """Run a what-if scenario."""
        scenario = self.scenarios.get(scenario_name, self.scenarios["base"])
        adjustments = scenario.get("adjustments", {})
        
        position_pnls = {}
        total_pnl = 0.0
        
        for pos_id, pos in self._positions.items():
            # Calculate P&L under scenario
            pnl = pos.unrealized_pnl
            
            # Apply scenario adjustments
            if "market_move" in adjustments:
                move = adjustments["market_move"]
                # Market move affects all positions
                if pos.side in ["home", "over"]:
                    pnl += pos.size * move * 100  # Scale
                else:
                    pnl -= pos.size * move * 100
            
            if "vol_spike" in adjustments:
                vol = adjustments["vol_spike"]
                # Volatility spike increases uncertainty
                pnl *= (1 - 0.1 * (vol - 1))
            
            position_pnls[pos_id] = pnl
            total_pnl += pnl
        
        # Calculate risk metrics
        pnls = list(position_pnls.values())
        var_95 = self._calculate_var(pnls, 0.95) if pnls else 0
        var_99 = self._calculate_var(pnls, 0.99) if pnls else 0
        max_dd = min(pnls) if pnls else 0
        
        return ScenarioResult(
            scenario_name=scenario["name"],
            assumptions=adjustments,
            portfolio_pnl=total_pnl,
            position_pnls=position_pnls,
            max_drawdown=abs(max_dd),
            var_95=var_95,
            var_99=var_99
        )
    
    def _calculate_var(self, pnls: List[float], confidence: float) -> float:
        """Calculate Value at Risk."""
        if not pnls:
            return 0.0
        sorted_pnls = sorted(pnls)
        index = int((1 - confidence) * len(sorted_pnls))
        return abs(sorted_pnls[max(0, index - 1)])
    
    # ============================================================
    # Metrics & Snapshots
    # ============================================================
    
    async def _update_metrics(self) -> None:
        """Update all metrics and create snapshot."""
        # Calculate portfolio metrics
        total_unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        total_realized = sum(p.realized_pnl for p in self._positions.values())
        total_exposure = sum(abs(p.size * p.entry_price) for p in self._positions.values())
        
        # Get bankroll
        cursor = self._db.execute("SELECT value FROM portfolio_state WHERE key = 'bankroll'")
        row = cursor.fetchone()
        bankroll = float(row[0]) if row else 100.0
        
        # Calculate drawdown
        cursor = self._db.execute("SELECT value FROM portfolio_state WHERE key = 'peak_bankroll'")
        row = cursor.fetchone()
        peak = float(row[0]) if row else bankroll
        drawdown = (peak - bankroll) / peak if peak > 0 else 0
        
        # Calculate Sharpe/Sortino (simplified)
        sharpe = self._calculate_sharpe()
        sortino = self._calculate_sortino()
        
        # Win rate
        cursor = self._db.execute("""
            SELECT COUNT(*) as total, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) as wins
            FROM picks WHERE result IS NOT NULL
        """)
        row = cursor.fetchone()
        win_rate = row[1] / row[0] if row and row[0] > 0 else 0
        
        # Avg win/loss
        cursor = self._db.execute("""
            SELECT AVG(units * price / 100) FROM picks WHERE result='win'
        """)
        row = cursor.fetchone()
        avg_win = float(row[0]) if row and row[0] else 0
        
        cursor = self._db.execute("""
            SELECT AVG(units * price / 100) FROM picks WHERE result='loss'
        """)
        row = cursor.fetchone()
        avg_loss = float(row[0]) if row and row[0] else 0
        
        # Greeks
        greeks = self._calculate_greeks()
        
        # Risk metrics
        risk_metrics = {
            "var_95": self._run_scenario("base").var_95,
            "var_99": self._run_scenario("base").var_99,
            "max_drawdown_pct": drawdown,
            "exposure_pct": total_exposure / bankroll if bankroll > 0 else 0,
            "leverage": total_exposure / bankroll if bankroll > 0 else 0,
        }
        
        # Create snapshot
        snapshot = PortfolioSnapshot(
            timestamp=datetime.utcnow(),
            total_bankroll=bankroll,
            total_exposure=total_exposure,
            unrealized_pnl=total_unrealized,
            realized_pnl=total_realized,
            daily_pnl=total_unrealized,  # Simplified
            weekly_pnl=0.0,  # Would calculate from history
            monthly_pnl=0.0,
            max_drawdown=drawdown,
            current_drawdown=drawdown,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            positions=list(self._positions.values()),
            greeks=greeks,
            risk_metrics=risk_metrics
        )
        
        self._snapshots.append(snapshot)
        if len(self._snapshots) > 1000:
            self._snapshots = self._snapshots[-1000:]
        
        # Store snapshot
        self._store_snapshot(snapshot)
        
        # Trigger callbacks
        for callback in self._on_snapshot_callbacks:
            try:
                callback(snapshot)
            except Exception:
                pass
    
    def _calculate_sharpe(self) -> float:
        """Calculate Sharpe ratio."""
        if len(self._snapshots) < 2:
            return 0.0
        returns = [(s.total_bankroll - self._snapshots[i-1].total_bankroll) / self._snapshots[i-1].total_bankroll 
                   for i, s in enumerate(self._snapshots[1:], 1)]
        if not returns:
            return 0.0
        import statistics
        mean_ret = statistics.mean(returns)
        std_ret = statistics.stdev(returns) if len(returns) > 1 else 0
        return (mean_ret / std_ret * (252 ** 0.5)) if std_ret > 0 else 0
    
    def _calculate_sortino(self) -> float:
        """Calculate Sortino ratio."""
        if len(self._snapshots) < 2:
            return 0.0
        returns = [(s.total_bankroll - self._snapshots[i-1].total_bankroll) / self._snapshots[i-1].total_bankroll 
                   for i, s in enumerate(self._snapshots[1:], 1)]
        downside = [r for r in returns if r < 0]
        if not downside:
            return float('inf')
        import statistics
        mean_ret = statistics.mean(returns)
        downside_std = statistics.stdev(downside) if len(downside) > 1 else 0
        return (mean_ret / downside_std * (252 ** 0.5)) if downside_std > 0 else 0
    
    # ============================================================
    # Loops
    # ============================================================
    
    async def _update_loop(self) -> None:
        """Main update loop."""
        while self.state.value == "running":
            await asyncio.sleep(self.update_interval)
            await self._update_metrics()
    
    async def _snapshot_loop(self) -> None:
        """Snapshot loop."""
        while self.state.value == "running":
            await asyncio.sleep(self.snapshot_interval)
            await self._create_persistent_snapshot()
    
    async def _risk_monitor_loop(self) -> None:
        """Monitor risk limits."""
        while self.state.value == "running":
            await asyncio.sleep(60)
            await self._check_risk_limits()
    
    async def _check_risk_limits(self) -> None:
        """Check and alert on risk limits."""
        if not self._snapshots:
            return
        
        latest = self._snapshots[-1]
        
        # Drawdown alert
        if latest.current_drawdown > self.max_drawdown_alert:
            send_agent_alert(
                self.config.name, "drawdown_alert",
                f"Drawdown {latest.current_drawdown:.1%} exceeds limit {self.max_drawdown_alert:.1%}",
                priority=1
            )
        
        # Exposure alert
        if latest.risk_metrics.get("exposure_pct", 0) > self.max_exposure_alert:
            send_agent_alert(
                self.config.name, "exposure_alert",
                f"Exposure {latest.risk_metrics['exposure_pct']:.1%} exceeds limit",
                priority=2
            )
        
        # VaR alert
        if latest.risk_metrics.get("var_95", 0) > self.var_95_limit * latest.total_bankroll:
            send_agent_alert(
                self.config.name, "var_alert",
                f"VaR95 ${latest.risk_metrics['var_95']:.2f} exceeds limit",
                priority=2
            )
    
    async def _create_persistent_snapshot(self) -> None:
        """Create persistent snapshot in database."""
        if not self._snapshots:
            return
        
        latest = self._snapshots[-1]
        import json
        self._db.execute(
            "INSERT INTO portfolio_snapshots (id, timestamp, snapshot_json) VALUES (?, ?, ?)",
            (f"snap_{datetime.utcnow().isoformat()}", latest.timestamp, json.dumps(latest.__dict__, default=str))
        )
        self._db.commit()
    
    def _store_snapshot(self, snapshot: PortfolioSnapshot) -> None:
        """Store snapshot in memory and database."""
        # Already stored in _snapshots list
        pass
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_current_snapshot(self) -> Optional[PortfolioSnapshot]:
        """Get latest portfolio snapshot."""
        return self._snapshots[-1] if self._snapshots else None
    
    def get_scenario_result(self, scenario: str) -> ScenarioResult:
        """Run and return scenario result."""
        return self._run_scenario(scenario)
    
    def get_all_scenarios(self) -> Dict[str, ScenarioResult]:
        """Run all scenarios."""
        return {name: self._run_scenario(name) for name in self.scenarios}
    
    def get_position(self, position_id: str) -> Optional[Position]:
        """Get specific position."""
        return self._positions.get(position_id)
    
    def get_all_positions(self) -> List[Position]:
        """Get all positions."""
        return list(self._positions.values())
    
    def get_greeks(self) -> Greeks:
        """Get current Greeks."""
        return self._calculate_greeks()
    
    def get_risk_metrics(self) -> Dict[str, float]:
        """Get current risk metrics."""
        if not self._snapshots:
            return {}
        return self._snapshots[-1].risk_metrics
    
    def get_history(self, days: int = 30) -> List[PortfolioSnapshot]:
        """Get historical snapshots."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        return [s for s in self._snapshots if s.timestamp >= cutoff]
    
    def on_snapshot(self, callback: Callable[[PortfolioSnapshot], None]) -> None:
        """Register callback for snapshot updates."""
        self._on_snapshot_callbacks.append(callback)


# ============================================================
# Convenience
# ============================================================

async def create_pnl_dashboard(config: Dict[str, Any] = None, event_bus: EventBus = None) -> PnLDashboardAgent:
    """Create and start P&L dashboard."""
    agent_config = AgentConfig(
        name="pnl_dashboard",
        config=config or {}
    )
    agent = PnLDashboardAgent(agent_config, event_bus)
    await agent.start()
    return agent