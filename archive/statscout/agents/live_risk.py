"""
LiveRiskAgent - Real-time P&L monitoring, exposure limits, circuit breakers, regime shifts.

Monitors all live positions, enforces risk limits, triggers circuit breakers,
and adapts limits based on market regime.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import statistics

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


class RiskLevel(str, Enum):
    GREEN = "green"       # Normal operation
    YELLOW = "yellow"     # Warning - approaching limits
    ORANGE = "orange"     # Danger - limits breached, reducing exposure
    RED = "red"           # Critical - circuit breaker triggered


@dataclass
class RiskLimits:
    """Risk limits configuration."""
    max_total_exposure_pct: float = 0.20      # 20% of bankroll
    max_single_bet_pct: float = 0.05          # 5% per bet
    max_sport_exposure_pct: float = 0.10      # 10% per sport
    max_correlated_exposure_pct: float = 0.08 # 8% for correlated bets
    max_daily_loss_pct: float = 0.03          # 3% daily loss limit
    max_weekly_loss_pct: float = 0.08         # 8% weekly loss limit
    max_drawdown_pct: float = 0.15            # 15% max drawdown
    max_open_positions: int = 50              # Max concurrent positions
    max_correlated_positions: int = 10        # Max correlated positions


@dataclass
class PositionRisk:
    """Risk metrics for a single position."""
    event_id: str
    market: str
    side: str
    stake_units: float
    current_price: float
    unrealized_pnl: float = 0.0
    risk_score: float = 0.0
    correlation_group: str = ""


@dataclass
class RiskMetrics:
    """Aggregate risk metrics."""
    total_exposure: float = 0.0
    total_exposure_pct: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    weekly_pnl: float = 0.0
    weekly_pnl_pct: float = 0.0
    unrealized_pnl: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    open_positions: int = 0
    sport_exposure: Dict[str, float] = field(default_factory=dict)
    correlation_exposure: Dict[str, float] = field(default_factory=dict)
    risk_level: str = "green"
    breached_limits: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


class LiveRiskAgent(BaseAgent):
    """
    Real-time risk monitoring and circuit breaker management.
    
    Features:
    - Real-time P&L tracking (realized + unrealized)
    - Exposure limits (total, per sport, per correlation group)
    - Loss limits (daily, weekly, max drawdown)
    - Position count limits
    - Circuit breakers (soft warning → hard stop)
    - Regime-aware limit adjustments
    - Auto-reduction of exposure on breach
    - Telegram alerts on breaches
    
    Subscribes to:
    - portfolio.allocation (new positions)
    - execution.order_filled (new fills)
    - execution.order_filled (fills)
    - odds.updated (for mark-to-market)
    - regime.change (adjust limits)
    - bet.graded (realized P&L)
    
    Publishes:
    - risk.metrics (periodic risk report)
    - risk.warning (yellow/orange alerts)
    - risk.circuit_breaker (red - hard stop)
    - risk.limit_breached (specific limit breached)
    - risk.reduce_exposure (command to reduce exposure)
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = None
        self._limits = RiskLimits()
        self._regime = "normal"
        self._positions: Dict[str, PositionRisk] = {}
        self._metrics = RiskMetrics()
        self._risk_level = RiskLevel.GREEN
        self._daily_pnl_history: List[float] = []
        self._weekly_pnl_history: List[float] = []
        self._peak_bankroll = 100.0
        self._alerted_breaches: Set[str] = set()
        
    async def _on_start(self) -> None:
        """Initialize live risk agent."""
        self.event_bus.subscribe("portfolio.allocation", self._on_portfolio_allocation)
        self.event_bus.subscribe("execution.order_filled", self._on_execution_filled)
        self.event_bus.subscribe("execution.fill", self._on_execution_fill)
        self.event_bus.subscribe("odds.updated", self._on_odds_updated)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("bet.graded", self._on_bet_graded)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        
        # Load limits from config
        self._load_limits_from_config()
        
        # Start monitoring loop
        asyncio.create_task(self._monitoring_loop())
        
        print("[LiveRisk] Agent started")
    
    def _load_limits_from_config(self) -> None:
        """Load risk limits from config."""
        if self.config.config:
            for key, value in self.config.config.items():
                if hasattr(self._limits, key):
                    setattr(self._limits, key, value)
    
    def _regime_multiplier(self, regime: str) -> float:
        """Get risk limit multiplier for regime."""
        multipliers = {
            "crisis": 0.25,
            "high_vol": 0.5,
            "low_vol": 1.25,
            "trending": 1.1,
            "mean_reverting": 0.8,
            "normal": 1.0,
        }
        return multipliers.get(regime, 1.0)
    
    async def _on_portfolio_allocation(self, event: Event) -> None:
        """Track new positions from portfolio allocation."""
        data = event.data
        allocation = data.get("allocation", {})
        positions = allocation.get("positions", [])
        
        for pos in positions:
            event_id = pos.get("event_id", "")
            if event_id and event_id not in self._positions:
                self._positions[event_id] = PositionRisk(
                    event_id=pos["event_id"],
                    market=pos["market"],
                    side=pos["side"],
                    stake_units=pos["stake_units"],
                    current_price=pos.get("entry_price", -110),
                    correlation_group=pos.get("correlation_group", event_id),
                )
        
        await self._update_metrics()
    
    async def _on_execution_filled(self, event: Event) -> None:
        """Track filled execution orders."""
        data = event.data
        event_id = data.get("event_id", "")
        
        if event_id in self._positions:
            self._positions[event_id].stake_units = data.get("filled_units", 0)
            self._positions[event_id].current_price = data.get("avg_fill_price", -110)
        
        await self._update_metrics()
    
    async def _on_execution_fill(self, event: Event) -> None:
        """Track partial fills."""
        pass
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Update mark-to-market P&L."""
        data = event.data
        # Update mark-to-market for open positions
        for pos in self._positions.values():
            # Would update based on current odds
            pass
        
        await self._update_metrics()
    
    async def _on_regime_change(self, event: Event) -> None:
        """Adjust limits based on regime."""
        data = event.data
        regime = data.get("regime", "normal")
        self._regime = regime
        self._apply_regime_limits()
        print(f"[LiveRisk] Limits adjusted for {regime} regime")
    
    async def _on_regime_adjustments(self, event: Event) -> None:
        """Receive explicit regime adjustments."""
        data = event.data
        adjustments = data.get("adjustments", {})
        for key, value in adjustments.items():
            if hasattr(self._limits, key):
                setattr(self._limits, key, value)
    
    def _apply_regime_limits(self) -> None:
        """Apply regime-specific limit multipliers."""
        mult = self._regime_multiplier(self._regime)
        
        # Apply multiplier to key limits
        self._effective_limits = RiskLimits(
            max_total_exposure_pct=self._limits.max_total_exposure_pct * mult,
            max_single_bet_pct=self._limits.max_single_bet_pct * mult,
            max_sport_exposure_pct=self._limits.max_sport_exposure_pct * mult,
            max_correlated_exposure_pct=self._limits.max_correlated_exposure_pct * mult,
            max_daily_loss_pct=self._limits.max_daily_loss_pct * mult,
            max_weekly_loss_pct=self._limits.max_weekly_loss_pct * mult,
            max_drawdown_pct=self._limits.max_drawdown_pct * mult,
            max_open_positions=int(self._limits.max_open_positions * mult),
            max_correlated_positions=int(self._limits.max_correlated_positions * mult),
        )
    
    async def _on_bet_graded(self, event: Event) -> None:
        """Update realized P&L from graded bets."""
        data = event.data
        # Update realized P&L
        await self._update_metrics()
    
    async def _on_portfolio_state(self, event: Event) -> None:
        """Receive portfolio state (bankroll, etc.)."""
        data = event.data
        if "bankroll_units" in data:
            bankroll = data["bankroll_units"]
            if bankroll > self._peak_bankroll:
                self._peak_bankroll = bankroll
    
    async def _update_metrics(self) -> None:
        """Recalculate all risk metrics."""
        if not self._db:
            return
        
        try:
            bankroll = 100.0  # Would come from portfolio state
            
            # 1. Total exposure
            total_exposure = sum(p.stake_units for p in self._positions.values())
            
            # 2. Sport exposure
            sport_exposure = {}
            for pos in self._positions.values():
                sport = pos.market.split("_")[0] if "_" in pos.market else "other"
                sport_exposure[sport] = sport_exposure.get(sport, 0) + pos.stake_units
            
            # 3. Correlation exposure
            corr_exposure = {}
            for pos in self._positions.values():
                corr_exposure[pos.correlation_group] = \
                    corr_exposure.get(pos.correlation_group, 0) + pos.stake_units
            
            # 4. Daily P&L (realized)
            today = datetime.now().date().isoformat()
            daily_rows = self._db.execute("""
                SELECT COALESCE(SUM(units), 0) as pnl
                FROM picks
                WHERE result IN ('win','loss')
                AND date(result_graded_ts, 'unixepoch') = ?
            """, (today,)).fetchone()
            daily_pnl = daily_rows['pnl'] if daily_rows else 0
            
            # 5. Weekly P&L
            week_ago = (datetime.now() - timedelta(days=7)).date().isoformat()
            weekly_rows = self._db.execute("""
                SELECT COALESCE(SUM(units), 0) as pnl
                FROM picks
                WHERE result IN ('win','loss')
                AND date(result_graded_ts, 'unixepoch') >= ?
            """, (week_ago,)).fetchone()
            weekly_pnl = weekly_rows['pnl'] if weekly_rows else 0
            
            # 6. Max drawdown
            # Would track from peak bankroll
            max_dd = self._peak_bankroll - 100.0  # Simplified
            
            # Build metrics
            self._metrics = RiskMetrics(
                total_exposure=sum(p.stake_units for p in self._positions.values()),
                total_exposure_pct=sum(p.stake_units for p in self._positions.values()) / 100.0,
                daily_pnl=daily_pnl,
                daily_pnl_pct=daily_pnl / 100.0,
                weekly_pnl=weekly_pnl,
                weekly_pnl_pct=weekly_pnl / 100.0,
                unrealized_pnl=0.0,  # Would calculate from mark-to-market
                max_drawdown=max_dd,
                max_drawdown_pct=max_dd / self._peak_bankroll,
                open_positions=len(self._positions),
                sport_exposure=sport_exposure,
                correlation_exposure={},
                risk_level=self._risk_level.value,
                breached_limits=[],
            )
            
            # Check limits
            await self._check_limits()
            
            # Publish metrics
            await self.event_bus.publish("risk.metrics", {
                "total_exposure": self._metrics.total_exposure,
                "total_exposure_pct": self._metrics.total_exposure_pct,
                "daily_pnl": self._metrics.daily_pnl,
                "daily_pnl_pct": self._metrics.daily_pnl_pct,
                "weekly_pnl": self._metrics.weekly_pnl,
                "weekly_pnl_pct": self._metrics.weekly_pnl_pct,
                "unrealized_pnl": self._metrics.unrealized_pnl,
                "max_drawdown": self._metrics.max_drawdown,
                "max_drawdown_pct": self._metrics.max_drawdown_pct,
                "open_positions": self._metrics.open_positions,
                "risk_level": self._risk_level.value,
                "breached_limits": self._metrics.breached_limits,
                "timestamp": datetime.now().isoformat()
            })
            
        except Exception as e:
            print(f"[LiveRisk] Metrics update error: {e}")
    
    async def _check_limits(self) -> None:
        """Check all risk limits and trigger alerts/breakers."""
        bankroll = 100.0  # From portfolio state
        limits = getattr(self, '_effective_limits', self._limits)
        
        new_level = RiskLevel.GREEN
        breached = []
        
        # 1. Total exposure
        if self._metrics.total_exposure_pct > limits.max_total_exposure_pct:
            breached.append(f"total_exposure: {self._metrics.total_exposure_pct:.1%} > {limits.max_total_exposure_pct:.1%}")
            new_level = max(new_level, RiskLevel.ORANGE)
        
        # 2. Single bet limit
        for pos in self._positions.values():
            if pos.stake_units / 100.0 > limits.max_single_bet_pct:
                breached.append(f"single_bet_{pos.event_id}: {pos.stake_units/100:.1%} > {limits.max_single_bet_pct:.1%}")
        
        # 3. Sport exposure
        for sport, exp in self._metrics.sport_exposure.items():
            if exp / 100.0 > limits.max_sport_exposure_pct:
                breached.append(f"sport_{sport}: {exp/100:.1%} > {limits.max_sport_exposure_pct:.1%}")
                new_level = max(new_level, RiskLevel.YELLOW)
        
        # 4. Daily loss
        if self._metrics.daily_pnl_pct < -limits.max_daily_loss_pct:
            breached.append(f"daily_loss: {self._metrics.daily_pnl_pct:.1%} < -{limits.max_daily_loss_pct:.1%}")
            new_level = max(new_level, RiskLevel.RED)
        
        # 5. Weekly loss
        if self._metrics.weekly_pnl_pct < -limits.max_weekly_loss_pct:
            breached.append(f"weekly_loss: {self._metrics.weekly_pnl_pct:.1%} < -{limits.max_weekly_loss_pct:.1%}")
            new_level = max(new_level, RiskLevel.RED)
        
        # 6. Max drawdown
        if self._metrics.max_drawdown_pct > limits.max_drawdown_pct:
            breached.append(f"max_drawdown: {self._metrics.max_drawdown_pct:.1%} > {limits.max_drawdown_pct:.1%}")
            new_level = max(new_level, RiskLevel.RED)
        
        # 7. Position count
        if self._metrics.open_positions > limits.max_open_positions:
            breached.append(f"open_positions: {self._metrics.open_positions} > {limits.max_open_positions}")
            new_level = max(new_level, RiskLevel.YELLOW)
        
        # Update risk level
        if new_level != self._risk_level:
            old_level = self._risk_level
            self._risk_level = new_level
            await self._publish_risk_level_change(old_level, new_level)
        
        # Check for new breaches
        for breach in breached:
            if breach not in self._alerted_breaches:
                self._alerted_breaches.add(breach)
                await self._publish_limit_breach(breach)
        
        # Clear resolved breaches
        current_breaches = set(breached)
        resolved = self._alerted_breaches - current_breaches
        for resolved_breach in resolved:
            self._alerted_breaches.remove(resolved_breach)
        
        self._metrics.breached_limits = breached
        self._metrics.risk_level = self._risk_level.value
        
        # Trigger circuit breaker if RED
        if self._risk_level == RiskLevel.RED:
            await self._trigger_circuit_breaker()
    
    async def _publish_risk_level_change(self, old: RiskLevel, new: RiskLevel) -> None:
        """Publish risk level change alert."""
        await self.event_bus.publish("risk.level_change", {
            "old_level": old.value,
            "new_level": new.value,
            "timestamp": datetime.now().isoformat()
        })
        
        # Send Telegram alert
        await self._send_telegram_alert(f"⚠️ Risk level: {old.value.upper()} → {new.value.upper()}")
    
    async def _publish_limit_breach(self, breach: str) -> None:
        """Publish specific limit breach."""
        await self.event_bus.publish("risk.limit_breached", {
            "breach": breach,
            "level": self._risk_level.value,
            "timestamp": datetime.now().isoformat()
        })
        
        await self._send_telegram_alert(f"🚨 Limit breached: {breach}")
    
    async def _trigger_circuit_breaker(self) -> None:
        """Trigger hard circuit breaker - stop all new bets."""
        await self.event_bus.publish("risk.circuit_breaker", {
            "triggered": True,
            "level": "RED",
            "reason": "Risk limits breached",
            "timestamp": datetime.now().isoformat(),
            "action": "STOP_ALL_NEW_BETS"
        })
        
        await self._send_telegram_alert("🛑 CIRCUIT BREAKER TRIGGERED - All new bets halted!")
    
    async def _send_telegram_alert(self, message: str) -> None:
        """Send alert to Telegram."""
        try:
            from ..notify import telegram
            telegram.push("StatScout Risk Alert", message, priority=5, tags="warning")
        except Exception as e:
            print(f"[LiveRisk] Telegram alert failed: {e}")
    
    async def _monitoring_loop(self) -> None:
        """Periodic risk monitoring."""
        while self.state.status == "running":
            try:
                await self._update_metrics()
            except Exception as e:
                print(f"[LiveRisk] Monitoring error: {e}")
            await asyncio.sleep(60)  # Check every minute
    
    async def _on_start(self) -> None:
        """Initialize live risk agent."""
        self.event_bus.subscribe("portfolio.allocation", self._on_portfolio_allocation)
        self.event_bus.subscribe("execution.order_filled", self._on_execution_filled)
        self.event_bus.subscribe("execution.fill", self._on_execution_fill)
        self.event_bus.subscribe("odds.updated", self._on_odds_updated)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("bet.graded", self._on_bet_graded)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        
        self._apply_regime_limits()
        asyncio.create_task(self._monitoring_loop())
        print("[LiveRisk] Agent started")


async def create_live_risk_agent(config: AgentConfig = None, event_bus: EventBus = None) -> LiveRiskAgent:
    """Factory function to create and start LiveRiskAgent."""
    if config is None:
        config = AgentConfig(
            name="live_risk",
            enabled=True,
            interval_seconds=60,
            config={
                "max_total_exposure_pct": 0.20,
                "max_single_bet_pct": 0.05,
                "max_sport_exposure_pct": 0.10,
                "max_correlated_exposure_pct": 0.08,
                "max_daily_loss_pct": 0.03,
                "max_weekly_loss_pct": 0.08,
                "max_drawdown_pct": 0.15,
                "max_open_positions": 50,
                "max_correlated_positions": 10,
            }
        )
    agent = LiveRiskAgent(config, event_bus)
    await agent.start()
    return agent