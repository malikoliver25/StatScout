"""
Portfolio Manager Agent - Kelly sizing, correlation, drawdown limits.
Turns raw picks into risk-managed positions.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date
from collections import defaultdict
import asyncio
import math

from .base import BaseAgent, AgentConfig, AgentState
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, GateConfig, BetType
from ..domain.services import calculate_kelly, calculate_edge, implied_probability
from ..notify import send_agent_alert, send_portfolio_alert
from .. import db as dbmod


@dataclass
class PortfolioState:
    """Current portfolio state."""
    total_bankroll: float = 100.0
    current_exposure: float = 0.0
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    max_drawdown: float = 0.0
    current_drawdown: float = 0.0
    peak_bankroll: float = 100.0
    open_positions: Dict[str, Any] = field(default_factory=dict)
    correlation_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class SizedBet:
    """A pick with calculated position size."""
    pick: Pick
    kelly_units: float
    final_units: float
    risk_score: float
    correlation_adjustment: float
    drawdown_adjustment: float
    max_units_allowed: float
    reasons: List[str] = field(default_factory=list)


@dataclass
class RiskLimits:
    """Risk limits configuration."""
    max_bankroll_pct_per_bet: float = 0.03  # 3% max per bet
    max_bankroll_pct_per_sport: float = 0.15  # 15% max per sport
    max_bankroll_pct_per_team: float = 0.05  # 5% max per team
    max_correlation_exposure: float = 0.20  # 20% max correlated exposure
    max_daily_loss_pct: float = 0.10  # 10% daily loss limit
    max_weekly_loss_pct: float = 0.15  # 15% weekly loss limit
    max_drawdown_pct: float = 0.25  # 25% max drawdown
    kelly_fraction: float = 0.25  # Fraction of full Kelly
    max_kelly_per_bet: float = 0.5  # Cap on Kelly fraction
    min_edge_for_bet: float = 0.01  # Minimum edge to bet


class PortfolioManagerAgent(BaseAgent):
    """
    Portfolio Manager Agent - Risk management and position sizing.
    
    Responsibilities:
    - Kelly criterion position sizing with correlation adjustment
    - Drawdown monitoring and circuit breakers
    - Correlation tracking across positions
    - Daily/weekly loss limits
    - Portfolio health monitoring
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.risk_limits = RiskLimits(**config.config.get("risk_limits", {}))
        self.portfolio_state = PortfolioState()
        self._db = None
        self._last_drawdown_check = None
    
    async def _on_start(self) -> None:
        """Initialize portfolio state from database."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._load_portfolio_state()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("pick.generated", self._on_pick_generated)
            self.event_bus.subscribe("pick.result", self._on_pick_result)
            self.event_bus.subscribe("portfolio.update_requested", self._on_update_requested)
        
        send_agent_alert(
            self.config.name, "started",
            "Portfolio Manager started - monitoring risk limits",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        """Save portfolio state on stop."""
        await self._save_portfolio_state()
        send_agent_alert(
            self.config.name, "stopped",
            "Portfolio Manager stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic portfolio health check."""
        await self._check_risk_limits()
        await self._update_correlations()
        await self._check_drawdown_circuit_breaker()
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_pick_generated(self, event: Event) -> None:
        """Handle new pick from Scout agent."""
        pick_data = event.data
        pick = self._dict_to_pick(pick_data)
        
        # Size the bet
        sized_bet = await self.size_bet(pick)
        
        if sized_bet.final_units > 0:
            # Publish sized bet for execution
            await self.event_bus.publish("bet.sized", {
                "pick": self._pick_to_dict(sized_bet.pick),
                "units": sized_bet.final_units,
                "risk_score": sized_bet.risk_score,
                "adjustments": {
                    "correlation": sized_bet.correlation_adjustment,
                    "drawdown": sized_bet.drawdown_adjustment,
                },
                "reasons": sized_bet.reasons,
            })
        else:
            # Rejected
            await self.event_bus.publish("bet.rejected", {
                "pick": self._pick_to_dict(pick),
                "reasons": sized_bet.reasons,
            })
    
    async def _on_pick_result(self, event: Event) -> None:
        """Handle pick result (win/loss/push)."""
        pick_id = event.data.get("pick_id")
        result = event.data.get("result")  # "win", "loss", "push"
        units = event.data.get("units", 0)
        pnl = event.data.get("pnl", 0)
        
        await self._update_portfolio_pnl(pnl, units)
        
        # Remove from open positions
        if pick_id in self.portfolio_state.open_positions:
            del self.portfolio_state.open_positions[pick_id]
    
    async def _on_update_requested(self, event: Event) -> None:
        """Handle portfolio update request."""
        await self._save_portfolio_state()
        status = self.get_portfolio_status()
        await self.event_bus.publish("portfolio.status", status)
    
    # ============================================================
    # Core Sizing Logic
    # ============================================================
    
    async def size_bet(self, pick: Pick) -> 'SizedBet':
        """
        Calculate position size for a pick using Kelly + correlation + drawdown adjustments.
        """
        reasons = []
        
        # 1. Base Kelly sizing
        kelly_units = calculate_kelly(
            pick.edge,
            pick.price,
            kelly_fraction=self.risk_limits.kelly_fraction,
            max_kelly=self.risk_limits.max_kelly_per_bet
        )
        
        if kelly_units <= 0:
            return SizedBet(
                pick=pick,
                kelly_units=0,
                final_units=0,
                risk_score=1.0,
                correlation_adjustment=1.0,
                drawdown_adjustment=1.0,
                max_units_allowed=0,
                reasons=["No Kelly edge"]
            )
        
        # 2. Apply risk limits
        max_units = self._calculate_max_units(pick)
        kelly_units = min(kelly_units, max_units)
        
        if kelly_units <= self.risk_limits.min_edge_for_bet:
            return SizedBet(
                pick=pick,
                kelly_units=kelly_units,
                final_units=0,
                risk_score=1.0,
                correlation_adjustment=1.0,
                drawdown_adjustment=1.0,
                max_units_allowed=max_units,
                reasons=["Below minimum edge threshold"]
            )
        
        # 3. Correlation adjustment
        correlation_adj = await self._calculate_correlation_adjustment(pick)
        adjusted_units = kelly_units * correlation_adj
        
        # 4. Drawdown adjustment
        drawdown_adj = self._calculate_drawdown_adjustment()
        adjusted_units = adjusted_units * drawdown_adj
        
        # 5. Final cap
        final_units = min(adjusted_units, max_units)
        
        # Calculate risk score (0-1, lower is better)
        risk_score = self._calculate_risk_score(pick, final_units)
        
        return SizedBet(
            pick=pick,
            kelly_units=kelly_units,
            final_units=final_units,
            risk_score=risk_score,
            correlation_adjustment=correlation_adj,
            drawdown_adjustment=drawdown_adj,
            max_units_allowed=max_units,
            reasons=reasons,
        )
    
    def _calculate_max_units(self, pick: Pick) -> float:
        """Calculate maximum allowed units based on risk limits."""
        bankroll = self.portfolio_state.total_bankroll
        
        # Per-bet limit
        max_per_bet = bankroll * self.risk_limits.max_bankroll_pct_per_bet
        
        # Per-sport limit
        sport_exposure = sum(
            pos.get("units", 0) for pos in self.portfolio_state.open_positions.values()
            if pos.get("sport") == pick.sport
        )
        max_per_sport = bankroll * self.risk_limits.max_bankroll_pct_per_sport - sport_exposure
        
        # Per-team limit (simplified - would need team mapping)
        max_per_team = bankroll * self.risk_limits.max_bankroll_pct_per_team
        
        return max(0, min(max_per_bet, max_per_sport, max_per_team))
    
    async def _calculate_correlation_adjustment(self, pick: Pick) -> float:
        """Reduce size based on correlation with existing positions."""
        if not self.portfolio_state.open_positions:
            return 1.0
        
        total_corr_exposure = 0.0
        for pos_id, pos in self.portfolio_state.open_positions.items():
            # Simplified correlation: same sport = 0.5, same team = 0.8
            if pos.get("sport") == pick.sport:
                corr = 0.5
            else:
                corr = 0.1  # Cross-sport correlation
            
            pos_units = pos.get("units", 0)
            bankroll = self.portfolio_state.total_bankroll
            total_corr_exposure += (pos_units / bankroll) * corr
        
        # New position correlation
        new_pos_pct = 0.03  # Assume ~3% position
        total_corr_exposure += new_pos_pct * 0.5
        
        # Reduce if over limit
        if total_corr_exposure > self.risk_limits.max_correlation_exposure:
            return max(0.1, self.risk_limits.max_correlation_exposure / total_corr_exposure)
        
        return 1.0
    
    def _calculate_drawdown_adjustment(self) -> float:
        """Reduce size based on current drawdown."""
        if self.portfolio_state.peak_bankroll <= 0:
            return 1.0
        
        current_dd = self.portfolio_state.current_drawdown
        max_dd = self.risk_limits.max_drawdown_pct
        
        if current_dd >= max_dd:
            return 0.0  # Circuit breaker - no new bets
        
        if current_dd >= max_dd * 0.75:
            return 0.25  # Severe reduction
        elif current_dd >= max_dd * 0.5:
            return 0.5   # Moderate reduction
        elif current_dd >= max_dd * 0.25:
            return 0.75  # Light reduction
        
        return 1.0
    
    def _calculate_risk_score(self, pick: Pick, units: float) -> float:
        """Calculate risk score (0-1, lower is better)."""
        score = 0.0
        
        # Edge quality
        if pick.edge < 0.02:
            score += 0.3
        elif pick.edge < 0.05:
            score += 0.1
        
        # Confidence
        if pick.confidence < 0.55:
            score += 0.2
        elif pick.confidence < 0.6:
            score += 0.1
        
        # Position size relative to bankroll
        bankroll = self.portfolio_state.total_bankroll
        if bankroll > 0:
            pos_pct = units / bankroll
            if pos_pct > 0.02:
                score += 0.2
            elif pos_pct > 0.01:
                score += 0.1
        
        # Correlation risk
        if pick.sport in [pos.get("sport") for pos in self.portfolio_state.open_positions.values()]:
            score += 0.1
        
        # Drawdown risk
        dd_pct = self.portfolio_state.current_drawdown / max(self.risk_limits.max_drawdown_pct, 0.01)
        score += dd_pct * 0.3
        
        return min(1.0, score)
    
    # ============================================================
    # Portfolio State Management
    # ============================================================
    
    async def _load_portfolio_state(self) -> None:
        """Load portfolio state from database."""
        try:
            # Load bankroll, P&L, open positions
            cursor = self._db.execute("""
                SELECT key, value FROM portfolio_state
            """)
            for row in cursor.fetchall():
                if row[0] == "bankroll":
                    self.portfolio_state.total_bankroll = float(row[1])
                elif row[0] == "peak_bankroll":
                    self.portfolio_state.peak_bankroll = float(row[1])
                elif row[0] == "daily_pnl":
                    self.portfolio_state.daily_pnl = float(row[1])
                elif row[0] == "weekly_pnl":
                    self.portfolio_state.weekly_pnl = float(row[1])
            
            # Load open positions
            cursor = self._db.execute("""
                SELECT pick_id, data FROM open_positions
            """)
            import json
            for row in cursor.fetchall():
                self.portfolio_state.open_positions[row[0]] = json.loads(row[1])
                
        except Exception:
            # First run - use defaults
            pass
    
    async def _save_portfolio_state(self) -> None:
        """Save portfolio state to database."""
        try:
            import json
            
            # Save scalar values
            for key, value in [
                ("bankroll", self.portfolio_state.total_bankroll),
                ("peak_bankroll", self.portfolio_state.peak_bankroll),
                ("daily_pnl", self.portfolio_state.daily_pnl),
                ("weekly_pnl", self.portfolio_state.weekly_pnl),
            ]:
                self._db.execute("""
                    INSERT OR REPLACE INTO portfolio_state (key, value, updated_at)
                    VALUES (?, ?, ?)
                """, (key, str(value), datetime.utcnow().isoformat()))
            
            # Save open positions
            for pick_id, pos_data in self.portfolio_state.open_positions.items():
                self._db.execute("""
                    INSERT OR REPLACE INTO open_positions (pick_id, data, updated_at)
                    VALUES (?, ?, ?)
                """, (pick_id, json.dumps(pos_data), datetime.utcnow().isoformat()))
            
            # Remove closed positions
            open_ids = list(self.portfolio_state.open_positions.keys())
            if open_ids:
                placeholders = ",".join("?" * len(open_ids))
                self._db.execute(f"""
                    DELETE FROM open_positions WHERE pick_id NOT IN ({placeholders})
                """, open_ids)
            
            self._db.commit()
        except Exception as e:
            print(f"Failed to save portfolio state: {e}")
    
    async def _update_portfolio_pnl(self, pnl: float, units: float) -> None:
        """Update portfolio P&L from pick result."""
        self.portfolio_state.daily_pnl += pnl
        self.portfolio_state.weekly_pnl += pnl
        self.portfolio_state.total_bankroll += pnl
        
        # Update peak and drawdown
        if self.portfolio_state.total_bankroll > self.portfolio_state.peak_bankroll:
            self.portfolio_state.peak_bankroll = self.portfolio_state.total_bankroll
        
        if self.portfolio_state.peak_bankroll > 0:
            self.portfolio_state.current_drawdown = (
                self.portfolio_state.peak_bankroll - self.portfolio_state.total_bankroll
            ) / self.portfolio_state.peak_bankroll
        
        # Update max drawdown
        self.portfolio_state.max_drawdown = max(
            self.portfolio_state.max_drawdown,
            self.portfolio_state.current_drawdown
        )
        
        await self._save_portfolio_state()
    
    # ============================================================
    # Risk Checks
    # ============================================================
    
    async def _check_risk_limits(self) -> None:
        """Check all risk limits and alert if breached."""
        state = self.portfolio_state
        limits = self.risk_limits
        bankroll = state.total_bankroll
        
        if bankroll <= 0:
            return
        
        # Daily loss limit
        daily_loss_pct = -state.daily_pnl / bankroll if state.daily_pnl < 0 else 0
        if daily_loss_pct >= limits.max_daily_loss_pct:
            await send_portfolio_alert(
                "DAILY LOSS LIMIT BREACHED",
                f"Daily loss {daily_loss_pct:.1%} exceeds limit {limits.max_daily_loss_pct:.1%}",
                portfolio_value=bankroll,
                daily_pnl=state.daily_pnl,
                drawdown=state.current_drawdown,
                priority=4
            )
        
        # Weekly loss limit
        weekly_loss_pct = -state.weekly_pnl / bankroll if state.weekly_pnl < 0 else 0
        if weekly_loss_pct >= limits.max_weekly_loss_pct:
            await send_portfolio_alert(
                "WEEKLY LOSS LIMIT BREACHED",
                f"Weekly loss {weekly_loss_pct:.1%} exceeds limit {limits.max_weekly_loss_pct:.1%}",
                portfolio_value=bankroll,
                daily_pnl=state.weekly_pnl,
                drawdown=state.current_drawdown,
                priority=4
            )
        
        # Drawdown limit
        if state.current_drawdown >= limits.max_drawdown_pct:
            await send_portfolio_alert(
                "MAX DRAWDOWN BREACHED",
                f"Drawdown {state.current_drawdown:.1%} exceeds limit {limits.max_drawdown_pct:.1%}",
                portfolio_value=bankroll,
                daily_pnl=state.daily_pnl,
                drawdown=state.current_drawdown,
                priority=4
            )
    
    async def _check_drawdown_circuit_breaker(self) -> None:
        """Check and enforce drawdown circuit breaker."""
        state = self.portfolio_state
        limits = self.risk_limits
        
        if state.current_drawdown >= limits.max_drawdown_pct:
            # Circuit breaker triggered - pause all betting
            send_agent_alert(
                self.config.name, "alert",
                f"CIRCUIT BREAKER TRIGGERED: Drawdown {state.current_drawdown:.1%} >= {limits.max_drawdown_pct:.1%}",
                priority=4,
                details={
                    "drawdown": f"{state.current_drawdown:.2%}",
                    "limit": f"{limits.max_drawdown_pct:.2%}",
                    "bankroll": f"{state.total_bankroll:.2f}",
                    "peak": f"{state.peak_bankroll:.2f}",
                }
            )
    
    async def _update_correlations(self) -> None:
        """Update correlation matrix (placeholder for future enhancement)."""
        # In future: compute real correlations from historical joint outcomes
        pass
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_portfolio_status(self) -> Dict[str, Any]:
        """Get current portfolio status."""
        return {
            "total_bankroll": self.portfolio_state.total_bankroll,
            "current_exposure": self.portfolio_state.current_exposure,
            "daily_pnl": self.portfolio_state.daily_pnl,
            "weekly_pnl": self.portfolio_state.weekly_pnl,
            "max_drawdown": self.portfolio_state.max_drawdown,
            "current_drawdown": self.portfolio_state.current_drawdown,
            "peak_bankroll": self.portfolio_state.peak_bankroll,
            "open_positions_count": len(self.portfolio_state.open_positions),
            "risk_limits": {
                "max_bankroll_pct_per_bet": self.risk_limits.max_bankroll_pct_per_bet,
                "max_drawdown_pct": self.risk_limits.max_drawdown_pct,
                "max_daily_loss_pct": self.risk_limits.max_daily_loss_pct,
                "kelly_fraction": self.risk_limits.kelly_fraction,
            },
            "last_updated": self.portfolio_state.last_updated.isoformat(),
        }
    
    def _dict_to_pick(self, data: Dict) -> 'Pick':
        """Convert dict to Pick object."""
        from ..domain.models import Pick, Market, MarketType, BetType
        
        market_data = data.get("market", {})
        market = Market(
            key=market_data.get("key", ""),
            type=MarketType(market_data.get("type", "spreads")),
            sport=market_data.get("sport", ""),
            line=market_data.get("line"),
        )
        
        return Pick(
            event_id=data.get("event_id", ""),
            sport=data.get("sport", ""),
            market=market,
            side=data.get("side", ""),
            line=data.get("line", 0),
            price=data.get("price", -110),
            book=data.get("book", ""),
            edge=data.get("edge", 0),
            confidence=data.get("confidence", 0.55),
            kelly_units=data.get("kelly_units", 1.0),
            bet_type=BetType(data.get("bet_type", "spread")),
            metadata=data.get("metadata", {}),
        )
    
    def _pick_to_dict(self, pick: 'Pick') -> Dict:
        """Convert Pick to dict."""
        return {
            "event_id": pick.event_id,
            "sport": pick.sport,
            "market": {
                "key": pick.market.key,
                "type": pick.market.type.value,
                "sport": pick.market.sport,
                "line": pick.market.line,
            },
            "side": pick.side,
            "line": pick.line,
            "price": pick.price,
            "book": pick.book,
            "edge": pick.edge,
            "confidence": pick.confidence,
            "kelly_units": pick.kelly_units,
            "bet_type": pick.bet_type.value,
            "metadata": pick.metadata,
        }


# Convenience function for quick creation
async def create_portfolio_manager(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    risk_limits: Dict = None
) -> PortfolioManagerAgent:
    """Create and start a Portfolio Manager agent."""
    if config is None:
        config = AgentConfig(
            name="PortfolioManager",
            interval_seconds=300,  # Check every 5 minutes
            config={"risk_limits": risk_limits or {}}
        )
    
    agent = PortfolioManagerAgent(config, event_bus)
    await agent.start()
    return agent