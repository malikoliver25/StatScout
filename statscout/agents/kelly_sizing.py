"""
KellySizingAgent - Optimal position sizing using Kelly criterion with correlation adjustments.

Replaces static Kelly fractions with dynamic, regime-aware sizing.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
import asyncio
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


@dataclass
class PickStake:
    """Stake calculation for a single pick."""
    event_id: str
    market: str
    side: str
    model_prob: float
    market_prob: float          # implied from odds
    edge: float                 # model_prob - market_prob
    kelly_fraction: float       # regime-adjusted
    raw_kelly: float            # unadjusted Kelly %
    stake_units: float          # final stake in bankroll units
    correlation_adjustment: float = 1.0  # multiplier for correlated bets
    confidence: float = 1.0


class KellySizingAgent(BaseAgent):
    """
    Calculates optimal Kelly stakes for all filtered picks.
    
    Features:
    - Dynamic Kelly fraction based on regime
    - Correlation adjustment for same-game parlays/SGPs
    - Bankroll-aware sizing (respects total exposure limits)
    - Sub-Kelly for high-variance props
    - Edge-aware: higher edge = larger Kelly fraction (up to max)
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = None
        self._portfolio_state = {}
        self._regime = "normal"
        self._correlation_groups = {}  # event_id -> group of correlated picks
        
    async def _on_start(self) -> None:
        """Initialize Kelly agent."""
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        print("[KellySizing] Agent started")
    
    async def _on_gates_result(self, event: Event) -> None:
        """Calculate stakes for filtered picks."""
        data = event.data
        filtered = data.get("filtered", [])
        run_id = data.get("run_id")
        self._db = data.get("db")
        self._cfg = data.get("config", {})
        
        if not filtered:
            await self.event_bus.publish("kelly.stakes", {
                "run_id": run_id,
                "stakes": [],
                "total_exposure": 0.0,
                "timestamp": datetime.now().isoformat()
            })
            return
        
        stakes = self._calculate_stakes(filtered)
        
        # Apply bankroll exposure limit
        stakes = self._apply_exposure_limit(stakes)
        
        await self.event_bus.publish("kelly.stakes", {
            "run_id": run_id,
            "stakes": [self._stake_to_dict(s) for s in stakes],
            "total_exposure": sum(s.stake_units for s in stakes),
            "regime": self._regime,
            "timestamp": datetime.now().isoformat()
        })
        
        print(f"[KellySizing] Calculated {len(stakes)} stakes, total exposure: {sum(s.stake_units for s in stakes):.2f}u")
    
    def _calculate_stakes(self, picks: List[Dict]) -> List[PickStake]:
        """Calculate Kelly stakes for each pick."""
        stakes = []
        bankroll = self._portfolio_state.get("bankroll_units", 100.0)
        
        # Group correlated picks (same event)
        correlation_groups = self._group_correlated(picks)
        
        for pick in picks:
            model_prob = pick.get("model_prob", 0.55)
            market_prob = pick.get("implied_prob", 0.50)
            edge = model_prob - market_prob
            price = pick.get("entry_price", -110)
            point = pick.get("entry_point")
            market = pick.get("market", "")
            event_id = pick.get("event_id", "")
            
            if edge <= 0:
                continue  # No edge, no stake
            
            # Base Kelly fraction from config
            base_kelly = self._cfg.get("kelly_fraction", 0.25)
            max_kelly = self._cfg.get("kelly_fraction_max", 0.50)
            
            # Regime adjustment
            regime_mult = self._get_regime_multiplier()
            
            # Edge scaling: higher edge -> higher Kelly fraction (capped at max)
            edge_scale = min(1.0, edge / 0.10)  # Full fraction at 10% edge
            kelly_frac = base_kelly * edge_scale * regime_mult
            kelly_frac = min(kelly_frac, max_kelly)
            
            # Raw Kelly: (bp - q) / b where b = decimal odds - 1
            decimal_odds = self._american_to_decimal(price)
            b = decimal_odds - 1.0
            raw_kelly = (model_prob * b - (1 - model_prob)) / b if b > 0 else 0
            raw_kelly = max(0, raw_kelly)
            
            # Apply Kelly fraction
            stake_fraction = raw_kelly * kelly_frac
            
            # Correlation adjustment
            corr_adj = 1.0
            if event_id in correlation_groups:
                group = correlation_groups[event_id]
                if len(group) > 1:
                    # Same-game correlation: reduce stake per pick
                    corr_adj = 1.0 / math.sqrt(len(group))
            
            # Prop adjustment: lower Kelly for props
            is_prop = market.startswith("player_")
            if is_prop:
                prop_kelly_mult = self._cfg.get("props_kelly_fraction", 0.125) / base_kelly
                stake_fraction *= prop_kelly_mult
            
            stake_units = bankroll * stake_fraction * corr_adj
            stake_units = max(0, stake_units)
            
            stakes.append(PickStake(
                event_id=event_id,
                market=market,
                side=pick.get("side", pick.get("outcome", "")),
                model_prob=model_prob,
                market_prob=market_prob,
                edge=edge,
                kelly_fraction=kelly_frac,
                raw_kelly=raw_kelly,
                stake_units=stake_units,
                correlation_adjustment=corr_adj,
            ))
        
        return stakes
    
    def _group_correlated(self, picks: List[Dict]) -> Dict[str, List[Dict]]:
        """Group picks by event_id for correlation adjustment."""
        groups = {}
        for pick in picks:
            event_id = pick.get("event_id", "")
            if event_id:
                groups.setdefault(event_id, []).append(pick)
        return groups
    
    def _get_regime_multiplier(self) -> float:
        """Get Kelly multiplier based on current regime."""
        regime_multipliers = {
            "normal": 1.0,
            "high_vol": 0.5,
            "low_vol": 1.2,
            "trending": 1.1,
            "mean_reverting": 0.9,
            "crisis": 0.3,
        }
        return regime_multipliers.get(self._regime, 1.0)
    
    def _apply_exposure_limit(self, stakes: List[PickStake]) -> List[PickStake]:
        """Apply total exposure limit across all stakes."""
        max_exposure_pct = self._cfg.get("max_total_exposure_pct", 0.20)  # 20% of bankroll max
        bankroll = self._portfolio_state.get("bankroll_units", 100.0)
        max_exposure = bankroll * max_exposure_pct
        
        total_exposure = sum(s.stake_units for s in stakes)
        
        if total_exposure <= max_exposure:
            return stakes
        
        # Scale down proportionally
        scale = max_exposure / total_exposure
        for s in stakes:
            s.stake_units *= scale
        
        print(f"[KellySizing] Exposure limit applied: scaled by {scale:.2f}")
        return stakes
    
    def _american_to_decimal(self, american: float) -> float:
        """Convert American odds to decimal odds."""
        if american > 0:
            return 1.0 + american / 100.0
        else:
            return 1.0 + 100.0 / abs(american)
    
    async def _on_portfolio_state(self, event: Event) -> None:
        """Update portfolio state (bankroll, current exposure)."""
        self._portfolio_state = event.data
    
    async def _on_regime_change(self, event: Event) -> None:
        """Update regime for Kelly adjustment."""
        self._regime = event.data.get("regime", "normal")
        print(f"[KellySizing] Regime changed to: {self._regime}")
    
    def _stake_to_dict(self, stake: PickStake) -> Dict:
        return {
            "event_id": stake.event_id,
            "market": stake.market,
            "side": stake.side,
            "model_prob": stake.model_prob,
            "market_prob": stake.market_prob,
            "edge": stake.edge,
            "kelly_fraction": stake.kelly_fraction,
            "raw_kelly": stake.raw_kelly,
            "stake_units": round(stake.stake_units, 4),
            "correlation_adjustment": stake.correlation_adjustment,
        }


async def create_kelly_sizing_agent(config: AgentConfig = None, event_bus: EventBus = None) -> KellySizingAgent:
    """Factory function to create and start KellySizingAgent."""
    if config is None:
        config = AgentConfig(name="kelly_sizing", enabled=True, interval_seconds=300)
    agent = KellySizingAgent(config, event_bus)
    await agent.start()
    return agent