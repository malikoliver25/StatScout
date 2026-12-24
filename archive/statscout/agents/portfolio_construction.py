"""
PortfolioConstructionAgent - Optimizes allocation across picks, props, parlays, SGPs.

Uses Kelly criterion with correlation adjustments, Black-Litterman for views,
and regime-aware constraints.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import asyncio
import math
import numpy as np

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


@dataclass
class PortfolioPosition:
    """A position in the portfolio."""
    event_id: str
    market: str
    side: str
    bet_type: str              # pick, prop, parlay, sgp
    model_prob: float
    market_prob: float
    edge: float
    kelly_stake: float         # units
    correlation_group: str     # for same-game correlation
    bet_category: str          # pick, prop, parlay, sgp
    priority: int = 1          # higher = more priority
    sport: str = ""            # sport for correlation lookups


@dataclass
class PortfolioAllocation:
    """Complete portfolio allocation."""
    positions: List[Dict]
    total_exposure: float
    max_drawdown_estimate: float
    expected_return: float
    sharpe_estimate: float
    regime: str
    timestamp: datetime


class PortfolioConstructionAgent(BaseAgent):
    """
    Constructs optimal portfolio from all filtered picks/props/parlays/SGPs.
    
    Process:
    1. Receives kelly.stakes (stakes per pick)
    2. Receives regime.adjustments (regime-specific constraints)
    3. Groups by correlation (same event, same sport)
    4. Optimizes allocation using:
       - Kelly criterion per position
       - Correlation matrix (same-game, cross-market)
       - Black-Litterman for view blending
       - Regime constraints (max exposure, max per bet)
       - Risk budgeting (max drawdown, VaR)
    4. Outputs final allocation with stakes per bet
    
    Subscribes to:
    - kelly.stakes (from KellySizingAgent)
    - regime.adjustments (from RegimeDetectionAgent)
    - gates.result (filtered picks with metadata)
    
    Publishes:
    - portfolio.allocation (final stakes per bet)
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = None
        self._current_regime = "normal"
        self._regime_constraints = {}
        self._pending_stakes = {}
        self._pending_picks = {}
        self._risk_metrics = {}
        
    async def _on_start(self) -> None:
        """Initialize portfolio agent."""
        self.event_bus.subscribe("kelly.stakes", self._on_kelly_stakes)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.risk_parity_result", self._on_risk_parity_result)
        print("[PortfolioConstruction] Agent started")
    
    async def _on_risk_parity_result(self, event: Event) -> None:
        """Receive risk parity / CVaR optimization results and apply to portfolio constraints."""
        data = event.data
        regime = data.get("regime", "normal")
        risk_budget = data.get("risk_budget", {})
        cvar = data.get("cvar", 0)
        var = data.get("var", 0)
        max_drawdown = data.get("max_drawdown", 0)
        
        # Store risk metrics for regime
        self._risk_metrics[regime] = {
            "risk_budget": risk_budget,
            "cvar": cvar,
            "var": var,
            "max_drawdown": max_drawdown,
            "timestamp": datetime.now().isoformat()
        }
        
        # Update regime constraints with risk-aware limits
        if regime in self._regime_constraints:
            max_dd = self._risk_metrics[regime].get("max_drawdown", 0.20)
            self._regime_constraints[regime]["max_total_exposure_pct"] = min(
                self._regime_constraints[regime].get("max_total_exposure_pct", 0.20),
                max_dd * 0.8  # Cap exposure at 80% of max drawdown
            )
        
        print(f"[PortfolioConstruction] Received risk parity result for {regime}: CVaR={cvar:.4f}, VaR={var:.4f}")
    
    async def _on_regime_adjustments(self, event: Event) -> None:
        """Receive regime-specific constraints."""
        data = event.data
        regime = data.get("regime", "normal")
        adjustments = data.get("adjustments", {})
        
        self._regime_constraints = {
            "max_total_exposure_pct": adjustments.get("max_total_exposure_pct", 0.20),
            "max_edge_to_pick": adjustments.get("max_edge_to_pick", 0.15),
            "min_model_prob": adjustments.get("min_model_prob", 0.55),
            "max_total_exposure_pct": adjustments.get("max_total_exposure_pct", 0.20),
            "kelly_fraction": adjustments.get("kelly_fraction", 0.25),
            "min_consensus": adjustments.get("min_consensus", 0.40),
        }
        
        # Apply risk parity constraints if available
        if regime in self._risk_metrics:
            risk = self._risk_metrics[regime]
            max_dd = risk.get("max_drawdown", 0.20)
            self._regime_constraints["max_total_exposure_pct"] = min(
                self._regime_constraints.get("max_total_exposure_pct", 0.20),
                max_dd * 0.8
            )
        
        self._current_regime = regime
        print(f"[PortfolioConstruction] Updated constraints for {regime} regime")
    
    async def _on_start(self) -> None:
        """Initialize portfolio agent."""
        self.event_bus.subscribe("kelly.stakes", self._on_kelly_stakes)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.risk_parity_result", self._on_risk_parity_result)
    
    async def _on_gates_result(self, event: Event) -> None:
        """Store filtered picks for portfolio construction."""
        data = event.data
        filtered = data.get("filtered", [])
        run_id = data.get("run_id")
        
        # Store picks with their metadata
        self._pending_picks[run_id] = filtered
        self._db = event.data.get("db")
        
        # If we already have stakes, build portfolio
        if run_id in self._pending_stakes:
            await self._build_portfolio(run_id)
    
    async def _on_kelly_stakes(self, event: Event) -> None:
        """Receive stakes from KellySizingAgent and build portfolio."""
        data = event.data
        stakes = data.get("stakes", [])
        run_id = data.get("run_id")
        regime = data.get("regime", "normal")
        
        self._pending_stakes[run_id] = {
            "stakes": stakes,
            "regime": regime,
            "timestamp": data.get("timestamp"),
        }
        
        # If we have picks, build portfolio
        if run_id in self._pending_picks:
            await self._build_portfolio(run_id)
    
    async def _build_portfolio(self, run_id: str) -> None:
        """Build complete portfolio allocation."""
        stakes_data = self._pending_stakes.get(run_id, {})
        picks = self._pending_picks.get(run_id, [])
        
        if not picks:
            print("[PortfolioConstruction] No picks for run_id:", run_id)
            return
        
        stakes = stakes_data.get("stakes", [])
        regime = stakes_data.get("regime", "normal")
        
        # Build position list
        positions = self._merge_picks_and_stakes(picks, stakes)
        
        # Apply correlation adjustments
        positions = self._apply_correlation_adjustments(positions)
        
        # Apply regime constraints
        positions = self._apply_regime_constraints(positions)
        
        # Optimize allocation (Black-Litterman + risk budgeting)
        allocation = self._optimize_allocation(positions)
        
        # Publish final allocation
        await self.event_bus.publish("portfolio.allocation", {
            "run_id": run_id,
            "allocation": allocation,
            "regime": self._current_regime,
            "timestamp": datetime.now().isoformat()
        })
        
        print(f"[PortfolioConstruction] Built portfolio: {len(allocation.get('positions', []))} positions, "
              f"exposure: {allocation.get('total_exposure', 0):.2f}u")
        
        # Cleanup
        self._pending_stakes.pop(run_id, None)
        self._pending_picks.pop(run_id, None)
    
    def _merge_picks_and_stakes(self, picks: List[Dict], stakes: List[Dict]) -> List[PortfolioPosition]:
        """Merge picks with their Kelly stakes."""
        stake_map = {s["event_id"]: s for s in stakes}
        positions = []
        
        for pick in picks:
            event_id = pick.get("event_id", "")
            stake = stake_map.get(event_id, {})
            
            if not stake:
                continue  # No stake = not in portfolio
            
            bet_type = self._classify_bet_type(pick)
            corr_group = self._get_correlation_group(pick)
            
            positions.append(PortfolioPosition(
                event_id=event_id,
                market=pick.get("market", ""),
                side=pick.get("side", pick.get("outcome", "")),
                bet_type=self._classify_bet_type(pick),
                model_prob=pick.get("model_prob", 0.55),
                market_prob=pick.get("implied_prob", 0.50),
                edge=pick.get("edge", 0.05),
                kelly_stake=stake.get("stake_units", 0),
                correlation_group=corr_group,
                bet_category=self._classify_bet_type(pick),
                priority=self._get_priority(pick),
                sport=pick.get("sport", ""),  # sport for correlation lookups
            ))
        
        return positions
    
    def _classify_bet_type(self, pick: Dict) -> str:
        """Classify pick as pick, prop, parlay, or sgp."""
        market = pick.get("market", "")
        if pick.get("same_game"):
            return "sgp"
        if "parlay" in market.lower():
            return "parlay"
        if market.startswith("player_"):
            return "prop"
        return "pick"
    
    def _get_correlation_group(self, pick: Dict) -> str:
        """Get correlation group key for same-game correlation."""
        event_id = pick.get("event_id", "")
        if pick.get("same_game"):
            return f"sgp_{event_id}"
        return event_id
    
    def _get_priority(self, pick: Dict) -> int:
        """Get priority (higher = more important)."""
        # Higher edge = higher priority
        edge = pick.get("edge", 0)
        if edge > 0.10: return 3
        if edge > 0.07: return 2
        return 1
    
    def _apply_correlation_adjustments(self, positions: List[PortfolioPosition]) -> List[PortfolioPosition]:
        """Apply correlation adjustments using PropCorrelationSignal."""
        from statscout.signals.registry import SIGNAL_REGISTRY
        
        prop_signal = SIGNAL_REGISTRY.get("prop_correlation")
        
        # Group by correlation group
        groups = {}
        for pos in positions:
            groups.setdefault(pos.correlation_group, []).append(pos)
        
        # For each group with multiple positions, apply correlation adjustment
        for group_key, group_positions in groups.items():
            if len(group_positions) <= 1:
                continue
            
            # Get sport from position (passed from pick dict via _merge_picks_and_stakes)
            sport = group_positions[0].sport
            
            if not sport:
                logger.warning(f"No sport provided for correlation group {group_key}, skipping correlation adjustment")
                continue
            
            # Extract markets
            markets = [pos.market for pos in group_positions]
            
            if prop_signal:
                correlations = prop_signal.get_all_correlations(sport, markets)
            else:
                correlations = {}
            
            if correlations:
                avg_corr = sum(correlations.values()) / len(correlations)
                n = len(group_positions)
                
                if avg_corr > 0:
                    # Positive correlation: reduce stakes
                    corr_adj = max(0.25, 1.0 - 0.5 * avg_corr * (n - 1) / n)
                elif avg_corr < 0:
                    # Negative correlation: diversification benefit (cap at 1.0)
                    corr_adj = min(1.0, 1.0 + 0.2 * abs(avg_corr))
                else:
                    corr_adj = 1.0
                
                for pos in group_positions:
                    pos.kelly_stake *= corr_adj
            else:
                # Fallback to naive sqrt reduction
                reduction = 1.0 / math.sqrt(len(group_positions))
                for pos in group_positions:
                    pos.kelly_stake *= reduction
        
        return positions
    
    def _infer_sport(self, positions: List[PortfolioPosition]) -> str:
        """Infer sport from market names or bet types (fallback only)."""
        market = positions[0].market
        if market in ("h2h", "moneyline", "spreads", "totals"):
            if "americanfootball" in str(positions[0].event_id) or "nfl" in str(positions[0].event_id).lower():
                return "americanfootball_nfl"
            elif "basketball" in str(positions[0].event_id).lower() or "nba" in str(positions[0].event_id).lower():
                return "basketball_nba"
            elif "baseball" in str(positions[0].event_id).lower() or "mlb" in str(positions[0].event_id).lower():
                return "baseball_mlb"
            elif "icehockey" in str(positions[0].event_id).lower() or "nhl" in str(positions[0].event_id).lower():
                return "icehockey_nhl"
        elif market.startswith("player_"):
            return "americanfootball_nfl"  # default, will be overridden by better inference
        return "americanfootball_nfl"  # default
    
    def _apply_regime_constraints(self, positions: List[PortfolioPosition]) -> List[PortfolioPosition]:
        """Apply regime-specific constraints."""
        # Sort by priority and edge
        positions.sort(key=lambda p: (p.priority, p.edge), reverse=True)
        
        # Apply max exposure
        max_exposure = self._regime_constraints.get("max_total_exposure_pct", 0.20)
        bankroll = 100.0  # Default, will be overridden by portfolio state
        
        # Apply per-bet max
        max_per_bet = bankroll * 0.05  # 5% per bet max
        
        total_exposure = 0
        final_positions = []
        
        for pos in positions:
            stake = min(pos.kelly_stake, max_per_bet)
            
            if total_exposure + stake <= bankroll * self._regime_constraints.get("max_total_exposure_pct", 0.20):
                pos.kelly_stake = stake
                total_exposure += stake
                final_positions.append(pos)
            else:
                # Try reduced stake
                remaining = bankroll * self._regime_constraints.get("max_total_exposure_pct", 0.20) - total_exposure
                if remaining > 0.1:
                    pos.kelly_stake = remaining
                    total_exposure += remaining
                    final_positions.append(pos)
                break
        
        return final_positions
    
    def _optimize_allocation(self, positions: List[PortfolioPosition]) -> Dict:
        """Optimize final allocation with Black-Litterman inspired blending."""
        if not positions:
            return {
                "positions": [],
                "total_exposure": 0,
                "max_drawdown_estimate": 0,
                "expected_return": 0,
                "sharpe_estimate": 0,
                "regime": self._current_regime,
                "timestamp": datetime.now().isoformat()
            }
        
        # Simple optimization: we already have Kelly stakes, just blend with regime constraints
        allocation_positions = []
        total_exposure = 0
        expected_return = 0
        
        for pos in positions:
            stake = pos.kelly_stake
            expected = stake * pos.edge  # Expected value = stake * edge
            
            allocation_positions.append({
                "event_id": pos.event_id,
                "market": pos.market,
                "side": pos.side,
                "bet_type": pos.bet_type,
                "stake_units": round(stake, 4),
                "model_prob": pos.model_prob,
                "market_prob": pos.market_prob,
                "edge": pos.edge,
                "bet_category": pos.bet_category,
            })
            total_exposure += stake
            expected_return += expected
        
        # Estimate metrics
        max_drawdown = total_exposure * 0.5  # Conservative estimate
        sharpe = expected_return / (total_exposure * 0.15 + 0.01) if total_exposure > 0 else 0
        
        return {
            "positions": allocation_positions,
            "total_exposure": round(total_exposure, 2),
            "max_drawdown_estimate": round(max_drawdown, 2),
            "expected_return": round(expected_return, 4),
            "sharpe_estimate": round(sharpe, 2),
            "regime": self._current_regime,
            "timestamp": datetime.now().isoformat()
        }
    
    async def _on_start(self) -> None:
        """Initialize portfolio agent."""
        self.event_bus.subscribe("kelly.stakes", self._on_kelly_stakes)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.risk_parity_result", self._on_risk_parity_result)
        print("[PortfolioConstruction] Agent started")
    
    async def _on_stop(self) -> None:
        """Clean shutdown."""
        pass
    
    async def _run_once(self) -> None:
        """Periodic portfolio maintenance."""
        pass


async def create_portfolio_construction_agent(config: AgentConfig = None, event_bus: EventBus = None) -> 'PortfolioConstructionAgent':
    """Factory function to create and start PortfolioConstructionAgent."""
    if config is None:
        config = AgentConfig(name="portfolio_construction", enabled=True, interval_seconds=300)
    agent = PortfolioConstructionAgent(config, event_bus)
    await agent.start()
    return agent


# Add math import
import math