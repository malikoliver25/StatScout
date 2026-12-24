"""
KellySizingAgent - Optimal position sizing using Kelly criterion with correlation adjustments.

Replaces static Kelly fractions with dynamic, regime-aware sizing.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import defaultdict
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
    Kelly Sizing Agent - Computes optimal stakes using Kelly criterion.
    
    Features:
    - Regime-adjusted Kelly fractions
    - Correlation-aware sizing via prop_correlation signal
    - Portfolio-level exposure limits
    - Prop-specific conservative sizing
    - Dynamic regime multipliers
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = {}
        self._portfolio_state = {}
        self._regime = "normal"
        self._correlation_groups = {}  # event_id -> group of correlated picks
        self._signal_multipliers: Dict[str, float] = defaultdict(lambda: 1.0)  # CLV-based signal multipliers
        
    async def _on_start(self) -> None:
        """Initialize Kelly agent."""
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("kelly.signal_multiplier", self._on_signal_multiplier)
        self.event_bus.subscribe("kelly.category_multipliers", self._on_category_multipliers)
        self.event_bus.subscribe("kelly.category_multiplier_updated", self._on_category_multiplier_updated)
        self.event_bus.subscribe("kelly.calibration_penalty_result", self._on_calibration_penalty)
        print("[KellySizing] Agent started")
    
    async def _on_category_multipliers(self, event: Event) -> None:
        """Handle batch category multipliers update."""
        data = event.data
        multipliers = data.get("multipliers", {})
        source = data.get("source")
        
        for category, multiplier in multipliers.items():
            self._signal_multipliers[category] = multiplier
            print(f"[KellySizing] Updated category {category} multiplier to {multiplier:.3f} (source: {source})")
    
    async def _on_category_multiplier_updated(self, event: Event) -> None:
        """Handle single category multiplier update."""
        data = event.data
        category = data.get("category")
        multiplier = data.get("multiplier")
        source = data.get("source")
        
        if category and multiplier:
            self._signal_multipliers[category] = multiplier
            print(f"[KellySizing] Updated category {category} multiplier to {multiplier:.3f} (source: {source})")
    
    async def _on_calibration_penalty(self, event: Event) -> None:
        """Handle calibration penalty for a model."""
        data = event.data
        model_name = data.get("model_name")
        penalty = data.get("penalty", 1.0)
        ece = data.get("ece", 0.0)
        
        if model_name:
            # Store penalty for this model
            self._signal_multipliers[f"cal_penalty:{model_name}"] = penalty
            print(f"[KellySizing] Updated calibration penalty for {model_name} to {penalty:.3f} (ECE: {ece:.4f})")
    
    async def _on_signal_multiplier(self, event: Event) -> None:
        """Handle CLV-based Kelly weight multiplier update."""
        data = event.data
        signal_name = data.get("signal_name")
        multiplier = data.get("multiplier")
        source = data.get("source")
        
        if signal_name and multiplier:
            # Store the multiplier for this signal
            self._signal_multipliers[signal_name] = multiplier
            print(f"[KellySizing] Updated {signal_name} multiplier to {multiplier:.3f} (source: {source})")
    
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
            
            # Correlation adjustment using prop_correlation signal
            corr_adj = 1.0
            if event_id in correlation_groups:
                group = correlation_groups[event_id]
                if len(group) > 1:
                    # Use actual correlation data from prop_correlation signal
                    corr_adj = self._get_correlation_adjustment(group, event_id)
                    if corr_adj == 1.0:
                        # Fallback to naive adjustment if no correlation data
                        corr_adj = 1.0 / math.sqrt(len(group))
            
            # Prop adjustment: lower Kelly for props
            is_prop = market.startswith("player_")
            if is_prop:
                prop_kelly_mult = self._cfg.get("props_kelly_fraction", 0.125) / base_kelly
                stake_fraction *= prop_kelly_mult
            
            # Apply CLV-based signal multipliers from category scores
            category_scores = pick.get("category_scores", {})
            if isinstance(category_scores, str):
                import json
                try:
                    category_scores = json.loads(category_scores)
                except json.JSONDecodeError:
                    category_scores = {}
            
            # Average the category multipliers for this pick
            signal_multipliers = []
            for category, score in category_scores.items():
                if category in self._signal_multipliers:
                    # Weight the multiplier by the category score
                    mult = self._signal_multipliers[category]
                    # Only apply if score is meaningful (>0.55 or <0.45)
                    if score > 0.55 or score < 0.45:
                        signal_multipliers.append(mult)
            
            if signal_multipliers:
                avg_multiplier = sum(signal_multipliers) / len(signal_multipliers)
                stake_fraction *= avg_multiplier
            
            # Apply calibration penalty if available for this model
            model_name = pick.get("model_name", "")
            if model_name:
                cal_penalty_key = f"cal_penalty:{model_name}"
                if cal_penalty_key in self._signal_multipliers:
                    cal_penalty = self._signal_multipliers[cal_penalty_key]
                    stake_fraction *= cal_penalty
                    print(f"[KellySizing] Applied calibration penalty {cal_penalty:.3f} for model {model_name}")
            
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
    
    def _get_correlation_adjustment(self, group: List[Dict], event_id: str) -> float:
        """Get correlation adjustment using prop_correlation signal.
        
        Returns adjustment multiplier (<1 for positive correlation, >1 for negative).
        Falls back to 1.0 if no correlation data available.
        """
        try:
            from statscout.signals.registry import SIGNAL_REGISTRY
            prop_signal = SIGNAL_REGISTRY.get("prop_correlation")
            if not prop_signal:
                return 1.0
            
            # Extract markets from the group
            markets = [pick.get("market", "") for pick in group]
            sport = group[0].get("sport", "") if group else ""
            
            if not markets or not sport:
                return 1.0
            
            # Get all pairwise correlations
            correlations = prop_signal.get_all_correlations(sport, markets)
            if not correlations:
                return 1.0
            
            # Average correlation across all pairs
            avg_corr = sum(correlations.values()) / len(correlations)
            
            if avg_corr > 0:
                # Positive correlation: reduce stake
                # More correlation = more reduction
                n = len(group)
                corr_adj = 1.0 - 0.5 * avg_corr * (n - 1) / n
            elif avg_corr < 0:
                # Negative correlation: slight increase (diversification benefit)
                corr_adj = 1.0 + 0.2 * abs(avg_corr)
            else:
                return 1.0
            
            # Clamp to reasonable range
            return max(0.25, min(1.0, corr_adj))
            
        except Exception:
            return 1.0
    
    def _group_correlated(self, picks: List[Dict]) -> Dict[str, List[Dict]]:
        """Group picks by event_id for correlation adjustment."""
        groups = {}
        for pick in picks:
            event_id = pick.get("event_id", "")
            if event_id:
                groups.setdefault(event_id, []).append(pick)
        return groups
    
    def _get_regime_multiplier(self) -> float:
        """Get Kelly multiplier based on current regime.
        
        Supports both legacy regime names and HMM regime names.
        Priority: HMM regime (if high confidence) > legacy regime.
        """
        regime_multipliers = {
            "normal": 1.0,
            "high_vol": 0.5,
            "low_vol": 1.2,
            "trending": 1.1,
            "mean_reverting": 0.9,
            "crisis": 0.3,
        }
        
        # Try HMM regime first if available with high confidence
        hmm_regime = getattr(self, '_hmm_regime', None)
        hmm_conf = getattr(self, '_hmm_confidence', 0.0)
        
        if hmm_conf > 0.6:
            regime_multipliers = {
                "normal": 1.0,
                "high_vol": 0.6,
                "low_vol": 1.3,
                "trending": 1.15,
                "mean_reverting": 0.85,
                "crisis": 0.2,
            }
            return regime_multipliers.get(hmm_regime, 1.0)
        
        return regime_multipliers.get(self._regime, 1.0)
    
    def _apply_exposure_limit(self, stakes: List[PickStake]) -> List[PickStake]:
        """Apply total exposure limit across all stakes."""
        max_exposure = self._cfg.get("max_total_exposure", 0.5)  # 50% of bankroll max
        bankroll = self._portfolio_state.get("bankroll_units", 100.0)
        total = sum(s.stake_units for s in stakes)
        limit = bankroll * max_exposure
        
        if total <= limit:
            return stakes
        
        # Scale down proportionally
        scale = limit / total
        for s in stakes:
            s.stake_units *= scale
        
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
        self._hmm_regime = event.data.get("hmm_regime", "normal")
        self._hmm_confidence = event.data.get("hmm_confidence", 0.0)
        print(f"[KellySizing] Regime changed to: {self._regime}")
    
    async def _on_stop(self) -> None:
        pass
    
    async def _run_once(self) -> None:
        """Periodic Kelly agent maintenance."""
        pass
    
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
            "stake_units": stake.stake_units,
            "correlation_adjustment": stake.correlation_adjustment,
            "confidence": stake.confidence,
        }


async def create_kelly_sizing_agent(config: AgentConfig = None, event_bus: EventBus = None) -> KellySizingAgent:
    """Factory function to create and start KellySizingAgent."""
    if config is None:
        config = AgentConfig(name="kelly_sizing")
    agent = KellySizingAgent(config, event_bus)
    await agent.start()
    return agent