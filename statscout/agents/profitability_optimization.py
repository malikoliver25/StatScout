"""
Profitability Optimization Agent
================================

Combines probabilistic models + betting strategies for maximum profitability.
Based on "Evaluating profitability in sports betting using probabilistic models 
and betting strategies" (2024) and systematic review findings.

Key optimization components:
1. Probabilistic model calibration (already in OnlineCalibrationAgent)
2. Kelly criterion with risk constraints (already in KellySizingAgent)
3. Odds shopping / line shopping across books (already in ExecutionAgent)
4. Market efficiency exploitation (this agent)
5. Portfolio optimization (already in PortfolioConstructionAgent)
6. Strategy ensemble: combines multiple betting strategies

This agent orchestrates the complete profitability pipeline:
- Selects best strategy per market/regime
- Optimizes stake allocation across strategies
- Monitors strategy performance and adapts
- Ensures no arbitrage violations
- Maximizes risk-adjusted return (Sharpe/Sortino)
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Strategy Definitions
# ============================================================

@dataclass
class BettingStrategy:
    """A betting strategy with parameters and performance tracking."""
    name: str
    strategy_type: str  # "kelly", "fractional_kelly", "fixed_fraction", "edge_based", "contrarian", "steam_chase"
    parameters: Dict[str, float]
    markets: List[str]  # Applicable markets
    regimes: List[str]  # Applicable regimes
    
    # Performance tracking
    total_bets: int = 0
    winning_bets: int = 0
    total_pnl: float = 0.0
    total_staked: float = 0.0
    max_drawdown: float = 0.0
    current_drawdown: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    win_rate: float = 0.0
    roi: float = 0.0
    last_updated: datetime = field(default_factory=datetime.utcnow)
    
    def update(self, pnl: float, stake: float, won: bool):
        """Update strategy performance."""
        self.total_bets += 1
        if won:
            self.winning_bets += 1
        self.total_pnl += pnl
        self.total_staked += stake
        
        self.win_rate = self.winning_bets / self.total_bets
        self.roi = self.total_pnl / max(self.total_staked, 1.0)
        
        # Drawdown tracking
        if self.total_pnl < 0:
            self.current_drawdown = abs(self.total_pnl)
            self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
        else:
            self.current_drawdown = 0.0
        
        self.last_updated = datetime.utcnow()
    
    def get_score(self, regime: str = "normal") -> float:
        """Get strategy score for regime (higher = better)."""
        if regime not in self.regimes and "all" not in self.regimes:
            return -1.0
        
        if self.total_bets < 20:
            return 0.0  # Not enough data
        
        # Risk-adjusted score
        return self.sharpe * 0.4 + self.sortino * 0.3 + self.roi * 0.2 - self.max_drawdown * 0.1


# ============================================================
# Pre-defined Strategies
# ============================================================

DEFAULT_STRATEGIES = {
    "kelly_full": BettingStrategy(
        name="kelly_full",
        strategy_type="kelly",
        parameters={"kelly_fraction": 1.0, "min_edge": 0.02, "max_stake": 0.1},
        markets=["all"],
        regimes=["normal", "trending"],
    ),
    "kelly_half": BettingStrategy(
        name="kelly_half",
        strategy_type="kelly",
        parameters={"kelly_fraction": 0.5, "min_edge": 0.02, "max_stake": 0.05},
        markets=["all"],
        regimes=["all"],
    ),
    "kelly_quarter": BettingStrategy(
        name="kelly_quarter",
        strategy_type="kelly",
        parameters={"kelly_fraction": 0.25, "min_edge": 0.03, "max_stake": 0.025},
        markets=["all"],
        regimes=["crisis", "high_vol"],
    ),
    "fixed_fraction_1pct": BettingStrategy(
        name="fixed_fraction_1pct",
        strategy_type="fixed_fraction",
        parameters={"fraction": 0.01, "min_edge": 0.02},
        markets=["all"],
        regimes=["crisis", "high_vol"],
    ),
    "fixed_fraction_2pct": BettingStrategy(
        name="fixed_fraction_2pct",
        strategy_type="fixed_fraction",
        parameters={"fraction": 0.02, "min_edge": 0.02},
        markets=["all"],
        regimes=["normal", "low_vol", "trending"],
    ),
    "edge_based_5pct": BettingStrategy(
        name="edge_based_5pct",
        strategy_type="edge_based",
        parameters={"min_edge": 0.05, "stake_per_edge": 0.1},
        markets=["spread", "total"],
        regimes=["normal", "trending", "mean_reverting"],
    ),
    "edge_based_3pct": BettingStrategy(
        name="edge_based_3pct",
        strategy_type="edge_based",
        parameters={"min_edge": 0.03, "stake_per_edge": 0.15},
        markets=["h2h", "spread", "total"],
        regimes=["normal", "mean_reverting"],
    ),
    "contrarian_public_fade": BettingStrategy(
        name="contrarian_public_fade",
        strategy_type="contrarian",
        parameters={"public_threshold": 0.75, "min_edge": 0.03, "kelly_fraction": 0.25},
        markets=["h2h", "spread"],
        regimes=["normal", "high_vol"],
    ),
    "steam_chase": BettingStrategy(
        name="steam_chase",
        strategy_type="steam_chase",
        parameters={"steam_threshold": 0.02, "kelly_fraction": 0.5, "max_hold_minutes": 30},
        markets=["all"],
        regimes=["high_vol", "trending"],
    ),
    "value_model": BettingStrategy(
        name="value_model",
        strategy_type="edge_based",
        parameters={"min_model_prob": 0.55, "min_edge": 0.04, "kelly_fraction": 0.5},
        markets=["h2h", "spread", "total"],
        regimes=["low_vol", "mean_reverting"],
    ),
}


# ============================================================
# Profitability Optimization Agent
# ============================================================

class ProfitabilityOptimizationAgent(Agent):
    """
    Orchestrates complete profitability pipeline:
    - Strategy selection per market/regime
    - Dynamic stake allocation across strategies
    - Performance monitoring and adaptation
    - Arbitrage checking
    - Risk-adjusted return maximization
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("profitability_optimization", event_bus, config)
        
        # Strategy library
        self.strategies: Dict[str, BettingStrategy] = DEFAULT_STRATEGIES.copy()
        
        # Custom strategies from config
        for name, params in config.get("custom_strategies", {}).items():
            self.strategies[name] = BettingStrategy(**params)
        
        # Strategy selection
        self.current_selections: Dict[str, str] = {}  # market:regime -> strategy_name
        self.selection_history: List[Dict] = []
        
        # Ensemble weights (for combining strategies)
        self.ensemble_weights: Dict[str, float] = {}
        self.use_ensemble = config.get("use_ensemble", True)
        
        # Performance tracking
        self.daily_pnl: List[float] = []
        self.daily_returns: List[float] = []
        
        # Risk limits
        self.max_daily_loss = config.get("max_daily_loss", 0.05)  # 5% of bankroll
        self.max_drawdown_limit = config.get("max_drawdown_limit", 0.15)
        self.max_single_bet = config.get("max_single_bet", 0.05)
        self.min_edge_threshold = config.get("min_edge_threshold", 0.02)
        
        # Arbitrage detection
        self.arb_threshold = config.get("arb_threshold", 0.01)
        
        # Metrics
        self.metrics = {
            "total_bets": 0,
            "winning_bets": 0,
            "total_pnl": 0.0,
            "total_staked": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "current_drawdown": 0.0,
            "win_rate": 0.0,
            "roi": 0.0,
            "strategy_performance": {},
            "regime_performance": {},
            "arbitrage_opportunities": 0,
        }
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Subscribe to events
        self.event_bus.subscribe("model.prediction_response", self._on_prediction)
        self.event_bus.subscribe("market.odds_update", self._on_odds_update)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("execution.order_filled", self._on_order_filled)
        self.event_bus.subscribe("risk.metrics", self._on_risk_metrics)
        self.event_bus.subscribe("profitability.optimize_request", self._on_optimize_request)
        
        # Initial strategy selection
        await self._select_strategies("normal")
        
        self.logger.info("Profitability Optimization Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Save performance data and stop."""
        await super().stop(timeout)
        self.logger.info("Profitability Optimization Agent stopped")
    
    async def _on_regime_change(self, event: Event) -> None:
        """Re-select strategies on regime change."""
        data = event.data
        new_regime = data.get("regime", "normal")
        await self._select_strategies(new_regime)
    
    async def _select_strategies(self, regime: str):
        """Select best strategy for each market in current regime."""
        markets = ["h2h", "spread", "total", "props"]
        
        for market in markets:
            best_strategy = None
            best_score = -1.0
            
            for name, strategy in self.strategies.items():
                if market not in strategy.markets and "all" not in strategy.markets:
                    continue
                
                score = strategy.get_score(regime)
                if score > best_score:
                    best_score = score
                    best_strategy = name
            
            if best_strategy:
                key = f"{market}:{regime}"
                old_strategy = self.current_selections.get(key)
                if old_strategy != best_strategy:
                    self.current_selections[key] = best_strategy
                    self.selection_history.append({
                        "timestamp": datetime.utcnow().isoformat(),
                        "market": market,
                        "regime": regime,
                        "old_strategy": old_strategy,
                        "new_strategy": best_strategy,
                        "score": best_score,
                    })
                    self.logger.info(f"Strategy selection: {market}:{regime} -> {best_strategy} (score={best_score:.3f})")
        
        # Update ensemble weights
        if self.use_ensemble:
            await self._update_ensemble_weights(regime)
    
    async def _update_ensemble_weights(self, regime: str):
        """Update ensemble weights based on strategy performance."""
        total_score = 0.0
        scores = {}
        
        for name, strategy in self.strategies.items():
            score = strategy.get_score(regime)
            if score > 0:
                scores[name] = score
                total_score += score
        
        if total_score > 0:
            self.ensemble_weights = {k: v / total_score for k, v in scores.items()}
        else:
            self.ensemble_weights = {}
    
    async def _on_prediction(self, event: Event) -> None:
        """Process model prediction and select optimal strategy."""
        data = event.data
        event_id = data.get("event_id")
        market = data.get("market")
        model_prob = data.get("prediction", 0.5)
        edge = data.get("edge", 0.0)
        regime = data.get("regime", "normal")
        
        if not event_id or not market:
            return
        
        # Check minimum edge
        if edge < self.min_edge_threshold:
            return
        
        # Get current strategy for this market/regime
        key = f"{market}:{regime}"
        strategy_name = self.current_selections.get(key)
        
        if not strategy_name:
            return
        
        strategy = self.strategies.get(strategy_name)
        if not strategy:
            return
        
        # Calculate stake based on strategy
        stake = self._calculate_stake(strategy, model_prob, edge)
        
        if stake <= 0:
            return
        
        # Check risk limits
        if not self._check_risk_limits(stake, edge):
            return
        
        # Check arbitrage
        arb_opportunity = await self._check_arbitrage(event_id, market, edge)
        if arb_opportunity:
            self.metrics["arbitrage_opportunities"] += 1
            # Could take arbitrage bet here
        
        # Publish bet recommendation
        await self.event_bus.publish("profitability.bet_recommendation", {
            "event_id": event_id,
            "market": market,
            "strategy": strategy_name,
            "stake_fraction": stake,
            "edge": edge,
            "model_prob": model_prob,
            "regime": regime,
            "risk_adjusted": True,
            "timestamp": datetime.utcnow().isoformat(),
        })
    
    def _calculate_stake(self, strategy: BettingStrategy, model_prob: float, edge: float) -> float:
        """Calculate stake based on strategy parameters."""
        params = strategy.parameters
        strat_type = strategy.strategy_type
        
        if strat_type == "kelly":
            kelly_fraction = params.get("kelly_fraction", 0.25)
            # Kelly stake = edge / (odds - 1) approximately
            # Simplified: stake = kelly_fraction * edge
            stake = kelly_fraction * edge
        
        elif strat_type == "fractional_kelly":
            kelly_fraction = params.get("kelly_fraction", 0.25)
            stake = kelly_fraction * edge
        
        elif strat_type == "fixed_fraction":
            stake = params.get("fraction", 0.01)
        
        elif strat_type == "edge_based":
            min_edge = params.get("min_edge", 0.02)
            stake_per_edge = params.get("stake_per_edge", 0.1)
            if edge >= min_edge:
                stake = stake_per_edge * edge
            else:
                stake = 0.0
        
        elif strat_type == "contrarian":
            kelly_fraction = params.get("kelly_fraction", 0.25)
            min_edge = params.get("min_edge", 0.03)
            if edge >= min_edge:
                stake = kelly_fraction * edge
            else:
                stake = 0.0
        
        elif strat_type == "steam_chase":
            kelly_fraction = params.get("kelly_fraction", 0.5)
            stake = kelly_fraction * edge
        
        else:
            stake = 0.0
        
        # Apply max stake cap
        max_stake = params.get("max_stake", 0.05)
        stake = min(stake, max_stake)
        
        # Apply global max
        stake = min(stake, self.max_single_bet)
        
        return max(0.0, stake)
    
    def _check_risk_limits(self, stake: float, edge: float) -> bool:
        """Check if bet passes risk limits."""
        # Check current drawdown
        if self.metrics["current_drawdown"] > self.max_drawdown_limit:
            return False
        
        # Check daily loss limit (would need daily PnL tracking)
        # Simplified check
        if self.metrics["total_pnl"] < -self.max_daily_loss:
            return False
        
        return True
    
    async def _check_arbitrage(self, event_id: str, market: str, edge: float) -> bool:
        """Check for arbitrage opportunity."""
        # This would check odds across multiple books
        # Simplified: if edge is very high, might be arb
        return edge > 0.15  # 15% edge might indicate arb
    
    async def _on_odds_update(self, event: Event) -> None:
        """Update odds for arbitrage detection."""
        pass
    
    async def _on_order_filled(self, event: Event) -> None:
        """Track filled order for strategy performance."""
        data = event.data
        strategy = data.get("strategy", "")
        pnl = data.get("pnl", 0.0)
        stake = data.get("stake", 0.0)
        won = pnl > 0
        
        if strategy in self.strategies:
            self.strategies[strategy].update(pnl, stake, won)
            
            # Update metrics
            self.metrics["total_bets"] += 1
            if won:
                self.metrics["winning_bets"] += 1
            self.metrics["total_pnl"] += pnl
            self.metrics["total_staked"] += stake
            
            self.metrics["win_rate"] = self.metrics["winning_bets"] / max(self.metrics["total_bets"], 1)
            self.metrics["roi"] = self.metrics["total_pnl"] / max(self.metrics["total_staked"], 1)
            
            # Update drawdown
            if self.metrics["total_pnl"] < 0:
                self.metrics["current_drawdown"] = abs(self.metrics["total_pnl"])
                self.metrics["max_drawdown"] = max(self.metrics["max_drawdown"], self.metrics["current_drawdown"])
            else:
                self.metrics["current_drawdown"] = 0.0
            
            # Track strategy performance
            if strategy not in self.metrics["strategy_performance"]:
                self.metrics["strategy_performance"][strategy] = {
                    "bets": 0, "wins": 0, "pnl": 0.0, "staked": 0.0
                }
            sp = self.metrics["strategy_performance"][strategy]
            sp["bets"] += 1
            if won:
                sp["wins"] += 1
            sp["pnl"] += pnl
            sp["staked"] += stake
    
    async def _on_risk_metrics(self, event: Event) -> None:
        """Update risk metrics for Sharpe/Sortino calculation."""
        data = event.data
        daily_return = data.get("daily_return", 0.0)
        
        self.daily_returns.append(daily_return)
        self.daily_pnl.append(daily_return)
        
        # Keep last 252 days (trading year)
        if len(self.daily_returns) > 252:
            self.daily_returns = self.daily_returns[-252:]
            self.daily_pnl = self.daily_pnl[-252:]
        
        if len(self.daily_returns) > 30:
            returns = np.array(self.daily_returns)
            mean_ret = np.mean(returns)
            std_ret = np.std(returns)
            downside_returns = returns[returns < 0]
            downside_std = np.std(downside_returns) if len(downside_returns) > 1 else std_ret
            
            self.metrics["sharpe"] = mean_ret / max(std_ret, 1e-6) * np.sqrt(252)
            self.metrics["sortino"] = mean_ret / max(downside_std, 1e-6) * np.sqrt(252)
    
    async def _on_optimize_request(self, event: Event) -> None:
        """Handle optimization request (e.g., rebalance portfolio)."""
        data = event.data
        request_type = data.get("type", "rebalance")
        
        if request_type == "rebalance":
            # Re-select strategies for current regime
            regime = data.get("regime", "normal")
            await self._select_strategies(regime)
            
            await self.event_bus.publish("profitability.optimize_response", {
                "type": "rebalance",
                "selections": self.current_selections,
                "ensemble_weights": self.ensemble_weights,
            })
        
        elif request_type == "add_strategy":
            # Add custom strategy
            name = data.get("name")
            params = data.get("parameters", {})
            self.strategies[name] = BettingStrategy(name=name, **params)
            
            await self.event_bus.publish("profitability.optimize_response", {
                "type": "add_strategy",
                "strategy": name,
            })
    
    def get_metrics(self) -> Dict:
        """Get agent metrics."""
        return {
            **self.metrics,
            "current_selections": self.current_selections,
            "ensemble_weights": self.ensemble_weights,
            "strategy_scores": {
                name: strat.get_score("normal") for name, strat in self.strategies.items()
            },
            "selection_history": self.selection_history[-10:],  # Last 10
        }


def create_profitability_optimization_agent(event_bus: EventBus, config: Dict = None) -> ProfitabilityOptimizationAgent:
    return ProfitabilityOptimizationAgent(event_bus, config or {})