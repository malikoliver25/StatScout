"""
Unified Risk Engine - Consolidates all risk calculations into single interface.

Replaces fragmented risk logic across:
- kelly_sizing (stake calculation)
- risk_parity_cvar (portfolio optimization)
- live_risk (in-play risk limits)
- portfolio_construction (allocation)
- budget_pacing (credit/budget limits)

Provides single entry point for:
- Pre-game stake sizing
- In-play position management
- Portfolio-level risk budgeting
- Real-time exposure monitoring
- Cross-regime risk budgets
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict
from enum import Enum
import numpy as np
import sqlite3

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


class RiskMode(str, Enum):
    """Risk calculation mode."""
    PRE_GAME = "pre_game"      # Scheduled picks/props/parlays
    IN_PLAY = "in_play"        # Live betting
    PORTFOLIO = "portfolio"    # Cross-strategy allocation


class RiskBudget(str, Enum):
    """Risk budget categories."""
    DAILY_LOSS = "daily_loss"
    WEEKLY_LOSS = "weekly_loss"
    MAX_DRAWDOWN = "max_drawdown"
    PER_EVENT = "per_event"
    PER_SPORT = "per_sport"
    CORRELATED = "correlated"


@dataclass
class StakeRequest:
    """Request for stake calculation."""
    pick: Dict
    mode: RiskMode
    bankroll: float
    kelly_fraction: float
    max_units: float
    correlation_group: Optional[str] = None
    signal_multiplier: float = 1.0


@dataclass
class StakeResult:
    """Result of stake calculation."""
    pick_id: str
    units: float
    kelly_units: float
    risk_adjusted_units: float
    correlation_adjustment: float
    budget_remaining: Dict[str, float]


@dataclass
class RiskBudgetState:
    """Current risk budget utilization."""
    budget_name: str
    limit: float
    used: float
    remaining: float
    pct_used: float


@dataclass
class PortfolioExposure:
    """Portfolio-wide exposure view."""
    total_units: float
    by_sport: Dict[str, float]
    by_market: Dict[str, float]
    by_regime: Dict[str, float]
    by_mode: Dict[str, float]
    correlated_groups: Dict[str, List[str]]
    risk_budgets: List[RiskBudgetState]
    max_drawdown_pct: float
    sharpe_ratio: float
    timestamp: float


class RiskEngine:
    """
    Unified risk calculation engine.
    
    Single interface for all risk calculations across modes.
    """
    
    def __init__(self, db, config: Dict = None):
        self._db = db
        self._config = config or {}
        self._risk_budgets = self._load_risk_budgets()
        self._portfolio_state: Dict[str, Any] = {}
        self._signal_multipliers: Dict[str, float] = defaultdict(lambda: 1.0)
        self._regime = "normal"
        self._correlation_groups: Dict[str, List[Dict]] = defaultdict(list)
        
    def _load_risk_budgets(self) -> Dict[str, float]:
        """Load risk budget limits from config."""
        defaults = {
            "daily_loss_units": 10.0,
            "weekly_loss_units": 20.0,
            "max_drawdown_pct": 0.15,
            "max_per_event_units": 2.0,
            "max_per_sport_units": 5.0,
            "max_correlated_units": 3.0,
            "kelly_fraction": 0.125,
            "props_kelly_fraction": 0.025,
            "parlay_kelly_fraction": 0.05,
        }
        # Merge with config
        for k, v in self._config.get("risk_budgets", {}).items():
            defaults[k] = v
        return defaults
    
    def _load_live_gates(self) -> Dict[str, Any]:
        """Load live/in-play gate configuration."""
        live_config = self._config.get("live_gates", {})
        defaults = {
            "min_edge_to_pick": 0.03,
            "max_edge_to_pick": 0.20,
            "min_model_prob": 0.52,
            "max_model_prob": 0.90,
            "kelly_fraction": 0.06,
            "props_kelly_fraction": 0.015,
            "parlay_kelly_fraction": 0.03,
            "max_per_event_units": 1.0,
            "max_per_sport_units": 3.0,
            "max_correlated_units": 1.5,
            "min_consensus": 0.35,
            "min_cover_prob_dog": 0.65,
            "circuit_breaker": {
                "session_loss_limit": -2.0,
                "consecutive_loss_limit": 3,
                "clv_negative_streak": 5,
            },
            "sport_overrides": {
                "americanfootball_nfl": {"min_edge_to_pick": 0.04, "kelly_fraction": 0.05},
                "basketball_nba": {"min_edge_to_pick": 0.03, "kelly_fraction": 0.07},
                "basketball_ncaab": {"min_edge_to_pick": 0.05, "kelly_fraction": 0.05},
                "icehockey_nhl": {"min_edge_to_pick": 0.04, "kelly_fraction": 0.06},
                "baseball_mlb": {"min_edge_to_pick": 0.05, "kelly_fraction": 0.05},
            },
        }
        # Merge with config
        for k, v in live_config.items():
            if isinstance(v, dict) and k in defaults and isinstance(defaults[k], dict):
                defaults[k].update(v)
            else:
                defaults[k] = v
        return defaults
    
    def get_live_gate(self, sport: str = None, gate_name: str = None) -> Any:
        """Get live gate value, optionally for a specific sport."""
        if not hasattr(self, "_live_gates"):
            self._live_gates = self._load_live_gates()
        
        if gate_name is None:
            return self._live_gates
        
        if sport and sport in self._live_gates.get("sport_overrides", {}):
            override = self._live_gates["sport_overrides"][sport]
            if gate_name in override:
                return override[gate_name]
        
        return self._live_gates.get(gate_name)
    
    def calculate_stake(self, request: StakeRequest) -> StakeResult:
        """Calculate stake for a single pick."""
        pick = request.pick
        model_prob = pick.get("model_prob", 0.55)
        implied_prob = pick.get("implied_prob", 0.50)
        price = pick.get("price", -110)
        point = pick.get("point", 0)
        
        # Raw Kelly
        edge = model_prob - implied_prob
        if edge <= 0:
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        
        # Kelly formula
        if price > 0:
            b = price / 100.0
        else:
            b = 100.0 / abs(price)
        
        kelly_raw = (b * model_prob - (1 - model_prob)) / b
        kelly_raw = max(0.0, kelly_raw)
        
        # Determine mode-specific Kelly fraction
        if request.mode == RiskMode.IN_PLAY:
            # Use live gates config
            sport = pick.get("sport", "")
            kelly_frac = self.get_live_gate(sport, "kelly_fraction")
            min_edge = self.get_live_gate(sport, "min_edge_to_pick")
            max_edge = self.get_live_gate(sport, "max_edge_to_pick")
            min_mp = self.get_live_gate(sport, "min_model_prob")
            max_mp = self.get_live_gate(sport, "max_model_prob")
        else:
            kelly_frac = self._risk_budgets.get("kelly_fraction", 0.125)
            min_edge = self._risk_budgets.get("min_edge_to_pick", 0.05)
            max_edge = self._risk_budgets.get("max_edge_to_pick", 0.15)
            min_mp = self._risk_budgets.get("min_model_prob", 0.55)
            max_mp = self._risk_budgets.get("max_model_prob", 0.95)
        
        # Apply edge bounds
        if edge < min_edge:
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        if edge > max_edge:
            # Edge too high - potential model error
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        
        # Model probability bounds
        if model_prob < min_mp:
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        if model_prob > max_mp:
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        
        kelly_frac = request.kelly_fraction or kelly_frac
        
        # Apply signal multiplier
        signal = pick.get("model_name", "default")
        multiplier = self._signal_multipliers.get(signal, 1.0)
        kelly_units = kelly_raw * kelly_frac * request.bankroll * multiplier
        
        # Correlation adjustment
        corr_adj = 1.0
        event_id = pick.get("event_id", "")
        if event_id in self._correlation_groups:
            group = self._correlation_groups[event_id]
            if len(group) > 1:
                corr_adj = 1.0 / len(group)
        
        risk_adjusted = kelly_units * corr_adj
        
        # Apply caps
        max_units = min(request.max_units, self._risk_budgets.get("max_per_event_units", 2.0))
        if request.mode == RiskMode.IN_PLAY:
            max_units = min(max_units, self.get_live_gate(None, "max_per_event_units"))
        
        risk_adjusted = min(risk_adjusted, max_units)
        
        # Budget checks
        budgets = self.check_budgets(risk_adjusted, pick)
        if not budgets["within_limits"]:
            return StakeResult(
                pick_id=event_id,
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        
        return StakeResult(
            pick_id=event_id,
            units=risk_adjusted,
            kelly_units=kelly_units,
            risk_adjusted_units=risk_adjusted,
            correlation_adjustment=corr_adj,
            budget_remaining=budgets["remaining"]
        )
    
    def update_regime(self, regime: str) -> None:
        """Update current regime for regime-aware risk."""
        self._regime = regime
    
    def update_signal_multiplier(self, signal: str, multiplier: float) -> None:
        """Update signal-specific Kelly multiplier (from CLV attribution)."""
        self._signal_multipliers[signal] = multiplier
    
    def update_portfolio_state(self, state: Dict) -> None:
        """Update portfolio state from portfolio_construction/live_risk."""
        self._portfolio_state = state
    
    def add_correlation_group(self, event_id: str, picks: List[Dict]) -> None:
        """Track correlated picks for exposure management."""
        self._correlation_groups[event_id] = picks
    
    def calculate_stake(self, request: StakeRequest) -> StakeResult:
        """Calculate stake for a single pick."""
        pick = request.pick
        model_prob = pick.get("model_prob", 0.55)
        implied_prob = pick.get("implied_prob", 0.50)
        price = pick.get("price", -110)
        point = pick.get("point", 0)
        
        # Raw Kelly
        edge = model_prob - implied_prob
        if edge <= 0:
            return StakeResult(
                pick_id=pick.get("event_id", ""),
                units=0.0,
                kelly_units=0.0,
                risk_adjusted_units=0.0,
                correlation_adjustment=1.0,
                budget_remaining={}
            )
        
        # Kelly formula
        if price > 0:
            b = price / 100.0
        else:
            b = 100.0 / abs(price)
        
        kelly_raw = (b * model_prob - (1 - model_prob)) / b
        kelly_raw = max(0.0, kelly_raw)
        
        # Apply Kelly fraction
        kelly_frac = request.kelly_fraction
        if request.mode == RiskMode.IN_PLAY:
            kelly_frac *= 0.5  # Half Kelly in-play
        elif "prop" in pick.get("market", "").lower():
            kelly_frac = self._risk_budgets.get("props_kelly_fraction", 0.025)
        
        kelly_units = kelly_raw * kelly_frac * request.bankroll
        
        # Apply signal multiplier
        signal = pick.get("model_name", "default")
        multiplier = self._signal_multipliers.get(signal, 1.0)
        kelly_units *= multiplier
        
        # Correlation adjustment
        corr_adj = 1.0
        event_id = pick.get("event_id", "")
        if event_id in self._correlation_groups:
            group = self._correlation_groups[event_id]
            if len(group) > 1:
                corr_adj = 1.0 / len(group)  # Equal split within correlated group
        
        risk_adjusted = kelly_units * corr_adj
        
        # Apply caps
        max_units = min(request.max_units, self._risk_budgets.get("max_per_event_units", 2.0))
        risk_adjusted = min(risk_adjusted, max_units)
        
        # Budget checks
        budgets = self.check_budgets(risk_adjusted, pick)
        if not budgets["within_limits"]:
            risk_adjusted = 0.0
        
        return StakeResult(
            pick_id=event_id,
            units=risk_adjusted,
            kelly_units=kelly_units,
            risk_adjusted_units=risk_adjusted,
            correlation_adjustment=corr_adj,
            budget_remaining=budgets["remaining"]
        )
    
    def check_budgets(self, units: float, pick: Dict) -> Dict:
        """Check all risk budgets."""
        within = True
        remaining = {}
        
        # Daily loss budget
        daily_used = self._get_daily_loss()
        daily_limit = self._risk_budgets.get("daily_loss_units", 10.0)
        if daily_used + units > daily_limit:
            within = False
        remaining["daily_loss"] = daily_limit - daily_used
        
        # Weekly loss budget
        weekly_used = self._get_weekly_loss()
        weekly_limit = self._risk_budgets.get("weekly_loss_units", 20.0)
        if weekly_used + units > weekly_limit:
            within = False
        remaining["weekly_loss"] = weekly_limit - weekly_used
        
        # Per-sport budget
        sport = pick.get("sport", "")
        sport_used = self._get_sport_exposure(sport)
        sport_limit = self._risk_budgets.get("max_per_sport_units", 5.0)
        if sport_used + units > sport_limit:
            within = False
        remaining["sport"] = sport_limit - sport_used
        
        # Correlated budget
        event_id = pick.get("event_id", "")
        if event_id in self._correlation_groups:
            corr_used = sum(p.get("units", 0) for p in self._correlation_groups[event_id])
            corr_limit = self._risk_budgets.get("max_correlated_units", 3.0)
            if corr_used + units > corr_limit:
                within = False
            remaining["correlated"] = corr_limit - corr_used
        
        return {"within_limits": within, "remaining": remaining}
    
    def _get_daily_loss(self) -> float:
        """Get today's net loss from picks table."""
        today = datetime.now().strftime("%Y-%m-%d")
        row = self._db.execute("""
            SELECT COALESCE(SUM(units), 0) FROM picks 
            WHERE date(ts, 'unixepoch') = ? AND result = 'loss'
        """, (today,)).fetchone()
        return abs(row[0]) if row else 0.0
    
    def _get_weekly_loss(self) -> float:
        """Get this week's net loss."""
        row = self._db.execute("""
            SELECT COALESCE(SUM(units), 0) FROM picks 
            WHERE date(ts, 'unixepoch') >= date('now', '-7 days') AND result = 'loss'
        """).fetchone()
        return abs(row[0]) if row else 0.0
    
    def _get_sport_exposure(self, sport: str) -> float:
        """Get current exposure for a sport."""
        row = self._db.execute("""
            SELECT COALESCE(SUM(units), 0) FROM picks 
            WHERE sport = ? AND result IS NULL
        """, (sport,)).fetchone()
        return row[0] if row else 0.0
    
    def get_portfolio_exposure(self) -> PortfolioExposure:
        """Get complete portfolio exposure view."""
        # Total open units
        row = self._db.execute("""
            SELECT COALESCE(SUM(units), 0) FROM picks WHERE result IS NULL
        """).fetchone()
        total_units = row[0] if row else 0.0
        
        # By sport
        sport_rows = self._db.execute("""
            SELECT sport, COALESCE(SUM(units), 0) FROM picks 
            WHERE result IS NULL GROUP BY sport
        """).fetchall()
        by_sport = {r[0]: r[1] for r in sport_rows}
        
        # By market
        market_rows = self._db.execute("""
            SELECT market, COALESCE(SUM(units), 0) FROM picks 
            WHERE result IS NULL GROUP BY market
        """).fetchall()
        by_market = {r[0]: r[1] for r in market_rows}
        
        # Risk budgets
        risk_budgets = []
        for name, limit in self._risk_budgets.items():
            if "loss" in name:
                used = self._get_daily_loss() if "daily" in name else self._get_weekly_loss()
            elif "sport" in name:
                used = sum(by_sport.values())
            elif "event" in name:
                used = total_units
            else:
                used = 0.0
            risk_budgets.append(RiskBudgetState(
                budget_name=name,
                limit=limit,
                used=used,
                remaining=max(0, limit - used),
                pct_used=used / limit if limit > 0 else 0
            ))
        
        # Correlated groups
        correlated = {k: [p.get("event_id", "") for p in v] for k, v in self._correlation_groups.items() if len(v) > 1}
        
        # Drawdown and Sharpe (from CLV)
        clv = self._get_clv_metrics()
        
        return PortfolioExposure(
            total_units=total_units,
            by_sport=by_sport,
            by_market=by_market,
            by_regime={},  # Would need regime tracking
            by_mode={},
            correlated_groups=correlated,
            risk_budgets=risk_budgets,
            max_drawdown_pct=clv.get("max_dd", 0.0),
            sharpe_ratio=clv.get("sharpe", 0.0),
            timestamp=time.time()
        )
    
    def _get_clv_metrics(self) -> Dict:
        """Get CLV-derived risk metrics."""
        # Simplified - would integrate with calibrate.rolling_clv
        return {"max_dd": 0.0, "sharpe": 0.0}


class RiskEngineAgent(BaseAgent):
    """Agent wrapper for RiskEngine with event bus integration."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._engine: Optional[RiskEngine] = None
        self._db = None
        
    async def _on_start(self) -> None:
        """Initialize risk engine."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        self._engine = RiskEngine(self._db, self.config.config)
        
        # Subscribe to existing events (compatible with kelly_sizing)
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("kelly.signal_multiplier", self._on_signal_multiplier)
        self.event_bus.subscribe("correlation.group", self._on_correlation_group)
        self.event_bus.subscribe("risk.get_exposure", self._on_get_exposure)
        self.event_bus.subscribe("risk.update_budget", self._on_update_budget)
        
        print("[RiskEngineAgent] Started")
    
    async def _on_stop(self) -> None:
        if self._db:
            self._db.close()
    
    async def _run_once(self) -> None:
        """Periodic risk check."""
        if not self._engine:
            return
        
        exposure = self._engine.get_portfolio_exposure()
        now = time.time()
        
        # 1. Budget breach alerts
        for budget in exposure.risk_budgets:
            if budget.pct_used > 0.9:
                await self.event_bus.publish("risk.budget_warning", {
                    "budget": budget.budget_name,
                    "pct_used": budget.pct_used,
                    "remaining": budget.remaining,
                    "severity": "critical" if budget.pct_used >= 1.0 else "warning"
                })
            elif budget.pct_used > 0.75:
                await self.event_bus.publish("risk.budget_warning", {
                    "budget": budget.budget_name,
                    "pct_used": budget.pct_used,
                    "remaining": budget.remaining,
                    "severity": "warning"
                })
        
        # 2. Pick volume drop alert (compare to 7-day average)
        try:
            seven_days_ago = now - 7 * 86400
            today_picks = self._db.execute("""
                SELECT COUNT(*) FROM picks WHERE ts > ? AND result IS NOT NULL
            """, (now - 86400,)).fetchone()[0]
            seven_day_avg = self._db.execute("""
                SELECT AVG(cnt) FROM (
                    SELECT COUNT(*) as cnt FROM picks 
                    WHERE ts > ? AND result IS NOT NULL
                    GROUP BY date(ts, 'unixepoch')
                )
            """, (seven_days_ago,)).fetchone()[0] or 0
            
            if seven_day_avg > 0 and today_picks < seven_day_avg * 0.3:
                await self.event_bus.publish("risk.volume_drop", {
                    "today_picks": today_picks,
                    "seven_day_avg": round(seven_day_avg, 1),
                    "drop_pct": round((1 - today_picks / seven_day_avg) * 100, 1),
                    "severity": "critical" if today_picks == 0 else "warning"
                })
        except Exception:
            pass
        
        # 3. CLV decay alert (30-day rolling)
        try:
            clv_recent = self._db.execute("""
                SELECT AVG(clv_delta) FROM picks 
                WHERE ts > ? AND clv_delta IS NOT NULL
            """, (now - 30 * 86400,)).fetchone()[0]
            clv_older = self._db.execute("""
                SELECT AVG(clv_delta) FROM picks 
                WHERE ts > ? AND ts < ? AND clv_delta IS NOT NULL
            """, (now - 60 * 86400, now - 30 * 86400)).fetchone()[0]
            
            if clv_recent is not None and clv_older is not None and clv_older > 0:
                clv_change = (clv_recent - clv_older) / abs(clv_older)
                if clv_change < -0.2:  # 20% decay
                    await self.event_bus.publish("risk.clv_decay", {
                        "recent_clv": round(clv_recent * 100, 1),
                        "older_clv": round(clv_older * 100, 1),
                        "decay_pct": round(clv_change * 100, 1),
                        "severity": "critical" if clv_change < -0.5 else "warning"
                    })
        except Exception:
            pass
        
        # 4. Budget exhaustion alerts
        for budget in exposure.risk_budgets:
            if budget.remaining <= 0:
                await self.event_bus.publish("risk.budget_exhausted", {
                    "budget": budget.budget_name,
                    "limit": budget.limit,
                    "used": budget.used,
                    "severity": "critical"
                })
    
    async def _on_gates_result(self, event: Event) -> None:
        """Calculate stakes for filtered picks (compatible with kelly_sizing contract)."""
        data = event.data
        filtered = data.get("filtered", [])
        run_id = data.get("run_id")
        self._engine._db = data.get("db") or self._db
        self._engine._portfolio_state = data.get("config", {})
        
        if not filtered:
            await self.event_bus.publish("kelly.stakes", {
                "run_id": run_id,
                "stakes": [],
                "total_exposure": 0.0,
                "timestamp": datetime.now().isoformat()
            })
            return
        
        stakes = []
        bankroll = self._engine._portfolio_state.get("bankroll_units", 100.0)
        
        for pick in filtered:
            # Determine kelly fraction based on pick type
            market = pick.get("market", "").lower()
            if "prop" in market:
                kelly_frac = self._engine._risk_budgets.get("props_kelly_fraction", 0.025)
            elif "parlay" in market or "sgp" in market:
                kelly_frac = self._engine._risk_budgets.get("parlay_kelly_fraction", 0.05)
            else:
                kelly_frac = self._engine._risk_budgets.get("kelly_fraction", 0.125)
            
            # Determine mode based on pick
            is_live = pick.get("live", False)
            mode = RiskMode.IN_PLAY if is_live else RiskMode.PRE_GAME
            
            request = StakeRequest(
                pick=pick,
                mode=mode,
                bankroll=bankroll,
                kelly_fraction=kelly_frac,
                max_units=self._engine._risk_budgets.get("max_per_event_units", 2.0),
            )
            
            result = self._engine.calculate_stake(request)
            stakes.append(result)
        
        # Apply exposure limit
        stakes = self._apply_exposure_limit(stakes, bankroll)
        
        await self.event_bus.publish("kelly.stakes", {
            "run_id": run_id,
            "stakes": [self._stake_to_dict(s) for s in stakes],
            "total_exposure": sum(s.risk_adjusted_units for s in stakes),
            "regime": self._engine._regime,
            "timestamp": datetime.now().isoformat()
        })
        
        print(f"[RiskEngine] Calculated {len(stakes)} stakes, total exposure: {sum(s.risk_adjusted_units for s in stakes):.2f}u")
    
    def _apply_exposure_limit(self, stakes: List[StakeResult], bankroll: float) -> List[StakeResult]:
        """Apply portfolio exposure limits."""
        max_total = bankroll * 0.5  # Max 50% of bankroll
        total = sum(s.risk_adjusted_units for s in stakes)
        
        if total > max_total:
            # Scale down proportionally
            scale = max_total / total
            for s in stakes:
                s.risk_adjusted_units *= scale
                s.units = s.risk_adjusted_units
        
        return stakes
    
    def _stake_to_dict(self, stake: StakeResult) -> Dict:
        # Emit keys expected by portfolio_construction._merge_picks_and_stakes:
        # - event_id (key for stake_map)
        # - stake_units (used for kelly_stake)
        # - correlation_adjustment
        # Also include new keys for future use
        return {
            "event_id": stake.pick_id,
            "stake_units": stake.risk_adjusted_units,
            "kelly_units": stake.kelly_units,
            "risk_adjusted_units": stake.risk_adjusted_units,
            "correlation_adjustment": stake.correlation_adjustment,
            "budget_remaining": stake.budget_remaining,
            "units": stake.units,
        }
    
    async def _on_portfolio_state(self, event: Event) -> None:
        """Update portfolio state from portfolio_construction/live_risk."""
        self._engine.update_portfolio_state(event.data)
    
    async def _on_regime_change(self, event: Event) -> None:
        """Update regime for regime-aware risk."""
        self._engine.update_regime(event.data.get("regime", "normal"))
    
    async def _on_signal_multiplier(self, event: Event) -> None:
        """Update signal multiplier from CLV attribution."""
        self._engine.update_signal_multiplier(
            event.data.get("signal_name", ""),
            event.data.get("multiplier", 1.0)
        )
    
    async def _on_correlation_group(self, event: Event) -> None:
        """Track correlated picks."""
        self._engine.add_correlation_group(
            event.data.get("event_id", ""),
            event.data.get("picks", [])
        )
    
    async def _on_get_exposure(self, event: Event) -> None:
        """Get current portfolio exposure."""
        exposure = self._engine.get_portfolio_exposure()
        await self.event_bus.publish("risk.exposure_result", {
            "request_id": event.data.get("request_id"),
            "exposure": exposure.__dict__
        })
    
    async def _on_update_budget(self, event: Event) -> None:
        """Update risk budget limits."""
        for k, v in event.data.get("budgets", {}).items():
            self._engine._risk_budgets[k] = v


async def create_risk_engine_agent(config: AgentConfig = None, event_bus: EventBus = None) -> RiskEngineAgent:
    """Create and start RiskEngineAgent."""
    if config is None:
        config = AgentConfig(
            name="RiskEngine",
            interval_seconds=60,
            config={}
        )
    agent = RiskEngineAgent(config, event_bus)
    await agent.start()
    return agent


# Convenience function for direct use (without agent)
def get_risk_engine(db, config: Dict = None) -> RiskEngine:
    """Get RiskEngine instance for direct use."""
    return RiskEngine(db, config)