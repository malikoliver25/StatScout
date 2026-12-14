"""
RegimeDetectionAgent - Detects market regime and broadcasts to all agents.

Regimes: normal, high_vol, low_vol, trending, mean_reverting, crisis
Broadcasts regime changes so all agents (GateAgent, KellySizing, Model, etc.) can adapt.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import asyncio
import statistics

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


@dataclass
class RegimeState:
    """Current market regime state."""
    regime: str                    # normal, high_vol, low_vol, trending, mean_reverting, crisis
    confidence: float              # 0-1 confidence in regime
    indicators: Dict[str, float]   # raw indicator values
    last_update: datetime
    duration_hours: float = 0.0    # how long in this regime


class RegimeDetectionAgent(BaseAgent):
    """
    Detects market regime from multiple data sources and broadcasts changes.
    
    Sources:
    - Market-wide CLV volatility (from picks/props ledger)
    - Line movement volatility (odds API)
    - Win rate trends (rolling)
    - Correlation regime (cross-market correlations)
    - Volume/liquidity indicators
    - VIX-like fear index (from odds spreads)
    
    Outputs:
    - Regime state broadcast to all agents via event bus
    - Regime-specific parameter adjustments
    """
    
    # Regime definitions with indicator thresholds
    REGIME_DEFINITIONS = {
        "crisis": {
            "clv_vol_threshold": 5.0,        # CLV std dev > 5pts
            "win_rate_drop": 0.15,            # win rate dropped >15%
            "correlation_spike": 0.8,         # avg correlation > 0.8
            "vix_equivalent": 40,             # fear index > 40
        },
        "high_vol": {
            "clv_vol_threshold": 3.0,
            "win_rate_drop": 0.10,
            "correlation_spike": 0.6,
            "vix_equivalent": 25,
        },
        "low_vol": {
            "clv_vol_threshold": 1.0,
            "win_rate_stable": 0.05,
            "correlation_low": 0.3,
            "vix_equivalent": 15,
        },
        "trending": {
            "momentum_threshold": 0.6,        # strong directional bias
            "win_rate_streak": 5,             # 5+ wins in a row
            "line_movement_consistency": 0.7, # lines moving same direction
        },
        "mean_reverting": {
            "oscillation_score": 0.7,         # alternating wins/losses
            "line_reversal_rate": 0.6,        # lines frequently reverse
            "no_sustained_streak": 3,         # no streak > 3
        },
        "normal": {
            # default fallback
        }
    }
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = None
        self._current_regime = RegimeState(
            regime="normal",
            confidence=1.0,
            indicators={},
            last_update=datetime.now()
        )
        self._regime_history = []  # list of (timestamp, regime, confidence)
        self._indicators_cache = {}
        
    async def _on_start(self) -> None:
        """Initialize regime detection."""
        self.event_bus.subscribe("gates.result", self._on_gates_result)
        self.event_bus.subscribe("odds.updated", self._on_odds_updated)
        self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
        # Run detection every interval
        asyncio.create_task(self._detection_loop())
        print("[RegimeDetection] Agent started")
    
    async def _detection_loop(self) -> None:
        """Periodic regime detection."""
        interval = self.config.config.get("detection_interval_seconds", 300)  # 5 min default
        while self.state.status == "running":
            try:
                await self._detect_regime()
            except Exception as e:
                print(f"[RegimeDetection] Detection error: {e}")
            await asyncio.sleep(interval)
    
    async def _detect_regime(self) -> None:
        """Run regime detection using all available indicators."""
        if not self._db:
            return
        
        indicators = await self._compute_indicators()
        new_regime, confidence = self._classify_regime(indicators)
        
        if new_regime != self._current_regime.regime or abs(confidence - self._current_regime.confidence) > 0.15:
            old_regime = self._current_regime.regime
            self._current_regime = RegimeState(
                regime=new_regime,
                confidence=confidence,
                indicators=indicators,
                last_update=datetime.now()
            )
            self._regime_history.append((datetime.now(), new_regime, confidence))
            
            # Broadcast regime change
            await self.event_bus.publish("regime.change", {
                "regime": new_regime,
                "previous_regime": old_regime,
                "confidence": confidence,
                "indicators": indicators,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"[RegimeDetection] Regime changed: {old_regime} -> {new_regime} (conf={confidence:.1%})")
            
            # Also publish regime-specific parameter adjustments
            await self._publish_regime_adjustments(new_regime)
        
        # Update duration
        self._current_regime.duration_hours = (
            datetime.now() - self._current_regime.last_update
        ).total_seconds() / 3600
    
    async def _compute_indicators(self) -> Dict[str, float]:
        """Compute all regime indicators from database."""
        indicators = {}
        
        try:
            # 1. CLV Volatility (from graded picks)
            clv_rows = self._db.execute("""
                SELECT clv_delta FROM picks 
                WHERE result IN ('win','loss') AND clv_delta IS NOT NULL
                AND date(ts, 'unixepoch') >= date('now', '-7 days')
            """).fetchall()
            
            if clv_rows:
                clv_deltas = [r['clv_delta'] for r in clv_rows]
                indicators['clv_vol'] = statistics.stdev(clv_deltas) if len(clv_deltas) > 1 else 0
                indicators['clv_mean'] = statistics.mean(clv_deltas)
            else:
                indicators['clv_vol'] = 0
                indicators['clv_mean'] = 0
            
            # 2. Win Rate (7-day rolling)
            wr_rows = self._db.execute("""
                SELECT date(ts, 'unixepoch') as day,
                       COUNT(*) as n,
                       SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) as w
                FROM picks
                WHERE result IN ('win','loss')
                AND date(ts, 'unixepoch') >= date('now', '-14 days')
                GROUP BY day
                ORDER BY day
            """).fetchall()
            
            if wr_rows:
                daily_wr = [r['w'] / r['n'] for r in wr_rows if r['n'] > 0]
                indicators['win_rate_7d'] = statistics.mean(daily_wr) if daily_wr else 0.5
                indicators['win_rate_vol'] = statistics.stdev(daily_wr) if len(daily_wr) > 1 else 0
                
                # Streak detection
                streak = 0
                for r in reversed(wr_rows):
                    if r['w'] > r['n'] / 2:
                        streak += 1
                    else:
                        break
                indicators['win_streak'] = streak
            else:
                indicators['win_rate_7d'] = 0.5
                indicators['win_rate_vol'] = 0
                indicators['win_streak'] = 0
            
            # 3. Correlation regime (cross-market CLV correlation)
            # Simplified: check if all sports moving together
            sport_clv = self._db.execute("""
                SELECT sport, AVG(clv_delta) as avg_clv
                FROM picks
                WHERE result IN ('win','loss') AND clv_delta IS NOT NULL
                AND date(ts, 'unixepoch') >= date('now', '-3 days')
                GROUP BY sport
            """).fetchall()
            
            if len(sport_clv) >= 3:
                clv_values = [r['avg_clv'] for r in sport_clv]
                indicators['cross_sport_correlation'] = 1.0 - (statistics.stdev(clv_values) / (abs(statistics.mean(clv_values)) + 0.01))
            else:
                indicators['cross_sport_correlation'] = 0.5
            
            # 4. Line movement volatility (from odds_snapshots)
            line_rows = self._db.execute("""
                SELECT event_id, market, outcome,
                       COUNT(*) as n, MAX(price) - MIN(price) as spread
                FROM odds_snapshots
                WHERE ts >= datetime('now', '-24 hours')
                GROUP BY event_id, market, outcome
                HAVING COUNT(*) >= 3
            """).fetchall()
            
            if line_rows:
                spreads = [r['spread'] for r in line_rows]
                indicators['line_volatility'] = statistics.mean(spreads)
                indicators['line_movement_consistency'] = 1.0 - (statistics.stdev(spreads) / (statistics.mean(spreads) + 1))
            else:
                indicators['line_volatility'] = 0
                indicators['line_movement_consistency'] = 0.5
            
            # 5. VIX-equivalent: average juice/spread across markets
            juice_rows = self._db.execute("""
                SELECT AVG(ABS(price - 100)) as avg_juice
                FROM odds_snapshots
                WHERE ts >= datetime('now', '-6 hours')
                AND market IN ('h2h', 'spreads', 'totals')
            """).fetchone()
            
            indicators['vix_equivalent'] = juice_rows['avg_juice'] if juice_rows and juice_rows['avg_juice'] else 20
            
        except Exception as e:
            print(f"[RegimeDetection] Indicator computation error: {e}")
        
        self._indicators_cache = indicators
        return indicators
    
    def _classify_regime(self, indicators: Dict[str, float]) -> tuple:
        """Classify regime based on indicators."""
        scores = {}
        
        # Crisis detection (highest priority)
        crisis_score = 0
        if indicators.get('clv_vol', 0) > 5.0: crisis_score += 2
        if indicators.get('win_rate_7d', 0.5) < 0.35: crisis_score += 2
        if indicators.get('cross_sport_correlation', 0.5) > 0.8: crisis_score += 2
        if indicators.get('vix_equivalent', 20) > 40: crisis_score += 2
        if crisis_score >= 4:
            scores['crisis'] = min(1.0, crisis_score / 8)
        
        # High volatility
        hv_score = 0
        if indicators.get('clv_vol', 0) > 3.0: hv_score += 2
        if indicators.get('win_rate_7d', 0.5) < 0.40: hv_score += 1
        if indicators.get('cross_sport_correlation', 0.5) > 0.6: hv_score += 1
        if indicators.get('vix_equivalent', 20) > 25: hv_score += 1
        if hv_score >= 3:
            scores['high_vol'] = min(1.0, hv_score / 5)
        
        # Low volatility
        lv_score = 0
        if indicators.get('clv_vol', 0) < 1.0: lv_score += 2
        if indicators.get('win_rate_vol', 0) < 0.05: lv_score += 1
        if indicators.get('cross_sport_correlation', 0.5) < 0.3: lv_score += 1
        if indicators.get('vix_equivalent', 20) < 15: lv_score += 1
        if lv_score >= 3:
            scores['low_vol'] = min(1.0, lv_score / 5)
        
        # Trending
        trend_score = 0
        if indicators.get('win_streak', 0) >= 5: trend_score += 2
        if indicators.get('line_movement_consistency', 0.5) > 0.7: trend_score += 2
        if indicators.get('clv_mean', 0) > 1.0: trend_score += 1
        if trend_score >= 3:
            scores['trending'] = min(1.0, trend_score / 5)
        
        # Mean reverting
        mr_score = 0
        if indicators.get('win_streak', 0) <= 2: mr_score += 1
        if indicators.get('win_rate_7d', 0.5) > 0.45 and indicators.get('win_rate_7d', 0.5) < 0.55: mr_score += 1
        if indicators.get('line_movement_consistency', 0.5) < 0.4: mr_score += 1
        if mr_score >= 2:
            scores['mean_reverting'] = min(1.0, mr_score / 3)
        
        # Normal (baseline)
        scores['normal'] = 0.5
        
        # Pick highest scoring regime
        if not scores:
            return "normal", 0.5
        
        best_regime = max(scores, key=scores.get)
        confidence = scores[best_regime]
        
        return best_regime, confidence
    
    async def _publish_regime_adjustments(self, regime: str) -> None:
        """Publish regime-specific parameter adjustments via ConfigManager."""
        adjustments = self._get_regime_adjustments(regime)
        
        if adjustments:
            # Publish via ConfigManager for single-writer config updates
            await self.event_bus.publish("config.request_change", {
                "agent": "RegimeDetectionAgent",
                "path": ["regime", regime],
                "old_value": None,
                "new_value": adjustments,
                "reason": f"Regime shift to {regime}",
                "priority": "high",
                "auto_apply": True
            })
            
            # Also publish legacy event for backward compatibility
            await self.event_bus.publish("regime.adjustments", {
                "regime": regime,
                "adjustments": adjustments,
                "timestamp": datetime.now().isoformat()
            })
            print(f"[RegimeDetection] Published {len(adjustments)} adjustments for {regime} regime via ConfigManager")
    
    def _get_regime_adjustments(self, regime: str) -> Dict[str, Any]:
        """Get parameter adjustments for a regime."""
        adjustments = {
            "crisis": {
                "kelly_fraction": 0.05,           # Very conservative
                "max_edge_to_pick": 0.08,         # Only highest edge
                "min_model_prob": 0.65,           # Higher confidence required
                "max_total_exposure_pct": 0.05,   # 5% bankroll max
                "min_consensus": 0.60,            # Strong consensus required
            },
            "high_vol": {
                "kelly_fraction": 0.10,
                "max_edge_to_pick": 0.10,
                "min_model_prob": 0.60,
                "max_total_exposure_pct": 0.10,
                "min_consensus": 0.50,
            },
            "low_vol": {
                "kelly_fraction": 0.30,
                "max_edge_to_pick": 0.20,
                "min_model_prob": 0.52,
                "max_total_exposure_pct": 0.25,
                "min_consensus": 0.35,
            },
            "trending": {
                "kelly_fraction": 0.35,
                "max_edge_to_pick": 0.18,
                "min_model_prob": 0.53,
                "max_total_exposure_pct": 0.20,
            },
            "mean_reverting": {
                "kelly_fraction": 0.15,
                "max_edge_to_pick": 0.12,
                "min_model_prob": 0.58,
                "max_total_exposure_pct": 0.15,
            },
            "normal": {
                "kelly_fraction": 0.25,
                "max_edge_to_pick": 0.15,
                "min_model_prob": 0.55,
                "max_total_exposure_pct": 0.20,
                "min_consensus": 0.40,
            }
        }
        return adjustments.get(regime, adjustments["normal"])
    
    async def _on_gates_result(self, event: Event) -> None:
        """Receive gates result for real-time indicators."""
        self._db = event.data.get("db")
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Receive odds updates for line movement indicators."""
        pass
    
    async def _on_portfolio_state(self, event: Event) -> None:
        """Receive portfolio state."""
        pass
    
    def get_current_regime(self) -> RegimeState:
        """Get current regime state."""
        return self._current_regime
    
    def get_regime_history(self) -> List[tuple]:
        """Get regime history."""
        return self._regime_history


async def create_regime_detection_agent(config: AgentConfig = None, event_bus: EventBus = None) -> RegimeDetectionAgent:
    """Factory function to create and start RegimeDetectionAgent."""
    if config is None:
        config = AgentConfig(
            name="regime_detection",
            enabled=True,
            interval_seconds=300,
            config={
                "detection_interval_seconds": 300,
                "lookback_days": 7,
            }
        )
    agent = RegimeDetectionAgent(config, event_bus)
    await agent.start()
    return agent


# Alias for backward compatibility
create_regime_detection = create_regime_detection_agent