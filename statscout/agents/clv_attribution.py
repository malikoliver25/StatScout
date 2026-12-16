"""
CLVAttributionAgent - Closing Line Value Attribution Agent.

Attributes CLV (Closing Line Value) to individual signals, enabling
per-signal Kelly weight optimization based on CLV capture performance.

Tracks:
- Per-signal CLV capture/decay rates
- Signal timing vs market timing
- Signal magnitude vs CLV contribution
- Signal correlation effects on CLV
- Kelly weight multipliers from CLV performance
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import asyncio
import json
import statistics
import numpy as np

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..engine.clv import decompose_clv, rolling_clv


@dataclass
class SignalCLVMetrics:
    """CLV metrics for a single signal."""
    signal_name: str
    category: str
    total_bets: int = 0
    total_clv_captured: float = 0.0  # Sum of CLV captured (bps)
    total_clv_available: float = 0.0  # Sum of max possible CLV (bps)
    clv_capture_rate: float = 0.0  # captured / available
    avg_clv_per_bet: float = 0.0
    clv_decay_bps_per_hour: float = 0.0
    timing_score: float = 0.0  # How early signal fires vs market close
    magnitude_correlation: float = 0.0  # Signal strength vs CLV magnitude
    regime_performance: Dict[str, float] = field(default_factory=dict)  # regime -> capture_rate
    
    def to_dict(self) -> Dict:
        return {
            "signal_name": self.signal_name,
            "category": self.category,
            "total_bets": self.total_bets,
            "total_clv_captured_bps": round(self.total_clv_captured, 2),
            "total_clv_available_bps": round(self.total_clv_available, 2),
            "clv_capture_rate": round(self.clv_capture_rate, 4),
            "avg_clv_per_bet_bps": round(self.avg_clv_per_bet, 2),
            "clv_decay_bps_per_hour": round(self.clv_decay_bps_per_hour, 2),
            "timing_score": round(self.timing_score, 4),
            "magnitude_correlation": round(self.magnitude_correlation, 4),
            "regime_performance": {k: round(v, 4) for k, v in self.regime_performance.items()}
        }


@dataclass
class CategoryCLVSummary:
    """Aggregated CLV metrics by signal category."""
    category: str
    signals: List[str] = field(default_factory=list)
    total_bets: int = 0
    weighted_capture_rate: float = 0.0
    avg_decay_bps_per_hour: float = 0.0
    kelly_multiplier: float = 1.0
    
    def to_dict(self) -> Dict:
        return {
            "category": self.category,
            "signals": self.signals,
            "total_bets": self.total_bets,
            "weighted_capture_rate": round(self.weighted_capture_rate, 4),
            "avg_decay_bps_per_hour": round(self.avg_decay_bps_per_hour, 2),
            "kelly_multiplier": round(self.kelly_multiplier, 4)
        }


class CLVAttributionAgent(BaseAgent):
    """
    Attributes CLV to individual signals and computes Kelly weight multipliers.
    
    Responsibilities:
    - Track per-signal CLV capture/decay from bet history
    - Decompose CLV by signal timing, magnitude, correlation
    - Compute per-category Kelly multipliers from CLV performance
    - Publish kelly.category_multipliers for KellySizingAgent
    - Alert on CLV decay anomalies
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._signal_metrics: Dict[str, SignalCLVMetrics] = {}
        self._category_summaries: Dict[str, CategoryCLVSummary] = {}
        self._bet_history: List[Dict] = []  # Recent bets with CLV data
        self._last_analysis: Optional[datetime] = None
        
        # Config
        self._lookback_days = config.config.get("lookback_days", 30)
        self._min_bets_per_signal = config.config.get("min_bets_per_signal", 20)
        self._decay_alert_threshold = config.config.get("decay_alert_bps_per_hour", 5.0)
        self._min_capture_rate = config.config.get("min_capture_rate", 0.3)
        self._kelly_multiplier_cap = config.config.get("kelly_multiplier_cap", 1.5)
        self._kelly_multiplier_floor = config.config.get("kelly_multiplier_floor", 0.5)
        
        # Decay curve modeling per market type
        self._market_decay_rates: Dict[str, float] = {}  # market_type -> decay rate (lambda)
        self._market_decay_history: Dict[str, List[Tuple[float, float]]] = defaultdict(list)  # market_type -> [(hours_to_game, clv_capture_rate)]
        self._decay_model_update_threshold = 10  # Minimum bets to update decay model
        self._prop_decay_alert_multiplier = 2.5  # Alert when prop decay > 2.5x game line decay
        
    async def _on_start(self) -> None:
        """Initialize CLV attribution agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("gates.result", self._on_gates_result)
            self.event_bus.subscribe("picks.graded", self._on_pick_graded)
            self.event_bus.subscribe("clv.attribution_request", self._on_attribution_request)
            self.event_bus.subscribe("kelly.get_category_multipliers", self._on_get_multipliers)
        
        # Load historical bet data
        await self._load_historical_bets()
        
        # Initial analysis
        await self._run_attribution_analysis()
        
        print("[CLVAttributionAgent] Started with CLV attribution")
        
    async def _on_stop(self) -> None:
        if self._db:
            self._db.close()
        print("[CLVAttributionAgent] Stopped")
        
    async def _run_once(self) -> None:
        """Periodic re-analysis of CLV attribution."""
        await self._load_recent_bets()
        await self._run_attribution_analysis()
        
    async def _load_historical_bets(self) -> None:
        """Load bet history with CLV data from picks table."""
        if not self._db:
            return
            
        cutoff = (datetime.utcnow() - timedelta(days=self._lookback_days)).timestamp()
        
        # Query picks with CLV data
        rows = self._db.execute("""
            SELECT id, event_id, sport, market, outcome, model_prob, implied_prob,
                   edge, entry_price, clv_delta, category_scores, result, ts,
                   commence_time
            FROM picks
            WHERE ts > ? AND paper = 0 AND clv_delta IS NOT NULL
            ORDER BY ts DESC
        """, (cutoff,)).fetchall()
        
        self._bet_history = []
        for row in rows:
            bet = dict(row)
            # Parse category_scores JSON
            try:
                bet["category_scores"] = json.loads(bet["category_scores"]) if bet["category_scores"] else {}
            except (json.JSONDecodeError, TypeError):
                bet["category_scores"] = {}
            self._bet_history.append(bet)
            
        print(f"[CLVAttributionAgent] Loaded {len(self._bet_history)} historical bets with CLV data")
        
    async def _load_recent_bets(self) -> None:
        """Load only recent bets since last analysis."""
        if not self._db or not self._last_analysis:
            await self._load_historical_bets()
            return
            
        cutoff = self._last_analysis.timestamp()
        rows = self._db.execute("""
            SELECT id, event_id, sport, market, outcome, model_prob, implied_prob,
                   edge, entry_price, clv_delta, category_scores, result, ts,
                   commence_time
            FROM picks
            WHERE ts > ? AND paper = 0 AND clv_delta IS NOT NULL
            ORDER BY ts DESC
        """, (cutoff,)).fetchall()
        
        new_bets = 0
        for row in rows:
            bet = dict(row)
            try:
                bet["category_scores"] = json.loads(bet["category_scores"]) if bet["category_scores"] else {}
            except (json.JSONDecodeError, TypeError):
                bet["category_scores"] = {}
            self._bet_history.append(bet)
            new_bets += 1
            
        if new_bets > 0:
            print(f"[CLVAttributionAgent] Loaded {new_bets} new bets")
            
    async def _run_attribution_analysis(self) -> None:
        """Run full CLV attribution analysis."""
        if not self._bet_history:
            print("[CLVAttributionAgent] No bet history for analysis")
            return
            
        self._last_analysis = datetime.utcnow()
        
        # Reset metrics
        self._signal_metrics = {}
        self._category_summaries = {}
        
        # Analyze each bet's CLV by signal category
        for bet in self._bet_history:
            await self._attribute_bet_clv(bet)
            
        # Compute per-signal metrics
        await self._compute_signal_metrics()
        
        # Compute category summaries and Kelly multipliers
        self._compute_category_summaries()
        
        # Check for decay alerts
        await self._check_decay_alerts()
        
        # Publish multipliers
        await self._publish_multipliers()
        
        print(f"[CLVAttributionAgent] Analysis complete: {len(self._signal_metrics)} signals, {len(self._category_summaries)} categories")
        
    async def _attribute_bet_clv(self, bet: Dict) -> None:
        """Attribute a single bet's CLV to its signal categories."""
        clv_delta = bet.get("clv_delta", 0.0)
        if clv_delta == 0:
            return
            
        category_scores = bet.get("category_scores", {})
        if not category_scores:
            return
            
        # Get regime at bet time
        regime = bet.get("regime", "normal")
        
        # Get market type for decay curve modeling
        market_type = bet.get("market", "unknown")
        
        # Get hours to game start (for decay calculation)
        hours_to_game = 0.0
        commence_time = bet.get("commence_time")
        bet_ts = bet.get("ts", 0)
        if commence_time:
            try:
                game_time = datetime.fromisoformat(commence_time.replace('Z', '+00:00'))
                bet_time = datetime.fromtimestamp(bet_ts)
                hours_to_game = (game_time - bet_time).total_seconds() / 3600
            except (ValueError, TypeError):
                pass
                
        # Distribute CLV across categories proportional to their scores
        total_score = sum(category_scores.values())
        if total_score == 0:
            return
            
        for category, score in category_scores.items():
            if category not in self._signal_metrics:
                self._signal_metrics[category] = SignalCLVMetrics(
                    signal_name=category,
                    category=category
                )
                
            metrics = self._signal_metrics[category]
            weight = score / total_score
            attributed_clv = clv_delta * weight
            
            metrics.total_bets += 1
            metrics.total_clv_captured += attributed_clv * 10000  # Convert to bps
            metrics.total_clv_available += abs(attributed_clv) * 10000  # Max possible
            
            # Track regime performance
            if regime not in metrics.regime_performance:
                metrics.regime_performance[regime] = {"captured": 0.0, "bets": 0}
            metrics.regime_performance[regime]["captured"] += attributed_clv * 10000
            metrics.regime_performance[regime]["bets"] += 1
            
            # Track timing (hours to game)
            if hours_to_game > 0:
                # Earlier bets should capture more CLV
                metrics.timing_score += (1.0 / (1.0 + hours_to_game / 24.0)) * weight
                
            # Track magnitude correlation (edge vs CLV)
            edge = bet.get("edge", 0.0)
            if edge != 0:
                metrics.magnitude_correlation += (attributed_clv / edge) * weight if edge != 0 else 0
                
            # Track market-specific decay history
            if hours_to_game > 0:
                market_key = f"{market_type}:{bet.get('sport', 'unknown')}"
                self._market_decay_history[market_key].append((hours_to_game, attributed_clv))
                
                # Keep history bounded
                if len(self._market_decay_history[market_key]) > 1000:
                    self._market_decay_history[market_key] = self._market_decay_history[market_key][-500:]
                
    async def _compute_signal_metrics(self) -> None:
        """Finalize per-signal CLV metrics."""
        for category, metrics in self._signal_metrics.items():
            if metrics.total_bets == 0:
                continue
                
            # Capture rate
            if metrics.total_clv_available > 0:
                metrics.clv_capture_rate = metrics.total_clv_captured / metrics.total_clv_available
                
            # Average CLV per bet
            metrics.avg_clv_per_bet = metrics.total_clv_captured / metrics.total_bets
            
            # CLV decay rate (bps per hour)
            if metrics.timing_score > 0:
                # Approximate: early bets capture more, decay = missed opportunity per hour
                avg_hours_early = 24.0 * (1.0 / max(0.01, metrics.timing_score / metrics.total_bets) - 1.0)
                if avg_hours_early > 0:
                    metrics.clv_decay_bps_per_hour = metrics.avg_clv_per_bet / avg_hours_early
                    
            # Normalize timing score
            metrics.timing_score = metrics.timing_score / metrics.total_bets
            
            # Normalize magnitude correlation
            metrics.magnitude_correlation = metrics.magnitude_correlation / metrics.total_bets
            
            # Normalize regime performance
            for regime, data in metrics.regime_performance.items():
                if data["bets"] > 0:
                    data["capture_rate"] = data["captured"] / (data["bets"] * metrics.avg_clv_per_bet) if metrics.avg_clv_per_bet > 0 else 0
                    
            # --- Decay curve modeling per market type ---
            # Group metrics by market type and fit exponential decay curves
            for market_key, history in self._market_decay_history.items():
                if len(history) >= self._decay_model_update_threshold:
                    # Fit exponential decay: CLV_capture = CLV_0 * exp(-lambda * hours_to_game)
                    # Using log-linear regression: ln(capture_rate) = ln(CLV_0) - lambda * hours
                    hours = [h for h, _ in history]
                    captures = [c for _, c in history]
                    
                    # Filter out zero/negative captures for log
                    valid = [(h, c) for h, c in zip(hours, captures) if c > 0]
                    if len(valid) >= self._decay_model_update_threshold:
                        log_captures = [np.log(c) for _, c in valid]
                        hours_valid = [h for h, _ in valid]
                        
                        # Linear regression: ln(capture) = a - lambda * hours
                        n = len(valid)
                        sum_x = sum(hours_valid)
                        sum_y = sum(log_captures)
                        sum_xy = sum(h * lc for h, lc in zip(hours_valid, log_captures))
                        sum_x2 = sum(h * h for h in hours_valid)
                        
                        denominator = n * sum_x2 - sum_x * sum_x
                        if denominator != 0:
                            lambda_decay = (n * sum_xy - sum_x * sum_y) / denominator
                            # lambda_decay is positive for decay
                            if lambda_decay > 0:
                                self._market_decay_rates[market_key] = lambda_decay
                                
                                # Alert if prop decay > 2.5x game line decay
                                if "player_props" in market_key:
                                    # Find game line decay rates for same sport
                                    sport = market_key.split(":")[-1] if ":" in market_key else "unknown"
                                    game_rates = [r for k, r in self._market_decay_rates.items() 
                                                 if k.startswith("spread:") or k.startswith("total:") or k.startswith("moneyline:")
                                                 and k.endswith(f":{sport}")]
                                    if game_rates:
                                        avg_game_decay = sum(game_rates) / len(game_rates)
                                        if self._market_decay_rates[market_key] > self._prop_decay_alert_multiplier * avg_game_decay:
                                            await self._emit_alert("clv_decay_excessive", {
                                                "category": market_key,
                                                "decay_bps_per_hour": round(self._market_decay_rates[market_key] * 10000, 2),
                                                "threshold": round(self._prop_decay_alert_multiplier * avg_game_decay * 10000, 2),
                                                "capture_rate": 0.0,  # Will be filled by category metrics
                                                "avg_decay_bps_per_bet": 0.0
                                            })
                
    def _compute_category_summaries(self) -> None:
        """Aggregate signal metrics into category summaries for Kelly multipliers."""
        for category, metrics in self._signal_metrics.items():
            if metrics.total_bets < self._min_bets_per_signal:
                continue
                
            summary = CategoryCLVSummary(category=category)
            summary.signals.append(metrics.signal_name)
            summary.total_bets = metrics.total_bets
            summary.weighted_capture_rate = metrics.clv_capture_rate
            summary.avg_decay_bps_per_hour = metrics.clv_decay_bps_per_hour
            
            # Compute Kelly multiplier based on CLV capture rate
            # Higher capture rate -> higher multiplier (capped)
            if metrics.clv_capture_rate >= self._min_capture_rate:
                # Scale multiplier: 1.0 at min_capture_rate, up to cap at 1.0 capture
                capture_above_min = max(0, metrics.clv_capture_rate - self._min_capture_rate)
                max_above_min = 1.0 - self._min_capture_rate
                if max_above_min > 0:
                    scale = capture_above_min / max_above_min
                    multiplier = 1.0 + scale * (self._kelly_multiplier_cap - 1.0)
                else:
                    multiplier = 1.0
            else:
                # Below minimum: reduce multiplier towards floor
                scale = metrics.clv_capture_rate / max(0.01, self._min_capture_rate)
                multiplier = self._kelly_multiplier_floor + (1.0 - self._kelly_multiplier_floor) * scale
                
            summary.kelly_multiplier = max(self._kelly_multiplier_floor, 
                                           min(self._kelly_multiplier_cap, multiplier))
            self._category_summaries[category] = summary
            
    async def _check_decay_alerts(self) -> None:
        """Check for excessive CLV decay and alert."""
        for category, metrics in self._signal_metrics.items():
            if metrics.clv_decay_bps_per_hour > self._decay_alert_threshold:
                await self._emit_alert("clv_decay_excessive", {
                    "category": category,
                    "decay_bps_per_hour": round(metrics.clv_decay_bps_per_hour, 2),
                    "threshold": self._decay_alert_threshold,
                    "capture_rate": round(metrics.clv_capture_rate, 4),
                    "avg_decay_bps_per_bet": round(metrics.avg_clv_per_bet, 2)
                })
                
    async def _publish_multipliers(self) -> None:
        """Publish category multipliers for Kelly sizing."""
        if not self.event_bus:
            return
            
        multipliers = {}
        decay_adjustments = {}
        
        for category, summary in self._category_summaries.items():
            # Base multiplier from CLV capture rate
            base_multiplier = summary.kelly_multiplier
            
            # Adjust for market decay rates
            # Higher decay -> lower Kelly weight (more uncertainty)
            market_decay = 0.0
            sport = "unknown"
            for market_key, decay_rate in self._market_decay_rates.items():
                if category.lower() in market_key.lower() or market_key.endswith(f":{sport}"):
                    market_decay = decay_rate
                    sport = market_key.split(":")[-1] if ":" in market_key else "unknown"
                    break
            
            # Adjust multiplier: higher decay reduces confidence
            # decay_adjustment = exp(-decay * scaling_factor)
            if market_decay > 0:
                decay_adjustment = np.exp(-market_decay * 1000)  # Scale factor
                adjusted_multiplier = base_multiplier * decay_adjustment
            else:
                adjusted_multiplier = base_multiplier
                
            multipliers[category] = max(self._kelly_multiplier_floor, 
                                        min(self._kelly_multiplier_cap, adjusted_multiplier))
            decay_adjustments[category] = {
                "base_multiplier": round(base_multiplier, 4),
                "adjusted_multiplier": round(multipliers[category], 4),
                "market_decay_rate": round(market_decay, 6),
                "decay_adjustment": round(decay_adjustment if market_decay > 0 else 1.0, 4)
            }
            
        if multipliers:
            await self.event_bus.publish("kelly.category_multipliers", {
                "multipliers": multipliers,
                "decay_adjustments": decay_adjustments,
                "source": "clv_attribution",
                "timestamp": datetime.utcnow().isoformat(),
                "lookback_days": self._lookback_days,
                "total_bets_analyzed": len(self._bet_history)
            })
            
        # Also publish individual signal metrics for monitoring
        await self.event_bus.publish("clv.attribution_complete", {
            "signal_metrics": {k: v.to_dict() for k, v in self._signal_metrics.items()},
            "category_summaries": {k: v.to_dict() for k, v in self._category_summaries.items()},
            "market_decay_rates": {k: round(v, 6) for k, v in self._market_decay_rates.items()},
            "timestamp": datetime.utcnow().isoformat()
        })
        
    # Event handlers
    async def _on_gates_result(self, event: Event) -> None:
        """Track bets that pass gates for CLV attribution."""
        data = event.data
        picks = data.get("passed", [])
        for pick in picks:
            # The pick carries category_scores from gates
            pass
            
    async def _on_pick_graded(self, event: Event) -> None:
        """Handle graded pick with final CLV."""
        data = event.data
        # This is called after game result - CLV is now final
        # Could trigger immediate re-analysis
        pass
        
    async def _on_attribution_request(self, event: Event) -> None:
        """Handle explicit attribution request."""
        await self._run_attribution_analysis()
        
    async def _on_get_multipliers(self, event: Event) -> None:
        """Return current category multipliers."""
        if not self.event_bus:
            return
            
        multipliers = {cat: summary.kelly_multiplier 
                      for cat, summary in self._category_summaries.items()}
        
        await self.event_bus.publish("kelly.category_multipliers_result", {
            "multipliers": multipliers,
            "timestamp": datetime.utcnow().isoformat()
        })
        
    async def _emit_alert(self, alert_type: str, data: Dict) -> None:
        """Emit alert via event bus."""
        if not self.event_bus:
            return
        # For decay alerts, publish to specific topic that orchestrator subscribes to
        if alert_type == "clv_decay_excessive":
            await self.event_bus.publish("clv.decay_alert", {
                "agent": "clv_attribution",
                "type": alert_type,
                "severity": "warning",
                "data": data,
                "timestamp": datetime.utcnow().isoformat()
            })
        else:
            await self.event_bus.publish("agent.alert", {
                "agent": "clv_attribution",
                "type": alert_type,
                "severity": "warning",
                "data": data,
                "timestamp": datetime.utcnow().isoformat()
            })


async def create_clv_attribution_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> CLVAttributionAgent:
    """Create and start CLV Attribution agent."""
    if config is None:
        config = AgentConfig(
            name="clv_attribution",
            interval_seconds=3600,  # Run hourly
            enabled=True,
            config={
                "lookback_days": 30,
                "min_bets_per_signal": 20,
                "decay_alert_bps_per_hour": 5.0,
                "min_capture_rate": 0.3,
                "kelly_multiplier_cap": 1.5,
                "kelly_multiplier_floor": 0.5
            }
        )
    agent = CLVAttributionAgent(config, event_bus)
    await agent._on_start()
    return agent