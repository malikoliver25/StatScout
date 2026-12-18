"""
SignalAttributionAgent - Signal-level ablation and attribution framework.

Connects signal performance to P&L attribution:
- Signal ablation studies (what happens when signal X is removed?)
- Signal contribution to P&L (edge capture, sizing, timing)
- Signal correlation analysis (redundant/overlapping signals)
- Signal stability monitoring (drift detection per signal)
- Automatic signal weight optimization based on attribution
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import json
import uuid
import math
import statistics
from collections import defaultdict

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class AblationType(str, Enum):
    """Types of ablation studies."""
    SIGNAL_REMOVAL = "signal_removal"      # Remove one signal at a time
    SIGNAL_GROUP = "signal_group"          # Remove group of signals
    SIGNAL_WEIGHT = "signal_weight"        # Vary signal weight
    SIGNAL_CORRELATION = "signal_correlation"  # Test correlated signals


@dataclass
class SignalAblationResult:
    """Result of a signal ablation study."""
    signal_name: str
    ablation_type: AblationType
    baseline_pnl: float
    ablated_pnl: float
    pnl_delta: float  # baseline - ablated (positive = signal adds value)
    pnl_pct_change: float
    sharpe_delta: float
    max_dd_delta: float
    win_rate_delta: float
    edge_capture_delta: float
    bets_affected: int
    confidence: float
    computed_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SignalAttribution:
    """Attribution of P&L to individual signals."""
    signal_name: str
    period_start: datetime
    period_end: datetime
    total_pnl: float
    signal_contribution: float  # P&L attributable to this signal
    edge_capture: float  # How much edge this signal captures
    sizing_contribution: float  # Contribution via Kelly sizing
    timing_contribution: float  # Contribution via bet timing
    correlation_penalty: float  # Penalty for correlation with other signals
    net_contribution: float  # Net P&L after penalties
    win_rate: float
    avg_edge: float
    bets_count: int
    sharpe_ratio: float
    information_ratio: float
    max_drawdown: float
    correlation_with_others: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SignalCorrelation:
    """Correlation between two signals."""
    signal_a: str
    signal_b: str
    correlation: float  # -1 to 1
    overlap_bets: int  # Number of bets where both signals fired
    pnl_correlation: float  # P&L correlation
    redundancy_score: float  # 0-1, higher = more redundant
    recommended_action: str  # "keep_both", "merge", "drop_weaker"


class SignalAttributionAgent(BaseAgent):
    """
    Signal-level ablation and attribution framework.
    
    Responsibilities:
    - Run periodic signal ablation studies
    - Attribute P&L to individual signals (Brinson-style adapted for signals)
    - Detect redundant/correlated signals
    - Monitor signal stability and drift
    - Auto-optimize signal weights based on attribution
    - Publish signal weights for Kelly sizing and gate adjustments
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self._db = None
        self._bet_history: List[Dict] = []
        self._signal_weights: Dict[str, float] = {}
        self._signal_performance: Dict[str, Dict] = {}
        self._ablation_results: List[Dict] = []
        self._attribution_results: List[Dict] = []
        self._signal_correlations: List[Dict] = []
        
    async def _on_start(self) -> None:
        """Initialize signal attribution agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._create_tables()
        await self._load_historical_data()
        
        # Initialize model selector for champion model queries
        self._model_selector = None
        try:
            from .model_selector import get_model_selector
            self._model_selector = await get_model_selector(self.event_bus)
        except Exception as e:
            print(f"[SignalAttributionAgent] Model selector not available: {e}")
        
        if self.event_bus:
            self.event_bus.subscribe("signal_attribution.run_ablation", self._on_run_ablation)
            self.event_bus.subscribe("signal_attribution.run_attribution", self._on_run_attribution)
            self.event_bus.subscribe("signal_attribution.get_weights", self._on_get_weights)
            self.event_bus.subscribe("signal_attribution.get_correlations", self._on_get_correlations)
            self.event_bus.subscribe("score.game.request", self._on_score_game_request)
            
        print("[SignalAttributionAgent] Started")
    
    async def _on_score_game_request(self, event: Event) -> None:
        """Score a game using the unified signal-based approach (replaces engine/score.py)."""
        print(f"[SignalAttribution] Received score.game.request: {event.data}")
        game = event.data.get("game", {})
        ctx = event.data.get("ctx", {})
        db = self._db
        
        # Compute category scores using signal registry (replaces engine/score.py category_scores)
        scores = await self._compute_category_scores(game, ctx, db)
        
        # Publish result
        if self.event_bus:
            print(f"[SignalAttribution] Publishing score.game.response for {event.data.get('request_id')}")
            await self.event_bus.publish("score.game.response", {
                "request_id": event.data.get("request_id"),
                "game_id": game.get("id"),
                "category_scores": scores,
                "model_prob": self._aggregate_to_model_prob(scores),
            })
        else:
            print(f"[SignalAttribution] No event_bus!")
    
    async def _compute_category_scores(self, game: dict, ctx: dict, db) -> dict:
        """Compute category scores from signals (replaces engine/score.py category_scores)."""
        from statscout.signals.registry import SIGNAL_REGISTRY
        from statscout.engine.adaptive_weights import _detect_regime, get_active_features
        
        # Categories
        categories = ["matchup", "context", "roster_news", "market_clv"]
        scores = {c: 0.5 for c in categories}  # neutral default
        
        # Regime detection
        _regime_game = {**game, "commence_time": game.get("commence_time") or game.get("_ev_commence_time")}
        regime = _detect_regime(_regime_game)
        active_features = get_active_features(regime)
        
        # Signal accumulators per category
        signal_sums = {c: 0.0 for c in categories}
        
        # Run all signals
        try:
            signal_results = SIGNAL_REGISTRY.compute_all(game, ctx, db)
            for signal_name, result in signal_results.items():
                signal_obj = SIGNAL_REGISTRY.get(signal_name)
                if signal_obj and result:
                    cat = getattr(signal_obj, "category", "matchup")
                    val = getattr(result, "value", 0)
                    if cat in signal_sums:
                        signal_sums[cat] += val * getattr(signal_obj, "weight", 1.0)
        except Exception as e:
            print(f"[SignalAttribution] Signal computation error: {e}")
        
        # Query model selector for champion model baseline (if available)
        model_prob_boost = 0.0
        if self._model_selector:
            try:
                sport = game.get("sport", "")
                market = game.get("market", "h2h")
                features = self._prepare_model_features(game, ctx)
                pred = await self._model_selector.predict(sport, market, features)
                if pred:
                    model_prob_boost = (pred.probability - 0.5) * 0.2  # 20% weight to model
            except Exception:
                pass
        
        # Apply regime-aware adjustments (from engine/score.py)
        # Early season adjustments
        if active_features.get("preseason_ratings") and not game.get("ratings"):
            scores["matchup"] *= 0.7
        if active_features.get("market_moves"):
            scores["context"] *= 1.2
            scores["market_clv"] *= 1.25
        if active_features.get("team_form") and game.get("team_history"):
            scores["matchup"] *= 1.1
        if active_features.get("playoff_experience"):
            scores["matchup"] *= 1.15
            scores["context"] *= 1.1
            scores["market_clv"] *= 0.8
        if active_features.get("injury_reports"):
            scores["roster_news"] *= 1.3
        if active_features.get("load_management"):
            scores["roster_news"] *= 1.2
        if active_features.get("clutch_performance"):
            scores["context"] *= 1.15
            scores["matchup"] *= 1.1
        if active_features.get("depth_chart_changes"):
            scores["roster_news"] *= 1.2
        if active_features.get("rest_management"):
            scores["context"] *= 1.15
        
        # Apply signal sums to base scores
        for cat in categories:
            scores[cat] += signal_sums.get(cat, 0.0)
            # Clamp to reasonable range
            scores[cat] = max(0.1, min(0.9, scores[cat]))
        
        # Apply model probability boost
        if model_prob_boost != 0:
            # Distribute boost across categories proportionally
            total_weight = sum(scores.values())
            for cat in categories:
                scores[cat] += model_prob_boost * (scores[cat] / total_weight)
                scores[cat] = max(0.1, min(0.9, scores[cat]))
        
        return scores
    
    def _prepare_model_features(self, game: dict, ctx: dict) -> dict:
        """Prepare feature vector for model inference."""
        return {
            "sport": game.get("sport", ""),
            "market": game.get("market", "h2h"),
            "side": game.get("side", ""),
            "line": game.get("line", 0.0),
            "price": game.get("price", -110),
            "implied": 1.0 / (1.0 + 10**(-game.get("price", -110) / 100)) if game.get("price", 0) < 0 else game.get("price", 100) / (game.get("price", 100) + 100),
            **ctx,
        }
    
    def _aggregate_to_model_prob(self, category_scores: dict) -> float:
        """Aggregate category scores to model probability."""
        # Weights from engine/score.py (category weights)
        weights = {
            "matchup": 0.25,
            "context": 0.25,
            "roster_news": 0.20,
            "market_clv": 0.30,
        }
        prob = sum(category_scores[cat] * weights[cat] for cat in weights)
        return max(0.05, min(0.95, prob))
        
    async def _create_tables(self) -> None:
        """Create database tables for signal attribution."""
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS signal_ablation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_name TEXT NOT NULL,
                ablation_type TEXT NOT NULL,
                baseline_pnl REAL,
                ablated_pnl REAL,
                pnl_delta REAL,
                pnl_pct_change REAL,
                sharpe_delta REAL,
                max_dd_delta REAL,
                win_rate_delta REAL,
                edge_capture_delta REAL,
                bets_affected INTEGER,
                confidence REAL,
                computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT
            )
        """)
        
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS signal_attributions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_name TEXT NOT NULL,
                period_start TIMESTAMP NOT NULL,
                period_end TIMESTAMP NOT NULL,
                total_pnl REAL,
                signal_contribution REAL,
                edge_capture REAL,
                sizing_contribution REAL,
                timing_contribution REAL,
                correlation_penalty REAL,
                net_contribution REAL,
                win_rate REAL,
                avg_edge REAL,
                bets_count INTEGER,
                sharpe_ratio REAL,
                information_ratio REAL,
                max_drawdown REAL,
                correlation_with_others TEXT,
                metadata TEXT
            )
        """)
        
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS signal_correlations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_a TEXT NOT NULL,
                signal_b TEXT NOT NULL,
                correlation REAL,
                overlap_bets INTEGER,
                pnl_correlation REAL,
                redundancy_score REAL,
                recommended_action TEXT,
                computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_ablation_signal ON signal_ablation_results(signal_name)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_attribution_signal ON signal_attributions(signal_name)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_correlation_signals ON signal_correlations(signal_a, signal_b)
        """)
        self._db.commit()
        
    async def _load_historical_data(self) -> None:
        """Load historical bet data for attribution."""
        self._db = dbmod.connect()
        rows = self._db.execute("""
            SELECT event_id, sport, market, side_role, model_prob, implied_prob, edge,
                   ev_per_unit, kelly_frac, stake, units, result,
                   model_version, category_scores, sport, clv_delta,
                   commence_time, win_prob, live
            FROM picks
            WHERE result IS NOT NULL
            AND paper = 0
            AND commence_time >= date('now', '-90 days')
            ORDER BY commence_time
        """).fetchall()
        
        self._bet_history = []
        for row in rows:
            # Parse category scores
            cat_scores = {}
            if row["category_scores"]:
                try:
                    cat_scores = json.loads(row["category_scores"])
                except:
                    pass
                    
            self._bet_history.append({
                "event_id": row["event_id"],
                "sport": row["sport"],
                "market": row["market"],
                "side": row["side_role"],
                "model_prob": row["model_prob"],
                "implied_prob": row["implied_prob"],
                "edge": row["edge"],
                "ev_per_unit": row["ev_per_unit"],
                "kelly_frac": row["kelly_frac"],
                "stake": row["stake"],
                "units": row["units"],
                "result": row["result"],
                "pnl": row["units"] if row["result"] == "win" else (-row["units"] if row["result"] == "loss" else 0),
                "category_scores": cat_scores,
                "clv_delta": row["clv_delta"],
                "model_version": row["model_version"],
                "commence_time": row["commence_time"],
                "win_prob": row["win_prob"],
                "live": row["live"],
            })
            
        print(f"[SignalAttributionAgent] Loaded {len(self._bet_history)} historical bets")
        
    async def _on_stop(self) -> None:
        pass
    
    async def _run_once(self) -> None:
        """Periodic attribution update."""
        if len(self._bet_history) >= 30:
            await self._run_full_attribution()
            await self._run_ablation_studies()
            await self._compute_signal_correlations()
            await self._optimize_signal_weights()
            await self._compute_and_publish_kelly_multipliers()
    # ============================================================
    # Core Attribution Methods
    # ============================================================
    
    async def _run_full_attribution(self) -> None:
        """Run Brinson-style attribution for all signals."""
        if not self._bet_history:
            return
            
        # Group bets by signal
        signal_bets = self._group_bets_by_signal()
        
        for signal_name, bets in signal_bets.items():
            if len(bets) < 10:
                continue
                
            attribution = self._compute_signal_attribution(signal_name, bets)
            if attribution:
                self._attribution_results.append(attribution)
                await self._save_attribution(attribution)
                
    def _group_bets_by_signal(self) -> Dict[str, List[Dict]]:
        """Group bets by which signals fired on them."""
        signal_bets = defaultdict(list)
        
        for bet in self._bet_history:
            cat_scores = bet.get("category_scores", {})
            for signal_name, score in cat_scores.items():
                if score > 0:
                    signal_bets[signal_name].append(bet)
                    
        return dict(signal_bets)
    
    def _compute_signal_attribution(self, signal_name: str, bets: List[Dict]) -> Optional[Dict]:
        """Compute Brinson-style attribution for a signal."""
        if len(bets) < 10:
            return None
            
        # Filter out None PnL
        valid_bets = [b for b in bets if b.get("pnl") is not None]
        if len(valid_bets) < 10:
            return None
            
        total_pnl = sum(b.get("pnl", 0) for b in valid_bets)
        total_units = sum(b.get("units", 0) for b in valid_bets)
        total_edge = sum(b.get("edge", 0) for b in valid_bets)
        
        # Edge capture: actual PnL vs expected from edge
        expected_pnl = sum(b.get("edge", 0) * b.get("units", 0) for b in valid_bets)
        edge_capture = total_pnl / expected_pnl if expected_pnl != 0 else 0
        
        # Sizing contribution: Kelly vs fixed
        kelly_units = sum(b.get("kelly_frac", 0) * 100 for b in valid_bets)  # Simplified
        actual_units = sum(b.get("units", 0) for b in valid_bets)
        sizing_contribution = (actual_units / max(kelly_units, 0.001) - 1) * 0.1  # Simplified
        
        # Timing contribution: CLV capture
        clv_values = [b.get("clv_delta", 0) for b in valid_bets if b.get("clv_delta") is not None]
        timing_contribution = statistics.mean(clv_values) if clv_values else 0
        
        # Correlation penalty
        correlation_penalty = self._compute_correlation_penalty(valid_bets)
        
        # Net contribution
        net_contribution = total_pnl * (1 - correlation_penalty)
        
        # Win rate
        wins = sum(1 for b in valid_bets if b.get("result") == 1)
        win_rate = wins / len(valid_bets) if valid_bets else 0
        
        # Average edge
        avg_edge = sum(b.get("edge", 0) for b in valid_bets) / len(valid_bets)
        
        # Sharpe ratio
        pnl_values = [b.get("pnl", 0) for b in valid_bets]
        sharpe = statistics.mean(pnl_values) / max(statistics.stdev(pnl_values), 0.001) if len(pnl_values) > 1 else 0
        
        # Information ratio
        info_ratio = total_pnl / max(statistics.stdev(pnl_values), 0.001) if len(pnl_values) > 1 else 0
        
        # Max drawdown
        cum_pnl = 0
        peak = 0
        max_dd = 0
        for b in valid_bets:
            cum_pnl += b.get("pnl", 0)
            if cum_pnl > peak:
                peak = cum_pnl
            dd = peak - cum_pnl
            max_dd = max(max_dd, dd)
            
        return {
            "signal_name": "signal",  # Will be set by caller
            "total_pnl": total_pnl,
            "signal_contribution": total_pnl,  # All PnL attributed to signal
            "edge_capture": edge_capture,
            "sizing_contribution": sizing_contribution,
            "timing_contribution": timing_contribution,
            "correlation_penalty": correlation_penalty,
            "net_contribution": net_contribution,
            "win_rate": win_rate,
            "avg_edge": sum(b.get("edge", 0) for b in valid_bets) / len(valid_bets),
            "bets_count": len(valid_bets),
            "sharpe_ratio": sharpe,
            "information_ratio": info_ratio,
            "max_drawdown": max_dd,
            "correlation_with_others": {},  # Filled later
        }
    
    def _compute_correlation_penalty(self, bets: List[Dict]) -> float:
        """Compute correlation penalty based on signal overlap."""
        # Simplified: check if bets have overlapping signals
        all_signals = []
        for b in bets:
            cat_scores = b.get("category_scores", {})
            active = [s for s, v in cat_scores.items() if v > 0]
            all_signals.extend(active)
            
        if not all_signals:
            return 0.0
            
        # Count unique signals vs total
        unique = len(set(all_signals))
        total = len(all_signals)
        overlap = 1 - (unique / max(total, 1))
        return min(0.3, overlap * 0.5)  # Max 30% penalty
    
    async def _run_ablation_studies(self) -> None:
        """Run signal ablation studies."""
        if len(self._bet_history) < 50:
            return
            
        signal_names = set()
        for bet in self._bet_history:
            cat_scores = bet.get("category_scores", {})
            for signal_name in cat_scores.keys():
                signal_names.add(signal_name)
                
        for signal_name in signal_names:
            result = await self._run_signal_ablation(signal_name)
            if result:
                self._ablation_results.append(result)
                await self._save_ablation_result(result)
                
    async def _run_signal_ablation(self, signal_name: str) -> Optional[Dict]:
        """Run ablation study for a single signal."""
        # Split bets into those with and without the signal
        with_signal = []
        without_signal = []
        
        for bet in self._bet_history:
            cat_scores = bet.get("category_scores", {})
            if cat_scores.get(signal_name, 0) > 0:
                with_signal.append(bet)
            else:
                without_signal.append(bet)
                
        if len(with_signal) < 10 or len(without_signal) < 10:
            return None
            
        # Baseline: all bets
        all_bets = self._bet_history
        baseline_pnl = sum(b.get("pnl", 0) for b in all_bets if b.get("pnl") is not None)
        
        # Ablated: remove bets where signal fired
        ablated_bets = without_signal
        ablated_pnl = sum(b.get("pnl", 0) for b in ablated_bets if b.get("pnl") is not None)
        
        # Normalize by bet count
        baseline_per_bet = baseline_pnl / len(all_bets) if all_bets else 0
        ablated_per_bet = ablated_pnl / len(ablated_bets) if ablated_bets else 0
        
        pnl_delta = baseline_per_bet - ablated_per_bet
        pnl_pct_change = pnl_delta / abs(baseline_per_bet) if baseline_per_bet != 0 else 0
        
        # Sharpe and drawdown
        all_pnls = [b.get("pnl", 0) for b in all_bets if b.get("pnl") is not None]
        ablated_pnls = [b.get("pnl", 0) for b in ablated_bets if b.get("pnl") is not None]
        
        def calc_sharpe(pnls):
            if len(pnls) < 2:
                return 0
            return statistics.mean(pnls) / max(statistics.stdev(pnls), 0.001)
            
        def calc_max_dd(pnls):
            cum = 0
            peak = 0
            max_dd = 0
            for p in pnls:
                cum += p
                peak = max(peak, cum)
                max_dd = max(max_dd, peak - cum)
            return max_dd
            
        sharpe_delta = calc_sharpe(all_pnls) - calc_sharpe(ablated_pnls)
        max_dd_delta = calc_max_dd(all_pnls) - calc_max_dd(ablated_pnls)
        
        # Win rate
        all_wins = sum(1 for b in all_bets if b.get("result") == 1)
        ablated_wins = sum(1 for b in ablated_bets if b.get("result") == 1)
        win_rate_delta = (all_wins / len(all_bets)) - (ablated_wins / len(ablated_bets))
        
        # Edge capture
        all_edge = sum(b.get("edge", 0) for b in all_bets)
        ablated_edge = sum(b.get("edge", 0) for b in ablated_bets)
        edge_capture_delta = (all_edge / len(all_bets)) - (ablated_edge / len(ablated_bets))
        
        # Confidence based on sample size
        confidence = min(0.95, 0.5 + len(with_signal) / 100)
        
        return {
            "signal_name": signal_name,
            "ablation_type": "signal_removal",
            "baseline_pnl": baseline_pnl,
            "ablated_pnl": ablated_pnl,
            "pnl_delta": pnl_delta,
            "pnl_pct_change": pnl_pct_change,
            "sharpe_delta": sharpe_delta,
            "max_dd_delta": max_dd_delta,
            "win_rate_delta": win_rate_delta,
            "edge_capture_delta": edge_capture_delta,
            "bets_affected": len(with_signal),
            "confidence": confidence,
            "computed_at": datetime.utcnow().isoformat(),
            "metadata": {
                "with_signal_bets": len(with_signal),
                "without_signal_bets": len(without_signal),
            }
        }
    
    async def _compute_signal_correlations(self) -> None:
        """Compute correlations between signals."""
        if len(self._bet_history) < 50:
            return
            
        signal_names = set()
        for bet in self._bet_history:
            cat_scores = bet.get("category_scores", {})
            for signal_name in cat_scores.keys():
                signal_names.add(signal_name)
                
        signal_list = list(signal_names)
        if len(signal_list) < 2:
            return
            
        for i, sig_a in enumerate(signal_list):
            for sig_b in signal_list[i+1:]:
                correlation = self._compute_signal_pair_correlation(sig_a, sig_b)
                if correlation:
                    self._signal_correlations.append(correlation)
                    await self._save_correlation(correlation)
                    
    def _compute_signal_pair_correlation(self, sig_a: str, sig_b: str) -> Optional[Dict]:
        """Compute correlation between two signals."""
        # Collect bets where each signal fired
        a_pnls = []
        b_pnls = []
        overlap_pnls = []
        a_only_pnls = []
        b_only_pnls = []
        
        for bet in self._bet_history:
            cat_scores = bet.get("category_scores", {})
            a_fired = cat_scores.get(sig_a, 0) > 0
            b_fired = cat_scores.get(sig_b, 0) > 0
            
            pnl = bet.get("pnl")
            if pnl is None:
                continue
                
            if a_fired and b_fired:
                overlap_pnls.append(pnl)
                a_pnls.append(pnl)
                b_pnls.append(pnl)
            elif a_fired:
                a_only_pnls.append(pnl)
                a_pnls.append(pnl)
            elif b_fired:
                b_only_pnls.append(pnl)
                b_pnls.append(pnl)
                
        if len(a_pnls) < 10 or len(b_pnls) < 10:
            return None
            
        # Correlation
        try:
            corr = statistics.correlation(a_pnls, b_pnls)
        except:
            return None
            
        # Redundancy score
        overlap_ratio = len(overlap_pnls) / max(len(a_pnls), len(b_pnls))
        
        # Recommendation
        if abs(corr) > 0.7 and overlap_ratio > 0.5:
            action = "merge_or_drop_weaker"
        elif abs(corr) > 0.5:
            action = "monitor"
        else:
            action = "keep_both"
            
        return {
            "signal_a": sig_a,
            "signal_b": sig_b,
            "correlation": corr,
            "overlap_bets": len(overlap_pnls),
            "pnl_correlation": corr,
            "redundancy_score": overlap_ratio,
            "recommended_action": action,
        }
    
    async def _optimize_signal_weights(self) -> None:
        """Optimize signal weights based on attribution results."""
        if not self._attribution_results:
            return
            
        # Simple weight optimization: weight proportional to net contribution
        total_contribution = sum(a.get("net_contribution", 0) for a in self._attribution_results)
        if total_contribution <= 0:
            return
            
        new_weights = {}
        for attr in self._attribution_results:
            signal = attr.get("signal_name", "")
            contribution = attr.get("net_contribution", 0)
            weight = max(0, contribution / total_contribution)
            new_weights[signal] = weight
            
        # Blend with existing weights (momentum)
        for signal, new_weight in new_weights.items():
            old_weight = self._signal_weights.get(signal, 1.0 / len(new_weights))
            self._signal_weights[signal] = 0.7 * old_weight + 0.3 * new_weight
            
        # Normalize
        total = sum(self._signal_weights.values())
        if total > 0:
            for k in self._signal_weights:
                self._signal_weights[k] /= total
                
        # Publish updated weights
        await self.event_bus.publish("signal_weights.updated", {
            "weights": self._signal_weights,
            "updated_at": datetime.utcnow().isoformat(),
        })
        
        # Save to database
        await self._save_weights()
    
    async def _compute_and_publish_kelly_multipliers(self) -> None:
        """Compute Kelly multipliers from CLV capture rates per category and publish for KellySizingAgent."""
        if not self._bet_history:
            return
        
        # Compute CLV capture rates per category (matchup, context, roster_news, market_clv)
        categories = ["matchup", "context", "roster_news", "market_clv"]
        category_clv = {cat: [] for cat in categories}
        
        for bet in self._bet_history:
            clv_delta = bet.get("clv_delta")
            if clv_delta is None:
                continue
            
            cat_scores = bet.get("category_scores", {})
            for cat in categories:
                if cat in cat_scores and cat_scores[cat] > 0:
                    category_clv[cat].append(clv_delta)
        
        multipliers = {}
        for cat in categories:
            clv_values = category_clv[cat]
            if len(clv_values) < 20:  # Minimum samples for reliable estimate
                multipliers[cat] = 1.0
                continue
            
            avg_clv = statistics.mean(clv_values)
            capture_rate = sum(1 for v in clv_values if v > 0) / len(clv_values)
            
            # Adjust multiplier based on CLV capture performance
            if avg_clv > 0.005 and capture_rate > 0.55:
                # Positive CLV: boost weight up to 1.25x
                multiplier = 1.0 + min(0.25, avg_clv * 10)
            elif avg_clv < -0.005 or capture_rate < 0.45:
                # Negative CLV: reduce weight down to 0.75x
                multiplier = 1.0 - min(0.25, abs(avg_clv) * 10)
            else:
                multiplier = 1.0
            
            # Clamp to reasonable bounds
            multiplier = max(0.75, min(1.25, multiplier))
            multipliers[cat] = multiplier
        
        # Publish multipliers for KellySizingAgent
        if multipliers:
            await self.event_bus.publish("kelly.category_multipliers", {
                "multipliers": multipliers,
                "source": "signal_attribution_clv",
                "timestamp": datetime.utcnow().isoformat()
            })
            
            # Also publish individual category updates for granular consumption
            for cat, mult in multipliers.items():
                if mult != 1.0:
                    await self.event_bus.publish("kelly.category_multiplier_updated", {
                        "category": cat,
                        "multiplier": mult,
                        "source": "signal_attribution_clv",
                        "timestamp": datetime.utcnow().isoformat()
                    })
    
    # ============================================================
    # Database Operations
    # ============================================================
    
    async def _save_ablation_result(self, result: Dict) -> None:
        """Save ablation result to database."""
        self._db.execute("""
            INSERT INTO signal_ablation_results
            (signal_name, ablation_type, baseline_pnl, ablated_pnl, pnl_delta,
             pnl_pct_change, sharpe_delta, max_dd_delta, win_rate_delta,
             edge_capture_delta, bets_affected, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result["signal_name"],
            result["ablation_type"],
            result["baseline_pnl"],
            result["ablated_pnl"],
            result["pnl_delta"],
            result["pnl_pct_change"],
            result["sharpe_delta"],
            result["max_dd_delta"],
            result["win_rate_delta"],
            result["edge_capture_delta"],
            result["bets_affected"],
            result["confidence"],
            json.dumps(result.get("metadata", {})),
        ))
        self._db.commit()
        
    async def _save_attribution(self, attribution: Dict) -> None:
        """Save attribution to database."""
        self._db.execute("""
            INSERT INTO signal_attributions
            (signal_name, period_start, period_end, total_pnl, signal_contribution,
             edge_capture, sizing_contribution, timing_contribution,
             correlation_penalty, net_contribution, win_rate, avg_edge,
             bets_count, sharpe_ratio, information_ratio, max_drawdown,
             correlation_with_others, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            attribution.get("signal_name"),
            attribution.get("period_start"),
            attribution.get("period_end"),
            attribution.get("total_pnl"),
            attribution.get("signal_contribution"),
            attribution.get("edge_capture"),
            attribution.get("sizing_contribution"),
            attribution.get("timing_contribution"),
            attribution.get("correlation_penalty"),
            attribution.get("net_contribution"),
            attribution.get("win_rate"),
            attribution.get("avg_edge"),
            attribution.get("bets_count"),
            attribution.get("sharpe_ratio"),
            attribution.get("information_ratio"),
            attribution.get("max_drawdown"),
            json.dumps(attribution.get("correlation_with_others", {})),
            json.dumps(attribution.get("metadata", {})),
        ))
        self._db.commit()
        
    async def _save_correlation(self, correlation: Dict) -> None:
        """Save correlation to database."""
        self._db.execute("""
            INSERT INTO signal_correlations
            (signal_a, signal_b, correlation, overlap_bets, pnl_correlation,
             redundancy_score, recommended_action)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            correlation["signal_a"],
            correlation["signal_b"],
            correlation["correlation"],
            correlation["overlap_bets"],
            correlation["pnl_correlation"],
            correlation["redundancy_score"],
            correlation["recommended_action"],
        ))
        self._db.commit()
        
    async def _save_weights(self) -> None:
        """Save signal weights to database."""
        # Could store in meta table or separate config
        self._db.execute("""
            INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)
        """, ("signal_weights", json.dumps(self._signal_weights)))
        self._db.commit()
        
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_run_ablation(self, event: Event) -> None:
        """Run ablation study for specific signal."""
        signal_name = event.data.get("signal_name")
        if signal_name:
            result = await self._run_signal_ablation(signal_name)
            if result:
                await self.event_bus.publish("signal_attribution.ablation_result", result)
                
    async def _on_run_attribution(self, event: Event) -> None:
        """Run full attribution."""
        await self._run_full_attribution()
        await self.event_bus.publish("signal_attribution.attribution_complete", {
            "results": self._attribution_results[-10:] if self._attribution_results else []
        })
        
    async def _on_get_weights(self, event: Event) -> None:
        """Get current signal weights."""
        await self.event_bus.publish("signal_attribution.weights", {
            "weights": self._signal_weights,
        })
        
    async def _on_get_correlations(self, event: Event) -> None:
        """Get signal correlations."""
        await self.event_bus.publish("signal_attribution.correlations", {
            "correlations": self._signal_correlations[-50:] if self._signal_correlations else []
        })
        
    async def _on_injury_impact_computed(self, event: Event) -> None:
        """Refresh attribution when injury impact changes."""
        # Invalidate relevant signal attributions
        pass


async def create_signal_attribution_agent(config: AgentConfig = None, event_bus: EventBus = None) -> SignalAttributionAgent:
    """Create and start SignalAttributionAgent."""
    agent = SignalAttributionAgent(config or AgentConfig(
        name="SignalAttributionAgent",
        interval_seconds=3600,  # Run hourly
        config={}
    ), event_bus)
    await agent.start()
    return agent