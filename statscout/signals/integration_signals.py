"""
Integration Signals - Signals for new agents and cross-agent features.

These signals are registered separately to avoid modifying the main registry
while still making them available to the signal system.
"""
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime
from abc import ABC, abstractmethod

from .registry import Signal, SignalResult, SIGNAL_REGISTRY


# ============================================================
# CLV Decay Signals
# ============================================================

class CLVDecayAlertSignal(Signal):
    """Signal emitted when CLV decay rate exceeds threshold for a market type."""
    
    name = "clv_decay_alert"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.15
    required_data = ["clv_decay_bps_per_hour", "threshold"]
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        decay_rate = ctx.get("clv_decay_bps_per_hour", 0)
        threshold = ctx.get("threshold", 5.0)
        market_type = ctx.get("market_type", "unknown")
        
        if decay_rate > threshold:
            return SignalResult(
                name=self.name,
                value=min(1.0, decay_rate / (threshold * 2)),
                metadata={
                    "type": "CLV_DECAY_ALERT",
                    "market_type": market_type,
                    "decay_rate_bps_per_hour": decay_rate,
                    "threshold": threshold,
                    "severity": "high" if decay_rate > threshold * 2 else "medium"
                }
            )
        return None


class PropCLVDecaySignal(Signal):
    """Signal for player prop CLV decay being faster than game lines."""
    
    name = "prop_clv_decay_excessive"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["player_props"]
    weight = 0.20
    required_data = ["prop_decay_rate", "game_line_decay_rate"]
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        prop_decay = ctx.get("prop_decay_rate", 0)
        game_decay = ctx.get("game_line_decay_rate", 0)
        multiplier = ctx.get("prop_decay_alert_multiplier", 2.5)
        
        if prop_decay > game_decay * multiplier and game_decay > 0:
            return SignalResult(
                name=self.name,
                value=min(1.0, prop_decay / (game_decay * multiplier * 2)),
                metadata={
                    "type": "PROP_CLV_DECAY_EXCESSIVE",
                    "prop_decay_rate": prop_decay,
                    "game_line_decay_rate": game_decay,
                    "ratio": prop_decay / game_decay if game_decay > 0 else 0,
                    "threshold_multiplier": multiplier
                }
            )
        return None


# ============================================================
# Market Microstructure Signals
# ============================================================

class VPINSignal(Signal):
    """VPIN (Volume-synchronized Probability of Informed Trading) signal."""
    
    name = "vpin"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.15
    required_data = ["book", "market", "vpin", "toxicity"]
    
    @property
    def category(self) -> str:
        return "market_microstructure"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        vpin = ctx.get("vpin", 0)
        toxicity = ctx.get("toxicity", 0)
        threshold = ctx.get("vpin_threshold", 0.6)
        
        if vpin > threshold:
            return SignalResult(
                name=self.name,
                value=min(1.0, vpin / 0.9),
                metadata={
                    "type": "VPIN_HIGH",
                    "book": ctx.get("book"),
                    "market": ctx.get("market"),
                    "vpin": vpin,
                    "toxicity": toxicity,
                    "threshold": threshold,
                    "direction": "avoid" if vpin > 0.8 else "caution"
                }
            )
        return None


class AdverseSelectionMicrostructureSignal(Signal):
    """Adverse selection detection signal for market microstructure agent."""
    
    name = "adverse_selection_microstructure"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.20
    required_data = ["book", "market", "detected", "confidence", "price_impact"]
    
    @property
    def category(self) -> str:
        return "market_microstructure"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        detected = ctx.get("detected", False)
        confidence = ctx.get("confidence", 0)
        price_impact = ctx.get("price_impact", 0)
        
        if detected and confidence > 0.7:
            return SignalResult(
                name=self.name,
                value=confidence,
                metadata={
                    "type": "ADVERSE_SELECTION_DETECTED",
                    "book": ctx.get("book"),
                    "market": ctx.get("market"),
                    "confidence": confidence,
                    "price_impact": price_impact,
                    "volume_imbalance": ctx.get("volume_imbalance", 0),
                    "direction": "sharp_side" if price_impact > 0 else "against_sharp"
                }
            )
        return None


class ToxicitySpikeSignal(Signal):
    """Toxicity spike alert signal."""
    
    name = "toxicity_spike"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.15
    required_data = ["book", "market", "toxicity_score", "vpin"]
    
    @property
    def category(self) -> str:
        return "market_microstructure"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        toxicity = ctx.get("toxicity_score", 0)
        vpin = ctx.get("vpin", 0)
        threshold = ctx.get("toxicity_threshold", 0.7)
        
        if toxicity > threshold:
            return SignalResult(
                name=self.name,
                value=min(1.0, toxicity),
                metadata={
                    "type": "TOXICITY_SPIKE",
                    "book": ctx.get("book"),
                    "market": ctx.get("market"),
                    "toxicity_score": toxicity,
                    "vpin": vpin,
                    "threshold": threshold,
                    "liquidity_score": ctx.get("liquidity_score", 1.0)
                }
            )
        return None


# ============================================================
# Live Betting Signals
# ============================================================

class WinProbShiftSignal(Signal):
    """Win probability shift signal from live betting engine."""
    
    name = "win_prob_shift"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.20
    required_data = ["event_id", "old_prob", "new_prob", "shift", "direction"]
    
    @property
    def category(self) -> str:
        return "live_betting"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        shift = ctx.get("shift", 0)
        min_shift = ctx.get("min_shift", 0.03)
        direction = ctx.get("direction", "home")
        confidence = ctx.get("confidence", 0.5)
        
        if abs(shift) >= min_shift:
            return SignalResult(
                name=self.name,
                value=min(1.0, abs(shift) * 10),
                metadata={
                    "type": "WIN_PROB_SHIFT",
                    "event_id": ctx.get("event_id"),
                    "old_home_prob": ctx.get("old_prob"),
                    "new_home_prob": ctx.get("new_prob"),
                    "shift": shift,
                    "direction": direction,
                    "confidence": confidence,
                    "game_state": ctx.get("game_state", "live")
                }
            )
        return None


class MicroArbitrageSignal(Signal):
    """Micro-arbitrage detection signal."""
    
    name = "micro_arbitrage"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.25
    required_data = ["event_id", "market", "book_a", "book_b", "profit_bps"]
    
    @property
    def category(self) -> str:
        return "live_betting"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        profit_bps = ctx.get("profit_bps", 0)
        min_profit = ctx.get("min_profit_bps", 50)
        expiry = ctx.get("expiry_seconds", 5)
        
        if profit_bps >= min_profit:
            return SignalResult(
                name=self.name,
                value=min(1.0, profit_bps / 500),
                metadata={
                    "type": "MICRO_ARBITRAGE",
                    "event_id": ctx.get("event_id"),
                    "market": ctx.get("market"),
                    "book_a": ctx.get("book_a"),
                    "book_b": ctx.get("book_b"),
                    "side_a": ctx.get("side_a"),
                    "side_b": ctx.get("side_b"),
                    "price_a": ctx.get("price_a"),
                    "price_b": ctx.get("price_b"),
                    "profit_bps": profit_bps,
                    "expiry_estimate_seconds": expiry,
                    "urgency": "high" if expiry < 3 else "medium"
                }
            )
        return None


class LiveCorrelationBreakSignal(Signal):
    """Live correlation breakdown signal."""
    
    name = "live_correlation_break"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["player_props", "spreads", "totals"]
    weight = 0.15
    required_data = ["event_id", "metric_a", "metric_b", "old_correlation", "new_correlation"]
    
    @property
    def category(self) -> str:
        return "live_betting"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        old_corr = ctx.get("old_correlation", 0)
        new_corr = ctx.get("new_correlation", 0)
        shift = abs(new_corr - old_corr)
        min_shift = ctx.get("min_shift", 0.15)
        
        if shift >= min_shift:
            return SignalResult(
                name=self.name,
                value=min(1.0, shift * 3),
                metadata={
                    "type": "CORRELATION_BREAK",
                    "event_id": ctx.get("event_id"),
                    "metric_a": ctx.get("metric_a"),
                    "metric_b": ctx.get("metric_b"),
                    "old_correlation": old_corr,
                    "new_correlation": new_corr,
                    "shift": shift,
                    "confidence": ctx.get("confidence", 0.5),
                    "game_state": ctx.get("game_state", "live")
                }
            )
        return None


# ============================================================
# News/Sentiment Signals
# ============================================================

class NewsAlertSignal(Signal):
    """High-impact news alert signal."""
    
    name = "news_alert"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.20
    required_data = ["item_id", "title", "category", "direction", "magnitude_estimate", "confidence"]
    
    @property
    def category(self) -> str:
        return "news_sentiment"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        magnitude = ctx.get("magnitude_estimate", 0)
        confidence = ctx.get("confidence", 0)
        category = ctx.get("category", "other")
        direction = ctx.get("direction", "neutral")
        
        if magnitude >= 1.0 and confidence >= 0.5:
            return SignalResult(
                name=self.name,
                value=min(1.0, magnitude / 5.0 * confidence),
                metadata={
                    "type": "NEWS_ALERT",
                    "item_id": ctx.get("item_id"),
                    "title": ctx.get("title"),
                    "category": category,
                    "direction": direction,
                    "magnitude_estimate": magnitude,
                    "confidence": confidence,
                    "source": ctx.get("source"),
                    "url": ctx.get("url"),
                    "published_at": ctx.get("published_at")
                }
            )
        return None


class LineMoveAttributionSignal(Signal):
    """Line move attributed to news signal."""
    
    name = "line_move_attribution"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.15
    required_data = ["event_id", "market", "move_bps", "attribution_confidence", "news_items"]
    
    @property
    def category(self) -> str:
        return "news_sentiment"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        move_bps = ctx.get("move_bps", 0)
        attribution_conf = ctx.get("attribution_confidence", 0)
        min_conf = ctx.get("min_confidence", 0.3)
        
        if attribution_conf >= min_conf:
            return SignalResult(
                name=self.name,
                value=attribution_conf,
                metadata={
                    "type": "LINE_MOVE_ATTRIBUTION",
                    "event_id": ctx.get("event_id"),
                    "market": ctx.get("market"),
                    "move_bps": move_bps,
                    "attribution_confidence": attribution_conf,
                    "news_count": len(ctx.get("news_items", [])),
                    "news_categories": list(set(n.get("category") for n in ctx.get("news_items", []))),
                    "timestamp": ctx.get("timestamp")
                }
            )
        return None


# ============================================================
# Calibration Monitoring Signals
# ============================================================

class MiscalibrationAlertSignal(Signal):
    """Model miscalibration alert signal."""
    
    name = "miscalibration_alert"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.20
    required_data = ["model_name", "sport", "market", "regime", "ece", "threshold"]
    
    @property
    def category(self) -> str:
        return "calibration_monitoring"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        ece = ctx.get("ece", 0)
        threshold = ctx.get("threshold", 0.05)
        n_samples = ctx.get("n_samples", 0)
        regime = ctx.get("regime", "normal")
        
        if ece > threshold:
            return SignalResult(
                name=self.name,
                value=min(1.0, ece / (threshold * 3)),
                metadata={
                    "type": "MISCALIBRATION_ALERT",
                    "model_name": ctx.get("model_name"),
                    "sport": ctx.get("sport"),
                    "market": ctx.get("market"),
                    "regime": regime,
                    "ece": ece,
                    "threshold": threshold,
                    "brier_score": ctx.get("brier_score", 0),
                    "n_samples": n_samples,
                    "recommended_action": ctx.get("recommended_action", "recalibrate"),
                    "severity": "critical" if ece > threshold * 2 else "warning"
                }
            )
        return None


class RecalibratedSignal(Signal):
    """Model recalibrated signal."""
    
    name = "model_recalibrated"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba",
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props"]
    weight = 0.15
    required_data = ["model_name", "sport", "market", "regime", "old_ece", "new_ece"]
    
    @property
    def category(self) -> str:
        return "calibration_monitoring"
    
    def compute(self, game: Dict, ctx: Dict, db) -> Optional[SignalResult]:
        old_ece = ctx.get("old_ece", 1.0)
        new_ece = ctx.get("new_ece", 1.0)
        threshold = ctx.get("threshold", 0.05)
        
        if new_ece <= threshold and old_ece > threshold:
            return SignalResult(
                name=self.name,
                value=1.0,
                metadata={
                    "type": "MODEL_RECALIBRATED",
                    "model_name": ctx.get("model_name"),
                    "sport": ctx.get("sport"),
                    "market": ctx.get("market"),
                    "regime": ctx.get("regime"),
                    "old_ece": old_ece,
                    "new_ece": new_ece,
                    "improvement": old_ece - new_ece,
                    "threshold": threshold
                }
            )
        return None


# ============================================================
# Register Integration Signals
# ============================================================

def register_integration_signals():
    """Register all integration signals."""
    signals = [
        CLVDecayAlertSignal(),
        PropCLVDecaySignal(),
        VPINSignal(),
        AdverseSelectionMicrostructureSignal(),
        ToxicitySpikeSignal(),
        WinProbShiftSignal(),
        MicroArbitrageSignal(),
        LiveCorrelationBreakSignal(),
        NewsAlertSignal(),
        LineMoveAttributionSignal(),
        MiscalibrationAlertSignal(),
        RecalibratedSignal(),
    ]
    
    for signal in signals:
        SIGNAL_REGISTRY.register(signal)
    
    print(f"[IntegrationSignals] Registered {len(signals)} integration signals")


# Auto-register on import
register_integration_signals()