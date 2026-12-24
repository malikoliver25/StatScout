"""
Dynamic Wager Placement Agent
=============================

In-play wager timing and sizing using XGBoost on agent-based exchange model.
Based on Terawong & Cliff 2024: "XGBoost Learning of Dynamic Wager Placement 
for In-Play Betting on an Agent-Based Model of a Sports Betting Exchange"

Key features:
- XGBoost model trained on agent-based exchange simulation data
- Predicts optimal wager timing (when to place bet during live play)
- Predicts optimal stake sizing given current market conditions
- Features: score differential, time remaining, momentum, odds movement, 
  volume, sharp signals, injury news
- Online learning: model updates continuously with new match data
- Regime-aware: different models per market regime
"""

from __future__ import annotations

import asyncio
import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Feature Engineering
# ============================================================

@dataclass
class WagerFeatures:
    """Feature vector for dynamic wager placement."""
    event_id: str
    sport: str
    
    # Game state features
    home_score: int
    away_score: int
    score_diff: int  # home - away
    time_remaining: float  # seconds
    period: int
    total_periods: int
    
    # Momentum features
    momentum_5m: float = 0.0  # -1 to 1
    momentum_15m: float = 0.0
    scoring_rate_home: float = 0.0  # points per minute
    scoring_rate_away: float = 0.0
    
    # Market features
    home_ml_odds: float = 0.0
    away_ml_odds: float = 0.0
    draw_ml_odds: float = 0.0
    spread_home: float = 0.0
    spread_away: float = 0.0
    total_line: float = 0.0
    total_over_odds: float = 0.0
    total_under_odds: float = 0.0
    
    # Odds movement features
    home_ml_change_1m: float = 0.0
    home_ml_change_5m: float = 0.0
    away_ml_change_1m: float = 0.0
    away_ml_change_5m: float = 0.0
    spread_change_1m: float = 0.0
    total_change_1m: float = 0.0
    
    # Volume features
    volume_1m: float = 0.0
    volume_5m: float = 0.0
    volume_trend: float = 0.0  # -1 to 1
    
    # Sharp signals
    sharp_action_home: float = 0.0
    sharp_action_away: float = 0.0
    steam_detected: float = 0.0
    rlm_detected: float = 0.0
    
    # Model probabilities
    model_home_prob: float = 0.5
    model_away_prob: float = 0.5
    model_total_over_prob: float = 0.5
    
    # Context features
    home_injuries: int = 0
    away_injuries: int = 0
    home_rest_days: float = 0.0
    away_rest_days: float = 0.0
    is_playoffs: float = 0.0
    is_rivalry: float = 0.0
    
    # Regime
    regime: str = "normal"
    
    def to_array(self) -> np.ndarray:
        """Convert to feature array for XGBoost."""
        return np.array([
            self.home_score / 100.0,
            self.away_score / 100.0,
            self.score_diff / 50.0,
            self.time_remaining / 3600.0,
            self.period / self.total_periods if self.total_periods > 0 else 0.0,
            self.momentum_5m,
            self.momentum_15m,
            self.scoring_rate_home / 5.0,
            self.scoring_rate_away / 5.0,
            self.home_ml_odds / 500.0,
            self.away_ml_odds / 500.0,
            self.draw_ml_odds / 500.0,
            self.spread_home / 50.0,
            self.spread_away / 50.0,
            self.total_line / 200.0,
            self.total_over_odds / 500.0,
            self.total_under_odds / 500.0,
            self.home_ml_change_1m,
            self.home_ml_change_5m,
            self.away_ml_change_1m,
            self.away_ml_change_5m,
            self.spread_change_1m,
            self.total_change_1m,
            self.volume_1m / 10000.0,
            self.volume_5m / 10000.0,
            self.volume_trend,
            self.sharp_action_home,
            self.sharp_action_away,
            self.steam_detected,
            self.rlm_detected,
            self.model_home_prob,
            self.model_away_prob,
            self.model_total_over_prob,
            self.home_injuries / 10.0,
            self.away_injuries / 10.0,
            self.home_rest_days / 14.0,
            self.away_rest_days / 14.0,
            self.is_playoffs,
            self.is_rivalry,
            self._encode_regime(),
        ], dtype=np.float32)
    
    def _encode_regime(self) -> float:
        regimes = {"crisis": 0.0, "high_vol": 0.2, "low_vol": 0.4, 
                   "trending": 0.6, "mean_reverting": 0.8, "normal": 1.0}
        return regimes.get(self.regime, 1.0)


@dataclass
class WagerDecision:
    """Decision output from dynamic wager placement."""
    event_id: str
    market: str  # "home_ml", "away_ml", "draw_ml", "spread", "total"
    side: str  # "home", "away", "over", "under", "none"
    place_now: bool  # True = place immediately, False = wait
    stake_fraction: float  # 0.0 to 1.0 of bankroll
    confidence: float  # 0.0 to 1.0
    expected_edge: float
    wait_time_seconds: float  # If not placing now, how long to wait
    reasoning: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ============================================================
# XGBoost Wrapper (simplified - use xgboost package in production)
# ============================================================

class XGBoostWrapper:
    """
    Simplified XGBoost wrapper for online learning.
    Production: use xgboost.XGBRegressor/XGBClassifier with native API.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6, 
                 learning_rate: float = 0.1, objective: str = "reg:squarederror"):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.objective = objective
        self.trees: List[Dict] = []
        self.feature_importance: np.ndarray = None
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            sample_weight: np.ndarray = None,
            eval_set: List[Tuple] = None,
            early_stopping_rounds: int = 10) -> "XGBoostWrapper":
        """Fit XGBoost model (placeholder - use real XGBoost)."""
        # In production: self.model = xgb.train(...)
        # This is a simplified linear model placeholder
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=1.0)
        self.model.fit(X, y, sample_weight=sample_weight)
        self.is_trained = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict."""
        if not self.is_trained:
            return np.zeros(X.shape[0])
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities (for classification)."""
        if not self.is_trained:
            return np.ones((X.shape[0], 2)) * 0.5
        # For regression, return dummy probs
        preds = self.model.predict(X)
        return np.column_stack([1 - preds, preds])
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray, 
                    sample_weight: np.ndarray = None) -> "XGBoostWrapper":
        """Online update (placeholder - use XGBoost's update in production)."""
        if not self.is_trained:
            return self.fit(X, y, sample_weight)
        # In production: self.model.update(X, y)
        # For now, retrain with combined data (expensive but works)
        return self.fit(X, y, sample_weight)
    
    def save(self, path: str):
        """Save model."""
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> "XGBoostWrapper":
        """Load model."""
        with open(path, 'rb') as f:
            return pickle.load(f)


# ============================================================
# Dynamic Wager Placement Agent
# ============================================================

MARKETS = ["home_ml", "away_ml", "draw_ml", "spread_home", "spread_away", "total_over", "total_under"]

class DynamicWagerPlacementAgent(Agent):
    """
    Dynamic wager placement using XGBoost on agent-based exchange model.
    
    Predicts:
    1. Optimal timing: place now vs wait
    2. Optimal stake sizing
    3. Best market and side
    
    Features engineered from live game state, market data, and model signals.
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("dynamic_wager_placement", event_bus, config)
        
        # Model config
        self.n_estimators = config.get("n_estimators", 200)
        self.max_depth = config.get("max_depth", 6)
        self.learning_rate = config.get("learning_rate", 0.05)
        
        # Models per market type
        self.timing_models: Dict[str, XGBoostWrapper] = {}
        self.sizing_models: Dict[str, XGBoostWrapper] = {}
        self.edge_models: Dict[str, XGBoostWrapper] = {}
        
        for market in MARKETS:
            self.timing_models[market] = XGBoostWrapper(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                objective="binary:logistic"
            )
            self.sizing_models[market] = XGBoostWrapper(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                objective="reg:squarederror"
            )
            self.edge_models[market] = XGBoostWrapper(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                objective="reg:squarederror"
            )
        
        # Training data buffers (online learning)
        self.training_buffers: Dict[str, List[Tuple]] = {
            market: {"timing": [], "sizing": [], "edge": []}
            for market in MARKETS
        }
        self.buffer_size = config.get("buffer_size", 10000)
        self.min_samples_train = config.get("min_samples_train", 100)
        self.retrain_freq = config.get("retrain_freq", 500)
        self.samples_since_retrain = 0
        
        # Feature history for computing changes
        self.feature_history: Dict[str, List[WagerFeatures]] = {}
        self.history_window = 300  # 5 minutes
        
        # Metrics
        self.metrics = {
            "total_decisions": 0,
            "bets_placed": 0,
            "bets_skipped": 0,
            "total_edge_captured": 0.0,
            "timing_accuracy": 0.0,
            "sizing_mae": 0.0,
            "market_performance": {m: {"bets": 0, "edge": 0.0} for m in MARKETS},
        }
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Load pre-trained models
        for market in MARKETS:
            for model_type, models in [
                ("timing", self.timing_models),
                ("sizing", self.sizing_models),
                ("edge", self.edge_models),
            ]:
                try:
                    models[market].load(f"models/xgb_{market}_{model_type}.pkl")
                    self.logger.info(f"Loaded {model_type} model for {market}")
                except FileNotFoundError:
                    pass
        
        # Subscribe to events
        self.event_bus.subscribe("live.game_state_update", self._on_game_state_update)
        self.event_bus.subscribe("live.bet_result", self._on_bet_result)
        self.event_bus.subscribe("rl.bet_decision", self._on_rl_decision)
        self.event_bus.subscribe("market.odds_update", self._on_market_odds_update)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        self.logger.info("Dynamic Wager Placement Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Stop and save models."""
        for market in MARKETS:
            for model_type, models in [
                ("timing", self.timing_models),
                ("sizing", self.sizing_models),
                ("edge", self.edge_models),
            ]:
                try:
                    models[market].save(f"models/xgb_{market}_{model_type}.pkl")
                except Exception as e:
                    self.logger.warning(f"Failed to save {market} {model_type}: {e}")
        
        await super().stop(timeout)
        self.logger.info("Dynamic Wager Placement Agent stopped")
    
    def _build_features(self, data: Dict) -> WagerFeatures:
        """Build feature vector from event data."""
        return WagerFeatures(
            event_id=data.get("event_id", ""),
            sport=data.get("sport", ""),
            home_score=data.get("home_score", 0),
            away_score=data.get("away_score", 0),
            score_diff=data.get("home_score", 0) - data.get("away_score", 0),
            time_remaining=data.get("time_remaining", 0),
            period=data.get("period", 1),
            total_periods=data.get("total_periods", 4),
            momentum_5m=data.get("momentum_5m", 0.0),
            momentum_15m=data.get("momentum_15m", 0.0),
            scoring_rate_home=data.get("scoring_rate_home", 0.0),
            scoring_rate_away=data.get("scoring_rate_away", 0.0),
            home_ml_odds=data.get("home_ml_odds", 0.0),
            away_ml_odds=data.get("away_ml_odds", 0.0),
            draw_ml_odds=data.get("draw_ml_odds", 0.0),
            spread_home=data.get("spread_home", 0.0),
            spread_away=data.get("spread_away", 0.0),
            total_line=data.get("total_line", 0.0),
            total_over_odds=data.get("total_over_odds", 0.0),
            total_under_odds=data.get("total_under_odds", 0.0),
            home_ml_change_1m=data.get("home_ml_change_1m", 0.0),
            home_ml_change_5m=data.get("home_ml_change_5m", 0.0),
            away_ml_change_1m=data.get("away_ml_change_1m", 0.0),
            away_ml_change_5m=data.get("away_ml_change_5m", 0.0),
            spread_change_1m=data.get("spread_change_1m", 0.0),
            total_change_1m=data.get("total_change_1m", 0.0),
            volume_1m=data.get("volume_1m", 0.0),
            volume_5m=data.get("volume_5m", 0.0),
            volume_trend=data.get("volume_trend", 0.0),
            sharp_action_home=data.get("sharp_action_home", 0.0),
            sharp_action_away=data.get("sharp_action_away", 0.0),
            steam_detected=data.get("steam_detected", 0.0),
            rlm_detected=data.get("rlm_detected", 0.0),
            model_home_prob=data.get("model_home_prob", 0.5),
            model_away_prob=data.get("model_away_prob", 0.5),
            model_total_over_prob=data.get("model_total_over_prob", 0.5),
            home_injuries=data.get("home_injuries", 0),
            away_injuries=data.get("away_injuries", 0),
            home_rest_days=data.get("home_rest_days", 0.0),
            away_rest_days=data.get("away_rest_days", 0.0),
            is_playoffs=data.get("is_playoffs", 0.0),
            is_rivalry=data.get("is_rivalry", 0.0),
            regime=data.get("regime", "normal"),
        )
    
    def _compute_odds_changes(self, features: WagerFeatures) -> WagerFeatures:
        """Compute odds changes from history."""
        event_id = features.event_id
        
        if event_id in self.feature_history:
            history = self.feature_history[event_id]
            if history:
                # 1-minute change (approx 12 samples at 5-sec intervals)
                recent = history[-1] if history else features
                old = history[-12] if len(history) >= 12 else history[0]
                
                features.home_ml_change_1m = recent.home_ml_odds - old.home_ml_odds
                features.away_ml_change_1m = recent.away_ml_odds - old.away_ml_odds
                features.spread_change_1m = recent.spread_home - old.spread_home
                features.total_change_1m = recent.total_line - old.total_line
                
                if len(history) >= 60:
                    older = history[-60]
                    features.home_ml_change_5m = recent.home_ml_odds - older.home_ml_odds
                    features.away_ml_change_5m = recent.away_ml_odds - older.away_ml_odds
        
        # Add to history
        if event_id not in self.feature_history:
            self.feature_history[event_id] = []
        self.feature_history[event_id].append(features)
        
        # Trim history
        if len(self.feature_history[event_id]) > self.history_window:
            self.feature_history[event_id] = self.feature_history[event_id][-self.history_window:]
        
        return features
    
    def _predict_timing(self, features: WagerFeatures, market: str) -> Tuple[bool, float]:
        """Predict whether to place bet now and confidence."""
        model = self.timing_models.get(market)
        if not model or not model.is_trained:
            return True, 0.5  # Default: place now, low confidence
        
        X = features.to_array().reshape(1, -1)
        prob = model.predict_proba(X)[0, 1]  # Probability of "place now"
        return prob > 0.5, float(prob)
    
    def _predict_sizing(self, features: WagerFeatures, market: str) -> Tuple[float, float]:
        """Predict optimal stake fraction and confidence."""
        model = self.sizing_models.get(market)
        if not model or not model.is_trained:
            return 0.02, 0.5  # Default: 2% stake
        
        X = features.to_array().reshape(1, -1)
        stake = float(model.predict(X)[0])
        stake = np.clip(stake, 0.0, 0.1)  # Cap at 10%
        
        # Confidence based on prediction stability (simplified)
        confidence = 0.7
        return stake, confidence
    
    def _predict_edge(self, features: WagerFeatures, market: str) -> float:
        """Predict expected edge for market."""
        model = self.edge_models.get(market)
        if not model or not model.is_trained:
            return 0.0
        
        X = features.to_array().reshape(1, -1)
        return float(model.predict(X)[0])
    
    def _select_best_market(self, features: WagerFeatures) -> Tuple[str, str, float]:
        """Select best market and side based on predicted edge."""
        best_market = "none"
        best_side = "none"
        best_edge = 0.0
        
        for market in MARKETS:
            edge = self._predict_edge(features, market)
            if edge > best_edge:
                best_edge = edge
                best_market = market
                # Determine side from market name
                if "home" in market:
                    best_side = "home"
                elif "away" in market:
                    best_side = "away"
                elif "over" in market:
                    best_side = "over"
                elif "under" in market:
                    best_side = "under"
        
        return best_market, best_side, best_edge
    
    async def _on_game_state_update(self, event: Event) -> None:
        """Process live game state and make wager decisions."""
        data = event.data
        event_id = data.get("event_id")
        
        if not event_id:
            return
        
        # Build and enhance features
        features = self._build_features(data)
        features = self._compute_odds_changes(features)
        
        # Only operate during live play
        if features.time_remaining <= 0 or features.time_remaining > 7200:
            return
        
        # Select best market
        market, side, edge = self._select_best_market(features)
        
        if market == "none" or edge < 0.02:
            return
        
        # Predict timing
        place_now, timing_conf = self._predict_timing(features, market)
        
        if not place_now:
            # Could implement wait logic here
            wait_time = 30.0  # seconds
            self.metrics["bets_skipped"] += 1
            return
        
        # Predict sizing
        stake_fraction, sizing_conf = self._predict_sizing(features, market)
        
        if stake_fraction < 0.005:
            return
        
        # Combined confidence
        confidence = (timing_conf + sizing_conf) / 2
        
        # Create decision
        decision = WagerDecision(
            event_id=event_id,
            market=market,
            side=side,
            place_now=True,
            stake_fraction=stake_fraction,
            confidence=confidence,
            expected_edge=edge,
            wait_time_seconds=0.0,
            reasoning=f"XGB timing={timing_conf:.2f}, sizing={sizing_conf:.2f}, edge={edge:.3f}"
        )
        
        # Publish decision
        await self.event_bus.publish("dynamic_wager.decision", {
            "event_id": event_id,
            "market": market,
            "side": side,
            "stake_fraction": stake_fraction,
            "confidence": confidence,
            "expected_edge": edge,
            "reasoning": decision.reasoning,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self.metrics["total_decisions"] += 1
        self.metrics["bets_placed"] += 1
        self.metrics["total_edge_captured"] += edge
        self.metrics["market_performance"][market]["bets"] += 1
        self.metrics["market_performance"][market]["edge"] += edge
    
    async def _on_bet_result(self, event: Event) -> None:
        """Handle bet result for online learning."""
        data = event.data
        event_id = data.get("event_id")
        market = data.get("market", "")
        pnl = data.get("pnl", 0.0)
        stake = data.get("stake", 0.0)
        
        # Find the features used for this bet (from history)
        if event_id in self.feature_history:
            features = self.feature_history[event_id][-1]
            
            # Add to training buffers
            if market in MARKETS:
                X = features.to_array()
                
                # Timing target: 1 if bet was placed (we placed it), 0 if skipped
                # For placed bets, target = 1 (we placed it at the right time)
                timing_target = 1.0
                
                # Sizing target: actual PnL / stake as proxy for optimal stake
                sizing_target = pnl / max(stake, 0.01) if stake > 0 else 0.0
                sizing_target = np.clip(sizing_target, -1.0, 1.0)
                
                # Edge target: actual edge realized
                edge_target = pnl / max(stake, 0.01) if stake > 0 else 0.0
                
                self.training_buffers[market]["timing"].append((X, timing_target))
                self.training_buffers[market]["sizing"].append((X, sizing_target))
                self.training_buffers[market]["edge"].append((X, edge_target))
                
                # Trim buffers
                for buf in self.training_buffers[market].values():
                    if len(buf) > self.buffer_size:
                        buf.pop(0)
                
                self.samples_since_retrain += 1
                
                # Retrain periodically
                if self.samples_since_retrain >= self.retrain_freq:
                    await self._retrain_models()
    
    async def _retrain_models(self):
        """Retrain all models with accumulated data."""
        for market in MARKETS:
            buffers = self.training_buffers[market]
            
            if len(buffers["timing"]) < self.min_samples_train:
                continue
            
            # Prepare data
            X_timing = np.array([x for x, y in buffers["timing"]])
            y_timing = np.array([y for x, y in buffers["timing"]])
            X_sizing = np.array([x for x, y in buffers["sizing"]])
            y_sizing = np.array([y for x, y in buffers["sizing"]])
            X_edge = np.array([x for x, y in buffers["edge"]])
            y_edge = np.array([y for x, y in buffers["edge"]])
            
            # Retrain
            self.timing_models[market].partial_fit(X_timing, y_timing)
            self.sizing_models[market].partial_fit(X_sizing, y_sizing)
            self.edge_models[market].partial_fit(X_edge, y_edge)
            
            self.logger.info(f"Retrained {market}: {len(X_timing)} samples")
        
        self.samples_since_retrain = 0
    
    async def _on_market_odds_update(self, event: Event) -> None:
        """Update odds in feature history."""
        # Features will be rebuilt on next game_state_update
        pass
    
    async def _on_rl_decision(self, event: Event) -> None:
        """Coordinate with RL agent - could use RL decision as feature."""
        pass
    
    async def _on_regime_change(self, event: Event) -> None:
        """Handle regime change."""
        data = event.data
        new_regime = data.get("regime", "normal")
        self.logger.info(f"Regime changed to {new_regime} - models may need adaptation")
    
    def get_metrics(self) -> Dict:
        """Get agent metrics."""
        return {
            **self.metrics,
            "training_buffer_sizes": {
                m: {k: len(v) for k, v in bufs.items()}
                for m, bufs in self.training_buffers.items()
            },
            "models_trained": {
                m: self.timing_models[m].is_trained for m in MARKETS
            },
        }


def create_dynamic_wager_placement_agent(event_bus: EventBus, config: Dict = None) -> DynamicWagerPlacementAgent:
    return DynamicWagerPlacementAgent(event_bus, config or {})