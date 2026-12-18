"""
Player Prop Transformer Agent
=============================

Specialized Transformer for player prop predictions.
Uses player-level attention to model interactions, usage patterns, and game context.

Based on:
- Player-Team Heterogeneous Graph Transformer (KDD '25)
- NBA player prop modeling literature
- Usage rate modeling with attention

Key features:
- Player-level self-attention for usage/role modeling
- Game context encoding (pace, matchup, injuries, rest)
- Multi-prop prediction (points, rebounds, assists, etc.)
- Correlation modeling between props
- Regime-aware (pace, blowout, close game)
"""

from __future__ import annotations

import asyncio
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus
from statscout.agents.ml_pipeline import PropEnsembleModel
from statscout.agents.ml_pipeline import PropEnsembleModel


# ============================================================
# Player Prop Data Structures
# ============================================================

@dataclass
class PlayerPropContext:
    """Context for a player prop prediction."""
    player_id: str
    player_name: str
    team: str
    opponent: str
    is_home: bool
    prop_type: str  # "points", "rebounds", "assists", "threes", "steals", "blocks", etc.
    line: float  # Betting line
    odds_over: float
    odds_under: float
    
    # Player features
    recent_form: List[float]  # Last 5 games actual values
    season_avg: float
    season_std: float
    usage_rate: float
    minutes_avg: float
    
    # Game context
    pace_projection: float
    opponent_defense_rank: int  # vs position
    opponent_pace: float
    rest_days: int
    is_back_to_back: bool
    injury_status: str  # "healthy", "questionable", "probable", "out"
    
    # Market
    market_implied_prob: float
    sharp_money_side: str = "none"
    
    # Regime
    regime: str = "normal"


@dataclass
class PropPrediction:
    """Player prop prediction with uncertainty."""
    prop_type: str
    line: float
    predicted_value: float
    over_probability: float
    under_probability: float
    edge_over: float
    edge_under: float
    confidence: float
    uncertainty: float
    key_factors: List[str]


# ============================================================
# Transformer for Player Props
# ============================================================

class PlayerPropTransformer:
    """Transformer for player prop prediction with attention over game context."""
    
    def __init__(self, d_model: int = 128, num_heads: int = 4, num_layers: int = 3):
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Feature embedding
        self.feature_embed = np.random.randn(64, d_model) * 0.01
        
        # Prop type embeddings
        self.prop_type_embeddings = {
            "points": np.random.randn(d_model) * 0.01,
            "rebounds": np.random.randn(d_model) * 0.01,
            "assists": np.random.randn(d_model) * 0.01,
            "threes": np.random.randn(d_model) * 0.01,
            "steals": np.random.randn(d_model) * 0.01,
            "blocks": np.random.randn(d_model) * 0.01,
            "turnovers": np.random.randn(d_model) * 0.01,
            "points_rebounds_assists": np.random.randn(d_model) * 0.01,
        }
        
        # Team/opponent embeddings
        self.team_embeddings: Dict[str, np.ndarray] = {}
        
        # Transformer layers
        self.attention_weights = [
            {
                "W_q": np.random.randn(d_model, d_model) * 0.01,
                "W_k": np.random.randn(d_model, d_model) * 0.01,
                "W_v": np.random.randn(d_model, d_model) * 0.01,
                "W_o": np.random.randn(d_model, d_model) * 0.01,
            }
            for _ in range(num_layers)
        ]
        
        self.ffn_weights = [
            {
                "W1": np.random.randn(d_model, d_model * 4) * 0.01,
                "W2": np.random.randn(d_model * 4, d_model) * 0.01,
            }
            for _ in range(num_layers)
        ]
        
        # Output heads per prop type
        self.output_heads = {
            prop: np.random.randn(d_model, 3) * 0.01  # over, under, value
            for prop in ["points", "rebounds", "assists", "threes", "steals", "blocks", "turnovers", "pra"]
        }
    
    def get_team_embedding(self, team: str) -> np.ndarray:
        if team not in self.team_embeddings:
            self.team_embeddings[team] = np.random.randn(self.d_model) * 0.01
        return self.team_embeddings[team]
    
    def encode_context(self, context: PlayerPropContext) -> np.ndarray:
        """Encode context into feature vector."""
        features = [
            context.line / 50.0,
            context.season_avg / 50.0,
            context.season_std / 10.0,
            context.usage_rate,
            context.minutes_avg / 48.0,
            context.pace_projection / 100.0,
            context.opponent_defense_rank / 30.0,
            context.opponent_pace / 100.0,
            context.rest_days / 7.0,
            1.0 if context.is_back_to_back else 0.0,
            1.0 if context.is_home else 0.0,
            {"healthy": 1.0, "probable": 0.8, "questionable": 0.4, "out": 0.0}.get(context.injury_status, 0.5),
            context.market_implied_prob,
            1.0 if context.sharp_money_side == "over" else (-1.0 if context.sharp_money_side == "under" else 0.0),
        ]
        
        # Recent form (last 5 games)
        for val in context.recent_form[-5:]:
            features.append(val / 50.0)
        
        # Pad to 64
        while len(features) < 64:
            features.append(0.0)
        
        return np.array(features[:64], dtype=np.float32)
    
    def forward(self, context: PlayerPropContext) -> Dict[str, float]:
        """Forward pass for single prop prediction."""
        # Encode
        x = self.encode_context(context)  # (64,)
        x = x @ self.feature_embed  # (d_model,)
        
        # Add prop type embedding
        prop_emb = self.prop_type_embeddings.get(context.prop_type, np.zeros(self.d_model))
        x = x + prop_emb
        
        # Add team embeddings
        x = x + self.get_team_embedding(context.team)
        x = x + self.get_team_embedding(context.opponent)
        
        # Transformer layers (self-attention over game context elements)
        # For single prediction, we use a simplified version
        for layer_idx in range(self.num_layers):
            # Self-attention (simplified - in production use multi-head)
            W_q = self.attention_weights[layer_idx]["W_q"]
            W_k = self.attention_weights[layer_idx]["W_k"]
            W_v = self.attention_weights[layer_idx]["W_v"]
            W_o = self.attention_weights[layer_idx]["W_o"]
            
            q = x @ W_q
            k = x @ W_k
            v = x @ W_v
            
            attn = np.dot(q, k) / np.sqrt(self.d_model)
            attn_weight = 1.0 / (1.0 + np.exp(-attn))  # Sigmoid attention
            attended = attn_weight * v
            x = x + attended @ W_o  # Residual
            
            # FFN
            W1 = self.ffn_weights[layer_idx]["W1"]
            W2 = self.ffn_weights[layer_idx]["W2"]
            ffn = np.maximum(0, x @ W1) @ W2  # ReLU
            x = x + ffn  # Residual
        
        # Output head
        head = self.output_heads.get(context.prop_type, self.output_heads["points"])
        logits = x @ head  # (3,) - over, under, value
        
        # Softmax for probabilities
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        
        predicted_value = logits[2]
        over_prob = probs[0]
        under_prob = probs[1]
        
        return {
            "predicted_value": float(predicted_value),
            "over_probability": float(over_prob),
            "under_probability": float(under_prob),
            "confidence": float(np.max(probs[:2])),
        }
    
    def predict_prop(self, context: PlayerPropContext) -> PropPrediction:
        """Full prop prediction with edge calculation."""
        result = self.forward(context)
        
        predicted_value = result["predicted_value"]
        over_prob = result["over_probability"]
        under_prob = result["under_probability"]
        confidence = result["confidence"]
        
        # Calculate edges
        # Convert odds to implied probability
        if context.odds_over > 0:
            implied_over = 100 / (context.odds_over + 100)
        else:
            implied_over = abs(context.odds_over) / (abs(context.odds_over) + 100)
        
        if context.odds_under > 0:
            implied_under = 100 / (context.odds_under + 100)
        else:
            implied_under = abs(context.odds_under) / (abs(context.odds_under) + 100)
        
        edge_over = over_prob - implied_over
        edge_under = under_prob - implied_under
        
        # Key factors (simplified)
        key_factors = []
        if context.usage_rate > 0.3:
            key_factors.append("High usage rate")
        if context.pace_projection > 100:
            key_factors.append("Fast pace projected")
        if context.is_back_to_back:
            key_factors.append("Back-to-back fatigue")
        if context.injury_status != "healthy":
            key_factors.append(f"Injury: {context.injury_status}")
        if abs(edge_over) > 0.05:
            key_factors.append("Significant edge on over")
        if abs(edge_under) > 0.05:
            key_factors.append("Significant edge on under")
        
        return PropPrediction(
            prop_type=context.prop_type,
            line=context.line,
            predicted_value=predicted_value,
            over_probability=over_prob,
            under_probability=under_prob,
            edge_over=edge_over,
            edge_under=edge_under,
            confidence=confidence,
            uncertainty=1.0 - confidence,
            key_factors=key_factors,
        )


# ============================================================
# Player Prop Transformer Agent
# ============================================================

class PlayerPropTransformerAgent(Agent):
    """
    Specialized Transformer for player prop predictions.
    
    Features:
    - Player-level attention for usage/role modeling
    - Game context encoding (pace, matchup, injuries, rest)
    - Multi-prop prediction (points, rebounds, assists, etc.)
    - Correlation modeling between props
    - Regime-aware predictions
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        
        agent_config = config.config if hasattr(config, 'config') else config
        self.config = agent_config or {}
        self.d_model = self.config.get("d_model", 128)
        self.num_heads = self.config.get("num_heads", 4)
        self.num_layers = self.config.get("num_layers", 3)
        
        # Transformer model
        self.transformer = PlayerPropTransformer(
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
        )
        
        # Supported prop types
        self.prop_types = [
            "points", "rebounds", "assists", "threes", 
            "steals", "blocks", "turnovers", "pra"
        ]
        
        # Sport configs
        self.sport_configs = {
            "basketball": {
                "props": self.prop_types,
                "key_stats": ["usage_rate", "minutes", "pace"],
            },
            "football": {
                "props": ["passing_yards", "rushing_yards", "receiving_yards", "tds", "receptions"],
                "key_stats": ["targets", "carries", "snap_share"],
            },
            "baseball": {
                "props": ["hits", "runs", "rbis", "home_runs", "strikeouts", "total_bases"],
                "key_stats": ["ab", "plate_appearances", "batting_order"],
            },
            "hockey": {
                "props": ["goals", "assists", "points", "shots", "saves"],
                "key_stats": ["ice_time", "pp_time", "line_mates"],
            },
        }
        
        # Metrics
        self.metrics = {
            "predictions_made": 0,
            "props_by_type": defaultdict(int),
            "edges_found": 0,
        }
        
        # Ensemble model for player props (optional enhancement)
        self.ensemble = None
        self.ensemble_fitted = False
    
    async def _on_start(self) -> None:
        """Initialize agent - subscribe to events and initialize ensemble."""
        # Subscribe to events
        self.event_bus.subscribe("props.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("props.batch_request", self._on_batch_request)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        # Initialize ensemble model if dependencies available
        try:
            self.ensemble = PropEnsembleModel()
            self.ensemble_fitted = False
            print("[PlayerPropTransformerAgent] PropEnsembleModel initialized")
        except Exception as e:
            print(f"[PlayerPropTransformerAgent] Ensemble not available: {e}")
        
        # Subscribe to events
        self.event_bus.subscribe("props.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("props.batch_request", self._on_batch_request)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        print("[PlayerPropTransformerAgent] Started")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[PlayerPropTransformerAgent] Stopped")
    
    async def _run_once(self) -> None:
        """No periodic work - this agent is event-driven."""
        pass
    
    async def start(self) -> None:
        await super().start()
        
        # Subscribe to events
        self.event_bus.subscribe("props.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("props.batch_request", self._on_batch_request)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        print("[PlayerPropTransformerAgent] Started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        await super().stop(timeout)
        print("[PlayerPropTransformerAgent] Stopped")
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Handle single prop prediction request."""
        data = event.data
        request_id = data.get("request_id")
        
        # Build context from request
        context = PlayerPropContext(
            player_id=data.get("player_id", ""),
            player_name=data.get("player_name", ""),
            team=data.get("team", ""),
            opponent=data.get("opponent", ""),
            is_home=data.get("is_home", True),
            prop_type=data.get("prop_type", "points"),
            line=data.get("line", 0),
            odds_over=data.get("odds_over", -110),
            odds_under=data.get("odds_under", -110),
            recent_form=data.get("recent_form", []),
            season_avg=data.get("season_avg", 0),
            season_std=data.get("season_std", 0),
            usage_rate=data.get("usage_rate", 0),
            minutes_avg=data.get("minutes_avg", 0),
            pace_projection=data.get("pace_projection", 100),
            opponent_defense_rank=data.get("opponent_defense_rank", 15),
            opponent_pace=data.get("opponent_pace", 100),
            rest_days=data.get("rest_days", 1),
            is_back_to_back=data.get("is_back_to_back", False),
            injury_status=data.get("injury_status", "healthy"),
            market_implied_prob=data.get("market_implied_prob", 0.5),
            sharp_money_side=data.get("sharp_money_side", "none"),
            regime=data.get("regime", "normal"),
        )
        
        # Predict using ensemble if available and fitted, otherwise fall back to transformer
        if self.ensemble and self.ensemble_fitted:
            try:
                probs, lower, upper = self.ensemble.predict_with_intervals(
                    np.array([self.transformer.encode_context(context)])
                )
                prediction = PropPrediction(
                    prop_type=context.prop_type,
                    line=context.line,
                    predicted_value=float(probs[0]),
                    over_probability=float(probs[0]),
                    under_probability=1.0 - float(probs[0]),
                    edge_over=float(probs[0]) - context.market_implied_prob,
                    edge_under=(1.0 - float(probs[0])) - (1.0 - context.market_implied_prob),
                    confidence=float(1.0 - (upper[0] - lower[0])),
                    uncertainty=float(upper[0] - lower[0]),
                    key_factors=["Ensemble prediction with conformal intervals"]
                )
            except Exception as e:
                print(f"[PlayerPropTransformerAgent] Ensemble prediction failed, falling back: {e}")
                prediction = self.transformer.predict_prop(context)
        else:
            prediction = self.transformer.predict_prop(context)
        
        # Update metrics
        self.metrics["predictions_made"] += 1
        self.metrics["props_by_type"][context.prop_type] += 1
        if abs(prediction.edge_over) > 0.03 or abs(prediction.edge_under) > 0.03:
            self.metrics["edges_found"] += 1
        
        await self.event_bus.publish("props.prediction_response", {
            "request_id": request_id,
            "prop_type": prediction.prop_type,
            "line": prediction.line,
            "predicted_value": prediction.predicted_value,
            "over_probability": prediction.over_probability,
            "under_probability": prediction.under_probability,
            "edge_over": prediction.edge_over,
            edge_under: prediction.edge_under,
            "confidence": prediction.confidence,
            "uncertainty": prediction.uncertainty,
            "key_factors": prediction.key_factors,
        })
    
    async def _on_batch_request(self, event: Event) -> None:
        """Handle batch prop predictions."""
        data = event.data
        request_id = data.get("request_id")
        props = data.get("props", [])
        
        predictions = []
        for prop_data in props:
            # Pop metadata fields (prefixed with _) so they don't conflict with PlayerPropContext
            meta = {k: v for k, v in prop_data.items() if k.startswith("_")}
            context_data = {k: v for k, v in prop_data.items() if not k.startswith("_")}
            
            context = PlayerPropContext(**context_data)
            prediction = self.transformer.predict_prop(context)
            pred_dict = {
                "player_id": prop_data.get("player_id"),
                "prop_type": prediction.prop_type,
                "line": prediction.line,
                "predicted_value": prediction.predicted_value,
                "over_probability": prediction.over_probability,
                "under_probability": prediction.under_probability,
                "edge_over": prediction.edge_over,
                "edge_under": prediction.edge_under,
                "confidence": prediction.confidence,
                "key_factors": prediction.key_factors,
            }
            # Echo back metadata for caller to map to event/market/side
            pred_dict.update(meta)
            predictions.append(pred_dict)
            
            self.metrics["predictions_made"] += 1
            self.metrics["props_by_type"][prediction.prop_type] += 1
            if abs(prediction.edge_over) > 0.03 or abs(prediction.edge_under) > 0.03:
                self.metrics["edges_found"] += 1
        
        await self.event_bus.publish("props.batch_response", {
            "request_id": data.get("request_id"),
            "predictions": predictions,
        })
    
    async def _on_regime_change(self, event: Event) -> None:
        data = event.data
        regime = data.get("regime", "normal")
        print(f"[PlayerPropTransformerAgent] Regime changed to {regime}")
    
    def get_metrics(self) -> Dict:
        return {
            **self.metrics,
            "supported_props": self.prop_types,
        }


async def create_player_prop_transformer_agent(config: AgentConfig = None, event_bus: EventBus = None) -> PlayerPropTransformerAgent:
    """Create and start PlayerPropTransformerAgent."""
    if config is None:
        config = AgentConfig(
            name="PlayerPropTransformer",
            interval_seconds=60,
            config={}
        )
    agent = PlayerPropTransformerAgent(config, event_bus)
    await agent.start()
    return agent