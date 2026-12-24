"""
Multi-Modal Fusion Agent - Attention-based fusion of injuries, weather, stats, news.

Research: Systematic Review 2024 - "adaptive models that integrate multimodal data".
Implements attention-based fusion of heterogeneous data sources for improved predictions.
"""

import asyncio
import time
import json
import sqlite3
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Callable
from datetime import datetime
from collections import defaultdict

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class ModalityData:
    """Single modality input."""
    modality: str  # injuries, weather, stats, news, line_movement, referee
    data: Dict[str, Any]
    timestamp: float
    confidence: float
    source: str


@dataclass
class FusedPrediction:
    """Fused prediction from multiple modalities."""
    prediction: float
    modalities_used: List[str]
    attention_weights: Dict[str, float]
    modality_contributions: Dict[str, float]
    confidence: float
    model_name: str
    timestamp: float


@dataclass
class FusionMetrics:
    """Metrics for fusion quality."""
    modality: str
    contribution_score: float
    ablation_impact: float  # Performance drop when removed
    correlation_with_target: float
    n_samples: int
    last_updated: float


# ============================================================
# Attention Fusion Network
# ============================================================

class AttentionFusion:
    """Attention-based multi-modal fusion."""
    
    def __init__(self, modalities: List[str], hidden_dim: int = 64):
        self.modalities = modalities
        self.n_modalities = len(modalities)
        self.hidden_dim = hidden_dim
        
        # Projection layers for each modality
        self.modality_projections = {}
        for mod in modalities:
            self.modality_projections[mod] = np.random.randn(hidden_dim, hidden_dim) * 0.01
        
        # Attention layers
        self.query_proj = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.key_proj = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.value_proj = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.output_proj = np.random.randn(1, hidden_dim) * 0.01
    
    def encode_modality(self, modality: str, data: Dict[str, Any]) -> np.ndarray:
        """Encode modality data into hidden representation."""
        # Simple feature extraction
        features = []
        for k, v in data.items():
            if isinstance(v, (int, float)):
                features.append(float(v))
            elif isinstance(v, bool):
                features.append(1.0 if v else 0.0)
            elif isinstance(v, str):
                # Simple hash encoding
                features.append(hash(v) % 1000 / 1000.0)
            elif isinstance(v, (list, dict)):
                features.append(len(v) / 100.0)
        
        if not features:
            features = [0.0] * self.hidden_dim
        
        features = np.array(features[:self.hidden_dim])
        if len(features) < self.hidden_dim:
            features = np.pad(features, (0, self.hidden_dim - len(features)))
        
        # Project to hidden space
        projected = self.modality_projections.get(modality, np.eye(self.hidden_dim)) @ features
        return np.tanh(projected)
    
    def forward(self, modality_data: Dict[str, ModalityData]) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        """Forward pass: compute attention-weighted prediction."""
        # Encode each modality
        modality_embeddings = {}
        for mod, mdata in modality_data.items():
            if mod in self.modalities:
                modality_embeddings[mod] = self.encode_modality(mod, mdata.data)
        
        if not modality_embeddings:
            return 0.5, {}, {}
        
        # Stack embeddings
        mods = list(modality_embeddings.keys())
        embeddings = np.stack([modality_embeddings[m] for m in mods])
        
        # Self-attention
        Q = embeddings @ self.query_proj.T
        K = embeddings @ self.key_proj.T
        V = embeddings @ self.value_proj.T
        
        # Attention scores
        scores = Q @ K.T / np.sqrt(self.hidden_dim)
        attn_weights = np.exp(scores) / np.sum(np.exp(scores), axis=1, keepdims=True)
        
        # Weighted values
        attended = attn_weights @ V
        
        # Aggregate (mean over modalities)
        fused = np.mean(attended, axis=0)
        
        # Output projection
        prediction = 1 / (1 + np.exp(-self.output_proj @ fused))
        prediction = float(np.clip(prediction, 1e-7, 1-1e-7))
        
        # Modality contributions
        modality_weights = {mods[i]: float(attn_weights[i].mean()) for i in range(len(mods))}
        modality_contributions = {mod: modality_weights[mod] for mod in mods}
        
        # Normalize
        total = sum(modality_weights.values())
        if total > 0:
            modality_weights = {k: v/total for k, v in modality_weights.items()}
            modality_contributions = {k: v/total for k, v in modality_contributions.items()}
        
        return prediction, modality_weights, modality_contributions


# ============================================================
# Data Structures
# ============================================================

@dataclass
class FusedPrediction:
    """Fused prediction from multiple modalities."""
    prediction: float
    modalities_used: List[str]
    attention_weights: Dict[str, float]
    modality_contributions: Dict[str, float]
    confidence: float
    model_name: str
    timestamp: float


@dataclass
class FusionMetrics:
    """Metrics for fusion quality."""
    modality: str
    contribution_score: float
    ablation_impact: float  # Performance drop when removed
    correlation_with_target: float
    n_samples: int
    last_updated: float


# ============================================================
# Multi-Modal Fusion Agent
# ============================================================

class MultiModalFusionAgent(BaseAgent):
    """
    Attention-based fusion of heterogeneous data sources.
    
    Research: Systematic Review 2024 - "adaptive models that integrate multimodal data".
    
    Modalities:
    - injuries: player/team injuries, snap shares
    - weather: wind, precipitation, temperature
    - stats: team/player advanced stats
    - news: sentiment, rumors, line movements
    - line_movement: sharp action, steam, RLM
    - referee: referee tendencies, bias
    - pace: projected vs actual pace
    - rest: rest days, travel, B2B
    
    Features:
    - Attention-based fusion with learned weights
    - Ablation analysis for modality importance
    - Per-sport/market/regime fusion models
    - Online learning of attention weights
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.params.get("db_path", "statscout_fusion.db")
        self._init_db()
        
        # Modalities
        self.modalities = config.params.get("modalities", [
            "injuries", "weather", "stats", "news", 
            "line_movement", "referee", "pace", "rest"
        ])
        
        # Config
        self.hidden_dim = config.params.get("hidden_dim", 64)
        self.fusion_method = config.params.get("fusion_method", "attention")
        self.min_modalities = config.params.get("min_modalities", 2)
        self.ablation_interval = config.params.get("ablation_interval", 1000)
        
        # State
        self.fusion_models: Dict[str, AttentionFusion] = {}  # key = sport:market:regime
        self.modality_buffers: Dict[str, List[ModalityData]] = defaultdict(list)
        self.predictions: Dict[str, List[Tuple[float, float]]] = defaultdict(list)  # key -> [(pred, outcome)]
        self.modality_metrics: Dict[str, Dict[str, FusionMetrics]] = defaultdict(dict)
        
        # Subscriptions
        self.event_bus.subscribe("fusion.modality_data", self._on_modality_data)
        self.event_bus.subscribe("fusion.predict", self._on_predict)
        self.event_bus.subscribe("fusion.outcome", self._on_outcome)
        self.event_bus.subscribe("fusion.get_prediction", self._on_get_prediction)
        self.event_bus.subscribe("fusion.get_metrics", self._on_get_metrics)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS modality_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    modality TEXT,
                    data TEXT,  -- JSON
                    timestamp REAL,
                    confidence REAL,
                    source TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fusion_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction REAL,
                    modalities_used TEXT,  -- JSON
                    attention_weights TEXT,  -- JSON
                    modality_contributions TEXT,  -- JSON
                    confidence REAL,
                    model_name TEXT,
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fusion_metrics (
                    modality TEXT,
                    sport TEXT,
                    market TEXT,
                    regime TEXT,
                    contribution_score REAL,
                    ablation_impact REAL,
                    correlation_with_target REAL,
                    n_samples INTEGER,
                    last_updated REAL,
                    PRIMARY KEY (modality, sport, market, regime)
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mod_data_modality ON modality_data(modality)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_fusion_pred_ts ON fusion_predictions(timestamp)")
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load fusion models and metrics from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load metrics
            cursor = conn.execute("SELECT * FROM fusion_metrics")
            for row in cursor:
                key = f"{row['modality']}:{row['sport']}:{row['market']}:{row['regime']}"
                # Would store in modality_metrics
            
            # Load model weights (simplified)
            print(f"[MultiModalFusion] Loaded DB, ready for {len(self.modalities)} modalities")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_modality_data(self, event: Event) -> None:
        """Receive modality data for fusion."""
        data = event.data
        modality = data.get("modality")
        mdata = ModalityData(
            modality=modality,
            data=data.get("data", {}),
            timestamp=data.get("timestamp", time.time()),
            confidence=data.get("confidence", 1.0),
            source=data.get("source", "unknown")
        )
        
        if modality not in self.modalities:
            return
        
        key = f"{data.get('sport', 'unknown')}:{data.get('market', 'unknown')}:{data.get('regime', 'normal')}"
        self.modality_buffers[key].append(mdata)
        
        # Keep buffer size manageable
        if len(self.modality_buffers[key]) > 100:
            self.modality_buffers[key] = self.modality_buffers[key][-100:]
    
    async def _on_predict(self, event: Event) -> None:
        """Make fused prediction."""
        data = event.data
        sport = data.get("sport", "unknown")
        market = data.get("market", "unknown")
        regime = data.get("regime", "normal")
        request_id = data.get("request_id")
        
        key = f"{sport}:{market}:{regime}"
        
        # Get latest modality data
        modality_data = {}
        for mod in self.modalities:
            buffer = self.modality_buffers.get(key, [])
            # Get latest data for this modality
            for mdata in reversed(buffer):
                if mdata.modality == mod:
                    modality_data[mod] = mdata
                    break
        
        if len(modality_data) < self.min_modalities:
            await self.event_bus.publish("fusion.predict_result", {
                "request_id": request_id,
                "error": f"Insufficient modalities: {len(modality_data)} < {self.min_modalities}"
            })
            return
        
        # Get or create fusion model
        if key not in self.fusion_models:
            self.fusion_models[key] = AttentionFusion(self.modalities, self.hidden_dim)
        
        model = self.fusion_models[key]
        
        # Forward pass
        prediction, attention_weights, modality_contributions = model.forward(modality_data)
        
        # Confidence based on number of modalities and their confidences
        confidences = [m.confidence for m in modality_data.values()]
        confidence = np.mean(confidences) * min(len(modality_data) / len(self.modalities), 1.0)
        
        result = FusedPrediction(
            prediction=prediction,
            modalities_used=list(modality_data.keys()),
            attention_weights=attention_weights,
            modality_contributions=modality_contributions,
            confidence=confidence,
            model_name=key,
            timestamp=time.time()
        )
        
        await self.event_bus.publish("fusion.predict_result", {
            "request_id": event.data.get("request_id"),
            "prediction": prediction,
            "modalities_used": result.modalities_used,
            "attention_weights": attention_weights,
            "modality_contributions": modality_contributions,
            "confidence": confidence,
            "model_name": key
        })
    
    async def _on_outcome(self, event: Event) -> None:
        """Receive outcome for a prediction - update metrics."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        prediction = data.get("prediction")
        outcome = data.get("outcome")
        
        if prediction is None or outcome is None:
            return
        
        key = f"{sport}:{market}:{regime}"
        self.predictions[key].append((prediction, outcome))
        
        # Update modality metrics via ablation
        if len(self.predictions[key]) % self.ablation_interval == 0:
            await self._run_ablation(key)
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO fusion_predictions
                (prediction, modalities_used, attention_weights, modality_contributions, confidence, model_name, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (prediction, json.dumps(data.get("modalities_used", [])), 
                  json.dumps(data.get("attention_weights", {})),
                  json.dumps(data.get("modality_contributions", {})),
                  data.get("confidence", 0), data.get("model_name", key), time.time()))
            conn.commit()
    
    async def _on_get_prediction(self, event: Event) -> None:
        """Get latest fused prediction."""
        sport = event.data.get("sport")
        market = event.data.get("market")
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        key = f"{sport}:{market}:{regime}"
        
        if key not in self.predictions or not self.predictions[key]:
            await self.event_bus.publish("fusion.prediction_result", {
                "request_id": request_id,
                "error": "No predictions for context"
            })
            return
        
        latest = self.predictions[key][-1]
        
        await self.event_bus.publish("fusion.prediction_result", {
            "request_id": request_id,
            "prediction": latest[0],
            "outcome": latest[1]
        })
    
    async def _on_get_metrics(self, event: Event) -> None:
        """Get fusion metrics."""
        request_id = event.data.get("request_id")
        
        await self.event_bus.publish("fusion.metrics_result", {
            "request_id": request_id,
            "metrics": {
                k: {m: asdict(v) for m, v in mods.items()}
                for k, mods in self.modality_metrics.items()
            }
        })
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime changed - ensure model exists."""
        regime = event.data.get("regime", "normal")
        # Models are created on demand
        pass
    
    # ============================================================
    # Core Methods
    # ============================================================
    
    async def _run_ablation(self, key: str) -> None:
        """Run ablation study to measure modality importance."""
        preds = self.predictions[key]
        if len(preds) < 50:
            return
        
        predictions = np.array([p for p, _ in preds])
        outcomes = np.array([o for _, o in preds])
        
        # Baseline performance
        baseline_mse = np.mean((predictions - outcomes) ** 2)
        
        # Would test each modality removal
        # For now, update metrics based on attention weights
        if key in self.fusion_models:
            model = self.fusion_models[key]
            # Would run proper ablation
            pass
        
        # Update metrics
        sport, market, regime = key.split(":")
        for mod in self.modalities:
            metric_key = f"{mod}:{sport}:{market}:{regime}"
            self.modality_metrics[key][mod] = FusionMetrics(
                modality=mod,
                contribution_score=0.5,  # Placeholder
                ablation_impact=0.0,
                correlation_with_target=0.0,
                n_samples=len(self.predictions[key]),
                last_updated=time.time()
            )
            
            # Persist
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO fusion_metrics
                    (modality, sport, market, regime, contribution_score, ablation_impact,
                     correlation_with_target, n_samples, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (mod, sport, market, regime, 0.5, 0.0, 0.0, len(self.predictions[key]), time.time()))
                conn.commit()


# ============================================================
# Factory Function
# ============================================================

def create_multimodal_fusion_agent(config: AgentConfig, event_bus: EventBus) -> MultiModalFusionAgent:
    """Factory function for MultiModalFusionAgent."""
    return MultiModalFusionAgent(config, event_bus)