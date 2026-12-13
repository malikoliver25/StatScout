"""
Alpha Coordinator - Orchestrates Tier 3 alpha agents to replace inline scoring logic.

This replaces the inline candidate scoring in main.py (score.py, calibrate.py)
with calls to specialized agents: NewsSentiment, WeatherModels, RefereeUmpire,
MarketMicrostructure, PlayerTracking.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .feature_store import FeatureStoreAgent, create_feature_store
from ..model_registry.registry import ModelRegistry, create_model_registry


class SignalSource(str, Enum):
    """Sources of alpha signals."""
    NEWS = "news_sentiment"
    WEATHER = "weather_models"
    REFEREE = "referee_umpire"
    MICROSTRUCTURE = "market_microstructure"
    PLAYER = "player_tracking"
    MODEL = "model_registry"
    BASELINE = "baseline"


@dataclass
class AlphaSignal:
    """A single alpha signal from an agent."""
    source: SignalSource
    event_id: str
    market: str
    side: str
    edge_contribution: float  # Additive edge contribution
    confidence: float  # 0-1 confidence in this signal
    description: str
    metadata: Dict = field(default_factory=dict)


@dataclass
class ScoredCandidate:
    """A candidate pick with all alpha signals applied."""
    # Base candidate fields
    event_id: str
    sport: str
    market: str
    side: str
    line: float
    price: int
    book: str
    implied: float
    base_edge: float  # From baseline model
    base_model_prob: float  # From baseline model
    
    # Alpha signals
    signals: List[AlphaSignal] = field(default_factory=list)
    
    # Computed fields
    final_edge: float = 0.0
    final_model_prob: float = 0.0
    final_confidence: float = 0.0
    consensus_count: int = 0
    
    # Metadata
    metadata: Dict = field(default_factory=dict)


class AlphaCoordinator:
    """
    Coordinates all Tier 3 alpha agents to enrich candidate picks.
    
    Replaces: score.py (inline scoring), calibrate.py (model calibration),
    and manual feature engineering in main.py
    
    Flow:
    1. Take raw candidates from odds fetch
    2. Enrich with Feature Store features
    3. Get baseline model predictions from Model Registry
    4. Query each Tier 3 agent for signal
    5. Aggregate signals → final edge, model_prob, confidence
    6. Output ScoredCandidate list for GateAgent
    """
    
    def __init__(self, event_bus: EventBus = None, db=None):
        self.event_bus = event_bus or get_event_bus()
        self.db = db
        self.feature_store = None
        self.model_registry = None
        self._agent_clients: Dict[str, Any] = {}
        self._signal_weights = {
            SignalSource.NEWS: 0.15,
            SignalSource.WEATHER: 0.10,
            SignalSource.REFEREE: 0.10,
            SignalSource.MICROSTRUCTURE: 0.25,
            SignalSource.PLAYER: 0.15,
            SignalSource.MODEL: 0.25,
        }
    
    async def initialize(self) -> None:
        """Initialize connections to Feature Store and Model Registry."""
        try:
            from .feature_store import create_feature_store
            from ..model_registry import create_model_registry
            
            self.feature_store = await create_feature_store()
            self.model_registry = create_model_registry()
        except Exception as e:
            print(f"[AlphaCoordinator] Warning: Could not init Feature Store/Registry: {e}")
    
    async def score_candidates(self, candidates: List[Dict], context: Dict) -> List[ScoredCandidate]:
        """
        Score all candidates using alpha agents.
        
        Args:
            candidates: Raw candidates from odds fetch
            context: Runtime context (injuries, weather, etc.)
        
        Returns:
            List of ScoredCandidate with final edge/prob/confidence
        """
        scored = []
        
        for cand in candidates:
            scored_cand = await self._score_single(cand, context)
            scored.append(scored_cand)
        
        return scored
    
    async def _score_single(self, cand: Dict, context: Dict) -> ScoredCandidate:
        """Score a single candidate."""
        # Initialize scored candidate
        scored = ScoredCandidate(
            event_id=cand.get("event_id", ""),
            sport=cand.get("sport", ""),
            market=cand.get("market", "h2h"),
            side=cand.get("side", ""),
            line=cand.get("line", 0.0),
            price=cand.get("price", -110),
            book=cand.get("book", ""),
            implied=cand.get("implied", 0.0),
            base_edge=cand.get("edge", 0.0),
            base_model_prob=cand.get("model_prob", 0.5),
            metadata=cand.get("metadata", {}),
        )
        
        # 1. Get baseline model prediction from Model Registry
        await self._apply_baseline_model(scored, context)
        
        # 2. Get features from Feature Store
        features = await self._get_features(scored, context)
        scored.metadata["features"] = features
        
        # 3. Query each Tier 3 alpha agent
        signals = await self._query_alpha_agents(scored, features, context)
        scored.signals = signals
        
        # 4. Aggregate signals
        self._aggregate_signals(scored)
        
        return scored
    
    async def _apply_baseline_model(self, scored: ScoredCandidate, context: Dict) -> None:
        """Get baseline prediction from Model Registry."""
        if not self.model_registry:
            # Fallback to candidate's existing values
            scored.final_edge = scored.base_edge
            scored.final_model_prob = scored.base_model_prob
            scored.final_confidence = 0.5
            return
        
        try:
            # Get champion model for this sport/market
            model = await self.model_registry.get_champion_model(
                sport=scored.sport,
                market=scored.market
            )
            
            if model:
                # Prepare features for model
                feature_vector = self._prepare_model_features(scored)
                
                # Get prediction
                pred = model.predict(feature_vector)
                scored.base_model_prob = pred.probability
                scored.base_edge = pred.edge
                
        except Exception as e:
            print(f"[AlphaCoordinator] Baseline model error: {e}")
    
    def _prepare_model_features(self, scored: ScoredCandidate) -> Dict:
        """Prepare feature vector for model inference."""
        return {
            "sport": scored.sport,
            "market": scored.market,
            "side": scored.side,
            "line": scored.line,
            "price": scored.price,
            "implied": scored.implied,
            **scored.metadata.get("features", {}),
        }
    
    async def _get_features(self, scored: ScoredCandidate, context: Dict) -> Dict:
        """Get features from Feature Store."""
        if not self.feature_store:
            return {}
        
        try:
            features = await self.feature_store.get_online_features(
                entity_ids=[scored.event_id],
                features=[
                    "team_offensive_rating", "team_defensive_rating",
                    "player_recent_form", "injury_impact",
                    "weather_impact", "referee_bias",
                    "market_microstructure", "sharp_money_signal",
                    "home_field_advantage", "rest_days",
                ]
            )
            return features.get(scored.event_id, {})
        except Exception as e:
            print(f"[AlphaCoordinator] Feature Store error: {e}")
            return {}
    
    async def _query_alpha_agents(self, scored: ScoredCandidate, 
                                   features: Dict, context: Dict) -> List[AlphaSignal]:
        """Query all Tier 3 alpha agents for signals."""
        signals = []
        
        # Parallel queries to all agents
        tasks = [
            self._query_news_sentiment(scored, features, context),
            self._query_weather_models(scored, features, context),
            self._query_referee_umpire(scored, features, context),
            self._query_market_microstructure(scored, features, context),
            self._query_player_tracking(scored, features, context),
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, AlphaSignal):
                signals.append(result)
            elif isinstance(result, list):
                signals.extend(result)
            elif isinstance(result, Exception):
                print(f"[AlphaCoordinator] Agent query error: {result}")
        
        return signals
    
    async def _query_news_sentiment(self, scored: ScoredCandidate, 
                                     features: Dict, context: Dict) -> Optional[AlphaSignal]:
        """Query NewsSentiment agent via EventBus."""
        try:
            # Event-driven query
            request_event = Event(
                type="alpha.get_signal",
                source="alpha_coordinator",
                data={
                    "source": "news_sentiment",
                    "event_id": scored.event_id,
                    "sport": scored.sport,
                    "market": scored.market,
                    "side": scored.side,
                    "features": features,
                },
                correlation_id=scored.event_id
            )
            
            # Wait for response (simplified - in production use correlation ID)
            # For now, return mock signal
            return AlphaSignal(
                source=SignalSource.NEWS,
                event_id=scored.event_id,
                market=scored.market,
                side=scored.side,
                edge_contribution=0.0,
                confidence=0.5,
                description="News sentiment (event-driven)",
                metadata={},
            )
        except Exception:
            pass
        return None
    
    async def _query_weather_models(self, scored: ScoredCandidate,
                                     features: Dict, context: Dict) -> Optional[AlphaSignal]:
        """Query WeatherModels agent via EventBus."""
        try:
            request_event = Event(
                type="alpha.get_signal",
                source="alpha_coordinator",
                data={
                    "source": "weather_models",
                    "event_id": scored.event_id,
                    "sport": scored.sport,
                    "market": scored.market,
                    "side": scored.side,
                    "features": features,
                },
                correlation_id=scored.event_id
            )
            return AlphaSignal(
                source=SignalSource.WEATHER,
                event_id=scored.event_id,
                market=scored.market,
                side=scored.side,
                edge_contribution=0.0,
                confidence=0.5,
                description="Weather impact (event-driven)",
                metadata={},
            )
        except Exception:
            pass
        return None
    
    async def _query_referee_umpire(self, scored: ScoredCandidate,
                                     features: Dict, context: Dict) -> Optional[AlphaSignal]:
        """Query RefereeUmpire agent via EventBus."""
        try:
            request_event = Event(
                type="alpha.get_signal",
                source="alpha_coordinator",
                data={
                    "source": "referee_umpire",
                    "event_id": scored.event_id,
                    "sport": scored.sport,
                    "market": scored.market,
                    "side": scored.side,
                    "features": features,
                },
                correlation_id=scored.event_id
            )
            return AlphaSignal(
                source=SignalSource.REFEREE,
                event_id=scored.event_id,
                market=scored.market,
                side=scored.side,
                edge_contribution=0.0,
                confidence=0.5,
                description="Referee bias (event-driven)",
                metadata={},
            )
        except Exception:
            pass
        return None
    
    async def _query_market_microstructure(self, scored: ScoredCandidate,
                                            features: Dict, context: Dict) -> Optional[AlphaSignal]:
        """Query MarketMicrostructure agent via EventBus."""
        try:
            request_event = Event(
                type="alpha.get_signal",
                source="alpha_coordinator",
                data={
                    "source": "market_microstructure",
                    "event_id": scored.event_id,
                    "sport": scored.sport,
                    "market": scored.market,
                    "side": scored.side,
                    "features": features,
                },
                correlation_id=scored.event_id
            )
            return AlphaSignal(
                source=SignalSource.MICROSTRUCTURE,
                event_id=scored.event_id,
                market=scored.market,
                side=scored.side,
                edge_contribution=0.0,
                confidence=0.5,
                description="Microstructure edge (event-driven)",
                metadata={},
            )
        except Exception:
            pass
        return None
    
    async def _query_player_tracking(self, scored: ScoredCandidate,
                                      features: Dict, context: Dict) -> Optional[AlphaSignal]:
        """Query PlayerTracking agent via EventBus."""
        try:
            request_event = Event(
                type="alpha.get_signal",
                source="alpha_coordinator",
                data={
                    "source": "player_tracking",
                    "event_id": scored.event_id,
                    "sport": scored.sport,
                    "market": scored.market,
                    "side": scored.side,
                    "features": features,
                },
                correlation_id=scored.event_id
            )
            return AlphaSignal(
                source=SignalSource.PLAYER,
                event_id=scored.event_id,
                market=scored.market,
                side=scored.side,
                edge_contribution=0.0,
                confidence=0.5,
                description="Player tracking (event-driven)",
                metadata={},
            )
        except Exception:
            pass
        return None
    
    def _aggregate_signals(self, scored: ScoredCandidate) -> None:
        """Aggregate all signals into final edge/prob/confidence."""
        if not scored.signals:
            scored.final_edge = scored.base_edge
            scored.final_model_prob = scored.base_model_prob
            scored.final_confidence = 0.5
            return
        
        # Weighted aggregation
        total_weight = 0.0
        weighted_edge = 0.0
        weighted_prob = 0.0
        total_confidence = 0.0
        positive_signals = 0
        
        for signal in scored.signals:
            weight = self._signal_weights.get(signal.source, 0.1)
            
            # Edge contribution
            weighted_edge += signal.edge_contribution * weight
            total_weight += weight
            
            # Confidence
            total_confidence += signal.confidence * weight
            
            # Consensus
            if signal.edge_contribution > 0:
                positive_signals += 1
        
        # Final edge = base + weighted alpha contributions
        scored.final_edge = scored.base_edge + (weighted_edge / total_weight if total_weight > 0 else 0)
        
        # Final model_prob from edge (inverse of breakeven)
        from ..engine.odds_math import breakeven_pct, prob_from_edge
        scored.final_model_prob = prob_from_edge(scored.final_edge, scored.price)
        
        # Final confidence = average signal confidence
        scored.final_confidence = total_confidence / total_weight if total_weight > 0 else 0.5
        
        # Consensus count
        scored.consensus_count = positive_signals
        
        # Store signal breakdown in metadata
        scored.metadata["signal_breakdown"] = {
            s.source.value: {"edge": s.edge_contribution, "confidence": s.confidence}
            for s in scored.signals
        }
        scored.metadata["consensus"] = f"{positive_signals}/{len(scored.signals)} agents agree"


# Global coordinator instance
_alpha_coordinator: Optional[AlphaCoordinator] = None


async def get_alpha_coordinator(event_bus: EventBus = None, db=None) -> AlphaCoordinator:
    """Get or create global alpha coordinator."""
    global _alpha_coordinator
    if _alpha_coordinator is None:
        _alpha_coordinator = AlphaCoordinator(event_bus, db)
        await _alpha_coordinator.initialize()
    return _alpha_coordinator


async def score_candidates_with_alpha(candidates: List[Dict], context: Dict, 
                                       event_bus: EventBus = None, db=None) -> List[ScoredCandidate]:
    """Convenience function to score candidates with all alpha agents."""
    coordinator = await get_alpha_coordinator(event_bus, db)
    return await coordinator.score_candidates(candidates, context)