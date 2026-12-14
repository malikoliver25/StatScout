"""
Social/Collective Intelligence Agent
====================================

Crowd wisdom + ML fusion for sports betting.
Based on "Social Selection Mechanism for Sports Betting Market" (2023-24):
combines social platform opinions, collective intelligence, and ML models.

Key features:
- Aggregates signals from social platforms (Twitter, Reddit, Discord, forums)
- Expert tracking: identifies and weights proven handicappers
- Sentiment analysis: market sentiment vs model probability
- Consensus detection: crowd agreement as signal
- Contrarian signals: when crowd is wrong (public fading)
- Influence weighting: follower count, track record, recency
"""

from __future__ import annotations

import asyncio
import re
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Data Structures
# ============================================================

@dataclass
class SocialSignal:
    """Single social media signal."""
    platform: str  # "twitter", "reddit", "discord", "forum", "telegram"
    author_id: str
    author_handle: str
    content: str
    event_id: str
    market: str
    side: str  # "home", "away", "over", "under", "spread_home", "spread_away"
    confidence: float  # 0-1 from content analysis
    timestamp: datetime
    engagement: Dict[str, int] = field(default_factory=dict)  # likes, retweets, replies
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExpertProfile:
    """Tracked expert/handicapper profile."""
    author_id: str
    platform: str
    handle: str
    sport_expertise: List[str]
    total_picks: int = 0
    winning_picks: int = 0
    total_units: float = 0.0
    roi: float = 0.0
    win_rate: float = 0.0
    avg_confidence: float = 0.0
    followers: int = 0
    influence_score: float = 0.0  # Combined metric
    last_active: datetime = field(default_factory=datetime.utcnow)
    is_verified: bool = False
    tier: str = "unknown"  # "elite", "pro", "amateur", "unknown"


@dataclass
class CrowdConsensus:
    """Aggregated crowd opinion for an event/market."""
    event_id: str
    market: str
    total_signals: int
    side_distribution: Dict[str, int]  # side -> count
    weighted_distribution: Dict[str, float]  # side -> weighted score
    consensus_side: str
    consensus_strength: float  # 0-1
    expert_agreement: float  # % of elite experts agreeing
    contrarian_signal: bool  # True if crowd heavily favors one side
    sentiment_score: float  # -1 to 1
    confidence: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ============================================================
# Sentiment Analyzer
# ============================================================

class SentimentAnalyzer:
    """Analyze betting sentiment from text."""
    
    def __init__(self):
        # Betting-specific keywords
        self.positive_keywords = {
            "lock", "hammer", "smart money", "sharp", "value", "edge",
            "fade", "overreaction", "underestimated", "buy low", "sell high",
            "confident", "strong play", "best bet", "unit play", "max bet"
        }
        self.negative_keywords = {
            "trap", "sucker", "public", "square", "chalk", "overvalued",
            "stay away", "pass", "no play", "skeptical", "concerned"
        }
        self.action_keywords = {
            "bet", "wager", "play", "take", "back", "fade", "hammer",
            "sprinkle", "unit", "max", "half", "quarter"
        }
        self.team_patterns = {
            "home": ["home", "hosts", "vs.", "at home"],
            "away": ["away", "road", "visiting", "@", "at "],
        }
    
    def analyze(self, text: str) -> Dict[str, float]:
        """Analyze sentiment and extract betting intent."""
        text_lower = text.lower()
        
        # Sentiment scores
        pos_score = sum(1 for kw in self.positive_keywords if kw in text_lower)
        neg_score = sum(1 for kw in self.negative_keywords if kw in text_lower)
        
        # Action detection
        has_action = any(kw in text_lower for kw in self.action_keywords)
        
        # Side detection (simplified)
        side = "unknown"
        if any(kw in text_lower for kw in ["home", "hosts", "favorite"]):
            side = "home"
        elif any(kw in text_lower for kw in ["away", "road", "underdog", "dog"]):
            side = "away"
        elif "over" in text_lower or "o " in text_lower:
            side = "over"
        elif "under" in text_lower or "u " in text_lower:
            side = "under"
        
        # Confidence from language certainty
        certainty_words = ["lock", "guaranteed", "certain", "definitely", "no doubt"]
        uncertainty_words = ["maybe", "think", "might", "could", "possibly", "lean"]
        
        certainty = sum(1 for w in certainty_words if w in text_lower)
        uncertainty = sum(1 for w in uncertainty_words if w in text_lower)
        
        confidence = 0.5 + 0.1 * certainty - 0.1 * uncertainty
        confidence = np.clip(confidence, 0.1, 1.0)
        
        return {
            "sentiment": (pos_score - neg_score) / max(pos_score + neg_score, 1),
            "side": side,
            "confidence": confidence,
            "has_action": has_action,
            "pos_signals": pos_score,
            "neg_signals": neg_score,
        }


# ============================================================
# Social Intelligence Agent
# ============================================================

class SocialIntelligenceAgent(Agent):
    """
    Crowd wisdom + ML fusion for sports betting.
    
    Aggregates signals from social platforms, tracks expert performance,
    detects consensus/contrarian opportunities, and fuses with ML models.
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("social_intelligence", event_bus, config)
        
        self.sentiment_analyzer = SentimentAnalyzer()
        
        # Expert tracking
        self.experts: Dict[str, ExpertProfile] = {}
        self.expert_min_picks = config.get("expert_min_picks", 50)
        self.expert_tier_thresholds = {
            "elite": {"roi": 0.15, "win_rate": 0.58, "min_picks": 100},
            "pro": {"roi": 0.05, "win_rate": 0.54, "min_picks": 50},
            "amateur": {"roi": -0.05, "win_rate": 0.50, "min_picks": 20},
        }
        
        # Signal buffers per event/market
        self.event_signals: Dict[str, Dict[str, List[SocialSignal]]] = defaultdict(lambda: defaultdict(list))
        self.signal_window = timedelta(hours=24)
        self.max_signals_per_event = 1000
        
        # Consensus cache
        self.consensus_cache: Dict[str, CrowdConsensus] = {}
        self.consensus_ttl = timedelta(minutes=15)
        
        # Platform weights (credibility)
        self.platform_weights = {
            "twitter": 1.0,
            "reddit": 0.8,
            "discord": 0.7,
            "forum": 0.9,
            "telegram": 0.6,
            "verified_news": 1.2,
        }
        
        # Metrics
        self.metrics = {
            "total_signals": 0,
            "unique_experts": 0,
            "consensus_generated": 0,
            "contrarian_opportunities": 0,
            "expert_tracking_accuracy": 0.0,
            "platform_breakdown": defaultdict(int),
        }
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Load expert profiles
        try:
            with open("models/experts.json", "r") as f:
                data = json.load(f)
                for exp_data in data:
                    exp = ExpertProfile(**exp_data)
                    exp.last_active = datetime.fromisoformat(exp.last_active)
                    self.experts[exp.author_id] = exp
        except FileNotFoundError:
            pass
        
        # Subscribe to events
        self.event_bus.subscribe("social.signal", self._on_social_signal)
        self.event_bus.subscribe("social.expert_pick", self._on_expert_pick)
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("consensus.query", self._on_consensus_query)
        self.event_bus.subscribe("live.game_state_update", self._on_game_update)
        
        self.logger.info("Social Intelligence Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Save expert profiles and stop."""
        # Save experts
        exp_data = []
        for exp in self.experts.values():
            d = exp.__dict__.copy()
            d["last_active"] = exp.last_active.isoformat()
            exp_data.append(d)
        
        with open("models/experts.json", "w") as f:
            json.dump(exp_data, f)
        
        await super().stop(timeout)
        self.logger.info("Social Intelligence Agent stopped")
    
    async def _on_social_signal(self, event: Event) -> None:
        """Process incoming social signal."""
        data = event.data
        
        # Parse signal
        signal = SocialSignal(
            platform=data.get("platform", "unknown"),
            author_id=data.get("author_id", ""),
            author_handle=data.get("author_handle", ""),
            content=data.get("content", ""),
            event_id=data.get("event_id", ""),
            market=data.get("market", ""),
            side=data.get("side", "unknown"),
            confidence=data.get("confidence", 0.5),
            timestamp=datetime.fromisoformat(data.get("timestamp", datetime.utcnow().isoformat())),
            engagement=data.get("engagement", {}),
            metadata=data.get("metadata", {}),
        )
        
        if not signal.event_id or not signal.market:
            return
        
        # Analyze sentiment if not provided
        if signal.confidence == 0.5 and signal.content:
            sentiment = self.sentiment_analyzer.analyze(signal.content)
            signal.side = sentiment["side"]
            signal.confidence = sentiment["confidence"]
        
        # Store signal
        key = f"{signal.event_id}:{signal.market}"
        self.event_signals[key][signal.side].append(signal)
        
        # Trim old signals
        cutoff = datetime.utcnow() - self.signal_window
        for side in self.event_signals[key]:
            self.event_signals[key][side] = [
                s for s in self.event_signals[key][side] if s.timestamp > cutoff
            ]
        
        # Trim total
        total = sum(len(v) for v in self.event_signals[key].values())
        if total > self.max_signals_per_event:
            # Remove oldest across all sides
            all_signals = [(s.timestamp, side, i) 
                          for side, signals in self.event_signals[key].items() 
                          for i, s in enumerate(signals)]
            all_signals.sort()
            to_remove = total - self.max_signals_per_event
            for _, side, idx in all_signals[:to_remove]:
                if idx < len(self.event_signals[key][side]):
                    self.event_signals[key][side].pop(idx)
        
        # Update expert profile
        await self._update_expert(signal)
        
        # Invalidate consensus cache
        if key in self.consensus_cache:
            del self.consensus_cache[key]
        
        self.metrics["total_signals"] += 1
        self.metrics["platform_breakdown"][signal.platform] += 1
    
    async def _update_expert(self, signal: SocialSignal):
        """Update expert profile with new signal."""
        author_id = signal.author_id
        platform = signal.platform
        
        if author_id not in self.experts:
            self.experts[author_id] = ExpertProfile(
                author_id=author_id,
                platform=platform,
                handle=signal.author_handle,
                sport_expertise=[],
            )
            self.metrics["unique_experts"] += 1
        
        expert = self.experts[author_id]
        expert.last_active = signal.timestamp
        
        # Update sport expertise
        # (In production, extract from event metadata)
    
    async def _on_expert_pick(self, event: Event) -> None:
        """Process verified expert pick with result."""
        data = event.data
        author_id = data.get("author_id")
        event_id = data.get("event_id")
        market = data.get("market")
        side = data.get("side")
        stake = data.get("stake", 1.0)
        result = data.get("result")  # "win", "loss", "push"
        odds = data.get("odds", 0)
        
        if author_id not in self.experts:
            return
        
        expert = self.experts[author_id]
        expert.total_picks += 1
        
        if result == "win":
            expert.winning_picks += 1
            # Calculate units won
            if odds > 0:
                units = stake * (odds / 100)
            else:
                units = stake * (100 / abs(odds))
            expert.total_units += units
        elif result == "loss":
            expert.total_units -= stake
        # push: no change
        
        # Recalculate metrics
        expert.win_rate = expert.winning_picks / expert.total_picks
        expert.roi = expert.total_units / max(expert.total_picks, 1)
        expert.avg_confidence = (expert.avg_confidence * (expert.total_picks - 1) + 0.5) / expert.total_picks
        
        # Update tier
        self._update_expert_tier(expert)
    
    def _update_expert_tier(self, expert: ExpertProfile):
        """Update expert tier based on performance."""
        for tier, criteria in self.expert_tier_thresholds.items():
            if (expert.total_picks >= criteria["min_picks"] and 
                expert.roi >= criteria["roi"] and 
                expert.win_rate >= criteria["win_rate"]):
                expert.tier = tier
                break
        
        # Calculate influence score
        tier_weights = {"elite": 1.0, "pro": 0.7, "amateur": 0.4, "unknown": 0.1}
        expert.influence_score = (
            tier_weights.get(expert.tier, 0.1) * 0.5 +
            min(expert.followers / 100000, 1.0) * 0.3 +
            min(expert.total_picks / 500, 1.0) * 0.2
        )
    
    def _compute_consensus(self, event_id: str, market: str) -> Optional[CrowdConsensus]:
        """Compute crowd consensus for event/market."""
        key = f"{event_id}:{market}"
        signals_by_side = self.event_signals.get(key, {})
        
        if not signals_by_side:
            return None
        
        # Count signals per side
        side_counts = {side: len(signals) for side, signals in signals_by_side.items()}
        total = sum(side_counts.values())
        
        if total < 5:  # Minimum signals
            return None
        
        # Weight by expert influence and engagement
        weighted_scores = defaultdict(float)
        
        for side, signals in signals_by_side.items():
            for signal in signals:
                # Base weight
                weight = signal.confidence
                
                # Platform weight
                weight *= self.platform_weights.get(signal.platform, 0.5)
                
                # Expert influence
                if signal.author_id in self.experts:
                    expert = self.experts[signal.author_id]
                    weight *= (1 + expert.influence_score)
                
                # Engagement weight (log scale)
                engagement = sum(signal.engagement.values())
                weight *= (1 + np.log1p(engagement) * 0.1)
                
                weighted_scores[side] += weight
        
        # Find consensus
        if not weighted_scores:
            return None
        
        consensus_side = max(weighted_scores, key=weighted_scores.get)
        max_weight = weighted_scores[consensus_side]
        total_weight = sum(weighted_scores.values())
        consensus_strength = max_weight / total_weight if total_weight > 0 else 0
        
        # Expert agreement
        elite_experts = [e for e in self.experts.values() if e.tier == "elite"]
        elite_agree = 0
        elite_total = 0
        
        for expert in elite_experts:
            # Check if expert has signaled on this event
            for side, signals in signals_by_side.items():
                for signal in signals:
                    if signal.author_id == expert.author_id:
                        elite_total += 1
                        if side == consensus_side:
                            elite_agree += 1
                        break
        
        expert_agreement = elite_agree / max(elite_total, 1)
        
        # Contrarian signal: crowd heavily favors one side (>80%)
        contrarian = consensus_strength > 0.8 and total > 20
        
        # Overall sentiment
        all_signals = [s for signals in signals_by_side.values() for s in signals]
        avg_sentiment = np.mean([s.confidence * (1 if s.side == consensus_side else -1) 
                                for s in all_signals]) if all_signals else 0
        
        return CrowdConsensus(
            event_id=event_id,
            market=market,
            total_signals=total,
            side_distribution=side_counts,
            weighted_distribution=dict(weighted_scores),
            consensus_side=consensus_side,
            consensus_strength=consensus_strength,
            expert_agreement=expert_agreement,
            contrarian_signal=contrarian,
            sentiment_score=float(avg_sentiment),
            confidence=min(consensus_strength * expert_agreement * 2, 1.0),
        )
    
    async def _on_consensus_query(self, event: Event) -> None:
        """Handle consensus query."""
        data = event.data
        event_id = data.get("event_id")
        market = data.get("market")
        request_id = data.get("request_id")
        
        consensus = self._compute_consensus(event_id, market)
        
        if consensus:
            self.metrics["consensus_generated"] += 1
            if consensus.contrarian_signal:
                self.metrics["contrarian_opportunities"] += 1
            
            await self.event_bus.publish("consensus.response", {
                "request_id": request_id,
                "event_id": event_id,
                "market": market,
                "consensus_side": consensus.consensus_side,
                "consensus_strength": consensus.consensus_strength,
                "expert_agreement": consensus.expert_agreement,
                "contrarian_signal": consensus.contrarian_signal,
                "sentiment_score": consensus.sentiment_score,
                "confidence": consensus.confidence,
                "total_signals": consensus.total_signals,
                "side_distribution": consensus.side_distribution,
                "weighted_distribution": consensus.weighted_distribution,
            })
        else:
            await self.event_bus.publish("consensus.response", {
                "request_id": request_id,
                "event_id": event_id,
                "market": market,
                "consensus_side": "none",
                "error": "Insufficient signals",
            })
    
    async def _on_game_update(self, event: Event) -> None:
        """Handle live game update - could trigger consensus refresh."""
        pass
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Enhance model prediction with social signals."""
        data = event.data
        event_id = data.get("event_id")
        market = data.get("market")
        request_id = data.get("request_id")
        
        if not event_id or not market:
            return
        
        consensus = self._compute_consensus(event_id, market)
        
        if consensus and consensus.confidence > 0.6:
            # Social signal agrees with model or provides contrarian info
            await self.event_bus.publish("model.prediction_response", {
                "request_id": request_id,
                "social_consensus": consensus.consensus_side,
                "consensus_strength": consensus.consensus_strength,
                "expert_agreement": consensus.expert_agreement,
                "contrarian_signal": consensus.contrarian_signal,
                "sentiment_score": consensus.sentiment_score,
                "social_confidence": consensus.confidence,
            })
    
    def get_metrics(self) -> Dict:
        """Get agent metrics."""
        tier_counts = defaultdict(int)
        for exp in self.experts.values():
            tier_counts[exp.tier] += 1
        
        return {
            **self.metrics,
            "expert_tiers": dict(tier_counts),
            "active_events": len(self.event_signals),
            "cached_consensus": len(self.consensus_cache),
        }


def create_social_intelligence_agent(event_bus: EventBus, config: Dict = None) -> SocialIntelligenceAgent:
    return SocialIntelligenceAgent(event_bus, config or {})