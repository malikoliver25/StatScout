"""
News/Sentiment Agent - NLP analysis of beat writers, press conferences, Twitter.

Features:
- Beat writer credibility scoring
- Injury/lineup leak detection
- Press conference sentiment analysis
- Twitter volume & sentiment spikes
- Real-time alerting on material news
"""
import asyncio
import json
import re
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable
import hashlib

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class Sentiment(str, Enum):
    VERY_BEARISH = "very_bearish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    BULLISH = "bullish"
    VERY_BULLISH = "very_bullish"


class NewsCategory(str, Enum):
    INJURY = "injury"
    LINEUP = "lineup"
    WEATHER = "weather"
    COACHING = "coaching"
    TRADE = "trade"
    SUSPENSION = "suspension"
    PERSONAL = "personal"
    PRACTICE = "practice"
    PRESS_CONFERENCE = "press_conference"
    SOCIAL_MEDIA = "social_media"


@dataclass
class SourceCredibility:
    """Credibility scoring for news sources."""
    source_id: str
    name: str
    source_type: str  # "beat_writer", "team_official", "national_media", "social_media"
    sport: str
    team: Optional[str] = None
    historical_accuracy: float = 0.5
    avg_time_to_market: float = 0.0  # minutes
    followers: int = 0
    verification_status: str = "unverified"
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class NewsItem:
    """A news item with sentiment analysis."""
    id: str
    source_id: str
    source_name: str
    source_type: str
    sport: str
    team: Optional[str]
    category: NewsCategory
    headline: str
    content: str
    url: Optional[str]
    sentiment: Sentiment
    sentiment_score: float  # -1 to 1
    confidence: float  # 0 to 1
    entities: List[str]  # player names, team names
    keywords: List[str]
    published_at: datetime
    ingested_at: datetime = field(default_factory=datetime.utcnow)
    market_impact: float = 0.0  # estimated line move
    raw_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SentimentAlert:
    """Alert for significant sentiment shifts."""
    id: str
    sport: str
    team: Optional[str]
    category: NewsCategory
    sentiment_shift: float  # -1 to 1
    volume_spike: float  # multiple of baseline
    top_items: List[NewsItem]
    estimated_line_move: float
    timestamp: datetime
    acknowledged: bool = False


class NewsSentimentAgent(BaseAgent):
    """
    News/Sentiment Agent - NLP analysis for betting edges.
    
    Sources monitored:
    - Beat writers (team-specific reporters)
    - Official team accounts
    - National media (ESPN, The Athletic, etc.)
    - Press conference transcripts
    - Twitter/X volume & sentiment
    - Reddit/Discord communities
    
    Outputs:
    - Real-time sentiment alerts
    - Source credibility scores
    - Estimated market impact
    - Injury/lineup leak detection
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.ns_config = config.config.get("news_sentiment", {})
        
        # Source registry
        self._sources: Dict[str, SourceCredibility] = {}
        self._news_buffer: deque = deque(maxlen=10000)
        self._alerts: List[SentimentAlert] = []
        
        # NLP components (simplified - would use spaCy/transformers in production)
        self._team_keywords: Dict[str, List[str]] = {}
        self._player_keywords: Dict[str, List[str]] = {}
        self._injury_keywords = ["injury", "injured", "out", "doubtful", "questionable", "probable", 
                                "ir", "reserve", "surgery", "rehab", "concussion", "hamstring",
                                "knee", "ankle", "shoulder", "back", "illness", "covid"]
        self._lineup_keywords = ["start", "bench", "scratch", "lineup", "rotation", "minutes",
                                "rest", "load management", "dnp", "active", "inactive"]
        self._coaching_keywords = ["coach", "fired", "hired", "interim", "playcalling", "scheme",
                                  "offensive coordinator", "defensive coordinator", "head coach"]
        
        # Sentiment lexicons (simplified)
        self._positive_words = ["excellent", "great", "good", "positive", "optimistic", "confident",
                               "healthy", "ready", "cleared", "improving", "progress", "strong"]
        self._negative_words = ["out", "injured", "doubtful", "questionable", "concern", "worried",
                               "setback", "surgery", "rehab", "miss", "absence", "weak", "poor"]
        
        # Volume tracking
        self._volume_baseline: Dict[str, deque] = defaultdict(lambda: deque(maxlen=168))  # 1 week hourly
        self._sentiment_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        
        # Configuration
        self.check_interval = self.ns_config.get("check_interval_seconds", 300)
        self.sentiment_threshold = self.ns_config.get("sentiment_threshold", 0.3)
        self.volume_spike_threshold = self.ns_config.get("volume_spike_threshold", 3.0)
        self.min_confidence = self.ns_config.get("min_confidence", 0.6)
        
        # Database
        self._db = None
        
        # Source configs
        self._source_configs = self.ns_config.get("sources", {})
    
    async def _on_start(self) -> None:
        """Initialize news sentiment agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS news_items (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                sport TEXT NOT NULL,
                team TEXT,
                category TEXT NOT NULL,
                headline TEXT NOT NULL,
                content TEXT NOT NULL,
                url TEXT,
                sentiment TEXT NOT NULL,
                sentiment_score REAL NOT NULL,
                confidence REAL NOT NULL,
                entities_json TEXT,
                keywords_json TEXT,
                published_at TIMESTAMP NOT NULL,
                ingested_at TIMESTAMP NOT NULL,
                market_impact REAL,
                raw_data_json TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS source_credibility (
                source_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                sport TEXT NOT NULL,
                team TEXT,
                historical_accuracy REAL DEFAULT 0.5,
                avg_time_to_market REAL DEFAULT 0,
                followers INTEGER DEFAULT 0,
                verification_status TEXT DEFAULT 'unverified',
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS sentiment_alerts (
                id TEXT PRIMARY KEY,
                sport TEXT NOT NULL,
                team TEXT,
                category TEXT NOT NULL,
                sentiment_shift REAL NOT NULL,
                volume_spike REAL NOT NULL,
                top_items_json TEXT NOT NULL,
                estimated_line_move REAL NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.commit()
        
        # Load sources
        await self._load_sources()
        await self._load_team_keywords()
        
        send_agent_alert(
            self.config.name, "started",
            "News/Sentiment Agent started - monitoring beat writers, press conferences, social media",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "News/Sentiment Agent stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Run periodic news checks."""
        await self._check_all_sources()
        await self._analyze_sentiment_shifts()
        await self._cleanup_old_data()
    
    async def _load_sources(self) -> None:
        """Load source credibility from database."""
        cursor = self._db.execute("SELECT * FROM source_credibility")
        for row in cursor.fetchall():
            source = SourceCredibility(
                source_id=row[0],
                name=row[1],
                source_type=row[2],
                sport=row[3],
                team=row[4],
                historical_accuracy=row[5],
                avg_time_to_market=row[6],
                followers=row[7],
                verification_status=row[8],
                last_updated=datetime.fromisoformat(row[9]) if row[9] else datetime.utcnow()
            )
            self._sources[source.source_id] = source
        
        # Add default sources if empty
        if not self._sources:
            await self._seed_default_sources()
    
    async def _seed_default_sources(self) -> None:
        """Seed default credible sources."""
        default_sources = [
            # NFL beat writers (examples)
            ("adam_schefter", "Adam Schefter", "national_media", "americanfootball_nfl", None, 0.85, 5.0, 9000000, "verified"),
            ("ian_rapoport", "Ian Rapoport", "national_media", "americanfootball_nfl", None, 0.82, 5.0, 800000, "verified"),
            ("tom_pelissero", "Tom Pelissero", "national_media", "americanfootball_nfl", None, 0.80, 5.0, 500000, "verified"),
            # Team-specific would be added per team
        ]
        
        for source_id, name, stype, sport, team, accuracy, ttm, followers, verified in default_sources:
            source = SourceCredibility(
                source_id=source_id,
                name=name,
                source_type=stype,
                sport=sport,
                team=team,
                historical_accuracy=accuracy,
                avg_time_to_market=ttm,
                followers=followers,
                verification_status=verified
            )
            self._sources[source_id] = source
            self._save_source(source)
    
    def _save_source(self, source: SourceCredibility) -> None:
        """Save source to database."""
        self._db.execute(
            """INSERT OR REPLACE INTO source_credibility
               (source_id, name, source_type, sport, team, historical_accuracy,
                avg_time_to_market, followers, verification_status, last_updated)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (source.source_id, source.name, source.source_type, source.sport,
             source.team, source.historical_accuracy, source.avg_time_to_market,
             source.followers, source.verification_status, source.last_updated.isoformat())
        )
        self._db.commit()
    
    async def _load_team_keywords(self) -> None:
        """Load team/player keywords for entity extraction."""
        # In production, would load from database
        # For now, use basic patterns
        pass
    
    async def _check_all_sources(self) -> None:
        """Check all configured sources for new content."""
        # In production, would fetch from:
        # - Twitter API v2
        # - RSS feeds for beat writers
        # - Team official sites
        # - Press conference transcripts
        # - Reddit API
        
        # For now, simulate with mock data
        await self._simulate_source_check()
    
    async def _simulate_source_check(self) -> None:
        """Simulate source checking for development."""
        # This would be replaced with real API calls
        pass
    
    def ingest_news(self, source_id: str, headline: str, content: str, 
                   sport: str, team: Optional[str] = None,
                   url: Optional[str] = None, published_at: Optional[datetime] = None,
                   raw_data: Dict = None) -> Optional[NewsItem]:
        """Ingest a news item and analyze sentiment."""
        source = self._sources.get(source_id)
        if not source:
            return None
        
        # Extract entities
        entities = self._extract_entities(headline + " " + content, sport)
        keywords = self._extract_keywords(headline + " " + content)
        
        # Categorize
        category = self._categorize_news(headline + " " + content)
        
        # Analyze sentiment
        sentiment, score, confidence = self._analyze_sentiment(headline + " " + content, category)
        
        # Estimate market impact
        market_impact = self._estimate_market_impact(sentiment, confidence, category, source)
        
        news_item = NewsItem(
            id=f"news_{uuid.uuid4().hex[:12]}",
            source_id=source_id,
            source_name=source.name,
            source_type=source.source_type,
            sport=sport,
            team=team,
            category=category,
            headline=headline,
            content=content[:500],  # Truncate
            url=url,
            sentiment=sentiment,
            sentiment_score=score,
            confidence=confidence,
            entities=entities,
            keywords=keywords,
            published_at=published_at or datetime.utcnow(),
            market_impact=market_impact,
            raw_data=raw_data or {}
        )
        
        # Store
        self._news_buffer.append(news_item)
        self._save_news_item(news_item)
        
        # Update volume tracking
        key = f"{sport}:{team or 'all'}:{category.value}"
        self._volume_baseline[key].append(1)
        self._sentiment_history[key].append((datetime.utcnow(), news_item.sentiment_score))
        
        # Check for alerts
        if confidence >= self.min_confidence:
            asyncio.create_task(self._check_alert_conditions(news_item, key))
        
        return news_item
    
    def _extract_entities(self, text: str, sport: str) -> List[str]:
        """Extract player/team entities from text."""
        entities = []
        text_lower = text.lower()
        
        # Simple pattern matching for player names (capitalized words)
        # In production, would use NER model
        words = re.findall(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b', text)
        for word in words:
            if len(word) > 3:
                entities.append(word)
        
        return list(set(entities))[:10]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords."""
        keywords = []
        text_lower = text.lower()
        
        all_keywords = (self._injury_keywords + self._lineup_keywords + 
                       self._coaching_keywords)
        
        for kw in all_keywords:
            if kw in text_lower:
                keywords.append(kw)
        
        return list(set(keywords))
    
    def _categorize_news(self, text: str) -> NewsCategory:
        """Categorize news by content."""
        text_lower = text.lower()
        
        if any(kw in text_lower for kw in self._injury_keywords):
            return NewsCategory.INJURY
        elif any(kw in text_lower for kw in self._lineup_keywords):
            return NewsCategory.LINEUP
        elif any(kw in text_lower for kw in self._coaching_keywords):
            return NewsCategory.COACHING
        elif "press conference" in text_lower or "presser" in text_lower:
            return NewsCategory.PRESS_CONFERENCE
        elif "twitter" in text_lower or "tweet" in text_lower or "x.com" in text_lower:
            return NewsCategory.SOCIAL_MEDIA
        else:
            return NewsCategory.PRACTICE
    
    def _analyze_sentiment(self, text: str, category: NewsCategory) -> Tuple[Sentiment, float, float]:
        """Analyze sentiment of text."""
        text_lower = text.lower()
        
        pos_count = sum(1 for w in self._positive_words if w in text_lower)
        neg_count = sum(1 for w in self._negative_words if w in text_lower)
        
        # Adjust for category
        if category == NewsCategory.INJURY:
            neg_count *= 1.5  # Injuries are inherently negative
        elif category == NewsCategory.LINEUP:
            # Lineup changes can be positive or negative
            pass
        
        total = pos_count + neg_count
        if total == 0:
            return Sentiment.NEUTRAL, 0.0, 0.3
        
        score = (pos_count - neg_count) / total
        confidence = min(0.9, total * 0.1)
        
        if score >= 0.5:
            return Sentiment.VERY_BULLISH, score, confidence
        elif score >= 0.2:
            return Sentiment.BULLISH, score, confidence
        elif score <= -0.5:
            return Sentiment.VERY_BEARISH, score, confidence
        elif score <= -0.2:
            return Sentiment.BEARISH, score, confidence
        else:
            return Sentiment.NEUTRAL, score, confidence
    
    def _estimate_market_impact(self, sentiment: Sentiment, confidence: float, 
                               category: NewsCategory, source: SourceCredibility) -> float:
        """Estimate line move in points/cents."""
        base_impact = {
            Sentiment.VERY_BULLISH: 1.5,
            Sentiment.BULLISH: 0.8,
            Sentiment.NEUTRAL: 0.0,
            Sentiment.BEARISH: -0.8,
            Sentiment.VERY_BEARISH: -1.5
        }
        
        impact = base_impact[sentiment] * confidence
        
        # Adjust for category
        category_multiplier = {
            NewsCategory.INJURY: 2.0,
            NewsCategory.LINEUP: 1.5,
            NewsCategory.COACHING: 1.0,
            NewsCategory.WEATHER: 1.0,
            NewsCategory.TRADE: 2.5,
            NewsCategory.SUSPENSION: 1.5,
        }
        impact *= category_multiplier.get(category, 1.0)
        
        # Adjust for source credibility
        impact *= source.historical_accuracy
        
        return impact
    
    async def _check_alert_conditions(self, item: NewsItem, volume_key: str) -> None:
        """Check if news item triggers alert."""
        # Volume spike check
        baseline = self._volume_baseline.get(volume_key, deque())
        if len(baseline) >= 24:  # At least 24 hours baseline
            avg_volume = sum(baseline) / len(baseline)
            current_volume = len(self._volume_baseline[volume_key])
            if current_volume > avg_volume * self.volume_spike_threshold:
                await self._send_volume_alert(item, volume_key, current_volume / max(avg_volume, 1))
        
        # Sentiment shift check
        history = self._sentiment_history.get(volume_key, deque())
        if len(history) >= 10:
            recent_scores = [s for _, s in list(history)[-10:]]
            older_scores = [s for _, s in list(history)[-50:-10]] if len(history) >= 50 else []
            if older_scores:
                recent_avg = sum(recent_scores) / len(recent_scores)
                older_avg = sum(older_scores) / len(older_scores)
                shift = recent_avg - older_avg
                if abs(shift) > self.sentiment_threshold:
                    await self._send_sentiment_shift_alert(item, volume_key, shift)
        
        # High impact single item
        if abs(item.market_impact) >= 2.0 and item.confidence >= 0.8:
            await self._send_high_impact_alert(item)
    
    async def _send_volume_alert(self, item: NewsItem, key: str, spike_multiple: float) -> None:
        """Send volume spike alert."""
        alert = SentimentAlert(
            id=f"alert_{uuid.uuid4().hex[:12]}",
            sport=item.sport,
            team=item.team,
            category=item.category,
            sentiment_shift=0.0,
            volume_spike=spike_multiple,
            top_items=[item],
            estimated_line_move=item.market_impact,
            timestamp=datetime.utcnow()
        )
        self._alerts.append(alert)
        await self._send_alert(alert)
    
    async def _send_sentiment_shift_alert(self, item: NewsItem, key: str, shift: float) -> None:
        """Send sentiment shift alert."""
        alert = SentimentAlert(
            id=f"alert_{uuid.uuid4().hex[:12]}",
            sport=item.sport,
            team=item.team,
            category=item.category,
            sentiment_shift=shift,
            volume_spike=1.0,
            top_items=[item],
            estimated_line_move=item.market_impact,
            timestamp=datetime.utcnow()
        )
        self._alerts.append(alert)
        await self._send_alert(alert)
    
    async def _send_high_impact_alert(self, item: NewsItem) -> None:
        """Send high impact single item alert."""
        alert = SentimentAlert(
            id=f"alert_{uuid.uuid4().hex[:12]}",
            sport=item.sport,
            team=item.team,
            category=item.category,
            sentiment_shift=item.sentiment_score,
            volume_spike=1.0,
            top_items=[item],
            estimated_line_move=item.market_impact,
            timestamp=datetime.utcnow()
        )
        self._alerts.append(alert)
        await self._send_alert(alert)
    
    async def _send_alert(self, alert: SentimentAlert) -> None:
        """Send alert via event bus and notification."""
        import json
        self._db.execute(
            """INSERT INTO sentiment_alerts
               (id, sport, team, category, sentiment_shift, volume_spike,
                top_items_json, estimated_line_move, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (alert.id, alert.sport, alert.team, alert.category.value,
             alert.sentiment_shift, alert.volume_spike,
             json.dumps([i.__dict__ for i in alert.top_items], default=str),
             alert.estimated_line_move, alert.timestamp.isoformat())
        )
        self._db.commit()
        
        if self.event_bus:
            await self.event_bus.publish("news.sentiment_alert", {
                "alert": alert.__dict__
            })
        
        send_agent_alert(
            self.config.name, f"sentiment_{alert.category.value}",
            f"Sentiment Alert: {alert.sport} {alert.team or ''} - "
            f"Shift: {alert.sentiment_shift:.2f}, Volume: {alert.volume_spike:.1f}x, "
            f"Est. Move: {alert.estimated_line_move:.1f} pts",
            priority=1 if abs(alert.estimated_line_move) >= 2.0 else 2
        )
    
    def _save_news_item(self, item: NewsItem) -> None:
        """Save news item to database."""
        import json
        self._db.execute(
            """INSERT INTO news_items
               (id, source_id, source_name, source_type, sport, team, category,
                headline, content, url, sentiment, sentiment_score, confidence,
                entities_json, keywords_json, published_at, ingested_at,
                market_impact, raw_data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (item.id, item.source_id, item.source_name, item.source_type,
             item.sport, item.team, item.category.value, item.headline,
             item.content, item.url, item.sentiment.value, item.sentiment_score,
             item.confidence, json.dumps(item.entities), json.dumps(item.keywords),
             item.published_at.isoformat(), item.ingested_at.isoformat(),
             item.market_impact, json.dumps(item.raw_data))
        )
        self._db.commit()
    
    async def _analyze_sentiment_shifts(self) -> None:
        """Analyze sentiment shifts across all tracked keys."""
        for key, history in self._sentiment_history.items():
            if len(history) < 20:
                continue
            
            recent = [s for _, s in list(history)[-10:]]
            older = [s for _, s in list(history)[-50:-10]] if len(history) >= 50 else []
            
            if older:
                recent_avg = sum(recent) / len(recent)
                older_avg = sum(older) / len(older)
                shift = recent_avg - older_avg
                
                if abs(shift) > self.sentiment_threshold * 2:
                    # Significant shift - would trigger deeper analysis
                    pass
    
    async def _cleanup_old_data(self) -> None:
        """Clean up old data."""
        cutoff = datetime.utcnow() - timedelta(days=30)
        
        # Clean database
        self._db.execute(
            "DELETE FROM news_items WHERE ingested_at < ?",
            (cutoff.isoformat(),)
        )
        self._db.execute(
            "DELETE FROM sentiment_alerts WHERE timestamp < ?",
            ((datetime.utcnow() - timedelta(days=90)).isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_recent_news(self, sport: Optional[str] = None, team: Optional[str] = None,
                       category: Optional[NewsCategory] = None,
                       hours: int = 24) -> List[NewsItem]:
        """Get recent news items."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        items = [n for n in self._news_buffer if n.ingested_at > cutoff]
        
        if sport:
            items = [n for n in items if n.sport == sport]
        if team:
            items = [n for n in items if n.team == team]
        if category:
            items = [n for n in items if n.category == category]
        
        return sorted(items, key=lambda x: x.ingested_at, reverse=True)
    
    def get_sentiment_summary(self, sport: str, team: Optional[str] = None,
                             hours: int = 24) -> Dict[str, Any]:
        """Get sentiment summary for sport/team."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        items = [n for n in self._news_buffer 
                if n.ingested_at > cutoff and n.sport == sport
                and (team is None or n.team == team)]
        
        if not items:
            return {"status": "no_data", "sport": sport, "team": team}
        
        sentiment_counts = defaultdict(int)
        total_score = 0
        total_confidence = 0
        
        for item in items:
            sentiment_counts[item.sentiment.value] += 1
            total_score += item.sentiment_score * item.confidence
            total_confidence += item.confidence
        
        avg_score = total_score / total_confidence if total_confidence > 0 else 0
        
        return {
            "sport": sport,
            "team": team,
            "period_hours": hours,
            "total_items": len(items),
            "sentiment_distribution": dict(sentiment_counts),
            "avg_sentiment_score": avg_score,
            "avg_confidence": total_confidence / len(items) if items else 0,
            "categories": dict(Counter(i.category.value for i in items))
        }
    
    def get_recent_alerts(self, hours: int = 24) -> List[SentimentAlert]:
        """Get recent sentiment alerts."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [a for a in self._alerts if a.timestamp > cutoff]
    
    def get_source_credibility(self, source_id: str) -> Optional[SourceCredibility]:
        """Get source credibility."""
        return self._sources.get(source_id)
    
    def update_source_accuracy(self, source_id: str, correct: bool) -> None:
        """Update source accuracy based on outcome."""
        source = self._sources.get(source_id)
        if source:
            # Simple Bayesian update
            alpha = source.historical_accuracy * 100
            beta = 100 - alpha
            if correct:
                alpha += 1
            else:
                beta += 1
            source.historical_accuracy = alpha / (alpha + beta)
            source.last_updated = datetime.utcnow()
            self._save_source(source)


from collections import Counter


# ============================================================
# Convenience
# ============================================================

async def create_news_sentiment_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> NewsSentimentAgent:
    """Create and start news sentiment agent."""
    agent_config = AgentConfig(
        name="news_sentiment",
        interval_seconds=300,
        config=config or {}
    )
    agent = NewsSentimentAgent(agent_config, event_bus)
    await agent.start()
    return agent