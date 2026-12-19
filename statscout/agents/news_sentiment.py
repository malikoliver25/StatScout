"""
NewsSentimentAgent - News and sentiment analysis for sports betting.

Handles:
- Beat reporter Twitter/RSS monitoring
- Injury/lineup/weather classification
- Line move attribution
- Integration with AlternativeDataAgent
"""
from typing import Dict, List, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum
import asyncio
import json
import os
import re
import hashlib
import uuid

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class NewsSourceType(str, Enum):
    """Types of news sources."""
    BEAT_REPORTER_RSS = "beat_reporter_rss"
    BEAT_REPORTER_BLUESKY = "beat_reporter_bluesky"
    LOCAL_PAPER = "local_paper"
    NATIONAL_OUTLET = "national_outlet"
    TEAM_OFFICIAL = "team_official"
    LEAGUE_OFFICIAL = "league_official"
    INJURY_REPORT = "injury_report"
    WEATHER_SERVICE = "weather_service"


class NewsCategory(str, Enum):
    """News classification categories."""
    INJURY = "injury"
    LINEUP_CHANGE = "lineup_change"
    WEATHER = "weather"
    MOTIVATIONAL = "motivational"  # Rest, revenge games, etc.
    SCHEME_CHANGE = "scheme_change"
    COACHING_DECISION = "coaching_decision"
    PERSONAL = "personal"  # Off-field issues
    CONTRACT = "contract"
    TRADE = "trade"
    SUSPENSION = "suspension"
    ROSTER_MOVE = "roster_move"
    PRACTICE_REPORT = "practice_report"
    OTHER = "other"


class SignalDirection(str, Enum):
    """Expected line move direction."""
    HOME_FAVORABLE = "home_favorable"
    AWAY_FAVORABLE = "away_favorable"
    TOTAL_OVER = "total_over"
    TOTAL_UNDER = "total_under"
    NEUTRAL = "neutral"


@dataclass
class NewsSource:
    """News source configuration."""
    source_id: str
    name: str
    source_type: NewsSourceType
    team: str = ""  # Team they cover (empty = national)
    sport: str = ""
    rss_url: str = ""
    bluesky_handle: str = ""      # Bluesky handle (e.g., "reporter.bsky.social")
    bluesky_app_password: str = "" # Bluesky app password for AT Protocol auth
    reliability_score: float = 0.7  # 0-1
    latency_ms: int = 0  # Typical latency
    enabled: bool = True


@dataclass
class NewsItem:
    """Parsed news item."""
    item_id: str
    source: NewsSource
    title: str
    content: str
    url: str
    published_at: datetime
    category: NewsCategory
    entities: Dict[str, Any] = field(default_factory=dict)  # players, teams, etc.
    sentiment: float = 0.0  # -1 to 1
    confidence: float = 0.5
    direction: SignalDirection = SignalDirection.NEUTRAL
    magnitude_estimate: float = 0.0  # Expected line move in points/%
    raw_data: Dict = field(default_factory=dict)


@dataclass
class LineMoveAttribution:
    """Attribution of line move to news."""
    event_id: str
    market: str
    line_before: float
    line_after: float
    move_bps: float
    news_items: List[NewsItem]
    attribution_confidence: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class NewsSentimentConfig:
    """Configuration for News Sentiment Agent."""
    # Source configs
    sources: List[Dict] = field(default_factory=list)
    
    # Polling intervals (seconds)
    bluesky_poll_interval: int = 60
    rss_poll_interval: int = 300
    injury_report_poll_interval: int = 600
    
    # Classification
    min_confidence_threshold: float = 0.5
    min_reliability_for_alert: float = 0.7
    
    # Line move attribution
    attribution_window_minutes: int = 30
    min_line_move_bps: float = 50.0  # Minimum move to attribute
    
    # Keywords for classification
    injury_keywords: List[str] = field(default_factory=lambda: [
        "injury", "injured", "hurt", "questionable", "doubtful", "out",
        "ir", "reserve", "concussion", "knee", "ankle", "shoulder",
        "hamstring", "quad", "calf", "rib", "back", "illness", "sick"
    ])
    lineup_keywords: List[str] = field(default_factory=lambda: [
        "starting", "starts", "active", "inactive", "scratch", "bench",
        "healthy scratch", "rotation", "depth chart", "replaces", "promoted"
    ])
    weather_keywords: List[str] = field(default_factory=lambda: [
        "rain", "snow", "wind", "cold", "heat", "temperature", "degrees",
        "precipitation", "storm", "dome", "roof", "indoor", "outdoor"
    ])
    
    # Team/sport mapping
    team_aliases: Dict[str, List[str]] = field(default_factory=dict)


class NewsSentimentAgent(BaseAgent):
    """
    News Sentiment Agent - Monitors news sources for betting-relevant information.
    
    Responsibilities:
    - Monitor beat reporters (Twitter, RSS)
    - Classify news by category (injury, lineup, weather, etc.)
    - Estimate line move direction and magnitude
    - Attribute line moves to news events
    - Integrate with AlternativeDataAgent
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.ns_config = NewsSentimentConfig(**config.config.get("news_sentiment", {}))
        self._db = None
        
        # Sources
        self._sources: Dict[str, NewsSource] = {}
        self._source_by_team: Dict[str, List[NewsSource]] = defaultdict(list)
        
        # News cache
        self._news_cache: Dict[str, NewsItem] = {}  # item_id -> NewsItem
        self._recent_news: deque = deque(maxlen=10000)
        
        # Line move tracking for attribution
        self._line_moves: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
        # Classification patterns (compiled regex)
        self._compile_patterns()
        
        # NLP models (lazy loaded)
        self._nlp = None
        self._sentiment_analyzer = None
        
        # Polling tasks
        self._polling_tasks: Dict[str, asyncio.Task] = {}
        
    def _compile_patterns(self) -> None:
        """Compile regex patterns for classification."""
        self._injury_pattern = re.compile(
            r'\b(' + '|'.join(self.ns_config.injury_keywords) + r')\b', re.IGNORECASE
        )
        self._lineup_pattern = re.compile(
            r'\b(' + '|'.join(self.ns_config.lineup_keywords) + r')\b', re.IGNORECASE
        )
        self._weather_pattern = re.compile(
            r'\b(' + '|'.join(self.ns_config.weather_keywords) + r')\b', re.IGNORECASE
        )
    
    async def _on_start(self) -> None:
        """Initialize news sentiment agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Load sources from config
        await self._load_sources()
        
        if self.event_bus:
            self.event_bus.subscribe("odds.line_move", self._on_line_move)
            self.event_bus.subscribe("news.raw", self._on_raw_news)
        
        # Start polling tasks (fallback)
        await self._start_polling()
        
        # Start Bluesky firehose (real-time)
        self._firehose_task = asyncio.create_task(self._start_bluesky_firehose())
        self._polling_tasks['bluesky_firehose'] = self._firehose_task
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "News Sentiment Agent started",
        #     priority=2
        # )
        print(f"[NewsSentimentAgent] Started with {len(self._sources)} sources")
    
    async def _on_stop(self) -> None:
        """Stop news sentiment agent."""
        # Cancel polling tasks
        for task in self._polling_tasks.values():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        if self._db:
            self._db.close()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "News Sentiment Agent stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        await self._cleanup_old_news()
        await self._check_source_health()
    
    async def _load_sources(self) -> None:
        """Load news sources from config and database."""
        # From config
        for src_config in self.ns_config.sources:
            source = NewsSource(**src_config)
            self._sources[source.source_id] = source
            if source.team:
                self._source_by_team[source.team].append(source)
        
        # From database
        if self._db:
            try:
                rows = self._db.execute("""
                    SELECT source_id, name, source_type, team, sport,
                           rss_url, bluesky_handle, bluesky_app_password, reliability_score, latency_ms, enabled
                    FROM news_sources
                    WHERE enabled = 1
                """).fetchall()
                for row in rows:
                    row_dict = dict(row)
                    # Skip legacy Twitter sources (not free)
                    if row_dict.get("source_type") == "beat_reporter_twitter":
                        continue
                    # Convert source_type string to enum
                    if isinstance(row_dict.get("source_type"), str):
                        try:
                            row_dict["source_type"] = NewsSourceType(row_dict["source_type"])
                        except ValueError:
                            print(f"[NewsSentimentAgent] Unknown source_type: {row_dict['source_type']}")
                            continue
                    source = NewsSource(**row_dict)
                    self._sources[source.source_id] = source
                    if source.team:
                        self._source_by_team[source.team].append(source)
            except Exception as e:
                print(f"[NewsSentimentAgent] Error loading sources: {e}")
    
    async def _start_polling(self) -> None:
        """Start polling tasks for each source type."""
        # Bluesky polling
        bluesky_sources = [s for s in self._sources.values() 
                          if s.source_type == NewsSourceType.BEAT_REPORTER_BLUESKY and s.enabled]
        if bluesky_sources:
            self._polling_tasks['bluesky'] = asyncio.create_task(
                self._poll_bluesky_loop(bluesky_sources)
            )
        
        # RSS polling
        rss_sources = [s for s in self._sources.values() 
                      if s.source_type == NewsSourceType.BEAT_REPORTER_RSS and s.enabled]
        if rss_sources:
            self._polling_tasks['rss'] = asyncio.create_task(
                self._poll_rss_loop(rss_sources)
            )
        
        # Injury report polling
        injury_sources = [s for s in self._sources.values() 
                         if s.source_type == NewsSourceType.INJURY_REPORT and s.enabled]
        if injury_sources:
            self._polling_tasks['injury'] = asyncio.create_task(
                self._poll_injury_reports_loop(injury_sources)
            )
    
    async def _poll_bluesky_loop(self, sources: List[NewsSource]) -> None:
        """Poll Bluesky sources."""
        while True:
            try:
                for source in sources:
                    await self._poll_bluesky_source(source)
                
                await asyncio.sleep(self.ns_config.bluesky_poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[NewsSentimentAgent] Bluesky polling error: {e}")
                await asyncio.sleep(300)
    
    async def _poll_bluesky_source(self, source: NewsSource) -> None:
        """Poll a single Bluesky source using AT Protocol (fallback for dry-run or if firehose unavailable)."""
        if not source.bluesky_handle:
            return
        
        # In dry-run mode, generate mock data
        if os.environ.get('STATSCOUT_DRY_RUN') == '1':
            mock_post = {
                "source_id": source.source_id,
                "title": f"Bluesky post from {source.name}",
                "content": f"Simulated Bluesky post from {source.bluesky_handle} about injury update",
                "url": f"https://bsky.app/profile/{source.bluesky_handle}/post/1234567890",
                "published_at": datetime.utcnow().isoformat(),
                "source_type": source.source_type.value
            }
            if self.event_bus:
                await self.event_bus.publish("news.raw", mock_post)
            return
        
        # Real Bluesky AT Protocol polling (fallback)
        try:
            from atproto import Client
            
            client = Client()
            if source.bluesky_app_password:
                client.login(source.bluesky_handle, source.bluesky_app_password)
            else:
                app_password = os.environ.get('BLUESKY_APP_PASSWORD')
                if app_password:
                    client.login(source.bluesky_handle, app_password)
                else:
                    print(f"[NewsSentimentAgent] No Bluesky app password for {source.bluesky_handle}")
                    return
            
            posts = client.search_posts(q=f"from:{source.bluesky_handle}", limit=10)
            
            for post in posts.posts:
                text = getattr(post.record, 'text', '')
                if not text:
                    continue
                
                news_item = {
                    "source_id": source.source_id,
                    "title": f"Bluesky: {source.name}",
                    "content": text,
                    "url": f"https://bsky.app/profile/{source.bluesky_handle}/post/{post.uri.split('/')[-1]}",
                    "published_at": getattr(post.record, 'created_at', datetime.utcnow().isoformat()),
                    "source_type": source.source_type.value
                }
                
                if self.event_bus:
                    await self.event_bus.publish("news.raw", news_item)
                    
        except ImportError:
            print(f"[NewsSentimentAgent] atproto not installed - skipping Bluesky for {source.bluesky_handle}")
        except Exception as e:
            print(f"[NewsSentimentAgent] Bluesky error for {source.bluesky_handle}: {e}")
    
    async def _start_bluesky_firehose(self) -> None:
        """Start Bluesky firehose WebSocket for real-time events (replaces polling)."""
        if os.environ.get('STATSCOUT_DRY_RUN') == '1':
            print("[NewsSentimentAgent] Dry-run: skipping firehose connection")
            return
        
        # Get all enabled Bluesky handles
        bluesky_sources = [s for s in self._sources.values() 
                          if s.source_type == NewsSourceType.BEAT_REPORTER_BLUESKY and s.enabled]
        
        if not bluesky_sources:
            return
        
        handles = {s.bluesky_handle for s in bluesky_sources if s.bluesky_handle}
        print(f"[NewsSentimentAgent] Starting Bluesky firehose for {len(handles)} handles")
        
        # Firehose WebSocket URL
        firehose_url = "wss://bsky.network/xrpc/com.atproto.sync.subscribeRepos"
        
        reconnect_delay = 5
        max_reconnect_delay = 60
        
        while True:
            try:
                import websockets
                import json
                import base64
                
                async with websockets.connect(firehose_url) as ws:
                    print("[NewsSentimentAgent] Connected to Bluesky firehose")
                    reconnect_delay = 5  # Reset on successful connection
                    
                    async for message in ws:
                        try:
                            data = json.loads(message)
                            
                            # Parse firehose message (CAR format)
                            if data.get("op") != 1:  # 1 = commit
                                continue
                            
                            # Extract repo (DID) and operations
                            repo = data.get("repo")
                            ops = data.get("ops", [])
                            
                            for op in ops:
                                if op.get("action") != "create":
                                    continue
                                
                                # Check if this is a post record
                                path = op.get("path", "")
                                if not path.startswith("app.bsky.feed.post/"):
                                    continue
                                
                                record = op.get("record", {})
                                if not record:
                                    continue
                                
                                # Check if author is in our tracked handles
                                # Note: repo is DID, we'd need a handle->DID mapping
                                # For now, process all posts and filter by text content
                                text = record.get("text", "")
                                if not text:
                                    continue
                                
                                # Check if any tracked handle is mentioned or if this is a reply to tracked handle
                                # In production, maintain a DID->handle mapping
                                # For now, publish all and let downstream filter
                                
                                news_item = {
                                    "source_id": f"firehose_{repo}",
                                    "title": "Bluesky Firehose",
                                    "content": text,
                                    "url": f"https://bsky.app/profile/{repo}/post/{path.split('/')[-1]}",
                                    "published_at": record.get("createdAt", datetime.utcnow().isoformat()),
                                    "source_type": "beat_reporter_bluesky",
                                    "firehose": True
                                }
                                
                                if self.event_bus:
                                    await self.event_bus.publish("news.raw", news_item)
                                    
                        except json.JSONDecodeError:
                            continue
                        except Exception as e:
                            print(f"[NewsSentimentAgent] Firehose message error: {e}")
                            continue
                            
            except websockets.exceptions.ConnectionClosed:
                print("[NewsSentimentAgent] Firehose connection closed, reconnecting...")
            except Exception as e:
                print(f"[NewsSentimentAgent] Firehose error: {e}")
            
            # Exponential backoff
            await asyncio.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
    
    async def _poll_rss_loop(self, sources: List[NewsSource]) -> None:
        """Poll RSS feeds."""
        while True:
            try:
                for source in sources:
                    await self._poll_rss_source(source)
                
                await asyncio.sleep(self.ns_config.rss_poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[NewsSentimentAgent] RSS polling error: {e}")
                await asyncio.sleep(300)
    
    async def _poll_rss_source(self, source: NewsSource) -> None:
        """Poll a single RSS feed using feedparser."""
        if not source.rss_url:
            return
        
        # In dry-run mode, generate mock data
        if os.environ.get('STATSCOUT_DRY_RUN') == '1':
            mock_article = {
                "source_id": source.source_id,
                "title": f"Article from {source.name}",
                "content": f"Simulated RSS article from {source.name} about team update",
                "url": f"https://example.com/article/12345",
                "published_at": datetime.utcnow().isoformat(),
                "source_type": source.source_type.value
            }
            if self.event_bus:
                await self.event_bus.publish("news.raw", mock_article)
            return
        
        try:
            import feedparser
            feed = feedparser.parse(source.rss_url)
            
            for entry in feed.entries[:10]:  # Limit to 10 most recent
                # Check if already processed (use entry.id or link as dedup key)
                dedup_key = f"{source.source_id}:{entry.link}"
                
                # In production: check against processed cache
                # For now, process all
                
                title = entry.get('title', '')
                content = entry.get('summary', entry.get('description', ''))
                url = entry.get('link', '')
                published = entry.get('published', datetime.utcnow().isoformat())
                
                # Try to parse published date
                try:
                    published_dt = datetime.fromisoformat(published.replace('Z', '+00:00'))
                except (ValueError, AttributeError):
                    published_dt = datetime.utcnow()
                
                news_item = {
                    "source_id": source.source_id,
                    "title": title,
                    "content": content,
                    "url": url,
                    "published_at": published_dt.isoformat(),
                    "source_type": source.source_type.value
                }
                
                if self.event_bus:
                    await self.event_bus.publish("news.raw", news_item)
                    
        except Exception as e:
            print(f"[NewsSentimentAgent] Error parsing RSS from {source.rss_url}: {e}")
    
    async def _poll_injury_reports_loop(self, sources: List[NewsSource]) -> None:
        """Poll official injury reports."""
        while True:
            try:
                for source in sources:
                    await self._poll_injury_report(source)
                
                await asyncio.sleep(self.ns_config.injury_report_poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[NewsSentimentAgent] Injury report polling error: {e}")
                await asyncio.sleep(600)
    
    async def _poll_injury_report(self, source: NewsSource) -> None:
        """Poll official injury report."""
        # In production: parse NFL/NHL/NBA official injury reports
        pass
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_raw_news(self, event: Event) -> None:
        """Handle raw news input (from external collectors)."""
        data = event.data
        source_id = data.get("source_id", "")
        source = self._sources.get(source_id)
        
        if not source:
            return
        
        # Parse and classify
        news_item = await self._parse_news(source, data)
        if news_item:
            await self._process_news_item(news_item)
    
    async def _on_line_move(self, event: Event) -> None:
        """Handle line move for attribution."""
        data = event.data
        event_id = data.get("event_id", "")
        market = data.get("market", "")
        old_line = data.get("old_line", 0)
        new_line = data.get("new_line", 0)
        move_bps = data.get("move_bps", 0)
        
        if abs(move_bps) < self.ns_config.min_line_move_bps:
            return
        
        # Store for attribution
        key = f"{event_id}:{market}"
        self._line_moves[key].append({
            "line_before": old_line,
            "line_after": new_line,
            "move_bps": move_bps,
            "timestamp": datetime.utcnow()
        })
        
        # Attempt attribution
        await self._attribute_line_move(event_id, market, old_line, new_line, move_bps)
    
    # ============================================================
    # News Processing
    # ============================================================
    
    async def _parse_news(self, source: NewsSource, data: Dict) -> Optional[NewsItem]:
        """Parse raw news data into NewsItem."""
        title = data.get("title", "")
        content = data.get("content", "")
        url = data.get("url", "")
        published_str = data.get("published_at", "")
        
        try:
            published_at = datetime.fromisoformat(published_str.replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            published_at = datetime.utcnow()
        
        # Generate unique ID
        content_hash = hashlib.md5(f"{title}{content}{published_at}".encode()).hexdigest()[:12]
        item_id = f"{source.source_id}:{content_hash}"
        
        # Check if already processed
        if item_id in self._news_cache:
            return None
        
        # Classify
        category, entities = self._classify_news(title, content, source)
        
        # Sentiment analysis
        sentiment = await self._analyze_sentiment(title + " " + content)
        
        # Estimate line move direction and magnitude
        direction, magnitude = self._estimate_line_impact(category, entities, sentiment, source)
        
        # Confidence based on source reliability and classification confidence
        confidence = min(1.0, source.reliability_score * 0.7 + 0.3)
        
        news_item = NewsItem(
            item_id=item_id,
            source=source,
            title=title,
            content=content,
            url=url,
            published_at=published_at,
            category=category,
            entities=entities,
            sentiment=sentiment,
            confidence=confidence,
            direction=direction,
            magnitude_estimate=magnitude,
            raw_data=data
        )
        
        return news_item
    
    def _classify_news(self, title: str, content: str, source: NewsSource) -> Tuple[NewsCategory, Dict]:
        """Classify news by category and extract entities."""
        text = f"{title} {content}".lower()
        
        # Check injury
        if self._injury_pattern.search(text):
            return self._extract_injury_entities(text, source)
        
        # Check lineup
        if self._lineup_pattern.search(text):
            return self._extract_lineup_entities(text, source)
        
        # Check weather
        if self._weather_pattern.search(text):
            return self._extract_weather_entities(text, source)
        
        # Check other categories
        if any(kw in text for kw in ["trade", "traded", "acquired"]):
            return NewsCategory.TRADE, {"type": "trade"}
        
        if any(kw in text for kw in ["suspended", "suspension", "ban"]):
            return NewsCategory.SUSPENSION, {"type": "suspension"}
        
        if any(kw in text for kw in ["contract", "extension", "sign", "released"]):
            return NewsCategory.CONTRACT, {"type": "contract"}
        
        if any(kw in text for kw in ["coach", "coordinator", "scheme", "system", "playcall"]):
            return NewsCategory.SCHEME_CHANGE, {"type": "scheme"}
        
        if any(kw in text for kw in ["rest", "load management", "maintenance", "dnp"]):
            return NewsCategory.MOTIVATIONAL, {"type": "rest"}
        
        # Default
        return NewsCategory.OTHER, {}
    
    def _extract_injury_entities(self, text: str, source: NewsSource) -> Tuple[NewsCategory, Dict]:
        """Extract injury-related entities."""
        entities = {"type": "injury", "players": [], "body_parts": [], "status": []}
        
        # Extract player names (simplified - in production use NER)
        # Look for capitalized names near injury keywords
        player_pattern = re.compile(r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b')
        potential_players = player_pattern.findall(text)
        entities["players"] = potential_players[:5]  # Limit
        
        # Body parts
        body_parts = ["knee", "ankle", "shoulder", "hamstring", "quad", "calf", 
                     "rib", "back", "concussion", "foot", "hand", "wrist", "elbow"]
        for part in body_parts:
            if part in text:
                entities["body_parts"].append(part)
        
        # Status
        statuses = ["out", "doubtful", "questionable", "probable", "ir", "reserve"]
        for status in statuses:
            if status in text:
                entities["status"].append(status)
        
        return NewsCategory.INJURY, entities
    
    def _extract_lineup_entities(self, text: str, source: NewsSource) -> Tuple[NewsCategory, Dict]:
        """Extract lineup-related entities."""
        entities = {"type": "lineup", "players": [], "action": []}
        
        player_pattern = re.compile(r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b')
        potential_players = player_pattern.findall(text)
        entities["players"] = potential_players[:5]
        
        actions = ["start", "starts", "starting", "active", "inactive", "scratch", 
                  "bench", "promote", "demote", "replace"]
        for action in actions:
            if action in text:
                entities["action"].append(action)
        
        return NewsCategory.LINEUP_CHANGE, entities
    
    def _extract_weather_entities(self, text: str, source: NewsSource) -> Tuple[NewsCategory, Dict]:
        """Extract weather-related entities."""
        entities = {"type": "weather", "conditions": [], "temperature": None, "wind": None}
        
        conditions = ["rain", "snow", "wind", "cold", "heat", "storm", "clear", "cloudy"]
        for cond in conditions:
            if cond in text:
                entities["conditions"].append(cond)
        
        # Extract temperature
        temp_match = re.search(r'(\d+)\s*degrees?', text)
        if temp_match:
            entities["temperature"] = int(temp_match.group(1))
        
        # Extract wind
        wind_match = re.search(r'wind\s*(\d+)\s*mph', text)
        if wind_match:
            entities["wind"] = int(wind_match.group(1))
        
        return NewsCategory.WEATHER, entities
    
    async def _analyze_sentiment(self, text: str) -> float:
        """Analyze sentiment of text (-1 to 1)."""
        # Try VADER if available
        if self._sentiment_analyzer is None:
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                self._sentiment_analyzer = SentimentIntensityAnalyzer()
            except ImportError:
                self._sentiment_analyzer = False
        
        if self._sentiment_analyzer:
            scores = self._sentiment_analyzer.polarity_scores(text)
            return scores['compound']
        
        # Fallback: simple keyword-based
        positive_words = ["good", "great", "excellent", "positive", "healthy", "ready", 
                         "cleared", "activated", "starting", "improved"]
        negative_words = ["bad", "poor", "negative", "injured", "hurt", "out", "doubtful",
                         "questionable", "sick", "illness", "concussion", "surgery"]
        
        text_lower = text.lower()
        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)
        
        if pos_count + neg_count == 0:
            return 0.0
        
        return (pos_count - neg_count) / (pos_count + neg_count)
    
    def _estimate_line_impact(self, category: NewsCategory, entities: Dict, 
                               sentiment: float, source: NewsSource) -> Tuple[SignalDirection, float]:
        """Estimate line move direction and magnitude."""
        base_magnitude = 0.0
        direction = SignalDirection.NEUTRAL
        
        if category == NewsCategory.INJURY:
            # Key player injury = significant move
            is_key_player = any("qb" in p.lower() or "quarterback" in p.lower() 
                              or "star" in p.lower() for p in entities.get("players", []))
            status = entities.get("status", [])
            
            if "out" in status or "ir" in status:
                base_magnitude = 3.0 if is_key_player else 1.5
            elif "doubtful" in status:
                base_magnitude = 2.0 if is_key_player else 1.0
            elif "questionable" in status:
                base_magnitude = 1.0 if is_key_player else 0.5
            
            # Direction: injury hurts the player's team
            # Would need team context - simplified
            direction = SignalDirection.AWAY_FAVORABLE  # Placeholder
        
        elif category == NewsCategory.LINEUP_CHANGE:
            action = entities.get("action", [])
            if "start" in str(action) or "active" in str(action):
                base_magnitude = 1.0  # Positive for player's team
            elif "scratch" in str(action) or "inactive" in str(action):
                base_magnitude = 1.5  # Negative for player's team
        
        elif category == NewsCategory.WEATHER:
            conditions = entities.get("conditions", [])
            wind = entities.get("wind", 0)
            temp = entities.get("temperature", 70)
            
            if "wind" in conditions and wind > 15:
                base_magnitude = 2.0
                direction = SignalDirection.TOTAL_UNDER
            elif "rain" in conditions or "snow" in conditions:
                base_magnitude = 1.5
                direction = SignalDirection.TOTAL_UNDER
            elif "cold" in conditions and temp < 32:
                base_magnitude = 1.0
                direction = SignalDirection.TOTAL_UNDER
        
        elif category == NewsCategory.SCHEME_CHANGE:
            base_magnitude = 1.0
        
        elif category == NewsCategory.MOTIVATIONAL:
            base_magnitude = 0.5
        
        # Scale by source reliability
        magnitude = base_magnitude * source.reliability_score
        
        # Sentiment adjustment
        if sentiment < -0.3:
            magnitude *= 1.2
        elif sentiment > 0.3:
            magnitude *= 0.8
        
        return direction, min(magnitude, 5.0)  # Cap at 5 points/%
    
    async def _process_news_item(self, news_item: NewsItem) -> None:
        """Process a classified news item."""
        # Cache
        self._news_cache[news_item.item_id] = news_item
        self._recent_news.append(news_item)
        
        # Publish to event bus
        if self.event_bus:
            await self.event_bus.publish("news.classified", {
                "item_id": news_item.item_id,
                "source": news_item.source.source_id,
                "source_type": news_item.source.source_type.value,
                "title": news_item.title,
                "category": news_item.category.value,
                "entities": news_item.entities,
                "sentiment": news_item.sentiment,
                "confidence": news_item.confidence,
                "direction": news_item.direction.value,
                "magnitude_estimate": news_item.magnitude_estimate,
                "published_at": news_item.published_at.isoformat(),
                "url": news_item.url
            })
        
        # High-confidence alerts
        if (news_item.confidence >= self.ns_config.min_reliability_for_alert and 
            news_item.magnitude_estimate >= 1.0):
            await self._emit_alert(news_item)
    
    async def _attribute_line_move(self, event_id: str, market: str, 
                                    old_line: float, new_line: float, move_bps: float) -> None:
        """Attribute line move to recent news."""
        # Look for relevant news in attribution window
        cutoff = datetime.utcnow() - timedelta(minutes=self.ns_config.attribution_window_minutes)
        
        relevant_news = []
        for news in self._recent_news:
            if news.published_at < cutoff:
                continue
            
            # Check if news is relevant to this event
            event_teams = event_id.split("_")  # Simplified
            news_teams = news_item.entities.get("players", []) + news_item.entities.get("teams", [])
            
            # Simplified relevance check
            if any(team in str(news.entities) for team in event_teams):
                relevant_news.append(news)
        
        if not relevant_news:
            return
        
        # Calculate attribution confidence
        # Based on: temporal proximity, category relevance, magnitude match
        total_confidence = 0.0
        for news in relevant_news:
            time_weight = 1.0 - (datetime.utcnow() - news.published_at).total_seconds() / \
                          (self.ns_config.attribution_window_minutes * 60)
            time_weight = max(0, time_weight)
            
            category_weight = 1.0 if news.category in [NewsCategory.INJURY, NewsCategory.LINEUP_CHANGE, 
                                                        NewsCategory.WEATHER] else 0.5
            
            magnitude_match = 1.0 - min(abs(news.magnitude_estimate - abs(move_bps/100)) / 5.0, 1.0)
            
            confidence = time_weight * category_weight * magnitude_match * news.confidence
            total_confidence += confidence
        
        attribution_confidence = min(1.0, total_confidence / max(len(relevant_news), 1))
        
        if attribution_confidence > 0.3:
            attribution = LineMoveAttribution(
                event_id=event_id,
                market=market,
                line_before=old_line,
                line_after=new_line,
                move_bps=move_bps,
                news_items=relevant_news,
                attribution_confidence=attribution_confidence
            )
            
            if self.event_bus:
                await self.event_bus.publish("news.line_move_attribution", {
                    "event_id": event_id,
                    "market": market,
                    "move_bps": move_bps,
                    "attribution_confidence": attribution_confidence,
                    "news_items": [{
                        "item_id": n.item_id,
                        "category": n.category.value,
                        "direction": n.direction.value,
                        "magnitude_estimate": n.magnitude_estimate,
                        "source": n.source.name
                    } for n in relevant_news],
                    "timestamp": datetime.utcnow().isoformat()
                })
    
    async def _emit_alert(self, news_item: NewsItem) -> None:
        """Emit alert for high-impact news."""
        if not self.event_bus:
            return
        
        await self.event_bus.publish("news.alert", {
            "item_id": news_item.item_id,
            "title": news_item.title,
            "category": news_item.category.value,
            "direction": news_item.direction.value,
            "magnitude_estimate": news_item.magnitude_estimate,
            "confidence": news_item.confidence,
            "source": news_item.source.name,
            "url": news_item.url,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        send_agent_alert(
            self.config.name, "news_alert",
            f"High-impact news: {news_item.title}",
            priority=1
        )
    
    async def _cleanup_old_news(self) -> None:
        """Remove old news from cache."""
        cutoff = datetime.utcnow() - timedelta(hours=24)
        to_remove = [k for k, v in self._news_cache.items() if v.published_at < cutoff]
        for k in to_remove:
            del self._news_cache[k]
    
    async def _check_source_health(self) -> None:
        """Check health of news sources."""
        # Could monitor last successful poll
        pass
    
    # Public query methods
    
    def get_recent_news(self, category: NewsCategory = None, 
                         team: str = None, hours: int = 24) -> List[NewsItem]:
        """Get recent news items."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        news = [n for n in self._recent_news if n.published_at > cutoff]
        
        if category:
            news = [n for n in news if n.category == category]
        
        if team:
            news = [n for n in news if team in str(n.entities)]
        
        return list(reversed(news))
    
    def get_news_for_event(self, event_id: str, hours: int = 6) -> List[NewsItem]:
        """Get news relevant to a specific event."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        event_teams = event_id.split("_")  # Simplified
        
        news = [n for n in self._recent_news if n.published_at > cutoff]
        relevant = [n for n in news if any(team in str(n.entities) for team in event_teams)]
        
        return list(reversed(relevant))
    
    async def add_source(self, source: NewsSource) -> None:
        """Add a new news source dynamically."""
        self._sources[source.source_id] = source
        if source.team:
            self._source_by_team[source.team].append(source)
        
        # Restart polling if needed
        if source.source_type == NewsSourceType.BEAT_REPORTER_TWITTER:
            if 'twitter' in self._polling_tasks:
                self._polling_tasks['twitter'].cancel()
                twitter_sources = [s for s in self._sources.values() 
                                  if s.source_type == NewsSourceType.BEAT_REPORTER_TWITTER and s.enabled]
                self._polling_tasks['twitter'] = asyncio.create_task(
                    self._poll_twitter_loop(twitter_sources)
                )


async def create_news_sentiment_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> NewsSentimentAgent:
    """Create and start News Sentiment Agent."""
    if config is None:
        config = AgentConfig(
            name="news_sentiment",
            interval_seconds=60,
            enabled=True,
            config={
                "news_sentiment": {
                    "sources": [],
                    "twitter_poll_interval": 60,
                    "rss_poll_interval": 300,
                    "injury_report_poll_interval": 600,
                    "min_confidence_threshold": 0.5,
                    "min_reliability_for_alert": 0.7,
                    "attribution_window_minutes": 30,
                    "min_line_move_bps": 50.0
                }
            }
        )
    agent = NewsSentimentAgent(config, event_bus)
    await agent._on_start()
    return agent