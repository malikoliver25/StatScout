"""
AlternativeDataAgent - Ingests and processes alternative data sources:
- Weather data (already have weather table)
- Injury NLP from beat reporters, team sites, Twitter
- News sentiment from beat reporters, local papers
- Social sentiment from Twitter, Reddit
- Stadium/venue conditions
"""
from typing import Dict, List, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from enum import Enum
import asyncio
import json
import re
import hashlib
from collections import defaultdict
from urllib.parse import urljoin
import html

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class DataSourceType(str, Enum):
    """Types of alternative data sources."""
    WEATHER = "weather"
    INJURY_NLP = "injury_nlp"
    NEWS_SENTIMENT = "news_sentiment"
    SOCIAL_SENTIMENT = "social_sentiment"
    VENUE_CONDITIONS = "venue_conditions"
    TRAVEL_LOG = "travel_log"


class SentimentPolarity(str, Enum):
    """Sentiment polarity classification."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


@dataclass
class RawDataPoint:
    """Raw data point from any source."""
    source_type: DataSourceType
    source_id: str  # Unique identifier for this data point
    sport: str
    team: Optional[str] = None
    player: Optional[str] = None
    event_id: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.utcnow())
    raw_text: str = ""
    parsed_data: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)
    credibility_score: float = 1.0  # 0-1 credibility


@dataclass
class WeatherData:
    """Processed weather data for a game."""
    event_id: str
    venue: str
    temperature_f: Optional[float] = None
    wind_mph: Optional[float] = None
    wind_direction: Optional[str] = None
    precipitation_prob: Optional[float] = None
    precipitation_type: Optional[str] = None
    humidity: Optional[float] = None
    is_dome: bool = False
    roof_open: Optional[bool] = None
    forecast_time: datetime = field(default_factory=lambda: datetime.utcnow())
    source: str = ""


@dataclass
class InjuryReport:
    """Processed injury report."""
    player_name: str
    team: str
    sport: str
    status: str  # out, questionable, doubtful, probable, IR, PUP
    injury_type: Optional[str] = None
    body_part: Optional[str] = None
    expected_return: Optional[date] = None
    practice_status: Optional[str] = None
    source: str = ""
    confidence: float = 1.0
    reported_at: datetime = field(default_factory=lambda: datetime.utcnow())


@dataclass
class NewsItem:
    """Processed news article."""
    headline: str
    summary: str
    url: str
    source: str
    published_at: datetime
    sport: str
    teams: List[str] = field(default_factory=list)
    players: List[str] = field(default_factory=list)
    sentiment: SentimentPolarity = SentimentPolarity.NEUTRAL
    sentiment_score: float = 0.0  # -1 to 1
    relevance_score: float = 0.0  # 0-1
    entities: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class SocialPost:
    """Social media post."""
    platform: str  # twitter, reddin, etc.
    post_id: str
    author: str
    text: str
    url: str
    posted_at: datetime
    sport: Optional[str] = None
    teams: List[str] = field(default_factory=list)
    players: List[str] = field(default_factory=list)
    sentiment: SentimentPolarity = SentimentPolarity.NEUTRAL
    sentiment_score: float = 0.0
    engagement: Dict[str, int] = field(default_factory=dict)  # likes, retweets, replies


class AlternativeDataAgent(BaseAgent):
    """
    Alternative Data Agent - Ingests and processes alternative data sources.
    
    Sources:
    - Weather: National Weather Service, team venues
    - Injury NLP: Beat reporters, team sites, Twitter, official reports
    - News sentiment: Beat reporters, local papers, team sites
    - Social sentiment: Twitter, Reddit
    - Venue conditions: Roof status, field conditions, altitude
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._nlp_models = {}
        self._processing_stats = defaultdict(int)
        
        # Read source configs from AgentConfig.config
        cfg = config.config if config and hasattr(config, 'config') else {}
        # Support both nested and flat config structures
        if isinstance(cfg, dict):
            # Handle both nested (config.weather = {...}) and flat (weather_update_minutes=60) structures
            if "weather" in cfg or "injury_nlp" in cfg or "news_sentiment" in cfg or "social_sentiment" in cfg or "venue_conditions" in cfg:
                # Nested structure
                pass
            else:
                # Flat structure - convert to nested
                flat_to_nested = {
                    "weather": {
                        "enabled": True,
                        "update_interval_minutes": cfg.get("weather_update_minutes", 60),
                        "sources": cfg.get("weather_sources", ["nws", "weather_gov", "team_venue"]),
                    },
                    "injury_nlp": {
                        "enabled": True,
                        "update_interval_minutes": cfg.get("injury_nlp_minutes", 30),
                        "sources": cfg.get("injury_nlp_sources", ["twitter", "team_site", "beat_reporter", "official_report"]),
                    },
                    "news_sentiment": {
                        "enabled": True,
                        "update_interval_minutes": cfg.get("news_sentiment_minutes", 15),
                        "sources": cfg.get("news_sentiment_sources", ["beat_reporter", "local_paper", "team_site", "national_outlet"]),
                    },
                    "social_sentiment": {
                        "enabled": True,
                        "update_interval_minutes": cfg.get("social_sentiment_minutes", 5),
                        "sources": cfg.get("social_sentiment_sources", ["twitter", "reddit"]),
                    },
                    "venue_conditions": {
                        "enabled": True,
                        "update_interval_minutes": cfg.get("weather_update_minutes", cfg.get("venue_conditions_update_minutes", 120)),
                        "sources": cfg.get("venue_sources", ["team_venue", "stadium_authority"]),
                    },
                }
                cfg = flat_to_nested
        
        self._source_configs = {
            DataSourceType.WEATHER: cfg.get("weather", {
                "enabled": True,
                "update_interval_minutes": 60,
                "sources": ["nws", "weather_gov", "team_venue"],
            }),
            DataSourceType.INJURY_NLP: cfg.get("injury_nlp", {
                "enabled": True,
                "update_interval_minutes": 30,
                "sources": ["twitter", "team_site", "beat_reporter", "official_report"],
            }),
            DataSourceType.NEWS_SENTIMENT: cfg.get("news_sentiment", {
                "enabled": True,
                "update_interval_minutes": 15,
                "sources": ["beat_reporter", "local_paper", "team_site", "national_outlet"],
            }),
            DataSourceType.SOCIAL_SENTIMENT: cfg.get("social_sentiment", {
                "enabled": True,
                "update_interval_minutes": 5,
                "sources": ["twitter", "reddit"],
            }),
            DataSourceType.VENUE_CONDITIONS: cfg.get("venue_conditions", {
                "enabled": True,
                "update_interval_minutes": 120,
                "sources": ["team_venue", "stadium_authority"],
            }),
        }
        
    async def _on_start(self) -> None:
        """Initialize alternative data agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._create_tables()
        
        # Initialize NLP models
        await self._init_nlp()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("game.final", self._on_game_final)
            self.event_bus.subscribe("weather.update", self._on_weather_update)
            self.event_bus.subscribe("injury.report", self._on_injury_report)
            self.event_bus.subscribe("news.article", self._on_news_article)
            self.event_bus.subscribe("social.post", self._on_social_post)
            self.event_bus.subscribe("alternative_data.query", self._on_data_query)
            # Subscribe to news sentiment agent events
            self.event_bus.subscribe("news.classified", self._on_news_classified)
            self.event_bus.subscribe("news.alert", self._on_news_alert)
            self.event_bus.subscribe("news.line_move_attribution", self._on_news_line_move_attribution)
        
        # Start background tasks
        asyncio.create_task(self._weather_update_loop())
        asyncio.create_task(self._injury_nlp_loop())
        asyncio.create_task(self._news_sentiment_loop())
        asyncio.create_task(self._social_sentiment_loop())
        
        print(f"[AlternativeDataAgent] Started with {len([c for c in self._source_configs.values() if c['enabled']])} data sources")
        
    async def _on_stop(self) -> None:
        if self._db:
            self._db.close()
        print("[AlternativeDataAgent] Stopped")
        
    async def _run_once(self) -> None:
        """Periodic health check."""
        pass
        
    async def _create_tables(self) -> None:
        """Create tables for alternative data storage."""
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS weather_forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                venue TEXT NOT NULL,
                forecast_time TIMESTAMP NOT NULL,
                temperature_f REAL,
                wind_mph REAL,
                wind_direction TEXT,
                precipitation_prob REAL,
                precipitation_type TEXT,
                humidity REAL,
                is_dome BOOLEAN DEFAULT 0,
                roof_open BOOLEAN,
                source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_weather_event ON weather_forecasts(event_id);
            CREATE INDEX IF NOT EXISTS idx_weather_time ON weather_forecasts(forecast_time);
            
            CREATE TABLE IF NOT EXISTS injury_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_name TEXT NOT NULL,
                team TEXT NOT NULL,
                sport TEXT NOT NULL,
                status TEXT NOT NULL,
                injury_type TEXT,
                body_part TEXT,
                expected_return DATE,
                practice_status TEXT,
                source TEXT,
                confidence REAL DEFAULT 1.0,
                reported_at TIMESTAMP NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_injury_player ON injury_reports(player_name);
            CREATE INDEX IF NOT EXISTS idx_injury_team ON injury_reports(team);
            CREATE INDEX IF NOT EXISTS idx_injury_sport ON injury_reports(sport);
            CREATE INDEX IF NOT EXISTS idx_injury_time ON injury_reports(reported_at);
            
            CREATE TABLE IF NOT EXISTS news_articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                headline TEXT NOT NULL,
                summary TEXT,
                url TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                published_at TIMESTAMP NOT NULL,
                sport TEXT NOT NULL,
                teams TEXT,  -- JSON array
                players TEXT,  -- JSON array
                sentiment TEXT,
                sentiment_score REAL DEFAULT 0.0,
                relevance_score REAL DEFAULT 0.0,
                entities TEXT,  -- JSON
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_news_time ON news_articles(published_at);
            CREATE INDEX IF NOT EXISTS idx_news_sport ON news_articles(sport);
            
            CREATE TABLE IF NOT EXISTS line_move_attributions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                market TEXT NOT NULL,
                move_bps REAL NOT NULL,
                attribution_confidence REAL NOT NULL,
                news_items_json TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL
            );
            
            CREATE INDEX IF NOT EXISTS idx_attribution_event ON line_move_attributions(event_id);
            CREATE INDEX IF NOT EXISTS idx_attribution_time ON line_move_attributions(timestamp);
            
            CREATE TABLE IF NOT EXISTS social_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                post_id TEXT NOT NULL,
                author TEXT NOT NULL,
                text TEXT NOT NULL,
                url TEXT,
                posted_at TIMESTAMP NOT NULL,
                sport TEXT,
                teams TEXT,  -- JSON array
                players TEXT,  -- JSON array
                sentiment TEXT,
                sentiment_score REAL DEFAULT 0.0,
                engagement TEXT,  -- JSON
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(platform, post_id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_social_platform ON social_posts(platform);
            CREATE INDEX IF NOT EXISTS idx_social_time ON social_posts(posted_at);
            CREATE INDEX IF NOT EXISTS idx_social_sport ON social_posts(sport);
            
            CREATE TABLE IF NOT EXISTS venue_conditions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                venue TEXT NOT NULL,
                sport TEXT NOT NULL,
                is_dome BOOLEAN DEFAULT 0,
                roof_type TEXT,
                field_type TEXT,
                altitude_ft INTEGER,
                latitude REAL,
                longitude REAL,
                roof_open BOOLEAN,
                field_condition TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE TABLE IF NOT EXISTS alternative_data_raw (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_type TEXT NOT NULL,
                source_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                team TEXT,
                player TEXT,
                event_id TEXT,
                raw_text TEXT,
                parsed_data TEXT,  -- JSON
                metadata TEXT,  -- JSON
                credibility_score REAL DEFAULT 1.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_raw_source ON alternative_data_raw(source_type, source_id);
            CREATE INDEX IF NOT EXISTS idx_raw_sport ON alternative_data_raw(sport);
        """)
        self._db.commit()
        
    async def _init_nlp(self) -> None:
        """Initialize NLP models for text processing."""
        # Ensure _nlp_models exists
        if not hasattr(self, '_nlp_models'):
            self._nlp_models = {}
            
        try:
            # Try to import spaCy
            import spacy
            try:
                self._nlp_models['en'] = spacy.load("en_core_web_sm")
                print("[AlternativeDataAgent] Loaded spaCy model")
            except OSError:
                print("[AlternativeDataAgent] spaCy model not found, using basic NLP")
                self._nlp_models['en'] = None
        except ImportError:
            print("[AlternativeDataAgent] spaCy not installed, using basic NLP")
            self._nlp_models['en'] = None
            
        # Sentiment analysis - try VADER
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._nlp_models['vader'] = SentimentIntensityAnalyzer()
            print("[AlternativeDataAgent] Loaded VADER sentiment analyzer")
        except ImportError:
            print("[AlternativeDataAgent] VADER not installed, using basic sentiment")
            self._nlp_models['vader'] = None
            
        # Try transformers for better NER
        try:
            from transformers import pipeline
            self._nlp_models['ner'] = pipeline("ner", aggregation_strategy="simple")
            print("[AlternativeDataAgent] Loaded transformers NER")
        except ImportError:
            self._nlp_models['ner'] = None
    # ============================================================
    # Background Update Loops
    # ============================================================
    
    async def _weather_update_loop(self) -> None:
        """Periodic weather updates."""
        interval = self._source_configs[DataSourceType.WEATHER]["update_interval_minutes"] * 60
        while not self._shutdown_event.is_set():
            try:
                await self._update_all_weather()
            except Exception as e:
                print(f"[AlternativeDataAgent] Weather update error: {e}")
            await asyncio.sleep(interval)
            
    async def _injury_nlp_loop(self) -> None:
        """Periodic injury NLP updates."""
        interval = self._source_configs[DataSourceType.INJURY_NLP]["update_interval_minutes"] * 60
        while not self._shutdown_event.is_set():
            try:
                await self._update_injury_reports()
            except Exception as e:
                print(f"[AlternativeDataAgent] Injury NLP error: {e}")
            await asyncio.sleep(self._source_configs[DataSourceType.INJURY_NLP]["update_interval_minutes"] * 60)
            
    async def _news_sentiment_loop(self) -> None:
        """Periodic news sentiment updates."""
        interval = self._source_configs[DataSourceType.NEWS_SENTIMENT]["update_interval_minutes"] * 60
        while not self._shutdown_event.is_set():
            try:
                await self._update_news_sentiment()
            except Exception as e:
                print(f"[AlternativeDataAgent] News sentiment error: {e}")
            await asyncio.sleep(self._source_configs[DataSourceType.NEWS_SENTIMENT]["update_interval_minutes"] * 60)
            
    async def _social_sentiment_loop(self) -> None:
        """Periodic social sentiment updates."""
        interval = self._source_configs[DataSourceType.SOCIAL_SENTIMENT]["update_interval_minutes"] * 60
        while not self._shutdown_event.is_set():
            try:
                await self._update_social_sentiment()
            except Exception as e:
                print(f"[AlternativeDataAgent] Social sentiment error: {e}")
            await asyncio.sleep(self._source_configs[DataSourceType.SOCIAL_SENTIMENT]["update_interval_minutes"] * 60)
            
    # ============================================================
    # Weather Processing
    # ============================================================
    
    async def _update_all_weather(self) -> None:
        """Update weather for all upcoming games."""
        # Get upcoming games in next 7 days
        cutoff = (datetime.utcnow() + timedelta(days=7)).timestamp()
        games = self._db.execute("""
            SELECT event_id, home_team, away_team, commence_time, venue
            FROM games
            WHERE commence_time > datetime('now') AND commence_time < datetime(?, 'unixepoch')
            AND is_final = 0
        """, (cutoff,)).fetchall()
        
        for game in games:
            await self._fetch_weather_for_game(game)
            
    async def _fetch_weather_for_game(self, game: Dict) -> None:
        """Fetch weather for a specific game."""
        event_id = game["event_id"]
        venue = game["venue"]
        commence_time = game["commence_time"]
        
        # Get venue coordinates
        venue_info = self._db.execute("""
            SELECT latitude, longitude, is_dome, roof_type
            FROM venue_conditions
            WHERE venue = ?
        """, (venue,)).fetchone()
        
        if not venue_info:
            return
            
        is_dome = venue_info["is_dome"]
        if is_dome:
            # Dome game - minimal weather impact
            await self._store_weather(WeatherData(
                event_id=event_id,
                venue=venue,
                is_dome=True,
                forecast_time=datetime.utcnow(),
                source="dome"
            ))
            return
            
        # Fetch from National Weather Service
        lat, lon = venue_info["latitude"], venue_info["longitude"]
        weather_data = await self._fetch_nws_weather(lat, lon, commence_time)
        
        if weather_data:
            weather_data.event_id = event_id
            weather_data.venue = venue
            weather_data.is_dome = False
            weather_data.roof_open = venue_info.get("roof_type") == "retractable" and not is_dome
            await self._store_weather(weather_data)
            
    async def _fetch_nws_weather(self, lat: float, lon: float, game_time: str) -> Optional[WeatherData]:
        """Fetch weather from National Weather Service API."""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                # Get grid point
                url = f"https://api.weather.gov/points/{lat},{lon}"
                async with session.get(url, headers={"User-Agent": "StatScout/1.0"}) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    forecast_url = data["properties"]["forecastHourly"]
                    
                # Get hourly forecast
                async with session.get(forecast_url, headers={"User-Agent": "StatScout/1.0"}) as resp:
                    if resp.status != 200:
                        return None
                    forecast = await resp.json()
                    
                # Parse forecast for game time
                game_dt = datetime.fromisoformat(game_time.replace("Z", "+00:00"))
                closest = None
                min_diff = float('inf')
                
                for period in forecast["properties"]["periods"]:
                    period_dt = datetime.fromisoformat(period["startTime"].replace("Z", "+00:00"))
                    diff = abs((period_dt - game_dt).total_seconds())
                    if diff < min_diff:
                        min_diff = diff
                        closest = period
                        
                if closest:
                    return WeatherData(
                        event_id="",  # Will be set by caller
                        venue="",
                        temperature_f=closest.get("temperature"),
                        wind_mph=self._parse_wind_speed(closest.get("windSpeed", "")),
                        wind_direction=closest.get("windDirection"),
                        precipitation_prob=closest.get("probabilityOfPrecipitation", {}).get("value", 0) / 100.0,
                        precipitation_type=self._parse_precipitation(closest.get("shortForecast", "")),
                        humidity=closest.get("relativeHumidity"),
                        forecast_time=datetime.utcnow(),
                        source="nws"
                    )
        except Exception as e:
            print(f"[AlternativeDataAgent] NWS fetch error: {e}")
        return None
        
    def _parse_wind_speed(self, wind_str: str) -> Optional[float]:
        """Parse wind speed from NWS string like '10 mph' or '5 to 15 mph'."""
        if not wind_str:
            return None
        # Extract numbers
        nums = re.findall(r'\d+', wind_str)
        if not nums:
            return None
        return float(nums[0]) if len(nums) == 1 else (float(nums[0]) + float(nums[1])) / 2
        
    def _parse_precipitation(self, forecast: str) -> Optional[str]:
        """Parse precipitation type from forecast text."""
        forecast_lower = forecast.lower()
        if any(w in forecast_lower for w in ["snow", "sleet", "ice"]):
            return "snow"
        elif any(w in forecast_lower for w in ["rain", "shower", "drizzle"]):
            return "rain"
        elif any(w in forecast_lower for w in ["thunder", "storm"]):
            return "thunderstorm"
        return None
        
    async def _store_weather(self, weather: WeatherData) -> None:
        """Store weather data in database."""
        self._db.execute("""
            INSERT INTO weather_forecasts 
            (event_id, venue, forecast_time, temperature_f, wind_mph, wind_direction,
             precipitation_prob, precipitation_type, humidity, is_dome, roof_open, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            weather.event_id, weather.venue, weather.forecast_time.isoformat(),
            weather.temperature_f, weather.wind_mph, weather.wind_direction,
            weather.precipitation_prob, weather.precipitation_type, weather.humidity,
            int(weather.is_dome), int(weather.roof_open) if weather.roof_open is not None else None,
            weather.source
        ))
        self._db.commit()
        self._processing_stats["weather_stored"] += 1
        
    # ============================================================
    # Injury NLP Processing
    # ============================================================
    
    async def _update_injury_reports(self) -> None:
        """Fetch and process injury reports from multiple sources."""
        for source in self._source_configs[DataSourceType.INJURY_NLP]["sources"]:
            try:
                if source == "twitter":
                    await self._fetch_twitter_injuries()
                elif source == "team_site":
                    await self._fetch_team_site_injuries()
                elif source == "beat_reporter":
                    await self._fetch_beat_reporter_injuries()
                elif source == "official_report":
                    await self._fetch_official_injuries()
            except Exception as e:
                print(f"[AlternativeDataAgent] Injury source {source} error: {e}")
                
    async def _fetch_twitter_injuries(self) -> None:
        """Fetch injury reports from Twitter (beat reporters, team accounts)."""
        # Implementation would use Twitter API v2
        # For now, placeholder
        pass
        
    async def _fetch_team_site_injuries(self) -> None:
        """Fetch injury reports from official team sites."""
        # Implementation would scrape team injury pages
        pass
        
    async def _fetch_beat_reporter_injuries(self) -> None:
        """Fetch injury reports from beat reporters via RSS feeds."""
        # Injury-specific RSS feeds
        injury_feeds = {
            "basketball_nba": [
                ("https://www.espn.com/nba/rss", "espn_nba"),
                ("https://www.rotowire.com/rss/nba-injuries.xml", "rotowire_nba"),
            ],
            "americanfootball_nfl": [
                ("https://www.espn.com/nfl/rss", "espn_nfl"),
                ("https://www.rotowire.com/rss/nfl-injuries.xml", "rotowire_nfl"),
            ],
            "baseball_mlb": [
                ("https://www.espn.com/mlb/rss", "espn_mlb"),
                ("https://www.rotowire.com/rss/mlb-injuries.xml", "rotowire_mlb"),
            ],
        }
        
        for sport, feeds in injury_feeds.items():
            for url, source_id in feeds:
                entries = await self._fetch_rss_feed(url, source_id, sport)
                for entry in entries:
                    # Process injury text from RSS entries
                    text = f"{entry.get('title', '')} {entry.get('summary', '')}"
                    injuries = await self._process_injury_text(text, source_id)
                    for injury in injuries:
                        injury.sport = sport
                        await self._store_injury(injury)
                if entries:
                    self._processing_stats["injuries_stored"] = self._processing_stats.get("injuries_stored", 0) + len(entries)
        
    async def _fetch_official_injuries(self) -> None:
        """Fetch official injury reports from league."""
        # Implementation would use league API
        pass
        
    async def _process_injury_text(self, text: str, source: str) -> List[InjuryReport]:
        """Extract injury information from text using NLP."""
        reports = []
        
        if not text:
            return reports
            
        # Use NLP if available
        nlp = self._nlp_models.get('en')
        if nlp:
            doc = nlp(text)
            # Extract entities
            for ent in doc.ents:
                if ent.label_ in ["PERSON", "ORG"]:
                    # Potential player/team mention
                    pass
                    
        # Fallback: regex-based extraction
        injury_patterns = [
            (r'(\w+\s+\w+)\s+(?:is|listed as)\s+(out|questionable|doubtful|probable|IR|PUP)', "status"),
            (r'(\w+\s+\w+)\s+(?:with|suffering from)\s+([^,.]+)', "injury"),
            (r'(\w+\s+\w+)\s+(?:out|questionable|doubtful)\s+(?:for|vs\.?)', "status"),
        ]
        
        for pattern, attr in injury_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Extract player name and status
                pass
                
        return reports
        
    async def _store_injury(self, injury: InjuryReport) -> None:
        """Store injury report in database."""
        self._db.execute("""
            INSERT OR REPLACE INTO injury_reports
            (player_name, team, sport, status, injury_type, body_part,
             expected_return, practice_status, source, confidence, reported_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            injury.player_name, injury.team, injury.sport, injury.status,
            injury.injury_type, injury.body_part, injury.expected_return,
            injury.practice_status, injury.source, injury.confidence,
            injury.reported_at.isoformat()
        ))
        self._db.commit()
        self._processing_stats["injuries_stored"] += 1
        
    # ============================================================
    # News Sentiment Processing
    # ============================================================
    
    async def _update_news_sentiment(self) -> None:
        """Fetch and analyze news articles."""
        for source in self._source_configs[DataSourceType.NEWS_SENTIMENT]["sources"]:
            try:
                if source == "beat_reporter":
                    await self._fetch_beat_reporter_articles()
                elif source == "local_paper":
                    await self._fetch_local_paper_articles()
                elif source == "team_site":
                    await self._fetch_team_site_articles()
                elif source == "national_outlet":
                    await self._fetch_national_outlet_articles()
            except Exception as e:
                print(f"[AlternativeDataAgent] News source {source} error: {e}")
                
    async def _fetch_rss_feed(self, url: str, source: str, sport: str) -> List[Dict]:
        """Fetch and parse RSS feed from a URL.
        
        Args:
            url: RSS feed URL
            source: Source identifier
            sport: Sport identifier
            
        Returns:
            List of parsed feed entries as dicts
        """
        try:
            import feedparser
        except ImportError:
            self.logger.warning(f"feedparser not installed, skipping RSS fetch for {url}")
            return []
        
        try:
            feed = feedparser.parse(url)
            entries = []
            for entry in feed.entries[:50]:  # Limit to 50 most recent
                entries.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", entry.get("description", "")),
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "author": entry.get("author", ""),
                    "source": source,
                    "sport": sport,
                })
            return entries
        except Exception as e:
            self.logger.error(f"RSS fetch failed for {url}: {e}")
            return []

    async def _fetch_beat_reporter_articles(self) -> None:
        """Fetch articles from beat reporters via RSS/feeds."""
        # Beat reporter RSS feeds per sport/team
        # These are example feeds - in production would be configurable per team
        beat_feeds = {
            "basketball_nba": [
                ("https://www.espn.com/nba/rss", "espn_nba"),
                ("https://www.nba.com/rss.xml", "nba_official"),
            ],
            "americanfootball_nfl": [
                ("https://www.espn.com/nfl/rss", "espn_nfl"),
                ("https://www.nfl.com/rss.xml", "nfl_official"),
            ],
            "baseball_mlb": [
                ("https://www.espn.com/mlb/rss", "espn_mlb"),
                ("https://www.mlb.com/feeds/rss.xml", "mlb_official"),
            ],
            "icehockey_nhl": [
                ("https://www.espn.com/nhl/rss", "espn_nhl"),
                ("https://www.nhl.com/rss.xml", "nhl_official"),
            ],
        }
        
        for sport, feeds in beat_feeds.items():
            for url, source_id in feeds:
                entries = await self._fetch_rss_feed(url, source_id, sport)
                for entry in entries:
                    # Store as news article
                    await self._store_rss_entry(entry)

    async def _fetch_local_paper_articles(self) -> None:
        """Fetch articles from local papers."""
        # Local paper RSS feeds - would be team-specific in production
        local_feeds = {
            "basketball_nba": [
                ("https://www.latimes.com/sports/rss2.0.xml", "latimes"),
                ("https://www.bostonglobe.com/sports/rss", "bostonglobe"),
                ("https://www.nypost.com/sports/rss.xml", "nypost"),
            ],
            "americanfootball_nfl": [
                ("https://www.latimes.com/sports/rss2.0.xml", "latimes"),
                ("https://www.bostonglobe.com/sports/rss", "bostonglobe"),
            ],
        }
        
        for sport, feeds in local_feeds.items():
            for url, source_id in feeds:
                entries = await self._fetch_rss_feed(url, source_id, sport)
                for entry in entries:
                    await self._store_rss_entry(entry)

    async def _fetch_team_site_articles(self) -> None:
        """Fetch articles from team websites."""
        # Team site RSS - many teams have RSS feeds
        # In production, would iterate through team feeds from config
        team_feeds = {
            "basketball_nba": [
                ("https://www.nba.com/rss.xml", "nba_official"),
            ],
        }
        
        for sport, feeds in team_feeds.items():
            for url, source_id in feeds:
                entries = await self._fetch_rss_feed(url, source_id, sport)
                for entry in entries:
                    await self._store_rss_entry(entry)

    async def _fetch_national_outlet_articles(self) -> None:
        """Fetch articles from national outlets."""
        national_feeds = {
            "basketball_nba": [
                ("https://www.espn.com/nba/rss", "espn_nba"),
                ("https://theathletic.com/feed/nba", "athletic_nba"),
            ],
            "americanfootball_nfl": [
                ("https://www.espn.com/nfl/rss", "espn_nfl"),
                ("https://theathletic.com/feed/nfl", "athletic_nfl"),
            ],
        }
        
        for sport, feeds in national_feeds.items():
            for url, source_id in feeds:
                entries = await self._fetch_rss_feed(url, source_id, sport)
                for entry in entries:
                    await self._store_rss_entry(entry)
        
    def _analyze_sentiment(self, text: str) -> Tuple[SentimentPolarity, float]:
        """Analyze sentiment of text."""
        vader = self._nlp_models.get('vader')
        if vader:
            scores = vader.polarity_scores(text)
            compound = scores['compound']
            if compound >= 0.05:
                return SentimentPolarity.POSITIVE, compound
            elif compound <= -0.05:
                return SentimentPolarity.NEGATIVE, compound
            return SentimentPolarity.NEUTRAL, compound
        
        # Fallback: simple keyword-based
        positive_words = ['win', 'great', 'excellent', 'amazing', 'best', 'strong', 'dominant']
        negative_words = ['loss', 'poor', 'terrible', 'worst', 'weak', 'bad', 'injury', 'out']
        
        text_lower = text.lower()
        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)
        
        if pos_count > neg_count:
            return SentimentPolarity.POSITIVE, 0.5
        elif neg_count > pos_count:
            return SentimentPolarity.NEGATIVE, -0.5
        return SentimentPolarity.NEUTRAL, 0.0
        
    async def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities from text."""
        entities = {"teams": [], "players": [], "coaches": [], "venues": []}
        
        nlp = self._nlp_models.get('en')
        if nlp:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    entities["players"].append(ent.text)
                elif ent.label_ == "ORG":
                    entities["teams"].append(ent.text)
                elif ent.label_ == "GPE":
                    entities["venues"].append(ent.text)
                    
        # Also use NER pipeline if available
        ner = self._nlp_models.get('ner')
        if ner:
            results = ner(text)
            for ent in results:
                if ent['entity_group'] == 'PER':
                    entities["players"].append(ent['word'])
                elif ent['entity_group'] == 'ORG':
                    entities["teams"].append(ent['word'])
                elif ent['entity_group'] == 'LOC':
                    entities["venues"].append(ent['word'])
                    
        return entities
        
    async def _store_rss_entry(self, entry: Dict) -> None:
        """Store RSS feed entry as news article."""
        title = entry.get("title", "")
        summary = entry.get("summary", "")
        url = entry.get("link", "")
        source = entry.get("source", "")
        sport = entry.get("sport", "")
        author = entry.get("author", "")
        published_str = entry.get("published", "")
        
        # Parse published date
        try:
            from email.utils import parsedate_to_datetime
            published_at = parsedate_to_datetime(published_str)
        except Exception:
            published_at = datetime.utcnow()
        
        # Analyze sentiment
        sentiment, sentiment_score = self._analyze_sentiment(f"{title} {summary}")
        
        # Extract entities
        entities = self._extract_entities(f"{title} {summary}")
        
        # Create NewsItem
        news = NewsItem(
            headline=title,
            summary=summary,
            url=url,
            source=source,
            published_at=published_at,
            sport=sport,
            teams=entities.get("teams", []),
            players=entities.get("players", []),
            coaches=entities.get("coaches", []),
            venues=entities.get("venues", []),
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            relevance_score=0.5,  # Default, could be computed
            entities=entities
        )
        
        await self._store_news(news)

    async def _store_news(self, news: NewsItem) -> None:
        """Store news article in database."""
        self._db.execute("""
            INSERT OR IGNORE INTO news_articles
            (headline, summary, url, source, published_at, sport, teams, players,
             sentiment, sentiment_score, relevance_score, entities)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            news.headline, news.summary, news.url, news.source,
            news.published_at.isoformat(), news.sport,
            json.dumps(news.teams), json.dumps(news.players),
            news.sentiment.value, news.sentiment_score,
            news.relevance_score, json.dumps(news.entities)
        ))
        self._db.commit()
        self._processing_stats["news_stored"] += 1
        
    # ============================================================
    # Social Sentiment Processing
    # ============================================================
    
    async def _update_social_sentiment(self) -> None:
        """Fetch and analyze social media posts."""
        for source in self._source_configs[DataSourceType.SOCIAL_SENTIMENT]["sources"]:
            try:
                if source == "twitter":
                    await self._fetch_twitter_posts()
                elif source == "reddit":
                    await self._fetch_reddit_posts()
            except Exception as e:
                print(f"[AlternativeDataAgent] Social source {source} error: {e}")
                
    async def _fetch_twitter_posts(self) -> None:
        """Fetch tweets from relevant accounts/hashtags."""
        # Implementation would use Twitter API v2
        pass
        
    async def _fetch_reddit_posts(self) -> None:
        """Fetch Reddit posts from relevant subreddits using JSON endpoints (no auth required)."""
        # Reddit subreddits per sport
        reddit_feeds = {
            "basketball_nba": [
                "https://www.reddit.com/r/nba.json?limit=50",
                "https://www.reddit.com/r/nbabetting.json?limit=25",
                "https://www.reddit.com/r/nba_dfs.json?limit=25",
            ],
            "americanfootball_nfl": [
                "https://www.reddit.com/r/nfl.json?limit=50",
                "https://www.reddit.com/r/nflbetting.json?limit=25",
                "https://www.reddit.com/r/fantasyfootball.json?limit=25",
            ],
            "baseball_mlb": [
                "https://www.reddit.com/r/baseball.json?limit=50",
                "https://www.reddit.com/r/mlb.json?limit=25",
            ],
            "icehockey_nhl": [
                "https://www.reddit.com/r/hockey.json?limit=50",
                "https://www.reddit.com/r/nhl.json?limit=25",
            ],
            "soccer_epl": [
                "https://www.reddit.com/r/premierleague.json?limit=50",
                "https://www.reddit.com/r/soccerbetting.json?limit=25",
            ],
        }
        
        # Use aiohttp for async requests
        try:
            import aiohttp
        except ImportError:
            self.logger.warning("aiohttp not installed, skipping Reddit fetch")
            return
        
        async with aiohttp.ClientSession(
            headers={"User-Agent": "statscout/1.0 (+https://github.com/statscout)"}
        ) as session:
            for sport, urls in reddit_feeds.items():
                for url in urls:
                    try:
                        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                            if resp.status != 200:
                                continue
                            data = await resp.json()
                            
                        posts = data.get("data", {}).get("children", [])
                        for post_data in posts:
                            post = post_data.get("data", {})
                            if not post:
                                continue
                            
                            # Filter for relevance - look for sports/team/player keywords
                            title = post.get("title", "")
                            selftext = post.get("selftext", "")
                            full_text = f"{title} {selftext}"
                            
                            # Analyze sentiment
                            sentiment, sentiment_score = self._analyze_sentiment(full_text)
                            
                            # Extract entities
                            entities = self._extract_entities(full_text)
                            
                            # Create SocialPost
                            social_post = SocialPost(
                                platform="reddit",
                                post_id=post.get("id", ""),
                                author=post.get("author", ""),
                                text=full_text[:5000],  # Limit text length
                                url=f"https://reddit.com{post.get('permalink', '')}",
                                posted_at=datetime.fromtimestamp(post.get("created_utc", 0)),
                                sport=sport,
                                teams=entities.get("teams", []),
                                players=entities.get("players", []),
                                sentiment=sentiment,
                                sentiment_score=sentiment_score,
                                engagement={
                                    "score": post.get("score", 0),
                                    "comments": post.get("num_comments", 0),
                                    "upvote_ratio": post.get("upvote_ratio", 0.5),
                                }
                            )
                            
                            await self._store_social(social_post)
                        
                        if posts:
                            self._processing_stats["social_stored"] = self._processing_stats.get("social_stored", 0) + len(posts)
                            
                    except Exception as e:
                        self.logger.error(f"Reddit fetch failed for {url}: {e}")
                        continue
        
    async def _store_social(self, post: SocialPost) -> None:
        """Store social post in database."""
        self._db.execute("""
            INSERT OR IGNORE INTO social_posts
            (platform, post_id, author, text, url, posted_at, sport, teams,
             players, sentiment, sentiment_score, engagement)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            post.platform, post.post_id, post.author, post.text, post.url,
            post.posted_at.isoformat(), post.sport,
            json.dumps(post.teams), json.dumps(post.players),
            post.sentiment.value, post.sentiment_score,
            json.dumps(post.engagement)
        ))
        self._db.commit()
        self._processing_stats["social_stored"] += 1
        
    # ============================================================
    # Venue Conditions
    # ============================================================
    
    async def _update_venue_conditions(self) -> None:
        """Update venue conditions (roof, field, altitude)."""
        pass
        
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_game_final(self, event: Event) -> None:
        """Game final → trigger post-game data collection."""
        pass
        
    async def _on_weather_update(self, event: Event) -> None:
        """Weather update received."""
        pass
        
    async def _on_injury_report(self, event: Event) -> None:
        """Injury report received."""
        pass
        
    async def _on_news_article(self, event: Event) -> None:
        """News article received."""
        pass
        
    async def _on_news_classified(self, event: Event) -> None:
        """Handle classified news from news sentiment agent - store in news_articles table."""
        data = event.data
        # Store in news_articles table using existing schema
        if self._db:
            try:
                self._db.execute("""
                    INSERT OR IGNORE INTO news_articles 
                    (headline, summary, url, source, published_at, sport, 
                     teams, players, sentiment, sentiment_score, relevance_score, entities)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    data.get("title", ""),
                    data.get("content", ""),
                    data.get("url", ""),
                    data.get("source", ""),
                    data.get("published_at", datetime.utcnow().isoformat()),
                    data.get("sport", ""),
                    json.dumps(data.get("teams", [])),
                    json.dumps(data.get("players", [])),
                    data.get("sentiment", ""),
                    data.get("confidence", 0.0),
                    data.get("relevance_score", 0.0),
                    json.dumps(data.get("entities", {}))
                ))
                self._db.commit()
            except Exception as e:
                print(f"[AlternativeDataAgent] Error storing classified news: {e}")
        
    async def _on_news_alert(self, event: Event) -> None:
        """Handle high-impact news alerts."""
        data = event.data
        # Could trigger immediate signal generation or Kelly weight adjustment
        if self.event_bus:
            await self.event_bus.publish("signals.news_alert", {
                "item_id": data.get("item_id"),
                "title": data.get("title"),
                "category": data.get("category"),
                "direction": data.get("direction"),
                "magnitude_estimate": data.get("magnitude_estimate"),
                "confidence": data.get("confidence"),
                "source": data.get("source"),
                "url": data.get("url"),
                "timestamp": datetime.utcnow().isoformat()
            })
        
    async def _on_news_line_move_attribution(self, event: Event) -> None:
        """Handle line move attribution from news sentiment."""
        data = event.data
        # Store attribution for signal validation
        if self._db:
            try:
                self._db.execute("""
                    INSERT INTO line_move_attributions
                    (event_id, market, move_bps, attribution_confidence, news_items_json, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    data.get("event_id"),
                    data.get("market"),
                    data.get("move_bps"),
                    data.get("attribution_confidence"),
                    json.dumps(data.get("news_items", [])),
                    data.get("timestamp", datetime.utcnow().isoformat())
                ))
                self._db.commit()
            except Exception as e:
                print(f"[AlternativeDataAgent] Error storing attribution: {e}")
        
    async def _on_social_post(self, event: Event) -> None:
        """Social post received."""
        pass
        
    async def _on_data_query(self, event: Event) -> None:
        """Handle data query requests."""
        query_type = event.data.get("query_type")
        
        if query_type == "weather":
            event_id = event.data.get("event_id")
            weather = self._db.execute("""
                SELECT * FROM weather_forecasts WHERE event_id = ?
                ORDER BY forecast_time DESC LIMIT 1
            """, (event_id,)).fetchone()
            await self.event_bus.publish("alternative_data.weather_response", {
                "request_id": event.data.get("request_id"),
                "weather": dict(weather) if weather else None
            })
            
        elif query_type == "injuries":
            team = event.data.get("team")
            sport = event.data.get("sport")
            injuries = self._db.execute("""
                SELECT * FROM injury_reports
                WHERE team = ? AND sport = ? AND reported_at > datetime('now', '-7 days')
            """, (team, sport)).fetchall()
            await self.event_bus.publish("alternative_data.injuries_response", {
                "request_id": event.data.get("request_id"),
                "injuries": [dict(i) for i in injuries]
            })
            
        elif query_type == "news":
            sport = event.data.get("sport")
            team = event.data.get("team")
            query = "SELECT * FROM news_articles WHERE sport = ?"
            params = [sport]
            if team:
                query += " AND teams LIKE ?"
                params.append(f"%{team}%")
            query += " ORDER BY published_at DESC LIMIT 20"
            news = self._db.execute(query, params).fetchall()
            await self.event_bus.publish("alternative_data.news_response", {
                "request_id": event.data.get("request_id"),
                "news": [dict(n) for n in news]
            })
            
        elif query_type == "social":
            sport = event.data.get("sport")
            team = event.data.get("team")
            query = "SELECT * FROM social_posts WHERE sport = ?"
            params = [sport]
            if team:
                query += " AND teams LIKE ?"
                params.append(f"%{team}%")
            query += " ORDER BY posted_at DESC LIMIT 50"
            social = self._db.execute(query, params).fetchall()
            await self.event_bus.publish("alternative_data.social_response", {
                "request_id": event.data.get("request_id"),
                "social": [dict(s) for s in social]
            })
            
    # ============================================================
    # Stats & Health
    # ============================================================
    
    def get_stats(self) -> Dict:
        """Get processing statistics."""
        return dict(self._processing_stats)


async def create_alternative_data_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> AlternativeDataAgent:
    """Create and start Alternative Data agent."""
    if config is None:
        config = AgentConfig(
            name="AlternativeDataAgent",
            interval_seconds=300,  # 5 minutes
            enabled=True,
            config={
                "weather_update_minutes": 60,
                "injury_nlp_minutes": 30,
                "news_sentiment_minutes": 15,
                "social_sentiment_minutes": 5,
            }
        )
    agent = AlternativeDataAgent(config, event_bus)
    await agent._on_start()
    return agent