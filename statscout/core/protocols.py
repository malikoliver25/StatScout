"""
Protocol interfaces for StatScout adapters.
Define clear contracts between domain logic and external services.
"""
from typing import Protocol, Dict, List, Any, Optional, Literal
from dataclasses import dataclass
from datetime import datetime


# ===== Odds Provider =====
class OddsProvider(Protocol):
    """Interface for fetching odds from bookmakers."""
    
    async def fetch_odds(
        self,
        sport: str,
        markets: List[str],
        regions: Optional[List[str]] = None,
        date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch odds for a sport/markets."""
        ...
    
    async def fetch_live_odds(
        self,
        sport: str,
        event_ids: List[str],
        markets: List[str],
    ) -> List[Dict[str, Any]]:
        """Fetch live odds for specific events."""
        ...


# ===== ESPN Provider =====
class ESPNProvider(Protocol):
    """Interface for ESPN data (scores, schedules, team info)."""
    
    async def fetch_scoreboard(
        self,
        sport: str,
        date: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch scoreboard/events for a sport."""
        ...
    
    async def fetch_team_details(
        self,
        sport: str,
        team_id: str,
    ) -> Dict[str, Any]:
        """Fetch team roster, injuries, etc."""
        ...
    
    async def fetch_schedule(
        self,
        sport: str,
        season: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch full season schedule."""
        ...


# ===== Database Adapter =====
class DatabaseAdapter(Protocol):
    """Interface for database operations."""
    
    def connect(self) -> Any:
        """Get database connection."""
        ...
    
    def migrate(self, db: Any) -> None:
        """Run migrations."""
        ...
    
    def execute(self, db: Any, query: str, params: tuple = ()) -> Any:
        """Execute query."""
        ...
    
    def fetch_one(self, db: Any, query: str, params: tuple = ()) -> Optional[Dict]:
        """Fetch single row."""
        ...
    
    def fetch_all(self, db: Any, query: str, params: tuple = ()) -> List[Dict]:
        """Fetch all rows."""
        ...


# ===== Cache Adapter =====
class CacheAdapter(Protocol):
    """Interface for caching operations."""
    
    def get(self, namespace: str, key: str) -> Optional[Any]:
        """Get cached value."""
        ...
    
    def set(self, namespace: str, key: str, value: Any, ttl: int = 3600) -> None:
        """Set cached value with TTL."""
        ...
    
    def delete(self, namespace: str, key: str) -> None:
        """Delete cached value."""
        ...
    
    def clear_namespace(self, namespace: str) -> None:
        """Clear all keys in namespace."""
        ...


# ===== Notification Adapter =====
class NotificationAdapter(Protocol):
    """Interface for sending notifications."""
    
    async def send_message(self, message: str, parse_mode: Optional[str] = None) -> bool:
        """Send text message."""
        ...
    
    async def send_picks(self, picks: List[Dict], summary: str) -> bool:
        """Send formatted picks."""
        ...


# ===== CSV Cache Adapter =====
class CSVCacheAdapter(Protocol):
    """Interface for nflverse CSV caching."""
    
    def get_depth_chart(self, season: int) -> Dict[str, Dict[str, str]]:
        """Get QB depth chart (starter + backup)."""
        ...
    
    def get_injuries(self, season: int) -> List[Dict[str, Any]]:
        """Get injuries for season."""
        ...
    
    def get_schedules(self, season: int) -> List[Dict[str, Any]]:
        """Get schedules with weather."""
        ...
    
    def warm_cache(self, season: int) -> None:
        """Pre-warm all caches for a season."""
        ...


# ===== League API Adapter =====
class LeagueAPIAdapter(Protocol):
    """Interface for league-specific APIs (CFBD, NBA stats, etc.)."""
    
    async def get_team_pace(self, league: str, team_abbr: str) -> float:
        """Get team pace (possessions per 48 min for NBA, plays per game for NFL)."""
        ...
    
    async def get_h2h_history(
        self,
        league: str,
        team_a: str,
        team_b: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get head-to-head history."""
        ...
    
    async def get_recent_form(
        self,
        league: str,
        team_abbr: str,
        n_games: int = 5,
    ) -> Dict[str, Any]:
        """Get recent form/streak."""
        ...


# ===== Research Adapter =====
class ResearchAdapter(Protocol):
    """Interface for research operations."""
    
    async def run_full_research(
        self,
        sport: str,
        market: str,
        home_team: str,
        away_team: str,
        game_date: str,
        iterations: int = 3,
    ) -> Dict[str, Any]:
        """Run full research cycle."""
        ...
    
    async def get_paper_performance(
        self,
        sport: str,
        market: str,
    ) -> Dict[str, Any]:
        """Get paper trading performance."""
        ...


# ===== Data Transfer Objects =====
@dataclass
class GameEvent:
    """Normalized game event."""
    id: str
    sport: str
    home_team: str
    away_team: str
    home_abbr: str
    away_abbr: str
    game_date: datetime
    is_live: bool
    bookmakers: List[Dict[str, Any]]
    extra_bookmakers: Optional[List[Dict[str, Any]]] = None


@dataclass
class Pick:
    """Normalized betting pick."""
    event_id: str
    sport: str
    market: str
    side: str
    line: float
    price: int
    book: str
    edge: float
    confidence: float
    kelly_units: float
    metadata: Dict[str, Any]


@dataclass
class TeamContext:
    """Team situational context."""
    team_abbr: str
    rest_days: int
    games_last_4: int
    last_city: str
    is_back_to_back: bool
    is_revenge_game: bool
    is_lookahead_game: bool
    pace_rank: Optional[int] = None
    injury_impact: float = 0.0


# Protocol markers for auto-registration
class _ProtocolMarker:
    _is_protocol = True

# Apply marker to protocols
OddsProvider._is_protocol = True
ESPNProvider._is_protocol = True
DatabaseAdapter._is_protocol = True
CacheAdapter._is_protocol = True
NotificationAdapter._is_protocol = True
CSVCacheAdapter._is_protocol = True
LeagueAPIAdapter._is_protocol = True
ResearchAdapter._is_protocol = True