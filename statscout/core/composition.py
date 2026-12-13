"""
Composition Root - Wire all dependencies for StatScout.
This is where concrete implementations are bound to protocols.
"""
from statscout.core import (
    configure_services,
    register,
    register_instance,
    ServiceContainer,
    # Protocols
    OddsProvider,
    ESPNProvider,
    DatabaseAdapter,
    CacheAdapter,
    NotificationAdapter,
    CSVCacheAdapter,
    LeagueAPIAdapter,
    ResearchAdapter,
)
# Import concrete implementations
from statscout.fetch.odds import events as fetch_odds_impl
from statscout.fetch.espn import (
    scoreboard as fetch_scoreboard_impl,
    event_details as fetch_team_details_impl,
    teams as fetch_schedule_impl,
)
from statscout import db as db_impl
from statscout.engine.cache import CacheManager, get_cache_manager
from statscout.notify.telegram import push as send_telegram, digest as send_picks_telegram
from statscout.fetch.csv_cache import (
    get_depth_chart as get_depth_chart_impl,
    get_injuries as get_injuries_impl,
    get_schedule as get_schedules_impl,
    download_csv as warm_cache_impl,
)
from statscout.fetch.league_apis import (
    cfbd_drives as get_cfbd_drives_impl,
    nba_team_advanced as get_nba_team_advanced_impl,
    wnba_team_advanced as get_wnba_team_advanced_impl,
    nfl_pbp_matchup as get_nfl_pbp_matchup_impl,
)
from statscout.research.agent import ResearchAgent


# Adapter classes that implement protocols
class OddsProviderImpl:
    """Concrete OddsProvider implementation."""
    
    def __init__(self):
        from statscout import db as db_impl
        self._db = db_impl.connect()
    
    async def fetch_odds(self, sport, markets, regions=None, date=None):
        bookmakers = "pinnacle,draftkings,fanduel,betmgm,caesars,espnbet"
        return await fetch_odds_impl(self._db, sport, bookmakers, markets, date_from=date)
    
    async def fetch_live_odds(self, sport, event_ids, markets):
        bookmakers = "pinnacle,draftkings,fanduel,betmgm,caesars,espnbet"
        # Use event_odds for live
        from statscout.fetch.odds import event_odds
        results = []
        for event_id in event_ids:
            data = await event_odds(self._db, sport, event_id, bookmakers, markets)
            if data:
                results.append(data)
        return results


class ESPNProviderImpl:
    """Concrete ESPNProvider implementation."""
    
    async def fetch_scoreboard(self, sport, date=None, limit=100):
        # scoreboard uses league_key, not sport
        return await fetch_scoreboard_impl(sport, date)
    
    async def fetch_team_details(self, sport, team_id):
        # event_details uses league_key and espn_event_id
        return await fetch_team_details_impl(sport, team_id)
    
    async def fetch_schedule(self, sport, season=None):
        # teams uses league_key
        return await fetch_schedule_impl(sport)


class DatabaseAdapterImpl:
    """Concrete DatabaseAdapter implementation."""
    
    def connect(self):
        return db_impl.connect()
    
    def migrate(self, db):
        return db_impl.migrate(db)
    
    def execute(self, db, query, params=()):
        return db.execute(query, params)
    
    def fetch_one(self, db, query, params=()):
        row = db.execute(query, params).fetchone()
        return dict(row) if row else None
    
    def fetch_all(self, db, query, params=()):
        rows = db.execute(query, params).fetchall()
        return [dict(r) for r in rows]


class CacheAdapterImpl:
    """Concrete CacheAdapter implementation using CacheManager."""
    
    def __init__(self):
        self._cache = get_cache_manager()
    
    def get(self, namespace: str, key: str):
        return self._cache.get(namespace, key)
    
    def set(self, namespace: str, key: str, value, ttl: int = 3600):
        self._cache.set(namespace, key, value, ttl)
    
    def delete(self, namespace: str, key: str):
        self._cache.delete(namespace, key)
    
    def clear_namespace(self, namespace: str):
        self._cache.clear_namespace(namespace)


class NotificationAdapterImpl:
    """Concrete NotificationAdapter implementation (Telegram)."""
    
    async def send_message(self, message: str, parse_mode: str = None):
        return await send_telegram(message, parse_mode)
    
    async def send_picks(self, picks, summary: str):
        return await send_picks_telegram(picks, summary)


class CSVCacheAdapterImpl:
    """Concrete CSVCacheAdapter implementation."""
    
    def get_depth_chart(self, season: int):
        return get_depth_chart_impl(season)
    
    def get_injuries(self, season: int):
        return get_injuries_impl(season)
    
    def get_schedules(self, season: int):
        return get_schedules_impl(season)
    
    def warm_cache(self, season: int):
        warm_cache_impl(season)


class LeagueAPIAdapterImpl:
    """Concrete LeagueAPIAdapter implementation."""
    
    async def get_team_pace(self, league: str, team_abbr: str):
        if "nba" in league or "wnba" in league:
            data = await get_nba_team_advanced_impl()
            return data.get(team_abbr, {}).get("pace", 100.0)
        elif "nfl" in league or "ncaaf" in league:
            data = await get_cfbd_drives_impl()
            return data.get(team_abbr, {}).get("pace", 65.0)
        return 100.0
    
    async def get_h2h_history(self, league: str, team_a: str, team_b: str, limit=10):
        # Use nfl_pbp_matchup for NFL
        if "nfl" in league:
            return await get_nfl_pbp_matchup_impl(team_a, team_b)
        return []
    
    async def get_recent_form(self, league: str, team_abbr: str, n_games=5):
        # Placeholder - could use scoreboard history
        return {}


class ResearchAdapterImpl:
    """Concrete ResearchAdapter implementation."""
    
    def __init__(self):
        self._agent = ResearchAgent({})
    
    async def run_full_research(self, sport, market, home_team, away_team, game_date, iterations=3):
        from statscout.research.agent import ResearchSession
        session = ResearchSession(
            target_market=f"{sport}:{market}",
            home_team=home_team,
            away_team=away_team,
            game_date=game_date,
        )
        return await self._agent.run_full_research(session)
    
    async def get_paper_performance(self, sport, market):
        from statscout import db as dbmod
        db = dbmod.connect()
        return dbmod.get_paper_performance(db, sport, market)


def configure_container(container: ServiceContainer = None) -> ServiceContainer:
    """Configure and return the DI container with all services."""
    if container is None:
        container = ServiceContainer()
    
    # Register adapters
    container.register(OddsProvider, factory=lambda: OddsProviderImpl(), singleton=True)
    container.register(ESPNProvider, factory=lambda: ESPNProviderImpl(), singleton=True)
    container.register(DatabaseAdapter, factory=lambda: DatabaseAdapterImpl(), singleton=True)
    container.register(CacheAdapter, factory=lambda: CacheAdapterImpl(), singleton=True)
    container.register(NotificationAdapter, factory=lambda: NotificationAdapterImpl(), singleton=True)
    container.register(CSVCacheAdapter, factory=lambda: CSVCacheAdapterImpl(), singleton=True)
    container.register(LeagueAPIAdapter, factory=lambda: LeagueAPIAdapterImpl(), singleton=True)
    container.register(ResearchAdapter, factory=lambda: ResearchAdapterImpl(), singleton=True)
    
    return container


def bootstrap() -> None:
    """Bootstrap the application - call once at startup."""
    configure_services(configure_container)


# Auto-bootstrap on import (for CLI scripts)
if __name__ != "__main__":
    bootstrap()