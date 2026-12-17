"""
Unified Feature Fetch Module
Centralizes all data fetching for the agent system.
Replaces scattered imports from main.py.
"""
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass

from .. import db as dbmod
from ..fetch import odds as odds_api
from ..fetch import espn, context, schedule as schedule_mod
from ..fetch import league_apis, prop_history, free_sources
from ..engine.calibrate import _normalize_team


@dataclass
class FetchResult:
    """Result of a fetch operation."""
    sport: str
    source: str
    success: bool
    data: Any = None
    error: Optional[str] = None
    credits_used: int = 0


class FeatureFetcher:
    """Unified fetcher for all feature data."""
    
    def __init__(self, db, config: Dict = None):
        self._db = db
        self._config = config or {}
    
    async def fetch_pre_game_odds(self, sports: List[str], markets: List[str] = None, 
                                   budget: int = 100) -> List[FetchResult]:
        """Fetch pre-game odds for scheduled run (uses Odds API credits)."""
        if markets is None:
            markets = ["h2h", "spreads", "totals"]
        
        results = []
        bookmakers = self._config.get("bookmakers", ["pinnacle", "draftkings", "fanduel", "betmgm", "caesars"])
        
        for sport in sports:
            try:
                # Check budget via BudgetPacingAgent
                data = await odds_api.events(self._db, sport, bookmakers, markets, budget=budget)
                results.append(FetchResult(
                    sport=sport,
                    source="odds_api",
                    success=True,
                    data=data,
                    credits_used=len(markets)  # 1 credit per market
                ))
            except Exception as e:
                results.append(FetchResult(
                    sport=sport,
                    source="odds_api",
                    success=False,
                    error=str(e)
                ))
        
        return results
    
    async def fetch_player_stats(self, sport: str) -> Dict:
        """Fetch player season stats (from ESPN/league APIs)."""
        try:
            from ..fetch.espn import player_season_stats
            return player_season_stats(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Player stats error for {sport}: {e}")
            return {}
    
    async def fetch_player_last5(self, sport: str, team_names: List[str] = None, n: int = 5) -> Dict:
        """Fetch player last N games averages."""
        try:
            from ..fetch.espn import player_last5
            return player_last5(sport, team_names, n)
        except Exception as e:
            print(f"[FeatureFetcher] Player last5 error for {sport}: {e}")
            return {}
    
    async def fetch_team_schedule(self, sport: str, days_ahead: int = 14) -> List[Dict]:
        """Fetch upcoming game schedule."""
        try:
            from ..fetch.schedule import get_schedule
            return get_schedule(sport, days_ahead)
        except Exception as e:
            print(f"[FeatureFetcher] Schedule error for {sport}: {e}")
            return []
    
    async def fetch_injuries(self, sport: str) -> Dict:
        """Fetch injury data from multiple sources."""
        injuries = {}
        
        # ESPN injuries
        try:
            from ..fetch.espn import get_injuries
            injuries["espn"] = get_injuries(sport)
        except Exception:
            pass
        
        # Free sources (nflverse, etc.)
        try:
            from ..fetch.free_sources import get_injuries as free_injuries
            injuries["free"] = free_injuries(sport)
        except Exception:
            pass
        
        return injuries
    
    async def fetch_weather(self, sport: str, games: List[Dict]) -> Dict:
        """Fetch weather for outdoor games."""
        weather = {}
        try:
            from ..fetch.context import get_weather_for_games
            weather = get_weather_for_games(games)
        except Exception as e:
            print(f"[FeatureFetcher] Weather error: {e}")
        return weather
    
    async def fetch_context(self, sport: str) -> Dict:
        """Fetch context data (rest, travel, altitude, etc.)."""
        try:
            from ..fetch.context import get_context
            return get_context(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Context error for {sport}: {e}")
            return {}
    
    async def fetch_league_specific(self, sport: str) -> Dict:
        """Fetch sport-specific advanced metrics."""
        data = {}
        
        try:
            if sport == "americanfootball_nfl":
                from ..fetch.league_apis import nfl_team_epa, nfl_player_receiving
                data["team_epa"] = nfl_team_epa()
                data["player_receiving"] = nfl_player_receiving()
            elif sport == "basketball_nba":
                from ..fetch.league_apis import nba_player_per100, nba_lineup_net_rating
                data["player_per100"] = nba_player_per100()
                data["lineup_net"] = nba_lineup_net_rating()
            elif sport == "baseball_mlb":
                from ..fetch.league_apis import savant_batter_expected, savant_pitcher_pct, mlb_lineups
                data["batter_expected"] = savant_batter_expected()
                data["pitcher_pct"] = savant_pitcher_pct()
                data["lineups"] = mlb_lineups()
            elif sport == "icehockey_nhl":
                from ..fetch.league_apis import moneypuck_team_xg, moneypuck_goalie_gsax
                data["team_xg"] = moneypuck_team_xg()
                data["goalie_gsax"] = moneypuck_goalie_gsax()
            elif sport == "basketball_ncaab":
                from ..fetch.league_apis import torvik_player_advanced, torvik_four_factors, torvik_team_defense
                data["player_advanced"] = torvik_player_advanced()
                data["four_factors"] = torvik_four_factors()
                data["team_defense"] = torvik_team_defense()
        except Exception as e:
            print(f"[FeatureFetcher] League-specific error for {sport}: {e}")
        
        return data
    
    async def fetch_prop_history(self, sport: str, player: str, market: str, days: int = 30) -> List[Dict]:
        """Fetch prop history for calibration."""
        try:
            from ..fetch.prop_history import get_prop_history
            return get_prop_history(self._db, sport, player, market, days)
        except Exception as e:
            print(f"[FeatureFetcher] Prop history error: {e}")
            return []


async def fetch_all_pre_game_features(db, config: Dict, sports: List[str], 
                                       budget: int = 100) -> Dict:
    """
    Main entry point for scheduled runs.
    Fetches all pre-game data needed for pick generation.
    """
    fetcher = FeatureFetcher(db, config)
    
    # Run fetches in parallel where possible
    results = {}
    
    # 1. Pre-game odds (uses budget) - skip if budget is 0 (dry_run mode)
    if budget > 0:
        odds_results = await fetcher.fetch_pre_game_odds(sports, budget=budget)
        results["odds"] = {r.sport: r.data for r in odds_results if r.success}
        results["odds_errors"] = {r.sport: r.error for r in odds_results if not r.success}
    else:
        print(f"[FeatureFetcher] Skipping odds API fetch (budget={budget}, dry_run mode)")
        results["odds"] = {}
        results["odds_errors"] = {}
    
    # 2. Player stats (all sports)
    player_stats = {}
    for sport in sports:
        player_stats[sport] = await fetcher.fetch_player_stats(sport)
    results["player_stats"] = player_stats
    
    # 3. Player last 5 games
    player_last5 = {}
    for sport in sports:
        player_last5[sport] = await fetcher.fetch_player_last5(sport)
    results["player_last5"] = player_last5
    
    # 4. Schedules
    schedules = {}
    for sport in sports:
        schedules[sport] = await fetcher.fetch_team_schedule(sport)
    results["schedules"] = schedules
    
    # 5. Context (rest, travel, altitude)
    context_data = {}
    for sport in sports:
        context_data[sport] = await fetcher.fetch_context(sport)
    results["context"] = context_data
    
    # 6. League-specific advanced metrics
    league_data = {}
    for sport in sports:
        league_data[sport] = await fetcher.fetch_league_specific(sport)
    results["league_specific"] = league_data
    
    return results