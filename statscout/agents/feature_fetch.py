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
from ..fetch import alternative_data  # Social sentiment, beat reporter NLP, weather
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
                                   budget: int = 100, per_sport_budget: int = 0) -> List[FetchResult]:
        """Fetch pre-game odds for scheduled run (uses Odds API credits).
        
        Args:
            budget: Total run budget (run_cap) for _over_budget checks
            per_sport_budget: Per-sport budget for internal filtering
        """
        if markets is None:
            markets = ["h2h", "spreads", "totals"]
        
        # Player prop markets to fetch (only for sports that support them)
        prop_markets_by_sport = {
            "basketball_nba": [
                "player_points", "player_rebounds", "player_assists",
                "player_points_rebounds", "player_points_rebounds_assists",
                "player_blocks", "player_steals", "player_threes_made"
            ],
            "basketball_ncaab": [
                "player_points", "player_rebounds", "player_assists",
                "player_points_rebounds", "player_points_rebounds_assists",
                "player_blocks", "player_steals", "player_threes_made"
            ],
            "americanfootball_nfl": [
                "player_pass_attempts", "player_rush_attempts",
                "player_receiving_yards", "player_receptions"
            ],
            "americanfootball_ncaaf": [],
            "baseball_mlb": [],
            "icehockey_nhl": [],
            "soccer_epl": [],
            "soccer_spain_la_liga": [],
            "soccer_germany_bundesliga": [],
            "soccer_italy_serie_a": [],
            "soccer_france_ligue_one": [],
            "soccer_usa_mls": [],
            "soccer_uefa_champs_league": [],
        }
        
        results = []
        bookmakers = self._config.get("bookmakers", ["pinnacle", "draftkings", "fanduel", "betmgm", "caesars"])
        
        for sport in sports:
            try:
                # Get prop markets for this sport
                prop_markets = prop_markets_by_sport.get(sport, [])
                all_markets = markets + prop_markets
                
                # Check per-sport budget for internal filtering
                credits = len(all_markets)  # 1 credit per market per region (us=1 region)
                if per_sport_budget > 0 and credits > per_sport_budget:
                    print(f"[FeatureFetcher] Skipping {sport}: {credits} credits > per_sport_budget {per_sport_budget}")
                    results.append(FetchResult(
                        sport=sport,
                        source="odds_api",
                        success=False,
                        error=f"Budget exceeded: {credits} > {per_sport_budget}"
                    ))
                    continue
                
                # Pass total budget (run_cap) for _over_budget checks
                data = odds_api.events(self._db, sport, bookmakers, all_markets, budget=budget)
                results.append(FetchResult(
                    sport=sport,
                    source="odds_api",
                    success=True,
                    data=data,
                    credits_used=credits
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
        """Fetch player last N games averages from actual game logs."""
        try:
            from ..fetch.espn import player_gamelog
            gamelog = player_gamelog(sport, n=n)
            # Compute recency-weighted averages from last N games
            out = {}
            for player_name, games in gamelog.items():
                if not games:
                    continue
                # Compute weighted averages (recent games weighted more)
                total_weight = 0
                weighted_stats = {}
                for i, game in enumerate(games[:n]):
                    weight = 1.0 / (i + 1)  # Recency weighting: 1, 1/2, 1/3...
                    total_weight += weight
                    for stat_name, value in game.items():
                        if stat_name in ('date', 'opponent', 'home_away'):
                            continue
                        try:
                            val = float(value)
                            if stat_name not in weighted_stats:
                                weighted_stats[stat_name] = 0
                            weighted_stats[stat_name] += val * weight
                        except (TypeError, ValueError):
                            continue
                # Normalize by total weight
                if total_weight > 0:
                    for stat_name, weighted_sum in weighted_stats.items():
                        weighted_stats[stat_name] = weighted_sum / total_weight
                out[player_name] = weighted_stats
            return out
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
                from ..fetch.league_apis import nba_player_per100, nba_lineup_net_rating, nba_hustle_stats_player, nba_hustle_stats_team, nba_player_tracking_stats, nba_team_tracking_stats, nba_today_starters
                data["player_per100"] = nba_player_per100()
                data["lineup_net"] = nba_lineup_net_rating()
                data["hustle_player"] = nba_hustle_stats_player()
                data["hustle_team"] = nba_hustle_stats_team()
                data["tracking_player"] = nba_player_tracking_stats()
                data["tracking_team"] = nba_team_tracking_stats()
                data["nba_starters"] = nba_today_starters()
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
                from ..fetch.league_apis import torvik_player_advanced, torvik_four_factors, torvik_defense
                data["player_advanced"] = torvik_player_advanced()
                data["four_factors"] = torvik_four_factors()
                data["team_defense"] = torvik_defense()
            elif sport == "americanfootball_ncaaf":
                from ..fetch.league_apis import cfbd_talent, cfbd_ats, cfbd_portal
                data["cfbd_talent"] = cfbd_talent()
                data["cfbd_ats"] = cfbd_ats()
                data["cfbd_portal"] = cfbd_portal()
            elif sport in ["soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
                           "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
                           "soccer_uefa_champs_league"]:
                from ..fetch.league_apis import understat_league, fotmob_fixtures, fotmob_xg_table
                data["understat"] = understat_league(sport)
                data["fotmob_fixtures"] = fotmob_fixtures(sport)
                data["fotmob_xg"] = fotmob_xg_table(sport)
            elif sport == "mma_mixed_martial_arts":
                from ..fetch.league_apis import fightcanon_events, ufcstats_fighter, ufcstats_fighter_meta
                data["fightcanon_events"] = fightcanon_events()
            elif sport == "boxing_boxing":
                from ..fetch.league_apis import boxrec_ratings
                data["boxrec_ratings"] = boxrec_ratings()
        except Exception as e:
            print(f"[FeatureFetcher] League-specific error for {sport}: {e}")
        
        return data
    
    async def fetch_referee_bias(self, sport: str) -> Dict:
        """Fetch referee/umpire bias data for a sport."""
        try:
            if sport == "basketball_nba":
                from ..fetch.nba_referee import nba_referee_crew_totals
                return {"nba_referee": nba_referee_crew_totals()}
            elif sport == "baseball_mlb":
                from ..fetch.league_apis import mlb_umpire_season_bias, mlb_umpire_impact
                from datetime import date
                today = date.today().isoformat()
                return {
                    "mlb_umpire_season_bias": mlb_umpire_season_bias(),
                    "mlb_umpire_impact_today": mlb_umpire_impact(date.today().isoformat()),
                }
            elif sport in ["soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
                           "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
                           "soccer_uefa_champs_league"]:
                from ..fetch.soccer_referee import soccer_referee_tendencies
                return {"soccer_referee": soccer_referee_tendencies()}
        except Exception as e:
            print(f"[FeatureFetcher] Referee bias error for {sport}: {e}")
        return {}

    async def fetch_prop_history(self, sport: str, player: str, market: str, days: int = 30) -> List[Dict]:
        """Fetch prop history for calibration."""
        try:
            from ..fetch.prop_history import get_prop_history
            return get_prop_history(self._db, sport, player, market, days)
        except Exception as e:
            print(f"[FeatureFetcher] Prop history error: {e}")
            return []

    async def fetch_player_gamelog(self, sport: str, n: int = 20) -> Dict:
        """Fetch player game logs for last N games (expanded history)."""
        try:
            from ..fetch.espn import player_gamelog
            return player_gamelog(sport, n=n)
        except Exception as e:
            print(f"[FeatureFetcher] Player gamelog error for {sport}: {e}")
            return {}

    async def fetch_betting_consensus(self, sport: str) -> Dict:
        """Fetch public betting consensus from free sources."""
        try:
            from ..fetch.free_sources import public_betting_consensus
            return public_betting_consensus(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Betting consensus error for {sport}: {e}")
            return {}

    async def fetch_narrative_signals(self, sport: str) -> Dict:
        """Fetch news/narrative signals from free sources."""
        try:
            from ..fetch.free_sources import news_narrative_signals
            return news_narrative_signals(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Narrative signals error for {sport}: {e}")
            return {}

    async def fetch_betting_splits(self, sport: str) -> Dict:
        """Fetch betting splits from free sources (Action Network public betting)."""
        try:
            from ..fetch.league_apis import action_public_betting
            return action_public_betting(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Betting splits error for {sport}: {e}")
            return {}

    async def fetch_social_sentiment(self, sport: str) -> Dict:
        """Fetch social sentiment from Bluesky/Reddit for a sport."""
        try:
            from ..fetch.alternative_data import social_sentiment
            return await social_sentiment(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Social sentiment error for {sport}: {e}")
            return {}

    async def fetch_beat_reporter_nlp(self, sport: str) -> Dict:
        """Fetch beat reporter NLP injury news for a sport."""
        try:
            from ..fetch.alternative_data import beat_reporter_nlp
            return await beat_reporter_nlp(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Beat reporter NLP error for {sport}: {e}")
            return {}

    async def fetch_weather_nowcast(self, sport: str) -> Dict:
        """Fetch weather nowcast from NOAA for outdoor sports."""
        try:
            from ..fetch.alternative_data import weather_nowcast
            return await weather_nowcast(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Weather nowcast error for {sport}: {e}")
            return {}

    async def fetch_nba_practice_participation(self) -> Dict:
        """Fetch NBA practice participation (DNP/Limited/Full)."""
        try:
            from ..fetch.free_sources import nba_practice_participation
            return nba_practice_participation()
        except Exception as e:
            print(f"[FeatureFetcher] NBA practice participation error: {e}")
            return {}

    async def fetch_nba_coach_comments(self) -> Dict:
        """Fetch NBA coach comments on injuries."""
        try:
            from ..fetch.free_sources import nba_coach_comments
            return nba_coach_comments()
        except Exception as e:
            print(f"[FeatureFetcher] NBA coach comments error: {e}")
            return {}

    async def fetch_nfl_coach_comments(self) -> Dict:
        """Fetch NFL coach comments on injuries."""
        try:
            from ..fetch.free_sources import nfl_coach_comments
            return nfl_coach_comments()
        except Exception as e:
            print(f"[FeatureFetcher] NFL coach comments error: {e}")
            return {}

    async def fetch_nba_load_management(self) -> Dict:
        """Fetch NBA load management patterns."""
        try:
            from ..fetch.free_sources import nba_load_management
            return nba_load_management()
        except Exception as e:
            print(f"[FeatureFetcher] NBA load management error: {e}")
            return {}

    async def fetch_nba_injury_history(self) -> Dict:
        """Fetch NBA injury history for accumulation tracking."""
        try:
            from ..fetch.free_sources import nba_injury_history
            return nba_injury_history()
        except Exception as e:
            print(f"[FeatureFetcher] NBA injury history error: {e}")
            return {}

    async def fetch_player_form_trajectory(self, sport: str) -> Dict:
        """Fetch player form trajectory (last 5 games vs line)."""
        try:
            from ..fetch.free_sources import player_form_trajectory
            return player_form_trajectory(sport)
        except Exception as e:
            print(f"[FeatureFetcher] Player form trajectory error: {e}")
            return {}

    async def fetch_nba_usage_rate_change(self) -> Dict:
        """Fetch NBA usage rate changes when stars are out."""
        try:
            from ..fetch.free_sources import nba_usage_rate_change
            return nba_usage_rate_change()
        except Exception as e:
            print(f"[FeatureFetcher] NBA usage rate change error: {e}")
            return {}

    async def fetch_nba_matchup_splits(self) -> Dict:
        """Fetch NBA matchup-specific splits."""
        try:
            from ..fetch.free_sources import nba_matchup_splits
            return nba_matchup_splits()
        except Exception as e:
            print(f"[FeatureFetcher] NBA matchup splits error: {e}")
            return {}

    async def fetch_nba_rest_days_prop_impact(self) -> Dict:
        """Fetch NBA rest days impact on props."""
        try:
            from ..fetch.free_sources import nba_rest_days_prop_impact
            return nba_rest_days_prop_impact()
        except Exception as e:
            print(f"[FeatureFetcher] NBA rest days prop impact error: {e}")
            return {}

    async def fetch_nba_pace_adjusted_projection(self) -> Dict:
        """Fetch NBA pace-adjusted projections."""
        try:
            from ..fetch.free_sources import nba_pace_adjusted_projection
            return nba_pace_adjusted_projection()
        except Exception as e:
            print(f"[FeatureFetcher] NBA pace adjusted projection error: {e}")
            return {}

    async def fetch_nba_referee_quarter_tendencies(self) -> Dict:
        """Fetch NBA referee quarter tendencies."""
        try:
            from ..fetch.free_sources import nba_referee_quarter_tendencies
            return nba_referee_quarter_tendencies()
        except Exception as e:
            print(f"[FeatureFetcher] NBA referee quarter tendencies error: {e}")
            return {}

    async def fetch_nba_referee_quarter_tendencies_enhanced(self) -> Dict:
        """Fetch enhanced NBA referee quarter tendencies."""
        try:
            from ..fetch.free_sources import nba_referee_quarter_tendencies_enhanced
            return nba_referee_quarter_tendencies_enhanced()
        except Exception as e:
            print(f"[FeatureFetcher] NBA referee quarter tendencies enhanced error: {e}")
            return {}

    async def fetch_crowd_noise_impact(self) -> Dict:
        """Fetch crowd noise impact (no free source - placeholder)."""
        try:
            from ..fetch.free_sources import crowd_noise_impact
            return crowd_noise_impact()
        except Exception as e:
            print(f"[FeatureFetcher] Crowd noise impact error: {e}")
            return {}

    async def fetch_travel_fatigue_granular(self) -> Dict:
        """Fetch granular travel fatigue data."""
        try:
            from ..fetch.free_sources import travel_fatigue_granular
            return travel_fatigue_granular()
        except Exception as e:
            print(f"[FeatureFetcher] Travel fatigue granular error: {e}")
            return {}

    async def fetch_altitude_acclimation(self) -> Dict:
        """Fetch altitude acclimation data."""
        try:
            from ..fetch.free_sources import altitude_acclimation
            return altitude_acclimation()
        except Exception as e:
            print(f"[FeatureFetcher] Altitude acclimation error: {e}")
            return {}

    async def fetch_nba_referee_quarter_tendencies_enhanced_v2(self) -> Dict:
        """Fetch enhanced NBA referee quarter tendencies v2."""
        try:
            from ..fetch.free_sources import nba_referee_quarter_tendencies_enhanced
            return nba_referee_quarter_tendencies_enhanced()
        except Exception as e:
            print(f"[FeatureFetcher] NBA referee quarter tendencies enhanced v2 error: {e}")
            return {}

    async def fetch_leo_nfl(self) -> Dict:
        """Fetch Leo Open Sports Data Feed - NFL."""
        try:
            from ..fetch.free_sources import leo_nfl_data
            return leo_nfl_data()
        except Exception as e:
            print(f"[FeatureFetcher] Leo NFL error: {e}")
            return {}

    async def fetch_leo_nba(self) -> Dict:
        """Fetch Leo Open Sports Data Feed - NBA."""
        try:
            from ..fetch.free_sources import leo_nba_data
            return leo_nba_data()
        except Exception as e:
            print(f"[FeatureFetcher] Leo NBA error: {e}")
            return {}

    async def fetch_leo_mlb(self) -> Dict:
        """Fetch Leo Open Sports Data Feed - MLB."""
        try:
            from ..fetch.free_sources import leo_mlb_data
            return leo_mlb_data()
        except Exception as e:
            print(f"[FeatureFetcher] Leo MLB error: {e}")
            return {}

    async def fetch_captracker_live(self, sport: str) -> Dict:
        """Fetch CAPTRACKER free live signals."""
        try:
            from ..fetch.free_sources import captracker_live_signals
            return captracker_live_signals(sport)
        except Exception as e:
            print(f"[FeatureFetcher] CAPTRACKER {sport} error: {e}")
            return {}

    async def fetch_prizepicks(self, sport: str) -> Dict:
        """Fetch PrizePicks live player props."""
        try:
            from ..fetch.free_sources import prizepicks_props
            return prizepicks_props(sport)
        except Exception as e:
            print(f"[FeatureFetcher] PrizePicks {sport} error: {e}")
            return {}

    async def fetch_backedbystats(self, sport: str) -> Dict:
        """Fetch BackedByStats free player props."""
        try:
            from ..fetch.free_sources import backedbystats_props
            return backedbystats_props(sport)
        except Exception as e:
            print(f"[FeatureFetcher] BackedByStats {sport} error: {e}")
            return {}

    async def fetch_allsportdata(self, sport: str) -> Dict:
        """Fetch AllSportData free signals."""
        try:
            from ..fetch.free_sources import allsportdata_signals
            return allsportdata_signals(sport)
        except Exception as e:
            print(f"[FeatureFetcher] AllSportData {sport} error: {e}")
            return {}

    async def fetch_nfl_game_script_enhanced(self) -> Dict:
        """Fetch enhanced NFL game script from nflverse."""
        try:
            from ..fetch.free_sources import nfl_game_script_enhanced
            return nfl_game_script_enhanced()
        except Exception as e:
            print(f"[FeatureFetcher] NFL game script enhanced error: {e}")
            return {}


async def fetch_live_context(db, event_ids: List[str]) -> Dict:
    """
    Fetch live context from VM tables (microstructure, news, line moves).
    Reads from tables populated by live mode on VM.
    
    Args:
        db: Database connection
        event_ids: List of event IDs to fetch for
    
    Returns:
        Dict with vpin, steam, news, micro for each event
    """
    if not event_ids:
        return {"vpin": {}, "steam": {}, "news": {}, "live_features": {}}
    
    import time
    cutoff = time.time() - 86400  # last 24h
    placeholders = ",".join("?" * len(event_ids))
    
    # VPIN / microstructure
    vpin_rows = db.execute(f"""
        SELECT event_id, alert_type, value, threshold, confidence, ts, metadata
        FROM microstructure_alerts
        WHERE ts > ? AND event_id IN ({placeholders})
    """, [cutoff] + event_ids).fetchall()
    
    # Steam / sharp money
    steam_rows = db.execute(f"""
        SELECT event_id, market, move_bps, attribution, attribution_confidence, timestamp, metadata
        FROM line_move_attributions
        WHERE timestamp > ? AND event_id IN ({placeholders})
    """, [cutoff] + event_ids).fetchall()
    
    # News sentiment
    news_rows = db.execute(f"""
        SELECT event_id, headline, summary, source, published_at, sentiment_score, relevance_score, entities
        FROM news_articles
        WHERE ts > ? AND event_id IN ({placeholders})
    """, [cutoff] + event_ids).fetchall()
    
    # Pre-computed live feature vectors
    lfv_rows = db.execute(f"""
        SELECT event_id, feature_json, computed_at, expires_at
        FROM live_feature_vectors
        WHERE expires_at > ? AND event_id IN ({placeholders})
    """, [time.time()] + event_ids).fetchall()
    
    # Organize by event_id
    vpin_by_event = {}
    for r in vpin_rows:
        eid = r["event_id"]
        if eid not in vpin_by_event:
            vpin_by_event[eid] = []
        vpin_by_event[eid].append(dict(r))
    
    steam_by_event = {}
    for r in steam_rows:
        eid = r["event_id"]
        if eid not in steam_by_event:
            steam_by_event[eid] = []
        steam_by_event[eid].append(dict(r))
    
    news_by_event = {}
    for r in news_rows:
        eid = r["event_id"]
        if eid not in news_by_event:
            news_by_event[eid] = []
        news_by_event[eid].append(dict(r))
    
    lfv_by_event = {}
    for r in lfv_rows:
        import json
        lfv_by_event[r["event_id"]] = json.loads(r["feature_json"])
    
    return {
        "vpin": vpin_by_event,
        "steam": steam_by_event,
        "news": news_by_event,
        "live_features": lfv_by_event,
    }


async def fetch_all_pre_game_features(db, config: Dict, sports: List[str], 
                                       budget: int = 100) -> Dict:
    """
    Main entry point for scheduled runs.
    Fetches all pre-game data needed for pick generation.
    """
    fetcher = FeatureFetcher(db, config)
    
    # Allocate budget per sport (evenly split from the slate budget)
    per_sport_budget = budget // max(1, len(sports)) if budget > 0 else 0
    
    # Run fetches in parallel where possible
    results = {}
    
    # 1. Pre-game odds (uses budget) - skip if budget is 0 (dry_run mode)
    # Pass the total run budget (run_cap) for _over_budget checks, 
    # and per_sport_budget for internal sport filtering
    if budget > 0:
        odds_results = await fetcher.fetch_pre_game_odds(sports, budget=budget, per_sport_budget=per_sport_budget)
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
    
    # 7. Live context from VM (microstructure, news, line moves)
    # Collect event_ids from odds data
    event_ids = []
    for sport, games in results["odds"].items():
        for game in games:
            if game.get("id"):
                event_ids.append(game["id"])
    
    if event_ids:
        results["live_context"] = await fetch_live_context(db, event_ids)
    else:
        results["live_context"] = {"vpin": {}, "steam": {}, "news": {}, "live_features": {}}
    
    # 8. Player gamelog (expanded history)
    player_gamelog = {}
    for sport in sports:
        player_gamelog[sport] = await fetcher.fetch_player_gamelog(sport, n=20)
    results["player_gamelog"] = player_gamelog
    
    # 9. Referee/umpire bias
    referee_bias = {}
    for sport in sports:
        referee_bias[sport] = await fetcher.fetch_referee_bias(sport)
    results["referee_bias"] = referee_bias
    
    # 10. Player gamelog (expanded history)
    player_gamelog = {}
    for sport in sports:
        player_gamelog[sport] = await fetcher.fetch_player_gamelog(sport, n=20)
    results["player_gamelog"] = player_gamelog
    
    # 12. Betting consensus from free sources
    betting_consensus = {}
    for sport in sports:
        betting_consensus[sport] = await fetcher.fetch_betting_consensus(sport)
    results["betting_consensus"] = betting_consensus
    
    # 13. Narrative signals from free sources
    narrative_signals = {}
    for sport in sports:
        narrative_signals[sport] = await fetcher.fetch_narrative_signals(sport)
    results["narrative_signals"] = narrative_signals
    
    # 14. Public betting data (Action Network public betting percentages)
    public_betting = {}
    for sport in sports:
        public_betting[sport] = await fetcher.fetch_betting_splits(sport)
    results["public_betting"] = public_betting
    
    # 15. Social sentiment from Bluesky/Reddit
    social_sentiment = {}
    for sport in sports:
        social_sentiment[sport] = await fetcher.fetch_social_sentiment(sport)
    results["social_sentiment"] = social_sentiment
    
    # 16. Beat reporter NLP for injuries
    beat_reporter = {}
    for sport in sports:
        beat_reporter[sport] = await fetcher.fetch_beat_reporter_nlp(sport)
    results["beat_reporter"] = beat_reporter
    
    # 17. Weather nowcast from NOAA
    weather_nowcast = {}
    for sport in sports:
        weather_nowcast[sport] = await fetcher.fetch_weather_nowcast(sport)
    results["weather_nowcast"] = weather_nowcast
    
    # 18. NEW: Free data sources for all new signals
    print(f"[FeatureFetcher] Fetching new free data sources...")
    
    # Roster/News data
    nba_practice_participation = await fetcher.fetch_nba_practice_participation()
    nba_coach_comments = await fetcher.fetch_nba_coach_comments()
    nfl_coach_comments = await fetcher.fetch_nfl_coach_comments()
    nba_load_management = await fetcher.fetch_nba_load_management()
    nba_injury_history = await fetcher.fetch_nba_injury_history()
    results["nba_practice_participation"] = nba_practice_participation
    results["nba_coach_comments"] = nba_coach_comments
    results["nfl_coach_comments"] = nfl_coach_comments
    results["nba_load_management"] = nba_load_management
    results["nba_injury_history"] = nba_injury_history
    
    # Prop-specific data
    player_form_trajectory = await fetcher.fetch_player_form_trajectory("basketball_nba")
    nba_usage_rate_change = await fetcher.fetch_nba_usage_rate_change()
    nba_matchup_splits = await fetcher.fetch_nba_matchup_splits()
    nba_rest_days_prop_impact = await fetcher.fetch_nba_rest_days_prop_impact()
    nba_pace_adjusted_projection = await fetcher.fetch_nba_pace_adjusted_projection()
    results["player_form_trajectory"] = player_form_trajectory
    results["nba_usage_rate_change"] = nba_usage_rate_change
    results["nba_matchup_splits"] = nba_matchup_splits
    results["nba_rest_days_prop_impact"] = nba_rest_days_prop_impact
    results["nba_pace_adjusted_projection"] = nba_pace_adjusted_projection
    
    # Referee/Context data
    nba_referee_quarter_tendencies = await fetcher.fetch_nba_referee_quarter_tendencies()
    nba_referee_quarter_tendencies_enhanced = await fetcher.fetch_nba_referee_quarter_tendencies_enhanced()
    crowd_noise_impact = await fetcher.fetch_crowd_noise_impact()
    travel_fatigue_granular = await fetcher.fetch_travel_fatigue_granular()
    altitude_acclimation = await fetcher.fetch_altitude_acclimation()
    results["nba_referee_quarter_tendencies"] = nba_referee_quarter_tendencies
    results["nba_referee_quarter_tendencies_enhanced"] = nba_referee_quarter_tendencies_enhanced
    results["crowd_noise_impact"] = crowd_noise_impact
    results["travel_fatigue_granular"] = travel_fatigue_granular
    results["altitude_acclimation"] = altitude_acclimation
    
    print(f"[FeatureFetcher] New free data sources fetched")
    
    # 19. NEW FREE SOURCES FROM WEB SEARCH
    print(f"[FeatureFetcher] Fetching additional free data sources (Leo, CAPTRACKER, PrizePicks, BackedByStats, AllSportData)...")
    
    # Leo Open Sports Data Feed
    leo_nfl = await fetcher.fetch_leo_nfl()
    leo_nba = await fetcher.fetch_leo_nba()
    leo_mlb = await fetcher.fetch_leo_mlb()
    results["leo_nfl"] = leo_nfl
    results["leo_nba"] = leo_nba
    results["leo_mlb"] = leo_mlb
    
    # CAPTRACKER Free Live Signals
    captracker_soccer = await fetcher.fetch_captracker_live("soccer")
    captracker_wnba = await fetcher.fetch_captracker_live("wnba")
    captracker_mlb = await fetcher.fetch_captracker_live("mlb")
    results["captracker_live_soccer"] = captracker_soccer
    results["captracker_live_wnba"] = captracker_wnba
    results["captracker_live_mlb"] = captracker_mlb
    
    # PrizePicks Live Props
    prizepicks_nba = await fetcher.fetch_prizepicks("nba")
    prizepicks_nfl = await fetcher.fetch_prizepicks("nfl")
    prizepicks_mlb = await fetcher.fetch_prizepicks("mlb")
    prizepicks_nhl = await fetcher.fetch_prizepicks("nhl")
    results["prizepicks_nba"] = prizepicks_nba
    results["prizepicks_nfl"] = prizepicks_nfl
    results["prizepicks_mlb"] = prizepicks_mlb
    results["prizepicks_nhl"] = prizepicks_nhl
    
    # BackedByStats Props
    backedbystats_nba = await fetcher.fetch_backedbystats("nba")
    backedbystats_nfl = await fetcher.fetch_backedbystats("nfl")
    backedbystats_mlb = await fetcher.fetch_backedbystats("mlb")
    results["backedbystats_nba"] = backedbystats_nba
    results["backedbystats_nfl"] = backedbystats_nfl
    results["backedbystats_mlb"] = backedbystats_mlb
    
    # AllSportData Signals
    allsportdata_nfl = await fetcher.fetch_allsportdata("nfl")
    allsportdata_nhl = await fetcher.fetch_allsportdata("nhl")
    allsportdata_nba = await fetcher.fetch_allsportdata("nba")
    results["allsportdata_nfl"] = allsportdata_nfl
    results["allsportdata_nhl"] = allsportdata_nhl
    results["allsportdata_nba"] = allsportdata_nba
    
    # NFL Game Script Enhanced
    nfl_game_script_enhanced = await fetcher.fetch_nfl_game_script_enhanced()
    results["nfl_game_script_enhanced"] = nfl_game_script_enhanced
    
    print(f"[FeatureFetcher] Additional free data sources fetched")
    
    return results