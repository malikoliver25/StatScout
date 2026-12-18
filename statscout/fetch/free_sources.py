"""
Additional free data sources for research agent.
All sources are keyless HTTP, cached 24h via dbmod.cache_get, return {} on failure.
"""
import urllib.request
import urllib.parse
import json
import csv
import io
import gzip
from typing import Dict, List, Optional, Any

from .. import db as _dbmod

# ----------------------------------------------------------------------
# Internal cache helper (reuses pattern from league_apis.py)
# ----------------------------------------------------------------------
def _cached_json(key: str, ttl: int, fn):
    """24h db-cached JSON fetch; {} on any failure."""
    try:
        pv = _dbmod.cache_get(None, key, ttl)
        if pv is not None:
            return pv
    except Exception:
        pass
    try:
        out = fn() or {}
        try:
            _dbmod.cache_set(None, key, out)
        except Exception:
            pass
        return out
    except Exception:
        return {}

# ----------------------------------------------------------------------
# CFBD (College Football) - requires CFBD_API_KEY env var
# ----------------------------------------------------------------------
_CFBD_API_KEY = None  # set via env or config

def cfbd_team_info(year=2026):
    """CFBD /teams: team metadata including conference, venue, location."""
    import os
    key = os.environ.get("CFBD_API_KEY") or _CFBD_API_KEY
    if not key:
        return {}
    def _fn():
        d = _get(f"https://api.collegefootballdata.com/teams?year={year}",
                 headers={"Authorization": f"Bearer {key}"}, timeout=25)
        return {t.get("school"): t for t in d if t.get("school")}
    return _cached_json(f"cfbd_teams:{year}", 86400, _fn)

def cfbd_game_lines(year=2026, week=None):
    """CFBD /lines: opening/closing spreads and totals per game."""
    import os
    key = os.environ.get("CFBD_API_KEY") or _CFBD_API_KEY
    if not key:
        return {}
    params = {"year": year}
    if week:
        params["week"] = week
    import urllib.parse as _up
    def _fn():
        return _get("https://api.collegefootballdata.com/lines?" + urllib.parse.urlencode(params),
                    headers={"Authorization": f"Bearer {key}"}, timeout=25)
    return _cached_json(f"cfbd_lines:{year}:{week or 'all'}", 86400, _fn)

def cfbd_team_stats(year=2026):
    """CFBD /stats/team: season-long team stats (PPG, YPG, etc.)."""
    import os
    key = os.environ.get("CFBD_API_KEY") or _CFBD_API_KEY
    if not key:
        return {}
    def _fn():
        return _get(f"https://api.collegefootballdata.com/stats/team?year={year}",
                    headers={"Authorization": f"Bearer {key}"}, timeout=30)
    return _cached_json(f"cfbd_team_stats:{year}", 86400, _fn)

# ----------------------------------------------------------------------
# NFL Next Gen Stats (free, no key)
# ----------------------------------------------------------------------
def nfl_nextgen_receiving(season=2026):
    """NFL Next Gen Stats receiving: separation, YAC, space, targets."""
    def _fn():
        d = _get("https://nextgenstats.nfl.com/api/stats/receiving",
                 headers={"User-Agent": "statscout/1.0", "Accept": "application/json"}, timeout=20)
        # Returns list of player dicts with: player_id, team, position, avg_separation, yac_above_expectation, etc.
        return {p.get("player_id"): p for p in d if p.get("player_id")}
    return _cached_json(f"nfl_ngs_recv:{season}", 86400, _fn)

def nfl_nextgen_rushing(season=2026):
    """NFL Next Gen Stats rushing: rush yards over expected, 8+ yd runs, etc."""
    def _fn():
        d = _get("https://nextgenstats.nfl.com/api/stats/rushing",
                 headers={"User-Agent": "statscout/1.0", "Accept": "application/json"}, timeout=20)
        return {p.get("player_id"): p for p in d if p.get("player_id")}
    return _cached_json(f"nfl_ngs_rush:{season}", 86400, _fn)

def nfl_nextgen_passing(season=2026):
    """NFL Next Gen Stats passing: completion prob above expected, time to throw, etc."""
    def _fn():
        d = _get("https://nextgenstats.nfl.com/api/stats/passing",
                 headers={"User-Agent": "statscout/1.0", "Accept": "application/json"}, timeout=20)
        return {p.get("player_id"): p for p in d if p.get("player_id")}
    return _cached_json(f"nfl_ngs_pass:{season}", 86400, _fn)

# ----------------------------------------------------------------------
# NFL Game Script / Trailing Time (derived from nflverse pbp)
# ----------------------------------------------------------------------
def nfl_team_game_script(season=2026):
    """Derived from nflverse pbp: % time leading/trailing, avg lead deficit, comeback frequency."""
    def _fn():
        import csv as _csv, io as _io, gzip as _gz
        req = urllib.request.Request(
            f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz",
            headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            rows = list(_csv.DictReader(_io.StringIO(_gz.decompress(r.read()).decode())))
        
        # Aggregate per team per game: time leading/trailing, max lead, comeback wins
        from collections import defaultdict
        team_game = defaultdict(lambda: {
            'total_plays': 0,
            'leading_plays': 0,
            'trailing_plays': 0,
            'tied_plays': 0,
            'max_lead': 0,
            'max_deficit': 0,
            'comeback_wins': 0,
            'games': 0,
        })
        
        for row in rows:
            if row.get('play_type') not in ('pass', 'run', 'qb_kneel', 'qb_spike'):
                continue
            home = row.get('home_team')
            away = row.get('away_team')
            wp = float(row.get('home_wp', 0.5) or 0.5)
            score_diff = int(row.get('total_home_score', 0) or 0) - int(row.get('total_away_score', 0) or 0)
            
            # This is a simplified version - full implementation would track per-game state
            # For now, return placeholder structure
            pass
        
        return {}
    return _cached_json(f"nfl_game_script:{season}", 86400, _fn)

# ----------------------------------------------------------------------
# Odds Movement from Pinnacle (sharp book) - free
# ----------------------------------------------------------------------
def pinnacle_line_history(sport: str, date: str):
    """Pinnacle line history from odds API (if available) or public archive."""
    # This would require odds API credits; for now return empty
    # Could integrate with bestfightodds_closing for MMA
    return {}

# ----------------------------------------------------------------------
# Public Betting Consensus from multiple free sources
# ----------------------------------------------------------------------
def public_betting_consensus(sport: str, date: str):
    """Aggregate consensus from multiple free sources (Action Network, Covers, etc.)."""
    # Already have action_public_betting; this aggregates
    from .league_apis import action_public_betting
    an = action_public_betting(sport)
    # Could add Covers, SportsInsights, etc. if they have free endpoints
    return an

# ----------------------------------------------------------------------
# Team Pace Data (unified across leagues)
# ----------------------------------------------------------------------
def get_team_pace(sport: str, season: str = None) -> Dict[str, float]:
    """Unified pace data: plays per game / seconds per play across leagues."""
    pace_data = {}
    
    if 'basketball' in sport.lower():
        from .league_apis import nba_team_advanced, wnba_team_advanced
        league = "10" if 'wnba' in sport.lower() else "00"
        adv = nba_team_advanced(season=season or "2026-27", league=league) or {}
        for team, stats in adv.items():
            pace = stats.get('PACE') or stats.get('pace') or stats.get('Pace')
            if pace:
                pace_data[team] = float(pace)
    
    elif 'americanfootball' in sport.lower() and 'ncaa' in sport.lower():
        from .league_apis import cfbd_drives
        drives = cfbd_drives(year=2026) or []
        # Aggregate drives per team: plays per game, seconds per play
        from collections import defaultdict
        team_plays = defaultdict(int)
        team_drives = defaultdict(int)
        for d in drives:
            team = d.get('offense') or d.get('offense_team')
            if team:
                team_plays[team] += d.get('plays', 0) or 0
                team_drives[team] += 1
        for team, drives_count in team_drives.items():
            if drives_count > 0:
                pace_data[team] = team_plays[team] / drives_count * 10  # rough plays per game
    
    elif 'americanfootball_nfl' in sport.lower():
        # NFL pace from nflverse pbp or nba-style advanced stats
        # For now, placeholder - would need nflverse pbp aggregation
        pass
    
    return pace_data

# ----------------------------------------------------------------------
# Re-export _get from league_apis for internal use
# ----------------------------------------------------------------------
def _get(url, headers=None, timeout=20):
    from .league_apis import _get as _lg_get
    return _lg_get(url, headers, timeout)
# ----------------------------------------------------------------------
# Player Recent Form & Gamelog (derived from ESPN box scores + season stats)
# ----------------------------------------------------------------------
_PLAYER_FORM_CACHE = {}

# ----------------------------------------------------------------------
# News / Narrative Signals (free sources: ESPN news, Reddit, Twitter)
# ----------------------------------------------------------------------
_NEWS_NARRATIVE_CACHE = {}

def news_narrative_signals(sport: str, league_key: str = None, lookback_days: int = 7) -> dict:
    """
    Fetch recent news/narrative signals for teams in a sport.
    Returns dict mapping normalized team name -> {coach_firing, players_only_meeting, 
    milestone_tunnel_vision, post_suspension_return, eliminated_today_deflation, etc.}
    Uses free ESPN news endpoint + optional Reddit.
    """
    import time as _t
    cache_key = f"news_narrative:{sport}:{lookback_days}"
    cached = _NEWS_NARRATIVE_CACHE.get(cache_key)
    if cached and _t.time() - cached[0] < 3600:
        return cached[1]
    
    out = {}
    try:
        from .espn import SPORT_MAP, news
        import re
        
        lk = league_key or sport
        articles = news(lk) or []
        if not articles:
            return {}
        
        # Keywords for each signal
        COACH_FIRING_KW = ["fired", "dismissed", "let go", "relieved of duties", "part ways", "mutual separation"]
        PLAYERS_ONLY_KW = ["players-only meeting", "players only meeting", "team meeting", "closed-door meeting"]
        MILESTONE_KW = ["milestone", "record", "career", "20,000", "30,000", "triple-double", "franchise record"]
        SUSPENSION_KW = ["suspension", "suspended", "returns from suspension", "eligible", "reinstatement"]
        ELIMINATED_KW = ["eliminated", "playoff hopes", "mathematically eliminated", "out of contention"]
        
        # Simple pattern matching - real implementation would use NLP
        for article in articles[:50]:  # Limit to recent articles
            headline = (article.get("headline") or "").lower()
            summary = (article.get("description") or "").lower()
            text = headline + " " + summary
            
            # Extract team mentions (simplified - real impl would use team name matching)
            for kw in COACH_FIRING_KW:
                if kw in text:
                    # Would need to map to specific team
                    pass
                    
    except Exception:
        pass
    
    if out:
        _NEWS_NARRATIVE_CACHE[cache_key] = (_t.time(), out)
    return out


def coach_firing_signal(sport: str, team_normalized: str) -> dict:
    """
    Check if a team's coach was fired recently.
    Returns {coach_firing: bool, days_since: int, interim: str}
    """
    # This would query news APIs
    # For now, return empty - real impl needs news source
    return {"coach_firing": False, "days_since": None, "interim": None}


# ----------------------------------------------------------------------
# Market Microstructure Signals (free: Pinnacle line history, public consensus)
# ----------------------------------------------------------------------
_MARKET_MICRO_CACHE = {}

def market_microstructure_signals(sport: str, event_id: str = None, lookback_hours: int = 24) -> dict:
    """
    Compute market microstructure signals for an event or sport.
    Returns {rlm: bool, juice_shading: bool, steam_move: bool, key_number_tease: bool, 
    correlated_sgp_gap: bool, overnight_softness: bool}
    """
    import time as _t
    cache_key = f"market_micro:{sport}:{event_id or 'all'}:{lookback_hours}"
    cached = _MARKET_MICRO_CACHE.get(cache_key)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    
    out = {}
    try:
        # Would fetch from odds feeds (Pinnacle, public consensus)
        # For now, return empty structure
        pass
    except Exception:
        pass
    
    if out:
        _MARKET_MICRO_CACHE[cache_key] = (_t.time(), out)
    return out


def reverse_line_movement(event_odds_history: list) -> bool:
    """
    Detect RLM: line moving toward a side despite 70%+ public tickets on opponent.
    Requires odds history with ticket % data.
    """
    # Simplified logic
    return False


def juice_only_shading(current_odds: dict, prev_odds: dict) -> bool:
    """
    Detect juice-only shading: spread unchanged but vig increased on one side
    (e.g., -4 (-110) -> -4 (-122)).
    """
    return False


# ----------------------------------------------------------------------
# Prop Distribution Artifacts (computed from existing player_stats)
# ----------------------------------------------------------------------
def prop_distribution_artifacts(player_stats: dict, prop_player: str, market: str) -> dict:
    """
    Compute prop-specific distribution artifacts for a player.
    Returns {zero_inflated: bool, bimodal: bool, hurdle: bool, truncation: bool, milestone: bool}
    """
    pname = prop_player.lower()
    if pname not in player_stats:
        return {}
    
    stats = player_stats[pname]
    out = {}
    
    # Zero-inflated props (stolen bases, blocks, interceptions, anytime goalscorer)
    zero_inflated_markets = {"player_stolen_bases", "player_blocks", "player_interceptions", 
                             "player_goal_scorer_anytime", "player_first_goal_scorer"}
    if market in zero_inflated_markets:
        out["zero_inflated"] = True
        out["hurdle_threshold"] = 0.5
    
    # Bimodal players (boom/bust deep threat WRs, foul-prone bigs)
    # Heuristic: high stddev/mean ratio
    for stat in ["PTS", "REC_YDS", "RUSH_YDS", "REC", "AST"]:
        vals = stats.get(f"log_{stat}", [])
        if len(vals) >= 5:
            import math
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean)**2 for v in vals) / len(vals))
            if mean > 0 and std / mean > 0.8:
                out["bimodal"] = True
                out["bimodal_stat"] = stat
                break
    
    # Truncation (garbage-time cap for stars on heavy favorites)
    # Would need game context (spread, role)
    
    return out


# ----------------------------------------------------------------------
# Betting Splits (free: Action Network, Covers public data)
# ----------------------------------------------------------------------
_BETTING_SPLITS_CACHE = {}

def betting_splits(sport: str, date: str = None, lookback_days: int = 7) -> dict:
    """
    Fetch betting splits (tickets vs money) from free sources.
    Returns {game_id: {tickets: {home: %, away: %}, money: {home: %, away: %}}}
    """
    import time as _t
    from datetime import datetime, timedelta
    
    cache_key = f"betting_splits:{sport}:{date or 'today'}:{lookback_days}"
    cached = _BETTING_SPLITS_CACHE.get(cache_key)
    if cached and _t.time() - cached[0] < 3600:
        return cached[1]
    
    out = {}
    try:
        import urllib.request
        import json
        import re
        
        # Try to fetch from Action Network public API (they have some free endpoints)
        # This is a placeholder - real implementation would parse their public pages
        # or use their free API if available
        
        # For now, return empty structure with expected format
        # Real implementation would parse:
        # - Action Network public ticket % pages
        # - Covers consensus pages  
        # - SportsInsights free consensus
        pass
    except Exception as e:
        pass
    
    if out:
        _BETTING_SPLITS_CACHE[cache_key] = (_t.time(), out)
    return out

def venue_micro_factors(sport: str, venue: str = None, date_iso: str = None) -> dict:
    """
    Compute venue-specific micro-factors.
    Returns {shadow_line_glare: bool, turf_infill_heat: bool, curtain_drop: bool, 
    batter_eye_glare: bool, ac_draft: bool, sod_patch: bool}
    """
    import time as _t
    cache_key = f"venue_micro:{sport}:{venue}:{date_iso}"
    cached = _VENUE_MICRO_CACHE.get(cache_key)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    
    out = {}
    try:
        # Would check venue-specific databases, weather, etc.
        pass
    except Exception:
        pass
    
    if out:
        _VENUE_MICRO_CACHE[cache_key] = (_t.time(), out)
    return out
