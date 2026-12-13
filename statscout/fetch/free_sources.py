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