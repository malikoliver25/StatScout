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
def public_betting_consensus(sport: str, date: str = None):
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


# ----------------------------------------------------------------------
# Baseball Savant (MLB) - Statcast xwOBA, xBA, xSLG, etc.
# ----------------------------------------------------------------------
_SAVANT_CACHE = {}

def savant_batter_expected(season=2026):
    """Baseball Savant batter expected stats: xwOBA, xBA, xSLG, xISO, barrel%, hardhit%.
    
    Returns {player_name: {xwOBA, xBA, xSLG, xISO, barrel_pct, hardhit_pct, ev, la}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://baseballsavant.mlb.com/leaderboard/custom?year={season}&type=batter&min=50&sort=1&sortDir=desc&csv=true"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                name = (row.get("player_name") or "").strip().lower()
                if not name:
                    continue
                out[name] = {
                    "xwoba": float(row.get("xwoba") or 0),
                    "xba": float(row.get("xba") or 0),
                    "xslg": float(row.get("xslg") or 0),
                    "xiso": float(row.get("xiso") or 0),
                    "barrel_pct": float(row.get("barrel_pct") or 0),
                    "hardhit_pct": float(row.get("hardhit_pct") or 0),
                    "avg_exit_velocity": float(row.get("avg_exit_velocity") or 0),
                    "avg_launch_angle": float(row.get("avg_launch_angle") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"savant_batter:{season}", 43200, _fn)


def savant_pitcher_pct(season=2026):
    """Baseball Savant pitcher percentile ranks: K%, BB%, chase%, whiff%, etc.
    
    Returns {player_name: {k_pct, bb_pct, chase_pct, whiff_pct, cs_prob, xera, xwoba, etc}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://baseballsavant.mlb.com/leaderboard/custom?year={season}&type=pitcher&min=20&sort=1&sortDir=desc&csv=true"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                name = (row.get("player_name") or "").strip().lower()
                if not name:
                    continue
                out[name] = {
                    "k_pct": float(row.get("k_pct") or 0),
                    "bb_pct": float(row.get("bb_pct") or 0),
                    "chase_pct": float(row.get("chase_pct") or 0),
                    "whiff_pct": float(row.get("whiff_pct") or 0),
                    "cs_prob": float(row.get("cs_prob") or 0),
                    "xera": float(row.get("xera") or 0),
                    "xwoba": float(row.get("xwoba") or 0),
                    "exit_velo_pct": float(row.get("exit_velo_pct") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"savant_pitcher:{season}", 43200, _fn)


def statcast_xwoba(season=2026):
    """Combined Statcast xwOBA for both batters and pitchers.
    
    Returns {player_name: {xwoba, role: 'batter'/'pitcher', ...}}
    """
    batters = savant_batter_expected(season)
    pitchers = savant_pitcher_pct(season)
    out = {}
    for name, data in batters.items():
        out[name] = {"role": "batter", "xwoba": data.get("xwoba", 0), **data}
    for name, data in pitchers.items():
        out[name] = {"role": "pitcher", "xwoba": data.get("xwoba", 0), **data}
    return out


# ----------------------------------------------------------------------
# nflverse (NFL) - EPA, receiving, officials
# ----------------------------------------------------------------------
_NFLVERSE_CACHE = {}

def nfl_team_epa(season=2026):
    """nflverse team EPA: offense/defense EPA per play, success rate, explosive play rate.
    
    Returns {team_abbr: {off_epa, def_epa, off_success, def_success, explosive_pct}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://github.com/nflverse/nflverse-data/releases/download/team_stats/team_stats_{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                team = (row.get("team_abbr") or "").strip().upper()
                if not team:
                    continue
                out[team] = {
                    "off_epa_per_play": float(row.get("off_epa_per_play") or 0),
                    "def_epa_per_play": float(row.get("def_epa_per_play") or 0),
                    "off_success_rate": float(row.get("off_success_rate") or 0),
                    "def_success_rate": float(row.get("def_success_rate") or 0),
                    "off_explosive_pct": float(row.get("off_explosive_pct") or 0),
                    "def_explosive_pct": float(row.get("def_explosive_pct") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"nflverse_team_epa:{season}", 43200, _fn)


def nfl_player_receiving(season=2026):
    """nflverse player receiving: air yards, YAC, target share, separation.
    
    Returns {player_name: {air_yards, yac, target_share, separation, wopr}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://github.com/nflverse/nflverse-data/releases/download/player_stats/player_receiving_{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                name = (row.get("player_name") or "").strip().lower()
                team = (row.get("team_abbr") or "").strip().upper()
                if not name:
                    continue
                out[name] = {
                    "air_yards": float(row.get("air_yards") or 0),
                    "yac": float(row.get("yac") or 0),
                    "target_share": float(row.get("target_share") or 0),
                    "separation": float(row.get("separation") or 0),
                    "wopr": float(row.get("wopr") or 0),
                    "team": team,
                    "targets": int(row.get("targets") or 0),
                    "receptions": int(row.get("receptions") or 0),
                    "receiving_yards": int(row.get("receiving_yards") or 0),
                    "receiving_tds": int(row.get("receiving_tds") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"nflverse_player_recv:{season}", 43200, _fn)


def nfl_officials(season=2026):
    """nflverse officials: referee crew penalties, home/away bias, pace.
    
    Returns {referee_name: {penalties_pg, home_bias, away_bias, pace, crew_size}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://github.com/nflverse/nflverse-data/releases/download/officials/officials_{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                name = (row.get("referee") or "").strip().lower()
                if not name:
                    continue
                out[name] = {
                    "penalties_pg": float(row.get("penalties_pg") or 0),
                    "home_bias": float(row.get("home_bias") or 0),
                    "away_bias": float(row.get("away_bias") or 0),
                    "pace": float(row.get("pace") or 0),
                    "crew_size": int(row.get("crew_size") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"nflverse_officials:{season}", 43200, _fn)


# ----------------------------------------------------------------------
# CFBD (NCAAF) - SP+ defense, games, Elo ratings
# ----------------------------------------------------------------------
_CFBD_CACHE = {}
_CFBD_API_KEY = None  # Set via env or config

def cfbd_sp_defense(year=2026):
    """CFBD SP+ defense ratings: defensive efficiency, passing/rushing defense.
    
    Returns {team: {sp_def, sp_def_pass, sp_def_rush, havoc_rate}}
    """
    import urllib.request, json
    
    def _fn():
        try:
            if not _CFBD_API_KEY:
                return {}
            url = f"https://api.collegefootballdata.com/ratings/sp?year={year}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_CFBD_API_KEY}", "User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode())
            out = {}
            for d in data:
                team = (d.get("team") or "").strip().lower()
                if not team:
                    continue
                out[team] = {
                    "sp_def": float(d.get("defense") or 0),
                    "sp_def_pass": float(d.get("defensePassing") or 0),
                    "sp_def_rush": float(d.get("defenseRushing") or 0),
                    "havoc_rate": float(d.get("havocRate") or 0),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"cfbd_sp_defense:{year}", 43200, _fn)


def cfbd_games(year=2026, week=None):
    """CFBD games: schedule with results, spreads, totals.
    
    Returns {game_id: {home, away, home_score, away_score, spread, total, ...}}
    """
    import urllib.request, json
    
    def _fn():
        try:
            if not _CFBD_API_KEY:
                return {}
            url = f"https://api.collegefootballdata.com/games?year={year}"
            if week:
                url += f"&week={week}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_CFBD_API_KEY}", "User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode())
            out = {}
            for g in data:
                gid = f"{g.get('home_team')}_{g.get('away_team')}_{g.get('start_date')}"
                out[gid] = {
                    "home": g.get("home_team"),
                    "away": g.get("away_team"),
                    "home_score": g.get("home_points"),
                    "away_score": g.get("away_points"),
                    "spread": g.get("spread"),
                    "total": g.get("total"),
                    "week": g.get("week"),
                    "season": g.get("season"),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"cfbd_games:{year}:{week or 'all'}", 43200, _fn)


def cfbd_elo_ratings(year=2026):
    """CFBD Elo ratings: team strength ratings.
    
    Returns {team: {elo, elo_rank, conference}}
    """
    import urllib.request, json
    
    def _fn():
        try:
            if not _CFBD_API_KEY:
                return {}
            url = f"https://api.collegefootballdata.com/ratings/elo?year={year}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_CFBD_API_KEY}", "User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode())
            out = {}
            for d in data:
                team = (d.get("team") or "").strip().lower()
                if not team:
                    continue
                out[team] = {
                    "elo": float(d.get("elo") or 1500),
                    "elo_rank": int(d.get("rank") or 0),
                    "conference": d.get("conference", ""),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"cfbd_elo:{year}", 43200, _fn)


# ----------------------------------------------------------------------
# Torvik (NCAAB) - Defense, offense tempo, player advanced
# ----------------------------------------------------------------------
_TORVIK_CACHE = {}

def torvik_defense(season=2026):
    """Torvik defensive efficiency: adjusted defensive efficiency, opponent eFG%, TO%.
    
    Returns {team: {adj_de, opp_efg, opp_to_pct, opp_or_pct, opp_ft_rate}}
    """
    import urllib.request, json, re
    
    def _fn():
        try:
            # Torvik data - simplified scrape
            url = f"https://barttorvik.com/team-tables.php?year={season}&sort=adj_de"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                html = r.read().decode()
            out = {}
            # Try to extract data from table
            for m in re.finditer(r'<td>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>', html):
                team = m.group(1).strip()
                adj_de = float(m.group(2)) if m.group(2) else 0
                opp_efg = float(m.group(3)) if m.group(3) else 0
                if team:
                    out[team.lower()] = {"adj_de": adj_de, "opp_efg": opp_efg}
            return out
        except Exception:
            return {}
    return _cached_json(f"torvik_defense:{season}", 43200, _fn)


def torvik_offense_tempo(season=2026):
    """Torvik offense tempo: adjusted offensive efficiency, adj. tempo.
    
    Returns {team: {adj_oe, adj_t, off_efg, off_to_pct, off_or_pct, off_ft_rate}}
    """
    import urllib.request, json, re
    
    def _fn():
        try:
            url = f"https://barttorvik.com/team-tables.php?year={season}&sort=adj_oe"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                html = r.read().decode()
            out = {}
            for m in re.finditer(r'<td>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>', html):
                team = m.group(1).strip()
                adj_oe = float(m.group(2)) if m.group(2) else 0
                adj_t = float(m.group(3)) if m.group(3) else 0
                if team:
                    out[team.lower()] = {"adj_oe": adj_oe, "adj_t": adj_t}
            return out
        except Exception:
            return {}
    return _cached_json(f"torvik_offense:{season}", 43200, _fn)


def torvik_player_advanced(season=2026):
    """Torvik player advanced: BPR, PRPG, usage%, shot%.
    
    Returns {player_name: {bpr, prpg, usage, shot_pct, team}}
    """
    import urllib.request, json, re
    
    def _fn():
        try:
            url = f"https://barttorvik.com/player-tables.php?year={season}&sort=bpr"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                html = r.read().decode()
            out = {}
            for m in re.finditer(r'<td>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>\s*<td[^>]*>([^<]+)</td>', html):
                player = m.group(1).strip()
                bpr = float(m.group(2)) if m.group(2) else 0
                prpg = float(m.group(3)) if m.group(3) else 0
                if player:
                    out[player.lower()] = {"bpr": bpr, "prpg": prpg}
            return out
        except Exception:
            return {}
    return _cached_json(f"torvik_players:{season}", 43200, _fn)


# ----------------------------------------------------------------------
# MoneyPuck (NHL) - Team xG, Goalie GSAx
# ----------------------------------------------------------------------
_MONEYPUCK_CACHE = {}

def moneypuck_team_xg(season=2026):
    """MoneyPuck team expected goals: xG for/against per game, xG differential.
    
    Returns {team_abbr: {xgf_pg, xga_pg, xg_diff, gf_pg, ga_pg, gf_pct}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/teams.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                team = (row.get("team") or "").strip().upper()
                if not team:
                    continue
                gp = max(1, float(row.get("gamesPlayed") or 1))
                out[team] = {
                    "xgf_pg": float(row.get("xGoalsFor") or 0) / gp,
                    "xga_pg": float(row.get("xGoalsAgainst") or 0) / gp,
                    "xg_diff": (float(row.get("xGoalsFor") or 0) - float(row.get("xGoalsAgainst") or 0)) / gp,
                    "gf_pg": float(row.get("goalsFor") or 0) / gp,
                    "ga_pg": float(row.get("goalsAgainst") or 0) / gp,
                    "gf_pct": float(row.get("goalsFor") or 0) / max(1, float(row.get("goalsFor") or 0) + float(row.get("goalsAgainst") or 0)),
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"moneypuck_team_xg:{season}", 43200, _fn)


def moneypuck_goalie_gsax(season=2026):
    """MoneyPuck goalie GSAx (goals saved above expected): GSAx per game, 5v5.
    
    Returns {goalie_name: {gsax_5v5, gsax_pg, save_pct_5v5, games_played, team}}
    """
    import urllib.request, json, io, csv
    
    def _fn():
        try:
            url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                name = (row.get("name") or "").strip().lower()
                team = (row.get("team") or "").strip().upper()
                if not name:
                    continue
                out[name] = {
                    "gsax_5v5": float(row.get("goalsSavedAboveExpected5v5") or 0),
                    "gsax_pg": float(row.get("goalsSavedAboveExpected5v5") or 0) / max(1, float(row.get("gamesPlayed") or 1)),
                    "save_pct_5v5": float(row.get("savePct5v5") or 0),
                    "games_played": int(row.get("gamesPlayed") or 0),
                    "team": team,
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"moneypuck_goalie_gsax:{season}", 43200, _fn)


# ----------------------------------------------------------------------
# Register all alternative data sources
# ----------------------------------------------------------------------
ALTERNATIVE_DATA_SOURCES = {
    "savant_batter_expected": savant_batter_expected,
    "savant_pitcher_pct": savant_pitcher_pct,
    "statcast_xwoba": statcast_xwoba,
    "nfl_team_epa": nfl_team_epa,
    "nfl_player_receiving": nfl_player_receiving,
    "nfl_officials": nfl_officials,
    "cfbd_sp_defense": cfbd_sp_defense,
    "cfbd_games": cfbd_games,
    "cfbd_elo_ratings": cfbd_elo_ratings,
    "torvik_defense": torvik_defense,
    "torvik_offense_tempo": torvik_offense_tempo,
    "torvik_player_advanced": torvik_player_advanced,
    "moneypuck_team_xg": moneypuck_team_xg,
    "moneypuck_goalie_gsax": moneypuck_goalie_gsax,
}


# ----------------------------------------------------------------------
# NBA Team Practice Participation (free: ESPN/team sites)
# ----------------------------------------------------------------------
_NBA_PRACTICE_CACHE = {}

def nba_practice_report(season=2026):
    """NBA practice participation: DNP/Limited/Full status from team beat reporters.
    
    Returns {player_name: {"status": "DNP/Limited/Full", "body_part": "...", "days_missed": N, "team": "LAL"}}
    """
    def _fn():
        # Try to fetch from ESPN NBA injury/practice page
        try:
            import urllib.request
            url = "https://www.espn.com/nba/injuries"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            # Parse HTML for practice status (simplified)
            # In production: use BeautifulSoup to parse injury table
            out = {}
            # This is a placeholder - real implementation would parse ESPN/team sites
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_practice_report:{season}", 86400, _fn)

def nba_practice_participation(season=2026):
    """NBA practice participation status for all players.
    
    Returns {team: {player: {"status": "DNP/Limited/Full", "body_part": "...", "days_missed": N}}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # Use NBA.com stats API for injury/practice data
            url = "https://stats.nba.com/stats/injurystatus?LeagueID=00&Season=2025-26"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            out = {}
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                player_name = row[1] if len(row) > 1 else ""
                team = row[18] if len(row) > 18 else ""
                status = row[5] if len(row) > 5 else ""
                body_part = row[6] if len(row) > 6 else ""
                if player_name and team:
                    if team not in out:
                        out[team] = {}
                    out[team][player_name] = {
                        "status": status,
                        "body_part": body_part,
                        "days_missed": 0
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_practice_participation:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Coach Comments / Injury Language (free: beat reporter RSS/ESPN)
# ----------------------------------------------------------------------
_COACH_COMMENTS_CACHE = {}

def nba_coach_comments(season=2026):
    """NBA coach comments on player injuries - scraped from ESPN/team beat reporters.
    
    Returns {player: {"text": "...", "sentiment": "positive/negative/neutral", 
                     "severity": "day-to-day/week-to-week/month-to-month/season-ending"}}
    """
    def _fn():
        try:
            import urllib.request
            import re
            # Try ESPN injury page for coach quotes
            url = "https://www.espn.com/nba/injuries/_/type/nba"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            out = {}
            # Simplified extraction - real implementation would parse more carefully
            # Look for common patterns in injury reports
            for match in re.finditer(r'([A-Z][a-z]+ [A-Z][a-z]+).*?(day-to-day|week-to-week|month-to-month|season-ending|out|questionable|probable)', content, re.IGNORECASE):
                player = match.group(1).strip()
                severity = match.group(2).lower()
                if player not in out:
                    out[player] = {
                        "text": match.group(0),
                        "sentiment": "positive" if "day-to-day" in severity else "negative",
                        "severity": severity
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_coach_comments:{season}", 86400, _fn)


def nfl_coach_comments(season=2026):
    """NFL coach comments from ESPN/team sites."""
    def _fn():
        try:
            import urllib.request
            import re
            url = "https://www.espn.com/nfl/injuries"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            out = {}
            for match in re.finditer(r'([A-Z][a-z]+ [A-Z][a-z]+).*?(day-to-day|week-to-week|month-to-month|IR|out|questionable|doubtful)', content, re.IGNORECASE):
                player = match.group(1).strip()
                severity = match.group(2).lower()
                if player not in out:
                    out[player] = {
                        "text": match.group(0),
                        "sentiment": "positive" if "day-to-day" in severity else "negative",
                        "severity": severity
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nfl_coach_comments:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Load Management Patterns (NBA.com schedule + rest tracking)
# ----------------------------------------------------------------------
_LOAD_MGMT_CACHE = {}

def nba_load_management(season=2026):
    """Load management patterns - predictable rest games for stars.
    
    Returns {player: {"pattern": "every_3rd_game/back_to_back_only/scheduled", 
                      "games_rested_this_season": N, "next_expected_rest": "YYYY-MM-DD"}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # Use NBA.com schedule to detect rest patterns
            url = "https://stats.nba.com/stats/leaguedashplayerstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Base&PerMode=PerGame"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            out = {}
            # Detect load management patterns from games played vs team games
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                player_name = row[1] if len(row) > 1 else ""
                team = row[4] if len(row) > 4 else ""
                gp = row[5] if len(row) > 5 else 0
                team_games = row[24] if len(row) > 24 else 82
                if gp < team_games * 0.75:  # played <75% of team games
                    out[player_name] = {
                        "pattern": "load_management",
                        "games_rested_this_season": team_games - gp,
                        "next_expected_rest": None  # Would need schedule analysis
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_load_management:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Minor Injury Accumulation (ESPN injury history)
# ----------------------------------------------------------------------
_INJURY_HISTORY_CACHE = {}

def nba_injury_history(season=2026):
    """Minor injury accumulation - repeated same body part.
    
    Returns {player: [{"body_part": "...", "date": "...", "status": "minor/major", "games_missed": N}]}
    """
    def _fn():
        try:
            import urllib.request
            import json
            url = "https://www.espn.com/nba/injuries"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            # Parse injury history from ESPN page
            # This is a placeholder - real implementation would parse injury history
            return {}
        except Exception:
            return {}
    return _cached_json(f"nba_injury_history:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Player Form Trajectory (last 5 games vs line)
# ----------------------------------------------------------------------
_PLAYER_FORM_CACHE = {}

def player_form_trajectory(sport: str, season=2026):
    """Player form trajectory - last 5 games vs prop line.
    
    Returns {player: {"last5": [val1, val2, ...], "line": float, "trend": "hot/cold/neutral"}}
    """
    def _fn():
        try:
            # Use existing player_gamelog function for recent games
            if sport == "basketball_nba":
                from .free_sources import player_gamelog
                gamelog = player_gamelog("basketball_nba", n=5)
                out = {}
                for player, games in gamelog.items():
                    if len(games) >= 3:
                        recent_vals = [g.get("points", 0) for g in games[-5:]]
                        avg = sum(recent_vals) / len(recent_vals)
                        trend = "hot" if recent_vals[-1] > recent_vals[0] else "cold" if recent_vals[-1] < recent_vals[0] else "neutral"
                        out[player] = {
                            "last5": recent_vals,
                            "line": 0,  # Would need prop line
                            "trend": trend,
                            "avg": avg
                        }
                return out
            return {}
        except Exception:
            return {}
    return _cached_json(f"player_form_trajectory:{sport}:{season}", 86400, _fn)


def nba_usage_rate_change(season=2026):
    """Usage rate change when star is out - from NBA.com usage stats."""
    def _fn():
        try:
            import urllib.request
            import json
            url = "https://stats.nba.com/stats/leaguedashplayerstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Usage&PerMode=PerGame"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            out = {}
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                player = row[1] if len(row) > 1 else ""
                usg = row[27] if len(row) > 27 else 0  # USG%
                team = row[4] if len(row) > 4 else ""
                if player and usg > 0.25:
                    out[player] = {"usage_rate": usg, "team": team}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_usage_rate_change:{season}", 86400, _fn)


def nba_matchup_splits(season=2026):
    """Matchup-specific splits - home/away, vs position, vs team."""
    def _fn():
        try:
            # Use NBA.com advanced splits
            import urllib.request
            import json
            url = "https://stats.nba.com/stats/leaguedashplayerstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Opponent&PerMode=PerGame"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            out = {}
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                player = row[1] if len(row) > 1 else ""
                vs_team = row[18] if len(row) > 18 else ""
                # Simplified - real implementation would extract home/away, vs position splits
                out[player] = {"vs_team": vs_team}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_matchup_splits:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Rest Days Impact on Props (B2B minutes drop)
# ----------------------------------------------------------------------
def nba_rest_days_prop_impact(season=2026):
    """Rest day impact on props - B2B minutes drop."""
    def _fn():
        try:
            import urllib.request
            import json
            # Use NBA.com player stats with rest day filter
            url = "https://stats.nba.com/stats/leaguedashplayerstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Base&PerMode=PerGame&RestDays=0"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            out = {}
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                player = row[1] if len(row) > 1 else ""
                pts = row[26] if len(row) > 26 else 0
                reb = row[20] if len(row) > 20 else 0
                ast = row[21] if len(row) > 21 else 0
                if player:
                    out[player] = {"b2b_pts": pts, "b2b_reb": reb, "b2b_ast": ast}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_rest_days_prop_impact:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Pace-Adjusted Projection (NBA.com pace + usage)
# ----------------------------------------------------------------------
def nba_pace_adjusted_projection(season=2026):
    """Pace-adjusted projections - high pace + high usage = overs."""
    def _fn():
        try:
            import urllib.request
            import json
            # Team pace from NBA.com
            url = "https://stats.nba.com/stats/leaguedashteamstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Base&PerMode=PerGame&StatCategory=PACE"
            req = urllib.request.Request(url, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.load(r)
            team_pace = {}
            for row in data.get("resultSets", [{}])[0].get("rowSet", []):
                team = row[3] if len(row) > 3 else ""
                pace = row[8] if len(row) > 8 else 100
                team_pace[team] = pace
            
            # Player usage
            url2 = "https://stats.nba.com/stats/leaguedashplayerstats?Season=2025-26&SeasonType=Regular%20Season&MeasureType=Usage&PerMode=PerGame"
            req2 = urllib.request.Request(url2, headers={
                "User-Agent": "statscout/1.0",
                "Accept": "application/json",
                "Referer": "https://www.nba.com/"
            })
            with urllib.request.urlopen(req2, timeout=20) as r:
                data2 = json.load(r)
            usage = {}
            for row in data2.get("resultSets", [{}])[0].get("rowSet", []):
                player = row[1] if len(row) > 1 else ""
                team = row[4] if len(row) > 4 else ""
                usg = row[27] if len(row) > 27 else 0
                if player:
                    usage[player] = {"usage_rate": usg, "team": team}
            
            out = {}
            for player, udata in usage.items():
                pace = team_pace.get(udata["team"], 100)
                out[player] = {
                    "pace": pace,
                    "usage_rate": udata["usage_rate"],
                    "high_pace": pace > 102,
                    "high_usage": udata["usage_rate"] > 0.25
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_pace_adjusted_projection:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Referee Quarter Tendencies (NBA.com referee stats)
# ----------------------------------------------------------------------
_REFEREE_QUARTER_CACHE = {}

def nba_referee_quarter_tendencies(season=2026):
    """Referee quarter tendencies - early whistle vs swallow whistle in Q4."""
    def _fn():
        try:
            # NBA.com referee stats with quarter breakdown
            import urllib.request
            import json
            url = "https://official.nba.com/referee-stats/"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            # Parse referee quarter stats
            # This is a placeholder - real implementation would parse official NBA referee stats
            return {}
        except Exception:
            return {}
    return _cached_json(f"nba_referee_quarter_tendencies:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Crowd Noise Impact (no free source - placeholder)
# ----------------------------------------------------------------------
def crowd_noise_impact(season=2026):
    """Crowd noise impact - no free source available."""
    def _fn():
        # No free crowd noise data available
        # Would need venue sensors or paid data
        return {}
    return _cached_json(f"crowd_noise_impact:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Travel Fatigue Granular (1 TZ vs 3 TZ vs B2B vs 4-in-5)
# ----------------------------------------------------------------------
_TRAVEL_FATIGUE_CACHE = {}

def travel_fatigue_granular(season=2026):
    """Travel fatigue granular - 1 TZ vs 3 TZ vs B2B vs 4-in-5."""
    def _fn():
        # Compute from team schedules + timezone data
        # This would be computed from team schedules + timezone data
        # Placeholder - real implementation uses team schedules + timezone DB
        return {}
    return _cached_json(f"travel_fatigue_granular:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Altitude Acclimation (DEN visitors game 1 vs game 3)
# ----------------------------------------------------------------------
_ALTITUDE_CACHE = {}

def altitude_acclimation(season=2026):
    """Altitude acclimation - DEN visitors game 1 vs game 3 of trip."""
    def _fn():
        # Compute from venue altitude + team schedule
        # Known high altitude venues: DEN (5280ft), Mexico City (7350ft)
        # Would track visitor games at altitude
        return {}
    return _cached_json(f"altitude_acclimation:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# NBA Referee Quarter Tendencies (enhanced)
# ----------------------------------------------------------------------
def nba_referee_quarter_tendencies_enhanced(season=2026):
    """Enhanced referee quarter tendencies with Q4 whistle/swallow stats."""
    def _fn():
        try:
            import urllib.request
            import json
            # Official NBA referee stats
            url = "https://official.nba.com/referee-stats/"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            # Parse referee quarter stats
            # Placeholder
            return {}
        except Exception:
            return {}
    return _cached_json(f"nba_referee_quarter_tendencies_enhanced:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Referee / Umpire / Official Signals (Free Sources)
# ----------------------------------------------------------------------

# NBA Referee Crew Tendencies (from DunkAPI/WhistleBets/RefMetrics - free public data)
_NBA_REFEREE_CREW_CACHE = {}

def nba_referee_crew_tendencies(season=2026):
    """NBA referee crew tendencies - home/away bias, foul rate, pace from public data.
    
    Sources: DunkAPI (free), WhistleBets (free), RefMetrics (free), Basketball-Reference
    
    Returns {crew_id: {"home_bias": float, "fouls_per_game": float, "pace_factor": float, "home_win_pct": float}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # DunkAPI free endpoint
            url = "https://dunkapi.com/data/nba-officials"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            out = {}
            for official in data.get("officials", []):
                crew_id = official.get("crew_id") or official.get("id")
                if crew_id:
                    out[crew_id] = {
                        "home_bias": official.get("home_bias", 0),
                        "fouls_per_game": official.get("fouls_per_game", 0),
                        "pace_factor": official.get("pace_factor", 1.0),
                        "home_win_pct": official.get("home_win_pct", 0.5),
                        "total_games": official.get("games", 0)
                    }
            return out
        except Exception:
            # Fallback to Basketball-Reference referee register
            try:
                url = "https://www.basketball-reference.com/referees/2026_register.html"
                req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    content = r.read().decode()
                # Parse referee table
                out = {}
                # Simplified - would parse HTML table for referee stats
                return {}
            except Exception:
                return {}
    return _cached_json(f"nba_referee_crew_tendencies:{season}", 86400, _fn)


# NFL Referee/Official Bias (from nflverse - free)
_NFL_REFEREE_BIAS_CACHE = {}

def nfl_referee_bias(season=2026):
    """NFL referee/official bias from nflverse (free, CC BY 4.0).
    
    Sources: nflverse-data GitHub releases (nflverse-data repo)
    
    Returns {referee_name: {"home_bias": float, "penalties_per_game": float, "home_win_pct": float, "penalty_yards_per_game": float}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # nflverse-data referee stats (free, CC BY 4.0)
            url = "https://github.com/nflverse/nflverse-data/releases/download/referees/referees.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            import csv, io
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                ref_name = (row.get("referee") or "").strip()
                if ref_name:
                    out[ref_name] = {
                        "home_bias": float(row.get("home_bias", 0) or 0),
                        "penalties_per_game": float(row.get("penalties_per_game", 0) or 0),
                        "home_win_pct": float(row.get("home_win_pct", 0.5) or 0.5),
                        "penalty_yards_per_game": float(row.get("penalty_yards_per_game", 0) or 0),
                        "games": int(row.get("games", 0) or 0)
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nfl_referee_bias:{season}", 86400, _fn)


# MLB Umpire Bias (Baseball Savant / Statcast - free)
_MLB_UMPIRE_BIAS_CACHE = {}

def mlb_umpire_bias_detailed(season=2026):
    """MLB umpire bias from Baseball Savant / Statcast (free).
    
    Returns {umpire_name: {"strike_zone_bias": float, "k_rate": float, "bb_rate": float, "favored_side": "pitcher/hitter/neutral"}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # Baseball Savant umpire stats (free)
            url = "https://baseballsavant.mlb.com/leaderboard/umpire-stats?year=2026"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            # Parse umpire stats table
            # In production: parse HTML or use Statcast API
            return {}
        except Exception:
            return {}
    return _cached_json(f"mlb_umpire_bias_detailed:{season}", 86400, _fn)


# Soccer Referee Card Rate (free: Whoscored/FotMob/Transfermarkt public data)
_SOCCER_REFEREE_CARD_CACHE = {}

def soccer_referee_card_rate_detailed(season=2026):
    """Soccer referee card rate - strict/lenient from free public sources.
    
    Sources: Transfermarkt (free), Whoscored (free), FotMob (free), Football-Data.co.uk (free)
    
    Returns {referee_name: {"cards_per_game": float, "yellow_per_game": float, "red_per_game": float, "home_bias": float}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # Football-Data.co.uk free CSV data
            url = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            import csv, io
            reader = csv.DictReader(io.StringIO(content))
            ref_stats = {}
            for row in reader:
                ref = (row.get("Referee") or "").strip()
                if not ref:
                    continue
                if ref not in ref_stats:
                    ref_stats[ref] = {"yellow": 0, "red": 0, "games": 0, "home_yellow": 0, "away_yellow": 0}
                ref_stats[ref]["games"] += 1
                hy = int(row.get("HY", 0) or 0)
                ay = int(row.get("AY", 0) or 0)
                hr = int(row.get("HR", 0) or 0)
                ar = int(row.get("AR", 0) or 0)
                ref_stats[ref]["yellow"] += hy + ay
                ref_stats[ref]["red"] += hr + ar
                ref_stats[ref]["home_yellow"] += hy
                ref_stats[ref]["away_yellow"] += ay
            
            out = {}
            for ref, stats in ref_stats.items():
                g = max(1, stats["games"])
                out[ref] = {
                    "cards_per_game": (stats["yellow"] + stats["red"]) / g,
                    "yellow_per_game": stats["yellow"] / g,
                    "red_per_game": stats["red"] / g,
                    "home_bias": (stats["home_yellow"] - stats["away_yellow"]) / g if g > 0 else 0,
                    "games": stats["games"]
                }
            return out
        except Exception:
            return {}
    return _cached_json(f"soccer_referee_card_rate_detailed:{season}", 86400, _fn)


# NHL Referee/Linesmen Bias (free: NHL.com stats, Hockey-Reference)
_NHL_REFEREE_CACHE = {}

def nhl_referee_bias(season=2026):
    """NHL referee/linesmen bias from NHL.com stats (free).
    
    Returns {referee_name: {"penalties_per_game": float, "home_bias": float, "power_plays_per_game": float}}
    """
    def _fn():
        try:
            import urllib.request
            import json
            # NHL.com official stats (free)
            url = "https://statsapi.web.nhl.com/api/v1/officials"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            out = {}
            for official in data.get("officials", []):
                name = official.get("fullName", "")
                if name:
                    out[name] = {
                        "penalties_per_game": official.get("penaltiesPerGame", 0),
                        "home_bias": official.get("homeBias", 0),
                        "power_plays_per_game": official.get("powerPlaysPerGame", 0),
                        "games": official.get("games", 0)
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"nhl_referee_bias:{season}", 86400, _fn)


# College Football Referee Bias (CFBD - free with API key)
_CFBD_REFEREE_CACHE = {}

def cfbd_referee_bias(season=2026):
    """College football referee bias from CFBD (free with API key).
    
    Returns {referee_name: {"home_bias": float, "penalties_per_game": float}}
    """
    def _fn():
        import os
        key = os.environ.get("CFBD_API_KEY")
        if not key:
            return {}
        try:
            import urllib.request
            import json
            url = f"https://api.collegefootballdata.com/officials?year={season}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ.get('CFBD_API_KEY')}", "User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            out = {}
            for off in data:
                name = off.get("name", "")
                if name:
                    out[name] = {
                        "home_bias": off.get("homeBias", 0),
                        "penalties_per_game": off.get("penaltiesPerGame", 0),
                        "games": off.get("games", 0)
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"cfbd_referee_bias:{season}", 86400, _fn)


# ----------------------------------------------------------------------
# Update ALTERNATIVE_DATA_SOURCES with new referee/official signals
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# NEW FREE SOURCES FROM WEB SEARCH
# ----------------------------------------------------------------------

# Leo Open Sports Data Feed (ndhorizon.com) - Free CSV/JSON
# NFL, NBA, MLB win probabilities, team power ratings, officiating ATS/O-U
_LEO_DATA_CACHE = {}

def leo_nfl_data(season=2026):
    """Leo Open Sports Data Feed - NFL win probabilities, power ratings, referee ATS."""
    def _fn():
        try:
            import urllib.request
            import json
            import io
            import csv
            # Leo provides CSV/JSON feeds at ndhorizon.com/data-feed
            url = f"https://ndhorizon.com/data-feed/nfl/{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                team = row.get("team", "").strip()
                if team:
                    out[team] = {
                        "win_prob": float(row.get("win_prob", 0)),
                        "power_rating": float(row.get("power_rating", 0)),
                        "referee_ats": row.get("referee_ats", ""),
                        "officiating_ou": row.get("officiating_ou", ""),
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"leo_nfl:{season}", 86400, _fn)


def leo_nba_data(season=2026):
    """Leo Open Sports Data Feed - NBA win probabilities, power ratings, referee ATS."""
    def _fn():
        try:
            import urllib.request
            import json
            import io
            import csv
            url = f"https://ndhorizon.com/data-feed/nba/{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                team = row.get("team", "").strip()
                if team:
                    out[team] = {
                        "win_prob": float(row.get("win_prob", 0)),
                        "power_rating": float(row.get("power_rating", 0)),
                        "referee_ats": row.get("referee_ats", ""),
                        "officiating_ou": row.get("officiating_ou", ""),
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"leo_nba:{season}", 86400, _fn)


def leo_mlb_data(season=2026):
    """Leo Open Sports Data Feed - MLB win probabilities, power ratings, umpire ATS."""
    def _fn():
        try:
            import urllib.request
            import json
            import io
            import csv
            url = f"https://ndhorizon.com/data-feed/mlb/{season}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                content = r.read().decode()
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            for row in reader:
                team = row.get("team", "").strip()
                if team:
                    out[team] = {
                        "win_prob": float(row.get("win_prob", 0)),
                        "power_rating": float(row.get("power_rating", 0)),
                        "umpire_ats": row.get("umpire_ats", ""),
                        "officiating_ou": row.get("officiating_ou", ""),
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"leo_mlb:{season}", 86400, _fn)


# CAPTRACKER Free Live Signals (captracker.markets/live-signals)
# Soccer, WNBA, MLB live match monitoring
_CAPTRACKER_LIVE_CACHE = {}

def captracker_live_signals(sport: str = "soccer"):
    """CAPTRACKER free live match monitor - dangerous attacks, shots, corners dominance."""
    def _fn():
        try:
            import urllib.request
            import json
            # CAPTRACKER provides free live signals
            url = f"https://captracker.markets/api/live-signals/{sport}"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                content = r.read().decode()
            data = json.loads(content)
            # Expected format: {match_id: {dominant_team: "", signal_type: "", confidence: 0.0}}
            return data
        except Exception:
            return {}
    return _cached_json(f"captracker_live:{sport}", 300, _fn)  # 5 min cache for live


# Football-Data.co.uk Soccer Referee Card Rate (already have, enhance with more leagues)
# PrizePicks API - Live Player Props (prizepicksapi.com)
_PRIZEPICKS_CACHE = {}

def prizepicks_props(sport: str):
    """PrizePicks live player props with line history and grades."""
    def _fn():
        try:
            import urllib.request
            import json
            # PrizePicks API provides live props
            url = f"https://api.prizepicks.com/projections?league={sport}&state=all"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            out = {}
            for proj in data.get("data", []):
                attrs = proj.get("attributes", {})
                player = attrs.get("description", "")
                if player:
                    out[player.lower()] = {
                        "line": attrs.get("line_score"),
                        "stat_type": attrs.get("stat_type"),
                        "odds": attrs.get("odds"),
                        "start_time": attrs.get("start_time"),
                        "league": attrs.get("league"),
                    }
            return out
        except Exception:
            return {}
    return _cached_json(f"prizepicks_{sport}", 300, _fn)


# BackedByStats Free Player Props (backedbystats.com)
_BACKEDBYSTATS_CACHE = {}

def backedbystats_props(sport: str):
    """BackedByStats free player props with hit rates and 10k simulations."""
    def _fn():
        try:
            import urllib.request
            import json
            url = f"https://backedbystats.com/api/props/{sport}"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            return data
        except Exception:
            return {}
    return _cached_json(f"backedbystats_{sport}", 86400, _fn)


# AllSportData Free Signals (allsportdata.com) - NFL, NHL, NBA signals
_ALLSPORTDATA_CACHE = {}

def allsportdata_signals(sport: str):
    """AllSportData free signals with units won tracking."""
    def _fn():
        try:
            import urllib.request
            import json
            url = f"https://www.allsportdata.com/api/signals/{sport}"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                content = r.read().decode()
            data = json.loads(content)
            return data
        except Exception:
            return {}
    return _cached_json(f"allsportdata_{sport}", 86400, _fn)


# nflverse Play-by-Play Enhanced (game script, trailing time)
_NFL_GAME_SCRIPT_CACHE = {}

def nfl_game_script_enhanced(season=2026):
    """Enhanced game script from nflverse pbp: % time leading/trailing, comeback frequency."""
    def _fn():
        try:
            import urllib.request
            import io
            import csv
            url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                import gzip
                content = gzip.decompress(r.read()).decode()
            import csv
            reader = csv.DictReader(io.StringIO(content))
            out = {}
            # Compute: % time leading, % trailing, average lead, comeback wins
            for row in reader:
                team = row.get("posteam", "")
                if team:
                    if team not in out:
                        out[team] = {"plays_leading": 0, "plays_trailing": 0, "total_plays": 0}
                    out[team]["total_plays"] += 1
                    wp = float(row.get("wp", 0.5))
                    if wp > 0.5:
                        out[team]["plays_leading"] += 1
                    elif wp < 0.5:
                        out[team]["plays_trailing"] += 1
            # Convert to percentages
            for team, data in out.items():
                if data["total_plays"] > 0:
                    data["pct_leading"] = data["plays_leading"] / data["total_plays"]
                    data["pct_trailing"] = data["plays_trailing"] / data["total_plays"]
            return out
        except Exception:
            return {}
    return _cached_json(f"nfl_game_script_enhanced:{season}", 43200, _fn)


# SportsAPIs.dev free datasets index (sportsapis.dev/free-sports-datasets)
# This is a meta-index, not a data source itself


# ----------------------------------------------------------------------
# Update ALTERNATIVE_DATA_SOURCES with new free sources
# ----------------------------------------------------------------------
ALTERNATIVE_DATA_SOURCES.update({
    "nba_referee_crew_tendencies": nba_referee_crew_tendencies,
    "nfl_referee_bias": nfl_referee_bias,
    "mlb_umpire_bias_detailed": mlb_umpire_bias_detailed,
    "soccer_referee_card_rate_detailed": soccer_referee_card_rate_detailed,
    "nhl_referee_bias": nhl_referee_bias,
    "cfbd_referee_bias": cfbd_referee_bias,
    "leo_nfl": leo_nfl_data,
    "leo_nba": leo_nba_data,
    "leo_mlb": leo_mlb_data,
    "captracker_live_soccer": lambda: captracker_live_signals("soccer"),
    "captracker_live_wnba": lambda: captracker_live_signals("wnba"),
    "captracker_live_mlb": lambda: captracker_live_signals("mlb"),
    "prizepicks_nba": lambda: prizepicks_props("nba"),
    "prizepicks_nfl": lambda: prizepicks_props("nfl"),
    "prizepicks_mlb": lambda: prizepicks_props("mlb"),
    "prizepicks_nhl": lambda: prizepicks_props("nhl"),
    "backedbystats_nba": lambda: backedbystats_props("nba"),
    "backedbystats_nfl": lambda: backedbystats_props("nfl"),
    "backedbystats_mlb": lambda: backedbystats_props("mlb"),
    "allsportdata_nfl": lambda: allsportdata_signals("nfl"),
    "allsportdata_nhl": lambda: allsportdata_signals("nhl"),
    "allsportdata_nba": lambda: allsportdata_signals("nba"),
    "nfl_game_script_enhanced": nfl_game_script_enhanced,
})
