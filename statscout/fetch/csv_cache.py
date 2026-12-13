"""
Local CSV caching for nflverse data to avoid GitHub download hangs.
Downloads CSVs once, stores locally, reads from disk for subsequent runs.
"""
import os
import csv
import gzip
import io
import urllib.request
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

from .. import db as _dbmod

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
CSV_CACHE_DIR = Path(os.environ.get("STATSCOUT_CSV_CACHE", "/tmp/statscout_csv_cache"))
CSV_CACHE_DIR.mkdir(parents=True, exist_ok=True)

NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"

CSV_SOURCES = {
    "depth_charts": {
        "url": f"{NFLVERSE_BASE}/depth_charts/depth_charts_{{season}}.csv",
        "compressed": False,
        "key_col": "team",
        "season_param": True,
    },
    "injuries": {
        "url": f"{NFLVERSE_BASE}/injuries/injuries_{{season}}.csv",
        "compressed": False,
        "key_col": "team",
        "season_param": True,
    },
    "schedules": {
        "url": f"{NFLVERSE_BASE}/schedules/schedules_{{season}}.csv.gz",
        "compressed": True,
        "key_col": "game_id",
        "season_param": True,
    },
    "pbp": {
        "url": f"{NFLVERSE_BASE}/pbp/play_by_play_{{season}}.csv.gz",
        "compressed": True,
        "key_col": "game_id",
        "season_param": True,
    },
    "snap_counts": {
        "url": f"{NFLVERSE_BASE}/snap_counts/snap_counts_{{season}}.csv.gz",
        "compressed": True,
        "key_col": "player_id",
        "season_param": True,
    },
}

# ----------------------------------------------------------------------
# Cache Management
# ----------------------------------------------------------------------
def get_cache_path(name: str, season: int) -> Path:
    """Get local cache file path for a CSV source."""
    return CSV_CACHE_DIR / f"{name}_{season}.csv"

def is_cache_fresh(name: str, season: int, max_age_days: int = 7) -> bool:
    """Check if cached CSV is fresh enough."""
    path = get_cache_path(name, season)
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - mtime) < timedelta(days=max_age_days)

def download_csv(name: str, season: int, force: bool = False) -> bool:
    """Download and cache a nflverse CSV."""
    if name not in CSV_SOURCES:
        raise ValueError(f"Unknown CSV source: {name}")
    
    if not force and is_cache_fresh(name, season):
        return True
    
    config = CSV_SOURCES[name]
    url = config["url"].format(season=season)
    dest = get_cache_path(name, season)
    temp_dest = dest.with_suffix(".tmp")
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            if config["compressed"]:
                # Download and decompress
                import gzip
                with gzip.GzipFile(fileobj=resp) as gz:
                    content = gz.read()
                with open(temp_dest, "wb") as f:
                    f.write(content)
            else:
                # Direct download
                with open(temp_dest, "wb") as f:
                    shutil.copyfileobj(resp, f)
        
        # Atomic move
        temp_dest.replace(dest)
        return True
    except Exception as e:
        if temp_dest.exists():
            temp_dest.unlink()
        print(f"Failed to download {name} for {season}: {e}")
        return False

def load_csv(name: str, season: int) -> List[Dict[str, str]]:
    """Load CSV from cache, downloading if needed."""
    if not download_csv(name, season):
        return []
    
    path = get_cache_path(name, season)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception as e:
        print(f"Failed to load cached {name} for {season}: {e}")
        return []

def get_cached_rows(name: str, season: int, filter_fn=None) -> List[Dict[str, str]]:
    """Get filtered rows from cached CSV."""
    rows = load_csv(name, season)
    if filter_fn:
        return [r for r in rows if filter_fn(r)]
    return rows

# ----------------------------------------------------------------------
# Convenience Functions for Common Queries
# ----------------------------------------------------------------------
def get_depth_chart(season: int = 2026) -> Dict[str, Dict[str, str]]:
    """Get QB depth chart: {team: {starter, backup}}."""
    rows = get_cached_rows("depth_charts", season, 
                          lambda r: r.get("position", "").upper() == "QB")
    out = {}
    for r in rows:
        team = r.get("team") or r.get("club_code") or ""
        if not team:
            continue
        depth = int(r.get("depth", 9) or 9)
        name = r.get("full_name") or r.get("player_name") or ""
        if team not in out:
            out[team] = {"starter": "", "backup": ""}
        if depth == 1 and not out[team]["starter"]:
            out[team]["starter"] = name
        elif depth == 2 and not out[team]["backup"]:
            out[team]["backup"] = name
    return out

def get_injuries(season: int = 2026) -> List[Dict[str, str]]:
    """Get all injuries as list of rows."""
    return load_csv("injuries", season)

def get_team_injuries(team: str, season: int = 2026) -> List[Dict[str, str]]:
    """Get injuries for a specific team."""
    team_key = team.upper()
    return get_cached_rows("injuries", season,
                          lambda r: str(r.get("team", "")).upper() == team_key)

def get_schedule(season: int = 2026) -> List[Dict[str, str]]:
    """Get full schedule."""
    return load_csv("schedules", season)

def get_game_weather(game_id: str, season: int = 2026) -> Optional[Dict[str, str]]:
    """Get weather for a specific game."""
    rows = get_cached_rows("schedules", season,
                          lambda r: r.get("game_id") == game_id)
    if rows:
        r = rows[0]
        return {
            "temp": r.get("temp"),
            "wind": r.get("wind"),
            "roof": r.get("roof"),
        }
    return None

def get_team_pbp_stats(season: int = 2026) -> Dict[str, Any]:
    """Aggregate per-team stats from PBP (EPA, pace, success rate)."""
    rows = load_csv("pbp", season)
    if not rows:
        return {}
    
    from collections import defaultdict
    team_stats = defaultdict(lambda: {
        "plays": 0,
        "epa_total": 0.0,
        "success_plays": 0,
        "pass_plays": 0,
        "rush_plays": 0,
    })
    
    for r in rows:
        if r.get("play_type") not in ("pass", "run", "qb_kneel", "qb_spike"):
            continue
        
        posteam = r.get("posteam")
        if not posteam:
            continue
        
        epa = float(r.get("epa", 0) or 0)
        success = int(r.get("success", 0) or 0)
        play_type = r.get("play_type", "")
        
        stats = team_stats[posteam]
        stats["plays"] += 1
        stats["epa_total"] += epa
        stats["success_plays"] += success
        if play_type == "pass":
            stats["pass_plays"] += 1
        elif play_type == "run":
            stats["rush_plays"] += 1
    
    # Compute derived metrics
    result = {}
    for team, stats in team_stats.items():
        if stats["plays"] > 0:
            result[team] = {
                "plays_per_game": stats["plays"] / 17,  # approximate
                "epa_per_play": stats["epa_total"] / stats["plays"],
                "success_rate": stats["success_plays"] / stats["plays"],
                "pass_rate": stats["pass_plays"] / stats["plays"],
                "rush_rate": stats["rush_plays"] / stats["plays"],
            }
    return result

# ----------------------------------------------------------------------
# Warm cache on import (optional, controlled by env var)
# ----------------------------------------------------------------------
if os.environ.get("STATSCOUT_WARM_CSV_CACHE") == "1":
    import threading
    def _warm():
        for name in ["depth_charts", "injuries", "schedules"]:
            download_csv(name, 2026)
    t = threading.Thread(target=_warm, daemon=True)
    t.start()