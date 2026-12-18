"""
NHL Starting Goalie Fetcher - Free sources (dailyfaceoff.com, rotowire.com)
Biggest single NHL edge: backup goalie ≈ +0.15 GA/60; line moves 3-5% on announcement.
"""
import asyncio
import re
import json
import time
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from urllib.parse import urljoin

try:
    import aiohttp
except ImportError:
    aiohttp = None

from .. import db as dbmod


# Cache key for goalie data
GOALIE_CACHE_KEY = "nhl_starting_goalies"
GOALIE_CACHE_TTL = 3600  # 1 hour - updates frequently on game days


async def fetch_nhl_starting_goalies(force_refresh: bool = False) -> Dict[str, Any]:
    """Fetch confirmed starting goalies for today's NHL games.
    
    Returns:
        Dict mapping event_id -> {home_goalie, away_goalie, confirmed: bool, source: str}
    """
    if aiohttp is None:
        return {}
    
    # Try cache first
    if not force_refresh:
        try:
            cached = dbmod.cache_get(None, GOALIE_CACHE_KEY, GOALIE_CACHE_TTL)
            if cached:
                return cached
        except Exception:
            pass
    
    result = {}
    
    # Try multiple sources in order of reliability
    sources = [
        ("dailyfaceoff", _fetch_dailyfaceoff_goalies),
        ("rotowire", _fetch_rotowire_goalies),
        ("nhl_official", _fetch_nhl_official_goalies),
    ]
    
    for source_name, fetch_func in sources:
        try:
            data = await fetch_func()
            if data:
                # Merge with existing, preferring more reliable sources
                for event_id, goalie_info in data.items():
                    if event_id not in result or source_name == "dailyfaceoff":
                        result[event_id] = goalie_info
                if result:
                    break  # Use first successful source
        except Exception as e:
            print(f"[NHL Goalies] {source_name} fetch failed: {e}")
            continue
    
    # Cache result
    if result:
        try:
            dbmod.cache_set(None, GOALIE_CACHE_KEY, result, GOALIE_CACHE_TTL)
        except Exception:
            pass
    
    return result


async def _fetch_dailyfaceoff_goalies() -> Dict[str, Any]:
    """Fetch starting goalies from dailyfaceoff.com"""
    url = "https://www.dailyfaceoff.com/starting-goalies/"
    
    async with aiohttp.ClientSession(
        headers={"User-Agent": "statscout/1.0 (+https://github.com/statscout)"},
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                return {}
            html = await resp.text()
    
    return _parse_dailyfaceoff_html(html)


def _parse_dailyfaceoff_html(html: str) -> Dict[str, Any]:
    """Parse dailyfaceoff.com HTML for starting goalies."""
    result = {}
    
    # Pattern: Look for game cards with goalie info
    # DailyFaceoff structure has game containers with goalie names
    game_pattern = r'<div class="df-starting-goalie-game[^>]*>.*?</div>\s*</div>\s*</div>'
    
    # Simpler approach: find all goalie mentions with team context
    # Look for patterns like "Confirmed: Goalie Name" or "Projected: Goalie Name"
    confirmed_pattern = r'(?:Confirmed|Projected):\s*([A-Z][a-z]+\s[A-Z][a-z]+)'
    team_pattern = r'(?:vs|@)\s*([A-Z]{2,3})'
    
    # Better: find game blocks
    game_blocks = re.findall(r'<div class="df-starting-goalie-game[^>]*>.*?</div>\s*</div>', html, re.DOTALL)
    
    for block in game_blocks:
        # Extract teams
        teams = re.findall(r'data-team="([A-Z]{2,3})"', block)
        if len(teams) < 2:
            continue
        
        away_team, home_team = teams[0], teams[1]
        
        # Extract goalies
        goalie_matches = re.findall(r'(?:Confirmed|Projected):\s*([A-Z][a-z]+\s[A-Z][a-z]+)', block)
        if len(goalie_matches) >= 2:
            away_goalie, home_goalie = goalie_matches[0], goalie_matches[1]
            
            # Check confirmation status
            confirmed = "Confirmed" in block[:block.find(goalie_matches[0])]
            
            # Create event_id (NHL uses format like "2024020001")
            event_id = f"NHL_{home_team}_vs_{away_team}_{datetime.now().strftime('%Y%m%d')}"
            
            result[event_id] = {
                "home_goalie": home_goalie.strip(),
                "away_goalie": away_goalie.strip(),
                "home_team": home_team,
                "away_team": away_team,
                "confirmed": confirmed,
                "source": "dailyfaceoff",
                "fetched_at": time.time()
            }
    
    return result


async def _fetch_rotowire_goalies() -> Dict[str, Any]:
    """Fetch starting goalies from rotowire.com"""
    url = "https://www.rotowire.com/hockey/daily-lineups.php"
    
    async with aiohttp.ClientSession(
        headers={"User-Agent": "statscout/1.0 (+https://github.com/statscout)"},
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                return {}
            html = await resp.text()
    
    return _parse_rotowire_html(html)


def _parse_rotowire_html(html: str) -> Dict[str, Any]:
    """Parse rotowire.com HTML for starting goalies."""
    result = {}
    
    # Rotowire has table rows with goalie info
    # Look for rows with "G" position and "Starter" or "Confirmed"
    rows = re.findall(r'<tr[^>]*>.*?</tr>', html, re.DOTALL)
    
    for row in rows:
        if 'position">G<' not in row and 'position">Goalie<' not in row:
            continue
        
        # Extract team
        team_match = re.search(r'data-team="([A-Z]{2,3})"', row)
        if not team_match:
            continue
        team = team_match.group(1)
        
        # Extract goalie name
        name_match = re.search(r'<a[^>]*>([A-Z][a-z]+\s[A-Z][a-z]+)</a>', row)
        if not name_match:
            continue
        goalie = name_match.group(1)
        
        # Check if confirmed starter
        confirmed = "Starter" in row or "Confirmed" in row or "Starting" in row
        
        # Find opponent (look in adjacent rows or table context)
        # This is simplified - real implementation would parse full table structure
        
        # Store by team for now
        result[f"NHL_{team}_goalie"] = {
            "goalie": goalie.strip(),
            "team": team,
            "confirmed": confirmed,
            "source": "rotowire",
            "fetched_at": time.time()
        }
    
    return result


async def _fetch_nhl_official_goalies() -> Dict[str, Any]:
    """Fetch starting goalies from NHL official API."""
    try:
        # NHL API: https://api-web.nhle.com/v1/schedule/now
        # Then get lineups for each game
        url = "https://api-web.nhle.com/v1/schedule/now"
        
        async with aiohttp.ClientSession(
            headers={"User-Agent": "statscout/1.0"},
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    return {}
                data = await resp.json()
        
        result = {}
        game_week = data.get("gameWeek", [])
        
        for day in game_week:
            for game in day.get("games", []):
                game_id = game.get("id")
                if not game_id:
                    continue
                
                # Get lineups for this game
                lineup_data = await _fetch_game_lineups(session, game_id)
                if lineup_data:
                    event_id = f"NHL_{game_id}"
                    result[event_id] = {
                        "home_goalie": lineup_data.get("home_goalie"),
                        "away_goalie": lineup_data.get("away_goalie"),
                        "home_team": game.get("homeTeam", {}).get("abbrev", ""),
                        "away_team": game.get("awayTeam", {}).get("abbrev", ""),
                        "confirmed": lineup_data.get("confirmed", False),
                        "source": "nhl_official",
                        "fetched_at": time.time()
                    }
        
        return result
    except Exception:
        return {}


async def _fetch_game_lineups(session: aiohttp.ClientSession, game_id: int) -> Optional[Dict]:
    """Fetch lineups for a specific game from NHL API."""
    try:
        url = f"https://api-web.nhle.com/v1/gamecenter/{game_id}/lineups"
        async with session.get(url) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
        
        # Parse goalies from lineup data
        home_goalie = None
        away_goalie = None
        
        for team_data in data.get("homeTeam", {}).get("forwards", []) + data.get("homeTeam", {}).get("defense", []) + data.get("homeTeam", {}).get("goalies", []):
            if team_data.get("position") == "G" and team_data.get("starter"):
                home_goalie = f"{team_data.get('firstName', {}).get('default', '')} {team_data.get('lastName', {}).get('default', '')}"
                break
        
        for team_data in data.get("awayTeam", {}).get("forwards", []) + data.get("awayTeam", {}).get("defense", []) + data.get("awayTeam", {}).get("goalies", []):
            if team_data.get("position") == "G" and team_data.get("starter"):
                away_goalie = f"{team_data.get('firstName', {}).get('default', '')} {team_data.get('lastName', {}).get('default', '')}"
                break
        
        if home_goalie or away_goalie:
            return {
                "home_goalie": home_goalie,
                "away_goalie": away_goalie,
                "confirmed": True
            }
    except Exception:
        pass
    return None


async def attach_goalie_data_to_events(events: List[Dict]) -> None:
    """Attach goalie data to event dicts for scoring."""
    goalies = await fetch_nhl_starting_goalies()
    
    if not goalies:
        return
    
    # Get season goalie stats for enrichment
    try:
        from . import league_apis as la
        season_goalies = la.nhl_team_goalies()
    except Exception:
        season_goalies = {}
    
    for event in events:
        if event.get("sport") != "icehockey_nhl":
            continue
        
        event_id = event.get("event_id") or event.get("id")
        if not event_id:
            continue
        
        # Try exact match first
        goalie_info = goalies.get(event_id)
        
        # Try fuzzy match by teams
        if not goalie_info:
            home_team = event.get("home_team", "").upper()
            away_team = event.get("away_team", "").upper()
            for gid, info in goalies.items():
                if info.get("home_team") == home_team and info.get("away_team") == away_team:
                    goalie_info = info
                    break
        
        if goalie_info:
            home_goalie_name = goalie_info.get("home_goalie")
            away_goalie_name = goalie_info.get("away_goalie")
            confirmed = goalie_info.get("confirmed", False)
            source = goalie_info.get("source", "unknown")
            
            # Enrich with season stats
            home_team = event.get("home_team", "").upper()
            away_team = event.get("away_team", "").upper()
            
            home_stats = season_goalies.get(home_team, {})
            away_stats = season_goalies.get(away_team, {})
            
            # Build goalie dicts with all expected fields
            if home_goalie_name and home_stats.get("name"):
                # Normalize names for matching
                if _names_match(home_goalie_name, home_stats.get("name", "")):
                    event.setdefault("game", {})["goalie_home_team"] = {
                        "name": home_stats.get("name"),
                        "save_pct": home_stats.get("save_pct"),
                        "gaa": home_stats.get("gaa"),
                        "games_started": home_stats.get("games_started"),
                        "goalie_confirmed": confirmed,
                        "starter_today": home_goalie_name,
                    }
                else:
                    # Different goalie confirmed - this is a backup
                    event.setdefault("game", {})["goalie_home_team"] = {
                        "name": home_goalie_name,
                        "save_pct": None,
                        "gaa": None,
                        "games_started": 0,
                        "goalie_confirmed": confirmed,
                        "starter_today": home_goalie_name,
                        "backup_spot": True,
                    }
            
            if away_goalie_name and away_stats.get("name"):
                if _names_match(away_goalie_name, away_stats.get("name", "")):
                    event.setdefault("game", {})["goalie_away_team"] = {
                        "name": away_stats.get("name"),
                        "save_pct": away_stats.get("save_pct"),
                        "gaa": away_stats.get("gaa"),
                        "games_started": away_stats.get("games_started"),
                        "goalie_confirmed": confirmed,
                        "starter_today": away_goalie_name,
                    }
                else:
                    event.setdefault("game", {})["goalie_away_team"] = {
                        "name": away_goalie_name,
                        "save_pct": None,
                        "gaa": None,
                        "games_started": 0,
                        "goalie_confirmed": confirmed,
                        "starter_today": away_goalie_name,
                        "backup_spot": True,
                    }
            
            # Top-level confirmed flags (score.py reads these)
            event["game"]["goalie_confirmed_home"] = confirmed
            event["game"]["goalie_confirmed_away"] = confirmed
            event["game"]["goalie_source"] = source


def _names_match(name1: str, name2: str) -> bool:
    """Check if two goalie names match (handles formatting differences)."""
    if not name1 or not name2:
        return False
    n1 = name1.lower().replace(".", "").replace("-", " ").strip()
    n2 = name2.lower().replace(".", "").replace("-", " ").strip()
    # Check if last names match and first initial matches
    parts1 = n1.split()
    parts2 = n2.split()
    if len(parts1) >= 2 and len(parts2) >= 2:
        return parts1[-1] == parts2[-1] and parts1[0][0] == parts2[0][0]
    return n1 == n2


# Synchronous wrapper for non-async contexts
def get_nhl_starting_goalies_sync() -> Dict[str, Any]:
    """Sync wrapper for contexts that can't await."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Can't await in running loop, return cached or empty
            try:
                return dbmod.cache_get(None, GOALIE_CACHE_KEY, GOALIE_CACHE_TTL) or {}
            except Exception:
                return {}
        else:
            return loop.run_until_complete(fetch_nhl_starting_goalies())
    except Exception:
        return {}


if __name__ == "__main__":
    # Test
    import asyncio
    result = asyncio.run(fetch_nhl_starting_goalies(force_refresh=True))
    print(json.dumps(result, indent=2))