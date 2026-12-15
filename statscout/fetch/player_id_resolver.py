"""
Player ID Resolver for Live Prop APIs.
Maps our player names to provider-specific player IDs (DunkAPI, EndzoneAPI, PuckAPI).
FREE TIER: All providers have free tiers - caching and rate limiting built in.
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any

# Cache paths
CACHE_DIR = Path("statscout/data/player_ids")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DUNKAPI_CACHE = Path("statscout/data/player_ids/dunkapi_player_ids.json")
ENDZONE_CACHE = Path("statscout/data/player_ids/endzone_player_ids.json")
PUCKAPI_CACHE = Path("statscout/data/player_ids/puckapi_player_ids.json")

# NHL team abbreviations for roster lookup
NHL_TEAMS = [
    "ANA", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ", "DAL", "DET",
    "EDM", "FLA", "LAK", "MIN", "MTL", "NSH", "NJD", "NYI", "NYR", "OTT",
    "PHI", "PIT", "SJS", "SEA", "STL", "TBL", "TOR", "VAN", "VGK", "WSH", "UTA"
]

def load_cache(cache_path: Path) -> Dict:
    if cache_path.exists():
        with open(cache_path, 'r') as f:
            return json.load(f)
    return {}

def save_cache(cache_path: Path, data: Dict):
    with open(cache_path, 'w') as f:
        json.dump(data, f, indent=2)

def normalize_name(name: str) -> str:
    import re
    name = name.lower().strip()
    name = re.sub(r'\s+(jr\.?|sr\.?|ii|iii|iv)$', '', name)
    name = re.sub(r'[^\w\s]', '', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip()

def get_dunkapi_player_id(player_name: str) -> Optional[str]:
    cache = load_cache(DUNKAPI_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        
        for p in all_players:
            if norm_name == normalize_name(p['full_name']):
                player_id = str(p['id'])
                cache[normalize_name(p['full_name'])] = player_id
                with open(DUNKAPI_CACHE, 'w') as f:
                    json.dump(cache, f, indent=2)
                return player_id
    except Exception as e:
        print(f"DunkAPI player lookup failed: {e}")
    
    return None

def get_endzone_player_id(player_name: str) -> Optional[str]:
    cache = load_cache(ENDZONE_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    try:
        import nfl_data_py as nfl
        import pandas as pd
        players = nfl.import_players()
        
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_p = normalize_name(full_name)
            if normalize_name(player_name) == norm_p and 'player_id' in p and pd.notna(p['player_id']):
                player_id = str(p['player_id'])
                cache[norm_name] = player_id
                with open(ENDZONE_CACHE, 'w') as f:
                    json.dump(cache, f, indent=2)
                return player_id
    except Exception as e:
        print(f"EndzoneAPI player lookup failed: {e}")
    
    return None

def get_puckapi_player_id(player_name: str) -> Optional[str]:
    """Get PuckAPI player ID for NHL players using NHL roster API."""
    cache = load_cache(PUCKAPI_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    # Try NHL roster API for all teams
    try:
        import requests
        # Check all 32 NHL teams
        for team in ["ANA", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ", "DAL", "DET",
                     "EDM", "FLA", "LAK", "MIN", "MTL", "NSH", "NJD", "NYI", "NYR", "OTT",
                     "PHI", "PIT", "SJS", "SEA", "STL", "TBL", "TOR", "VAN", "VGK", "WSH", "UTA"]:
            url = f"https://api-web.nhle.com/v1/roster/{team}/current"
            try:
                response = requests.get(f"https://api-web.nhle.com/v1/roster/{team}/current", timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    for player in data.get('forwards', []) + data.get('defensemen', []) + data.get('goalies', []):
                        first_name = player.get('firstName', {}).get('default', '')
                        last_name = player.get('lastName', {}).get('default', '')
                        full_name = f"{first_name} {last_name}"
                        if normalize_name(full_name) == normalize_name(player_name):
                            player_id = str(player.get('id'))
                            cache[normalize_name(player_name)] = player_id
                            with open(PUCKAPI_CACHE, 'w') as f:
                                json.dump(cache, f, indent=2)
                            return player_id
            except Exception:
                continue  # Try next team
    except Exception as e:
        print(f"PuckAPI player lookup failed: {e}")
    
    return None

def get_player_id(player_name: str, sport: str, provider: str) -> Optional[str]:
    """Get provider-specific player ID for a player.
    
    Args:
        player_name: Full player name (e.g., "LeBron James")
        sport: Our sport key (basketball_nba, americanfootball_nfl, icehockey_nhl)
        provider: Provider name (dunkapi, endzoneapi, puckapi)
    """
    if provider == "dunkapi":
        return get_dunkapi_player_id(player_name)
    elif provider == "endzoneapi":
        return get_endzone_player_id(player_name)
    elif provider == "puckapi":
        return get_puckapi_player_id(player_name)
    return None
