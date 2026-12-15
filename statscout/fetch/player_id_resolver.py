"""
Player ID Resolver for Live Prop APIs.
Maps our player names to provider-specific player IDs (DunkAPI, EndzoneAPI, PuckAPI).
"""
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from .. import db as dbmod

# Cache paths
CACHE_DIR = Path("statscout/data/player_ids")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Provider-specific player ID caches
DUNKAPI_CACHE = Path("statscout/data/player_ids/dunkapi_player_ids.json")
ENDZONE_CACHE = Path("statscout/data/player_ids/endzone_player_ids.json")
PUCKAPI_CACHE = Path("statscout/data/player_ids/puckapi_player_ids.json")

def load_cache(cache_path: Path) -> Dict:
    """Load player ID cache from disk."""
    if cache_path.exists():
        with open(cache_path, 'r') as f:
            return json.load(f)
    return {}

def save_cache(cache_path: Path, data: Dict):
    """Save player ID cache to disk."""
    with open(cache_path, 'w') as f:
        json.dump(data, f, indent=2)

def normalize_name(name: str) -> str:
    """Normalize player name for matching."""
    import re
    # Lowercase, remove punctuation, handle Jr./Sr./II/III
    name = name.lower().strip()
    name = re.sub(r'\s+(jr\.?|sr\.?|ii|iii|iv)$', '', name)
    name = re.sub(r'[^\w\s]', '', name)
    name = re.sub(r'\s+', ' ', name)
    return name.strip()

def build_dunkapi_player_map(db) -> Dict[str, str]:
    """Build DunkAPI player_id map from NBA.com stats API."""
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        
        player_map = {}
        for p in all_players:
            norm_name = normalize_name(p['full_name'])
            player_map[norm_name] = str(p['id'])  # NBA.com player ID
        
        print(f"Built DunkAPI player map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build DunkAPI player map: {e}")
        return {}

def build_puckapi_player_map() -> Dict[str, str]:
    """Build PuckAPI player_id map from NHL API."""
    # NHL API doesn't have a simple player list endpoint
    # Would need to query teams/rosters
    # Placeholder - would need implementation
    return {}

def build_endzone_player_map() -> Dict[str, str]:
    """Build EndzoneAPI player_id map from NFL API."""
    try:
        import nfl_data_py as nfl
        players = nfl.import_seasonal_rosters([2024])
        
        player_map = {}
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_name = normalize_name(full_name)
            if 'player_id' in p and pd.notna(p['player_id']):
                player_map[norm_name] = str(p['player_id'])
        
        print(f"Built EndzoneAPI player map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build EndzoneAPI player map: {e}")
        return {}

def get_dunkapi_player_id(player_name: str, db=None) -> Optional[str]:
    """Get DunkAPI player ID for a player name."""
    cache = load_cache(DUNKAPI_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    # Try to build from NBA API
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        
        for p in all_players:
            if norm_name == normalize_name(p['full_name']):
                player_id = str(p['id'])
                cache[normalize_name(p['full_name'])] = str(p['id'])
                # Update cache
                import json
                with open(DUNKAPI_CACHE, 'w') as f:
                    json.dump(cache, f, indent=2)
                return player_id
    except Exception as e:
        print(f"DunkAPI player lookup failed: {e}")
    
    return None

def get_puckapi_player_id(player_name: str) -> Optional[str]:
    """Get PuckAPI player ID for a player name."""
    cache = load_cache(PUCKAPI_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    # Would need NHL API integration
    # Placeholder
    return None

def get_endzone_player_id(player_name: str) -> Optional[str]:
    """Get EndzoneAPI player ID for a player name."""
    cache = load_cache(ENDZONE_CACHE)
    norm_name = normalize_name(player_name)
    
    if norm_name in cache:
        return cache[norm_name]
    
    try:
        import nfl_data_py as nfl
        import pandas as pd
        players = nfl.import_seasonal_rosters([2024])
        
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_p = normalize_name(full_name)
            if normalize_name(player_name) == norm_p and 'player_id' in p and pd.notna(p['player_id']):
                player_id = str(p['player_id'])
                cache[norm_name] = player_id
                import json
                with open(ENDZONE_CACHE, 'w') as f:
                    json.dump(cache, f, indent=2)
                return player_id
    except Exception as e:
        print(f"EndzoneAPI player lookup failed: {e}")
    
    return None

def build_all_caches(db=None):
    """Build all provider player ID caches."""
    print("Building player ID caches...")
    
    # DunkAPI (NBA)
    dunk_map = build_dunkapi_player_map(None)
    save_cache(DUNKAPI_CACHE, dunk_map)
    
    # EndzoneAPI (NFL)
    endzone_map = build_endzone_player_map()
    save_cache(ENDZONE_CACHE, endzone_map)
    
    # PuckAPI (NHL) - placeholder
    save_cache(PUCKAPI_CACHE, {})
    
    print("Player ID caches built")

def get_player_id(player_name: str, sport: str, provider: str) -> Optional[str]:
    """
    Get provider-specific player ID for a player.
    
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

def build_all_caches(db=None):
    """Build all provider player ID caches."""
    print("Building player ID caches...")
    
    # DunkAPI (NBA)
    dunk_map = build_dunkapi_player_map(None)
    save_cache(DUNKAPI_CACHE, dunk_map)
    
    # EndzoneAPI (NFL)
    endzone_map = build_endzone_player_map()
    save_cache(ENDZONE_CACHE, endzone_map)
    
    # PuckAPI (NHL) - placeholder
    save_cache(PUCKAPI_CACHE, {})
    
    print("Player ID caches built")

def get_player_id(player_name: str, sport: str, provider: str) -> Optional[str]:
    """
    Get provider-specific player ID for a player.
    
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

def resolve_player_ids_for_slate(prop_picks: list, db) -> Dict[str, str]:
    """
    Resolve all player IDs for a slate of prop picks.
    Returns mapping of our player names to provider IDs.
    """
    # This would be called from main.py when processing prop picks
    # For each unique player in prop_picks, resolve their ID
    pass

if __name__ == "__main__":
    from statscout import db as dbmod
    db = dbmod.connect()
    build_all_caches()
