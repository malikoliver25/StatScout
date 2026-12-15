"""
Player ID Resolver for Live Prop APIs.
Maps our player names to provider-specific player IDs (DunkAPI, EndzoneAPI, PuckAPI).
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

def build_dunkapi_map() -> Dict[str, str]:
    """Build NBA.com ID map (NBA.com IDs, may or may not match DunkAPI)."""
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        
        player_map = {}
        for p in all_players:
            norm_name = normalize_name(p['full_name'])
            player_map[norm_name] = str(p['id'])
        
        print(f"Built NBA.com ID map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build NBA.com ID map: {e}")
        return {}

def build_endzone_map() -> Dict[str, str]:
    """Build GSIS ID map from nflverse (might work for EndzoneAPI)."""
    try:
        import nfl_data_py as nfl
        import pandas as pd
        # Use import_players for GSIS IDs (verified: reads players.parquet)
        players = nfl.import_players()
        
        player_map = {}
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_name = normalize_name(full_name)
            if 'player_id' in p and pd.notna(p['player_id']):
                player_map[norm_name] = str(p['player_id'])
        
        print(f"Built GSIS ID map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build GSIS ID map: {e}")
        return {}

def build_dunkapi_map():
    """Build NBA.com ID map."""
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        
        player_map = {}
        for p in all_players:
            norm_name = normalize_name(p['full_name'])
            player_map[norm_name] = str(p['id'])
        
        print(f"Built NBA.com ID map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build NBA.com ID map: {e}")
        return {}

def build_endzone_map():
    """Build GSIS ID map from nflverse."""
    try:
        import nfl_data_py as nfl
        import pandas as pd
        players = nfl.import_players()
        
        player_map = {}
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_name = normalize_name(full_name)
            if 'player_id' in p and pd.notna(p['player_id']):
                player_map[norm_name] = str(p['player_id'])
        
        print(f"Built GSIS ID map: {len(player_map)} players")
        return player_map
    except Exception as e:
        print(f"Failed to build GSIS ID map: {e}")
        return {}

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
                import json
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
    return None  # Placeholder

def build_all_caches():
    print("Building player ID caches...")
    
    dunk_map = {}
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        player_map = {}
        for p in all_players:
            norm_name = normalize_name(p['full_name'])
            player_map[norm_name] = str(p['id'])
        save_cache(DUNKAPI_CACHE, player_map)
        print(f"Cached {len(player_map)} NBA.com IDs")
    except Exception as e:
        print(f"DunkAPI cache build failed: {e}")
    
    try:
        import nfl_data_py as nfl
        import pandas as pd
        players = nfl.import_players()
        player_map = {}
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_name = normalize_name(full_name)
            if 'player_id' in p and pd.notna(p['player_id']):
                player_map[norm_name] = str(p['player_id'])
        save_cache(ENDZONE_CACHE, player_map)
        print(f"Cached {len(player_map)} GSIS IDs")
    except Exception as e:
        print(f"Endzone cache failed: {e}")
    
    save_cache(PUCKAPI_CACHE, {})
    print("Player ID caches built")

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
    return None

def get_player_id(player_name: str, sport: str, provider: str) -> Optional[str]:
    if provider == "dunkapi":
        return get_dunkapi_player_id(player_name)
    elif provider == "endzoneapi":
        return get_endzone_player_id(player_name)
    elif provider == "puckapi":
        return None
    return None

def build_all_caches():
    """Build and save all provider caches."""
    print("Building player ID caches...")
    
    # NBA.com IDs
    try:
        from nba_api.stats.static import players as nba_players
        all_players = nba_players.get_players()
        player_map = {}
        for p in all_players:
            norm_name = normalize_name(p['full_name'])
            player_map[norm_name] = str(p['id'])
        save_cache(DUNKAPI_CACHE, player_map)
        print(f"Cached {len(player_map)} NBA.com IDs")
    except Exception as e:
        print(f"DunkAPI cache build failed: {e}")
    
    # GSIS IDs
    try:
        import nfl_data_py as nfl
        import pandas as pd
        players = nfl.import_players()
        player_map = {}
        for _, p in players.iterrows():
            full_name = f"{p['first_name']} {p['last_name']}"
            norm_name = normalize_name(full_name)
            if 'player_id' in p and pd.notna(p['player_id']):
                player_map[norm_name] = str(p['player_id'])
        save_cache(ENDZONE_CACHE, player_map)
        print(f"Cached {len(player_map)} GSIS IDs")
    except Exception as e:
        print(f"Endzone cache build failed: {e}")
    
    save_cache(PUCKAPI_CACHE, {})
    print("Player ID caches built")

def get_player_id(player_name: str, sport: str, provider: str) -> Optional[str]:
    if provider == "dunkapi":
        return get_dunkapi_player_id(player_name)
    elif provider == "endzoneapi":
        return get_endzone_player_id(player_name)
    elif provider == "puckapi":
        return None
    return None
