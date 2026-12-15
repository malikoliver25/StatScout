"""
Historical Multi-Book Prop Lines from DunkAPI/EndzoneAPI/PuckAPI.

Endpoints (verified):
- get_player_props: POST /v1/get_player_props {"player_id": "...", "season": "2024"}
- get_schedule: POST /v1/get_schedule {"days": 7} or {"week": 14}

API keys from env: DUNKAPI_KEY, PUCKAPI_KEY, ENDZONEAPI_KEY

NOTE: This uses player_id-based queries (no game_id resolver needed).
Uses get_player_props(player_id, season) which needs no game_id resolver.

FREE TIER MANAGEMENT:
- DUNKAPI_KEY, ENDZONEAPI_KEY, PUCKAPI_KEY from env
- Caching with TTL to respect rate limits
- Daily/monthly credit tracking to stay within free tiers
- Graceful degradation when credits exhausted
"""
import json
import os
import urllib.request
from typing import Dict, List, Optional, Any
from .. import db as dbmod

# Map our sport keys to API providers
_PROP_API_CONFIG = {
    "basketball_nba": {
        "provider": "dunkapi",
        "url": "https://mcp.dunkapi.com/v1/get_player_props",
        "api_key_env": "DUNKAPI_KEY",
    },
    "icehockey_nhl": {
        "provider": "puckapi", 
        "url": "https://mcp.puckapi.com/v1/get_player_props",
        "api_key_env": "PUCKAPI_KEY",
    },
    "americanfootball_nfl": {
        "provider": "endzoneapi",
        "url": "https://mcp.endzoneapi.com/v1/get_player_props",
        "api_key_env": "ENDZONEAPI_KEY",
    },
}


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 30) -> Optional[dict]:
    """POST JSON to API endpoint with API key auth."""
    try:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except Exception as e:
        return None


def _cache_key(prefix: str, *parts: str) -> str:
    return f"{prefix}:{':'.join(parts)}"


def _track_credit_usage(provider: str, credits: int = 1):
    """Track credit usage per provider to respect free tier limits."""
    from .. import db as dbmod
    db = dbmod.connect()
    today = pd.Timestamp.now().strftime('%Y-%m-%d')
    db.execute(
        "INSERT OR REPLACE INTO credit_usage (provider, date, credits_used) VALUES (?, ?, COALESCE((SELECT credits_used FROM credit_usage WHERE provider=? AND date=?), 0) + ?)",
        (provider, today, provider, today, 1)
    )
    dbmod.commit(db)


def _get_credits_used_today(provider: str) -> int:
    from .. import db as dbmod
    import pandas as pd
    db = dbmod.connect()
    today = pd.Timestamp.now().strftime('%Y-%m-%d')
    row = db.execute("SELECT credits_used FROM credit_usage WHERE provider=? AND date=?", (provider, pd.Timestamp.now().strftime('%Y-%m-%d'))).fetchone()
    return row[0] if row else 0


def _check_credit_limit(provider: str, max_daily: int = 50) -> bool:
    """Check if we're within daily credit limit for provider."""
    used = _get_credits_used_today(provider)
    return used < max_daily


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 30) -> Optional[dict]:
    """POST JSON to API endpoint with API key auth."""
    try:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except Exception as e:
        return None


def _cache_key(prefix: str, *parts: str) -> str:
    return f"{prefix}:{':'.join(parts)}"


def fetch_historical_props(
    sport: str,
    player_name: str,  # Changed from player_id to player_name
    season: str = "2024",
    market: str = None,
    db=None,
    ttl_hours: int = 24,
) -> List[Dict]:
    """
    Fetch historical prop lines for a specific player/season from free APIs.
    
    Uses get_player_props(player_id, season) which doesn't need game_id resolver.
    Resolves player_name → provider player_id automatically.
    
    Args:
        sport: Our sport key (basketball_nba, icehockey_nhl, americanfootball_nfl)
        player_name: Player's full name (e.g., "LeBron James")
        season: Season string (e.g., "2024", "2023-24")
        market: Optional market filter (points, rebounds, assists, etc.)
        db: Database for caching
        ttl_hours: Cache TTL
    
    Returns list of dicts with:
    - book: sportsbook name
    - line: the line (e.g., 24.5)
    - over_odds: American odds for Over
    - under_odds: American odds for Under
    - timestamp: when this line was offered
    - player: player name
    - market: market type
    - game_id: provider game_id
    """
    config = _PROP_API_CONFIG.get(sport)
    if not config:
        return []
    
    api_key = os.environ.get(config["api_key_env"])
    if not api_key:
        return []
    
    # Check credit limit before making request
    provider = config["provider"]
    if not _check_credit_limit(provider):
        print(f"Credit limit reached for {provider}, skipping request")
        return []
    
    # Resolve player name to provider player_id
    from . import player_id_resolver
    provider_map = {
        "basketball_nba": "dunkapi",
        "icehockey_nhl": "puckapi",
        "americanfootball_nfl": "endzoneapi",
    }
    provider_name = provider_map.get(sport)
    if not provider_name:
        return []
    
    player_id = player_id_resolver.get_player_id(player_name, sport, provider_name)
    if not player_id:
        print(f"Could not resolve player_id for {player_name} ({provider_name})")
        return []
    
    cache_key = f"prop_hist:{sport}:{player_id}:{season}:{market or ''}"
    if db:
        cached = dbmod.cache_get(db, cache_key)
        if cached:
            import json
            return json.loads(cached)
    
    payload = {"player_id": player_id, "season": season}
    if market:
        payload["market"] = market
    
    # POST request
    try:
        req = urllib.request.Request(
            config["url"],
            data=json.dumps(payload).encode(),
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
    except Exception as e:
        return []
    
    if not data:
        return []
    
    # Track credit usage
    _track_credit_usage(config["provider"])
    
    results = []
    props = data.get("props", data.get("data", data.get("player_props", [])))
    for item in props:
        book = item.get("book") or item.get("sportsbook") or item.get("bookmaker")
        line = item.get("line") or item.get("point") or item.get("spread")
        over_odds = item.get("over_odds") or item.get("over") or item.get("over_price")
        under_odds = item.get("under_odds") or item.get("under") or item.get("under_price")
        timestamp = item.get("timestamp") or item.get("time") or item.get("updated_at")
        player = item.get("player") or item.get("player_name")
        mkt = item.get("market") or item.get("stat_type") or market
        game_id = item.get("game_id")
        
        if book and line is not None:
            results.append({
                "book": book,
                "line": float(line),
                "over_odds": int(over_odds) if over_odds else None,
                "under_odds": int(under_odds) if under_odds else None,
                "timestamp": timestamp,
                "player": player,
                "market": mkt,
                "game_id": game_id,
            })
    
    if db and results:
        dbmod.cache_set(db, cache_key, json.dumps(results), ttl_hours * 3600)
    
    return results


def fetch_odds_history(
    sport: str,
    db=None,
    ttl_hours: int = 24,
) -> List[Dict]:
    """
    Fetch historical game lines (moneyline, spread, total) from odds history.
    Only NBA supported via DunkAPI odds history.
    """
    if sport != "basketball_nba":
        return []
    
    api_key = os.environ.get("DUNKAPI_KEY")
    if not api_key:
        return []
    
    if not _check_credit_limit("dunkapi"):
        return []
    
    cache_key = f"odds_hist:basketball_nba"
    if db:
        cached = dbmod.cache_get(db, cache_key)
        if cached:
            import json
            return json.loads(cached)
    
    try:
        payload = {"season": "2024"}
        req = urllib.request.Request(
            "https://mcp.dunkapi.com/v1/get_odds_history",
            data=json.dumps({"season": "2024"}).encode(),
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": os.environ.get("DUNKAPI_KEY"),
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
    except Exception as e:
        return []
    
    if not data:
        return []
    
    _track_credit_usage("dunkapi")
    
    results = []
    for item in data.get("odds", data.get("data", [])):
        book = item.get("book") or item.get("sportsbook")
        ml = item.get("moneyline") or item.get("ml")
        spread = item.get("spread")
        total = item.get("total")
        timestamp = item.get("timestamp") or item.get("time")
        
        if book:
            results.append({
                "book": book,
                "moneyline": ml,
                "spread": spread,
                "total": total,
                "timestamp": timestamp,
            })
    
    if db and results:
        dbmod.cache_set(db, cache_key, json.dumps(results), ttl_hours * 3600)
    
    return results


def compute_clv_vs_sharp_books(
    sport: str,
    player_name: str,  # Changed from player_id
    season: str,
    market: str,
    our_line: float,
    our_odds: int,
    sharp_books: List[str] = None,
    db=None,
) -> Dict:
    """
    Compute Closing Line Value (CLV) vs sharp books (Pinnacle, Circa, Bookmaker).
    
    Args:
        sport: Our sport key
        player_name: Player's full name
        season: Season string
        market: Market type
        our_line: Our line
        our_odds: Our odds
        sharp_books: List of sharp book names
        db: Database for caching
    """
    if sharp_books is None:
        sharp_books = ["Pinnacle", "Circa", "Bookmaker", "BetOnline", "Heritage"]
    
    config = _PROP_API_CONFIG.get(sport)
    if not config:
        return {"error": "Unsupported sport"}
    
    provider_map = {
        "basketball_nba": "dunkapi",
        "icehockey_nhl": "puckapi",
        "americanfootball_nfl": "endzoneapi",
    }
    provider_name = provider_map.get(sport)
    if not provider_name:
        return {"error": "Unsupported sport"}
    
    # Resolve player ID
    from . import player_id_resolver
    player_id = player_id_resolver.get_player_id(player_name, sport, provider_name)
    if not player_id:
        return {"error": f"Could not resolve player_id for {player_name}"}
    
    history = fetch_historical_props(sport, player_name, season, market, db=db)
    
    if sharp_books is None:
        sharp_books = ["Pinnacle", "Circa", "Bookmaker", "BetOnline", "Heritage"]
    
    sharp_closes = []
    for h in history:
        book = h.get("book", "")
        if any(sb.lower() in book.lower() for sb in sharp_books):
            sharp_closes.append(h)
    
    if not sharp_closes:
        return {"clv_pct": 0, "sharp_close_line": None, "our_edge": 0, "books_compared": []}
    
    sharp_lines = [h["line"] for h in sharp_closes if h.get("line") is not None]
    if not sharp_lines:
        return {"clv_pct": 0, "sharp_close_line": None, "our_edge": 0, "books_compared": []}
    
    sharp_close = sorted(sharp_lines)[len(sharp_lines) // 2]
    our_edge = our_line - sharp_close if our_line > sharp_close else sharp_close - our_line
    clv_pct = our_edge * 2.0
    
    return {
        "clv_pct": clv_pct,
        "sharp_close_line": sharp_close,
        "our_edge": our_edge,
        "books_compared": [h["book"] for h in sharp_closes],
    }


__all__ = [
    "fetch_historical_props",
    "fetch_odds_history", 
    "compute_clv_vs_sharp_books",
]
