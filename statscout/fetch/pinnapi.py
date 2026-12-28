"""Pinnacle odds fetcher — free Pinnacle lines for CLV vs Pinnacle close
and sharp-book lag checks on both paid and fallback paths.

Two sources, tried in order:

1. Pinnapi (https://api.pinnapi.com/v1/odds) — real-time, 150 req/day free tier.
   Set PINNAPI_API_KEY in .env to use it.

2. PinnWire public demo key `key=demo` (https://pinnwire.com/kit/v1/markets)
   — completely free, no signup, no card, shared quota 50 req/day / 10 req/min.
   Used automatically when PINNAPI_API_KEY is unset.

Writes Pinnacle moneyline/spread/total lines to odds_snapshots with book='pinnacle'
so the existing CLV gate and sharp-book lag gate work identically for paid and
fallback picks — giving the fallback path feature parity with paid at $0.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from .. import db as _dbmod

PINNAPI_BASE = "https://api.pinnapi.com/v1/odds"
PINNWIRE_BASE = "https://pinnwire.com/kit/v1/markets"

# Pinnapi sport slug -> statscout sport key
SPORT_MAP: Dict[str, str] = {
    "nfl": "americanfootball_nfl",
    "ncaaf": "americanfootball_ncaaf",
    "nba": "basketball_nba",
    "ncaab": "basketball_ncaab",
    "nhl": "icehockey_nhl",
    "epl": "soccer_epl",
    "la_liga": "soccer_spain_la_liga",
    "bundesliga": "soccer_germany_bundesliga",
    "serie_a": "soccer_italy_serie_a",
    "ligue_one": "soccer_france_ligue_one",
    "mls": "soccer_usa_mls",
    "uefa_champs_league": "soccer_uefa_champs_league",
    "mma": "mma_mixed_martial_arts",
    "boxing": "boxing_boxing",
}

# Reverse map: statscout sport -> Pinnapi sport slug
SPORT_TO_SLUG: Dict[str, str] = {v: k for k, v in SPORT_MAP.items()}

# PinnWire sport_id -> statscout sport key
# https://pinnwire.com/docs.html — kit/v1/markets?sport_id=N
PINNWIRE_SPORT_IDS: Dict[str, int] = {
    "americanfootball_nfl": 2,
    "americanfootball_ncaaf": 1,
    "basketball_nba": 4,
    "basketball_ncaab": 5,
    "icehockey_nhl": 6,
    "soccer_epl": 11,
    "soccer_spain_la_liga": 14,
    "soccer_germany_bundesliga": 13,
    "soccer_italy_serie_a": 15,
    "soccer_france_ligue_one": 16,
    "soccer_usa_mls": 17,
    "soccer_uefa_champs_league": 18,
    "mma_mixed_martial_arts": 21,
    "boxing_boxing": 22,
}

# Pinnapi/PinnWire market key -> statscout market key
MARKET_MAP: Dict[str, str] = {
    "h2h": "h2h",
    "moneyline": "h2h",
    "spread": "spreads",
    "handicap": "spreads",
    "total": "totals",
    "totals": "totals",
}

_cache: Dict[str, tuple] = {}
_CACHE_TTL = 60  # seconds — Pinnacle lines are real-time, short cache


def _get_api_key() -> Optional[str]:
    """Read Pinnapi API key from env.

    Returns PINNAPI_API_KEY if set, else None (caller falls back to
    PinnWire demo key — completely free, no signup, no card).
    """
    return os.environ.get("PINNAPI_API_KEY")


def _get(url: str, params: Optional[Dict] = None, timeout: int = 25) -> Optional[dict]:
    """GET with basic error handling and optional API key header. Returns None on failure."""
    key = _get_api_key()
    if key:
        if params is None:
            params = {}
        params["api_key"] = key
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _get_pinnapi(sport: str) -> List[dict]:
    """Fetch Pinnacle odds via Pinnapi (requires PINNAPI_API_KEY)."""
    sport_slug = SPORT_TO_SLUG.get(sport)
    if not sport_slug:
        return []
    data = _get(PINNAPI_BASE, {"sport": sport_slug})
    if not data:
        return []
    return _normalize_pinnapi_events(data, sport)


def _normalize_pinnapi_events(data: dict, sport: str) -> List[dict]:
    """Normalize Pinnapi response into Odds-API-compatible event dicts."""
    events = data.get("events", []) or []
    compatible = []
    for ev in events:
        bookmakers_list = []
        for bm in ev.get("bookmakers", []) or []:
            if bm.get("key") != "pinnacle":
                continue
            markets_list = []
            for mkt in bm.get("markets", []) or []:
                mkt_key = MARKET_MAP.get(mkt.get("key", ""), mkt.get("key", ""))
                outcomes_list = []
                for oc in mkt.get("outcomes", []) or []:
                    outcomes_list.append({
                        "name": oc.get("name", ""),
                        "price": oc.get("price"),
                        "point": oc.get("point"),
                    })
                markets_list.append({
                    "key": mkt_key,
                    "last_update": mkt.get("last_update", ""),
                    "outcomes": outcomes_list,
                })
            bookmakers_list.append({
                "key": bm.get("key", "pinnacle"),
                "markets": markets_list,
            })
        compatible.append({
            "id": ev.get("id", ""),
            "sport": sport,
            "home_team": ev.get("home_team", ""),
            "away_team": ev.get("away_team", ""),
            "commence_time": ev.get("commence_time", ""),
            "bookmakers": bookmakers_list,
        })
    return compatible


def _get_pinnwire(sport: str) -> List[dict]:
    """Fetch Pinnacle odds via PinnWire demo key (completely free, no signup).

    Endpoint: GET /kit/v1/markets?sport_id=N&key=demo
    Returns decimal odds; converted to American odds for statscout.
    """
    sport_id = PINNWIRE_SPORT_IDS.get(sport)
    if sport_id is None:
        return []
    data = _get(PINNWIRE_BASE, {"sport_id": sport_id, "key": "demo"})
    if not data:
        return []
    return _normalize_pinnwire_events(data, sport)


def _american_from_decimal(dec: float) -> Optional[int]:
    """Convert decimal odds to American odds int. None if invalid."""
    try:
        d = float(dec)
    except (TypeError, ValueError):
        return None
    if d <= 1.0:
        return None
    if d >= 2.0:
        return int(round((d - 1.0) * 100))
    return int(round(-100 / (d - 1.0)))


def _normalize_pinnwire_events(data: dict, sport: str) -> List[dict]:
    """Normalize PinnWire markets response into Odds-API-compatible event dicts."""
    # PinnWire /kit/v1/markets returns events with markets/outcomes, decimal odds.
    events = data.get("events", []) or []
    compatible = []
    for ev in events:
        bookmakers_list = []
        for bm in ev.get("bookmakers", []) or []:
            if bm.get("key") not in ("pinnacle", "pinnacle_eu", None) and bm.get("key"):
                continue
            markets_list = []
            for mkt in bm.get("markets", []) or []:
                mkt_key = MARKET_MAP.get(mkt.get("key", ""), mkt.get("key", ""))
                outcomes_list = []
                for oc in mkt.get("outcomes", []) or []:
                    price = _american_from_decimal(oc.get("price"))
                    outcomes_list.append({
                        "name": oc.get("name", ""),
                        "price": price,
                        "point": oc.get("point") or oc.get("handicap"),
                    })
                markets_list.append({
                    "key": mkt_key,
                    "last_update": mkt.get("last_update", ""),
                    "outcomes": outcomes_list,
                })
            bookmakers_list.append({
                "key": "pinnacle",
                "markets": markets_list,
            })
        compatible.append({
            "id": ev.get("id", ""),
            "sport": sport,
            "home_team": ev.get("home_team", ""),
            "away_team": ev.get("away_team", ""),
            "commence_time": ev.get("commence_time", ""),
            "bookmakers": bookmakers_list,
        })
    return compatible


def fetch_sport_odds(sport: str, use_cache: bool = True) -> List[dict]:
    """Fetch Pinnacle odds for a statscout sport.

    Tries Pinnapi first (if PINNAPI_API_KEY set), then PinnWire demo key
    (completely free, no signup, no card).

    Returns list of event dicts in Odds API compatible format:
    [{id, home_team, away_team, commence_time, bookmakers: [{key, markets: [{key, outcomes: [{name, price, point}]}]}]}]
    """
    cache_key = f"pinnacle:{sport}"
    now = time.time()
    if use_cache and cache_key in _cache:
        ts, data = _cache[cache_key]
        if now - ts < _CACHE_TTL:
            return data

    events = _get_pinnapi(sport)
    source = "pinnapi"
    if not events:
        events = _get_pinnwire(sport)
        source = "pinnwire"

    if use_cache:
        _cache[cache_key] = (now, events)
    print(f"[Pinnapi] {sport}: {len(events)} events via {source}", flush=True)
    return events


def write_to_db(db, sport: str, events: List[dict]) -> int:
    """Write Pinnacle events to odds_snapshots table with book='pinnacle'.

    Returns number of snapshots written.
    """
    count = 0
    for ev in events:
        event_id = ev.get("event_id", "") or ev.get("id", "")
        if not event_id:
            continue

        commence = ev.get("commence_time", "")
        for bm in ev.get("bookmakers", []) or []:
            for mkt in bm.get("markets", []) or []:
                mkt_key = mkt.get("key", "")
                for oc in mkt.get("outcomes", []) or []:
                    _dbmod.log_snapshot(
                        db,
                        event_id,
                        sport,
                        "pinnacle",
                        mkt_key,
                        oc.get("name", ""),
                        oc.get("price"),
                        oc.get("point"),
                        mkt.get("last_update", ""),
                        commence,
                    )
                    count += 1

    _dbmod.commit(db)
    return count


def fetch_and_write(db, sport: str, use_cache: bool = True) -> int:
    """Fetch Pinnacle odds for a sport and write to DB.

    Returns number of snapshots written.
    """
    events = fetch_sport_odds(sport, use_cache=use_cache)
    if not events:
        return 0
    return write_to_db(db, sport, events)


def get_pinnacle_close(db, event_id: str, market: str, outcome: str) -> Optional[float]:
    """Get the latest Pinnacle price for an event/market/outcome.

    Returns price (American odds int) or None.
    """
    try:
        rows = db.execute(
            "SELECT price FROM odds_snapshots "
            "WHERE event_id=? AND market=? AND outcome=? AND book='pinnacle' "
            "ORDER BY ts DESC LIMIT 1",
            (event_id, market, outcome),
        ).fetchall()
        if rows:
            return rows[0]["price"]
    except Exception:
        pass
    return None


if __name__ == "__main__":
    print("Fetching Pinnacle free odds...")
    for sport in ["americanfootball_nfl", "basketball_nba", "icehockey_nhl"]:
        events = fetch_sport_odds(sport)
        print(f"  {sport}: {len(events)} events")
