"""Free live in-play odds fetcher using ParlayAPI.

ParlayAPI offers a free tier: 1,000 credits/month, no credit card.
Returns live in-play odds over REST — no WebSocket needed for our use case.
Used as a secondary live odds source for the fallback path to catch line
movements between TheRundown's 10-min delayed snapshots.

Usage: fetch_live_odds(sport) -> list of dicts in statscout odds_snapshot format
       write_live_odds_to_db(db, sport) -> int
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

PARLAYAPI_BASE = "https://api.parlay-api.com/v1/odds"

# ParlayAPI sport -> statscout sport slug
SPORT_MAP: Dict[str, str] = {
    "basketball_nba": "NBA",
    "basketball_ncaab": "NCAAB",
    "basketball_wnba": "WNBA",
    "americanfootball_nfl": "NFL",
    "americanfootball_ncaaf": "NCAAF",
    "icehockey_nhl": "NHL",
    "baseball_mlb": "MLB",
    "soccer_epl": "EPL",
    "soccer_italy_serie_a": "Serie A",
    "soccer_spain_la_liga": "La Liga",
    "soccer_germany_bundesliga": "Bundesliga",
    "soccer_france_ligue_one": "Ligue 1",
    "soccer_uefa_champs_league": "UCL",
    "mma_mixed_martial_arts": "MMA",
    "boxing_boxing": "Boxing",
}

_cache: Dict[str, tuple] = {}
_CACHE_TTL = 60  # 1 minute cache — live odds change fast


def _get(url: str, params: Optional[Dict] = None, timeout: int = 15) -> Optional[dict]:
    """GET with basic error handling. Returns None on failure."""
    try:
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "StatScout/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
            return None
    except Exception:
        return None


def _normalize_team_name(name: str) -> str:
    """Normalize team names for matching."""
    return name.strip().lower().replace(" fc", "").replace(" cf", "").replace(" sc", "")


def fetch_live_odds(sport: str, use_cache: bool = True) -> List[dict]:
    """Fetch live in-play odds for a statscout sport from ParlayAPI.

    Returns list of dicts with keys: event_id, home_team, away_team,
    sport, commence_time, market, side, price, point, book ("parlayapi"),
    snapshot_type ("live").
    """
    now = time.time()
    if use_cache and sport in _cache:
        ts, data = _cache[sport]
        if now - ts < _CACHE_TTL:
            return data

    sport_slug = SPORT_MAP.get(sport)
    if not sport_slug:
        return []

    # ParlayAPI uses an API key from env; free tier available without card
    api_key = os.environ.get("PARLAYAPI_API_KEY", "")
    params: Dict[str, str] = {"sport": sport_slug}
    if api_key:
        params["api_key"] = api_key

    data = _get(PARLAYAPI_BASE, params=params, timeout=15)
    if data is None:
        return []

    results: List[dict] = []
    events = data.get("events", data if isinstance(data, list) else [])
    for ev in events:
        event_id = str(ev.get("id", ev.get("event_id", "")))
        home = ev.get("home_team", ev.get("homeTeam", ""))
        away = ev.get("away_team", ev.get("awayTeam", ""))
        commence = ev.get("commence_time", ev.get("startTime", ev.get("start_time", "")))
        markets = ev.get("markets", ev.get("odds", []))
        for mkt in markets:
            market_type = mkt.get("market", mkt.get("type", ""))
            # Normalize market type to statscout naming
            if market_type in ("moneyline", "h2h"):
                statscout_mkt = "h2h"
            elif market_type in ("spread", "spreads"):
                statscout_mkt = "spreads"
            elif market_type in ("total", "totals", "over_under"):
                statscout_mkt = "totals"
            else:
                continue
            for outcome in mkt.get("outcomes", mkt.get("selections", [])):
                side = outcome.get("name", outcome.get("side", ""))
                price = outcome.get("price", outcome.get("odds", outcome.get("decimal", 0)))
                point = outcome.get("point", outcome.get("handicap", outcome.get("line", None)))
                results.append({
                    "event_id": event_id,
                    "home_team": home,
                    "away_team": away,
                    "sport": sport,
                    "commence_time": commence,
                    "market": statscout_mkt,
                    "side": side,
                    "price": price,
                    "point": point,
                    "book": "parlayapi",
                    "snapshot_type": "live",
                })

    if use_cache:
        _cache[sport] = (now, results)
    return results


def write_live_odds_to_db(db, sport: str, use_cache: bool = True) -> int:
    """Fetch live odds for a sport and write to odds_snapshots table.
    Uses book key 'parlayapi:live' so odds_history tracking works.
    """
    from . import odds as _oddsmod

    odds_list = fetch_live_odds(sport, use_cache=use_cache)
    if not odds_list:
        return 0

    count = 0
    for o in odds_list:
        try:
            _oddsmod.log_odds_snapshot(
                db,
                event_id=o["event_id"],
                home_team=o["home_team"],
                away_team=o["away_team"],
                sport=o["sport"],
                commence_time=o["commence_time"],
                market=o["market"],
                side=o["side"],
                price=o["price"],
                point=o.get("point"),
                book=f"{o['book']}:live",
                snapshot_type=o["snapshot_type"],
            )
            count += 1
        except Exception:
            continue
    return count


if __name__ == "__main__":
    print("Testing ParlayAPI free live odds fetch...")
    result = fetch_live_odds("basketball_nba")
    print(f"Result: {len(result)} live odds for NBA")
    for r in result[:5]:
        print(f"  {r['away_team']} @ {r['home_team']} {r['market']} {r['side']} {r['price']} [{r['book']}]")
