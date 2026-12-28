"""Free live player props fetcher using PropLine.

PropLine offers a free tier: 1,000 requests/day, no credit card.
Returns live player props — player over/under markets that can change
during live games (rest days, lineup changes, in-play adjustments).
Used as a secondary live props source for the fallback path.

Usage: fetch_live_props(sport) -> list of dicts in statscout prop format
       write_live_props_to_db(db, sport) -> int
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

PROPLINE_BASE = "https://api.prop-line.com/v1/props"

# PropLine sport -> statscout sport slug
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

# PropLine stat type -> statscout prop market
STAT_MAP: Dict[str, str] = {
    "points": "player_points",
    "rebounds": "player_rebounds",
    "assists": "player_assists",
    "steals": "player_steals",
    "blocks": "player_blocks",
    "threes": "player_threes",
    "turnovers": "player_turnovers",
    "fouls": "player_fouls",
    "double_doubles": "player_double_doubles",
    "triple_doubles": "player_triple_doubles",
    "passing_yards": "player_passing_yards",
    "rushing_yards": "player_rushing_yards",
    "receiving_yards": "player_receiving_yards",
    "passing_tds": "player_passing_tds",
    "rushing_tds": "player_rushing_tds",
    "receiving_tds": "player_receiving_tds",
    "goals": "player_goals",
    "shots": "player_shots",
    "shots_on_goal": "player_shots_on_goal",
    "saves": "player_saves",
    "corner_kicks": "player_corner_kicks",
    "fouls": "player_fouls",
}

_cache: Dict[str, tuple] = {}
_CACHE_TTL = 60  # 1 minute cache — live props change fast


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


def fetch_live_props(sport: str, use_cache: bool = True) -> List[dict]:
    """Fetch live player props for a statscout sport from PropLine.

    Returns list of dicts with keys: event_id, home_team, away_team,
    sport, commence_time, market, side, price, point, player_name,
    book ("propline"), snapshot_type ("live").
    """
    now = time.time()
    if use_cache and sport in _cache:
        ts, data = _cache[sport]
        if now - ts < _CACHE_TTL:
            return data

    sport_slug = SPORT_MAP.get(sport)
    if not sport_slug:
        return []

    api_key = os.environ.get("PROPLINE_API_KEY", "")
    params: Dict[str, str] = {"sport": sport_slug}
    if api_key:
        params["api_key"] = api_key

    data = _get(PROPLINE_BASE, params=params, timeout=15)
    if data is None:
        return []

    results: List[dict] = []
    props = data.get("props", data if isinstance(data, list) else [])
    for p in props:
        event_id = str(p.get("event_id", p.get("game_id", "")))
        home = p.get("home_team", p.get("homeTeam", ""))
        away = p.get("away_team", p.get("awayTeam", ""))
        commence = p.get("commence_time", p.get("startTime", p.get("start_time", "")))
        player = p.get("player_name", p.get("player", p.get("name", "")))
        stat_type = p.get("stat_type", p.get("market", p.get("type", "")))
        statscout_mkt = STAT_MAP.get(stat_type)
        if not statscout_mkt:
            continue
        side = p.get("side", p.get("bet_type", ""))
        price = p.get("price", p.get("odds", p.get("decimal", 0)))
        point = p.get("point", p.get("line", p.get("handicap", None)))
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
            "player_name": player,
            "book": "propline",
            "snapshot_type": "live",
        })

    if use_cache:
        _cache[sport] = (now, results)
    return results


def write_live_props_to_db(db, sport: str, use_cache: bool = True) -> int:
    """Fetch live props for a sport and write to odds_snapshots table.
    Uses book key 'propline:live' so odds_history tracking works.
    """
    from . import odds as _oddsmod

    props_list = fetch_live_props(sport, use_cache=use_cache)
    if not props_list:
        return 0

    count = 0
    for p in props_list:
        try:
            _oddsmod.log_odds_snapshot(
                db,
                event_id=p["event_id"],
                home_team=p["home_team"],
                away_team=p["away_team"],
                sport=p["sport"],
                commence_time=p["commence_time"],
                market=p["market"],
                side=p["side"],
                price=p["price"],
                point=p.get("point"),
                book=f"{p['book']}:live",
                snapshot_type=p["snapshot_type"],
            )
            count += 1
        except Exception:
            continue
    return count


if __name__ == "__main__":
    print("Testing PropLine free live props fetch...")
    result = fetch_live_props("basketball_nba")
    print(f"Result: {len(result)} live props for NBA")
    for r in result[:5]:
        print(f"  {r['player_name']} {r['market']} {r['side']} {r['point']} @ {r['price']} [{r['book']}]")
