"""GetOdds free player props fetcher — keyless JSON downloads, no API key required.

Provides player prop lines with proper Over/Under sides from multiple sportsbooks
(FanDuel, BetRivers, PrizePicks, Underdog, Pinnacle, Novig). Updated every 5 minutes.

License: Free to use with attribution "Data: getoddsapi.com" and link to
https://getoddsapi.com/player-props-today

Data source: https://getoddsapi.com/player-props-today/data/{sport}.json
"""
import json
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

BASE = "https://getoddsapi.com/player-props-today/data"

# Statscout sport -> GetOdds sport slug
SPORT_MAP: Dict[str, str] = {
    "basketball_nba": "nba",
    "americanfootball_nfl": "nfl",
    "icehockey_nhl": "nhl",
    "basketball_ncaab": "ncaab",  # may not exist
    "americanfootball_ncaaf": "ncaaf",  # may not exist
}

# GetOdds stat -> statscout prop market
STAT_MAP: Dict[str, str] = {
    "pts": "player_points",
    "reb": "player_rebounds",
    "ast": "player_assists",
    "pr": "player_points_rebounds",
    "pa": "player_points_assists",
    "pra": "player_points_rebounds_assists",
    "3pm": "player_threes_made",
    "stl": "player_steals",
    "blk": "player_blocks",
    "pass_yds": "player_pass_yds",
    "rush_yds": "player_rush_yds",
    "rec_yds": "player_receiving_yds",
    "rec": "player_receptions",
    "anytime_td": "player_anytime_td",
    "goals": "player_goals",
    "saves": "player_total_saves",
    "shots": "player_shots_on_goal",
}

_cache: Dict[str, tuple] = {}
_CACHE_TTL = 300  # 5 minutes — matches GetOdds update frequency


def _get(url: str, timeout: int = 20) -> Optional[dict]:
    """GET with basic error handling. Returns None on failure."""
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "statscout/1.0 (fallback-props)",
            "Accept": "application/json",
        })
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None


def fetch_sport_props(sport: str, use_cache: bool = True) -> List[dict]:
    """Fetch GetOdds props for a statscout sport.

    Returns list of prop dicts in statscout-compatible format:
    [{player, market, point, price_over, price_under, event, team, stat_label, book}]
    """
    sport_slug = SPORT_MAP.get(sport)
    if not sport_slug:
        return []

    cache_key = f"getodds_props:{sport_slug}"
    now = time.time()
    if use_cache and cache_key in _cache:
        ts, data = _cache[cache_key]
        if now - ts < _CACHE_TTL:
            return data

    data = _get(f"{BASE}/{sport_slug}.json")
    if not data or "boards" not in data:
        return []

    boards = data["boards"]
    if not boards:
        return []

    board = boards[0]
    rows = board.get("rows", [])

    props = []
    for row in rows:
        player = row.get("player")
        if not player:
            continue

        stat = row.get("stat", "")
        market = STAT_MAP.get(stat, f"player_{stat}")
        event = row.get("event", "")
        team = row.get("team", "")
        stat_label = row.get("stat_label", stat)

        # Find best over/under prices across books
        best_over_book = row.get("best_over_book")
        best_over_price = row.get("best_over_price")
        best_under_book = row.get("best_under_book")
        best_under_price = row.get("best_under_price")
        median_line = row.get("sportsbook_median_line") or row.get("fanduel_line")

        if best_over_price is None or best_under_price is None:
            continue  # no O/U prices — skip

        # Use the line from the best_over book (or median)
        line = median_line
        if best_over_book == "fanduel":
            line = row.get("fanduel_line", line)
        elif best_over_book == "betrivers":
            line = row.get("betrivers_line", line)

        if line is None:
            continue

        props.append({
            "player": player,
            "market": market,
            "point": float(line),
            "price_over": int(best_over_price),
            "price_under": int(best_under_price),
            "event": event,
            "team": team,
            "stat_label": stat_label,
            "book_over": best_over_book,
            "book_under": best_under_book,
            "sport": sport,
        })

    _cache[cache_key] = (now, props)
    return props


def match_props_for_event(props: List[dict], home_team: str = "", away_team: str = "") -> List[dict]:
    """Filter GetOdds props to one game by team names in the `event` string
    (e.g. "Los Angeles Lakers @ Boston Celtics"). A prop matches when ANY of the
    game's teams appears in its event string — one team name is enough to
    attribute the prop to this game. Returns [] when no teams are given (caller
    decides the fallback) or nothing matches."""
    teams = [t.strip() for t in (home_team or "", away_team or "") if t and t.strip()]
    if not teams or not props:
        return []
    return [p for p in props if any(t in (p.get("event") or "") for t in teams)]


def write_props_to_db(db, props: List[dict]) -> int:
    """Write GetOdds props to odds_snapshots table in statscout format.

    Each prop becomes TWO snapshots: Over and Under sides.
    Returns number of snapshots written.
    """
    from .. import db as dbmod

    count = 0
    for prop in props:
        event = prop.get("event", "")
        if not event:
            continue

        # Use event string as event_id (GetOdds doesn't provide ESPN event IDs)
        # This is a fallback identifier — the pipeline will match by team names
        event_id = f"getodds_{event.replace(' ', '_').replace('@', 'at')}"

        sport = prop.get("sport", "")
        market = prop.get("market", "")
        point = prop.get("point")
        player = prop.get("player", "")
        commence = prop.get("starts_at", "")

        # Write Over snapshot
        dbmod.log_snapshot(
            db,
            event_id,
            sport,
            prop.get("book_over", "fanduel"),
            market,
            f"{player} Over",
            prop.get("price_over"),
            point,
            prop.get("updated_at", ""),
            commence,
        )
        count += 1

        # Write Under snapshot
        dbmod.log_snapshot(
            db,
            event_id,
            sport,
            prop.get("book_under", "fanduel"),
            market,
            f"{player} Under",
            prop.get("price_under"),
            point,
            prop.get("updated_at", ""),
            commence,
        )
        count += 1

    dbmod.commit(db)
    return count


def fetch_and_write_props(db, sport: str, use_cache: bool = True) -> int:
    """Fetch GetOdds props for a sport and write to DB.

    Convenience function: fetch + write in one call.
    Returns number of snapshots written.
    """
    props = fetch_sport_props(sport, use_cache=use_cache)
    if not props:
        return 0
    return write_props_to_db(db, props)


def get_available_sports() -> List[str]:
    """Check which sports have GetOdds props available."""
    available = []
    for sport, slug in SPORT_MAP.items():
        data = _get(f"{BASE}/{slug}.json")
        if data and "boards" in data and data["boards"]:
            available.append(sport)
    return available


if __name__ == "__main__":
    # Quick test: fetch NBA props and print summary
    print("Fetching GetOdds free props...")

    available = get_available_sports()
    print(f"Available sports: {available}")

    print("\nFetching NBA props...")
    props = fetch_sport_props("basketball_nba")
    print(f"NBA props: {len(props)}")

    if props:
        print("\nSample props:")
        for prop in props[:5]:
            print(f"  {prop['player']} {prop['stat_label']} {prop['point']} "
                  f"O{prop['price_over']}/U{prop['price_under']} [{prop['event']}]")