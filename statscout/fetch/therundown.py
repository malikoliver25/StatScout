"""TheRundown free odds fetcher — keyless public endpoint, no API key required.

Provides prematch moneyline/spread/total from DraftKings, BetMGM, FanDuel with
10-minute delay. Used as a fallback when the Odds API quota is exhausted.

Sport ID mapping (TheRundown -> statscout):
  1 = NCAAF (americanfootball_ncaaf)
  2 = NFL (americanfootball_nfl)
  4 = NBA (basketball_nba)
  5 = NCAAB (basketball_ncaab)
  6 = NHL (icehockey_nhl)
  11 = EPL (soccer_epl)
  13 = Bundesliga (soccer_germany_bundesliga)
  14 = La Liga (soccer_spain_la_liga)
  15 = Serie A (soccer_italy_serie_a)

Book affiliate IDs:
  19 = DraftKings
  22 = BetMGM
  23 = FanDuel
"""
import json
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

BASE = "https://api.therundown.io/api/v2/public/odds"

# TheRundown sport ID -> statscout sport key
SPORT_MAP: Dict[int, str] = {
    1: "americanfootball_ncaaf",
    2: "americanfootball_nfl",
    4: "basketball_nba",
    5: "basketball_ncaab",
    6: "icehockey_nhl",
    11: "soccer_epl",
    13: "soccer_germany_bundesliga",
    14: "soccer_spain_la_liga",
    15: "soccer_italy_serie_a",
}

# Reverse map: statscout sport -> TheRundown sport ID
SPORT_TO_ID: Dict[str, int] = {v: k for k, v in SPORT_MAP.items()}

# Book affiliate ID -> statscout book key
BOOK_MAP: Dict[int, str] = {
    19: "draftkings",
    22: "betmgm",
    23: "fanduel",
}

# TheRundown market name -> statscout market key
MARKET_MAP: Dict[str, str] = {
    "moneyline": "h2h",
    "handicap": "spreads",
    "totals": "totals",
    # in-play variants (used for live games)
    "moneyline_in_play": "h2h",
    "handicap_in_play": "spreads",
    "totals_in_play": "totals",
}

_cache: Dict[Tuple[int, str], Tuple[float, list]] = {}
_CACHE_TTL = 300  # 5 minutes — TheRundown has 10-min delay anyway


def _get(url: str, timeout: int = 20) -> Optional[dict]:
    """GET with basic error handling. Returns None on failure."""
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "statscout/1.0 (fallback-odds)",
            "Accept": "application/json",
        })
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None


def fetch_sport(sport_id: int, use_cache: bool = True) -> List[dict]:
    """Fetch all events for a TheRundown sport ID. Returns raw event list."""
    cache_key = (sport_id, "events")
    now = time.time()
    if use_cache and cache_key in _cache:
        ts, data = _cache[cache_key]
        if now - ts < _CACHE_TTL:
            return data

    data = _get(f"{BASE}/{sport_id}")
    if not data or "events" not in data:
        return []

    events = data["events"]
    _cache[cache_key] = (now, events)
    return events


def _parse_price(price_dict: dict, book_id: int) -> Optional[dict]:
    """Extract price for a specific book from a line's prices dict."""
    book_str = str(book_id)
    if book_str not in price_dict:
        return None
    p = price_dict[book_str]
    return {
        "price": p.get("price"),
        "price_delta": p.get("price_delta"),
        "is_main_line": p.get("is_main_line", False),
        "updated_at": p.get("updated_at"),
    }


def parse_event(ev: dict, sport: str) -> Optional[dict]:
    """Parse a TheRundown event into statscout-compatible format.

    Returns dict with: event_id, sport, home_team, away_team, commence_time,
    and markets dict: {market_key: {outcome: {price, point, bookmaker}}}
    """
    teams = ev.get("teams", [])
    home_team = away_team = ""
    for t in teams:
        name = f"{t.get('name', '')} {t.get('mascot', '')}".strip()
        if t.get("is_home"):
            home_team = name
        elif t.get("is_away"):
            away_team = name

    # Fallback: use first two team names
    if not home_team and len(teams) >= 2:
        home_team = f"{teams[1].get('name', '')} {teams[1].get('mascot', '')}".strip()
        away_team = f"{teams[0].get('name', '')} {teams[0].get('mascot', '')}".strip()

    # markets: {market_key: {outcome: [ {price, point, bookmaker, price_delta}, ... ]}}
    # Each outcome holds ALL books that priced it (not just the last writer), so the
    # Odds-API-compatible builder can give each book its full market set.
    markets: Dict[str, Dict[str, List[dict]]] = {}

    for mkt in ev.get("markets", []):
        mkt_name = mkt.get("name", "")
        mkt_key = MARKET_MAP.get(mkt_name)
        if not mkt_key:
            continue  # skip unknown markets (futures, halves, etc.)

        for participant in mkt.get("participants", []):
            p_type = participant.get("type", "")
            p_name = participant.get("name", "")

            # Determine outcome name
            if p_type in ("TYPE_TEAM", "TYPE_RESULT"):
                outcome = p_name
            else:
                continue

            for line in participant.get("lines", []):
                point = line.get("value")
                prices = line.get("prices", {})

                for book_id_str, price_data in prices.items():
                    try:
                        book_id = int(book_id_str)
                    except (ValueError, TypeError):
                        continue

                    book_key = BOOK_MAP.get(book_id)
                    if not book_key:
                        continue  # skip unknown books

                    price = price_data.get("price")
                    if price is None:
                        continue

                    markets.setdefault(mkt_key, {}).setdefault(outcome, []).append({
                        "price": price,
                        "point": point,
                        "bookmaker": book_key,
                        "price_delta": price_data.get("price_delta"),
                    })

    if not markets:
        return None

    return {
        "event_id": ev.get("event_id", ""),
        "sport": sport,
        "home_team": home_team,
        "away_team": away_team,
        "commence_time": ev.get("event_date", ""),
        "markets": markets,
        "status": ev.get("score", {}).get("event_status", ""),
    }


def fetch_sport_events(sport: str, use_cache: bool = True) -> List[dict]:
    """Fetch and parse all events for a statscout sport key.

    Returns list of parsed event dicts compatible with the statscout pipeline.
    """
    sport_id = SPORT_TO_ID.get(sport)
    if not sport_id:
        return []

    raw_events = fetch_sport(sport_id, use_cache=use_cache)
    parsed = []
    for ev in raw_events:
        p = parse_event(ev, sport)
        if p:
            parsed.append(p)
    return parsed


def write_to_db(db, sport: str, events: List[dict]) -> int:
    """Write TheRundown events to odds_snapshots and games tables.

    Returns number of snapshots written.
    """
    from .. import db as dbmod

    count = 0
    for ev in events:
        event_id = ev.get("event_id", "")
        if not event_id:
            continue

        # Upsert game
        dbmod.upsert_game(
            db,
            event_id,
            sport,
            ev.get("home_team", ""),
            ev.get("away_team", ""),
            ev.get("commence_time", ""),
            "",  # venue not provided by TheRundown
        )

        # Write snapshots for each market/outcome/book (each outcome has a list of book prices)
        commence = ev.get("commence_time", "")
        for mkt_key, outcomes in ev.get("markets", {}).items():
            for outcome, book_list in outcomes.items():
                for data in book_list:  # now a list of {price, point, bookmaker, price_delta}
                    dbmod.log_snapshot(
                        db,
                        event_id,
                        sport,
                        data.get("bookmaker", "unknown"),
                        mkt_key,
                        outcome,
                        data.get("price"),
                        data.get("point"),
                        data.get("updated_at", ""),
                        commence,
                    )
                    count += 1

    dbmod.commit(db)
    return count


def fetch_and_write(db, sport: str, use_cache: bool = True) -> int:
    """Fetch TheRundown odds for a sport and write to DB.

    Convenience function: fetch + parse + write in one call.
    Returns number of snapshots written.
    """
    events = fetch_sport_events(sport, use_cache=use_cache)
    if not events:
        return 0
    return write_to_db(db, sport, events)


def fetch_live_events_compatible(db, sport: str, bookmakers: str = "", markets: tuple = ("spreads",), budget: int = 15, credits: int = 3, **kwargs) -> List[dict]:
    """Fetch TheRundown LIVE in-play odds and return in Odds API compatible format.

    TheRundown's public endpoint includes in-play markets (moneyline_in_play,
    handicap_in_play, totals_in_play) for games currently in progress. This filters
    to only in-play games and returns them in the format odds_api.live_odds() uses.

    Args:
        db: Database connection
        sport: statscout sport key (e.g., "basketball_nba")
        bookmakers: Comma-separated book keys (ignored — TheRundown has DK/FD/MGM)
        markets: Tuple of market keys (ignored — filters to spreads for compatibility)
        budget: Ignored (TheRundown is free, no quota)
        credits: Ignored

    Returns:
        List of in-play event dicts in Odds API live_odds format:
        [{id, home_team, away_team, commence_time, bookmakers: [...], live: True}]
    """
    sport_id = SPORT_TO_ID.get(sport)
    if not sport_id:
        return []

    # Honor the 5-min cache: the slate fetch seconds/minutes earlier already pulled this
    # sport's payload (which includes in-play markets), so a fresh GET here is pure latency.
    raw_events = fetch_sport(sport_id, use_cache=True)
    compatible = []
    parsed_live = []

    for ev in raw_events:
        # Filter to in-play games only
        status = ev.get("score", {}).get("event_status", "")
        if status not in ("STATUS_IN_PROGRESS", "STATUS_END_PERIOD"):
            continue

        # Parse with in-play markets
        parsed = parse_event(ev, sport)
        if not parsed:
            continue

        # Mark as live
        parsed["live"] = True
        parsed["_from_live_call"] = True
        parsed_live.append(parsed)

        # Build Odds API compatible format
        bookmakers_list = []
        book_markets: Dict[str, Dict[str, List[dict]]] = {}

        for mkt_key, outcomes in parsed.get("markets", {}).items():
            # For live, TheRundown returns in-play markets which parse_event maps to
            # h2h/spreads/totals via MARKET_MAP. Filter to spreads for compatibility
            # with the paid path (which is spreads-only for live).
            if markets and mkt_key not in markets:
                continue
            for outcome, book_list in outcomes.items():
                for data in book_list:
                    book = data.get("bookmaker", "unknown")
                    if book not in book_markets:
                        book_markets[book] = {}
                    if mkt_key not in book_markets[book]:
                        book_markets[book][mkt_key] = []
                    book_markets[book][mkt_key].append({
                        "name": outcome,
                        "price": data.get("price"),
                        "point": data.get("point"),
                    })

        for book_key, mkts in book_markets.items():
            bm = {"key": book_key, "markets": []}
            for mkt_key, outcomes in mkts.items():
                bm["markets"].append({
                    "key": mkt_key,
                    "last_update": "",
                    "outcomes": outcomes,
                })
            bookmakers_list.append(bm)

        compatible.append({
            "id": parsed.get("event_id", ""),
            "sport": sport,
            "home_team": parsed.get("home_team", ""),
            "away_team": parsed.get("away_team", ""),
            "commence_time": parsed.get("commence_time", ""),
            "bookmakers": bookmakers_list,
            "live": True,
            "_from_live_call": True,
        })

    # Write to DB for snapshot tracking — reuse the already-parsed live events
    # (write_to_db expects {mkt: {outcome: [books]}}; re-parsing here doubled the work).
    if compatible:
        write_to_db(db, sport, parsed_live)

    return compatible


def get_all_sports_status() -> Dict[str, int]:
    """Check which sports have events available. Returns {sport: event_count}."""
    status = {}
    for sport_id, sport in SPORT_MAP.items():
        events = fetch_sport(sport_id, use_cache=False)
        status[sport] = len(events)
    return status


def fetch_events_compatible(db, sport: str, bookmakers: str = "", markets: tuple = ("h2h", "spreads", "totals"), budget: int = 15, **kwargs) -> List[dict]:
    """Fetch TheRundown odds and return in Odds API compatible format.

    This function mimics odds_api.events() but uses TheRundown's free endpoint.
    It writes to the DB and returns data in the same format as the Odds API.

    Args:
        db: Database connection
        sport: statscout sport key (e.g., "basketball_nba")
        bookmakers: Comma-separated book keys (ignored — TheRundown has DK/FD/MGM)
        markets: Tuple of market keys (ignored — TheRundown has h2h/spreads/totals)
        budget: Ignored (TheRundown is free, no quota)

    Returns:
        List of event dicts in Odds API format:
        [{id, home_team, away_team, commence_time, bookmakers: [{key, markets: [...]}]}]
    """
    # Single fetch: parse once, write snapshots from that parse, convert from the same
    # list. (Previously fetch_and_write + a second fetch_sport_events re-fetched/re-parsed.)
    events = fetch_sport_events(sport)
    if events:
        write_to_db(db, sport, events)

    # Convert to Odds API compatible format
    compatible = []
    for ev in events:
        # Skip finished games
        if ev.get("status") == "STATUS_FINAL":
            continue

        bookmakers_list = []
        # Group outcomes by bookmaker (each outcome is now a list of book prices)
        book_markets: Dict[str, Dict[str, List[dict]]] = {}

        for mkt_key, outcomes in ev.get("markets", {}).items():
            for outcome, book_list in outcomes.items():
                for data in book_list:  # list of {price, point, bookmaker, price_delta}
                    book = data.get("bookmaker", "unknown")
                    if book not in book_markets:
                        book_markets[book] = {}
                    if mkt_key not in book_markets[book]:
                        book_markets[book][mkt_key] = []

                    book_markets[book][mkt_key].append({
                        "name": outcome,
                        "price": data.get("price"),
                        "point": data.get("point"),
                    })

        # Build bookmakers list
        for book_key, mkts in book_markets.items():
            bm = {"key": book_key, "markets": []}
            for mkt_key, outcomes in mkts.items():
                bm["markets"].append({
                    "key": mkt_key,
                    "last_update": "",  # TheRundown doesn't provide this
                    "outcomes": outcomes,
                })
            bookmakers_list.append(bm)

        compatible.append({
            "id": ev.get("event_id", ""),
            "sport": sport,
            "home_team": ev.get("home_team", ""),
            "away_team": ev.get("away_team", ""),
            "commence_time": ev.get("commence_time", ""),
            "bookmakers": bookmakers_list,
        })

    return compatible


if __name__ == "__main__":
    # Quick test: fetch NBA and print summary
    print("Fetching TheRundown free odds...")
    status = get_all_sports_status()
    for sport, count in sorted(status.items()):
        print(f"  {sport}: {count} events")

    print("\nFetching NBA events...")
    events = fetch_sport_events("basketball_nba")
    for ev in events[:3]:
        print(f"\n{ev['away_team']} @ {ev['home_team']}")
        print(f"  commence: {ev['commence_time']}")
        for mkt, outcomes in ev.get("markets", {}).items():
            print(f"  {mkt}: {len(outcomes)} outcomes")
            for outcome, book_list in list(outcomes.items())[:2]:
                for data in book_list[:2]:
                    print(f"    {outcome}: {data['price']} ({data['bookmaker']}) point={data.get('point')}")