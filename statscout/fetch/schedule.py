"""
Schedule and event matching utilities.
Extracted from main.py to break circular imports.
"""
import datetime
import json
import os
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple, Optional

from statscout.secrets import odds_api_keys
from statscout.fetch import odds as _odds
from statscout.fetch import espn as _e
from statscout.engine.utils import _days_back as _db_days, _map_days as _map_days, _normalize_team as _norm

# Per-run memos (cleared at start of each run)
_MATCH_ESPN_MEMO: Dict[Tuple[str, str], Tuple[Optional[str], Optional[str]]] = {}
_MATCH_ESPN_EV: Dict[Tuple[str, str], Dict] = {}
_SLATE_EVENTS: Dict[str, Dict[str, Dict]] = {}


def clear_memos() -> None:
    """Clear all per-run memos. Call at start of each run."""
    _MATCH_ESPN_MEMO.clear()
    _MATCH_ESPN_EV.clear()
    _SLATE_EVENTS.clear()


def set_slate_events(sport: str, events: list) -> None:
    """Store slate events for memoized lookup."""
    _SLATE_EVENTS[sport] = {e["id"]: e for e in events}


def get_slate_event(sport: str, odds_event_id: str) -> Optional[Dict]:
    """Get event from slate cache."""
    return _SLATE_EVENTS.get(sport, {}).get(odds_event_id)


def warm_match_espn_ev(sport: str) -> None:
    """Warm _MATCH_ESPN_EV for all events in the slate."""
    events = _SLATE_EVENTS.get(sport, {})
    for odds_event_id in events:
        match_espn_event(sport, odds_event_id)


def _free_event_today(sport: str) -> Optional[str]:
    """First upcoming (not started) Odds-API event id for a sport today, via the free
    /events endpoint (schedule only, no credits). Used to auto-fill blank watchlist
    event ids when the paid slate call was budget-skipped and the cache is stale."""
    if os.getenv("STATSCOUT_DRY_RUN") == "1":
        return None

    keys = odds_api_keys() or [_odds.ODDS_API_KEY]
    now = datetime.datetime.now(datetime.timezone.utc)

    for key in odds_api_keys() or [_odds.ODDS_API_KEY]:
        try:
            url = f"{_odds.BASE}/sports/{sport}/events?" + urllib.parse.urlencode(
                {"apiKey": key, "regions": "us"}
            )
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"}), timeout=12
            ) as r:
                sched = json.loads(r.read().decode())

            upcoming = [
                e for e in sched
                if e.get("commence_time")
                and datetime.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) > datetime.datetime.now(datetime.timezone.utc)
            ]
            if upcoming:
                upcoming.sort(key=lambda e: e["commence_time"])
                return upcoming[0]["id"]
        except Exception:
            continue
    return None


def match_espn_event(sport: str, odds_event_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Map an Odds-API hex event id to (espn_event_id, competition_id) by team names.
    Rotates Odds API keys so an exhausted key doesn't block the ESPN fallback.
    Memoized per run."""
    _k = (sport, odds_event_id)
    if _k in _MATCH_ESPN_MEMO:
        return _MATCH_ESPN_MEMO[_k]

    if os.getenv("STATSCOUT_DRY_RUN") == "1":
        _MATCH_ESPN_MEMO[_k] = (None, None)
        return None, None

    # Try slate cache first
    e = get_slate_event(sport, odds_event_id)
    if not e:
        # Fallback: raw /events call (costs quota)
        for key in odds_api_keys() or [_odds.ODDS_API_KEY]:
            try:
                url = f"{_odds.BASE}/sports/{sport}/events?" + urllib.parse.urlencode(
                    {"apiKey": key, "regions": "us"}
                )
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"}), timeout=12
                ) as r:
                    sched = json.loads(r.read().decode())
                e = next((x for x in sched if x["id"] == odds_event_id), None)
                if e:
                    break
            except Exception:
                continue

    if not e:
        # Fallback: parse team names from internal event IDs like
        # getodds_basketball_nba_New_Orleans_Pelicans_at_Toronto_Raptors
        if odds_event_id.startswith("getodds_"):
            _rest = odds_event_id[len("getodds_"):]
            # strip sport prefix (everything up to first team name is sport)
            # format: <sport>_<Away Team>_at_<Home Team> or <sport>_<Team1>_at_<Team2>
            _parts = _rest.split("_at_", 1)
            if len(_parts) == 2:
                _sport_prefix, _away_raw = _parts[0], _parts[1]
                # sport prefix is everything up to the first capitalized team word
                # find where team name starts (capital letter after lowercase or digit)
                import re as _re
                _m = _re.search(r"([A-Z])", _sport_prefix)
                if _m:
                    _away_team = _sport_prefix[_m.start():].replace("_", " ")
                    _home_team = _away_raw.replace("_", " ")
                    e = {"home_team": _home_team, "away_team": _away_team}
        if not e:
            _MATCH_ESPN_MEMO[_k] = (None, None)
            return None, None

    ht, at = e.get("home_team"), e.get("away_team")
    sb = _e.scoreboard(sport) or {}

    # Scan today + 2 back: ESPN slates the game on its local matchday
    sbs = [sb] + _map_days(_db_days(2, "%Y%m%d")[1:], lambda d: _e.scoreboard(sport, d) or {})

    ht_n, at_n = _norm(ht), _norm(at)
    for sb2 in sbs:
        for ev in sb2.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            names = {
                _norm(c.get("team", {}).get("displayName", ""))
                for c in comp.get("competitors", [])
            }
            if ht_n in names and at_n in names:
                _r = (ev.get("id"), comp.get("id"))
                _MATCH_ESPN_MEMO[_k] = _r
                _MATCH_ESPN_EV[_k] = ev
                return _r

    _MATCH_ESPN_MEMO[_k] = (None, None)
    return None, None


def get_matched_espn_event(sport: str, odds_event_id: str) -> Optional[Dict]:
    """Get the matched ESPN event dict for venue/season/date wiring."""
    _k = (sport, odds_event_id)
    if _k in _MATCH_ESPN_EV:
        return _MATCH_ESPN_EV[_k]
    # Trigger matching if not done
    match_espn_event(sport, odds_event_id)
    return _MATCH_ESPN_EV.get(_k)


def get_schedule(sport: str, days_ahead: int = 14) -> List[Dict]:
    """Fetch upcoming game schedule for a sport using free sources.
    Returns list of games with event_id, home_team, away_team, commence_time.
    """
    import json
    import datetime
    import urllib.request
    import urllib.parse
    from ..secrets import odds_api_keys
    from ..fetch import odds as _odds
    
    try:
        keys = odds_api_keys() or [_odds.ODDS_API_KEY]
        now = datetime.datetime.now(datetime.timezone.utc)
        end_date = now + datetime.timedelta(days=days_ahead)
        
        for key in keys:
            try:
                url = f"{_odds.BASE}/sports/{sport}/events?" + urllib.parse.urlencode({
                    "apiKey": key,
                    "regions": "us",
                    "dateFormat": "iso"
                })
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"}), timeout=15
                ) as r:
                    sched = json.loads(r.read().decode())
                
                games = []
                for e in sched:
                    ct = e.get("commence_time")
                    if not ct:
                        continue
                    ct_dt = datetime.datetime.fromisoformat(ct.replace("Z", "+00:00"))
                    if ct_dt < datetime.datetime.now(datetime.timezone.utc):
                        continue
                    if ct_dt > end_date:
                        continue
                    
                    games.append({
                        "id": e.get("id"),
                        "home_team": e.get("home_team", ""),
                        "away_team": e.get("away_team", ""),
                        "commence_time": ct,
                        "sport": sport,
                    })
                
                return games
            except Exception:
                continue
        
        return []
    except Exception as e:
        print(f"[schedule] get_schedule error for {sport}: {e}")
        return []