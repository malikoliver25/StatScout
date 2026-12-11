"""NHL confirmed starting goalies - free JSON from dailyfaceoff.com __NEXT_DATA__.

Returns {team_abbr: {"name": str, "confirmed": bool, "confirmed_ts": float}}
Cached 1h under key `nhl_confirmed_goalies`.
Only Confirmed/Likely → confirmed=True; None/unconfirmed → False (never writes False to override).
"""
import json
import urllib.request
from .. import db as dbmod


URL = "https://www.dailyfaceoff.com/starting-goalies/"
_HDRS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

# Map dailyfaceoff team abbreviations to ESPN abbreviations (some differ: e.g., LAK -> LA, SJS -> SJ)
_TEAM_MAP = {
    "ANA": "ANA", "ARI": "ARI", "BOS": "BOS", "BUF": "BUF", "CGY": "CGY", "CAR": "CAR",
    "CHI": "CHI", "COL": "COL", "CBJ": "CBJ", "DAL": "DAL", "DET": "DET", "EDM": "EDM",
    "FLA": "FLA", "LAK": "LA", "MIN": "MIN", "MTL": "MTL", "NSH": "NSH", "NJD": "NJD",
    "NYI": "NYI", "NYR": "NYR", "OTT": "OTT", "PHI": "PHI", "PIT": "PIT", "SJS": "SJ",
    "SEA": "SEA", "STL": "STL", "TBL": "TB", "TOR": "TOR", "VAN": "VAN", "VGK": "VGK",
    "WPG": "WPG", "WSH": "WSH", "UTA": "UTA",
}


def _fetch_goalie_data():
    """Fetch and parse dailyfaceoff __NEXT_DATA__ JSON. Returns list of game dicts or [] on failure."""
    try:
        req = urllib.request.Request(URL, headers=_HDRS)
        with urllib.request.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    # Extract __NEXT_DATA__ script
    import re
    m = re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except Exception:
        return []

    page_props = data.get("props", {}).get("pageProps", {})
    goalie_data = page_props.get("data", [])
    if not isinstance(goalie_data, list):
        return []

    return goalie_data


def _map_team(abbr: str) -> str:
    """Map dailyfaceoff abbreviation to ESPN abbreviation."""
    return _TEAM_MAP.get(abbr.upper(), abbr.upper())


def _extract_confirmed_info(game: dict, side: str) -> dict | None:
    """Extract confirmed status and timestamp for one side. Returns None if no actionable data."""
    prefix = "home" if side == "home" else "away"
    strength = game.get(f"{prefix}NewsStrengthName")
    name = game.get(f"{prefix}GoalieName")
    if not name:
        return None

    # Confirmed/Likely → True; None/other → False (we only return True cases)
    if strength == "Confirmed":
        confirmed = True
    elif strength == "Likely":
        confirmed = True
    else:
        return None  # no actionable upgrade

    # Timestamp: newsCreatedAt is ISO string (e.g., "2026-12-10T15:41:01.143Z")
    ts_raw = game.get(f"{prefix}NewsCreatedAt")
    confirmed_ts = None
    if ts_raw is not None:
        try:
            from datetime import datetime, timezone
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            confirmed_ts = dt.timestamp()
        except (TypeError, ValueError):
            pass
    return {"name": name, "confirmed": confirmed, "confirmed_ts": confirmed_ts}


def fetch_nhl_confirmed_goalies() -> dict:
    """Fetch confirmed starting goalies keyed by ESPN team abbreviation.

    Returns {espn_team_abbr: {"name": str, "confirmed": bool, "confirmed_ts": float|None}}
    Only includes entries where DFO has Confirmed/Likely status.
    Cached 1h. Returns {} on failure.
    """
    ck = "nhl_confirmed_goalies"
    try:
        pv = dbmod.cache_get(dbmod.connect(), ck, 3600)
        if pv is not None:
            return pv
    except Exception:
        pass

    raw_games = _fetch_goalie_data()
    if not raw_games:
        return {}

    out = {}
    for game in raw_games:
        for side in ("home", "away"):
            info = _extract_confirmed_info(game, side)
            if info:
                dfo_abbr = game.get(f"{side}TeamAbbreviation", "")
                espn_abbr = _map_team(dfo_abbr)
                out[espn_abbr] = info

    try:
        if out:
            dbmod.cache_set(dbmod.connect(), ck, out)
    except Exception:
        pass
    return out