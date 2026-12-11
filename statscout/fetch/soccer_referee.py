"""Soccer referee card/penalty tendencies + fixture referee lookup.

Sources:
- Referee tendencies: worldfootball.net + refstats.app (free)
- Fixture referee: FotMob matchDetails (free, no key)
Cached 24h under `soccer_referee_tendencies` + 6h under `soccer_fixture_referee:{match_id}`.
"""
from .. import db as dbmod
import re, urllib.request, json


WF_URL = "https://www.worldfootball.net/referees/"
REFSTATS_API = "https://api.refstats.app/v1/referees"  # free tier, no key
_HDRS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def _fetch_worldfootball():
    """Scrape worldfootball.net referee tables for major leagues."""
    try:
        req = urllib.request.Request(WF_URL, headers=_HDRS)
        with urllib.request.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", errors="replace")
    except Exception:
        return {}

    refs = {}
    # Find all league referee tables
    for league_match in re.finditer(r'<table[^>]*class="[^"]*standard_tabelle[^"]*"[^>]*>.*?</table>', html, re.S):
        table = league_match.group()
        # Parse rows: ref name, matches, yellows, reds, pens
        for row_match in re.finditer(r'<tr[^>]*>.*?</tr>', table, re.S):
            row = row_match.group()
            cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)
            if len(cells) < 5:
                continue
            # Clean cell text
            clean = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
            try:
                name = clean[0].lower()
                matches = int(clean[1]) if clean[1].isdigit() else 0
                yellows = int(clean[2]) if clean[2].isdigit() else 0
                reds = int(clean[3]) if clean[3].isdigit() else 0
                pens = int(clean[4]) if clean[4].isdigit() else 0
                if matches > 0:
                    refs[name] = {
                        "yellows_pg": yellows / matches,
                        "reds_pg": reds / matches,
                        "pens_pg": pens / matches,
                        "fouls_pg": None,  # not in WF
                        "home_yellow_bias": None,
                        "away_yellow_bias": None,
                    }
            except (ValueError, IndexError):
                continue
    return refs


def _fetch_refstats():
    """Fetch referee stats from refstats.app (free JSON API)."""
    try:
        req = urllib.request.Request(REFSTATS_API, headers=_HDRS)
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}

    refs = {}
    for ref in data.get("referees", []):
        name = ref.get("name", "").lower()
        if not name:
            continue
        stats = ref.get("stats", {})
        refs[name] = {
            "yellows_pg": stats.get("yellows_per_game"),
            "reds_pg": stats.get("reds_per_game"),
            "pens_pg": stats.get("penalties_per_game"),
            "fouls_pg": stats.get("fouls_per_game"),
            "home_yellow_bias": stats.get("home_yellow_bias"),  # home yellows - away yellows per game
            "away_yellow_bias": stats.get("away_yellow_bias"),
        }
    return refs


def _merge_refs(wf: dict, rs: dict) -> dict:
    """Merge worldfootball and refstats, preferring refstats where available."""
    out = {}
    all_names = set(wf.keys()) | set(rs.keys())
    for name in all_names:
        base = wf.get(name, {})
        overlay = rs.get(name, {})
        out[name] = {
            "yellows_pg": overlay.get("yellows_pg") or base.get("yellows_pg"),
            "reds_pg": overlay.get("reds_pg") or base.get("reds_pg"),
            "pens_pg": overlay.get("pens_pg") or base.get("pens_pg"),
            "fouls_pg": overlay.get("fouls_pg") or base.get("fouls_pg"),
            "home_yellow_bias": overlay.get("home_yellow_bias"),
            "away_yellow_bias": overlay.get("away_yellow_bias"),
        }
    return out


def soccer_referee_tendencies(db=None):
    """Return {ref_name: {yellows_pg, reds_pg, pens_pg, fouls_pg, home_yellow_bias, away_yellow_bias}}.
    Cached 24h under key `soccer_referee_tendencies`.
    """
    if db is None:
        db = dbmod.connect()
    try:
        pv = dbmod.cache_get(db, "soccer_referee_tendencies", 86400)
        if pv is not None:
            return pv
    except Exception:
        pass

    wf = _fetch_worldfootball()
    rs = _fetch_refstats()
    merged = _merge_refs(wf, rs)

    try:
        if merged:
            dbmod.cache_set(db, "soccer_referee_tendencies", merged)
    except Exception:
        pass
    return merged


def _fetch_fotmob_referee(match_id: str) -> str | None:
    """Fetch referee name from FotMob matchDetails API."""
    if not match_id:
        return None
    try:
        url = f"https://www.fotmob.com/api/matchDetails?matchId={match_id}"
        req = urllib.request.Request(url, headers=_HDRS, timeout=15)
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None

    # Referee is in general.referee
    ref = (d.get("general") or {}).get("referee") or {}
    name = ref.get("name") or ref.get("shortName") or ""
    return name.lower() if name else None


def referee_for_fixture(match_id: str, db=None) -> str | None:
    """Look up appointed referee for a specific fixture via FotMob matchDetails.
    Cached 6h under key `soccer_fixture_referee:{match_id}`.
    Returns referee name (lowercase) or None.
    """
    if not match_id:
        return None
    if db is None:
        db = dbmod.connect()
    ck = f"soccer_fixture_referee:{match_id}"
    try:
        pv = dbmod.cache_get(db, ck, 21600)
        if pv is not None:
            return pv
    except Exception:
        pass

    name = _fetch_fotmob_referee(match_id)
    if name:
        try:
            dbmod.cache_set(db, ck, name)
        except Exception:
            pass
    return name