"""MLB park factors — free CSV from Signal Labs (signallabsports.com/data/park-factors).
Keyed by ESPN team abbreviation, value = runs factor vs league average (1.00 = neutral).
12h cache via statscout db cache_get/cache_set with key `mlb_park_factors`.
"""
from .. import db as dbmod
from ..fetch import espn as _espn
import csv, io, os, time

_CSV_URLS = (
    # Signal Labs free park factors CSV (published static; login not required for the CSV link)
    "https://signallabsports.com/data/park-factors.csv",
)


def _fetch_park_factors():
    import urllib.request
    last_err = None
    for url in _CSV_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "statscout-park-factors"})
            with urllib.request.urlopen(req, timeout=15) as r:
                text = r.read().decode("utf-8", errors="replace")
            out = {}
            for row in csv.DictReader(io.StringIO(text)):
                team = (row.get("team") or row.get("Team") or "").strip()
                factor = row.get("factor") or row.get("park_factor") or row.get("run_factor") or row.get("Runs")
                if not team or factor is None:
                    continue
                try:
                    f = float(factor)
                except (TypeError, ValueError):
                    continue
                if f <= 0:
                    continue
                # normalise key to ESPN abbreviation where possible
                out[_norm_team(team)] = f
            if out:
                return out
        except Exception as e:
            last_err = e
    return {}


def _norm_team(name):
    """Best-effort map of a team name/abbr to ESPN abbreviation using ESPN teams."""
    name = (name or "").strip()
    if not name:
        return name
    try:
        teams = _espn.teams("baseball_mlb", limit=40) or []
    except Exception:
        teams = []
    abbr_by_name = {}
    abbr_by_abbr = {}
    for t in teams:
        tm = (t.get("team") or {})
        disp = tm.get("displayName") or ""
        ab = tm.get("abbreviation") or ""
        n = disp.strip()
        if n:
            abbr_by_name[n.lower()] = ab
            abbr_by_name[n.split()[-1].lower()] = ab  # mascot-only
        if ab:
            abbr_by_abbr[ab.upper()] = ab.upper()
    key = name.lower()
    if key in abbr_by_name:
        return abbr_by_name[key]
    if name.upper() in abbr_by_abbr:
        return name.upper()
    # mascot-only fallback
    return name


def mlb_park_factors(db=None):
    """Return {espn_abbr: factor}. Cached 12h under key `mlb_park_factors`."""
    if db is None:
        db = dbmod.connect()
    try:
        pv = dbmod.cache_get(db, "mlb_park_factors", 43200)
        if pv is not None:
            return pv
    except Exception:
        pass
    out = _fetch_park_factors()
    try:
        if out:
            dbmod.cache_set(db, "mlb_park_factors", out)
    except Exception:
        pass
    return out
