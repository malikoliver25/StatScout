"""Public betting percentage provider.

Free tier: read from local JSON file (statscout/public_betting.json) that you
manually update from free sources (Action Network tweet screenshots, etc.).

Paid upgrade: replace _fetch_public_pct() with a real API call
(Action Network, VSIN, Covers all charge for public % data).

Returns dict: {event_id: {"home": pct, "away": pct}} where pct is 0.0-1.0
representing % of public bets on that side.
"""
import json
import os

PUBLIC_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "public_betting.json")


def load_public_pct() -> dict:
    """Load public betting percentages from local JSON file.
    Returns {} if file doesn't exist or is invalid."""
    try:
        with open(PUBLIC_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):  # FileNotFound/Permission/IsADirectory + JSON errors
        return {}


def load_public_pct_full() -> dict:
    """Like load_public_pct but returns the raw map including per-market public %.
    Schema: {event_id: {"home": p, "away": p, "spread": {"fav": p, "dog": p},
    "total": {"over": p, "under": p}}} — any subset of keys is fine; missing keys
    just leave that RLM check inert. p is 0.0-1.0."""
    try:
        with open(PUBLIC_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):  # FileNotFound/Permission/IsADirectory + JSON errors
        return {}




# --- Guarded free scraper (opt-in via PUBLIC_BETTING_SCRAPE=1) -------------------------------
# WHY GUARDED: RLM adjustments key on real ticket splits; a scraper that silently returns garbage
# would poison them. Every fetched row must pass sanity gates (pct in [0,1], sides sum ~1,
# teams match a known slate event, freshness) or it is dropped. Manual JSON remains the fallback.
import re as _re
import time as _t
import urllib.request as _ur

SCRAPE_TTL = 1800  # 30min, same as other context caches
_scrape_cache = [None, None]  # (ts, map)


def _sanitize(map_raw: dict, slate_teams: set) -> dict:
    """Keep only rows that look like real public-ticket data: pct in [0.02, 0.98], home+away in
    [0.9, 1.1], and at least one team name appears in today's slate. Anything else is dropped."""
    out = {}
    for eid, ep in (map_raw or {}).items():
        if not isinstance(ep, dict):
            continue
        h, a = ep.get("home"), ep.get("away")
        if not (isinstance(h, (int, float)) and isinstance(a, (int, float))):
            continue
        h, a = float(h), float(a)
        if not (0.02 <= h <= 0.98 and 0.02 <= a <= 0.98):
            continue
        if not (0.9 <= h + a <= 1.1):
            continue
        # slate-membership gate: row must mention at least one team in today's slate (when provided).
        # 2026-12-04: Action Network rows are keyed "Home vs Away:market" — team names live in the
        # KEY, not the value blob, so check both (the old blob-only check zeroed every Action row).
        if slate_teams:
            _blob = (str(eid) + " " + json.dumps(ep)).lower()
            if not any(str(t).lower() in _blob for t in slate_teams):
                continue
        row = {"home": h, "away": a}
        # 2026-12-09: keep money% alongside tickets% — money%-vs-ticket% divergence is the sharp-money
        # leading indicator; same [0.02,0.98] + sums-to-1 gates as tickets.
        hm, am = ep.get("home_money"), ep.get("away_money")
        if isinstance(hm, (int, float)) and isinstance(am, (int, float)):
            hm, am = float(hm), float(am)
            if 0.02 <= hm <= 0.98 and 0.02 <= am <= 0.98 and 0.9 <= hm + am <= 1.1:
                row["home_money"], row["away_money"] = hm, am
        out[eid] = row
        for mkt in ("spread", "total"):
            sub = ep.get(mkt)
            if isinstance(sub, dict):
                vals = [v for v in sub.values() if isinstance(v, (int, float))]
                if len(vals) == 2 and all(0.02 <= float(v) <= 0.98 for v in vals) and 0.9 <= sum(map(float, vals)) <= 1.1:
                    out[eid][mkt] = {k: float(v) for k, v in sub.items()}
    return out


def scrape_public_pct(slate_teams: set | None = None) -> dict:
    """Opt-in free scrape of a public-betting ticker. Returns {} unless PUBLIC_BETTING_SCRAPE=1.
    Always sanitized; on any fetch/parse failure returns {} (manual JSON still applies)."""
    if os.environ.get("PUBLIC_BETTING_SCRAPE") != "1":
        return {}
    now = _t.time()
    if _scrape_cache[0] and now - _scrape_cache[0] < SCRAPE_TTL:
        return _scrape_cache[1] or {}
    try:
        # 2026-12-04: default source is Action Network's free public-betting JSON (no key) —
        # covers nfl/nba/nhl/mlb/ncaaf/ncaab/wnba/soccer slugs. PUBLIC_BETTING_URL still overrides.
        # Loud on empty: a failed fetch must NOT silently read as "no public signal" (score.py:369
        # treats {} as no-data, which would quietly disable the public-fade gate).
        from .league_apis import action_public_betting as _an, _AN_SLUGS
        out = {}
        for slug in sorted(set(_AN_SLUGS.values())):
            sport = next(s for s, sl in _AN_SLUGS.items() if sl == slug)
            chunk = _an(sport)
            if chunk:
                out.update(chunk)
            else:
                import sys as _sys
                print(f"WARN public_betting: Action Network slug '{slug}' returned empty (site down or shape changed) — public-fade gate inactive for it", file=_sys.stderr)
        if not out:
            url = os.environ.get("PUBLIC_BETTING_URL", "")
            if url:
                req = _ur.Request(url, headers={"User-Agent": "statscout/1.0"})
                with _ur.urlopen(req, timeout=15) as r:
                    raw = json.loads(r.read().decode())
                out = raw.get("events", raw) if isinstance(raw, dict) else {}
        clean = _sanitize(out, slate_teams or set())
        _scrape_cache[0], _scrape_cache[1] = now, clean
        return clean
    except Exception as e:
        import sys as _sys
        print(f"WARN public_betting scrape failed loudly: {type(e).__name__}: {e} — public-fade gate inactive this run", file=_sys.stderr)
        return {}
