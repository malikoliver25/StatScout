"""The Odds API v4 client. Free tier: 500 credits/mo.

- Events call: `bookmakers=` with our 10 keys = 1 region equivalent -> h2h/spreads/totals included, 3 credits/sport.
- Per-event markets (props/derivatives/outrights): 1 credit each, watchlist only.
- Pinnacle (`eu`) fetched separately on cadence for CLV closes; never mixed into the main region.
- Credit log written to SQLite on every call; hard daily budget enforced before calling.
"""
MONTHLY_CAP = 480   # Starter pool is 500/mo, resets the 1st; 20-credit margin for manual probes/drift

def _over_budget(db, cost, budget):
    """True when either the daily cap or the monthly pool can't cover the call."""
    return dbmod.daily_credits(db) + cost > budget or dbmod.monthly_credits(db) + cost > MONTHLY_CAP
import time
import urllib.parse
import urllib.request

from .. import db as dbmod
from ..secrets import ODDS_API_KEY

BASE = "https://api.the-odds-api.com/v4"


class BudgetExceeded(Exception):
    pass


def _get_raw(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode(), r.headers.get("x-requests-remaining")


def _get_retry(url, timeout=30, tries=3):
    """GET with backoff retry on 5xx/429/timeouts; client 4xx (bad key/params) raises immediately."""
    import time
    last = None
    for i in range(tries):
        try:
            return _get_raw(url, timeout)
        except Exception as e:
            last = e
            code = getattr(e, "code", None)
            if code is not None and 400 <= code < 500 and code != 429:
                raise
            time.sleep(min(2 ** i, 8))
    raise last


def _get(path, params, timeout=30):
    params = dict(params)
    params["apiKey"] = ODDS_API_KEY
    params["oddsFormat"] = "american"   # engine expects American odds end to end; store as-is
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    return _get_retry(url, timeout=timeout)


def _spend(db, sport, market, credits):
    today = dbmod.daily_credits(db)
    # budget read from config at call site; here we just log
    dbmod.log_credit(db, sport, market, credits)
    dbmod.commit(db)


def quota_remaining():
    """Quota-free pre-flight: GET /sports and read x-requests-remaining. Returns None on error."""
    try:
        _body, _ = _get("/sports/", {})
        # _get doesn't expose headers; do a direct call for headers
        import urllib.request as _u
        with _u.urlopen(req, timeout=10) as r:
            remaining = r.headers.get("x-requests-remaining")
            if remaining is None:
                return None   # header missing (plan change, etc.) -> unknown, never default to 0
            return int(remaining)
    except Exception:
        return None


def sports(db):
    """Free endpoint; does not count against quota."""
    body, _ = _get("/sports/", {})
    import json
    return json.loads(body)


def events(db, sport, bookmakers, markets=("h2h", "spreads", "totals"), date_from=None, budget=15, cache_ok=True):
    """Featured markets for a league. Costs 3 credits/sport (1 region x 3 markets).
    HARD pre-flight: returns cached snapshots instead of calling when the daily budget
    can't cover the call — API limits are never reached by design, not by retry."""
    cost = 3
    if _over_budget(db, cost, budget):
        if cache_ok:
            return dbmod.cached_events(db, sport, max_age_min=24 * 60)  # budget-exhausted fallback: use the day's snapshots, not a 15-min window
        raise BudgetExceeded(f"budget: {dbmod.daily_credits(db)}+{cost} > {budget}")
    params = {"bookmakers": bookmakers, "markets": ",".join(markets)}
    if date_from:
        params["dateFormat"] = "iso"
    body, remaining = _get(f"/sports/{sport}/odds/", params)
    _spend(db, sport, ",".join(markets), 3)
    import json
    data = json.loads(body)
    for ev in data:
        for bm in ev.get("bookmakers", []):
            for market in bm.get("markets", []):
                for out in market.get("outcomes", []):
                    dbmod.log_snapshot(
                        db, ev["id"], sport, bm["key"], market["key"], out["name"],
                        out.get("price"), out.get("point"), market.get("last_update"),
                    )
    dbmod.commit(db)
    return data


def event_odds(db, sport, event_id, bookmakers, markets, budget=15, credits=1):
    """Watchlist event: props/derivatives. 1 credit per market per region.
    HARD pre-flight: returns None (skip, no call) when the daily budget can't cover it."""
    if _over_budget(db, credits, budget):
        return None
    body, _ = _get(f"/sports/{sport}/events/{event_id}/odds/",
                   {"bookmakers": bookmakers, "markets": ",".join(markets)})
    _spend(db, sport, ",".join(markets), credits)
    import json
    data = json.loads(body)
    for bm in data.get("bookmakers", []):
        for market in bm.get("markets", []):
            for out in market.get("outcomes", []):
                dbmod.log_snapshot(db, event_id, sport, bm["key"], market["key"], out["name"],
                                   out.get("price"), out.get("point"), market.get("last_update"))
    dbmod.commit(db)
    return data


def pinnacle_close(db, sport, bookmakers="pinnacle", markets=("h2h", "spreads", "totals"), budget=15, credits=3):
    """Separate eu call for the fixed CLV reference. Called on cadence (30-min in game windows +
    <=10 min pre-game), never per-slate-only. Budget-guarded like every other call: 1 credit per
    market per region -> 3 here; returns None (not error) when the daily cap is hit; picks missing
    a Pinnacle close get clv_excluded."""
    if _over_budget(db, credits, budget):
        return None
    _spend(db, sport, "eu:" + ",".join(markets), credits)   # log BEFORE the request: failed calls still count
    body, _ = _get(f"/sports/{sport}/odds/",
                   {"bookmakers": bookmakers, "markets": ",".join(markets), "regions": "eu"})
    import json
    data = json.loads(body)
    for ev in data:
        for bm in ev.get("bookmakers", []):
            for market in bm.get("markets", []):
                for out in market.get("outcomes", []):
                    dbmod.log_snapshot(db, ev["id"], sport, "pinnacle", market["key"], out["name"],
                                       out.get("price"), out.get("point"), market.get("last_update"))
    dbmod.commit(db)
    return data
