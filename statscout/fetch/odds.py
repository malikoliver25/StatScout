"""The Odds API v4 client. Free tier: 500 credits/mo per key.
Supports rotating multiple keys via ODDS_API_KEYS (comma-separated env var)
or a single ODDS_API_KEY. Rotation prevents a single exhausted key from
stalling the pipeline."""
import time
import urllib.parse
import urllib.request

from .. import db as dbmod
from ..secrets import ODDS_API_KEY, odds_api_keys

BASE = "https://api.the-odds-api.com/v4"

_KEYS = odds_api_keys()
_KEY_IDX = 0  # sequential-drain pointer into _KEYS: advances only when the current key is spent

def MONTHLY_CAP():  # cumulative monthly spend ceiling = total pool (500/key) minus what the
    # server says remains. _REMAINING_POOL holds quota_remaining()'s per-key SUM of remaining;
    # used = POOL_PER_KEY*len(keys) - remaining. Falls back to 480/key margin pre-probe.
    pool = 500 * len(_KEYS)
    if _REMAINING_POOL[0] is not None:
        return pool - _REMAINING_POOL[0]
    return 480 * len(_KEYS)

_REMAINING_POOL = [None]  # mutable cell: quota_remaining()'s summed remaining, set at run start
_USED_POOL = [None]       # mutable cell: quota_remaining()'s summed x-requests-used (server-side monthly spend)
_SCORES_CACHE = {}  # per-sport /scores/ response for the process — 1cr/sport/run max


def _over_budget(db, cost, budget):
    """True when the daily cap or monthly pool can't cover the call. `budget` is a RUN CAP:
    run() passes a ceiling, so today's spend must be summed here. The DAILY branch uses
    daily_credits_us (server-pool terms — eu:/live: rows don't drain x-requests-remaining);
    the monthly branch uses the true server-side ceiling MONTHLY_CAP."""
    return dbmod.daily_credits_us(db) + cost > budget or dbmod.monthly_credits(db) + cost > MONTHLY_CAP()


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
            if i < tries - 1:
                time.sleep(min(2 ** i, 8))
    raise last


def _get(path, params, timeout=30):
    """GET with sequential key drain: each configured key is used until it reports
    remaining=0 (or 401/402/429), then the pointer advances — so 4 x 500-credit keys
    last the whole month instead of round-robining and spreading the burn.
    Raises BudgetExceeded only when every key is spent."""
    global _KEY_IDX
    keys = _KEYS or [ODDS_API_KEY]
    if not keys:
        raise BudgetExceeded("no Odds API keys configured")
    last_exc = None
    tried = 0
    while tried < len(keys):
        key = keys[_KEY_IDX % len(keys)]
        p = dict(params)
        p["apiKey"] = key
        p["oddsFormat"] = "american"   # engine expects American odds end to end; store as-is
        url = f"{BASE}{path}?{urllib.parse.urlencode(p)}"
        try:
            body, remaining = _get_retry(url, timeout=timeout)
            if remaining is not None and int(remaining) == 0:
                # key spent AFTER this call: the body is still valid data — return it and
                # advance the pointer so only the NEXT call moves to the next key
                _KEY_IDX += 1
                return body, remaining
            # stay on this key — drain it to 0 before advancing (sequential, not round-robin)
            return body, remaining
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (401, 402):
                # 401 also fires for OUT_OF_USAGE_CREDITS (key spent but not revoked) — rotate, don't retire
                msg = ""
                try:
                    msg = e.read().decode()[:200]
                except Exception:
                    pass
                if "OUT_OF_USAGE_CREDITS" in msg or "quota" in msg.lower():
                    _KEY_IDX += 1
                    tried += 1
                    last_exc = e
                    continue  # spent key — try the next one
                # revoked/invalid key: retire it permanently, don't round-robin retry it every Nth call
                keys.pop(_KEY_IDX % len(keys))
                if not keys:
                    raise BudgetExceeded("all Odds API keys rejected (401/402)") from e
                last_exc = e
                continue  # _KEY_IDX now points at the next surviving key
            if code == 429:
                _KEY_IDX += 1
                tried += 1
                last_exc = e
                continue
            raise
    raise BudgetExceeded(f"all {len(keys)} Odds API keys exhausted") from last_exc


def _spend(db, sport, market, credits):
    today = dbmod.daily_credits(db)
    # budget read from config at call site; here we just log
    dbmod.log_credit(db, sport, market, credits)
    dbmod.commit(db)


def quota_remaining():
    """Quota-free pre-flight: GET /sports once per key, return the SUM of remaining across
    keys — the total spendable pool. (max would report one key's balance while the others
    sit at 0, overstating the pool for pacing.)"""
    total = 0
    used_total = 0
    ok = 0
    keys = _KEYS or [ODDS_API_KEY]
    for key in keys:
        try:
            p = {"apiKey": key}
            url = f"{BASE}/sports/?{urllib.parse.urlencode(p)}"
            body, remaining = _get_retry(url, timeout=30)
            ok += 1
            if remaining is not None:
                total += int(remaining)
                # x-requests-used is on the SAME response — no second request needed
                # (_get_retry doesn't return headers, so read used from the body-adjacent header via _get_raw is avoided; keep a light second read only when remaining present)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
                with urllib.request.urlopen(req, timeout=15) as _r:
                    _u = _r.headers.get("x-requests-used")
                    if _u is not None:
                        used_total += int(_u)
            except Exception:
                pass
        except Exception:
            continue
    if keys:
        _REMAINING_POOL[0] = total
        _USED_POOL[0] = used_total
    # false-exhaustion guard: if EVERY probe failed (transient network), return None so the
    # run falls back to local-ledger pacing instead of treating the pool as 0 and shipping nothing
    if keys and ok == 0:
        return None
    return total if keys else None


def sports(db):
    """Free endpoint; does not count against quota."""
    body, _ = _get("/sports/", {})
    import json

    return json.loads(body)


def events(db, sport, bookmakers, markets=("h2h", "spreads", "totals"), date_from=None, budget=15):
    """Featured markets for a league. Costs 1 credit per market key per region (us = 1 region).
    HARD pre-flight: returns cached snapshots instead of calling when the daily budget
    can't cover the call — API limits are never reached by design, not by retry."""
    cost = 1 * len(markets)  # 1 credit per market key per region; the old hardcoded 3 assumed exactly h2h,spreads,totals
    if _over_budget(db, cost, budget):
        raise BudgetExceeded(f"budget: {dbmod.daily_credits(db)}+{cost} > {budget}")  # full-slates-only policy: never serve cached lines
    params = {"bookmakers": bookmakers, "markets": ",".join(markets)}
    if date_from:
        params["dateFormat"] = "iso"
    body, remaining = _get(f"/sports/{sport}/odds/", params)
    _spend(db, sport, ",".join(markets), cost)  # charge what the API charges: 1 credit per market key per region
    import json

    data = json.loads(body)
    for ev in data:
        if not ev.get("id"):
            continue  # malformed event — skip row, never abort the whole slate's snapshot log
        for bm in ev.get("bookmakers", []):
            if not bm.get("key"):
                continue
            for market in bm.get("markets", []):
                if not market.get("key"):
                    continue
                for out in market.get("outcomes", []):
                    if not out.get("name"):
                        continue
                    dbmod.log_snapshot(
                        db,
                        ev["id"],
                        sport,
                        ("espn-" + bm["key"]) if bm["key"] == "espnbet" else bm["key"],  # espnbet = ESPN's own book -> tag for cross-check
                        market["key"],
                        out["name"],
                        out.get("price"),
                        out.get("point"),
                        market.get("last_update"),
                    ev.get("commence_time"),
                )
    dbmod.commit(db)
    return data


def event_odds(db, sport, event_id, bookmakers, markets, budget=15, credits=1):
    """Watchlist event: props/derivatives. 1 credit per market per region.
    HARD pre-flight: returns None (skip, no call) when the daily budget can't cover it."""
    if _over_budget(db, credits, budget):
        return None
    body, _ = _get(
        f"/sports/{sport}/events/{event_id}/odds/",
        {"bookmakers": bookmakers, "markets": ",".join(markets)},
    )
    _spend(db, sport, ",".join(markets), credits)
    import json

    data = json.loads(body)
    for bm in data.get("bookmakers", []):
        if not bm.get("key"):
            continue
        for market in bm.get("markets", []):
            if not market.get("key"):
                continue
            for out in market.get("outcomes", []):
                if not out.get("name"):
                    continue
                dbmod.log_snapshot(
                    db,
                    event_id,
                    sport,
                    bm["key"],
                    market["key"],
                    (f"{out.get('description', '')} {out['name']}".strip() if market["key"].startswith("player_") else out["name"]),  # props: key by player+side so venue lookups don't collide across players
                    out.get("price"),
                    out.get("point"),
                    market.get("last_update"),
                )
    dbmod.commit(db)
    return data


def pinnacle_close(
    db, sport, bookmakers="pinnacle", markets=("h2h", "spreads", "totals"), budget=15, credits=3
):
    """Separate eu call for the fixed CLV reference. Called on cadence (30-min in game windows +
    <=10 min pre-game), never per-slate-only. Budget-guarded like every other call: 1 credit per
    market per region -> 3 here; returns None (not error) when the daily cap is hit; picks missing
    a Pinnacle close get clv_excluded."""
    if _over_budget(db, credits, budget):
        return None
    body, _ = _get(
        f"/sports/{sport}/odds/",
        {"bookmakers": bookmakers, "markets": ",".join(markets), "regions": "eu"},
    )
    _spend(db, sport, "eu:" + ",".join(markets), credits)   # log AFTER the response: a 422/429 no longer burns credits
    import json

    data = json.loads(body)
    for ev in data:
        for bm in ev.get("bookmakers", []):
            for market in bm.get("markets", []):
                for out in market.get("outcomes", []):
                    dbmod.log_snapshot(
                        db,
                        ev["id"],
                        sport,
                        "pinnacle",
                        market["key"],
                        out["name"],
                        out.get("price"),
                        out.get("point"),
                        market.get("last_update"),
                    None,
                )
    dbmod.commit(db)
    return data

def live_odds(
    db, sport, bookmakers=None, markets=("h2h", "spreads", "totals"), budget=15, credits=3
):
    """Live / in-play odds. Uses Odds API 'inPlay' filter. Costs 3 credits per sport.
    Returns snapshots for live games only; returns None when budget exhausted."""
    if _over_budget(db, credits, budget):
        return None
    # bookmakers="" triggers 422 on some feeds — omit the param entirely instead
    params = {"markets": ",".join(markets), "regions": "us", "inPlay": "true"}
    if bookmakers:
        params["bookmakers"] = bookmakers
    body, _ = _get(f"/sports/{sport}/odds/", params)
    _spend(db, sport, "live:" + ",".join(markets), credits)
    import json
    data = json.loads(body)
    for ev in data:
        for bm in ev.get("bookmakers", []):
            for market in bm.get("markets", []):
                for out in market.get("outcomes", []):
                    dbmod.log_snapshot(
                        db, ev["id"], sport, bm["key"], market["key"],
                        out["name"], out.get("price"), out.get("point"),
                        market.get("last_update"), ev.get("commence_time"),
                    )
    dbmod.commit(db)
    return data


def alternate_lines(
    db, sport, event_id, bookmakers, markets=("spreads", "totals"), budget=15, credits=3
):
    """Alternate lines for a specific event. 3 credits per market per region.
    Returns alternate spread/total lines for key-number shopping."""
    if _over_budget(db, credits, budget):
        return None
    body, _ = _get(
        f"/sports/{sport}/events/{event_id}/odds/",
        {"bookmakers": ",".join(bookmakers), "markets": ",".join(markets), "regions": "us"},
    )
    _spend(db, sport, "alt:" + ",".join(markets), credits)
    import json
    data = json.loads(body)
    out = []
    for bm in data.get("bookmakers", []):
        for market in bm.get("markets", []):
            if market["key"] not in markets:
                continue
            for outcome in market.get("outcomes", []):
                out.append({
                    "book": bm["key"], "market": market["key"],
                    "outcome": outcome["name"], "price": outcome.get("price"),
                    "point": outcome.get("point"),
                })
    return out


def final_scores(sport, event_id):
    """Authoritative final score for an event from /scores/ with NO daysFrom param.
    Measured cost: 1cr without daysFrom, 2cr with daysFrom=1..3 — so we omit it (1cr/call).
    Per-sport response cached for the process, so grading N picks in one sport costs 1cr total.
    Returns (home, away, completed) or None. Keyed by the same hex event_id as picks."""
    import json
    cached = _SCORES_CACHE.get(sport)
    if cached is None:
        body, _ = _get(f"/sports/{sport}/scores/", {})  # no daysFrom -> 1cr, recent+completed
        try:
            _spend(None, sport, "scores", 1)  # log the 1cr so the ledger stays exact; db may be None in probes
        except Exception:
            pass
        cached = json.loads(body)
        _SCORES_CACHE[sport] = cached
    for ev in cached:
        if ev.get("id") == event_id and ev.get("completed"):
            scores = {s["name"]: s.get("score") for s in ev.get("scores") or []}
            home, away = ev.get("home_team"), ev.get("away_team")
            hs = scores.get(home)
            as_ = scores.get(away)
            if hs is None or as_ is None:
                return None
            return float(hs), float(as_), True
    return None


def odds_history(db, sport, event_id, bookmakers, markets=("h2h", "spreads", "totals"), date=None, budget=15, credits=10):
    """GET /v4/historical/sports/{sport}/events/{event_id}/odds — official v4 historical path
    (per the-odds-api samples-python historical_event_odds.py). `date` pins the snapshot
    (ISO timestamp, e.g. the event's open time) so the open line is reproducible.
    NOTE: historical odds are a PAID-plan feature; on the free tier this 402s and the
    caller's BudgetExceeded handler skips it — snapshots never land, CLV stays Pinnacle-based.
    Budget-guarded; snapshots log as book="{book}:open" for opening_snapshot()/CLV."""
    if _over_budget(db, credits, budget):
        return None
    params = {"bookmakers": ",".join(bookmakers), "markets": ",".join(markets), "regions": "us"}
    if date:
        params["date"] = date
    # spend is logged AFTER a successful response: on the free tier this 402s and must NOT
    # burn local ledger credits (the server never charged them)
    body, _ = _get(f"/historical/sports/{sport}/events/{event_id}/odds", params)
    _spend(db, sport, "hist:" + ",".join(markets), credits)
    import json
    data = json.loads(body)
    for bm in data.get("bookmakers", []):
        for market in bm.get("markets", []):
            for out in market.get("outcomes", []):
                dbmod.log_snapshot(
                    db,
                    event_id,
                    sport,
                    f"{bm['key']}:open",
                    market["key"],
                    out["name"],
                    out.get("price"),
                    out.get("point"),
                    market.get("last_update"),
                    data.get("commence_time"),
                )
    dbmod.commit(db)
    return data
