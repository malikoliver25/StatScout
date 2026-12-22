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

def MONTHLY_CAP():  # server-side monthly USED credits (x-requests-used summed over keys), floored at 0.
    # _USED_POOL holds quota_remaining()'s per-key SUM of x-requests-used; pre-probe fallback = 0
    # (unknown, so the monthly branch stays out of the way until the probe lands).
    if _USED_POOL[0] is not None:
        return max(0, _USED_POOL[0])
    return 0

_REMAINING_POOL = [None]  # mutable cell: quota_remaining()'s summed remaining, set at run start
_USED_POOL = [None]       # mutable cell: quota_remaining()'s summed x-requests-used (server-side monthly spend)
_PER_KEY_REMAINING = []   # per-key x-requests-remaining from the last probe; None = probe failed
_SCORES_CACHE = {}  # per-sport /scores/ response for the process — 1cr/sport/run max


def _over_budget(db, cost, budget):
    """True when the daily cap or monthly pool can't cover the call. `budget` is a RUN CAP:
    run() passes a ceiling, so today's spend must be summed here. The DAILY branch uses
    daily_credits_us (server-pool terms — eu:/live: rows don't drain x-requests-remaining);
    the monthly branch compares SERVER-used (MONTHLY_CAP) to the server-side pool, never to
    the local ledger (which also counts eu:/live:/hist: rows and made the cap go negative)."""
    pool = 500 * len(_KEYS)
    monthly_used = MONTHLY_CAP()
    return dbmod.daily_credits_us(db) + cost > budget or (monthly_used > 0 and monthly_used + cost > pool)


class BudgetExceeded(Exception):
    pass


def _get_raw(url, timeout=30):
    """One GET; returns (body, remaining, used) — both quota headers from the SAME response."""
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode(), r.headers.get("x-requests-remaining"), r.headers.get("x-requests-used")


def _get_retry(url, timeout=30, tries=3):
    """GET with backoff retry on 5xx/429/timeouts; client 4xx (bad key/params) raises immediately.
    Returns (body, remaining, used)."""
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
    remaining=0 (or 401/402/429), then the pointer advances — so N x 500-credit keys
    last the whole month instead of round-robining and spreading the burn.
    Operates on a COPY of the key list: a paid-endpoint 402 must never shrink the
    module-level pool. Raises BudgetExceeded only when every key is spent.
    2026-12-05: under STATSCOUT_DRY_RUN=1 EVERY call raises BudgetExceeded before any HTTP —
    one choke point, so a dry run burns zero Odds-API tokens no matter which endpoint is hit."""
    global _KEY_IDX
    import os as _os
    if _os.getenv("STATSCOUT_DRY_RUN") == "1":
        raise BudgetExceeded("dry-run: Odds-API calls disabled (STATSCOUT_DRY_RUN=1)")
    keys = list(_KEYS) or [ODDS_API_KEY]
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
            body, remaining, _used = _get_retry(url, timeout=timeout)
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
                # revoked/invalid key: retire it from the LOCAL copy only; _KEYS stays intact
                keys.pop(_KEY_IDX % len(keys))
                if not keys:
                    raise BudgetExceeded("all Odds API keys rejected (401/402)") from e
                last_exc = e
                continue  # _KEY_IDX now points at the next surviving key
            if code == 429 or isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)):
                # 429 = rate-limited; URLError/timeout/connection = transient network error — try the next key
                _KEY_IDX += 1
                tried += 1
                last_exc = e
                continue
            raise
    raise BudgetExceeded(f"all {len(keys)} Odds API keys exhausted") from last_exc


def _spend(db, sport, market, credits):
    if db is None:
        return  # probe context — callers with a real db log the spend themselves
    dbmod.log_credit(db, sport, market, credits)
    dbmod.commit(db)




def quota_remaining():
    """Quota-free pre-flight: GET /sports ONCE per key — both quota headers (x-requests-remaining,
    x-requests-used) come from the same response. Returns the SUM of remaining across keys (the
    total spendable pool) and records per-key remaining for the low-key alert. Also records the
    summed used for MONTHLY_CAP. If EVERY probe failed (transient network), returns None so the
    run falls back to local-ledger pacing instead of treating the pool as 0."""
    import os as _os
    if _os.getenv("STATSCOUT_DRY_RUN") == "1":
        # 2026-12-05: verification mode — the /sports probe itself costs nothing against the
        # monthly pool but DOES count against x-requests-remaining per key; skip it entirely so a
        # dry run burns zero tokens. Return a synthetic "healthy pool" so pacing math proceeds.
        _REMAINING_POOL[0] = 500 * len(_KEYS or [ODDS_API_KEY])
        return _REMAINING_POOL[0]
    total = 0
    used_total = 0
    ok = 0
    keys = _KEYS or [ODDS_API_KEY]
    per_key = []

    def _probe(key):
        # One key's quota headers. Returns (ok, remaining, used); ok=False on any failure.
        # ex.map preserves input order, so per_key stays index-aligned with _KEYS.
        try:
            p = {"apiKey": key}
            url = f"{BASE}/sports/?{urllib.parse.urlencode(p)}"
            _body, remaining, used = _get_retry(url, timeout=30)
            return True, remaining, used
        except Exception:
            return False, None, None

    # Parallel probe: with 21 keys the sequential loop cost ~1 HTTP call each before the
    # run could even decide paid-vs-fallback. Both paths pay this probe, so parallelizing
    # it is what keeps fallback startup at paid-path speed.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(8, len(keys))) as _ex:
        _results = list(_ex.map(_probe, keys))
    for _ok, remaining, used in _results:
        if not _ok:
            per_key.append(None)
            continue
        ok += 1
        per_key.append(int(remaining) if remaining is not None else None)
        if remaining is not None:
            total += int(remaining)
        if used is not None:
            used_total += int(used)
    if keys:
        _REMAINING_POOL[0] = total
        _USED_POOL[0] = used_total
        _PER_KEY_REMAINING[:] = per_key
    if keys and ok == 0:
        return None
    return total if keys else None


def per_key_remaining():
    """Last probed per-key x-requests-remaining (index-aligned with _KEYS); None = probe failed."""
    return list(_PER_KEY_REMAINING)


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
    if isinstance(bookmakers, (list, tuple)):
        bookmakers = ",".join(bookmakers)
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
        # Upsert game info
        dbmod.upsert_game(
            db,
            ev["id"],
            sport,
            ev.get("home_team", ""),
            ev.get("away_team", ""),
            ev.get("commence_time", ""),
            ev.get("venue", "")
        )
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
    if isinstance(bookmakers, (list, tuple)):
        bookmakers = ",".join(bookmakers)
    _mkts = list(markets)
    _calls = 1  # the initial batched call counts as 1 credit even on 422-fallback path
    try:
        body, _ = _get(
            f"/sports/{sport}/events/{event_id}/odds/",
            {"bookmakers": bookmakers, "markets": ",".join(_mkts)},
        )
    except Exception as _e:
        # 2026-12-10 (swarm wave-3 #5): one bad market key 422s the WHOLE call (verified against
        # the-odds-api.com betting-markets page). On 422, retry per-market so the invalid key only
        # drops that market instead of the entire slate. Other errors propagate.
        if getattr(_e, "code", None) != 422:
            raise
        import json as _json
        _bm_by_key = {}
        for _m in _mkts:
            try:
                _b2, _ = _get(
                    f"/sports/{sport}/events/{event_id}/odds/",
                    {"bookmakers": bookmakers, "markets": _m},
                )
                _calls += 1  # each successful per-market retry is 1 credit (markets x regions = 1 x 1)
            except Exception:
                continue
            for _bm in _json.loads(_b2).get("bookmakers", []):
                _ex = _bm_by_key.setdefault(_bm.get("key"), {"key": _bm.get("key"), "markets": []})
                _ex["markets"].extend(_bm.get("markets", []))  # merge markets per book, don't drop all but first
        body = _json.dumps({"bookmakers": list(_bm_by_key.values())})
    # 2026-12-10: spend = actual calls made on the fallback path, not len(_mkts) — the batched
    # call's 422 is free (post-response spend convention), each per-market retry bills 1.
    _spend(db, sport, ",".join(_mkts), credits * _calls)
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
                    None,  # commence_time not available in event_odds response
                )
    dbmod.commit(db)
    return data


def pinnacle_close(
    db, sport, bookmakers="pinnacle", markets=("h2h", "spreads", "totals"), budget=15, credits=None, props=False
):
    """Separate eu call for the fixed CLV reference. Called on cadence (30-min in game windows +
    <=10 min pre-game), never per-slate-only. Budget-guarded like every other call: 1 credit per
    market per region -> 3 here; returns None (not error) when the daily cap is hit; picks missing
    a Pinnacle close get clv_excluded."""
    _mkts = list(markets)
    if props:
        # 2026-12-05: prop CLV reference — without player_* markets here, prop_picks never gets a
        # Pinnacle close and clv_delta stays NULL forever (verified: 0 pinnacle player% snapshots).
        # Odds-API serves player markets on the slate odds endpoint; cost is 1cr/market/region.
        _mkts += [m for m in ("player_points", "player_rebounds", "player_assists",
                              "player_points_rebounds", "player_points_rebounds_assists",
                              "player_blocks", "player_steals", "player_threes_made",
                              "player_pass_attempts", "player_rush_attempts") if m not in _mkts]
    # 2026-12-05: Odds API bills 1 credit per market per region (regions=eu here), so credits must
    # scale with the market list — a hardcoded 3 undercounted props=True calls 13 markets as 3 and
    # silently exhausted the daily budget while budget guards reported false headroom
    credits = credits if credits is not None else len(_mkts)
    if _over_budget(db, credits, budget):
        return None
    body, _ = _get(
        f"/sports/{sport}/odds/",
        {"bookmakers": bookmakers, "markets": ",".join(_mkts), "regions": "eu"},
    )
    _spend(db, sport, "eu:" + ",".join(_mkts), credits)   # log AFTER the response: a 422/429 no longer burns credits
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


def final_scores(sport, event_id, db=None, budget=None, days_from=3):
    """Authoritative final score for an event from /scores/. 1cr without daysFrom, 2cr with
    daysFrom=1..3 — days_from=3 covers the grading backlog before the 7-day snapshot prune
    erases the event. Per-sport response cached for the process (grading N picks in one
    sport costs 1 call). Budget-guarded when db+budget are passed; spend logged on the
    caller's db handle (db=None probes skip logging). Returns (home, away, completed) or
    None. Keyed by the same hex event_id as picks. Checks the local games table FIRST —
    scores already backfilled there (by a previous run or grade script) cost zero credits."""
    import json
    if db is not None:
        try:
            row = db.execute(
                "SELECT home_score, away_score, is_final FROM games WHERE event_id=? AND home_score IS NOT NULL AND is_final=1",
                (event_id,),
            ).fetchone()
            if row is not None:
                return float(row[0]), float(row[1]), True
        except Exception:
            pass
    cached = _SCORES_CACHE.get(sport)
    if cached is None:
        cost = 2 if days_from else 1
        if db is not None and budget is not None and _over_budget(db, cost, budget):
            return None
        params = {"daysFrom": str(days_from)} if days_from else {}
        body, _ = _get(f"/sports/{sport}/scores/", params)
        if db is not None:
            _spend(db, sport, "scores", cost)  # log so the local ledger matches the server charge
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
