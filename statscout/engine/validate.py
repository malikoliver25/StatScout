"""Cross-validation: compare Odds API prices vs independent ESPN prices for the
same event/market/outcome. If the two free sources disagree on which side is
favored, the pick is flagged and confidence is reduced. If they agree, consensus
is high and the pick survives. Nothing ships on a single divergent source."""
from .. import db as dbmod
import json
from . import odds_math as om

MAX_SNAPSHOT_AGE_MIN = 60  # don't trust ESPN snapshots older than an hour

# Kalshi public API (no key): binary game-winner markets per league series. Used as an
# OPTIONAL third consensus vote — only events with a matching market get a Kalshi vote;
# events without one are never penalized (partial coverage by design).
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_SERIES = {
    "americanfootball_nfl": "KXNFLGAME",
    "americanfootball_ncaaf": "KXNCAAFGAME",
    "basketball_ncaab": "KXNCAAMBGAME",
    "basketball_nba": "KXNBAGAME",   # verified 2026-11-24: open game-winner markets (e.g. KXNBAGAME-26NOV27GSWPOR-POR)
    "icehockey_nhl": "KXNHLGAME",
    # WNBA/MLB: no in-season game-winner series — only spread/total ladders whose price is
    # P(win by over X), NOT P(win); ladder prices must never feed the h2h consensus vote.
}
_KALSHI_CACHE = {}


def kalshi_implied(sport: str, team_names: list[str]):
    """Kalshi market-implied win prob for the side matching one of team_names, from the
    league's game-winner series. Returns (team, implied_mid) or None. Implied = (yes_bid +
    yes_ask)/2 — the bid/ask MIDPOINT (the two sides' asks sum to >1, so a bare ask biases
    against every side). Cached 10min in-process + fetch_cache.
    Only markets with real depth and a recent trade can vote: a thin early line (tiny
    open interest, stale last_price) must not move consensus — boost-only +0.1 on a
    illiquid artifact would steer the strongest league's picks."""
    import time as _t
    MIN_VOLUME = 1000        # contracts traded — below this the midpoint is an artifact
    MIN_DEPTH = 50           # open contracts on the yes side — book must be two-sided
    MAX_PRICE_AGE_S = 3600   # last trade must be within the hour
    series = KALSHI_SERIES.get(sport)
    if not series or not team_names:
        return None
    ck = series
    cached = _KALSHI_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 600:
        markets = cached[1]
    else:
        try:
            from .. import db as _dbmod
            pv = _dbmod.cache_get(None, f"kalshi:{series}", 600)
            if pv is not None:
                markets = pv
            else:
                raise ValueError("cold")
        except Exception:
            import urllib.request as _ur, urllib.parse as _up
            url = f"{KALSHI_API}?series_ticker={series}&status=open&limit=1000"
            req = _ur.Request(url, headers={"User-Agent": "statscout/1.0"})
            with _ur.urlopen(req, timeout=20) as r:
                markets = json.loads(r.read().decode()).get("markets", [])
            try:
                from .. import db as _dbmod
                _dbmod.cache_set(None, f"kalshi:{series}", markets)
            except Exception:
                pass
        _KALSHI_CACHE[ck] = (_t.time(), markets)
    from .calibrate import _normalize_team as _nt
    want = {_nt(t) for t in team_names if t}
    for m in markets:
        sub = (m.get("yes_sub_title") or "").strip()
        if not sub:
            continue
        ns = _nt(sub)
        # match on city/nickname words: "Tampa Bay" -> want contains "tampa bay buccaneers"
        if ns in want or any(ns in w or w in ns for w in want if len(ns) >= 4 and len(w) >= 4):
            # liquidity/freshness gate: thin or stale markets return (team, None) so the
            # caller treats them as no-vote, never as agreement. v2 payload keys are the
            # *_fp fixed-point fields; a MISSING field is unknown -> no vote, not 0.
            try:
                vol_raw = m.get("volume_fp", m.get("volume_24h_fp"))
                oi_raw = m.get("open_interest_fp")
                if vol_raw is None or oi_raw is None:
                    return sub, None  # unknown liquidity — can't certify the line, no vote
                vol = float(vol_raw)
                depth = float(oi_raw)
                lp_ts = m.get("last_price_time") or m.get("updated_time") or ""
                if not lp_ts:
                    lp_age = 1e18
                else:
                    import datetime as _dt
                    lp_dt = _dt.datetime.fromisoformat(lp_ts.replace("Z", "+00:00"))  # API timestamps are UTC
                    lp_age = _t.time() - lp_dt.timestamp()
            except Exception:
                return sub, None
            if vol < MIN_VOLUME or depth < MIN_DEPTH or lp_age > MAX_PRICE_AGE_S:
                return sub, None
            try:
                bid = float(m.get("yes_bid_dollars"))
                ask = float(m.get("yes_ask_dollars"))
                return sub, (bid + ask) / 2.0
            except (TypeError, ValueError):
                return sub, None
    return None


def espn_implied_for(db, event_id: str, market: str, outcome: str, max_age_min=MAX_SNAPSHOT_AGE_MIN):
    """Latest ESPN snapshot implied probability for a side, devigged where possible.
    Returns None if no recent ESPN data."""
    row = dbmod.latest_snapshot(db, event_id, market, outcome)
    if row is None or row["book"] is None or "espn" not in str(row["book"]):
        return None
    price = row["price"]
    if price is None:
        return None
    return om.breakeven_pct(price)


def espn_market_implied(db, event_id: str, market: str):
    """Devigged ESPN implied probs for a two-way market (h2h/spreads/totals).
    Returns {outcome: implied} or None."""
    import time as _t
    rows = db.execute(
        "SELECT outcome, price FROM odds_snapshots WHERE event_id=? AND market=? AND book LIKE 'espn-%'"
        " AND ts > ? ORDER BY ts DESC",
        (event_id, market, _t.time() - MAX_SNAPSHOT_AGE_MIN * 60),
    ).fetchall()
    prices = {}
    for r in rows:
        if r["price"] is not None:
            prices[r["outcome"]] = r["price"]
    if len(prices) < 2:
        return None
    names = list(prices.keys())
    p1, p2 = om.breakeven_pct(prices[names[0]]), om.breakeven_pct(prices[names[1]])
    # Shin devig (1992) - removes favorite-longshot bias per 98k-match study
    d1, d2 = om.devig_shin(p1, p2)
    return {names[0]: d1, names[1]: d2}


def cross_check(db, cand: dict, agree_tol: float = 0.04) -> dict:
    """Compare model's implied prob vs ESPN's devigged implied prob for the same side.

    Returns dict with:
      consensus: float 0-1 (1.0 = sources agree within tol, 0.0 = strong disagreement)
      cross_check: 'agree' | 'disagree' | 'no_espn_data'
      espn_implied: float or None
    """
    # Fallback picks (TheRundown free odds, ~10 min delayed): no second live source
    # to cross-check against — ESPN will disagree with stale lines. Return neutral
    # consensus so consensus_filter doesn't drop all fallback picks.
    if cand.get("fallback_source") or cand.get("fallback_degraded"):
        return {"consensus": 0.5, "cross_check": "no_espn_data", "espn_implied": None}
    espn_imp = espn_implied_for(db, cand["event_id"], cand["market"], cand["side"])
    model_imp = cand["implied"]

    # 2026-12-10: on neutral-site games the Odds-API nominal "home" side may not be ESPN's
    # homeAway home. The candidate carries _espn_is_home (set in main.run from ESPN's own
    # competitors); if ESPN says our side is the away team but the snapshot key matched the
    # nominal home, the comparison is against the wrong side — skip rather than manufacture
    # a false disagreement.
    if espn_imp is not None and cand.get("_espn_is_home") is False and cand.get("neutral_site") and cand.get("market") == "h2h":
        espn_imp = None  # neutral-site only: normal away teams keep their ESPN comparison

    if espn_imp is None:
        # Try market-level devig as a secondary source of truth
        mkt = espn_market_implied(db, cand["event_id"], cand["market"])
        if mkt and cand["side"] in mkt:
            espn_imp = mkt[cand["side"]]
        else:
            return {"consensus": 0.5, "cross_check": "no_espn_data", "espn_implied": None}

    diff = abs(model_imp - espn_imp)
    if diff <= agree_tol:
        consensus = 1.0 - (diff / agree_tol) * 0.5   # 1.0 down to 0.5 within tol
        check = "agree"
    else:
        consensus = max(0.0, 0.5 - (diff - agree_tol))  # falls to 0 as divergence grows
        check = "disagree"

    return {"consensus": consensus, "cross_check": check, "espn_implied": espn_imp}


def apply_cross_check(cands: list[dict], db, agree_tol: float = 0.04, kalshi_enabled: bool = True) -> list[dict]:
    """Attach cross_check + consensus to every candidate. Disagreeing picks get
    consensus lowered; callers can filter on consensus < threshold if desired.

    Kalshi (free prediction-market prices) is folded in as a BOOST-ONLY third vote:
    when a Kalshi market matches the event and agrees with the book implied within
    agree_tol, consensus is raised slightly; when it disagrees, consensus is left
    untouched (never lowered by Kalshi alone) until the ledger measures Kalshi's
    agreement rate. Events with no Kalshi market are never penalized."""
    out = []
    for c in cands:
        cc = cross_check(db, c, agree_tol=agree_tol)
        c = dict(c)
        c["cross_check"] = cc["cross_check"]
        c["consensus"] = cc["consensus"]
        c["espn_implied"] = cc["espn_implied"]
        # Kalshi third vote, h2h ONLY: kalshi_implied reads the game-winner series, so its implied is only comparable to a h2h side — on spreads/totals/props it would disagree by construction and shave consensus off good picks. Boost-only on disagree per the kalshi_implied docstring; no market without a Kalshi quote is penalized.
        if kalshi_enabled and c.get("market") == "h2h":
            teams = [t for t in str(c.get("event_label") or c.get("_teams") or "").split(" vs ") if t]
            k = kalshi_implied(c.get("sport", ""), teams + ([c.get("side")] if c.get("side") else []))
            if k and k[1] is not None:
                c["kalshi_implied"] = k[1]
                if abs(c["implied"] - k[1]) <= agree_tol:
                    c["consensus"] = min(1.0, c["consensus"] + 0.1)  # agree -> boost
                # disagree -> no change (boost-only)
            else:
                c["kalshi_implied"] = None
        out.append(c)
    return out


def consensus_filter(cands: list[dict], min_consensus: float = 0.3) -> list[dict]:
    """Drop picks where sources strongly disagree (consensus below floor)."""
    return [c for c in cands if c.get("consensus", 0.5) >= min_consensus]
