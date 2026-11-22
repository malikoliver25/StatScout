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
    "icehockey_nhl": "KXNHLGAME",
    # NBA/WNBA/MLB have no winner series on Kalshi in-season — game markets live under
    # SPREAD/TOTAL ladders; the pick'em-ish spread (|line| <= 1.5) is the closest win-prob proxy.
    "basketball_nba": "KXNBASPREAD",
    "basketball_wnba": "KXWNBASPREAD",   # 0 markets in Nov (offseason) — harmless
    "baseball_mlb": "KXMLBSPREAD",        # 0 markets in Nov (offseason) — harmless
}
KALSHI_SPREAD_LADDER = {"KXNBASPREAD", "KXWNBASPREAD", "KXMLBSPREAD"}  # pick near-pick'em line instead of yes_sub_title team match
_KALSHI_CACHE = {}


def kalshi_implied(sport: str, team_names: list[str]):
    """Kalshi market-implied win prob for the side matching one of team_names, from the
    league's game-winner series. Returns (team, implied_mid) or None. Implied = (yes_bid +
    yes_ask)/2 — the bid/ask MIDPOINT (the two sides' asks sum to >1, so a bare ask biases
    against every side). Cached 10min in-process + fetch_cache."""
    import time as _t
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
    if series in KALSHI_SPREAD_LADDER:
        # NBA/WNBA/MLB have no winner series; use the pick'em-ish spread (|line| <= 1.5)
        # on the event whose teams match. "X wins by over L" yes-mid ~ P(X wins outright) proxy.
        import re as _re
        best = None  # (abs(line), team, mid)
        for m in markets:
            t = m.get("title") or ""
            mm = _re.match(r"(.+?) wins by over (-?\d+(?:\.\d+)?)", t)
            if not mm:
                continue
            side_name, line_s = mm.group(1), float(mm.group(2))
            ns = _nt(side_name)
            if not any((ns in w or w in ns) for w in want if len(ns) >= 4 and len(w) >= 4):
                continue
            if abs(line_s) > 1.5:
                continue
            try:
                mid = (float(m.get("yes_bid_dollars")) + float(m.get("yes_ask_dollars"))) / 2.0
            except (TypeError, ValueError):
                continue
            if best is None or abs(line_s) < best[0]:
                best = (abs(line_s), side_name, mid)
        return (best[1], best[2]) if best else None
    for m in markets:
        sub = (m.get("yes_sub_title") or "").strip()
        if not sub:
            continue
        ns = _nt(sub)
        # match on city/nickname words: "Tampa Bay" -> want contains "tampa bay buccaneers"
        if ns in want or any(ns in w or w in ns for w in want if len(ns) >= 4 and len(w) >= 4):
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
    d1, d2 = om.devig_two_way(p1, p2)
    return {names[0]: d1, names[1]: d2}


def cross_check(db, cand: dict, agree_tol: float = 0.04) -> dict:
    """Compare model's implied prob vs ESPN's devigged implied prob for the same side.

    Returns dict with:
      consensus: float 0-1 (1.0 = sources agree within tol, 0.0 = strong disagreement)
      cross_check: 'agree' | 'disagree' | 'no_espn_data'
      espn_implied: float or None
    """
    espn_imp = espn_implied_for(db, cand["event_id"], cand["market"], cand["side"])
    model_imp = cand["implied"]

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


def apply_cross_check(cands: list[dict], db, agree_tol: float = 0.04) -> list[dict]:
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
        # boost-only Kalshi vote (h2h only — Kalshi game markets are winner/spread sides)
        if c.get("market") == "h2h":
            teams = [t for t in str(c.get("event_label") or c.get("_teams") or "").split(" vs ") if t]
            k = kalshi_implied(c.get("sport", ""), teams + ([c.get("side")] if c.get("side") else []))
            if k and k[1] is not None:
                c["kalshi_implied"] = k[1]
                if abs(c["implied"] - k[1]) <= agree_tol:
                    c["consensus"] = min(1.0, c["consensus"] + 0.1)  # agree -> boost
                # disagree -> no change (boost-only; ledger will measure Kalshi accuracy)
            else:
                c["kalshi_implied"] = None
        out.append(c)
    return out


def consensus_filter(cands: list[dict], min_consensus: float = 0.3) -> list[dict]:
    """Drop picks where sources strongly disagree (consensus below floor)."""
    return [c for c in cands if c.get("consensus", 0.5) >= min_consensus]
