"""CLV: entry price vs the ONE fixed reference book (Pinnacle, eu region).
Picks without a Pinnacle close are flagged clv_excluded and excluded from CLV%.
Also: CLV delta in half-points (spreads/totals) or cents (ML), rolling CLV%, CLV volatility per league.
"""
from . import odds_math as om

REF_BOOK = "pinnacle"


def clv_delta(entry_price: float, close_price: float, market: str,
              entry_point: float | None = None, close_point: float | None = None, side: str = "") -> float:
    """Positive = beat the close. Spreads/totals: points (half-points) when points are
    present on both sides; falls back to price-cents for ML. ML: price cents.
    Totals orientation: for an Over, a LOWER entry line than close is better (closer to even on the over side), so delta = close_point - entry_point; for Under it's entry - close. Spreads: entry - close (more negative = better for favorite)."""
    if market in ("spreads", "totals") and entry_point is not None and close_point is not None:
        if market == "totals" and str(side).lower() == "over":
            return float(close_point) - float(entry_point)
        return float(entry_point) - float(close_point)
    return float(entry_price) - float(close_price)


def not_paper(db, table: str = "picks") -> str:
    """SQL predicate ' AND paper=0' when `table` has the paper column (real DBs post-2026-12-08
    migrate); empty string on minimal test schemas that lack it — those fixtures never
    insert paper rows, so no filter is needed there. Column presence is cached per table
    (keyed by id(db) so a fresh in-memory test DB is re-checked) — this sits on the hot path."""
    key = (id(db), table)
    hit = _PAPER_COLS.get(key)
    if hit is None:
        hit = "paper" in {r[1] for r in db.execute(f"PRAGMA table_info({table})").fetchall()}
        _PAPER_COLS[key] = hit
    return " AND paper=0" if hit else ""


_PAPER_COLS: dict = {}


def rolling_clv(db, limit=500, ledger: str = "picks") -> dict:
    """CLV% overall plus per-market avg_delta (spreads/totals in points, h2h in cents —
    different scales, so never blend them into one avg). ledger="prop_picks" reads the prop table."""
    _tbl = "prop_picks" if ledger == "prop_picks" else "picks"
    rows = db.execute(
        f"SELECT clv_delta, clv_excluded, market, ts FROM {_tbl} WHERE clv_delta IS NOT NULL AND clv_excluded=0" + not_paper(db, _tbl) + " ORDER BY ts DESC LIMIT ?",
        (limit,),
    ).fetchall()
    if not rows:
        return {"n": 0, "clv_pct": None, "avg_delta": None, "volatility": None, "by_market": {}}
    deltas = [r["clv_delta"] for r in rows]
    n = len(deltas)
    be = sum(1 for d in deltas if d > 0)
    mean = sum(deltas) / n
    var = sum((d - mean) ** 2 for d in deltas) / n
    from collections import defaultdict
    by_mkt = defaultdict(list)
    for r in rows:
        by_mkt[r["market"]].append(r["clv_delta"])
    per_market = {}
    for m, ds in by_mkt.items():
        mu = sum(ds) / len(ds)
        # 2026-12-10: keep the raw deltas so callers can compute a real Wilson CI over the
        # per-market CLV beat rate (a mean alone can't be turned into Bernoulli trials).
        per_market[m] = {"n": len(ds), "avg_delta": mu, "vol": (sum((d - mu) ** 2 for d in ds) / len(ds)) ** 0.5, "deltas": ds}
    n_excluded = db.execute("SELECT COUNT(*) c FROM picks WHERE clv_excluded=1" + not_paper(db, "picks")).fetchone()["c"]
    # 2026-12-09: Wilson 95% CI on clv_pct — a gate/pick type is only "proven" if the LOWER
    # bound is > 0, not just the point estimate (n=43 can't separate 0.55 from 0.50 otherwise).
    _z = 1.96
    _p = be / n
    _den = 1 + _z * _z / n
    _ctr = (_p + _z * _z / (2 * n)) / _den
    _hw = _z * ((_p * (1 - _p) / n + _z * _z / (4 * n * n)) ** 0.5) / _den
    # 2026-12-10 (swarm wave-3 #3): bucket CLV by hours-to-close, not raw age — line discovery
    # completes 1-7 days out (betbetter 11.7M snapshots), so CLV captured close to kickoff is the
    # stronger signal. picks carries pinnacle_close_ts (the close capture time); bucket on
    # (close_ts - ts) = how far before close we entered. Falls back to row age when close_ts is NULL.
    _by_age = {"same_day": {"n": 0, "beat": 0}, ">24h": {"n": 0, "beat": 0}}
    import time as _t
    _now = _t.time()
    _cols = {r[1] for r in db.execute(f"PRAGMA table_info({_tbl})").fetchall()}
    _has_close = "pinnacle_close_ts" in _cols
    rows2 = db.execute(
        f"SELECT clv_delta, ts{', pinnacle_close_ts' if _has_close else ''} FROM {_tbl} WHERE clv_delta IS NOT NULL AND clv_excluded=0" + not_paper(db, _tbl) + " ORDER BY ts DESC LIMIT ?",
        (limit,),
    ).fetchall()
    for _r in rows2:
        if _r["ts"] is None:
            continue
        _cts = float(_r["pinnacle_close_ts"]) if (_has_close and _r["pinnacle_close_ts"]) else _now
        _hrs_to_close = (_cts - float(_r["ts"])) / 3600.0
        _b = "same_day" if _hrs_to_close < 24 else ">24h"
        _by_age[_b]["n"] += 1
        if _r["clv_delta"] > 0:
            _by_age[_b]["beat"] += 1
    return {"n": n, "clv_pct": _p, "clv_ci": [_ctr - _hw, _ctr + _hw], "avg_delta": mean, "volatility": var ** 0.5, "n_excluded": n_excluded, "by_market": per_market, "by_age_bucket": _by_age}


def per_sport_clv(db) -> dict:
    """CLV stats keyed by sport (was misnamed per_league but keyed by market)."""
    rows = db.execute(
        "SELECT p.sport, p.market, p.clv_delta FROM picks p WHERE p.clv_delta IS NOT NULL AND p.clv_excluded=0" + not_paper(db, "picks")
    ).fetchall()
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        by[(r["sport"] or "?", r["market"])].append(r["clv_delta"])
    out = {}
    for (sport, m), ds in by.items():
        mean = sum(ds) / len(ds)
        out.setdefault(sport, {})[m] = {"n": len(ds), "mean": mean, "vol": (sum((d - mean) ** 2 for d in ds) / len(ds)) ** 0.5}
    return out


def per_team_clv(db, min_n=5) -> dict:
    """CLV by team (from picks.outcome for team markets). Surfaces always-fade leaks:
    teams where we consistently lose CLV. min_n filters noise. Returns
    {team: {"n", "clv_pct", "avg_delta", "vol"}} sorted worst-first."""
    rows = db.execute(
        "SELECT outcome, clv_delta FROM picks WHERE clv_delta IS NOT NULL AND clv_excluded=0 "
        "AND market IN ('h2h','spreads','totals')" + not_paper(db, "picks")
    ).fetchall()
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        by[r["outcome"]].append(r["clv_delta"])
    out = {}
    for team, ds in by.items():
        if len(ds) < min_n:
            continue
        n = len(ds)
        mean = sum(ds) / n
        out[team] = {
            "n": n,
            "clv_pct": sum(1 for d in ds if d > 0) / n,
            "avg_delta": mean,
            "vol": (sum((d - mean) ** 2 for d in ds) / n) ** 0.5,
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["avg_delta"]))
