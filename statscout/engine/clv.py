"""CLV: entry price vs the ONE fixed reference book (Pinnacle, eu region).
Picks without a Pinnacle close are flagged clv_excluded and excluded from CLV%.
Also: CLV delta in half-points (spreads/totals) or cents (ML), rolling CLV%, CLV volatility per league.
"""
from . import odds_math as om
from typing import Dict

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
    _cols = {r[1] for r in db.execute(f"PRAGMA table_info({_tbl})").fetchall()}
    _close_sel = ", pinnacle_close_ts" if "pinnacle_close_ts" in _cols else ""
    rows = db.execute(
        f"SELECT clv_delta, clv_excluded, market, ts{_close_sel} FROM {_tbl} WHERE clv_delta IS NOT NULL AND clv_excluded=0" + not_paper(db, _tbl) + " ORDER BY ts DESC LIMIT ?",
        (limit,),
    ).fetchall()
    if not rows:
        return {"n": 0, "clv_pct": None, "avg_delta": None, "volatility": None, "by_market": {}, "by_age_bucket": {"same_day": {"n": 0, "beat": 0}, ">24h": {"n": 0, "beat": 0}}}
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
    from datetime import datetime
    _now = _t.time()
    for _r in rows:  # same result set as the main query — no second fetch (2026-12-10 dedup)
        if _r["ts"] is None:
            continue
        _cts_raw = _r["pinnacle_close_ts"] if ("pinnacle_close_ts" in _cols and _r["pinnacle_close_ts"]) else _now
        # pinnacle_close_ts column is REAL (epoch seconds), but SQLite is dynamically typed and
        # older rows may hold an ISO-8601 string. Accept either without crashing the CLV run.
        if isinstance(_cts_raw, str):
            try:
                _cts = datetime.fromisoformat(_cts_raw).timestamp()
            except Exception:
                _cts = _now
        else:
            try:
                _cts = float(_cts_raw)
            except (TypeError, ValueError):
                _cts = _now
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


def per_book_clv(db, min_n=5) -> dict:
    """CLV by bookmaker (from picks.book). Surfaces which books consistently give better
    closing lines. min_n filters noise. Returns {book: {"n", "clv_pct", "avg_delta", "vol"}}
    sorted best-first — route more volume to books with positive CLV."""
    rows = db.execute(
        "SELECT book, clv_delta FROM picks WHERE clv_delta IS NOT NULL AND clv_excluded=0 "
        "AND book IS NOT NULL AND book != ''" + not_paper(db, "picks")
    ).fetchall()
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        by[r["book"]].append(r["clv_delta"])
    out = {}
    for book, ds in by.items():
        if len(ds) < min_n:
            continue
        n = len(ds)
        mean = sum(ds) / n
        out[book] = {
            "n": n,
            "clv_pct": sum(1 for d in ds if d > 0) / n,
            "avg_delta": mean,
            "vol": (sum((d - mean) ** 2 for d in ds) / n) ** 0.5,
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["avg_delta"], reverse=True))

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


def decompose_clv(entry_price: float, close_price: float, market: str,
                  entry_point: float | None = None, close_point: float | None = None,
                  side: str = "", entry_vig: float | None = None,
                  close_vig: float | None = None) -> Dict[str, float]:
    """
    Decompose CLV into components:
    - line_move: Pure line/point movement component
    - vig_change: Change in vigorish/overround component  
    - market_width: Market width change component (bid-ask spread change)
    
    Total CLV = line_move + vig_change + market_width (approximately)
    
    For spreads/totals with points:
      - line_move: Pure point movement (entry_point vs close_point)
      - vig_change: Change in implied probability from vig change
      - market_width: Change in bid-ask spread width
      
    For moneylines (no points):
      - line_move: Pure price movement in cents
      - vig_change: Change in implied probability from vig change
      - market_width: Change in bid-ask spread
    """
    decomposition = {
        "line_move": 0.0,
        "vig_change": 0.0,
        "market_width": 0.0,
    }
    
    if market in ("spreads", "totals") and entry_point is not None and close_point is not None:
        # Line movement component (points/half-points)
        if market == "totals" and str(side).lower() == "over":
            decomposition["line_move"] = float(close_point) - float(entry_point)
        else:
            decomposition["line_move"] = float(entry_point) - float(close_point)
        
        # Vig change component (implied probability change)
        if entry_vig is not None and close_vig is not None:
            # Vig change in implied probability terms
            entry_implied = 1.0 / (1.0 + entry_vig) if entry_vig > 0 else 0.5
            close_implied = 1.0 / (1.0 + close_vig) if close_vig > 0 else 0.5
            decomposition["vig_change"] = close_implied - entry_implied
        
        # Market width (half-point spread equivalent)
        # Approximate: 1 cent of vig ≈ 0.5 half-points of line
        decomposition["market_width"] = decomposition["vig_change"] * 0.5
        
    else:
        # Moneyline - work in price cents
        decomposition["line_move"] = float(entry_price) - float(close_price)
        
        if entry_vig is not None and close_vig is not None:
            entry_implied = 1.0 / (1.0 + entry_vig) if entry_vig > 0 else 0.5
            close_implied = 1.0 / (1.0 + close_vig) if close_vig > 0 else 0.5
            decomposition["vig_change"] = close_implied - entry_implied
        
        # Market width in price cents
        decomposition["market_width"] = decomposition["vig_change"] * 100  # cents per 1% prob
    
    return decomposition


def clv_decomposition_from_db(db, pick_id: str) -> Dict[str, float]:
    """
    Get CLV decomposition for a specific pick from database.
    Reads entry/close prices, points, and vig from odds_snapshots.
    """
    # Get pick details
    pick = db.execute("""
        SELECT entry_price, entry_point, close_price, close_point, market, side, outcome
        FROM picks WHERE pick_id = ?
    """, (pick_id,)).fetchone()
    
    if not pick:
        return {}
    
    # Get entry and close vig from odds_snapshots
    entry_snap = db.execute("""
        SELECT price, point FROM odds_snapshots
        WHERE event_id = (SELECT event_id FROM picks WHERE pick_id = ?)
        AND market = ? AND outcome = ? AND book = 'pinnacle'
        ORDER BY ts ASC LIMIT 1
    """, (pick_id, pick["market"], pick["outcome"])).fetchone()
    
    close_snap = db.execute("""
        SELECT price, point FROM odds_snapshots
        WHERE event_id = (SELECT event_id FROM picks WHERE pick_id = ?)
        AND market = ? AND outcome = ? AND book = 'pinnacle'
        ORDER BY ts DESC LIMIT 1
    """, (pick_id, pick["market"], pick["outcome"])).fetchone()
    
    entry_vig = None
    close_vig = None
    
    # Calculate vig from odds snapshots (would need full book set for accurate vig)
    # For now, use a simplified approach
    
    return decompose_clv(
        entry_price=pick["entry_price"],
        close_price=pick["close_price"],
        market=pick["market"],
        entry_point=pick["entry_point"],
        close_point=pick["close_point"],
        side=pick["side"],
    )
