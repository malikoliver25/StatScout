"""Win-rate calibration: bins settled picks by model_prob and returns the actual
observed win rate in each bin. Future picks get their model_prob adjusted toward
the empirical rate, so '60% win' means ~60% historically, not just the model's
opinion. Bins with too few samples fall back to the raw probability.

Also: auto weight tuning from CLV feedback, model version comparison, and
historical backtest support.
"""
import math
import json
import time
from functools import lru_cache
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any, Optional, Tuple

from .utils import (
    _days_back, _map_days, _normalize_team,
    not_paper as _not_paper_util,
    _sport_key, _team_to_abbr,
    _validate_prob, _american_to_decimal, _decimal_to_american,
)
from ..fetch import league_apis as la
from ..fetch import espn as espn_fetch


def _not_paper(db, table: str = "picks") -> str:
    """' AND paper=0' when the table has the paper column; '' on minimal test schemas."""
    return _not_paper_util(db, table)

CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]  # local copy — score.py imports from here (circular otherwise)
BIN_EDGES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
# Per-market calibration bins (2026-12: research shows per-market calibration significantly improves Brier/log-loss)
MARKET_BIN_EDGES = {
    "spreads": [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    "totals": [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    "props": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    "h2h": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
    "parlay": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
}
MIN_SAMPLES = 5  # don't trust a bin until it has at least this many settled picks
MIN_LEDGER = 30  # 2026-12-02: ledger has 34 graded picks — at 100 the calibrator never remapped and raw
                  # model_prob (systematically overconfident, esp. edge>=0.12 tail) flowed straight into
                  # edge/EV/stakes. 30 = enough that per-bin remap is meaningful; below that, raw passes.


def _bin_index(prob: float, family: str = "") -> int:
    """Get bin index using per-market calibration bins if family specified, else global BIN_EDGES."""
    prob = max(0.50, min(0.99, prob))
    edges = MARKET_BIN_EDGES.get(family, BIN_EDGES) if family else BIN_EDGES
    for i in range(len(edges) - 1):
        if edges[i] <= prob < edges[i + 1]:
            return i
    return len(edges) - 2


def _market_family(market: str) -> str:
    """2026-12-03: coarse market family for per-family calibration bins."""
    m = (market or "").lower()
    if mkt_is_h2h_family(m):
        return "h2h"
    if mkt_is_spread_family(m):
        return "spreads"
    if mkt_is_total_family(m):
        return "totals"
    if m == "parlay":
        return "parlay"
    if m.startswith("player_"):
        return "props"
    return ""


_PLATT_CACHE = {}


def _platt_fit(db, ledger: str, family: str):
    """2026-12-09: Platt scaling — fit logit(p_win) = a*logit(p_model) + b by gradient descent on the
    settled ledger (family-scoped, falling back to all rows). Two parameters survive small n where
    isotonic/bins overfit. Returns (a, b) or None when < MIN_LEDGER rows. Cached 60s."""
    import time as _t, math as _m
    ck = (id(db), ledger, family)
    if ck in _PLATT_CACHE and _t.time() - _PLATT_CACHE[ck][0] < 60:
        return _PLATT_CACHE[ck][1]
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"  # void/push carry no binary outcome
    ).fetchall()
    pts = []
    for r in rows:
        if family and _market_family(r["market"] or "") != family and family != "":
            continue
        p = max(1e-4, min(1 - 1e-4, float(r["model_prob"])))
        y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
        pts.append((_m.log(p / (1 - p)), y))
    if len(pts) < MIN_LEDGER:
        _PLATT_CACHE[ck] = (_t.time(), None)
        return None
    # degenerate ledger (all wins or all losses) — Platt would fit a degenerate sigmoid; skip
    _yw = sum(y for _, y in pts)
    if _yw == 0 or _yw == len(pts):
        _PLATT_CACHE[ck] = (_t.time(), None)
        return None
    a, b = 1.0, 0.0
    lr = 0.1
    for _ in range(500):
        ga = gb = 0.0
        for lp, y in pts:
            z = a * lp + b
            pr = 1.0 / (1.0 + _m.exp(-max(-30, min(30, z))))
            e = pr - y
            ga += e * lp
            gb += e
        a -= lr * ga / len(pts)
        b -= lr * gb / len(pts)
    _PLATT_CACHE[ck] = (_t.time(), (a, b))
    return a, b


_WF_CACHE = {}


def walk_forward_cert(db, ledger: str = "picks", min_train: int = 30, min_test: int = 10):
    """2026-12-10 (#17): walk-forward pre-live certification per market family.
    Fit Platt on rows graded BEFORE the 80/20 split point (result_graded_ts), then measure
    held-out Brier on the tail. A family ships uncalibrated-only if its held-out Brier beats
    the raw-model baseline (arXiv 2303.06021: WF certification > in-sample, +603% IS vs
    -82.6% WF example). Returns {family: {"ok","n_train","n_test","brier_wf","brier_raw"}}."""
    import time as _t, math as _m
    ck = (id(db), ledger)
    if ck in _WF_CACHE and _t.time() - _WF_CACHE[ck][0] < 300:
        return _WF_CACHE[ck][1]
    # 2026-12-10: minimal test schemas lack result_graded_ts — fall back to ts, else no cert (empty).
    _cols = {r[1] for r in db.execute(f"PRAGMA table_info({ledger})").fetchall()}
    _ts_col = "result_graded_ts" if "result_graded_ts" in _cols else ("ts" if "ts" in _cols else None)
    if _ts_col is None:
        return {}
    rows = db.execute(
        f"SELECT model_prob, result, market, {_ts_col} AS gts FROM {ledger} "
        f"WHERE result IN ('win','loss') AND model_prob IS NOT NULL AND {_ts_col} IS NOT NULL{_not_paper(db, ledger)} "
        f"ORDER BY {_ts_col}"
    ).fetchall()
    out = {}
    if len(rows) >= min_train + min_test:
        cut = int(len(rows) * 0.8)
        train, test = rows[:cut], rows[cut:]
        from collections import defaultdict as _dd
        fam_train = _dd(list); fam_test = _dd(list)
        for r in train:
            fam_train[_market_family(r["market"] or "")].append(r)
        for r in test:
            fam_test[_market_family(r["market"] or "")].append(r)
        for fam, tr in fam_train.items():
            if len(tr) < min_train:
                continue
            pts = [(_m.log(max(1e-4, min(1 - 1e-4, float(r["model_prob"]))) / max(1e-4, 1 - min(1 - 1e-4, float(r["model_prob"])))), 1.0 if str(r["result"]).strip().lower() == "win" else 0.0) for r in tr]
            a, b = 1.0, 0.0
            for _ in range(500):
                ga = gb = 0.0
                for lp, y in pts:
                    z = a * lp + b
                    pr = 1.0 / (1.0 + _m.exp(-max(-30, min(30, z))))
                    e = pr - y; ga += e * lp; gb += e
                a -= 0.1 * ga / len(pts); b -= 0.1 * gb / len(pts)
            te = fam_test.get(fam, [])
            if len(te) < min_test:
                continue
            brier_wf = brier_raw = 0.0
            for r in te:
                p = max(1e-4, min(1 - 1e-4, float(r["model_prob"])))
                y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
                lp = _m.log(p / (1 - p))
                pw = 1.0 / (1.0 + _m.exp(-max(-30, min(30, a * lp + b))))
                brier_wf += (pw - y) ** 2; brier_raw += (p - y) ** 2
            brier_wf /= len(te); brier_raw /= len(te)
            out[fam] = {"ok": brier_wf <= brier_raw, "n_train": len(tr), "n_test": len(te), "brier_wf": round(brier_wf, 4), "brier_raw": round(brier_raw, 4)}
    _WF_CACHE[ck] = (_t.time(), out)
    return out


def get_auto_kill_list(db, ledger: str = "picks", auto_expire_days: int = 30) -> Dict[str, List[str]]:
    """Get current auto-kill list from database, excluding expired entries.
    
    Returns:
        Dict with 'markets' and 'teams' keys containing lists of auto-killed items.
    """
    # Create table if not exists
    db.execute("""
        CREATE TABLE IF NOT EXISTS auto_kill_list (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_type TEXT NOT NULL,  -- 'market' or 'team'
            item_name TEXT NOT NULL,
            reason TEXT,
            added_ts INTEGER NOT NULL,
            expires_ts INTEGER NOT NULL,
            active INTEGER DEFAULT 1
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS idx_auto_kill_active ON auto_kill_list(active, item_type)")
    db.commit()
    
    now = int(time.time())
    # Clean expired
    db.execute(
        "UPDATE auto_kill_list SET active = 0 WHERE expires_ts < ? AND active = 1",
        (now,)
    )
    db.commit()
    
    # Get active items
    rows = db.execute("""
        SELECT item_type, item_name, reason FROM auto_kill_list
        WHERE active = 1 AND expires_ts > ?
    """, (now,)).fetchall()
    
    markets = []
    teams = []
    for row in rows:
        if row["item_type"] == "market":
            markets.append(row["item_name"])
        elif row["item_type"] == "team":
            teams.append(row["item_name"])
    
    return {"markets": markets, "teams": teams}


def add_to_auto_kill_list(db, item_type: str, item_name: str, reason: str, 
                          auto_expire_days: int = 30) -> None:
    """Add item to auto-kill list with expiration."""
    import time
    now = int(time.time())
    expires_ts = now + auto_expire_days * 86400
    
    db.execute("""
        INSERT OR REPLACE INTO auto_kill_list 
        (item_type, item_name, reason, added_ts, expires_ts, active)
        VALUES (?, ?, ?, ?, ?, 1)
    """, (item_type, item_name, reason, now, expires_ts))
    db.commit()


def update_auto_kill_list(db, ledger: str = "picks", 
                          min_n_market: int = 30, min_n_team: int = 15,
                          max_avg_delta: float = -0.005,
                          auto_expire_days: int = 30) -> Dict[str, List[str]]:
    """Update auto-kill list based on walk-forward and CLV performance.
    
    Called periodically (e.g., daily) to refresh the auto-kill list.
    """
    from .clv import per_team_clv, rolling_clv
    from .calibrate import walk_forward_cert
    
    # Get walk-forward results
    wf_results = walk_forward_cert(db, ledger=ledger, min_train=30, min_test=10)
    
    # Get CLV for teams
    team_clv = per_team_clv(db, min_n=min_n_team)
    
    # Get rolling CLV by market family
    rolling = rolling_clv(db, ledger=ledger)
    
    # Identify failing markets from walk-forward
    failing_markets = set()
    for fam, data in wf_results.items():
        if data.get("ok", True) == False:
            failing_markets.add(fam)
    
    # Identify leaking markets from CLV
    leaking_markets = set()
    for fam, data in rolling.items():
        if data.get("n", 0) >= min_n_market:
            avg_delta = data.get("avg_delta", 0)
            clv_pct = data.get("clv_pct", 0.5)
            if avg_delta < max_avg_delta or clv_pct < 0.5:
                leaking_markets.add(fam)
    
    # Identify leaking teams
    leaking_teams = set()
    for team, data in team_clv.items():
        if data.get("avg_delta", 0) < max_avg_delta or data.get("clv_pct", 0.5) < 0.5:
            leaking_teams.add(team)
    
    # Combine all kill criteria
    auto_kill_markets = failing_markets | leaking_markets
    auto_kill_teams = leaking_teams
    
    # Add to database
    for market in auto_kill_markets:
        reason = "walk_forward_fail" if market in failing_markets else "clv_leak"
        add_to_auto_kill_list(db, "market", market, reason, auto_expire_days)
    
    for team in auto_kill_teams:
        add_to_auto_kill_list(db, "team", team, "clv_leak", auto_expire_days)
    
    # Return current list
    return get_auto_kill_list(db, ledger, auto_expire_days)


def check_wr_floor(db, cfg: dict | None = None) -> dict:
    """Check win-rate floor per market family against config.

    Returns a dict keyed by family name with:
        status: "pass" | "fail" | "insufficient_sample" | "disabled"
        wr: float or None
        n: int
        floor: float or None
    paper=0 (live) rows only; paper=1 shadow rows excluded.
    """
    import json as _json
    _cfg = cfg or {}
    _wr_cfg = _cfg.get("wr_floor", {})
    if not _wr_cfg.get("enabled", False):
        return {"enabled": False}
    _default_min_n = int(_wr_cfg.get("min_n", 15))
    _families = _wr_cfg.get("families", {})
    result = {"enabled": True}
    for _fam_name, _fam_cfg in _families.items():
        _floor = float(_fam_cfg.get("floor", 0.0))
        _min_n = int(_fam_cfg.get("min_n", _default_min_n))
        if _fam_name == "picks_pregame":
            _ledger = "picks"
            _market_pred = " AND market!='parlay' AND (live=0 OR live IS NULL)"
        elif _fam_name == "picks_inplay":
            _ledger = "picks"
            _market_pred = " AND market!='parlay' AND live=1"
        elif _fam_name == "props_pregame":
            _ledger = "prop_picks"
            _market_pred = " AND (market LIKE 'player_%' OR market LIKE 'prop_%') AND (live=0 OR live IS NULL)"
        elif _fam_name == "props_inplay":
            _ledger = "prop_picks"
            _market_pred = " AND (market LIKE 'player_%' OR market LIKE 'prop_%') AND live=1"
        elif _fam_name == "parlays_pregame":
            _ledger = "picks"
            _market_pred = " AND market='parlay' AND (event_id NOT LIKE 'sgp:%' AND event_id NOT LIKE 'prop-sgp:%') AND (live=0 OR live IS NULL)"
        elif _fam_name == "parlays_inplay":
            _ledger = "picks"
            _market_pred = " AND market='parlay' AND (event_id LIKE 'sgp:%' OR event_id LIKE 'prop-sgp:%') AND live=1"
        elif _fam_name == "sgps_pregame":
            _ledger = "picks"
            _market_pred = " AND market='parlay' AND (event_id LIKE 'sgp:%' OR event_id LIKE 'prop-sgp:%') AND (live=0 OR live IS NULL)"
        elif _fam_name == "sgps_inplay":
            _ledger = "picks"
            _market_pred = " AND market='parlay' AND (event_id LIKE 'sgp:%' OR event_id LIKE 'prop-sgp:%') AND live=1"
        else:
            _ledger = "picks"
            _market_pred = ""
        try:
            _row = db.execute(
                f"SELECT COUNT(*) as n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) as wins "
                f"FROM {_ledger} WHERE paper=0 AND result IN ('win','loss'){_market_pred}"
            ).fetchone()
        except Exception:
            result[_fam_name] = {"status": "error", "wr": None, "n": 0, "floor": _floor}
            continue
        _n = int(_row["n"] or 0)
        _wins = int(_row["wins"] or 0)
        _wr = round(_wins / _n, 4) if _n > 0 else None
        if _n < _min_n:
            result[_fam_name] = {"status": "insufficient_sample", "wr": _wr, "n": _n, "floor": _floor}
        elif _wr is not None and _wr >= _floor:
            result[_fam_name] = {"status": "pass", "wr": _wr, "n": _n, "floor": _floor}
        else:
            result[_fam_name] = {"status": "fail", "wr": _wr, "n": _n, "floor": _floor}
    return result


_SCORE_CACHE = {}


def prob_scores(db, ledger: str = "picks", family: str = "", limit: int = 1000) -> dict:
    """2026-12-04: proper scoring rules on settled picks — Brier score mean((p-o)^2) and log-loss
    -[o*ln p + (1-o)*ln(1-p)], plus calibration intercept. Complements _calibration_bins (which bins
    win rates, not squared error). family "" = all; else h2h/spreads/totals/props/parlay. Cached 60s."""
    import time as _t, math as _m
    now = _t.time()
    ck = ("scores", ledger, family, limit)
    cached = _SCORE_CACHE.get(ck)
    if cached and now - cached[0] < 60 and cached[1] is not None:
        return cached[1]
    # 2026-12-04: pushes/voids have no binary outcome — exclude from Brier/log-loss (same treatment
    # CLV gets via clv_excluded); folding a push into 0 or 1 corrupts both scores
    where = "result IN ('win','loss') AND model_prob IS NOT NULL AND model_prob > 0 AND model_prob < 1"
    fam_pred = ""
    if family == "h2h":
        fam_pred = " AND market='h2h'"
    elif family == "spreads":
        fam_pred = " AND market IN ('spreads','alternate_spreads')"
    elif family == "totals":
        fam_pred = " AND market IN ('totals','team_totals')"
    elif family == "props":
        fam_pred = " AND (market LIKE 'player_%' OR market LIKE 'prop_%')"  # 2026-12-05: parens — bare OR bound loose and widened the props family scope
    elif family == "parlay":
        fam_pred = " AND market='parlay'"
    try:
        rows = db.execute(
            f"SELECT model_prob, result, market FROM {ledger} WHERE {where}{fam_pred} ORDER BY ts DESC LIMIT ?",
            (limit,)).fetchall()
    except Exception:
        _SCORE_CACHE[ck] = (now, None)
        return None
    if not rows:
        _SCORE_CACHE[ck] = (now, None)
        return None
    brier = 0.0
    ll = 0.0
    n = 0
    wins = 0
    for r in rows:
        # Gate on calibrated probability (what actually ships after score.py wiring),
        # not raw model_prob — otherwise miscalibrated raw probs pause a family
        # forever and it can never build better history.
        p_raw = float(r["model_prob"])
        p = min(max(calibrate(db, p_raw, ledger=ledger, market=r["market"] or ""), 1e-6), 1 - 1e-6)
        o = 1.0 if r["result"] == "win" else 0.0
        brier += (p - o) ** 2
        ll += -(o * _m.log(p) + (1 - o) * _m.log(1 - p))
        n += 1
        wins += 1 if r["result"] == "win" else 0
    out = {"n": n, "brier": round(brier / n, 4), "log_loss": round(ll / n, 4),
           "win_rate": round(wins / n, 4), "mean_prob": round(sum(p for p in [min(max(float(r["model_prob"]),1e-6),1-1e-6) for r in rows]) / n, 4)}
    _SCORE_CACHE[ck] = (now, out)
    return out


def _calibration_bins(db, ledger: str = "picks", family: str = "", exact_market: str = "") -> tuple[list[int], list[int]] | None:
    """One ledger scan -> per-bin (wins, total). 2026-12-03: when `family` is given the bins
    cover only that market family (h2h/spreads/totals/props/parlay); if `exact_market` is given
    the bins cover only that specific market; if the family's settled rows are below MIN_LEDGER
    the all-ledger bins are returned instead. Process-cached 60s."""
    import time as _t
    now = _t.time()
    ck = ("bins", ledger, family, exact_market)
    cached = _BIN_CACHE.get(ck)
    if cached and now - cached[0] < 60 and cached[1] is not None:
        return cached[1]
    where = "result IN ('win','loss') AND model_prob IS NOT NULL"  # 2026-12-09: void/push excluded, not folded into losses; calibration uses all settled graded rows (paper included) since predictive accuracy is identical regardless of stake
    if exact_market:
        where += " AND market=?"
    elif family:
        # family predicates mirror _market_family without importing at module scope cycle
        if family == "h2h":
            where += " AND (market='h2h' OR market LIKE 'h2h_%')"
        elif family == "spreads":
            where += " AND market LIKE '%spread%'"
        elif family == "totals":
            where += " AND market LIKE '%total%'"
        elif family == "parlay":
            where += " AND market='parlay'"
        elif family == "props":
            where += " AND market LIKE 'player_%'"
    params = []
    if exact_market:
        params.append(exact_market)
    rows = db.execute(
        # bin on model_prob against each market's own graded outcome: spreads grade on COVER and
        # since c015856 model_prob on spreads IS P(cover) — self-consistent; h2h grades on win and
        # model_prob is P(win). win_prob column is analysis-only, never binned here.
        f"SELECT model_prob, result FROM {ledger} WHERE {where}"  # manual 'took' rows have NULL model_prob; _bin_index(None) raises
    , tuple(params)).fetchall()
    if len(rows) < MIN_LEDGER and family:
        return _calibration_bins(db, ledger, "", exact_market)  # thin family -> global bins
    if len(rows) < MIN_LEDGER:
        _BIN_CACHE[ck] = (now, None)
        return None
    # Use the correct number of bins for this family
    edges = MARKET_BIN_EDGES.get(family or exact_market, BIN_EDGES)
    wins = [0] * (len(edges) - 1)
    total = [0] * (len(edges) - 1)
    for r in rows:
        bi = _bin_index(r["model_prob"], family or exact_market)
        total[bi] += 1
        if r["result"] and r["result"].strip().lower() == "win":
            wins[bi] += 1
    _BIN_CACHE[ck] = (now, (wins, total))
    return wins, total


_BIN_CACHE: dict = {}


def calibrate(db, model_prob: float, ledger: str = "picks", market: str = "") -> float:
    """Return the calibrated (empirically observed) win probability for a given
    model_prob. 2026-12-03: bins are PER MARKET FAMILY (h2h/spreads/totals/props/other) —
    the ledger showed totals miscalibrated in the opposite direction from spreads, so one
    global bin set mixed them. Falls back to the global bins when the family's settled
    rows are below MIN_LEDGER. Falls back to raw model_prob when no settled data exists."""
    fam = _market_family(market) if market else ""
    bt = _calibration_bins(db, ledger, fam)
    if bt is None:
        return model_prob
    wins, total = bt
    # 2026-12-28: per-market calibration. Pooling all props into one "props" family inflated
    # thin markets (e.g. NHL player_goals, 50% actual, n=6) to the pooled family rate (0.8389).
    # Calibrate only when the specific market has its own settled history; otherwise ship raw.
    if market:
        _mkt_rows = db.execute(
            f"SELECT count(*), sum(result='win') FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL AND market=?",
            (market,),
        ).fetchone()
        if _mkt_rows and _mkt_rows[0] >= MIN_LEDGER:
            bt = _calibration_bins(db, ledger, exact_market=market)
            if bt is not None:
                wins, total = bt
                bi = _bin_index(model_prob, market)
                edges = MARKET_BIN_EDGES.get(market, BIN_EDGES)
                if total[bi] >= MIN_SAMPLES:
                    return min(1.0, max(0.0, wins[bi] / total[bi]))
        # thin specific market: ship raw rather than inheriting the pooled family rate
        return model_prob
    bi = _bin_index(model_prob, fam)
    # Use family-specific edges for array bounds
    edges = MARKET_BIN_EDGES.get(fam, BIN_EDGES)
    # 2026-12-03: calibrate the DELTA (model vs market), not the raw level. The raw global win
    # rate (~0.11 on a ledger dominated by kill-listed totals/parlays) is not the right prior for
    # a pick the gates already selected on edge; it collapsed every mid-range candidate to ~0 and
    # zeroed the pool at min_model_prob (run 47011392382: 862 -> 0). Instead: expected win rate at
    # model_prob p is the market-implied breakeven at the avg price in that bin; calibration then
    # measures whether the model beats the market in that bin (the quantity the edge gate cares
    # about). Fallback chain: bin's own lift over breakeven -> global lift -> raw prob.
    # 2026-12-03: lift/breakeven rows are bucketed PER MARKET FAMILY too — a totals candidate
    # must not inherit the spreads' (or parlays') observed lift. market column exists on both
    # picks and prop_picks.
    rows = db.execute(
        f"SELECT model_prob, implied_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL AND implied_prob IS NOT NULL"
    ).fetchall()
    lift = {}   # default: empty lift when < MIN_LEDGER rows (no calibration signal)
    bin_be = {}
    bin_res = {}
    global_lift = 0.0
    if len(rows) >= MIN_LEDGER:
        from collections import defaultdict
        fam_be = defaultdict(lambda: defaultdict(list)); fam_res = defaultdict(lambda: defaultdict(list))
        for r in rows:
            f = _market_family(r["market"] or "")
            b = _bin_index(r["model_prob"], f)
            fam_be[f][b].append(r["implied_prob"]); fam_res[f][b].append(1 if str(r["result"]).strip().lower() == "win" else 0)
        def _family_lift(f):
            bin_be, bin_res = fam_be.get(f, {}), fam_res.get(f, {})
            lift_loc = {}
            for b in range(len(MARKET_BIN_EDGES.get(f, BIN_EDGES)) - 1):
                if bin_res.get(b):
                    be = sum(bin_be[b]) / len(bin_be[b])
                    lift_loc[b] = sum(bin_res[b]) / len(bin_res[b]) - be
            n = sum(len(v) for v in bin_res.values())
            if not n:
                return lift_loc, 0.0
            g_be = sum(sum(v) for v in bin_be.values()) / n
            g_win = sum(sum(v) for v in bin_res.values()) / n
            return lift_loc, g_win - g_be
        lift, global_lift = _family_lift(fam)
        g_lift, g_glob_lift = _family_lift("")
        bin_be, bin_res = fam_be.get(fam, {}), fam_res.get(fam, {})
        tot_fam = sum(len(v) for v in bin_res.values())
        if tot_fam < MIN_LEDGER and fam:
            # thin family: shrink toward the all-ledger (global) family
            bin_be, bin_res = fam_be.get("", {}), fam_res.get("", {})
            lift, global_lift = g_lift, g_glob_lift
        if total[bi] >= MIN_SAMPLES:
            l = lift.get(bi, 0.0)
            be = sum(bin_be[bi]) / len(bin_be[bi]) if bin_be.get(bi) else model_prob
            # Do NOT floor at breakeven — that keeps overconfident big-odds underdogs from
            # ever being calibrated down (e.g. +270 model_prob 0.59 calibrated up instead of
            # down toward observed win rate). Only block when the bin has no observed data at all.
            _bin_cal = min(0.99, max(0.01, be + l))
        else:
            # thin bin: shrink the bin's lift toward the family/global lift, then apply to this bin's breakeven
            if total[bi] > 0:
                w = total[bi] / (total[bi] + MIN_SAMPLES)
                l = w * lift.get(bi, 0.0) + (1 - w) * global_lift
            else:
                l = global_lift
            be = sum(bin_be[bi]) / len(bin_be[bi]) if bin_be.get(bi) else model_prob
            _bin_cal = min(1.0, max(0.0, be + l))
        # 2026-12-09: small-n path — Platt (2-param sigmoid on logit scale) is stable at n>=MIN_LEDGER
        # where binned remapping overfits; blend it in with weight growing toward n=100.
        # 2026-12-10 (#17): walk-forward gate on the Platt blend — a family whose held-out
        # Brier does NOT beat the raw baseline has no proven calibration, so skip the Platt
        # blend and fall through to the bin-calibrated value. Fail-open is DELIBERATE and only
        # about the cert itself: a family with no cert entry (blank family, or train/test
        # below min n) keeps the blend. NOTE: _platt_fit's MIN_LEDGER guard counts the FULL
        # family ledger (no time split), so it does NOT protect the thin case — the blend
        # weight _w_p below also uses the full row count, held-out tail included.
        _platt = _platt_fit(db, ledger, fam)
        _wf17 = walk_forward_cert(db, ledger).get(fam) if fam else None
        if _platt is not None and (_wf17 is None or _wf17["ok"]):
            _a, _b = _platt
            import math as _m
            _lp = max(-20.0, min(20.0, _m.log(max(model_prob, 1e-6) / max(1 - model_prob, 1e-6))))
            _p_platt = 1.0 / (1.0 + _m.exp(-(_a * _lp + _b)))
            _w_p = min(1.0, len(rows) / 100.0)
            _bin_cal = (1 - _w_p) * _bin_cal + _w_p * _p_platt
        # Temperature scaling: final softening pass after Platt.
        # Applied with weight growing toward n=100 (same as Platt), so thin ledgers
        # don't distort raw probabilities. T > 1 softens overconfident probabilities.
        _T = _fit_temperature(db, ledger, fam)
        if _T is not None and _T != 1.0:
            _w_t = min(1.0, len(rows) / 100.0)
            _p_temp = _temperature_scale(_bin_cal, _T)
            _bin_cal = (1 - _w_t) * _bin_cal + _w_t * _p_temp
        _iso = isotonic_calibrate(db, _bin_cal, ledger, fam)
        if _iso is not None and _iso != _bin_cal:
            _w_i = min(1.0, len(rows) / 100.0)
            _bin_cal = (1 - _w_i) * _bin_cal + _w_i * _iso
        # 5th stage: bucket calibration — shrink toward this bucket's observed win rate.
        # Catches per-bucket miscalibration that smooth curves (Platt/temp/isotonic)
        # average away. Weight grows toward n=100 like the others.
        _bucket = bucket_calibrate(db, _bin_cal, ledger, fam)
        if _bucket is not None and _bucket != _bin_cal:
            _w_b = min(1.0, len(rows) / 100.0)
            _bin_cal = (1 - _w_b) * _bin_cal + _w_b * _bucket
        return _bin_cal
    return model_prob


# Temperature scaling layer — applied AFTER Platt as a final softening pass.
# Placed here (not in platt.py) because temperature needs the full ledger and is
# family-scoped like Platt. Applied per candidate in main.py via _temperature_scale
# via this public wrapper.
_TEMPERATURE_CACHE: dict = {}  # (id(db), ledger, family) -> (ts, temperature_T)


def _fit_temperature(db, ledger: str, family: str) -> Optional[float]:
    """Fit temperature scaling parameter T on settled ledger rows (family-scoped).

    Temperature scaling: p_calibrated = p^(1/T) / (p^(1/T) + (1-p)^(1/T)).
    T > 1 softens overconfident probabilities; T < 1 sharpens underconfident ones.
    Fit by minimizing log-loss via grid search on settled rows (model_prob vs result).
    Returns T (default 1.0 = identity) or None when < MIN_LEDGER rows. Cached 60s."""
    import math as _m
    import time as _ttime
    ck = (id(db), ledger, family)
    if ck in _TEMPERATURE_CACHE and _ttime.time() - _TEMPERATURE_CACHE[ck][0] < 60:
        return _TEMPERATURE_CACHE[ck][1]
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"
    ).fetchall()
    pts = []
    for r in rows:
        if family and _market_family(r["market"] or "") != family and family != "":
            continue
        p = max(1e-4, min(1 - 1e-4, float(r["model_prob"])))
        y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
        pts.append((p, y))
    if len(pts) < MIN_LEDGER:
        _TEMPERATURE_CACHE[ck] = (_ttime.time(), None)
        return None
    # degenerate ledger — temperature cannot help
    _yw = sum(y for _, y in pts)
    if _yw == 0 or _yw == len(pts):
        _TEMPERATURE_CACHE[ck] = (_ttime.time(), None)
        return None
    # Grid search T in [0.5, 3.0] minimizing log-loss
    best_t, best_loss = 1.0, float("inf")
    for _t_candidate in [0.5 + i * 0.1 for i in range(26)]:
        loss = 0.0
        for p, y in pts:
            pt = p ** (1.0 / _t_candidate)
            denom = pt + (1.0 - p) ** (1.0 / _t_candidate)
            if denom <= 0:
                loss += 999.0
                continue
            p_cal = pt / denom
            p_cal = max(1e-6, min(1 - 1e-6, p_cal))
            loss += -(y * _m.log(p_cal) + (1 - y) * _m.log(1 - p_cal))
        loss /= len(pts)
        if loss < best_loss:
            best_loss, best_t = loss, _t_candidate
    _TEMPERATURE_CACHE[ck] = (_ttime.time(), best_t)
    return best_t


def _temperature_scale(prob: float, T: float) -> float:
    """Apply temperature scaling: p_calibrated = p^(1/T) / (p^(1/T) + (1-p)^(1/T)).
    T > 1 softens overconfident probabilities; T = 1.0 is identity."""
    import math as _m
    p = max(1e-6, min(1 - 1e-6, prob))
    pt = p ** (1.0 / T)
    denom = pt + (1.0 - p) ** (1.0 / T)
    if denom <= 0:
        return p
    return pt / denom


def temperature_calibrate(db, model_prob: float, ledger: str = "picks", market: str = "") -> float:
    """Apply temperature scaling to a model_prob. Family-scoped (h2h/spreads/totals/props),
    cached 60s. Returns identity when < MIN_LEDGER settled rows or T == 1.0."""
    fam = _market_family(market) if market else ""
    T = _fit_temperature(db, ledger, fam)
    if T is None:
        return model_prob
    return _temperature_scale(model_prob, T)


# ---------------------------------------------------------------------------
# Isotonic regression calibration — complement to Platt + temperature
# ---------------------------------------------------------------------------
# Platt assumes a logistic calibration curve; temperature only softens/sharpens.
# Isotonic regression fits a non-decreasing step function mapping predicted
# probability -> observed win frequency, with no shape assumption. Research on
# betting calibration (datafield.dev ch.30 case study) shows isotonic cuts ECE
# from 0.042 to 0.014 vs raw, beating Platt when the miscalibration isn't
# logistic. Used as a THIRD blend stage (after Platt+bins, before/with
# temperature), weight grows with n toward 100 like the others.
_ISOTONIC_CACHE: dict = {}  # (id(db), ledger, family) -> (ts, calibrator)


def _fit_isotonic(db, ledger: str, family: str):
    """Fit an isotonic (non-decreasing step) calibrator on settled ledger rows.
    Returns a callable f(p) -> calibrated p, or None when < MIN_LEDGER rows.
    Implementation: pool-adjacent-violators algorithm (PAVA) on binned (p, y)
    points weighted by bin count, then linear interpolation with clamping.
    Cached 60s."""
    import time as _ttime
    ck = (id(db), ledger, family)
    if ck in _ISOTONIC_CACHE and _ttime.time() - _ISOTONIC_CACHE[ck][0] < 60:
        return _ISOTONIC_CACHE[ck][1]
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"
    ).fetchall()
    pts = []
    for r in rows:
        if family and _market_family(r["market"] or "") != family and family != "":
            continue
        p = max(1e-4, min(1 - 1e-4, float(r["model_prob"])))
        y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
        pts.append((p, y))
    if len(pts) < MIN_LEDGER:
        _ISOTONIC_CACHE[ck] = (_ttime.time(), None)
        return None
    _yw = sum(y for _, y in pts)
    if _yw == 0 or _yw == len(pts):
        _ISOTONIC_CACHE[ck] = (_ttime.time(), None)
        return None
    # PAVA: bin points into 20 equal-width bins, compute observed rate per bin,
    # then enforce monotonicity by merging adjacent violators.
    n_bins = 20
    bins = [[] for _ in range(n_bins)]
    for p, y in pts:
        bi = min(int(p * n_bins), n_bins - 1)
        bins[bi].append(y)
    xs, ws, ys = [], [], []
    for bi, bucket in enumerate(bins):
        if not bucket:
            continue
        xs.append((bi + 0.5) / n_bins)
        ys.append(sum(bucket) / len(bucket))
        ws.append(len(bucket))
    if len(xs) < 2:
        _ISOTONIC_CACHE[ck] = (_ttime.time(), None)
        return None
    # PAVA over (x, y) with weights w
    blocks = list(zip(xs, ys, ws))
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] <= blocks[i + 1][1]:
            i += 1
        else:
            # merge blocks i and i+1 -> weighted average
            x1, y1, w1 = blocks[i]
            x2, y2, w2 = blocks[i + 1]
            w = w1 + w2
            blocks[i] = ((x1 * w1 + x2 * w2) / w, (y1 * w1 + y2 * w2) / w, w)
            del blocks[i + 1]
            i = max(i - 1, 0)
    xs = [b[0] for b in blocks]
    ys = [b[1] for b in blocks]
    ws = [b[2] for b in blocks]

    def _iso_scale(prob: float) -> float:
        p = max(1e-6, min(1 - 1e-6, prob))
        # linear interp over block midpoints, clamp to [first, last]
        if p <= xs[0]:
            return ys[0]
        if p >= xs[-1]:
            return ys[-1]
        # find segment
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= p:
                lo = mid
            else:
                hi = mid
        x0, x1 = xs[lo], xs[hi]
        y0, y1 = ys[lo], ys[hi]
        t = (p - x0) / (x1 - x0) if x1 > x0 else 0.0
        return y0 + t * (y1 - y0)

    _ISOTONIC_CACHE[ck] = (_ttime.time(), _iso_scale)
    return _iso_scale


def isotonic_calibrate(db, model_prob: float, ledger: str = "picks", market: str = "") -> float:
    """Apply isotonic regression calibration to a model_prob. Family-scoped
    (h2h/spreads/totals/props), cached 60s. Returns identity when < MIN_LEDGER
    settled rows or the fitted curve is degenerate. Weight of blend is handled
    by the caller (grows with n toward 100)."""
    fam = _market_family(market) if market else ""
    iso = _fit_isotonic(db, ledger, fam)
    if iso is None:
        return model_prob
    return float(iso(model_prob))


# ---------------------------------------------------------------------------
# Bucket (reliability-diagram) calibration — 5th stage
# ---------------------------------------------------------------------------
# Global calibration (Platt/temperature/isotonic) fits a smooth curve, but it can
# still miss per-bucket miscalibration: e.g. model says 60% but picks in the
# 0.58–0.62 bucket actually win 52%. Bucket calibration remaps model_prob toward
# the empirical win rate of its own bucket, with weight growing toward n=100.
# Research: reliability diagrams expose bucket-level miscalibration that smooth
# curves average away; per-bucket shrinkage is the standard fix (Statr,
# scikit-learn calibration curves).
_BUCKET_CACHE: dict = {}  # (id(db), ledger, family) -> (ts, bucket_map)


def _fit_buckets(db, ledger: str, family: str):
    """Compute per-bucket empirical win rate from settled ledger rows.
    Returns dict {bin_index: win_rate} keyed by _bin_index. Cached 60s.
    Only buckets with >= MIN_SAMPLES rows get an entry; thin buckets return raw p."""
    import time as _t
    ck = (id(db), ledger, family)
    if ck in _BUCKET_CACHE and _t.time() - _BUCKET_CACHE[ck][0] < 60:
        return _BUCKET_CACHE[ck][1]
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"
    ).fetchall()
    fam = family if family else ""
    buckets = {}
    counts = {}
    for r in rows:
        if fam and _market_family(r["market"] or "") != fam:
            continue
        p = max(0.50, min(0.99, float(r["model_prob"])))
        bi = _bin_index(p, fam)
        y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
        buckets[bi] = buckets.get(bi, 0.0) + y
        counts[bi] = counts.get(bi, 0) + 1
    win_rates = {}
    for bi in buckets:
        if counts[bi] >= MIN_SAMPLES:
            win_rates[bi] = buckets[bi] / counts[bi]
    _BUCKET_CACHE[ck] = (_t.time(), win_rates)
    return win_rates


def bucket_calibrate(db, model_prob: float, ledger: str = "picks", market: str = "") -> float:
    """Apply bucket calibration to a model_prob: shrink toward the bucket's observed
    win rate. Weight grows toward n=100 like Platt/temperature/isotonic; thin buckets
    keep raw p. Family-scoped."""
    fam = _market_family(market) if market else ""
    win_rates = _fit_buckets(db, ledger, fam)
    bi = _bin_index(model_prob, fam)
    bucket_rate = win_rates.get(bi)
    if bucket_rate is None:
        return model_prob
    # Weight by how many samples back this bucket (more samples = more trust in empirical rate)
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"
    ).fetchall()
    n_bucket = 0
    for r in rows:
        if fam and _market_family(r["market"] or "") != fam:
            continue
        p = max(0.50, min(0.99, float(r["model_prob"])))
        if _bin_index(p, fam) == bi:
            n_bucket += 1
    w = min(1.0, n_bucket / 100.0)
    return (1 - w) * model_prob + w * bucket_rate



# ---------------------------------------------------------------------------
# Units (profit/loss in 1-unit stakes) using American odds
# ---------------------------------------------------------------------------


def _units_won(price: float) -> float:
    """Profit in units for a winning 1-unit bet at American odds price."""
    if price > 0:
        return price / 100.0
    return 100.0 / abs(price)


def _units_lost() -> float:
    """Loss in units for a losing 1-unit bet."""
    return 1.0


def compute_units(entry_price: float, result: str) -> float:
    """Return signed units: +profit on win, -1.0 on loss."""
    if result and result.strip().lower() == "win":
        return _units_won(entry_price)
    return -_units_lost()


# ---------------------------------------------------------------------------
# Grading: mark unsettled picks with win/loss + units
# ---------------------------------------------------------------------------


def grade_unsettled_picks(db, cfg=None) -> dict:
    hr = (cfg or {}).get("house_rules", {})
    """Grade unsettled picks using final scores from free league APIs.
    Not an odds source — only used to mark pick results (win/loss) for calibration.
    Covers MLB, NHL, NBA, NFL via free endpoints.
    Returns dict with counts: {graded, skipped, errors}.
    """
    try:
        for _t in ("picks", "prop_picks"):
            if _t in [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")] and \
               "result_graded_ts" not in [c["name"] for c in db.execute(f"PRAGMA table_info({_t})").fetchall()]:
                db.execute(f"ALTER TABLE {_t} ADD COLUMN result_graded_ts REAL"); db.commit()
    except Exception:
        pass
    graded = 0
    skipped = 0
    errors = 0
    rows = db.execute(
        "SELECT id, event_id, market, outcome, entry_price, entry_point, event_label, side_role, commence_time, category_scores FROM picks WHERE result IS NULL"
    ).fetchall()
    for r in rows:
        pid = r["id"]
        event_id = r["event_id"]
        market = r["market"]
        outcome = r["outcome"]
        entry_price = r["entry_price"]
        entry_point = r["entry_point"]
        event_label = r["event_label"] or ""
        side_role = (r["side_role"] or "").strip().lower() if "side_role" in r.keys() else ""
        try:
            # Recover missing ESPN event ID so grading can look up box scores.
            # Rows logged with getodds_* event_id have no espn_event_id; resolve them
            # by matching team names to ESPN scoreboard before scoring.
            if not event_id.startswith("parlay_") and ":" not in event_id:
                _espn_eid, _ = match_espn_event(sport, event_id)
                if _espn_eid:
                    event_id = _espn_eid
                    try:
                        db.execute("UPDATE picks SET espn_event_id=? WHERE id=?", (_espn_eid, pid))
                        db.commit()
                    except Exception:
                        pass
            if market == "parlay":
                # parlay event_id = 'parlay:e1+e2+...', 'sgp:e1+e2+...', or 'prop-sgp:e1+e2+...' —
                # grade on the conjunction of its legs' settled results (no sport lookup needed).
                # Legacy 'parlay_...' rows (from archive path) have no leg metadata; skip permanently.
                if ":" in event_id:
                    leg_ids = [x for x in event_id.split(":", 1)[1].split("+") if x]
                elif event_id.startswith("parlay_"):
                    skipped += 1
                    continue
                else:
                    leg_ids = []
            else:
                leg_ids = [event_id]
            _leg_meta = {}
            try:
                _cs = json.loads(r["category_scores"]) if "category_scores" in r.keys() and r["category_scores"] else {}
                _leg_meta = {l["event_id"]: l for l in _cs.get("legs", []) if isinstance(l, dict) and l.get("event_id")}
            except Exception:
                pass
            if leg_ids and _leg_meta and set(_leg_meta) == set(leg_ids):
                _conds, _params = [], []
                for _eid in leg_ids:
                    _l = _leg_meta[_eid]
                    _conds.append("(event_id=? AND market=? AND outcome=?)")
                    _params += [_eid, _l.get("market") or "h2h", _l.get("side") or ""]
                # legs live in BOTH picks (game legs) and prop_picks (player-prop legs) — union them.
                # prop_picks may not exist in minimal test schemas — guard on table presence.
                _has_prop = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prop_picks'").fetchone()
                leg_rows = db.execute(
                    f"SELECT DISTINCT event_id, result FROM picks WHERE market != 'parlay' AND result IS NOT NULL AND ({' OR '.join(_conds)})",  # 2026-12-09: scan all settled legs — void/push must reach the completion gate so the parlay settles as push, not skip-forever
                    _params,
                ).fetchall()
                if _has_prop:
                    # prop_picks stores the leg side in `side` (not `outcome` like picks)
                    leg_rows += db.execute(
                        f"SELECT DISTINCT event_id, result FROM prop_picks WHERE result IS NOT NULL AND ({' OR '.join(['(event_id=? AND market=? AND side=?)'] * len(leg_ids))})",  # same: void/push legs settle the parlay via the push branch
                        _params,
                    ).fetchall()
            else:
                leg_rows = db.execute(
                    f"SELECT DISTINCT event_id, result FROM picks WHERE market != 'parlay' AND result IS NOT NULL AND ({' OR '.join(['event_id=?'] * len(leg_ids))})",
                    leg_ids,
                ).fetchall() if leg_ids else []
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prop_picks'").fetchone():
                    leg_rows += db.execute(
                        f"SELECT DISTINCT event_id, result FROM prop_picks WHERE result IS NOT NULL AND ({' OR '.join(['event_id=?'] * len(leg_ids))})",
                        leg_ids,
                    ).fetchall() if leg_ids else []
            if not leg_ids or len(leg_rows) < len(set(leg_ids)):
                skipped += 1  # not every distinct leg settled yet
                continue
            _results = [x["result"] for x in leg_rows]
            if any(x == "loss" for x in _results):
                result = "loss"
            elif all(x == "win" for x in _results):
                result = "win"
            else:
                result = "push"  # any push leg voids the parlay
            units = compute_units(entry_price, result) if result != "push" else 0.0
            db.execute("UPDATE picks SET result=?, units=?, result_graded_ts=? WHERE id=?", (result, units, time.time(), pid))
            graded += 1
            continue
            # Recover missing event_label / outcome from odds_snapshots so rows logged
            # without them (e.g. stub pick writes) can still be graded by ESPN team match.
            if not event_label:
                ev2 = db.execute(
                    "SELECT event_label FROM picks WHERE event_id=? AND event_label IS NOT NULL AND event_label!='' LIMIT 1",
                    (event_id,),
                ).fetchone()
                if ev2:
                    event_label = ev2["event_label"]
                else:
                    snaps = db.execute(
                        "SELECT DISTINCT outcome FROM odds_snapshots WHERE event_id=? AND market='h2h' LIMIT 4",
                        (event_id,),
                    ).fetchall()
                    outs = [x["outcome"] for x in snaps if x["outcome"]]
                    if len(outs) >= 2:
                        event_label = " vs ".join(outs[:2])
            if not outcome:
                snaps = db.execute(
                    "SELECT DISTINCT outcome FROM odds_snapshots WHERE event_id=? AND market='h2h' LIMIT 4",
                    (event_id,),
                ).fetchall()
                outs = [x["outcome"] for x in snaps if x["outcome"]]
                if outs:
                    outcome = outs[0]
            sport = _sport_for_event(db, event_id)
            if sport is None:
                skipped += 1
                continue
            # Early exit: if commence_time is in the future, the game hasn't finished yet
            ct = r["commence_time"] if "commence_time" in r.keys() else None
            if ct:
                try:
                    ct_dt = datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
                    if ct_dt > datetime.now(timezone.utc):
                        skipped += 1  # game not started yet
                        continue
                except Exception:
                    pass
            scores = _final_scores(sport, event_id, event_label, around=ct, db=db, budget=max(0, (cfg or {}).get("credit_budget_per_day", 150)))
            if scores is None:
                # Fallback: match by team names from event_label against local games table
                teams = [t.strip() for t in (event_label or "").split(" vs ")]
                if len(teams) == 2:
                    home_name, away_name = teams[0], teams[1]
                    # Constrain by commence_time date (±1 day) to avoid matching
                    # the wrong game between the same teams on another date.
                    ct_iso = None
                    try:
                        ct_iso = datetime.fromisoformat(str(ct).replace("Z", "+00:00")).strftime("%Y-%m-%d")
                    except Exception:
                        ct_iso = None
                    if ct_iso is None:
                        skipped += 1
                        continue
                    g = db.execute(
                        "SELECT home_score, away_score FROM games "
                        "WHERE home_team=? AND away_team=? AND is_final=1 AND home_score IS NOT NULL AND away_score IS NOT NULL "
                        "AND commence_time >= ? AND commence_time < ?",
                        (home_name, away_name, ct_iso + "T00:00:00Z", ct_iso + "T23:59:59Z"),
                    ).fetchone()
                    if g:
                        scores = (float(g["home_score"]), float(g["away_score"]))
                    else:
                        skipped += 1
                        continue
                else:
                    skipped += 1
                    continue
            home_score, away_score = scores[0], scores[1]
            went_ot = bool(scores[2]) if len(scores) > 2 else False
            went_so = bool(scores[5]) if len(scores) > 5 else False  # only SO pushes under the 60-min house rule; OT-decided grades on final
            reg_home, reg_away = (scores[3], scores[4]) if len(scores) > 4 else (scores[0], scores[1])
            teams = [t.strip() for t in event_label.split(" vs ")]
            if mkt_is_h2h_family(market):
                if sport == "icehockey_nhl" and went_so and hr.get("nhl", {}).get("exclude_shootout", True):
                    # 60-min regulation line: grade on regulation score, not OT/SO final
                    if reg_home == reg_away:
                        result = "push"
                    elif len(teams) == 2:
                        result = decide(outcome, teams[0] if reg_home > reg_away else teams[1])
                    else:
                        skipped += 1
                        continue
                elif home_score == away_score:
                    result = "push"
                else:
                    winner_side = "home" if home_score > away_score else "away"
                    role = side_role or _resolve_role(outcome, teams)
                    # Combat sports: outcome is the fighter name, teams may be empty.
                    # _final_scores returns (1.0, 0.0) if outcome fighter won, (0.0, 1.0) if lost.
                    # Map winner_side ("home"=outcome fighter won) to win/loss directly.
                    if sport in ("mma_mixed_martial_arts", "boxing_boxing"):
                        outcome_won = (winner_side == "home")
                        result = "win" if outcome_won else "loss"
                    elif role in ("home", "away"):
                        result = "win" if role == winner_side else "loss"
                    elif len(teams) == 2 and outcome.strip():
                        # 2026-12-21: guard — empty outcome rows have no side; grading them
                        # via decide('') always yields "loss" (decide returns win only on
                        # exact name match). Skip instead; they are ungradeable data, not picks.
                        winner_name = teams[0] if winner_side == "home" else teams[1]
                        result = decide(outcome, winner_name)
                    else:
                        skipped += 1
                        continue
            elif mkt_is_spread_family(market) and entry_point is not None:
                # side_role is stored at pick time ("home"/"away" = which team took the spread),
                # so margin sign is deterministic regardless of label/ESPN team ordering.
                role = side_role or _resolve_role(outcome, teams)
                if role not in ("home", "away"):
                    skipped += 1
                    continue
                margin = (home_score - away_score) if role == "home" else (away_score - home_score)
                # Cover math: threshold = +abs(point) for favs, -abs(point) for dogs; push at exactly the line.
                a = abs(entry_point)
                threshold = a if entry_point < 0 else -a  # fav: +a, dog: -a
                if margin > threshold:
                    result = "win"
                elif margin == threshold:
                    result = "push"
                else:
                    result = "loss"
            elif mkt_is_total_family(market) and entry_point is not None:
                role = side_role or ("over" if "over" in outcome.lower() else "under")
                if role not in ("over", "under"):
                    skipped += 1
                    continue
                if market == "team_totals":
                    # team total: grade on that team's score, not the combined total.
                    # Production rows have side_role="home"/"away" — the team name is the
                    # outcome prefix ("<Team> Over"/"<Team> Under"), so parse it unconditionally.
                    side_team = outcome.rsplit(" ", 1)[0] if " " in outcome else ""
                    team_norm = _normalize_team(side_team)
                    t0 = _normalize_team(teams[0])
                    t1 = _normalize_team(teams[1]) if len(teams) == 2 else ""
                    if team_norm == t0:
                        total = home_score
                    elif len(teams) == 2 and team_norm == t1:
                        total = away_score
                    else:
                        total = home_score + away_score  # fallback: combined (unparseable outcome)
                else:
                    total = home_score + away_score
                if total > entry_point:
                    result = "win" if role == "over" else "loss"
                elif total == entry_point:
                    result = "push"
                else:
                    result = "loss" if role == "over" else "win"
            units = compute_units(entry_price, result) if result != "push" else 0.0
            db.execute(
                "UPDATE picks SET result=?, units=?, result_graded_ts=? WHERE id=?",
                (result, units, time.time(), pid),
            )
            
            # Store episode in LayeredMemory for reflection - SKIPPED to avoid heavy agent imports
            # The event bus path pulls in scipy/sklearn via agents/__init__.py
            # Uncomment when layered_memory has a standalone store function
            pass
            
            graded += 1
        except Exception:
            # 2026-12-05: log row id + traceback — a bare counter can't distinguish "ESP match
            # failed" from "boxscore parse failed" from "SQL key missing"
            import sys as _sys, traceback as _tb
            print(f"WARN grade_prop_picks id={r['id']}:", file=_sys.stderr)
            _tb.print_exc(file=_sys.stderr)
            errors += 1
            continue
    db.commit()
    return {"graded": graded, "skipped": skipped, "errors": errors}


def _resolve_role(outcome: str, teams: list[str]) -> str:
    """Fallback for rows logged before side_role existed: match outcome to a label team
    by normalized name; returns "home"/"away"/"" — never guesses a side."""
    o = _normalize_team(outcome)
    if len(teams) == 2:
        if o == _normalize_team(teams[0]):
            return "home"
        if o == _normalize_team(teams[1]):
            return "away"
    if "over" in outcome.lower():
        return "over"
    if "under" in outcome.lower():
        return "under"
    return ""


def _sport_for_event(db, event_id):
    row = db.execute("SELECT sport FROM picks WHERE event_id=? LIMIT 1", (event_id,)).fetchone()
    return row["sport"] if row else None


def mkt_is_h2h_family(market: str) -> bool:
    """h2h and period/alt h2h keys (h2h_q1, h2h_1h, h2h_f5...) grade on the moneyline outcome."""
    return market == "h2h" or market.startswith("h2h_")


def mkt_is_spread_family(market: str) -> bool:
    return "spread" in market  # spreads, spreads_q1, alternate_spreads


def mkt_is_total_family(market: str) -> bool:
    return "total" in market  # totals, totals_q1, team_totals, alternate_totals, totals_f5

# _days_back, _map_days, _normalize_team now imported from .utils

@lru_cache(maxsize=4096)  # one scoreboard scan per (sport, event, label, around) per run
def _final_scores(sport, event_id, event_label="", around=None, db=None, budget=None):
    """Return (home_score, away_score) as floats, or None if not found/final.
    Sources: Odds-API /scores/ first (authoritative, 1-2cr/sport/run, daysFrom=3 for backlog),
    then local games table (free, scores cached by pipeline), ESPN scoreboard (basketball/football
    + soccer/mma/boxing), NHL api-web, MLB statsapi, and Odds-API /scores/ LAST (1-2cr/sport/run).
    ESPN/NHL/MLB event IDs differ from Odds-API hex IDs, so those match by team names.
    `around` = the pick's commence_time: scan ±3 days around it FIRST, then wide fallback.
    db/budget make the /scores/ call budget-guarded and log its credit on the caller's handle."""
    # 1) local games table first — free, populated by pipeline score fetches; works when the
    #    odds-api pool is empty so grading never stalls on paid quota
    if db is not None:
        try:
            _g = db.execute(
                "SELECT home_score, away_score FROM games WHERE event_id=? AND is_final=1 AND home_score IS NOT NULL AND away_score IS NOT NULL",
                (event_id,),
            ).fetchone()
            if _g:
                return float(_g["home_score"]), float(_g["away_score"])
        except Exception:
            pass
    if around:
        try:
            ct = datetime.fromisoformat(str(around).replace("Z", "+00:00"))
            narrow = [(ct + timedelta(days=off)).strftime("%Y-%m-%d") for off in range(-3, 4)]
            got = _final_scores_scan(sport, event_id, event_label, narrow)
            if got is not None:
                return got
        except Exception:
            pass
    got = _final_scores_scan(sport, event_id, event_label, None)
    if got is not None:
        return got
    # 3) Combat sports results from UFCStats (free, no key) — used when ESPN boxing/MMA
    #    scoreboard returns _espn_error (verified broken for combat sports).
    if sport in ("mma_mixed_martial_arts", "boxing_boxing"):
        from ..fetch import league_apis as _la
        try:
            _cr = _la.combat_result_for_fighter(sport, outcome or event_label or "")
            if _cr is not None:
                # Map fighter result to (winner_score, loser_score) so the h2h grading
                # below can decide win/loss from winner_side == role.
                if _cr == "win":
                    return 1.0, 0.0  # outcome fighter won
                if _cr in ("loss", "nc"):
                    return 0.0, 1.0  # outcome fighter lost (nc treated as loss for grading)
        except Exception:
            pass
    # 3) Odds-API /scores/ last — costs 1-2cr/sport/run; only reached when both the local
    #    games table and all free ESPN/NHL/MLB scans missed the event
    try:
        from ..fetch import odds as _odds
        got2 = _odds.final_scores(sport, event_id, db=db, budget=budget)
        if got2 is not None:
            return got2
    except Exception:
        pass
    return None


def _final_scores_scan(sport, event_id, event_label, days):
    """days=None -> wide fallback window; days=[...] -> explicit date list (narrow ±3d window)."""
    _win = days if days is not None else None
    try:
        if sport == "icehockey_nhl" and not _win:
            # wide window only: the id-branch — odds-api hex ids never equal api-web numeric
            # game ids, so this is a legacy path that can't hit; kept for safety on wide scans
            _days = _days_back(30, "%Y-%m-%d")
            for sb in _map_days(_days, lambda d: la.nhl_scoreboard(d) or {}):
                for g in sb.get("games", []):
                    if str(g.get("id")) == str(event_id):
                        a = g.get("awayTeam", {}).get("score")
                        h = g.get("homeTeam", {}).get("score")
                        if a is None or h is None:
                            return None
                        pd = g.get("periodDescriptor") or {}
                        pd_type = pd.get("periodType") or pd.get("type")
                        went_ot = (g.get("period") or 0) > 3 or pd_type in ("OT", "SO")
                        went_so = pd_type == "SO"  # only shootouts push under the 60-min-regulation house rule; OT-decided games grade on the final
                        reg_goals = [x for x in (g.get("goals") or []) if (x.get("period") or 0) <= (pd.get("maxRegulationPeriods") or 3)]
                        if reg_goals:
                            last = reg_goals[-1]
                            reg_home, reg_away = float(last.get("homeScore", h)), float(last.get("awayScore", a))
                        else:
                            reg_home, reg_away = float(h), float(a)
                        return float(h), float(a), went_ot, reg_home, reg_away, went_so

        if sport == "icehockey_nhl" and event_label and _win:
            pass  # narrow window: id-branch skipped (can't match hex ids); abbrev branch below scans the same 7 dates
        if sport == "icehockey_nhl" and event_label:
            # odds-api hex event_id never equals api-web game id — match by team ABBREV set.
            # event_label carries full names ("Vegas Golden Knights"); api-web carries abbrevs ("VGK"),
            # so map label names to abbrevs via the ESPN teams list (mascot = last word).
            from ..fetch import espn as _e
            abbr_of = {}
            for t in (_e.teams("icehockey_nhl") or []):
                disp = (t.get("team") or {}).get("displayName", "")
                ab = (t.get("team") or {}).get("abbreviation", "")
                if disp and ab:
                    abbr_of[_normalize_team(disp)] = {"TB": "TBL", "LA": "LAK", "SJ": "SJS", "NJ": "NJD"}.get(ab.upper(), ab.upper())  # api-web uses TBL/LAK/SJS/NJD; ESPN uses TB/LA/SJ/NJ
            want = set()
            for t in event_label.split(" vs "):
                t = t.strip()
                if not t:
                    continue
                n = _normalize_team(t)
                if n in abbr_of:
                    want.add(abbr_of[n].upper())
                else:
                    nick = n.split()[-1]
                    for dn, ab in abbr_of.items():
                        if dn.split()[-1] == nick:
                            want.add(ab.upper())
                            break
            if len(want) == 2:
                _days2 = _win or _days_back(60, "%Y-%m-%d")  # narrow window first; 60d only as fallback
                for sb in _map_days(_days2, lambda d: la.nhl_scoreboard(d) or {}):
                    if not sb:
                        continue
                    for g in sb.get("games", []):
                        names = {g.get("awayTeam", {}).get("abbrev", ""), g.get("homeTeam", {}).get("abbrev", "")}  # raw abbrevs — _normalize_team would mangle them (DAL->dallas)
                        if names and names == want:
                            a = g.get("awayTeam", {}).get("score"); h = g.get("homeTeam", {}).get("score")
                            if a is None or h is None:
                                return None
                            pd = g.get("periodDescriptor") or {}
                            pd_type = pd.get("periodType") or pd.get("type")
                            went_ot = (g.get("period") or 0) > 3 or pd_type in ("OT", "SO")
                            went_so = pd_type == "SO"
                            reg_goals = [x for x in (g.get("goals") or []) if (x.get("period") or 0) <= (pd.get("maxRegulationPeriods") or 3)]
                            if reg_goals:
                                last = reg_goals[-1]
                                reg_home, reg_away = float(last.get("homeScore", h)), float(last.get("awayScore", a))
                            else:
                                reg_home, reg_away = float(h), float(a)
                            return float(h), float(a), went_ot, reg_home, reg_away, went_so
        elif sport == "baseball_mlb":
            _days3 = _win or _days_back(30, "%Y-%m-%d")
            for sched in _map_days(_days3, lambda d: la.mlb_schedule(d) or {}):
                for date_block in sched.get("dates", []):
                    for g in date_block.get("games", []):
                        if str(g.get("gamePk")) == str(event_id):
                            t = g.get("teams", {})
                            a = t.get("away", {}).get("score")
                            h = t.get("home", {}).get("score")
                            if a is None or h is None:
                                return None
                            return float(h), float(a), False, float(h), float(a)
        elif (sport in ("basketball_nba", "basketball_ncaab", "basketball_wnba", "americanfootball_nfl", "americanfootball_ncaaf")
              or sport.startswith("soccer") or sport in ("mma_mixed_martial_arts", "boxing_boxing")) and event_label:
            # ESPN scoreboard branch — espn.py SPORT_MAP covers all basketball/football leagues plus soccer/mma/boxing;
            # match on normalized team names since Odds-API hex ids never equal ESPN event ids
            teams = [t.strip() for t in event_label.split(" vs ")]
            if len(teams) != 2:
                return None
            norm_teams = {_normalize_team(t) for t in teams}
            _days4 = [d.replace("-", "") for d in _win] if _win else _days_back(30, "%Y%m%d")
            for sb in _map_days(_days4, lambda d: espn_fetch.scoreboard(sport, d)):
                if not sb:
                    continue
                for ev in sb.get("events", []):
                    for comp in ev.get("competitions", []):
                        competitors = comp.get("competitors", [])
                        if len(competitors) < 2:
                            continue
                        espn_teams = {_normalize_team(c.get("team", {}).get("displayName", "")) for c in competitors if c.get("team", {}).get("displayName")}
                        if espn_teams == norm_teams:
                            # 2026-12-03: only grade from completed events — a matched-but-not-final
                            # event (same two teams, wrong date/doubleheader) must not return None and
                            # block later correct matches, nor return a stale score.
                            _st = (comp.get("status") or {}).get("type") or {}
                            if _st.get("completed") is not True and _st.get("state") != "post":
                                continue
                            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
                            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
                            if not home or not away:
                                continue
                            hs, as_ = home.get("score"), away.get("score")
                            if hs is None or as_ is None:
                                return None
                            return float(hs), float(as_), False, float(hs), float(as_)
    except Exception:
        return None
    return None



@lru_cache(maxsize=4096)
def _normalize_team(name: str) -> str:
    """Normalize team name for fuzzy matching across Odds API / ESPN."""
    import re, unicodedata
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()  # fold accents: Montréal -> montreal
    n = n.lower().strip()
    n = re.sub(r"\([^)]*\)", "", n)  # remove parentheticals anywhere: (MN), (NFL), (DII)
    n = re.sub(r"\b(fc|sc|united|town|rs|real)\b", "", n)  # club suffixes only — NOT 'city' (Oklahoma City Thunder)
    n = re.sub(r"[^a-z0-9\s]", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    # common abbreviation map
    abbr = {
        "la": "los angeles", "ny": "new york", "sf": "san francisco",
        "dc": "washington", "kc": "kansas city", "tb": "tampa bay",
        "no": "new orleans", "ne": "new england", "lac": "los angeles",
        "stl": "st louis", "sd": "san diego", "hou": "houston",
        "dal": "dallas", "phi": "philadelphia", "chi": "chicago",
        "det": "detroit", "min": "minnesota", "atl": "atlanta",
        "mia": "miami", "nyg": "ny giants", "nyj": "ny jets",
        "nwe": "new england", "oti": "tennessee", "jax": "jacksonville",
        "cle": "cleveland", "cin": "cincinnati", "bal": "baltimore",
        "pit": "pittsburgh", "den": "denver", "lv": "las vegas",
        "ari": "arizona", "sea": "seattle", "dal": "dallas",
        "gb": "green bay", "min": "minnesota", "chi": "chicago",
        "det": "detroit", "atl": "atlanta", "car": "carolina",
        "nor": "new orleans", "tam": "tampa bay", "atl": "atlanta",
        "nwe": "new england", "nyj": "ny jets", "nyg": "ny giants",
        "phi": "philadelphia", "was": "washington", "dal": "dallas",
        "phi": "philadelphia", "nyg": "ny giants", "nyj": "ny jets",
        "nwe": "new england", "oti": "tennessee", "jac": "jacksonville",
        "cle": "cleveland", "cin": "cincinnati", "rav": "baltimore",
        "pit": "pittsburgh", "den": "denver", "rai": "las vegas",
        "crd": "arizona", "sea": "seattle", "ram": "la rams",
        "clt": "indianapolis", "htx": "houston", "gnb": "green bay",
        "min": "minnesota", "chi": "chicago", "det": "detroit",
        "atl": "atlanta", "car": "carolina", "nor": "new orleans",
        "tam": "tampa bay", "atl": "atlanta", "nwe": "new england",
        "nyj": "ny jets", "nyg": "ny giants", "phi": "philadelphia",
        "was": "washington", "dal": "dallas", "phi": "philadelphia",
        "nyg": "ny giants", "nyj": "ny jets", "nwe": "new england",
        "oti": "tennessee", "jac": "jacksonville", "cle": "cleveland",
        "cin": "cincinnati", "rav": "baltimore", "pit": "pittsburgh",
        "den": "denver", "rai": "las vegas", "crd": "arizona",
        "sea": "seattle", "ram": "la rams", "clt": "indianapolis",
        "htx": "houston", "gnb": "green bay", "min": "minnesota",
        "chi": "chicago", "det": "detroit", "atl": "atlanta",
        "car": "carolina", "nor": "new orleans", "tam": "tampa bay",
        "st": "state", "st.": "state", "mn": "minnesota", "mo": "missouri",
        "se": "southeast", "nw": "northwest", "ne.": "northeast",
    }
    for ab, full in abbr.items():
        n = re.sub(r"\b" + re.escape(ab) + r"\b", full, n)  # word-boundary only — 'memphis' must not become 'memphiladelphia'
    n = re.sub(r"\s+", " ", n).strip()
    return n




def decide(outcome, winner_name):
    return "win" if outcome.strip().lower() == winner_name.strip().lower() else "loss"


# ---------------------------------------------------------------------------
# Auto weight tuning from CLV feedback (per-league)
# ---------------------------------------------------------------------------


def tune_weights(db, current_weights, lr=0.05):
    """Auto-tune category weights from CLV feedback.

    For each settled pick with category_scores, compares the category score
    for wins vs losses. Categories that consistently score higher on wins
    get their weight nudged up; categories scoring higher on losses get nudged down.

    Returns new weights dict (clamped to 0.05-0.50, normalized to sum ~1.0).
    Not enough data (<500 settled picks with category_scores) returns current — 73-row
    ledgers made the old n>=20 gate fire daily on noise.
    """
    rows = db.execute(
        "SELECT result, category_scores FROM picks WHERE result IN ('win','loss') AND category_scores IS NOT NULL" + _not_paper(db, "picks")
    ).fetchall()
    if len(rows) < 500:
        return dict(current_weights)  # not enough data to tune

    cat_win_sum = {c: 0.0 for c in CATEGORIES}
    cat_loss_sum = {c: 0.0 for c in CATEGORIES}
    cat_win_n = {c: 0 for c in CATEGORIES}
    cat_loss_n = {c: 0 for c in CATEGORIES}

    for r in rows:
        result = r["result"]
        try:
            scores = json.loads(r["category_scores"])
        except Exception:
            continue
        is_win = result.strip().lower() == "win"
        for c in CATEGORIES:
            val = scores.get(c, 0.5)
            if is_win:
                cat_win_sum[c] += val
                cat_win_n[c] += 1
            else:
                cat_loss_sum[c] += val
                cat_loss_n[c] += 1

    new_weights = {}
    for c in CATEGORIES:
        wn = cat_win_n[c]
        ln = cat_loss_n[c]
        if wn == 0 or ln == 0:
            new_weights[c] = current_weights.get(c, 0.25)
            continue
        win_avg = cat_win_sum[c] / wn
        loss_avg = cat_loss_sum[c] / ln
        diff = win_avg - loss_avg
        cur = current_weights.get(c, 0.25)
        new_weights[c] = max(0.05, min(0.50, cur + lr * diff))

    total = sum(new_weights.values())
    if total > 0:
        new_weights = {c: v / total for c, v in new_weights.items()}
    return new_weights


def tune_weights_by_league(db, current_weights, lr=0.05, include_paper=True):
    """Per-league auto weight tuning. Returns {sport: weights_dict}."""
    # Fetch non-paper rows
    real_rows = db.execute(
        "SELECT sport, result, category_scores, paper FROM picks "
        "WHERE result IN ('win','loss') AND category_scores IS NOT NULL AND sport IS NOT NULL" + _not_paper(db, "picks")
    ).fetchall()
    
    # Fetch paper rows
    paper_rows = []
    if include_paper:
        paper_rows = db.execute(
            "SELECT sport, result, category_scores, paper FROM picks "
            "WHERE result IN ('win','loss') AND category_scores IS NOT NULL AND sport IS NOT NULL AND paper=1"
        ).fetchall()
    
    all_rows = real_rows + paper_rows
    if len(all_rows) < 20:
        return {}

    by_sport = {}
    for r in all_rows:
        by_sport.setdefault(r["sport"], []).append(r)

    out = {}
    for sport, sport_rows in by_sport.items():
        if len(sport_rows) < 10:
            continue  # not enough data for this league
        cat_win_sum = {c: 0.0 for c in CATEGORIES}
        cat_loss_sum = {c: 0.0 for c in CATEGORIES}
        cat_win_n = {c: 0 for c in CATEGORIES}
        cat_loss_n = {c: 0 for c in CATEGORIES}
        for r in sport_rows:
            result = r["result"]
            try:
                scores = json.loads(r["category_scores"])
            except Exception:
                continue
            is_win = result.strip().lower() == "win"
            is_paper = r["paper"] == 1
            paper_weight = 0.3 if is_paper else 1.0
            for c in CATEGORIES:
                val = scores.get(c, 0.5)
                if is_win:
                    cat_win_sum[c] += val * paper_weight
                    cat_win_n[c] += 1
                else:
                    cat_loss_sum[c] += val * paper_weight
                    cat_loss_n[c] += 1
        new_weights = {}
        for c in CATEGORIES:
            wn = cat_win_n[c]
            ln = cat_loss_n[c]
            if wn == 0 or ln == 0:
                new_weights[c] = current_weights.get(c, 0.25)
                continue
            win_avg = cat_win_sum[c] / wn
            loss_avg = cat_loss_sum[c] / ln
            diff = win_avg - loss_avg
            cur = current_weights.get(c, 0.25)
            new_weights[c] = max(0.05, min(0.50, cur + lr * diff * (1.0 if sport not in ('basketball_ncaab', 'americanfootball_ncaaf') else 0.5)))  # damp college variance
        total = sum(new_weights.values())
        if total > 0:
            new_weights = {c: v / total for c, v in new_weights.items()}
        out[sport] = new_weights
    return out


def tune_weights_by_market(db, current_weights, lr=0.05, min_n=15, include_paper=True):
    """Per-market (h2h/spreads/totals) weight tuning from CLV deltas: markets where we beat close
    get more weight, markets where we lose get less. Returns {market: weights_dict}.
    
    Args:
        include_paper: if True, also use paper ledger (paper=1) rows which have category_scores
                       but no real CLV delta. We use win/loss as proxy signal.
    """
    # Fetch non-paper rows (real CLV)
    real_rows = db.execute(
        "SELECT market, result, clv_delta, category_scores, paper FROM picks "
        "WHERE result IN ('win','loss') AND clv_delta IS NOT NULL AND clv_excluded=0 AND category_scores IS NOT NULL" + _not_paper(db, "picks")
    ).fetchall()
    
    # Fetch paper rows (win/loss only, no CLV)
    paper_rows = []
    if include_paper:
        paper_rows = db.execute(
            "SELECT market, result, category_scores, paper FROM picks "
            "WHERE result IN ('win','loss') AND clv_excluded=0 AND category_scores IS NOT NULL AND paper=1"
        ).fetchall()
    
    all_rows = real_rows + paper_rows
    if len(all_rows) < min_n * 2:
        return {}
    
    by_mkt = {}
    for r in all_rows:
        by_mkt.setdefault(r["market"] or "h2h", []).append(r)
    
    out = {}
    for mkt, mrows in by_mkt.items():
        if len(mrows) < min_n:
            continue
        
        # Compute avg CLV from real rows only
        real_mrows = [r for r in mrows if r["paper"] == 0]
        if real_mrows:
            avg_clv = sum(r["clv_delta"] for r in real_mrows) / len(real_mrows)
        else:
            avg_clv = 0.0
        
        # boost categories that correlated with wins in this market, scaled by clv signal
        new_weights = dict(current_weights)
        try:
            cat_win = {c: 0.0 for c in CATEGORIES}; cat_win_n = {c: 0 for c in CATEGORIES}
            cat_loss = {c: 0.0 for c in CATEGORIES}; cat_loss_n = {c: 0 for c in CATEGORIES}
            for r in mrows:
                scores = json.loads(r["category_scores"])
                is_win = r["result"].strip().lower() == "win"
                for c in CATEGORIES:
                    v = scores.get(c, 0.5)
                    if is_win:
                        cat_win[c] += v; cat_win_n[c] += 1
                    else:
                        cat_loss[c] += v; cat_loss_n[c] += 1
            for c in CATEGORIES:
                # discrimination vs the neutral 0.5 baseline
                win_avg = cat_win[c] / cat_win_n[c] if cat_win_n[c] else 0.5
                loss_avg = cat_loss[c] / cat_loss_n[c] if cat_loss_n[c] else 0.5
                # Use win/loss discrimination; weight paper signal less
                paper_weight = 0.3  # paper rows get 30% weight
                signal = 0.0
                if cat_win_n[c] or cat_loss_n[c]:
                    # Separate real and paper contributions
                    real_win_n = sum(1 for r in mrows if r["paper"] == 0 and r["result"].strip().lower() == "win")
                    real_loss_n = sum(1 for r in mrows if r["paper"] == 0 and r["result"].strip().lower() == "loss")
                    paper_win_n = cat_win_n[c] - real_win_n if cat_win_n[c] else 0
                    paper_loss_n = cat_loss_n[c] - real_loss_n if cat_loss_n[c] else 0
                    
                    win_avg = cat_win[c] / cat_win_n[c] if cat_win_n[c] else 0.5
                    loss_avg = cat_loss[c] / cat_loss_n[c] if cat_loss_n[c] else 0.5
                    
                    # Discrimination: how far from 0.5 the winners/losers are
                    disc_real = (win_avg - 0.5) if real_win_n else -(loss_avg - 0.5)
                    disc_paper = (win_avg - 0.5) if paper_win_n else -(loss_avg - 0.5)
                    
                    signal = disc_real + paper_weight * disc_paper
                else:
                    signal = 0.0
                
                new_weights[c] = max(0.05, min(0.50, current_weights.get(c, 0.25) + lr * signal * (1 + max(0.0, avg_clv)) * 4.0))
        except Exception:
            pass
        total = sum(new_weights.values())
        if total > 0:
            new_weights = {c: v / total for c, v in new_weights.items()}
        out[mkt] = new_weights
    return out


# ---------------------------------------------------------------------------
# Model version comparison
# ---------------------------------------------------------------------------


def compare_models(db, v_a="v1", v_b="v2_202611") -> dict:
    """Compare CLV and win rate between two model versions.

    Returns dict with per-version: n picks, win rate, avg CLV delta,
    CLV% (fraction beating close), avg edge, avg units. Also returns the delta
    (v_b - v_a) for win rate and avg CLV.
    """
    def _stats(version):
        rows = db.execute(
            "SELECT result, clv_delta, edge, units FROM picks WHERE model_version=? AND result IN ('win','loss')" + _not_paper(db, "picks"),
            (version,),
        ).fetchall()
        if not rows:
            return {
                "n": 0,
                "win_rate": None,
                "avg_clv": None,
                "clv_pct": None,
                "avg_edge": None,
                "avg_units": None,
                "total_units": None,
            }
        wins = sum(1 for r in rows if r["result"] and r["result"].strip().lower() == "win")
        n = len(rows)
        clvs = [r["clv_delta"] for r in rows if r["clv_delta"] is not None]
        edges = [r["edge"] for r in rows if r["edge"] is not None]
        units = [r["units"] for r in rows if r["units"] is not None]
        return {
            "n": n,
            "win_rate": wins / n,
            "avg_clv": sum(clvs) / len(clvs) if clvs else None,
            "clv_pct": sum(1 for c in clvs if c > 0) / len(clvs) if clvs else None,
            "avg_edge": sum(edges) / len(edges) if edges else None,
            "avg_units": sum(units) / len(units) if units else None,
            "total_units": sum(units) if units else None,
        }

    a = _stats(v_a)
    b = _stats(v_b)
    delta = {}
    if a["win_rate"] is not None and b["win_rate"] is not None:
        delta["win_rate"] = b["win_rate"] - a["win_rate"]
    if a["avg_clv"] is not None and b["avg_clv"] is not None:
        delta["avg_clv"] = b["avg_clv"] - a["avg_clv"]
    if a["avg_edge"] is not None and b["avg_edge"] is not None:
        delta["avg_edge"] = b["avg_edge"] - a["avg_edge"]
    if a["total_units"] is not None and b["total_units"] is not None:
        delta["total_units"] = b["total_units"] - a["total_units"]
    return {"v_a": v_a, "v_b": v_b, "a": a, "b": b, "delta": delta}


# ---------------------------------------------------------------------------
# Backtest: evaluate model retrospectively on historical games
# ---------------------------------------------------------------------------


def backtest(db, days_back=30, min_edge=0.0, model_version="backtest") -> dict:
    """Run the model's scoring logic on historical games and record results
    as if they had been picked at the time. Used to validate parameter changes
    before deploying them.

    Requires historical odds snapshots and results to exist in the DB.
    Returns {n_picks, win_rate, total_units, avg_edge, clv_pct}.
    """
    rows = db.execute(
        """
        SELECT p.event_id, p.market, p.outcome, p.entry_price, p.entry_point,
               p.model_prob, p.implied_prob, p.edge, p.result, p.units, p.clv_delta, p.sport, p.event_label
        FROM picks p
        WHERE p.result IN ('win','loss')
          AND p.ts >= strftime('%s', 'now', ? || ' days')
        """,
        (-days_back,),
    ).fetchall()

    if not rows:
        return {"n_picks": 0, "win_rate": None, "total_units": None, "avg_edge": None, "clv_pct": None}

    wins = sum(1 for r in rows if r["result"] and r["result"].strip().lower() == "win")
    n = len(rows)
    units = [r["units"] for r in rows if r["units"] is not None]
    edges = [r["edge"] for r in rows if r["edge"] is not None]
    clvs = [r["clv_delta"] for r in rows if r["clv_delta"] is not None]

    # per-edge-bin breakdown: which edge ranges actually pay
    bins = [(0.0, 0.02), (0.02, 0.04), (0.04, 0.08), (0.08, 1.0)]
    by_bin = {}
    for lo, hi in bins:
        sel = [r for r in rows if r["edge"] is not None and lo <= r["edge"] < hi]
        if not sel:
            continue
        w = sum(1 for r in sel if (r["result"] or "").strip().lower() == "win")
        u = sum(r["units"] or 0 for r in sel)
        by_bin[f"[{lo:.2f},{hi:.2f})"] = {"n": len(sel), "win_rate": round(w / len(sel), 3), "units": round(u, 2)}
    # per-sport breakdown (one pass over rows, which now selects sport)
    by_sport = {}
    for r in rows:
        sp = r["sport"] or "?"
        d = by_sport.setdefault(sp, {"n": 0, "w": 0, "units": 0.0})
        d["n"] += 1
        if (r["result"] or "").strip().lower() == "win":
            d["w"] += 1
        d["units"] += r["units"] or 0
    by_sport = {sp: {"n": d["n"], "win_rate": round(d["w"] / d["n"], 3) if d["n"] else None, "units": round(d["units"], 2)} for sp, d in by_sport.items()}
    # per-team leak report: teams where we consistently lose (always-fade candidates)
    # leak OPPONENTS: group by the side we did NOT bet on — a team we keep losing
    # AGAINST is the real fade candidate, not the side we picked and lost on.
    by_opp = {}
    for r in rows:
        label = r["event_label"] or ""
        teams = [t.strip() for t in label.split(" vs ") if t]
        if len(teams) == 2 and r["outcome"] in teams:
            opp = next(t for t in teams if t != r["outcome"])
        else:
            continue  # unparseable label — skip, never bucket as "?"
        d = by_opp.setdefault(opp, {"n": 0, "w": 0, "units": 0.0})
        d["n"] += 1
        if (r["result"] or "").strip().lower() == "loss":  # we lost -> opponent covered
            d["w"] += 1
        d["units"] += r["units"] or 0
    leaks = sorted(
        ((t, d) for t, d in by_opp.items() if d["n"] >= 10 and d["w"] / d["n"] > 0.65 and d["units"] < -1.0),
        key=lambda kv: kv[1]["units"],
    )
    leak_opponents = {t: {"n": d["n"], "opp_cover_rate": round(d["w"] / d["n"], 3), "our_units": round(d["units"], 2)} for t, d in leaks[:15]}
    return {
        "n_picks": n,
        "win_rate": wins / n,
        "total_units": sum(units) if units else None,
        "avg_units": (sum(units) / len(units)) if units else None,
        "avg_edge": (sum(edges) / len(edges)) if edges else None,
        "clv_pct": (sum(1 for c in clvs if c > 0) / len(clvs)) if clvs else None,
        "by_edge_bin": by_bin,
        "by_sport": by_sport,
        "leak_opponents": leak_opponents,
    }


# ---------------------------------------------------------------------------
# Backfill model_version for existing picks
# ---------------------------------------------------------------------------


def backfill_model_version(db, version="v1"):
    """Tag all picks that lack a model_version with the given version."""
    db.execute(
        "UPDATE picks SET model_version=? WHERE model_version IS NULL",
        (version,),
    )
    db.commit()
    return db.execute(
        "SELECT COUNT(*) AS n FROM picks WHERE model_version=?", (version,)
    ).fetchone()["n"]


def backfill_sport(db, budget=0):
    """Tag existing picks with their sport from event data.

    Fetches all events once per active sport from the Odds API, builds an
    event_id->sport_key map, then backfills picks by matching event_id.
    Respects budget: stops when credits exhausted.
    """
    import urllib.request, urllib.parse, json
    from statscout.secrets import odds_api_keys
    keys = odds_api_keys() or [ODDS_API_KEY]

    rows = db.execute(
        "SELECT DISTINCT event_id FROM picks WHERE sport IS NULL OR sport = ''"
    ).fetchall()
    if not rows or budget <= 0:
        return 0

    # Build event_id -> sport map by fetching all events once per sport
    event_to_sport = {}
    spent = 0
    for key in keys:
        try:
            url = f"https://api.the-odds-api.com/v4/sports/" + urllib.parse.urlencode({"apiKey": key})
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"}), timeout=12) as r:
                sports_list = json.loads(r.read().decode())
        except Exception:
            continue
        for s in sports_list:
            if not s.get("active"):
                continue
            sport_key = s["key"]
            if spent >= budget:
                break
            try:
                sched_url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
                sched_params = {"apiKey": key, "regions": "us", "markets": "h2h"}
                sched_full = sched_url + "?" + urllib.parse.urlencode(sched_params)
                with urllib.request.urlopen(urllib.request.Request(sched_full, headers={"User-Agent": "statscout/1.0"}), timeout=12) as sr:
                    sched_data = json.loads(sr.read().decode())
                for ev in sched_data:
                    event_to_sport[str(ev.get("id"))] = sport_key
                spent += 3  # each odds call costs 3 credits
            except Exception:
                continue
            if spent >= budget:
                break

    # Backfill picks
    tagged = 0
    for r in rows:
        event_id = r["event_id"]
        sport = event_to_sport.get(event_id)
        if sport:
            db.execute("UPDATE picks SET sport=? WHERE event_id=?", (sport, event_id))
            tagged += 1
    db.commit()
    return tagged


def backfill_side_role(db) -> int:
    """Fill picks.side_role for rows logged before the column existed, using
    event_label team order + outcome name (normalized). Returns rows updated."""
    rows = db.execute(
        "SELECT id, outcome, event_label, market, side_role FROM picks WHERE (side_role IS NULL OR side_role='') AND event_label IS NOT NULL AND event_label != ''"
        " UNION SELECT id, outcome, event_label, market, side_role FROM picks WHERE market='spreads' AND side_role NOT IN ('home','away','over','under')"
    ).fetchall()
    n = 0
    for r in rows:
        label = r["event_label"] or ""
        teams = [t.strip() for t in label.split(" vs ")]
        market = r["market"] or "h2h"
        outcome = r["outcome"] or ""
        role = ""
        if market == "totals":
            role = "over" if "over" in outcome.lower() else ("under" if "under" in outcome.lower() else "")
        elif len(teams) == 2:
            o = _normalize_team(outcome)
            if o == _normalize_team(teams[0]):
                role = "home"
            elif o == _normalize_team(teams[1]):
                role = "away"
        if role:
            db.execute("UPDATE picks SET side_role=? WHERE id=?", (role, r["id"]))
            n += 1
    db.commit()
    return n




def _soccer_goal_scorers(db, sport, espn_eid, event_id):
    """Return (set of scorer names lowercased, set of assist names) for a soccer event from ESPN
    scoreboard competition details (free site API, cached). Own goals excluded. Falls back to team-pair
    scoreboard scan via odds_snapshots h2h outcomes when espn_eid is empty (legacy rows)."""
    from statscout.fetch import espn as _espn
    if not espn_eid:
        outs = [x["outcome"] for x in db.execute("SELECT DISTINCT outcome FROM odds_snapshots WHERE event_id=? AND market='h2h' LIMIT 4", (event_id,)).fetchall()]
        label = " vs ".join(outs[:2]) if len(outs) >= 2 else ""
        if not label:
            ev2 = db.execute("SELECT event_label FROM picks WHERE event_id=? LIMIT 1", (event_id,)).fetchone()
            label = (ev2["event_label"] if ev2 else "") or ""
        teams = [t.strip() for t in label.split(" vs ")] if label else []
        if len(teams) != 2:
            return None
        for sb in _map_days(_days_back(7, "%Y%m%d"), lambda d: _espn.scoreboard(sport, d) or {}):
            for e in sb.get("events", []):
                comp = (e.get("competitions") or [{}])[0]
                names = {_normalize_team(c.get("team", {}).get("displayName", "")) for c in comp.get("competitors", [])}
                if names and names == {_normalize_team(t) for t in teams}:
                    espn_eid = e.get("id")
                    break
            if espn_eid:
                break
        if not espn_eid:
            return None
    # scan the days around the event (and 7 back) for the event id with finished status
    found = None
    for sb in _map_days(_days_back(7, "%Y%m%d"), lambda d: _espn.scoreboard(sport, d) or {}):
        for e in sb.get("events", []):
            if str(e.get("id")) == str(espn_eid):
                found = e
                break
        if found:
            break
    if not found:
        return None
    comp = (found.get("competitions") or [{}])[0]
    status = ((found.get("status") or {}).get("type") or {})
    if not status.get("completed"):
        return None  # game not finished — can't grade yet
    scorers, assisters = set(), set()
    for det in comp.get("details") or []:
        if det.get("scoringPlay") and not det.get("ownGoal"):
            for a in det.get("athletesInvolved") or []:
                nm = a.get("displayName")
                if nm:
                    scorers.add(nm.lower())
        # assists: ESPN detail type 'Assist' or athletesInvolved on non-goal? Goal details carry the assister as second athlete in some feeds; also check type text
        ttext = str((det.get("type") or {}).get("text") or "").lower()
        if "assist" in ttext:
            for a in det.get("athletesInvolved") or []:
                nm = a.get("displayName")
                if nm:
                    assisters.add(nm.lower())
    # goal events: second athlete involved is typically the assister
    for det in comp.get("details") or []:
        if det.get("scoringPlay"):
            inv = det.get("athletesInvolved") or []
            if len(inv) >= 2 and inv[1].get("displayName"):
                assisters.add(inv[1]["displayName"].lower())
    return scorers, assisters


def _soccer_player_game_stats(db, sport, espn_eid, event_id):
    """Per-player single-game stat lines + carded-player set for a finished soccer event.
    Returns ({player_lower: {totalShots, shotsOnTarget, foulsCommitted, ...}}, {carded names}).
    None if the event isn't finished / can't be found."""
    from statscout.fetch import espn as _espn
    if not espn_eid:
        outs = [x["outcome"] for x in db.execute("SELECT DISTINCT outcome FROM odds_snapshots WHERE event_id=? AND market='h2h' LIMIT 4", (event_id,)).fetchall()]
        label = " vs ".join(outs[:2]) if len(outs) >= 2 else ""
        if not label:
            ev2 = db.execute("SELECT event_label FROM picks WHERE event_id=? LIMIT 1", (event_id,)).fetchone()
            label = (ev2["event_label"] if ev2 else "") or ""
        teams = [t.strip() for t in label.split(" vs ")] if label else []
        if len(teams) != 2:
            return None, set()
        for sb in _map_days(_days_back(7, "%Y%m%d"), lambda d: _espn.scoreboard(sport, d) or {}):
            for e in sb.get("events", []):
                comp = (e.get("competitions") or [{}])[0]
                names = {_normalize_team(c.get("team", {}).get("displayName", "")) for c in comp.get("competitors", [])}
                if names and names == {_normalize_team(t) for t in teams}:
                    espn_eid = e.get("id")
                    break
            if espn_eid:
                break
        if not espn_eid:
            return None, set()
    lg = sport.split("_", 1)[1] if sport.startswith("soccer_") else ""
    sport_slug, league = _espn.SPORT_MAP.get(sport, ("soccer", lg))
    d = _espn._safe(_espn._get, f"{_espn.WEB}/{sport_slug}/{league}/summary?event={espn_eid}")
    if not d:
        return None, set()
    stats = {}
    for rblock in (d.get("rosters") or []):
        for a in (rblock.get("roster") or []):
            ath = a.get("athlete") or {}
            pname = (ath.get("displayName") or "").lower()
            if not pname:
                continue
            entry = {}
            for s in (a.get("stats") or []):
                nm = s.get("name")
                if nm in ("totalShots", "shotsOnTarget", "foulsCommitted", "goalAssists", "totalGoals", "saves"):
                    try:
                        entry[nm] = float(s.get("value") or 0)
                    except (TypeError, ValueError):
                        pass
            stats[pname] = entry
    # cards from the scoreboard event details (yellowCard/redCard flags + athletesInvolved)
    carded = set()
    found = None
    for sb in _map_days(_days_back(7, "%Y%m%d"), lambda dd: _espn.scoreboard(sport, dd) or {}):
        for e in sb.get("events", []):
            if str(e.get("id")) == str(espn_eid):
                found = e
                break
        if found:
            break
    if not found:
        return None, set()
    # 2026-12-03: completed guard (mirrors _soccer_goal_scorers) — a live/in-progress match
    # has partial stats and an incomplete card set; grading it would write a permanent false
    # loss on every open card Yes. Return None until the event is finished.
    st = ((found.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
    if not st.get("completed"):
        return None, set()
    for det in ((found.get("competitions") or [{}])[0].get("details") or []):
        if det.get("yellowCard") or det.get("redCard"):
            for a in det.get("athletesInvolved") or []:
                nm = a.get("displayName")
                if nm:
                    carded.add(nm.lower())
    return stats, carded


def _grade_soccer_prop(db, r) -> str:
    """Grade one soccer prop row. Markets: player_goal_scorer_anytime / player_first_goal_scorer
    (Yes/No), player_assists (Over/Under 0.5), player_shots / player_shots_on_target / player_fouls
    (Over/Under line vs boxscore stat), player_to_receive_card (Yes/No vs any card event).
    Returns 'graded'|'skipped'|'error'."""
    try:
        import re as _re
        side = r["side"] or ""
        sport = r["sport"]
        espn_eid = (r["espn_event_id"] if "espn_event_id" in r.keys() else "") or ""
        player = (r["player"] if "player" in r.keys() else "") or ""
        if not player:
            m = _re.match(r"(.+?)\s+(Over|Under|Yes|No)", side)
            if not m:
                return "skipped"
            player = m.group(1).strip().lower()
        mkt = r["market"] or ""
        res = _soccer_goal_scorers(db, sport, espn_eid, r["event_id"])
        if res is None:
            return "skipped"
        scorers, assisters = res
        price = r["price"]
        if mkt in ("player_goal_scorer_anytime", "player_first_goal_scorer"):
            hit = player in scorers
            is_yes = bool(_re.search(r"\byes\b", side, _re.I))
            result = ("win" if hit else "loss") if is_yes else ("loss" if hit else "win")
        elif mkt == "player_assists":
            # Over/Under on assist count: ESPN details expose assist events (player as 2nd athlete on a goal);
            # membership -> 1.0, else 0.0. Lines are 0.5, so this resolves Over 0.5 / Under 0.5 exactly.
            actual = 1.0 if player in assisters else 0.0
            line = r["point"]
            if line is None:
                return "skipped"
            direction = "over" if _re.search(r"\bover\b", side, _re.I) else "under"
            if direction == "over":
                result = "win" if actual > line else ("push" if actual == line else "loss")
            else:
                result = "win" if actual < line else ("push" if actual == line else "loss")
        elif mkt in ("player_shots", "player_shots_on_target", "player_fouls", "player_to_receive_card"):
            # 2026-12-03: grade from the ESPN summary boxscore roster stats + scoreboard card details.
            stats, carded = _soccer_player_game_stats(db, sport, espn_eid, r["event_id"])
            if stats is None:
                return "skipped"
            pl = stats.get(player)
            if mkt == "player_to_receive_card":
                hit = player in carded
                is_yes = bool(_re.search(r"\byes\b", side, _re.I))
                result = ("win" if hit else "loss") if is_yes else ("loss" if hit else "win")
            else:
                key = {"player_shots": "totalShots", "player_shots_on_target": "shotsOnTarget", "player_fouls": "foulsCommitted"}[mkt]
                if pl is None or r["point"] is None:
                    return "skipped"
                actual = float(pl.get(key) or 0)
                line = float(r["point"])
                direction = "over" if _re.search(r"\bover\b", side, _re.I) else "under"
                if direction == "over":
                    result = "win" if actual > line else ("push" if actual == line else "loss")
                else:
                    result = "win" if actual < line else ("push" if actual == line else "loss")
        else:
            return "skipped"
        units = compute_units(price, result) if result != "push" else 0.0
        db.execute("UPDATE prop_picks SET result=?, units=?, result_graded_ts=? WHERE id=?", (result, units, time.time(), r["id"]))
        return "graded"
    except Exception:
        return "error"


def grade_prop_picks(db) -> dict:
    """Grade player-prop picks (prop_picks) from ESPN boxscore player stats.
    Only NBA/NFL props via ESPN summary endpoint; others skipped.
    Returns {graded, skipped, errors}."""
    graded = skipped = errors = 0
    try:
        for _t in ("picks", "prop_picks"):
            if _t in [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")] and \
               "result_graded_ts" not in [c["name"] for c in db.execute(f"PRAGMA table_info({_t})").fetchall()]:
                db.execute(f"ALTER TABLE {_t} ADD COLUMN result_graded_ts REAL"); db.commit()
    except Exception:
        pass
    rows = db.execute(
        "SELECT id, ts, event_id, sport, side, market, price, point, espn_event_id, player FROM prop_picks WHERE result IS NULL"
    ).fetchall()
    for r in rows:
        try:
            sport = r["sport"]
            _is_soccer = sport.startswith("soccer_")
            if not _is_soccer and sport not in ("basketball_nba", "basketball_wnba", "basketball_ncaab", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl"):
                skipped += 1
                continue
            # soccer props grade from ESPN scoreboard goal/assist details (free site API), not boxscore
            if _is_soccer:
                res = _grade_soccer_prop(db, r)
                if res == "graded":
                    graded += 1
                elif res == "skipped":
                    skipped += 1
                else:
                    errors += 1
                continue
            # find ESPN event id by matching the odds event to ESPN scoreboard via match in main is complex;
            # we stored no espn id on prop_picks, so match by scanning recent scoreboards for the event's teams.
            # Simpler: prop_picks side is "Player Over/Under" — extract player name
            side = r["side"] or ""
            from statscout.fetch import espn as _espn
            import re as _re
            # prefer the columns stored at log time (espn_event_id + player) — exact, no scoreboard scan
            espn_eid = (r["espn_event_id"] if "espn_event_id" in r.keys() else "") or ""
            player = (r["player"] if "player" in r.keys() else "") or ""
            # 2026-12-05: legacy rows shipped before the writer stamped espn_event_id/player (empty
            # columns) can never grade — recover them: match the odds event to ESPN by id and parse
            # the player from the "Player Over/Under" side string
            if not espn_eid or not player:
                try:
                    from ..fetch.schedule import match_espn_event as _mev
                    if not espn_eid:
                        espn_eid = _mev(r["sport"], r["event_id"])[0] or ""
                except Exception:
                    pass
            if not player:
                m = _re.match(r"(.+?)\s+(Over|Under)", side)
                if not m:
                    skipped += 1
                    continue
                player = m.group(1).strip().lower()
            direction = "over" if _re.search(r"\bover\b", side, _re.I) else ("under" if _re.search(r"\bunder\b", side, _re.I) else "")
            label = ""
            if not espn_eid:
                # legacy rows (logged before espn_event_id was stamped): reconstruct the event label
                # from odds_snapshots (prop-only events have no picks row), then scan recent ESPN
                # scoreboards for a matching team pair. 7-day window — late/OT/rescheduled games.
                outs = [x["outcome"] for x in db.execute("SELECT DISTINCT outcome FROM odds_snapshots WHERE event_id=? AND market='h2h' LIMIT 4", (r["event_id"],)).fetchall()]
                label = " vs ".join(outs[:2]) if len(outs) >= 2 else ""
                if not label:
                    ev2 = db.execute("SELECT event_label FROM picks WHERE event_id=? LIMIT 1", (r["event_id"],)).fetchone()
                    label = (ev2["event_label"] if ev2 else "") or ""
                teams = [t.strip() for t in label.split(" vs ")] if label else []
                if len(teams) != 2:
                    # Fallback: parse team names from event_id like
                    # getodds_americanfootball_ncaaf_Duke_at_Arizona -> Duke, Arizona
                    eid2 = r["event_id"] or ""
                    if "_at_" in eid2:
                        left, right = eid2.split("_at_", 1)
                        for prefix in ("getodds_americanfootball_ncaaf_",
                                       "getodds_americanfootball_nfl_",
                                       "getodds_basketball_nba_",
                                       "getodds_basketball_ncaab_",
                                       "getodds_icehockey_nhl_",
                                       "getodds_baseball_mlb_"):
                            if left.startswith(prefix):
                                left = left[len(prefix):]
                                break
                        left_team = left.strip().replace("_", " ")
                        right_team = right.strip().replace("_", " ")
                        teams = [left_team, right_team] if left_team and right_team else []
                    if len(teams) != 2:
                        skipped += 1
                        continue
                from statscout.fetch import espn as _espn
                # 2026-12-05: scan around the PICK's date (±3d for reschedules), not the last 7 days —
                # legacy rows from Nov 30 never match a Dec scoreboard and skip forever
                from datetime import datetime as _dt_utc
                _pick_dt = _dt_utc.fromtimestamp(r["ts"], tz=__import__("datetime").timezone.utc)
                _pdate = _pick_dt.strftime("%Y%m%d")
                _win_days = list(dict.fromkeys([_pdate] + _days_back(3, "%Y%m%d") + [(_pick_dt + __import__("datetime").timedelta(days=off)).strftime("%Y%m%d") for off in (1, 2, 3)]))
                _win = _map_days(_win_days, lambda d: _espn.scoreboard(sport, d) or {})
                norm_team_tokens = {frozenset(_normalize_team(t).split()) for t in teams if t}
                norm_team_tokens = {nt for nt in norm_team_tokens if nt}
                for sb in _win:
                    for e in sb.get("events", []):
                        comp = (e.get("competitions") or [{}])[0]
                        names = [c.get("team", {}).get("displayName", "") for c in comp.get("competitors", [])]
                        if len(names) < 2:
                            continue
                        norm_name_token_sets = [set(_normalize_team(n).split()) for n in names if n]
                        matched_competitor_idx = set()
                        for ni, nnt in enumerate(norm_name_token_sets):
                            for nt in norm_team_tokens:
                                if ni in matched_competitor_idx:
                                    continue
                                if nt and nt <= nnt:  # all words of team name present in this competitor
                                    matched_competitor_idx.add(ni)
                                    break
                        if len(matched_competitor_idx) >= 2:
                            espn_eid = e.get("id")
                            break
                if not espn_eid:
                    skipped += 1
                    continue
            stats = _espn.boxscore_player_stats(sport, espn_eid)
            _pk = str(player).strip().lower().rstrip('.')
            pstats = stats.get(_pk) or stats.get(_pk + '.')
            if not pstats:
                # 2026-12-05: player absent from the boxscore = DNP/inactive -> the prop resolves
                # at 0 for the stat: Over loses, Under wins. Grading as a loss is correct (the
                # pick was shipped while the player was not confirmed out — the writer filter only
                # catches explicit Out/IR flags). Never skip: an ungraded row poisons the ledger.
                _stat_key = (r["market"] or "").replace("player_", "").upper()
                _val = 0.0
                _pt = r["point"]
                if _pt is not None and direction:
                    res = "win" if (direction == "under") else "loss"
                    db.execute("UPDATE prop_picks SET result=?, result_graded_ts=? WHERE id=?", (res, time.time(), r["id"]))
                    graded += 1
                    continue
                skipped += 1
                continue
            if pstats.get("_dnp"):
                # 2026-12-09 (swarm3 ledger #2): DNP/inactive VOIDS the prop per house rules —
                # distinct from a push (exact line). Record result='void', units=0, excluded from
                # push-rate estimates so push-EV (main.py) isn't corrupted.
                db.execute("UPDATE prop_picks SET result='void', units=0, result_graded_ts=? WHERE id=?", (time.time(), r["id"]))
                graded += 1
                continue
            mkt = r["market"] or ""
            if mkt == "player_points":
                actual = float(pstats.get("PTS") or 0)
            elif mkt == "player_rebounds":
                actual = float(pstats.get("REB") or 0)
            elif mkt == "player_assists":
                actual = float(pstats.get("AST") or 0)
            elif mkt == "player_points_rebounds":
                actual = float(pstats.get("PTS") or 0) + float(pstats.get("REB") or 0)
            elif mkt == "player_points_assists":
                actual = float(pstats.get("PTS") or 0) + float(pstats.get("AST") or 0)
            elif mkt == "player_points_rebounds_assists":
                actual = float(pstats.get("PTS") or 0) + float(pstats.get("REB") or 0) + float(pstats.get("AST") or 0)
            elif mkt == "player_ra":
                actual = float(pstats.get("REB") or 0) + float(pstats.get("AST") or 0)
            elif mkt == "player_threes":
                actual = float(pstats.get("3PM") or 0)
            elif mkt == "player_receptions":
                actual = float(pstats.get("REC") or 0)
            elif mkt == "player_pass_attempts":
                actual = float(pstats.get("PASS_ATT") or 0)
            elif mkt == "player_passing_yards":
                actual = float(pstats.get("PASS_YDS") or 0)
            elif mkt == "player_rushing_yards":
                actual = float(pstats.get("RUSH_YDS") or 0)
            elif mkt == "player_passing_tds":
                actual = float(pstats.get("TD") or 0)
            elif mkt == "player_shots_on_goal":
                actual = float(pstats.get("SHOTS") or pstats.get("SOT") or 0)
            elif mkt == "player_goals":
                actual = float(pstats.get("GOALS") or pstats.get("SOCCER_GOALS") or 0)
            else:
                skipped += 1
                continue
            line = r["point"]
            if line is None:
                skipped += 1
                continue
            if direction == "over":
                result = "win" if actual > line else ("push" if actual == line else "loss")
            else:
                result = "win" if actual < line else ("push" if actual == line else "loss")
            units = compute_units(r["price"], result) if result != "push" else 0.0
            db.execute("UPDATE prop_picks SET result=?, units=?, result_graded_ts=? WHERE id=?", (result, units, time.time(), r["id"]))
            graded += 1
        except Exception:
            errors += 1
    db.commit()
    return {"graded": graded, "skipped": skipped, "errors": errors}


def _del_key(db, sport, m1, m2):
    try:
        from .. import db as _dbmod
        _dbmod.meta_delete(db, f"rho_move:{sport}:{m1}:{m2}")
    except Exception:
        pass


def empirical_market_rho(db, m1: str, m2: str, days_back: int = 30, sport: str = ""):
    """Slate-level empirical correlation between two markets' LINE MOVEMENT from odds_snapshots.
    Per event, one CANONICAL outcome per market is used so home/away rows never interleave:
    spreads -> the favorite side (min point), totals -> "Over". First->last point delta per
    market per event, then Pearson rho across events. Returns (rho, n) or None when n < 10.
    Persists meta["rho_move:{sport}:{m1}:{m2}"] = {"rho", "n", "days_back", "sport"} so consumers
    can refuse stale/mismatched windows. Measured 2026-12-04: spreads<->totals line-move rho
    ~0.06 full-ledger / -0.03 over 30d (n=446) — near zero and sign-unstable across windows,
    which is exactly why the consumer applies a Fisher-z 95% CI gate (the measured rho must
    EXCLUDE the structural prior to override it) plus a matching sport key — on the current
    ledger no per-sport sample clears that CI, so priors hold until the ledger grows."""
    import sqlite3 as _s3
    try:
        cutoff = datetime.now(timezone.utc).timestamp() - days_back * 86400
        q = ("SELECT event_id, sport, market, outcome, point, ts FROM odds_snapshots "
             "WHERE market IN (?, ?) AND point IS NOT NULL AND ts >= ?")
        args = [m1, m2, cutoff]
        if sport:
            q += " AND sport = ?"
            args.append(sport)
        q += " ORDER BY ts, rowid"  # total order: duplicate ts across books in one poll batch must not make first/last arbitrary
        rows = db.execute(q, args).fetchall()
    except Exception:
        _del_key(db, sport, m1, m2)
        return None
    # Canonical outcome by IDENTITY, not by point sign: a line that crosses zero (PK/even, live
    # movement) must not drop the event — filtering on point<0 silently discards exactly the
    # biggest movers and biases rho toward 0. Instead: per (event, market), keep only the
    # lexicographically-first non-empty outcome name's rows; totals/team_totals always use "Over".
    def _canon_key(market: str) -> str:
        return "over" if market in ("totals", "team_totals") else ""
    # canonical outcome = the one with the MOST snapshots for that (event, market), tie-broken
    # lexicographically — lexicographic-FIRST alone is arbitrary and breaks when the two sides'
    # team names order opposite to the snapshot pattern (which side is kept would flip per game)
    from collections import Counter as _Counter
    counts = _Counter()
    for r in rows:
        if r["outcome"]:
            counts[(r["event_id"], r["market"], str(r["outcome"]))] += 1
    canon_choice = {}
    for (e, m, o), c in counts.items():
        want = _canon_key(m)
        if want:
            canon_choice[(e, m)] = "over"  # totals/team_totals always Over
            continue
        k = (e, m)
        cur = canon_choice.get(k)
        if cur is None or c > counts[(e, m, cur)] or (c == counts[(e, m, cur)] and o < cur):
            canon_choice[k] = o
    def _keep(r) -> bool:
        if not r["outcome"]:
            return False
        k = (r["event_id"], r["market"])
        if _canon_key(r["market"]):
            return str(r["outcome"]).lower() == _canon_key(r["market"])
        return canon_choice.get(k) == str(r["outcome"])
    snap = {}
    for r in rows:
        if _keep(r):
            snap.setdefault((r["event_id"], r["market"]), []).append(r["point"])
    ev = {}
    for (e, m), pts in snap.items():
        if len(pts) >= 2:
            ev.setdefault(e, {})[m] = pts[-1] - pts[0]
    pairs = [(v[m1], v[m2]) for v in ev.values() if m1 in v and m2 in v]
    n = len(pairs)
    if n < 10:
        _del_key(db, sport, m1, m2)  # insufficient data = no measurement exists; drop any stale record
        return None
    xs = [a for a, _ in pairs]; ys = [b for _, b in pairs]
    mx = sum(xs) / n; my = sum(ys) / n
    vx = sum((a - mx) ** 2 for a in xs); vy = sum((b - my) ** 2 for b in ys)
    if vx <= 0 or vy <= 0:
        _del_key(db, sport, m1, m2)
        return None
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    rho = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
    try:
        from .. import db as _dbmod
        _dbmod.meta_set(db, f"rho_move:{sport}:{m1}:{m2}",
                        json.dumps({"rho": round(rho, 4), "n": n, "days_back": days_back, "sport": sport,
                                    "written_ts": datetime.now(timezone.utc).timestamp()}))
    except Exception:
        pass
    return (rho, n)


def calibration_report(db, ledger: str = "picks", n_bins: int = 10):
    """Calibration report: bins graded picks by model_prob, returns predicted vs actual
    win rate per bin plus Brier score. A+ differentiator — shows whether model_prob
    matches reality."""
    where = "result IN ('win','loss') AND model_prob IS NOT NULL" + _not_paper(db, ledger)
    rows = db.execute(
        f"SELECT model_prob, result FROM {ledger} WHERE {where}"
    ).fetchall()
    if len(rows) < 10:
        return None
    # Sort by model_prob and create equal-count bins
    rows.sort(key=lambda r: r["model_prob"])
    bin_size = max(1, len(rows) // n_bins)
    report = []
    for i in range(n_bins):
        start = i * bin_size
        end = start + bin_size if i < n_bins - 1 else len(rows)
        bin_rows = rows[start:end]
        n = len(bin_rows)
        if n == 0:
            continue
        pred_pct = sum(r["model_prob"] for r in bin_rows) / n * 100
        wins = sum(1 for r in bin_rows if r["result"] and r["result"].strip().lower() == "win")
        actual_pct = wins / n * 100
        brier = sum((r["model_prob"] - (1.0 if r["result"] and r["result"].strip().lower() == "win" else 0.0)) ** 2 for r in bin_rows) / n
        report.append({
            "bucket": f"{start*100//len(rows)}-{end*100//len(rows)}pct",
            "pred_pct": pred_pct,
            "actual_pct": actual_pct,
            "n": n,
            "brier": brier,
        })
    return report
