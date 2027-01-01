"""Backtest: score historical model_prob against actual settled results.

Answers: does the model have any edge at all?

Reads settled picks from `picks` and `prop_picks` (result IS NOT NULL, result != 'void',
paper = 0) and reports per-model_prob-bin:
  - n: number of settled picks
  - win_rate: actual win %
  - implied: avg market-implied probability
  - brier: Brier score (lower = better calibrated)
  - roi: return on investment (units won / units risked)
  - clv_delta: avg close-line-value delta (positive = beat the close)

Also reports overall ROC-AUC-ish discrimination (win rate by edge decile) and whether
the model_prob bin win rates track the predicted probabilities (calibration).

Usage:
    python -m statscout.backtest [db_path] [--days 90]
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta

BINS = [
    (0.50, 0.525),
    (0.525, 0.55),
    (0.55, 0.575),
    (0.575, 0.60),
    (0.60, 0.625),
    (0.625, 0.65),
    (0.65, 0.675),
    (0.675, 0.70),
    (0.70, 1.00),
]


def _connect(db_path: str) -> sqlite3.Connection:
    c = sqlite3.connect(db_path)
    c.row_factory = sqlite3.Row
    return c


def _fetch(c, since: float):
    rows = c.execute(
        """
        SELECT id, model_prob, implied_prob, edge, ev_per_unit, units, result,
               pinnacle_close_price, entry_price, sport, market, paper
        FROM picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND ts >= ?
        """,
        (since,),
    ).fetchall()
    prows = c.execute(
        """
        SELECT id, model_prob, implied_prob, edge, ev_per_unit, units, result,
               pinnacle_close_price, price AS entry_price, sport, market, paper
        FROM prop_picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND ts >= ?
        """,
        (since,),
    ).fetchall()
    return rows, prows


def _brier(probs, outcomes):
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs) if probs else 0.0


def _log_loss(probs, outcomes, eps=1e-12):
    total = 0.0
    for p, o in zip(probs, outcomes):
        p = min(max(p, eps), 1 - eps)
        total += -(o * math.log(p) + (1 - o) * math.log(1 - p))
    return total / len(probs) if probs else 0.0


def _roi(rows):
    risked = 0.0
    won = 0.0
    for r in rows:
        u = r["units"] or 1.0
        price = r["entry_price"] or -110
        risked += u
        if r["result"] == "win":
            # American odds payout
            if price < 0:
                won += u * (100.0 / abs(price))
            else:
                won += u * (price / 100.0)
        else:
            won -= u
    return (won / risked) if risked else 0.0


def _clv(rows):
    deltas = []
    for r in rows:
        close = r["pinnacle_close_price"]
        entry = r["entry_price"]
        if not close or not entry:
            continue
        # implied prob at close vs at entry: positive delta = beat the close
        def imp(p):
            return 1.0 / (p / 100.0 + 1) if p > 0 else 1.0 / (1 - p / 100.0)
        deltas.append(imp(entry) - imp(close))
    return sum(deltas) / len(deltas) if deltas else 0.0


def _bin_for(p):
    for lo, hi in BINS:
        if lo <= p < hi:
            return (lo, hi)
    return (1.00, 1.00)


def _kelly_fraction(edge: float, price: float) -> float:
    """Kelly fraction: edge / b where b = decimal_odds - 1 (net odds received)."""
    if edge <= 0:
        return 0.0
    # American odds -> net payout b
    if price < 0:
        b = 100.0 / abs(price)
    else:
        b = price / 100.0
    if b <= 0:
        return 0.0
    return edge / b


def _simulate(rows, min_edge: float, kelly_frac: float):
    """Filter by min_edge, size by Kelly fraction, return (units_risked, units_won)."""
    risked = 0.0
    won = 0.0
    n = 0
    for r in rows:
        edge = r["edge"] or 0.0
        if edge < min_edge:
            continue
        price = r["entry_price"] or -110
        f = _kelly_fraction(edge, price) * kelly_frac
        if f <= 0:
            continue
        u = f * 1.0  # 1 unit bankroll per pick
        risked += u
        n += 1
        if r["result"] == "win":
            if price < 0:
                won += u * (100.0 / abs(price))
            else:
                won += u * (price / 100.0)
        else:
            won -= u
    roi = (won / risked) if risked else 0.0
    return n, risked, won, roi


def run_sweep(db_path: str, days: int = 90, retroactive: bool = False):
    """Parameter sweep: edge floor x Kelly fraction. Reports best combo by ROI."""
    c = _connect(db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    picks, props = _fetch(c, since)
    c.close()

    all_rows = [dict(r) for r in (picks + props)]
    if not all_rows:
        print("No settled picks found in the last %d days." % days)
        return

    if retroactive:
        from statscout.engine.ml_retrain import score_retroactive
        retro = score_retroactive(db_path, days_back=days)
        retro_by_id = {r["row_id"]: r for r in retro}
        probs = []
        for r in all_rows:
            rid = r["id"] if "id" in r.keys() else None
            ml_p = retro_by_id.get(rid, {}).get("ml_prob")
            probs.append(ml_p if ml_p is not None else (r["model_prob"] or 0.5))
        for r, p in zip(all_rows, probs):
            r["_prob"] = p
    else:
        for r in all_rows:
            r["_prob"] = r["model_prob"] or 0.5

    n = len(all_rows)

    # Parameter grids
    edge_floors = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    kelly_fracs = [0.25, 0.50, 1.00]

    results = []
    for ef in edge_floors:
        for kf in kelly_fracs:
            cnt, risked, won, roi = _simulate(all_rows, ef, kf)
            results.append((ef, kf, cnt, risked, won, roi))

    # Sort by ROI desc
    results.sort(key=lambda x: x[5], reverse=True)

    print("=" * 78)
    print("STATSCOUT PARAMETER SWEEP — last %d days" % days)
    print("=" * 78)
    print(f"settled picks : {n}")
    print()
    print(f"{'edge_floor':>10} {'kelly':>7} {'n':>5} {'risked':>9} {'won':>9} {'roi':>9}")
    print("-" * 78)
    for ef, kf, cnt, risked, won, roi in results:
        print(f"{ef:>10.2f} {kf:>7.2f} {cnt:>5} {risked:>9.2f} {won:>9.2f} {roi:+9.1%}")
    print("-" * 78)

    best = results[0]
    print()
    print("BEST: edge_floor=%.2f kelly=%.2f -> n=%d roi=%+.1f%%" % (
        best[0], best[1], best[2], best[5] * 100))
    print()
    return best

    # Also show plain backtest with best edge floor (no kelly sizing = flat units)
    print()
    print("--- Flat-unit backtest at best edge floor ---")
    ef = best[0]
    filtered = [r for r in all_rows if (r["edge"] or 0) >= ef]
    print(f"n={len(filtered)} min_edge={ef:.2f}")
    run_filtered(filtered)


def run_filtered(rows):
    """Plain backtest on pre-filtered rows."""
    if not rows:
        print("No picks pass the filter.")
        return
    n = len(rows)
    wins = sum(1 for r in rows if r["result"] == "win")
    losses = n - wins
    win_rate = wins / n
    brier = _brier([r["_prob"] for r in rows], [1 if r["result"] == "win" else 0 for r in rows])
    ll = _log_loss([r["_prob"] for r in rows], [1 if r["result"] == "win" else 0 for r in rows])
    roi = _roi(rows)
    clv = _clv(rows)
    avg_mp = sum(r["_prob"] for r in rows) / n
    avg_imp = sum(r["implied_prob"] or 0.5 for r in rows) / n
    avg_edge = sum(r["edge"] or 0 for r in rows) / n

    print(f"settled picks : {n}")
    print(f"wins/losses   : {wins}W / {losses}L  win_rate={win_rate:.1%}")
    print(f"avg model_prob: {avg_mp:.1%}  avg implied: {avg_imp:.1%}  avg edge: {avg_edge:+.1%}")
    print(f"Brier score   : {brier:.4f}  (0.25 = coin flip, lower is better)")
    print(f"Log loss      : {ll:.4f}")
    print(f"ROI           : {roi:+.1%}")
    print(f"CLV delta     : {clv:+.1%}  (positive = beat the close)")
    print("=" * 78)


def run_pipeline_backtest(db_path: str, days: int = 90,
                          min_edge: float = 0.08,
                          kelly_frac: float = 0.25,
                          min_win_prob: float = 0.55,
                          max_edge: float = 0.15):
    """
    Item 6: Full pipeline backtest simulation.
    Simulates the actual pipeline gates on historical settled picks:
    1. Edge floor gate (min_edge)
    2. Win-prob gate (min_win_prob)
    3. Max edge cap (max_edge)
    4. Kelly sizing
    Reports ROI as if the pipeline had run historically on settled picks.
    """
    c = _connect(db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    picks, props = _fetch(c, since)
    c.close()

    all_rows = [dict(r) for r in (picks + props)]
    if not all_rows:
        print(f"No settled picks found in the last {days} days.")
        return

    print("=" * 78)
    print(f"STATSCOUT PIPELINE BACKTEST — last {days} days")
    print("=" * 78)
    print(f"settled picks : {len(all_rows)}")
    print(f"min_edge: {min_edge:.2f}  min_win_prob: {min_win_prob:.2f}  max_edge: {max_edge:.2f}  kelly: {kelly_frac:.2f}")
    print("-" * 78)

    shipped = 0
    risked = 0.0
    won = 0.0
    skipped_edge = 0
    skipped_prob = 0
    skipped_edge_cap = 0
    results_by_bin = defaultdict(lambda: {"n": 0, "w": 0, "risked": 0.0, "won": 0.0})

    for r in all_rows:
        edge = r["edge"] or 0.0
        mp = r["model_prob"] or 0.5
        price = r["entry_price"] or -110
        result = r["result"]

        # Gate 1: Edge floor
        if edge < min_edge:
            skipped_edge += 1
            continue
        # Gate 2: Max edge cap (outlier/bad-data filter)
        if edge > max_edge:
            skipped_edge_cap += 1
            continue
        # Gate 3: Win-prob floor
        if mp < min_win_prob:
            skipped_prob += 1
            continue

        # Gate 4: Kelly sizing
        f = _kelly_fraction(edge, price) * kelly_frac
        if f <= 0:
            continue

        u = f * 1.0
        risked += u
        shipped += 1
        if result == "win":
            if price < 0:
                won += u * (100.0 / abs(price))
            else:
                won += u * (price / 100.0)
        else:
            won -= u

        bin_key = _bin_for(mp)
        b = results_by_bin[bin_key]
        b["n"] += 1
        b["risked"] += u
        if result == "win":
            b["w"] += 1
            if price < 0:
                b["won"] += u * (100.0 / abs(price))
            else:
                b["won"] += u * (price / 100.0)
        else:
            b["won"] -= u

    roi = (won / risked) if risked else 0.0
    total_shipped_wins = sum(b["w"] for b in results_by_bin.values())
    total_shipped_n = sum(b["n"] for b in results_by_bin.values())
    actual_win_rate = total_shipped_wins / total_shipped_n if total_shipped_n else 0.0

    print(f"skipped_edge  : {skipped_edge}  (edge < {min_edge:.2f})")
    print(f"skipped_edge_cap: {skipped_edge_cap}  (edge > {max_edge:.2f})")
    print(f"skipped_prob  : {skipped_prob}  (prob < {min_win_prob:.2f})")
    print(f"shipped       : {shipped}")
    print(f"shipped W/L   : {total_shipped_wins}W / {total_shipped_n - total_shipped_wins}L  win_rate={actual_win_rate:.1%}")
    print(f"risked        : {risked:+.2f}u")
    print(f"won           : {won:+.2f}u")
    print(f"ROI           : {roi:+.1%}")
    print("-" * 78)
    print(f"{'prob bin':<18} {'n':>4} {'win_rate':>10} {'risked':>9} {'won':>9} {'roi':>8}")
    print("-" * 78)
    for lo, hi in BINS:
        b = results_by_bin.get((lo, hi), {})
        bn = b.get("n", 0)
        if not bn:
            continue
        bw = b.get("w", 0)
        bw_r = bw / bn
        br = b.get("risked", 0.0)
        bw_won = b.get("won", 0.0)
        broi = (bw_won / br) if br else 0.0
        print(f"[{lo:.2f}–{hi:.2f}) {bn:>4} {bw_r:>9.1%} {br:>9.2f} {bw_won:>9.2f} {broi:+7.1%}")
    print("-" * 78)

    verdict = "PASS" if roi > 0.05 and actual_win_rate > 0.525 else "FAIL"
    print()
    print(f"Pipeline verdict: {verdict} — "
          f"{'EDGE DETECTED' if verdict == 'PASS' else 'NO EDGE — do not bet real money'}")
    print("=" * 78)
    return roi


def run(db_path: str, days: int = 90, retroactive: bool = False, sweep: bool = False,
        pipeline_backtest: bool = False):
    if sweep:
        run_sweep(db_path, days, retroactive)
        return
    if pipeline_backtest:
        run_pipeline_backtest(db_path, days)
        return
    c = _connect(db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    picks, props = _fetch(c, since)
    c.close()

    all_rows = [dict(r) for r in (picks + props)]
    if not all_rows:
        print("No settled picks found in the last %d days." % days)
        return

    if retroactive:
        from statscout.engine.ml_retrain import score_retroactive
        retro = score_retroactive(db_path, days_back=days)
        retro_by_id = {r["row_id"]: r for r in retro}
        probs = []
        for r in all_rows:
            rid = r["id"] if "id" in r.keys() else None
            ml_p = retro_by_id.get(rid, {}).get("ml_prob")
            probs.append(ml_p if ml_p is not None else (r["model_prob"] or 0.5))
        for r, p in zip(all_rows, probs):
            r["_prob"] = p
    else:
        for r in all_rows:
            r["_prob"] = r["model_prob"] or 0.5

    n = len(all_rows)
    wins = sum(1 for r in all_rows if r["result"] == "win")
    losses = n - wins
    win_rate = wins / n
    brier = _brier(probs, outcomes) if False else _brier([r["_prob"] for r in all_rows], [1 if r["result"] == "win" else 0 for r in all_rows])
    ll = _log_loss([r["_prob"] for r in all_rows], [1 if r["result"] == "win" else 0 for r in all_rows])
    roi = _roi(all_rows)
    clv = _clv(all_rows)

    avg_mp = sum(r["_prob"] for r in all_rows) / n
    avg_imp = sum(r["implied_prob"] or 0.5 for r in all_rows) / n
    avg_edge = sum(r["edge"] or 0 for r in all_rows) / n

    print("=" * 78)
    print("STATSCOUT BACKTEST — last %d days" % days)
    print("=" * 78)
    print(f"settled picks : {n}  ({len(picks)} main + {len(props)} props)")
    print(f"wins/losses   : {wins}W / {losses}L  win_rate={win_rate:.1%}")
    print(f"avg model_prob: {avg_mp:.1%}  avg implied: {avg_imp:.1%}  avg edge: {avg_edge:+.1%}")
    print(f"Brier score   : {brier:.4f}  (0.25 = coin flip, lower is better)")
    print(f"Log loss      : {ll:.4f}")
    print(f"ROI           : {roi:+.1%}")
    print(f"CLV delta     : {clv:+.1%}  (positive = beat the close)")
    print()

    _prob_key = "_prob"
    print(f"{'prob bin':<18} {'n':>4} {'win_rate':>10} {'implied':>9} {'brier':>8} {'roi':>8}")
    print("-" * 78)
    for lo, hi in BINS:
        bin_rows = [r for r in all_rows if _bin_for(r.get(_prob_key) or 0.5) == (lo, hi)]
        if not bin_rows:
            continue
        bn = len(bin_rows)
        bw = sum(1 for r in bin_rows if r["result"] == "win")
        bwr = bw / bn
        bip = sum(r["implied_prob"] or 0.5 for r in bin_rows) / bn
        bb = _brier([r.get(_prob_key) or 0.5 for r in bin_rows],
                    [1 if r["result"] == "win" else 0 for r in bin_rows])
        broi = _roi(bin_rows)
        print(f"[{lo:.2f}–{hi:.2f}) {bn:>4} {bwr:>9.1%} {bip:>8.1%} {bb:>7.3f} {broi:+7.1%}")
    print("-" * 78)

    ordered_bins = []
    for lo, hi in BINS:
        bin_rows = [r for r in all_rows if _bin_for(r.get(_prob_key) or 0.5) == (lo, hi)]
        if bin_rows:
            ordered_bins.append(((lo + hi) / 2, sum(1 for r in bin_rows if r["result"] == "win") / len(bin_rows)))
    mono = len(ordered_bins) >= 2 and all(ordered_bins[i][1] <= ordered_bins[i + 1][1] for i in range(len(ordered_bins) - 1))
    if len(ordered_bins) >= 2:
        print()
        print("Calibration:", "PASS — win rate rises with prob" if mono else "FAIL — win rate does NOT rise with prob")
    else:
        print()
        print("Calibration: INSUFFICIENT BINS — need more settled picks")

    print()
    edge_pos = [r for r in all_rows if (r["edge"] or 0) > 0]
    edge_neg = [r for r in all_rows if (r["edge"] or 0) < 0]
    print(f"Positive-edge picks: {len(edge_pos)}  win_rate={sum(1 for r in edge_pos if r['result']=='win')/len(edge_pos):.1%}" if edge_pos else "Positive-edge picks: 0")
    print(f"Negative-edge picks: {len(edge_neg)}  win_rate={sum(1 for r in edge_neg if r['result']=='win')/len(edge_neg):.1%}" if edge_neg else "Negative-edge picks: 0")

    print()
    print("=" * 78)
    if clv > 0.005 and mono and win_rate > avg_imp + 0.02:
        print("VERDICT: Model shows edge — beats close, calibrated, beats implied.")
    elif clv <= 0 and not mono:
        print("VERDICT: NO DETECTABLE EDGE — prob does not predict outcomes.")
        print("         Do not bet real money until the model is proven on history.")
    else:
        print("VERDICT: INCONCLUSIVE — more settled data needed.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backtest StatScout model_prob vs settled results")
    ap.add_argument("db_path", nargs="?", default="statscout.db", help="Path to statscout.db")
    ap.add_argument("--days", type=int, default=90, help="Lookback window in days")
    ap.add_argument("--retroactive", action="store_true", help="Score historical picks with ML model instead of stored model_prob")
    ap.add_argument("--sweep", action="store_true", help="Parameter sweep: edge floor x Kelly fraction to find best combo")
    ap.add_argument("--pipeline-backtest", action="store_true", help="Simulate full pipeline gates on historical settled picks")
    args = ap.parse_args(argv)
    run(args.db_path, args.days, retroactive=args.retroactive, sweep=args.sweep,
        pipeline_backtest=args.pipeline_backtest)


if __name__ == "__main__":
    main()
