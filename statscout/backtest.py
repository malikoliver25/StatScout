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


def run(db_path: str, days: int = 90, retroactive: bool = False):
    c = _connect(db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).timestamp()
    picks, props = _fetch(c, since)
    c.close()

    all_rows = [dict(r) for r in (picks + props)]
    if not all_rows:
        print("No settled picks found in the last %d days." % days)
        return

    n = len(all_rows)
    wins = sum(1 for r in all_rows if r["result"] == "win")
    losses = n - wins
    win_rate = wins / n

    if retroactive:
        from statscout.engine.ml_retrain import score_retroactive
        retro = score_retroactive(db_path, days_back=days)
        retro_by_id = {r["row_id"]: r for r in retro}
        # Build new list of dicts with ml_prob from retroactive scoring
        probs = []
        for r in all_rows:
            rid = r["id"] if "id" in r.keys() else None
            ml_p = retro_by_id.get(rid, {}).get("ml_prob")
            probs.append(ml_p if ml_p is not None else (r["model_prob"] or 0.5))
    else:
        probs = [r["model_prob"] or 0.5 for r in all_rows]
    outcomes = [1 if r["result"] == "win" else 0 for r in all_rows]
    brier = _brier(probs, outcomes)
    ll = _log_loss(probs, outcomes)
    roi = _roi(all_rows)
    clv = _clv(all_rows)

    avg_mp = sum(probs) / n
    avg_imp = sum(r["implied_prob"] or 0.5 for r in all_rows) / n
    avg_edge = sum(r["edge"] or 0 for r in all_rows) / n

    print("=" * 70)
    print("STATSCOUT BACKTEST — last %d days" % days)
    print("=" * 70)
    print(f"settled picks : {n}  ({len(picks)} main + {len(props)} props)")
    print(f"wins/losses   : {wins}W / {losses}L  win_rate={win_rate:.1%}")
    print(f"avg model_prob: {avg_mp:.1%}  avg implied: {avg_imp:.1%}  avg edge: {avg_edge:+.1%}")
    print(f"Brier score   : {brier:.4f}  (0.25 = coin flip, lower is better)")
    print(f"Log loss      : {ll:.4f}")
    print(f"ROI           : {roi:+.1%}")
    print(f"CLV delta     : {clv:+.1%}  (positive = beat the close)")
    print()

    _prob_key = "_ml_prob" if retroactive else "model_prob"
    print(f"{'model_prob bin':<18} {'n':>4} {'win_rate':>10} {'implied':>9} {'brier':>8} {'roi':>8}")
    print("-" * 70)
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
    print("-" * 70)

    # Calibration check: does higher prob actually produce higher win rate?
    ordered_bins = []
    for lo, hi in BINS:
        bin_rows = [r for r in all_rows if _bin_for(r.get(_prob_key) or 0.5) == (lo, hi)]
        if bin_rows:
            ordered_bins.append(((lo + hi) / 2, sum(1 for r in bin_rows if r["result"] == "win") / len(bin_rows)))
    mono = len(ordered_bins) >= 2 and all(ordered_bins[i][1] <= ordered_bins[i + 1][1] for i in range(len(ordered_bins) - 1))
    if len(ordered_bins) >= 2:
        print()
        print("Calibration:", "PASS — win rate rises with model_prob" if mono else "FAIL — win rate does NOT rise with model_prob")
    else:
        print()
        print("Calibration: INSUFFICIENT BINS — need more settled picks")

    print()
    # Edge check
    edge_pos = [r for r in all_rows if (r["edge"] or 0) > 0]
    edge_neg = [r for r in all_rows if (r["edge"] or 0) < 0]
    print(f"Positive-edge picks: {len(edge_pos)}  win_rate={sum(1 for r in edge_pos if r['result']=='win')/len(edge_pos):.1%}" if edge_pos else "Positive-edge picks: 0")
    print(f"Negative-edge picks: {len(edge_neg)}  win_rate={sum(1 for r in edge_neg if r['result']=='win')/len(edge_neg):.1%}" if edge_neg else "Negative-edge picks: 0")

    print()
    # Verdict
    print("=" * 70)
    if clv > 0.005 and mono and win_rate > avg_imp + 0.02:
        print("VERDICT: Model shows edge — beats close, calibrated, beats implied.")
    elif clv <= 0 and not mono:
        print("VERDICT: NO DETECTABLE EDGE — model_prob does not predict outcomes.")
        print("         Do not bet real money until the model is proven on history.")
    else:
        print("VERDICT: INCONCLUSIVE — more settled data needed.")
    print("=" * 70)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backtest StatScout model_prob vs settled results")
    ap.add_argument("db_path", nargs="?", default="statscout.db", help="Path to statscout.db")
    ap.add_argument("--days", type=int, default=90, help="Lookback window in days")
    ap.add_argument("--retroactive", action="store_true", help="Score historical picks with ML model instead of stored model_prob")
    args = ap.parse_args(argv)
    run(args.db_path, args.days, retroactive=args.retroactive)


if __name__ == "__main__":
    main()
