"""Diagnostic: check prop gate mutual exclusivity using REAL graded data.

Methodology (addresses prior advisories):
  - Stored model_prob in prop_picks is PRE-calibration (recorded at pick time).
    Recompute post-calibration: mp_post = 0.54 + (mp_pre - 0.55) * 0.10 for mp_pre > 0.55.
  - Re-derive post-calibration edge = mp_post - implied_prob.
  - Split results by paper (0 = graded/live, 1 = kill-list shadow per db.py:95,
    excluded from ledger queries) — do NOT conflate subsets.
  - Mutual-exclusivity test: how many rows satisfy 0 < edge_post <= 0.05 AND
    mp_post <= 0.545 (the ship band)?

Defaults to the app's statscout.db (db.py connect default); pass --db to override.
Run: python3 diag_prop_gates.py [--db /path/to/db]
"""
import argparse
import os
import sqlite3

DEFAULT_DB = "statscout.db"
FALLBACK_DB = "statscout-backup-2027-01-01.db"


def pick_db(cli_db):
    if cli_db:
        return cli_db
    if os.path.exists(DEFAULT_DB):
        return DEFAULT_DB
    return FALLBACK_DB

CAP = 0.05          # props_max_edge
CEIL = 0.545        # max_win_prob


def calibrate(mp_pre):
    """Mirror score.py model_prob calibration: mp>0.55 -> compress toward 0.54."""
    if mp_pre is None:
        return None
    if mp_pre > 0.55:
        return max(0.0, min(1.0, 0.54 + (mp_pre - 0.55) * 0.10))
    return mp_pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="Path to statscout.db (default: statscout.db, then backup fallback)")
    args = ap.parse_args()
    db_path = pick_db(args.db)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    print(f"Using DB: {db_path}")
    cur = con.cursor()

    # Pull all rows with needed columns (both paper=0 and paper=1)
    rows = cur.execute("""
        SELECT id, paper, sport, market, result, edge AS edge_pre,
               model_prob AS mp_pre, implied_prob
        FROM prop_picks
        WHERE result IS NOT NULL
    """).fetchall()

    print(f"Total graded rows (result not null): {len(rows)}")
    print(f"  paper=0 (live/ledger):  {sum(1 for r in rows if r['paper'] == 0)}")
    print(f"  paper=1 (shadow kill-list): {sum(1 for r in rows if r['paper'] == 1)}")
    print()

    # Ship band test (post-calibration), split by paper
    ship_band = {0: 0, 1: 0}
    band_wins = {0: 0, 1: 0}
    dead_zone = {0: 0, 1: 0}   # edge_pre in (0.05, 0.15]: passes? killed by cap
    dead_zone_wins = {0: 0, 1: 0}

    for r in rows:
        paper = r["paper"]
        mp_pre = r["mp_pre"]
        imp = r["implied_prob"]
        if mp_pre is None or imp is None:
            continue
        mp_post = calibrate(mp_pre)
        edge_post = mp_post - imp
        won = (r["result"] == "win")

        # Ship band: 0 < edge_post <= CAP AND mp_post <= CEIL
        if edge_post is not None and 0 < edge_post <= CAP and mp_post <= CEIL:
            ship_band[paper] += 1
            if won:
                band_wins[paper] += 1

        # Dead zone: raw edge in (CAP, 0.15] — would pass floor but killed by cap
        ep = r["edge_pre"]
        if ep is not None and CAP < ep <= 0.15:
            dead_zone[paper] += 1
            if won:
                dead_zone_wins[paper] += 1

    print("=== Post-calibration ship band: 0 < edge_post <= 0.05 AND mp_post <= 0.545 ===")
    for paper in (0, 1):
        n = ship_band[paper]
        wr = band_wins[paper] / n if n else None
        label = "live/ledger (paper=0)" if paper == 0 else "shadow kill-list (paper=1)"
        print(f"  {label:<28} n={n:<4} win_rate={wr:.1%}" if wr is not None
              else f"  {label:<28} n={n:<4} win_rate=N/A")

    print()
    print("=== Dead zone check (raw edge_pre in (0.05, 0.15]): killed by cap, would-have-won? ===")
    for paper in (0, 1):
        n = dead_zone[paper]
        wr = dead_zone_wins[paper] / n if n else None
        label = "live/ledger (paper=0)" if paper == 0 else "shadow kill-list (paper=1)"
        print(f"  {label:<28} n={n:<4} win_rate={wr:.1%}" if wr is not None
              else f"  {label:<28} n={n:<4} win_rate=N/A")

    print()
    print("=== Overall raw edge distribution (all rows) ===")
    for lo, hi in [(0, CAP), (CAP, 0.08), (0.08, 0.15), (0.15, 1.0)]:
        n = sum(1 for r in rows if r["edge_pre"] is not None and lo <= r["edge_pre"] < hi)
        wins = sum(1 for r in rows if r["edge_pre"] is not None and lo <= r["edge_pre"] < hi and r["result"] == "win")
        wr = wins / n if n else None
        print(f"  edge [{lo:.2f}, {hi:.2f}): n={n:<4} win_rate={wr:.1%}" if wr is not None
              else f"  edge [{lo:.2f}, {hi:.2f}): n=0")

    print()
    print("Conclusion:")
    n0 = ship_band[0]
    if n0:
        print(f"  - {n0} live/ledger props sit in the post-calibration ship band "
              f"(win rate {band_wins[0]/n0:.1%}). Zero-ships is NOT mutual exclusivity.")
    else:
        print("  - NO live/ledger props in post-calibration ship band — mutual exclusivity holds for graded rows.")
    if dead_zone[1] > 0 and dead_zone_wins[1] and dead_zone_wins[1] / dead_zone[1] > 0.5:
        print(f"  - {dead_zone[1]} shadow rows in dead zone won at "
              f"{dead_zone_wins[1]/dead_zone[1]:.1%}: the 0.05 cap is costing volume.")
    else:
        print("  - No strong evidence the 0.05 cap is discarding winning shadow rows.")

    con.close()


if __name__ == "__main__":
    main()
