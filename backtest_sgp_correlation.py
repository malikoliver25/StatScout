"""Backtest empirical same-game correlations from settled picks.

Groups settled picks by event, computes realized co-occurrence (phi coefficient / rho)
for each (sport, market_pair), and writes rho_move:{sport}:{m1}:{m2} into DB meta
where market_pair_correlation() reads it.

Run: python backtest_sgp_correlation.py
"""
import json
import math
import time
from collections import defaultdict

from statscout import db as dbmod


def _phi_coefficient(n11, n10, n01, n00):
    """Phi coefficient for a 2x2 contingency table of two binary outcomes."""
    n1p = n11 + n10
    n0p = n01 + n00
    np1 = n11 + n01
    np0 = n10 + n00
    denom = math.sqrt(n1p * n0p * np1 * np0)
    if denom <= 0:
        return 0.0
    return (n11 * n00 - n10 * n01) / denom


def main():
    db = dbmod.connect()
    # Settled picks with results, grouped by event
    rows = db.execute(
        """SELECT event_id, sport, market, outcome AS side, result
           FROM picks
           WHERE result IS NOT NULL AND result != 'void'
             AND event_id IS NOT NULL
        UNION ALL
        SELECT event_id, sport, market, side, result
           FROM prop_picks
           WHERE result IS NOT NULL AND result != 'void'
             AND event_id IS NOT NULL
        ORDER BY event_id"""
    ).fetchall()

    by_event = defaultdict(list)
    for r in rows:
        by_event[r["event_id"]].append(r)

    # Aggregate pairwise outcomes by (sport, market_pair)
    pair_counts = defaultdict(lambda: {"n11": 0, "n10": 0, "n01": 0, "n00": 0, "n": 0})

    for eid, picks in by_event.items():
        if len(picks) < 2:
            continue
        sport = picks[0]["sport"] or ""
        # pairwise combinations within the event
        for i in range(len(picks)):
            for j in range(i + 1, len(picks)):
                a, b = picks[i], picks[j]
                m1, m2 = a["market"], b["market"]
                if m1 == m2:
                    continue
                # canonical order for the pair key
                key = tuple(sorted((m1, m2)))
                # outcome: win=1, loss=0, push=skip (treat as no-data)
                oa = 1 if a["result"] == "win" else (0 if a["result"] == "loss" else None)
                ob = 1 if b["result"] == "win" else (0 if b["result"] == "loss" else None)
                if oa is None or ob is None:
                    continue
                pc = pair_counts[(sport, key)]
                pc["n"] += 1
                if oa == 1 and ob == 1:
                    pc["n11"] += 1
                elif oa == 1 and ob == 0:
                    pc["n10"] += 1
                elif oa == 0 and ob == 1:
                    pc["n01"] += 1
                else:
                    pc["n00"] += 1

    written = 0
    skipped_thin = 0
    now = time.time()
    for (sport, (m1, m2)), pc in pair_counts.items():
        n = pc["n"]
        if n < 10:
            skipped_thin += 1
            continue
        rho = _phi_coefficient(pc["n11"], pc["n10"], pc["n01"], pc["n00"])
        # clamp to valid correlation range
        rho = max(-0.99, min(0.99, rho))
        payload = {
            "n": n,
            "rho": round(rho, 4),
            "sport": sport,
            "written_ts": now,
            "source": "settled_picks_phi",
        }
        key = f"rho_move:{sport}:{m1}:{m2}"
        dbmod.meta_set(db, key, json.dumps(payload))
        written += 1

    db.commit()
    db.close()
    print(f"SGP correlation backfill: wrote {written} rho entries, skipped {skipped_thin} thin pairs (n<10)")


if __name__ == "__main__":
    main()
