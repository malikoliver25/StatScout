"""Backfill clv_delta for graded picks/prop_picks from Pinnacle close snapshots.
Completely free — reads existing odds_snapshots (Pinnacle eu region) already in DB.
Matches on event_id + market + side/outcome, takes the latest Pinnacle snapshot
per (event_id, market, outcome) as the close reference.
"""
import sqlite3, time
from collections import defaultdict
from statscout.engine import clv as clv_mod
from statscout import db as dbmod

DB = "statscout.db"

def main():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row

    # Build latest Pinnacle close per (event_id, market, outcome)
    pin = {}  # (event_id, market, outcome) -> row
    for r in db.execute("""SELECT event_id, market, outcome, price, point, ts
                           FROM odds_snapshots
                           WHERE book = 'pinnacle'"""):
        key = (r["event_id"], r["market"], r["outcome"])
        cur = pin.get(key)
        if cur is None or r["ts"] > cur["ts"]:
            pin[key] = dict(r)

    print(f"Pinnacle close keys: {len(pin)}")

    # --- picks ---
    n_picks = n_prop = 0
    for p in db.execute("""SELECT id, event_id, market, outcome, entry_price, entry_point,
                                  clv_delta, sport
                           FROM picks WHERE result IS NOT NULL AND result != 'void'
                           AND clv_delta IS NULL"""):
        key = (p["event_id"], p["market"], p["outcome"])
        close = pin.get(key)
        if close is None:
            continue
        delta = clv_mod.clv_delta(
            p["entry_price"], close["price"], p["market"],
            p["entry_point"], close["point"], side=p["outcome"]
        )
        db.execute("UPDATE picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close["price"], close["ts"], delta, p["id"]))
        n_picks += 1

    # --- prop_picks ---
    for p in db.execute("""SELECT id, event_id, market, side, price, point,
                                  clv_delta, sport
                           FROM prop_picks WHERE result IS NOT NULL AND result != 'void'
                           AND clv_delta IS NULL"""):
        key = (p["event_id"], p["market"], p["side"])
        close = pin.get(key)
        if close is None:
            continue
        delta = clv_mod.clv_delta(
            p["price"], close["price"], p["market"],
            p["point"], close["point"], side=p["side"]
        )
        db.execute("UPDATE prop_picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close["price"], close["ts"], delta, p["id"]))
        n_prop += 1

    db.commit()
    print(f"Backfilled CLV: picks={n_picks}, prop_picks={n_prop}")

    # --- Report ---
    print("\n=== CLV by table ===")
    for tbl in ("picks", "prop_picks"):
        row = db.execute(f"""SELECT COUNT(*) n,
                                    AVG(clv_delta) avg_delta,
                                    SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) beat
                             FROM {tbl} WHERE clv_delta IS NOT NULL""").fetchone()
        print(f"{tbl}: n={row['n']} avg_delta={row['avg_delta']:+.4f} beat_rate={row['beat']/row['n']:.1%}" if row['n'] else f"{tbl}: n=0")

    print("\n=== CLV by market (prop_picks) ===")
    for r in db.execute("""SELECT market, COUNT(*) n,
                                  AVG(clv_delta) avg_delta,
                                  SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) beat
                           FROM prop_picks WHERE clv_delta IS NOT NULL
                           GROUP BY market ORDER BY n DESC LIMIT 15"""):
        print(f"  {r['market']}: n={r['n']} avg_delta={r['avg_delta']:+.4f} beat={r['beat']/r['n']:.1%}")

    print("\n=== CLV by market (picks) ===")
    for r in db.execute("""SELECT market, COUNT(*) n,
                                  AVG(clv_delta) avg_delta,
                                  SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) beat
                           FROM picks WHERE clv_delta IS NOT NULL
                           GROUP BY market ORDER BY n DESC LIMIT 15"""):
        print(f"  {r['market']}: n={r['n']} avg_delta={r['avg_delta']:+.4f} beat={r['beat']/r['n']:.1%}")

    db.close()

if __name__ == "__main__":
    main()
