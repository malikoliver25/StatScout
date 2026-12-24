"""Backfill clv_delta for graded prop_picks using best-book-close reference.

Completely free — reads existing odds_snapshots. For each graded prop_pick,
finds the latest snapshot per book for (event_id, market, side), then uses the
best price across books as the close reference (line-shop close = best price
we could have gotten at close). Falls back to Pinnacle if available.

clv_delta = entry_price - close_price (cents). Positive = beat the close.
"""
import sqlite3
from collections import defaultdict
from statscout.engine import clv as clv_mod
from statscout import db as dbmod

DB = "statscout.db"


def main():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row

    # Build latest snapshot per (event_id, market, side, book)
    latest_per_book = {}  # (event_id, market, side, book) -> row
    for r in db.execute("""SELECT event_id, market, outcome, price, point, book, ts
                           FROM odds_snapshots
                           WHERE market LIKE 'player_%'"""):
        key = (r["event_id"], r["market"], r["outcome"], r["book"])
        cur = latest_per_book.get(key)
        if cur is None or r["ts"] > cur["ts"]:
            latest_per_book[key] = dict(r)

    # Collapse to best price per (event_id, market, side) across books
    # For ML-style prop odds, higher price = better for bettor.
    best_close = {}  # (event_id, market, side) -> best price
    best_close_book = {}
    for (eid, mkt, side, book), row in latest_per_book.items():
        key = (eid, mkt, side)
        cur = best_close.get(key)
        if cur is None or row["price"] > cur:
            best_close[key] = row["price"]
            best_close_book[key] = book

    print(f"Prop close keys (best-book): {len(best_close)}")

    n = 0
    skipped = 0
    for p in db.execute("""SELECT id, event_id, market, side, price, point, clv_delta
                           FROM prop_picks WHERE result IS NOT NULL AND result != 'void'
                           AND clv_delta IS NULL"""):
        key = (p["event_id"], p["market"], p["side"])
        close_price = best_close.get(key)
        if close_price is None:
            skipped += 1
            continue
        # props are ML-style (not spreads/totals), so price-delta CLV
        delta = clv_mod.clv_delta(p["price"], close_price, p["market"],
                                  p["point"], None, side=p["side"])
        book = best_close_book.get(key, "")
        db.execute("UPDATE prop_picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close_price, None, delta, p["id"]))
        n += 1

    db.commit()
    print(f"Backfilled prop CLV: {n} filled, {skipped} skipped (no close reference)")

    if n > 0:
        print("\n=== Prop CLV by market (best-book close) ===")
        for r in db.execute("""SELECT market, COUNT(*) n,
                                      AVG(clv_delta) avg_delta,
                                      SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) beat
                               FROM prop_picks WHERE clv_delta IS NOT NULL
                               GROUP BY market ORDER BY n DESC LIMIT 15"""):
            print(f"  {r['market']}: n={r['n']} avg_delta={r['avg_delta']:+.2f}c beat={r['beat']/r['n']:.1%}")

    _remaining = db.execute(
        "SELECT COUNT(*) n FROM prop_picks WHERE clv_delta IS NULL AND result IS NOT NULL"
    ).fetchone()["n"]
    print(f"\n=== Remaining prop_picks without CLV: {_remaining}")

    db.close()


if __name__ == "__main__":
    main()
