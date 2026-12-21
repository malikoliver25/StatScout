#!/usr/bin/env python3
import sqlite3

db = sqlite3.connect('statscout.db')
db.row_factory = sqlite3.Row

print(f'Games total: {db.execute("SELECT COUNT(*) FROM games").fetchone()[0]}')
print(f'Games with scores: {db.execute("SELECT COUNT(*) FROM games WHERE home_score IS NOT NULL AND away_score IS NOT NULL").fetchone()[0]}')
print(f'Picks total: {db.execute("SELECT COUNT(*) FROM picks").fetchone()[0]}')
print(f'Picks graded: {db.execute("SELECT COUNT(*) FROM picks WHERE result IS NOT NULL").fetchone()[0]}')
print(f'Props total: {db.execute("SELECT COUNT(*) FROM prop_picks").fetchone()[0]}')
print(f'Props graded: {db.execute("SELECT COUNT(*) FROM prop_picks WHERE result IS NOT NULL").fetchone()[0]}')

print()
print("=" * 60)
print("WIN RATE BY MARKET (picks)")
print("=" * 60)
for row in db.execute(
    """
    SELECT market, COUNT(*) as n,
           SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
           SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
           SUM(CASE WHEN result = 'push' THEN 1 ELSE 0 END) as pushes,
           ROUND(SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as win_rate,
           ROUND(AVG(clv_delta), 3) as avg_clv
    FROM picks 
    WHERE result IS NOT NULL
    GROUP BY market
    ORDER BY win_rate DESC
""").fetchall():
    print(f"  {row['market']}: {row['wins']}-{row['losses']}-{row['pushes']} ({row['win_rate']}%), CLV={row['avg_clv']}")

print()
print("=" * 60)
print("WIN RATE BY MARKET (props)")
print("=" * 60)
for row in db.execute(
    """
    SELECT market, COUNT(*) as n,
           SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
           SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
           SUM(CASE WHEN result = 'push' THEN 1 ELSE 0 END) as pushes,
           ROUND(SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as win_rate,
           ROUND(AVG(clv_delta), 3) as avg_clv
    FROM prop_picks 
    WHERE result IS NOT NULL
    GROUP BY market
    ORDER BY win_rate DESC
""").fetchall():
    print(f"  {row['market']}: {row['wins']}-{row['losses']}-{row['pushes']} ({row['win_rate']}%), CLV={row['avg_clv']}")

db.close()
print("\nDone!")