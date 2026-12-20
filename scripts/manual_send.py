#!/usr/bin/env python3
"""Manual send: top cached candidates without full gate system."""
import sys, os, time
sys.path.insert(0, '/Users/malikoliver/statscout')

# Load .env
with open('.env') as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip())

from statscout import db as dbmod
from statscout.notify import telegram
from statscout.engine import odds_math as om

db = dbmod.connect()

# Get top 20 recent candidates from cache (last 6h, h2h/spreads/totals)
rows = db.execute("""
    SELECT o.event_id, o.sport, o.market, o.outcome, o.price, o.point, o.book,
           g.home_team, g.away_team, g.commence_time
    FROM odds_snapshots o
    JOIN games g ON o.event_id = g.event_id
    WHERE o.ts > ? AND o.market IN ('h2h', 'spreads', 'totals')
      AND o.price IS NOT NULL
    ORDER BY o.ts DESC
    LIMIT 100
""", (time.time() - 21600,)).fetchall()

print(f"Found {len(rows)} recent cached lines")

# Build picks from top candidates (no edge calculation, just send what we have)
picks = []
seen = set()
for r in rows:
    key = (r['event_id'], r['market'], r['outcome'])
    if key in seen:
        continue
    seen.add(key)
    
    implied = om.american_to_implied(r['price'])
    pick = {
        'event_id': r['event_id'],
        'sport': r['sport'],
        'market': r['market'],
        'outcome': r['outcome'],
        'side': r['outcome'],
        'price': r['price'],
        'best_price': r['price'],
        'point': r['point'],
        'bookmaker': r['book'],
        'model_prob': implied,  # Use implied as model prob (no edge calc)
        'implied_prob': implied,
        'edge': 0.0,  # No edge calculation
        'event_label': f"{r['away_team']} @ {r['home_team']}",
        'home_team': r['home_team'],
        'away_team': r['away_team'],
        'commence_time': r['commence_time'],
    }
    picks.append(pick)
    if len(picks) >= 20:
        break

print(f"Sending {len(picks)} picks to Telegram...")
ok = telegram.digest(picks)
print(f"Telegram send: {'OK' if ok else 'FAILED'}")

db.close()
