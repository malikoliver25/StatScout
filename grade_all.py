#!/usr/bin/env python3
import sqlite3

db = sqlite3.connect('statscout.db')
db.row_factory = sqlite3.Row

# Get all picks that have game scores
picks_to_grade = db.execute('''
    SELECT p.event_id, p.market, p.outcome, p.entry_price,
           g.home_score, g.away_score
    FROM picks p
    JOIN games g ON p.event_id = g.event_id
    WHERE g.home_score IS NOT NULL AND g.away_score IS NOT NULL
    AND p.result IS NULL
''').fetchall()

print(f"Picks to grade: {len(picks_to_grade)}")

count = 0
for row in picks_to_grade:
    event_id = row['event_id']
    market = row['market']
    bet_side = row['outcome']
    entry_price = row['entry_price']
    home_score = row['home_score']
    away_score = row['away_score']

    # Determine winner
    if home_score > away_score:
        winner = 'home'
    elif away_score > home_score:
        winner = 'away'
    else:
        winner = 'tie'

    # Determine if bet won
    bet_won = False
    bet_pushed = False

    if market == 'h2h':
        if bet_side == 'home' and winner == 'home':
            bet_won = True
        elif bet_side == 'away' and winner == 'away':
            bet_won = True
        elif winner == 'tie':
            bet_pushed = True
    elif market == 'spreads':
        try:
            spread = float(bet_side)
        except ValueError:
            spread = 0.0
        actual_diff = home_score - away_score
        if bet_side == 'home':
            diff = home_score - away_score + spread
            if diff > 0:
                bet_won = True
            elif diff == 0:
                bet_pushed = True
        elif bet_side == 'away':
            diff = away_score - home_score + spread
            if diff > 0:
                bet_won = True
            elif diff == 0:
                bet_pushed = True
    elif market == 'totals':
        try:
            total_score = home_score + away_score
            line = float(bet_side)
            if bet_side == 'Over':
                if total_score > line:
                    bet_won = True
                elif total_score == line:
                    bet_pushed = True
            elif bet_side == 'Under':
                if total_score < line:
                    bet_won = True
                elif total_score == line:
                    bet_pushed = True
        except (ValueError, TypeError):
            bet_won = False

    if bet_won:
        result = 'win'
    elif bet_pushed:
        result = 'push'
    else:
        result = 'loss'

    db.execute(
        'UPDATE picks SET result = ? WHERE event_id = ? AND market = ? AND outcome = ?',
        (result, event_id, market, bet_side)
    )
    count += 1

db.commit()
print(f"Graded {count} picks")

# Show win rate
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