#!/usr/bin/env python3
"""Grade all unsettled picks using game results from the database."""
import sqlite3
import time

DB_PATH = 'statscout.db'

def grade_picks():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    
    rows = db.execute("""
        SELECT p.id, p.market, p.outcome, p.entry_point,
               g.home_team, g.away_team, g.home_score, g.away_score
        FROM picks p
        INNER JOIN games g ON p.event_id = g.event_id
        WHERE p.result IS NULL
        AND g.home_score IS NOT NULL
        AND g.away_score IS NOT NULL
    """).fetchall()
    
    print(f"Picks to grade: {len(rows)}")
    
    graded = 0
    wins = 0
    losses = 0
    pushes = 0
    
    for pick in rows:
        home_score = pick['home_score']
        away_score = pick['away_score']
        market = pick['market']
        outcome_raw = str(pick['outcome']) if pick['outcome'] else ''
        point = pick['entry_point'] or 0
        
        result = None
        
        # Parse outcome string like '[+42.5]' or '+42.5' or '-42.5' or '[ 147.5]'
        try:
            s = outcome_raw.strip()
            if s.startswith('[') and s.endswith(']'):
                s = s[1:-1]
            outcome_val = float(s)
        except (ValueError, TypeError):
            continue
        
        if market == 'h2h':
            home_team = pick['home_team'] or ''
            away_team = pick['away_team'] or ''
            
            if home_score > away_score:
                winner = 'home'
            elif away_score > home_score:
                winner = 'away'
            else:
                winner = 'TIE'
            
            picked_home = False
            picked_away = False
            
            if outcome_raw:
                outcome_lower = outcome_raw.lower().strip()
                if home_team and outcome_lower in home_team.lower():
                    picked_home = True
                elif away_team and outcome_lower in away_team.lower():
                    picked_away = True
                else:
                    home_abbr = home_team.split()[-1].upper() if home_team else ''
                    away_abbr = away_team.split()[-1].upper() if away_team else ''
                    if outcome_raw and home_abbr and home_abbr in outcome_raw.upper():
                        picked_home = True
                    elif outcome_raw and away_abbr and away_abbr in outcome_raw.upper():
                        picked_away = True
            
            if winner == 'TIE':
                result = 'push'
            elif (picked_home and winner == 'home') or (picked_away and winner == 'away'):
                result = 'win'
            else:
                result = 'loss'
        
        elif market == 'spreads':
            margin = home_score - away_score
            
            if outcome_val > 0:
                # Home is underdog getting points
                if margin > -point:
                    result = 'win'
                elif margin < -point:
                    result = 'loss'
                else:
                    result = 'push'
            else:
                # Home is favorite laying points
                if margin > abs(point):
                    result = 'win'
                elif margin < abs(point):
                    result = 'loss'
                else:
                    result = 'push'
            
        elif market == 'totals':
            combined = home_score + away_score
            
            if outcome_raw and 'over' in outcome_raw.lower():
                if combined > point:
                    result = 'win'
                elif combined < point:
                    result = 'loss'
                else:
                    result = 'push'
            elif outcome_raw and 'under' in outcome_raw.lower():
                if combined < point:
                    result = 'win'
                elif combined > point:
                    result = 'loss'
                else:
                    result = 'push'
            else:
                continue
        else:
            continue
        
        if result:
            db.execute(
                "UPDATE picks SET result = ?, result_graded_ts = ? WHERE id = ?",
                (result, int(time.time()), pick['id'])
            )
            
            if result == 'win':
                wins += 1
            elif result == 'loss':
                losses += 1
            elif result == 'push':
                pushes += 1
            graded += 1
    
    db.commit()
    print(f"Graded {graded} picks: {wins} wins, {losses} losses, {pushes} pushes")
    if graded > 0:
        print(f"Win rate: {wins/graded*100:.1f}%")
    
    db.close()
    return graded, wins, losses, pushes

if __name__ == '__main__':
    grade_picks()