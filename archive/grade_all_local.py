#!/usr/bin/env python3
"""Grade all ungraded picks and props using ONLY local DB data - zero external API calls."""
import sqlite3
import sys

DB_PATH = 'statscout.db'

def parse_price(s):
    """Convert various price formats to decimal odds."""
    if s is None:
        return None
    try:
        return float(s)
    except (ValueError, TypeError):
        return None

def grade_picks(db):
    """Grade all ungraded game picks using local DB data."""
    cur = db.cursor()
    
    cur.execute("""
        SELECT p.id, p.sport, p.market, p.side_role, p.outcome, p.event_id,
               p.entry_price, p.entry_point, p.model_prob, p.implied_prob,
               g.home_score, g.away_score, g.is_final
        FROM picks p
        LEFT JOIN games g ON p.event_id = g.event_id
        WHERE p.result IS NULL
    """)
    picks = cur.fetchall()
    
    print(f"Found {len(picks)} ungraded picks")
    
    graded = 0
    wins = 0
    losses = 0
    pushes = 0
    skipped_no_score = 0
    skipped_no_side = 0
    skipped_no_price = 0
    
    for pick in picks:
        pid = pick['id']
        market = (pick['market'] or '').lower()
        side_role = (pick['side_role'] or '').lower()
        outcome = pick['outcome']
        entry_price = pick['entry_price']
        entry_point = pick['entry_point']
        home_score = pick['home_score']
        away_score = pick['away_score']
        is_final = pick['is_final']
        
        if home_score is None or away_score is None or not is_final:
            skipped_no_score += 1
            continue
        
        # Determine side
        if side_role in ('home', 'away'):
            side = side_role
        elif outcome:
            outcome_lower = outcome.lower().strip()
            if outcome_lower in ('home', 'away'):
                side = outcome_lower
            elif outcome_lower in ('over', 'under'):
                side = outcome_lower
            else:
                skipped_no_side += 1
                continue
        else:
            skipped_no_side += 1
            continue
        
        # Determine line/spread/total
        line_val = None
        for key in ['entry_point', 'prop_line', 'line']:
            v = pick.get(key)
            if v is not None:
                try:
                    line_val = float(v)
                    break
                except (ValueError, TypeError):
                    pass
        
        # Grade based on market type
        won = None
        pnl = None
        
        if market in ('h2h', 'moneyline', 'ml'):
            if home_score > away_score:
                home_won = True
            elif away_score > home_score:
                home_won = False
            else:
                pushes += 1
                cur.execute("UPDATE picks SET result = 'push', home_score = ?, away_score = ?, result_graded_ts = datetime('now') WHERE id = ?",
                           (home_score, away_score, pid))
                graded += 1
                continue
            
            won = (side == 'home' and home_won) or (side == 'away' and not home_won)
            
            if entry_price is not None:
                try:
                    price = float(entry_price)
                    if won:
                        if price > 0:
                            pnl = price / 100.0
                        else:
                            pnl = 100.0 / abs(price)
                    else:
                        pnl = -1.0
                except (ValueError, TypeError):
                    pnl = None
        
        elif market in ('spreads', 'spread'):
            if line_val is None:
                skipped_no_side += 1
                continue
            
            home_margin = home_score - away_score
            
            if side == 'home':
                won = (home_margin + line_val) > 0
            elif side == 'away':
                won = (-home_margin + line_val) > 0
            else:
                skipped_no_side += 1
                continue
            
            if entry_price is not None:
                try:
                    price = float(entry_price)
                    if won:
                        if price > 0:
                            pnl = price / 100.0
                        else:
                            pnl = 100.0 / abs(price)
                    else:
                        pnl = -1.0
                except (ValueError, TypeError):
                    pnl = None
        
        elif market in ('totals', 'total'):
            if line_val is None:
                skipped_no_side += 1
                continue
            
            total_score = home_score + away_score
            
            if side == 'over':
                won = total_score > line_val
            elif side == 'under':
                won = total_score < line_val
            else:
                skipped_no_side += 1
                continue
            
            if entry_price is not None:
                try:
                    price = float(entry_price)
                    if won:
                        if price > 0:
                            pnl = price / 100.0
                        else:
                            pnl = 100.0 / abs(price)
                    else:
                        pnl = -1.0
                except (ValueError, TypeError):
                    pnl = None
        
        else:
            continue
        
        if won is None:
            continue
        
        cur.execute(
            "UPDATE picks SET result = ?, pnl = ?, home_score = ?, away_score = ?, result_graded_ts = datetime('now') WHERE id = ?",
            ('win' if won else 'loss', pnl, home_score, away_score, pid)
        )
        
        graded += 1
        if won:
            wins += 1
        else:
            losses += 1
    
    db.commit()
    print(f"\nGraded {graded} picks: {wins} wins, {losses} losses, {pushes} pushes")
    if graded > 0:
        print(f"Win rate: {wins/graded*100:.1f}%")
    print(f"Skipped (no score): {skipped_no_score}")
    print(f"Skipped (no side/line): {skipped_no_side}")
    print(f"Skipped (no price): {skipped_no_price}")

def grade_prop_picks(db):
    """Grade all ungraded prop picks using local DB data."""
    cur = db.cursor()
    
    cur.execute("""
        SELECT p.id, p.sport, p.market, p.side, p.event_id,
               p.price, p.point, p.model_prob, p.implied_prob,
               g.home_score, g.away_score, g.is_final
        FROM prop_picks p
        LEFT JOIN games g ON p.event_id = g.event_id
        WHERE p.result IS NULL
    """)
    props = cur.fetchall()
    
    print(f"\nFound {len(props)} ungraded props")
    
    graded = 0
    wins = 0
    losses = 0
    pushes = 0
    skipped_no_score = 0
    skipped_no_side = 0
    skipped_no_price = 0
    
    for prop in props:
        pid = prop['id']
        market = (prop['market'] or '').lower()
        side_role = (prop['side'] or '').lower()
        home_score = prop['home_score']
        away_score = prop['away_score']
        is_final = prop['is_final']
        
        if home_score is None or away_score is None or not is_final:
            skipped_no_score += 1
            continue
        
        if side_role not in ('over', 'under'):
            skipped_no_side += 1
            continue
        
        line_val = prop['point']
        if line_val is None:
            skipped_no_side += 1
            continue
        try:
            line_val = float(line_val)
        except (ValueError, TypeError):
            skipped_no_side += 1
            continue
        
        total_score = home_score + away_score
        
        if side_role == 'over':
            won = total_score > line_val
        elif side_role == 'under':
            won = total_score < line_val
        else:
            skipped_no_side += 1
            continue
        
        if prop['price'] is not None:
            try:
                price = float(prop['price'])
                if won:
                    if price > 0:
                        pnl = price / 100.0
                    else:
                        pnl = 100.0 / abs(price)
                else:
                    pnl = -1.0
            except (ValueError, TypeError):
                pnl = None
        else:
            pnl = None
        
        cur.execute(
            "UPDATE prop_picks SET result = ?, pnl = ?, home_score = ?, away_score = ?, result_graded_ts = datetime('now') WHERE id = ?",
            ('win' if won else 'loss', pnl, home_score, away_score, pid)
        )
        
        graded += 1
        if won:
            wins += 1
        else:
            losses += 1
    
    db.commit()
    print(f"\nGraded {graded} props: {wins} wins, {losses} losses")
    if graded > 0:
        print(f"Win rate: {wins/graded*100:.1f}%")
    print(f"Skipped (no score): {skipped_no_score}")
    print(f"Skipped (no side/line): {skipped_no_side}")
    print(f"Skipped (no price): {skipped_no_price}")

if __name__ == '__main__':
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    grade_picks(db)
    grade_prop_picks(db)
    db.close()