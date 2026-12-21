"""
Grade all picks and props by fetching final scores from ESPN API.
"""
import sqlite3
import json
import urllib.request
import datetime
import time
from datetime import datetime, timedelta

ESPORT_MAP = {
    'americanfootball_nfl': ('americanfootball', 'nfl'),
    'basketball_nba': ('basketball', 'nba'),
    'icehockey_nhl': ('hockey', 'nhl'),
    'basketball_ncaab': ('basketball', 'mens-college-basketball'),
    'americanfootball_ncaaf': ('americanfootball', 'college-football'),
    'baseball_mlb': ('baseball', 'mlb'),
    'basketball_wnba': ('basketball', 'wnba'),
    'soccer_epl': ('soccer', 'eng.1'),
    'soccer_spain_la_liga': ('soccer', 'esp.1'),
    'soccer_germany_bundesliga': ('soccer', 'ger.1'),
    'soccer_italy_serie_a': ('soccer', 'ita.1'),
    'soccer_france_ligue_one': ('soccer', 'fra.1'),
    'soccer_usa_mls': ('soccer', 'usa.1'),
    'soccer_uefa_champs_league': ('soccer', 'uefa.champions'),
    'mma_mixed_martial_arts': ('mma', 'mma'),
    'boxing_boxing': ('boxing', 'boxing'),
}

def fetch_espn_scores(sport_key, league_key, date_str):
    """Fetch scores from ESPN API for a given date."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_key}/{league_key}/scoreboard?dates={date_str}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        print(f"  Error fetching {sport_key}/{league_key} {date_str}: {e}")
        return None

def update_game_scores(db):
    """Fetch scores from ESPN and update games table."""
    print("Fetching game scores from ESPN...")
    
    # Get all unique dates from games table
    dates = db.execute("SELECT DISTINCT date(substr(commence_time,1,10)) as d FROM games ORDER BY d").fetchall()
    
    total_updated = 0
    total_errors = 0
    
    for row in dates:
        date_str = row['d'].replace('-', '')
        print(f"\nFetching scores for {row['d']}...")
        
        # Get unique sports for this date
        sports = db.execute('''
            SELECT DISTINCT sport FROM games 
            WHERE date(substr(commence_time,1,10)) = ?
        ''', (row['d'],)).fetchall()
        
        for sport_row in sports:
            sport = sport_row['sport']
            sport_info = ESPORT_MAP.get(sport)
            if not sport_info:
                continue
            
            sport_key, league_key = sport_info
            data = fetch_espn_scores(sport_key, league_key, date_str)
            
            if not data:
                continue
            
            events = data.get('events', [])
            updated_today = 0
            
            for event in events:
                event_id = event.get('id')
                competitions = event.get('competitions', [])
                
                for comp in competitions:
                    competitors = comp.get('competitors', [])
                    home_score = None
                    away_score = None
                    is_final = 0
                    
                    for comp_team in competitors:
                        team = comp_team.get('team', {})
                        team_name = team.get('displayName', team.get('shortName', team.get('name', '')))
                        score = comp_team.get('score')
                        home_away = comp_team.get('homeAway', '')
                        
                        if score is not None:
                            try:
                                score_val = int(score)
                            except (ValueError, TypeError):
                                score_val = None
                            
                            if home_away == 'home':
                                home_score = score_val
                            elif home_away == 'away':
                                away_score = score_val
                    
                    status = comp.get('status', {})
                    status_type = status.get('type', {})
                    if status_type.get('completed'):
                        is_final = 1
                    
                    if home_score is not None and away_score is not None:
                        db.execute(
                            "UPDATE games SET home_score = ?, away_score = ?, is_final = ? WHERE event_id = ?",
                            (home_score, away_score, is_final, event_id)
                        )
                        updated_today += 1
                        total_updated += 1
            
            db.commit()
        
        print(f"  {row['d']}: updated games")
    
    print(f"\nTotal games updated with scores: {total_updated}")
    return total_updated

def grade_all_picks(db):
    """Grade all picks and props using calibrate module."""
    from statscout.engine import calibrate
    
    print("\n=== GRADING PICKS ===")
    result = calibrate.grade_unsettled_picks(db)
    print(f"Picks graded: {result.get('graded', 0)}, skipped: {result.get('skipped', 0)}, errors: {result.get('errors', 0)}")
    
    print("\n=== GRADING PROPS ===")
    result = calibrate.grade_prop_picks(db)
    print(f"Props graded: {result.get('graded', 0)}, skipped: {result.get('skipped', 0)}, errors: {result.get('errors', 0)}")

def print_win_rate_report(db):
    """Print win rate by market."""
    print("\n" + "="*60)
    print("WIN RATE REPORT")
    print("="*60)
    
    print("\n--- PICKS BY MARKET ---")
    for row in db.execute('''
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
    ''').fetchall():
        print(f"  {row['market']}: {row['wins']}-{row['losses']}-{row['pushes']} ({row['win_rate']}%), CLV={row['avg_clv']}")

    print("\n--- PROPS BY MARKET ---")
    for row in db.execute('''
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
    ''').fetchall():
        print(f"  {row['market']}: {row['wins']}-{row['losses']}-{row['pushes']} ({row['win_rate']}%), CLV={row['avg_clv']}")

def main():
    db = sqlite3.connect('statscout.db')
    db.row_factory = sqlite3.Row
    
    print("="*60)
    print("STEP 1: Fetch game scores from ESPN")
    print("="*60)
    updated = update_game_scores(db)
    db.commit()
    
    print(f"\n{'='*60}")
    print("STEP 2: Grade all picks and props")
    print("="*60)
    grade_all_picks(db)
    db.commit()
    
    print("\n" + "="*60)
    print("STEP 3: Win Rate Report")
    print("="*60)
    print_win_rate_report(db)
    
    db.close()
    print("\nDone!")

if __name__ == '__main__':
    main()
