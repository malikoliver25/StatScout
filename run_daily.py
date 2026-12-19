#!/usr/bin/env python3
"""
Simple daily runner for manual execution
Usage: python run_daily.py [--dry-run]
Runs in ~30-60 seconds vs 3+ minutes for full agent pipeline
"""
import os
import sys
import asyncio
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load .env
env_file = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_file):
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip())

def log(msg):
    print(f"[{datetime.now(timezone.utc).isoformat()}] {msg}", flush=True)

async def run_scheduled(dry_run=False):
    """Run simplified scheduled cycle."""
    from statscout import db as dbmod
    from statscout.engine import clv as clv_mod
    from statscout.fetch import odds as odds_api
    
    # Budget
    budget_per_run = 0 if dry_run else 260
    os.environ['STATSCOUT_DRY_RUN'] = '1' if dry_run else '0'
    os.environ['STATSCOUT_BUDGET_PER_RUN'] = str(budget_per_run)
    
    db = dbmod.connect()
    dbmod.migrate(db)
    
    log(f"Starting daily run (dry_run={dry_run}, budget={budget_per_run})")
    
    # 1. Budget pacing - use internal function
    # Simplified: just use the budget directly
    if dry_run:
        slate_budget = 0
        run_cap = 0
    else:
        # Get budget from meta or use default
        meta = dbmod.meta_get(db, 'budget_state')
        import json
        budget_state = json.loads(meta) if meta else {}
        
        from datetime import date
        today = date.today().isoformat()
        daily_spent = budget_state.get(today, 0)
        monthly_spent = sum(v for k, v in budget_state.items() if k.startswith(date.today().strftime('%Y-%m')))
        
        run_cap = min(260, 500 - monthly_spent)  # Cap at monthly pool
        slate_budget = max(0, run_cap - 15)  # Reserve some for live
        
    log(f"Budget: run_cap={run_cap}, slate={slate_budget}")
    
    if slate_budget <= 0:
        log("Budget exhausted, skipping odds fetch")
    
    # 2. Fetch pre-game odds
    if slate_budget > 0:
        # Core markets for all sports
        core_markets = ['h2h', 'spreads', 'totals']
        # Player prop markets by sport
        prop_markets = {
            'basketball_nba': ['player_points', 'player_rebounds', 'player_assists',
                              'player_points_rebounds', 'player_points_rebounds_assists',
                              'player_blocks', 'player_steals', 'player_threes_made'],
            'basketball_ncaab': ['player_points', 'player_rebounds', 'player_assists',
                                'player_points_rebounds', 'player_points_rebounds_assists',
                                'player_blocks', 'player_steals', 'player_threes_made'],
            'americanfootball_nfl': ['player_pass_attempts', 'player_rush_attempts',
                                    'player_receiving_yards', 'player_receptions'],
        }
        
        sports = ['basketball_nba', 'americanfootball_nfl', 'icehockey_nhl', 
                  'basketball_ncaab', 'americanfootball_ncaaf', 'baseball_mlb',
                  'soccer_epl', 'soccer_spain_la_liga', 'soccer_germany_bundesliga',
                  'soccer_italy_serie_a', 'soccer_france_ligue_one', 'soccer_usa_mls']
        
        bookmakers = ['pinnacle', 'circa', 'bookmaker', 'betonline', 'fanduel', 'draftkings']
        
        for sport in sports:
            try:
                sport_markets = core_markets + prop_markets.get(sport, [])
                # Check budget
                credits = len(sport_markets)
                if credits > slate_budget:
                    log(f"  {sport}: skipped (budget {slate_budget} < {credits})")
                    continue
                
                data = odds_api.events(db, sport, bookmakers, sport_markets, budget=slate_budget)
                if data:
                    log(f"  {sport}: fetched {len(data)} events")
                else:
                    log(f"  {sport}: no data (budget or no events)")
            except Exception as e:
                log(f"  {sport}: ERROR - {e}")
    
    # 3. Fetch free data sources
    log("Fetching free data sources...")
    from statscout.fetch import free_sources as fs
    
    try:
        mp = fs.moneypuck_team_xg(2026)
        log(f"  MoneyPuck team xG: {len(mp)} teams")
    except Exception as e:
        log(f"  MoneyPuck: {e}")
    
    try:
        sv = fs.savant_batter_expected(2026)
        log(f"  Savant batter: {len(sv)} players")
    except Exception as e:
        log(f"  Savant: {e}")
    
    try:
        nfl = fs.nfl_team_epa(2026)
        log(f"  NFL team EPA: {len(nfl)} teams")
    except Exception as e:
        log(f"  NFL EPA: {e}")
    
    try:
        nhl = fs.moneypuck_goalie_gsax(2026)
        log(f"  MoneyPuck goalie GSAx: {len(nhl)} goalies")
    except Exception as e:
        log(f"  NHL GSAx: {e}")
    
    # 4. Show ledger summary
    rows = db.execute("""
        SELECT result, COUNT(*) as n, SUM(units) as units 
        FROM picks 
        WHERE result IS NOT NULL 
        GROUP BY result
    """).fetchall()
    
    log("Recent results:")
    for r in rows:
        log(f"  {r['result']}: {r['n']} picks, {r['units']:.2f} units")
    
    # 5. CLV check
    clv = clv_mod.rolling_clv(db)
    if clv.get('clv_pct') is not None:
        log(f"Rolling CLV: {clv['clv_pct']:.1%} (n={clv['n']})")
    
    db.close()
    log("Daily run complete!")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Zero Odds API spend')
    args = parser.parse_args()
    
    asyncio.run(run_scheduled(dry_run=args.dry_run))