#!/usr/bin/env python3
"""
Cron wrapper for local statscout runs
Add to crontab for automated execution:
  # Daily at 6 AM, 12 PM, 6 PM UTC
  0 6,12,18 * * * /path/to/statscout/run_cron.py --mode scheduled >> /path/to/statscout/logs/cron.log 2>&1
  # Weekly Monday 1 PM UTC (empirical rho + backtest)
  0 13 * * 1 /path/to/statscout/run_cron.py --mode weekly >> /path/to/statscout/logs/cron-weekly.log 2>&1
  # Monthly 1st 9 AM UTC (season rollover)
  0 9 1 * * /path/to/statscout/run_cron.py --mode rollover >> /path/to/statscout/logs/cron-monthly.log 2>&1
"""
import argparse
import asyncio
import os
import sys
import subprocess
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_env():
    """Load .env file."""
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

async def run_scheduled():
    import sys
    from statscout.agents.cli import main as agents_main
    
    os.environ.setdefault('STATSCOUT_BUDGET_PER_RUN', '260')
    os.environ.setdefault('STATSCOUT_PACE_OVERRIDE', '0')
    os.environ.setdefault('STATSCOUT_DRY_RUN', '0')
    
    sys.argv = ['statscout-agents', '--mode', 'scheduled']
    log("Starting scheduled cycle...")
    await agents_main()
    log("Scheduled cycle complete")

async def run_weekly():
    """Run weekly: backtest + empirical rho."""
    from statscout.cli import main as cli_main
    from statscout.engine.calibrate import empirical_market_rho
    from statscout import db as dbmod
    
    import sys
    sys.argv = ['statscout', 'backtest', '--days', '30']
    log("Running weekly backtest...")
    await cli_main()
    log("Backtest complete")
    
    log("Running empirical market rho...")
    db = dbmod.connect()
    dbmod.migrate(db)
    
    market_pairs = [
        ('spreads', 'totals'), ('h2h', 'spreads'), ('h2h', 'totals'),
        ('spreads', 'team_totals'), ('h2h', 'team_totals'), ('totals', 'team_totals'),
    ]
    sports = [
        'americanfootball_nfl', 'americanfootball_ncaaf', 'basketball_nba',
        'basketball_ncaab', 'icehockey_nhl', 'baseball_mlb',
    ]
    
    for sport in sports:
        for m1, m2 in market_pairs:
            try:
                result = empirical_market_rho(db, m1, m2, days_back=30, sport=sport)
                if result:
                    rho, n = result
                    log(f'  [{sport}] {m1} <-> {m2}: rho={rho:.4f}, n={n}')
                else:
                    log(f'  [{sport}] {m1} <-> {m2}: insufficient data')
            except Exception as e:
                log(f'  Error {sport} {m1}<->{m2}: {e}')
    
    db.close()
    log("Empirical rho complete")

async def run_rollover():
    """Run season rollover."""
    from statscout.fetch import league_apis as la
    import datetime as dt
    
    year = dt.datetime.now(dt.timezone.utc).year
    jobs = [
        ("torvik_defense", lambda: la.torvik_defense(year)),
        ("torvik_offense_tempo", lambda: la.torvik_offense_tempo(year)),
        ("torvik_player_advanced", lambda: la.torvik_player_advanced(year)),
        ("moneypuck_team_xg", lambda: la.moneypuck_team_xg(year)),
        ("moneypuck_goalie_gsax", lambda: la.moneypuck_goalie_gsax(year)),
        ("nba_def_rating", lambda: la.nba_defensive_rating("basketball_nba")),
        ("wnba_def_rating", lambda: la.nba_defensive_rating("basketball_wnba")),
        ("nfl_team_epa", lambda: la.nfl_team_epa(year)),
        ("savant_batter_expected", lambda: la.savant_batter_expected(year)),
        ("savant_pitcher_pct", lambda: la.savant_pitcher_pct(year)),
        ("nfl_player_receiving", lambda: la.nfl_player_receiving(year)),
        ("nfl_officials", lambda: la.nfl_officials(year)),
        ("xpts_regression", lambda: la.xpts_regression("soccer_epl")),
    ]
    
    log(f"Running season rollover for {year}...")
    for name, fn in jobs:
        try:
            result = fn()
            log(f"  {name}: {len(result) if result else 0} rows OK")
        except Exception as e:
            log(f"  {name}: FAILED - {e}")
    log("Season rollover complete")

def main():
    parser = argparse.ArgumentParser(description='Cron runner for statscout')
    parser.add_argument('--mode', choices=['scheduled', 'weekly', 'rollover', 'dry-run'], 
                        default='scheduled', help='Run mode')
    args = parser.parse_args()
    
    load_env()
    
    # Create logs directory
    os.makedirs('logs', exist_ok=True)
    
    if args.mode == 'scheduled':
        asyncio.run(run_scheduled())
    elif args.mode == 'weekly':
        asyncio.run(run_weekly())
    elif args.mode == 'rollover':
        asyncio.run(run_rollover())
    elif args.mode == 'dry-run':
        os.environ['STATSCOUT_DRY_RUN'] = '1'
        os.environ['STATSCOUT_BUDGET_PER_RUN'] = '0'
        asyncio.run(run_scheduled())

if __name__ == '__main__':
    main()