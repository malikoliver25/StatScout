#!/usr/bin/env python3
"""
Local Runner for statscout scheduled cycle
Run this locally instead of GitHub Actions when billing is blocked.
Usage:
  python run_local.py --mode scheduled
  python run_local.py --mode backtest --days 30
  python run_local.py --mode rollover
"""
import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone

# Ensure statscout is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def setup_env():
    """Set up environment variables for local run."""
    # Load from .env if exists
    env_file = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ.setdefault(k.strip(), v.strip())

async def run_scheduled():
    """Run the scheduled pick generation cycle."""
    import sys
    from statscout.agents.cli import main as agents_main
    
    # Set required env vars
    os.environ.setdefault('STATSCOUT_BUDGET_PER_RUN', '260')
    os.environ.setdefault('STATSCOUT_PACE_OVERRIDE', '0')
    os.environ.setdefault('STATSCOUT_DRY_RUN', '0')  # Set to '1' for zero-cost test
    
    # Set sys.argv for argparse
    sys.argv = ['statscout-agents', '--mode', 'scheduled']
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Starting scheduled cycle...")
    await agents_main()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scheduled cycle complete")

async def run_backtest(days=30):
    """Run backtest."""
    import sys
    from statscout.cli import main as cli_main
    
    sys.argv = ['statscout', 'backtest', '--days', str(days)]
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Running backtest ({days} days)...")
    await cli_main()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Backtest complete")

async def run_rollover():
    """Run season rollover."""
    from statscout.fetch import league_apis as la
    import datetime
    
    year = datetime.datetime.now(datetime.timezone.utc).year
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
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Running season rollover for {year}...")
    for name, fn in jobs:
        try:
            result = fn()
            print(f"  {name}: {len(result) if result else 0} rows OK")
        except Exception as e:
            print(f"  {name}: FAILED - {e}")
    print(f"[{datetime.now(timezone.utc).isoformat()}] Season rollover complete")

async def run_empirical_rho():
    """Run empirical market rho calculation."""
    from statscout.engine.calibrate import empirical_market_rho
    from statscout import db as dbmod
    
    db = dbmod.connect()
    dbmod.migrate(db)
    
    market_pairs = [
        ('spreads', 'totals'),
        ('h2h', 'spreads'),
        ('h2h', 'totals'),
        ('spreads', 'team_totals'),
        ('h2h', 'team_totals'),
        ('totals', 'team_totals'),
    ]
    
    sports = [
        'americanfootball_nfl',
        'americanfootball_ncaaf',
        'basketball_nba',
        'basketball_ncaab',
        'icehockey_nhl',
        'baseball_mlb',
    ]
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Running empirical market rho...")
    for sport in sports:
        for m1, m2 in market_pairs:
            try:
                result = empirical_market_rho(db, m1, m2, days_back=30, sport=sport)
                if result:
                    rho, n = result
                    print(f'  [{sport}] {m1} <-> {m2}: rho={rho:.4f}, n={n}')
                else:
                    print(f'  [{sport}] {m1} <-> {m2}: insufficient data')
            except Exception as e:
                print(f'  Error {sport} {m1}<->{m2}: {e}')
    
    db.close()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Empirical rho complete")

async def run_dry_run():
    """Run dry run (zero Odds API spend)."""
    os.environ['STATSCOUT_DRY_RUN'] = '1'
    os.environ['STATSCOUT_BUDGET_PER_RUN'] = '0'
    await run_scheduled()

def main():
    parser = argparse.ArgumentParser(description='Local statscout runner')
    parser.add_argument('--mode', choices=['scheduled', 'backtest', 'rollover', 'rho', 'dry-run'], 
                        default='scheduled', help='Run mode')
    parser.add_argument('--days', type=int, default=30, help='Days for backtest')
    args = parser.parse_args()
    
    setup_env()
    
    # Check for required secrets
    required = ['ODDS_API_KEY', 'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID']
    missing = [k for k in required if not os.environ.get(k)]
    if missing and args.mode != 'dry-run':
        print(f"WARNING: Missing env vars: {missing}")
        print("Set them in .env file or export before running")
    
    if args.mode == 'scheduled':
        asyncio.run(run_scheduled())
    elif args.mode == 'backtest':
        asyncio.run(run_backtest(args.days))
    elif args.mode == 'rollover':
        asyncio.run(run_rollover())
    elif args.mode == 'rho':
        asyncio.run(run_empirical_rho())
    elif args.mode == 'dry-run':
        asyncio.run(run_dry_run())

if __name__ == '__main__':
    main()