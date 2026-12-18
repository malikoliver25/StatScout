#!/usr/bin/env python3
"""
Weekly Empirical Market Rho Calculation
Run via GitHub Actions weekly-backtest job.
Updates meta["rho_move:*"] with fresh line-move correlations.
"""
import sys
import os

# Add statscout to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from statscout.engine.calibrate import empirical_market_rho
from statscout import db as dbmod


def main():
    """Run empirical market rho for all sports and market pairs."""
    db = dbmod.connect()
    dbmod.migrate(db)
    
    # Market pairs to measure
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
    
    for sport in sports:
        for m1, m2 in market_pairs:
            try:
                result = empirical_market_rho(db, m1, m2, days_back=30, sport=sport)
                if result:
                    rho, n = result
                    print(f'[{sport}] {m1} <-> {m2}: rho={rho:.4f}, n={n}')
                else:
                    print(f'[{sport}] {m1} <-> {m2}: insufficient data')
            except Exception as e:
                print(f'Error {sport} {m1}<->{m2}: {e}')
    
    db.close()


if __name__ == "__main__":
    main()