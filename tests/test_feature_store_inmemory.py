#!/usr/bin/env python3
"""
In-memory test of feature store computers against real SQLite tables.
This verifies the feature computers work end-to-end with the actual schema.
"""

import sys
import sqlite3
import asyncio
from datetime import datetime, timedelta

# Add project to path
sys.path.insert(0, '/Users/malikoliver/statscout')

from statscout import db as dbmod
from statscout.features.store import FeatureStore, TeamFeatureComputer, PlayerFeatureComputer, GameFeatureComputer, MarketFeatureComputer


def setup_test_db():
    """Create an in-memory SQLite database with test data."""
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    
    # Initialize schema
    dbmod.init_schema(conn)
    
    # Insert test data
    cursor = conn.cursor()
    now = datetime.utcnow()
    ts = now.timestamp()
    day = now.strftime("%Y-%m-%d")
    
    # Test event IDs (format: "TEAM1 vs TEAM2")
    test_events = [
        "LAL vs BOS",
        "GSW vs MIA", 
        "NYK vs PHI"
    ]
    
    # Insert odds snapshots
    books = ['pinnacle', 'draftkings', 'fanduel', 'betmgm', 'caesars']
    markets = ['moneyline', 'spread', 'total']
    
    for event_id in test_events:
        home_team, away_team = event_id.split(' vs ')
        for market in markets:
            for outcome in ['home', 'away'] if market == 'moneyline' else ['over', 'under']:
                for book in books:
                    # Vary prices slightly per book
                    base_price = -110 if market == 'spread' or market == 'total' else (-150 if outcome == 'home' else 130)
                    price = base_price + (hash(f"{event_id}{book}{market}{outcome}") % 20) - 10
                    point = 0.0
                    if market == 'spread':
                        point = -6.5 if outcome == 'home' else 6.5
                    elif market == 'total':
                        point = 220.5
                    
                    cursor.execute("""
                        INSERT INTO odds_snapshots 
                        (event_id, sport, book, market, outcome, price, point, last_update, commence_time, ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        event_id, 'NBA', book, market, outcome, price, point,
                        now.isoformat(),
                        (now + timedelta(hours=2)).isoformat(),
                        ts - (hash(f"{book}") % 3600)
                    ))
    
    # Insert graded picks for team performance
    for event_id in test_events:
        home_team, away_team = event_id.split(' vs ')
        # Home team wins 60% of the time
        for i in range(10):
            result = 'win' if (i < 6) else 'loss'
            cursor.execute("""
                INSERT INTO picks 
                (ts, event_id, event_label, side_role, market, outcome, book, entry_price, entry_point,
                 model_prob, implied_prob, edge, ev_per_unit, venues, confidence, kelly_frac, stake, units,
                 pinnacle_close_price, pinnacle_close_ts, model_version, category_scores, sport, clv_delta, result, result_graded_ts, clv_excluded, paper)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts - (i * 86400 * 7),  # weekly games
                event_id,
                event_id,
                'home' if i % 2 == 0 else 'away',
                'moneyline',
                'home' if i % 2 == 0 else 'away',
                'pinnacle',
                -150 if i % 2 == 0 else 130,
                0.0,
                0.62 if i % 2 == 0 else 0.45,
                0.60 if i % 2 == 0 else 0.43,
                0.02 if i % 2 == 0 else 0.02,
                0.02 if i % 2 == 0 else 0.02,
                '{}',
                'high',
                0.04,
                100.0,
                1.0,
                -155 if i % 2 == 0 else 135,
                ts - (i * 86400 * 7) + 3600,
                'v2_202611',
                '{}',
                'NBA',
                5.0,
                result,
                ts - (i * 86400 * 7) + 7200,
                0,
                0
            ))
    
    # Insert prop picks for player performance
    players = ['LeBron James', 'Stephen Curry', 'Jayson Tatum', 'Jimmy Butler']
    for player in players:
        for i in range(5):
            result = 'win' if i < 3 else 'loss'
            cursor.execute("""
                INSERT INTO prop_picks
                (ts, event_id, sport, side, market, price, point, confidence, model_prob,
                 implied_prob, edge, ev_per_unit, category_scores, pinnacle_close_price,
                 pinnacle_close_ts, clv_delta, stake, result, result_graded_ts, units, clv_excluded, min_at_pick, paper)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts - (i * 86400 * 7),
                'LAL vs BOS',
                'NBA',
                player,
                'points',
                -110,
                25.5,
                'high',
                0.58,
                0.52,
                0.06,
                0.03,
                '{}',
                -115,
                ts - (i * 86400 * 7) + 3600,
                3.0,
                50.0,
                result,
                ts - (i * 86400 * 7) + 7200,
                1.0,
                0,
                25.5,
                0
            ))
    
    # Insert weather data
    venues = ['LAL', 'BOS', 'GSW', 'MIA', 'NYK', 'PHI']
    for venue in venues:
        cursor.execute("""
            INSERT INTO weather
            (venue_id, venue_name, sport, temperature_f, wind_mph, wind_direction, humidity,
             precipitation_prob, condition, is_dome, forecast_time, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            venue, venue, 'NBA', 72.0, 5.0, 180, 50, 0.1, 'clear', 1,
            now.date().isoformat(), 'test', now.isoformat()
        ))
    
    # Insert injuries
    for player in players[:2]:
        cursor.execute("""
            INSERT INTO injuries
            (player_name, team, sport, status, injury_type, body_part, expected_return, source, confidence, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            player, 'LAL', 'NBA', 'questionable', 'ankle', 'ankle', '2026-12-15', 'test', 0.8, now.date().isoformat()
        ))
    
    for player in players[2:]:
        cursor.execute("""
            INSERT INTO injuries
            (player_name, team, sport, status, injury_type, body_part, expected_return, source, confidence, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            player, 'BOS', 'NBA', 'healthy', '', '', '', 'test', 0.0, now.date().isoformat()
        ))
    
    conn.commit()
    return conn


async def test_team_features(conn):
    """Test TeamFeatureComputer."""
    print("\n=== Testing TeamFeatureComputer ===")
    
    from statscout.features.store import FeatureCache
    
    cache = FeatureCache(conn, enable_l2=False)
    computer = TeamFeatureComputer(conn, cache)
    
    team_ids = ['LAL', 'BOS', 'GSW', 'MIA']
    as_of = datetime.utcnow()
    feature_names = ['win_rate', 'games_played', 'avg_edge', 'avg_clv_delta', 
                     'avg_model_prob', 'avg_implied_prob', 'avg_price', 'book_count',
                     'last_update_hours_ago']
    
    results = await computer.compute(team_ids, as_of, feature_names)
    
    for team_id, features in results.items():
        print(f"  {team_id}: {features}")
    
    assert len(results) == 4
    for team_id in team_ids:
        assert team_id in results
        for fname in feature_names:
            assert fname in results[team_id]
    print("  ✓ TeamFeatureComputer works")


async def test_player_features(conn):
    """Test PlayerFeatureComputer."""
    print("\n=== Testing PlayerFeatureComputer ===")
    
    from statscout.features.store import FeatureCache
    
    cache = FeatureCache(conn, enable_l2=False)
    computer = PlayerFeatureComputer(conn, cache)
    
    player_ids = ['LeBron James', 'Stephen Curry', 'Jayson Tatum', 'Jimmy Butler']
    as_of = datetime.utcnow()
    feature_names = ['injury_status', 'injury_confidence', 'avg_edge', 'avg_model_prob', 
                     'win_rate', 'games_played']
    
    results = await computer.compute(player_ids, as_of, feature_names)
    
    for pid, features in results.items():
        print(f"  {pid}: {features}")
    
    assert len(results) == 4
    for pid in player_ids:
        assert pid in results
        for fname in feature_names:
            assert fname in results[pid]
    print("  ✓ PlayerFeatureComputer works")


async def test_game_features(conn):
    """Test GameFeatureComputer."""
    print("\n=== Testing GameFeatureComputer ===")
    
    from statscout.features.store import FeatureCache
    
    cache = FeatureCache(conn, enable_l2=False)
    computer = GameFeatureComputer(conn, cache)
    
    game_ids = ['LAL vs BOS', 'GSW vs MIA', 'NYK vs PHI']
    as_of = datetime.utcnow()
    feature_names = ['home_price', 'away_price', 'home_point', 'away_point', 
                     'book_count', 'line_spread', 'wind_adjustment', 'indoor',
                     'precipitation', 'temperature', 'injury_count', 'key_injury',
                     'commence_time_hours']
    
    results = await computer.compute(game_ids, as_of, feature_names)
    
    for gid, features in results.items():
        print(f"  {gid}: {features}")
    
    assert len(results) == 3
    for gid in game_ids:
        assert gid in results
        for fname in feature_names:
            assert fname in results[gid]
    print("  ✓ GameFeatureComputer works")


async def test_market_features(conn):
    """Test MarketFeatureComputer."""
    print("\n=== Testing MarketFeatureComputer ===")
    
    from statscout.features.store import FeatureCache
    
    cache = FeatureCache(conn, enable_l2=False)
    computer = MarketFeatureComputer(conn, cache)
    
    market_ids = ['LAL vs BOS|moneyline|home', 'LAL vs BOS|moneyline|away', 
                  'GSW vs MIA|spread|home', 'GSW vs MIA|total|over']
    as_of = datetime.utcnow()
    feature_names = ['avg_price', 'price_spread', 'book_count', 'latest_price', 
                     'latest_point', 'hours_since_update', 'line_movement']
    
    results = await computer.compute(market_ids, as_of, feature_names)
    
    for mid, features in results.items():
        print(f"  {mid}: {features}")
    
    assert len(results) == 4
    for mid in market_ids:
        assert mid in results
        for fname in feature_names:
            assert fname in results[mid]
    print("  ✓ MarketFeatureComputer works")


async def test_feature_store_integration(conn):
    """Test full FeatureStore integration with caching."""
    print("\n=== Testing FeatureStore Integration ===")
    
    store = FeatureStore(conn, {'enable_l2': False})
    
    # Test team features
    team_ids = ['LAL', 'BOS']
    as_of = datetime.utcnow()
    feature_names = ['win_rate', 'avg_edge', 'avg_price']
    
    # First call (cache miss)
    results1 = await store.get_features('team', team_ids, feature_names, as_of, use_cache=True)
    print(f"  First call (cache miss): {list(results1.keys())}")
    
    # Second call (cache hit)
    results2 = await store.get_features('team', team_ids, feature_names, as_of, use_cache=True)
    print(f"  Second call (cache hit): {list(results2.keys())}")
    
    # Results should match
    for team_id in team_ids:
        for fname in feature_names:
            assert results1[team_id][fname] == results2[team_id][fname]
    
    # Test game features
    game_ids = ['LAL vs BOS']
    game_features = ['home_price', 'away_price', 'book_count', 'wind_adjustment']
    results3 = await store.get_features('game', game_ids, game_features, as_of, use_cache=True)
    print(f"  Game features: {results3}")
    
    # Test player features
    player_ids = ['LeBron James']
    player_features = ['injury_status', 'avg_edge', 'win_rate']
    results4 = await store.get_features('player', player_ids, player_features, as_of, use_cache=True)
    print(f"  Player features: {results4}")
    
    # Test market features
    market_ids = ['LAL vs BOS|moneyline|home']
    market_features = ['avg_price', 'price_spread', 'book_count']
    results5 = await store.get_features('market', market_ids, market_features, as_of, use_cache=True)
    print(f"  Market features: {results5}")
    
    print("  ✓ FeatureStore integration works")


async def main():
    print("Setting up in-memory test database...")
    conn = setup_test_db()
    print("Database initialized with test data")
    
    try:
        await test_team_features(conn)
        await test_player_features(conn)
        await test_game_features(conn)
        await test_market_features(conn)
        await test_feature_store_integration(conn)
        
        print("\n" + "="*50)
        print("ALL TESTS PASSED ✓")
        print("="*50)
        return 0
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        conn.close()


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))