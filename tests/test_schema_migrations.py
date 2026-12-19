"""
Schema migration tests for StatScout.

Tests that database migrations work correctly:
- Fresh database gets all tables
- Existing database gets new columns
- Migration is idempotent
- Old data preserved
"""
import pytest
import tempfile
import os
import sqlite3
from statscout import db as dbmod


class TestSchemaMigrations:
    """Test database schema migrations."""
    
    def test_fresh_database_creates_all_tables(self, temp_db_path):
        """Fresh database should have all required tables."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        # Check all expected tables exist
        tables = db.execute("""
            SELECT name FROM sqlite_master WHERE type='table' ORDER BY name
        """).fetchall()
        table_names = {t["name"] for t in tables}
        
        required_tables = {
            "odds_snapshots", "credit_log", "picks", "prop_picks",
            "seen_news", "meta", "fetch_cache", "games",
            "nfl_player_weekly", "nfl_team_game_logs",
            "nba_player_game_logs", "nba_team_game_logs",
            "mlb_statcast", "mlb_team_game_logs", "mlb_park_factors",
            "soccer_player_match_logs", "soccer_team_match_logs",
            "player_tracking_profiles", "team_tracking_profiles",
            "game_tracking_data", "tracking_alerts",
            "void_rules", "alerts", "execution_orders",
            "data_quality_alerts", "social_signals",
            "backtest_results", "weather", "injuries",
            "live_feature_vectors"
        }
        
        for table in required_tables:
            assert table in table_names, f"Missing table: {table}"
        
        # signal_ablation_results and signal_correlations are created by agents, not in main schema
        # signal_correlations is a view
        views = db.execute("""
            SELECT name FROM sqlite_master WHERE type='view' AND name LIKE 'v_%'
        """).fetchall()
        view_names = {v["name"] for v in views}
        assert "v_signal_correlation" in view_names, "Missing v_signal_correlation view"
    
    def test_migration_is_idempotent(self, temp_db_path):
        """Running migrate twice should not fail or duplicate columns."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        # Count columns in picks table
        cols1 = db.execute("PRAGMA table_info(picks)").fetchall()
        col_names1 = {c["name"] for c in cols1}
        
        # Run migration again
        dbmod.migrate(db)
        
        cols2 = db.execute("PRAGMA table_info(picks)").fetchall()
        col_names2 = {c["name"] for c in cols2}
        
        # Should have same columns
        assert col_names1 == col_names2, "Columns changed on second migration"
    
    def test_picks_table_has_required_columns(self, temp_db_path):
        """Picks table should have all required columns."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        cols = db.execute("PRAGMA table_info(picks)").fetchall()
        col_names = {c["name"] for c in cols}
        
        required = {
            "id", "ts", "event_id", "event_label", "side_role",
            "market", "outcome", "book", "entry_price", "entry_point",
            "model_prob", "implied_prob", "edge", "ev_per_unit",
            "kelly_frac", "stake", "units", "pinnacle_close_price",
            "pinnacle_close_ts", "model_version", "sport",
            "clv_delta", "result", "result_graded_ts",
            "clv_excluded", "paper", "commence_time", "live",
            "win_prob", "fallback_no_edge", "espn_event_id",
            "category_scores"
        }
        
        for col in required:
            assert col in col_names, f"Missing column in picks: {col}"
    
    def test_prop_picks_table_has_required_columns(self, temp_db_path):
        """Prop picks table should have all required columns."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        cols = db.execute("PRAGMA table_info(prop_picks)").fetchall()
        col_names = {c["name"] for c in cols}
        
        required = {
            "id", "ts", "event_id", "sport", "side", "market",
            "price", "point", "confidence", "model_prob", "implied_prob",
            "edge", "ev_per_unit", "category_scores", "pinnacle_close_price",
            "pinnacle_close_ts", "clv_delta", "stake", "result",
            "result_graded_ts", "units", "clv_excluded", "min_at_pick", "paper"
        }
        
        for col in required:
            assert col in col_names, f"Missing column in prop_picks: {col}"
    
    def test_analytical_views_created(self, temp_db_path):
        """Analytical views should be created on connect."""
        db = dbmod.connect(temp_db_path)
        
        views = db.execute("""
            SELECT name FROM sqlite_master WHERE type='view' AND name LIKE 'v_%'
        """).fetchall()
        view_names = {v["name"] for v in views}
        
        required_views = {
            "v_picks_performance", "v_picks_performance_sport",
            "v_picks_performance_month", "v_props_performance", "v_clv_breakdown",
            "v_signal_hitrate", "v_signal_correlation"
        }
        
        for view in required_views:
            assert view in view_names, f"Missing view: {view}"
    
    def test_old_database_gets_new_columns(self, temp_db_path):
        """Old database (without new columns) should get them on migrate."""
        # Create old schema without some columns
        db = sqlite3.connect(temp_db_path)
        db.row_factory = sqlite3.Row
        db.execute("""
            CREATE TABLE picks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                event_id TEXT NOT NULL,
                market TEXT NOT NULL,
                outcome TEXT NOT NULL
            )
        """)
        db.commit()
        db.close()
        
        # Now run migrate
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        # Should have all new columns
        cols = db.execute("PRAGMA table_info(picks)").fetchall()
        col_names = {c["name"] for c in cols}
        
        new_cols = {"model_prob", "implied_prob", "edge", "clv_delta", "result", "paper"}
        for col in new_cols:
            assert col in col_names, f"Missing new column: {col}"
        
        # Note: edge column may not exist if it was added in a later migration
        # The test checks for columns that are guaranteed by the current migration
    
    def test_paper_column_default_zero(self, temp_db_path):
        """Paper column should default to 0."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        # Check default
        cols = db.execute("PRAGMA table_info(picks)").fetchall()
        paper_col = next(c for c in cols if c["name"] == "paper")
        assert paper_col["dflt_value"] == "0" or paper_col["dflt_value"] == 0
    
    def test_partial_indexes_exist(self, temp_db_path):
        """Indexes for picks table should exist."""
        db = dbmod.connect(temp_db_path)
        dbmod.migrate(db)
        
        indexes = db.execute("""
            SELECT name, sql FROM sqlite_master 
            WHERE type='index' AND tbl_name='picks'
        """).fetchall()
        
        index_names = {idx["name"] for idx in indexes}
        
        # Key indexes for picks table (check what actually exists)
        expected = {
            "idx_picks_result",
            "idx_picks_version",
            "idx_picks_dedup",
            "uq_picks_day_event_market_outcome",
        }
        
        for idx in expected:
            assert idx in index_names, f"Missing index: {idx}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
