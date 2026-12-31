"""SQLite schema + queries. One file: statscout.db."""
import os
import sqlite3
import threading
import time
import datetime
import json
from typing import Dict

_CACHE_WRITE_LOCK = threading.Lock()  # serialize concurrent cache_get/cache_set from thread pools

SCHEMA = """
CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    book TEXT NOT NULL,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
    price REAL,
    point REAL,
    last_update TEXT,
    commence_time TEXT,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS credit_log (
    ts REAL NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    credits REAL NOT NULL,
    day TEXT
);
CREATE TABLE IF NOT EXISTS picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    event_label TEXT,
    side_role TEXT,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
    book TEXT NOT NULL,
    entry_price REAL,
    entry_point REAL,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    ev_per_unit REAL,
    venues TEXT,
    confidence TEXT,
    kelly_frac REAL,
    stake REAL DEFAULT 0,
    units REAL DEFAULT 0,
    pinnacle_close_price REAL,
    pinnacle_close_ts REAL,
    model_version TEXT,
    category_scores TEXT,
    sport TEXT,
    clv_delta REAL,
    result TEXT,
    result_graded_ts REAL,
    clv_excluded INTEGER DEFAULT 0,
    paper INTEGER DEFAULT 0,
    commence_time TEXT,
    live INTEGER DEFAULT 0,
    win_prob REAL,
    fallback_no_edge REAL,
    espn_event_id TEXT
);  -- picks paper=1 = kill-list shadow row: graded for evidence but excluded from calibration/CLV/bankroll queries
CREATE TABLE IF NOT EXISTS prop_picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    side TEXT NOT NULL,
    market TEXT NOT NULL,
    price REAL,
    point REAL,
    confidence TEXT,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    ev_per_unit REAL,
    category_scores TEXT,
    pinnacle_close_price REAL,
    pinnacle_close_ts REAL,
    clv_delta REAL,
    stake REAL DEFAULT 0,
    result TEXT,
    result_graded_ts REAL,
    units REAL DEFAULT 0,
    clv_excluded INTEGER DEFAULT 0,
    min_at_pick REAL,
    paper INTEGER DEFAULT 0,
    live INTEGER DEFAULT 0
);  -- prop_picks paper=1 = kill-list shadow row (props_off_sports); graded, excluded from prop ledger queries
CREATE TABLE IF NOT EXISTS spreads_teaser (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    legs TEXT NOT NULL,
    teaser_points REAL DEFAULT 0,
    joint_prob REAL DEFAULT 0.5,
    price REAL DEFAULT 0,
    stake REAL DEFAULT 0,
    units REAL DEFAULT 0,
    result TEXT,
    result_graded_ts REAL,
    paper INTEGER DEFAULT 0
);  -- correlated same-game / cross-game teasers built from gated picks + props
CREATE TABLE IF NOT EXISTS seen_news (
    h TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    league TEXT,
    headline TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS fetch_cache (
    k TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    payload TEXT NOT NULL
);
-- Games table (for schedule and injury agents)
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    venue TEXT,
    home_score INTEGER,
    away_score INTEGER,
    is_final INTEGER DEFAULT 0,
    ts REAL NOT NULL,
    UNIQUE(event_id, sport)
);
-- Raw data tables (for feature computation agent)
CREATE TABLE IF NOT EXISTS nfl_player_weekly (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id TEXT NOT NULL,
    name TEXT NOT NULL,
    team TEXT NOT NULL,
    season INTEGER NOT NULL,
    week INTEGER NOT NULL,
    air_yards REAL,
    targets INTEGER,
    rz_targets INTEGER,
    epa REAL,
    pressures_allowed INTEGER,
    pass_blocks INTEGER,
    snap_rate_slot REAL,
    snap_rate_outside REAL,
    snap_rate_inline REAL,
    separation REAL,
    yac REAL,
    max_speed REAL,
    total_snaps INTEGER,
    receptions INTEGER,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nfl_player_weekly_player ON nfl_player_weekly(player_id);
CREATE INDEX IF NOT EXISTS idx_nfl_player_weekly_season_week ON nfl_player_weekly(season, week);

CREATE TABLE IF NOT EXISTS nfl_team_game_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    week INTEGER NOT NULL,
    game_date TEXT NOT NULL,
    rpo_pct REAL,
    play_action_pct REAL,
    motion_pct REAL,
    shotgun_pct REAL,
    under_center_pct REAL,
    pass_plays INTEGER,
    rush_plays INTEGER,
    rz_pass_pct REAL,
    rz_rush_pct REAL,
    rz_play_action_pct REAL,
    first_down_pass_pct REAL,
    second_down_pass_pct REAL,
    third_down_pass_pct REAL,
    pass_rate REAL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nfl_team_game_logs_team ON nfl_team_game_logs(team_id);
CREATE INDEX IF NOT EXISTS idx_nfl_team_game_logs_season_week ON nfl_team_game_logs(season, week);

CREATE TABLE IF NOT EXISTS nba_player_game_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    game_date TEXT NOT NULL,
    gravity_score REAL,
    spacing_score REAL,
    contested_shots INTEGER,
    total_shots INTEGER,
    pnr_ball_handler_freq REAL,
    pnr_roll_man_freq REAL,
    isolation_freq REAL,
    catch_shoot_freq REAL,
    handoff_freq REAL,
    post_up_freq REAL,
    off_screen_freq REAL,
    rim_contests INTEGER,
    rim_attempts_against INTEGER,
    pnr_defense_rating REAL,
    distance_covered REAL,
    avg_speed REAL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nba_player_game_logs_player ON nba_player_game_logs(player_id);
CREATE INDEX IF NOT EXISTS idx_nba_player_game_logs_season ON nba_player_game_logs(season);

CREATE TABLE IF NOT EXISTS nba_team_game_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    game_date TEXT NOT NULL,
    pnr_freq REAL,
    isolation_freq REAL,
    catch_shoot_freq REAL,
    handoff_freq REAL,
    post_up_freq REAL,
    off_screen_freq REAL,
    transition_freq REAL,
    defensive_versatility REAL,
    rim_protection_team REAL,
    perimeter_defense REAL,
    pnr_defense_team REAL,
    pace REAL,
    spacing REAL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nba_team_game_logs_team ON nba_team_game_logs(team_id);
CREATE INDEX IF NOT EXISTS idx_nba_team_game_logs_season ON nba_team_game_logs(season);

CREATE TABLE IF NOT EXISTS mlb_statcast (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batter_id TEXT,
    pitcher_id TEXT,
    batter_team TEXT,
    pitcher_team TEXT,
    game_date TEXT NOT NULL,
    est_ba REAL,
    est_slg REAL,
    launch_speed REAL,
    launch_angle REAL,
    is_hard_hit INTEGER,
    is_barrel INTEGER,
    spin_rate REAL,
    horizontal_break REAL,
    vertical_break REAL,
    pitcher_hand TEXT,
    batter_hand TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mlb_statcast_batter ON mlb_statcast(batter_id);
CREATE INDEX IF NOT EXISTS idx_mlb_statcast_pitcher ON mlb_statcast(pitcher_id);
CREATE INDEX IF NOT EXISTS idx_mlb_statcast_game_date ON mlb_statcast(game_date);

CREATE TABLE IF NOT EXISTS mlb_team_game_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT NOT NULL,
    season INTEGER NOT NULL,
    game_date TEXT NOT NULL,
    opponent_starter_hand TEXT,
    runs_scored INTEGER,
    runs_allowed INTEGER,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mlb_team_game_logs_team ON mlb_team_game_logs(team_id);
CREATE INDEX IF NOT EXISTS idx_mlb_team_game_logs_season ON mlb_team_game_logs(season);

CREATE TABLE IF NOT EXISTS mlb_park_factors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team TEXT NOT NULL,
    season INTEGER NOT NULL,
    park_factor REAL NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mlb_park_factors_team ON mlb_park_factors(team);

CREATE TABLE IF NOT EXISTS soccer_player_match_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id TEXT NOT NULL,
    match_date TEXT NOT NULL,
    xg REAL,
    xa REAL,
    minutes INTEGER,
    progressive_passes INTEGER,
    progressive_carries INTEGER,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_soccer_player_match_logs_player ON soccer_player_match_logs(player_id);
CREATE INDEX IF NOT EXISTS idx_soccer_player_match_logs_match ON soccer_player_match_logs(match_date);

CREATE TABLE IF NOT EXISTS soccer_team_match_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id TEXT NOT NULL,
    match_date TEXT NOT NULL,
    passes_allowed INTEGER,
    defensive_actions INTEGER,
    high_presses INTEGER,
    high_press_success INTEGER,
    set_piece_xg REAL,
    buildup_xg REAL,
    xg_for REAL,
    xg_against REAL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_soccer_team_match_logs_team ON soccer_team_match_logs(team_id);
CREATE INDEX IF NOT EXISTS idx_soccer_team_match_logs_match ON soccer_team_match_logs(match_date);

-- Games table (for schedule and injury agents)
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    venue TEXT,
    home_score INTEGER,
    away_score INTEGER,
    is_final INTEGER DEFAULT 0,
    ts REAL NOT NULL,
    UNIQUE(event_id, sport)
);
-- Player tracking tables (for player_tracking agent and feature store)
CREATE TABLE IF NOT EXISTS player_tracking_profiles (
    player_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sport TEXT NOT NULL,
    team TEXT NOT NULL,
    position TEXT NOT NULL,
    jersey_number INTEGER DEFAULT 0,
    metrics_json TEXT NOT NULL,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS team_tracking_profiles (
    team_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sport TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS game_tracking_data (
    id TEXT PRIMARY KEY,
    game_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    date TIMESTAMP NOT NULL,
    metrics_json TEXT NOT NULL,
    vs_season_avg_json TEXT,
    vs_opponent_avg_json TEXT
);
CREATE TABLE IF NOT EXISTS tracking_alerts (
    id TEXT PRIMARY KEY,
    player_id TEXT NOT NULL,
    player_name TEXT NOT NULL,
    sport TEXT NOT NULL,
    metric TEXT NOT NULL,
    change_pct REAL NOT NULL,
    direction TEXT NOT NULL,
    current_value REAL NOT NULL,
    baseline_value REAL NOT NULL,
    game_id TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    acknowledged BOOLEAN DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_snap_event_ts ON odds_snapshots(event_id, ts);
CREATE INDEX IF NOT EXISTS idx_snap_sport_ts ON odds_snapshots(sport, ts);
CREATE INDEX IF NOT EXISTS idx_snap_ev_mkt_out ON odds_snapshots(event_id, market, outcome, ts);
CREATE INDEX IF NOT EXISTS idx_snap_dedupe ON odds_snapshots(event_id, book, market, outcome, price, point, ts);
CREATE INDEX IF NOT EXISTS idx_picks_result ON picks(result);
CREATE INDEX IF NOT EXISTS idx_picks_version ON picks(model_version);
CREATE INDEX IF NOT EXISTS idx_picks_dedup ON picks(event_id, market, outcome, ts);
-- unique constraint per day per event/market/outcome (ts rounded to day start)
CREATE UNIQUE INDEX IF NOT EXISTS uq_picks_day_event_market_outcome ON picks(
    date(ts, 'unixepoch'), event_id, market, outcome
) WHERE paper = 0;
CREATE INDEX IF NOT EXISTS idx_credit_ts ON credit_log(ts);
CREATE INDEX IF NOT EXISTS idx_credit_day ON credit_log(day);
-- Player tracking indexes
CREATE INDEX IF NOT EXISTS idx_player_tracking_sport ON player_tracking_profiles(sport);
CREATE INDEX IF NOT EXISTS idx_player_tracking_team ON player_tracking_profiles(team);
CREATE INDEX IF NOT EXISTS idx_player_tracking_position ON player_tracking_profiles(position);
CREATE INDEX IF NOT EXISTS idx_game_tracking_game_id ON game_tracking_data(game_id);
CREATE INDEX IF NOT EXISTS idx_game_tracking_player_id ON game_tracking_data(player_id);
CREATE INDEX IF NOT EXISTS idx_game_tracking_date ON game_tracking_data(date);
CREATE INDEX IF NOT EXISTS idx_tracking_alerts_player ON tracking_alerts(player_id);
CREATE INDEX IF NOT EXISTS idx_tracking_alerts_game ON tracking_alerts(game_id);
CREATE INDEX IF NOT EXISTS idx_tracking_alerts_metric ON tracking_alerts(metric);
-- Void rules table for sport/book-specific void/grading rules
CREATE TABLE IF NOT EXISTS void_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    book TEXT NOT NULL,
    void_condition TEXT NOT NULL,  -- e.g., 'no_play', 'no_snap', 'did_not_start', 'delayed_48h', 'suspended_36h'
    void_type TEXT NOT NULL,  -- 'void', 'push', 'stand'
    reschedule_window_hours INTEGER,  -- hours within which rescheduled game stands
    notes TEXT,
    active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_void_rules ON void_rules(sport, market, book, void_condition) WHERE active = 1;
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    event_id TEXT NOT NULL,
    event_label TEXT,
    alert_type TEXT NOT NULL,
    side TEXT NOT NULL,
    point REAL,
    price REAL,
    prev_price REAL,
    prev_point REAL,
    move_bps REAL,
    sportsbook TEXT,
    sent INTEGER DEFAULT 0,
    ts_sent REAL
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
CREATE INDEX IF NOT EXISTS idx_alerts_unsent ON alerts(sent, ts);
CREATE INDEX IF NOT EXISTS idx_alerts_event ON alerts(event_id, market, side, ts);

-- New tables for advanced features
CREATE TABLE IF NOT EXISTS execution_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    market TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL,
    point REAL,
    stake REAL,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    status TEXT NOT NULL,
    book TEXT,
    book_order_id TEXT,
    error TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_execution_orders_event ON execution_orders(event_id);
CREATE INDEX IF NOT EXISTS idx_execution_orders_status ON execution_orders(status);

CREATE TABLE IF NOT EXISTS data_quality_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    source TEXT NOT NULL,
    details TEXT,
    timestamp TEXT NOT NULL,
    acknowledged INTEGER DEFAULT 0,
    resolved INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_dq_alerts_type ON data_quality_alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_dq_alerts_resolved ON data_quality_alerts(resolved);

CREATE TABLE IF NOT EXISTS social_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    content TEXT,
    author TEXT,
    author_followers INTEGER,
    posted_at TEXT,
    entities TEXT,
    sentiment REAL,
    volume INTEGER,
    sport TEXT,
    entities_mentioned TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_social_signals_sport ON social_signals(sport);
CREATE INDEX IF NOT EXISTS idx_social_signals_platform ON social_signals(platform);

CREATE TABLE IF NOT EXISTS backtest_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    start_date TEXT,
    end_date TEXT,
    total_picks INTEGER,
    wins INTEGER,
    losses INTEGER,
    pushes INTEGER,
    win_rate REAL,
    roi REAL,
    sharpe REAL,
    max_drawdown REAL,
    calmar REAL,
    brier REAL,
    log_loss REAL,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_backtest_run ON backtest_results(run_id);

-- Weather table for alternative data
CREATE TABLE IF NOT EXISTS weather (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    venue_id TEXT NOT NULL,
    venue_name TEXT NOT NULL,
    sport TEXT NOT NULL,
    temperature_f REAL,
    wind_mph REAL,
    wind_direction INTEGER,
    humidity REAL,
    precipitation_prob REAL,
    condition TEXT,
    is_dome INTEGER DEFAULT 0,
    forecast_time TEXT NOT NULL,
    source TEXT,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_weather_venue ON weather(venue_id, forecast_time);
CREATE INDEX IF NOT EXISTS idx_weather_sport ON weather(sport);

-- Injuries table for alternative data
CREATE TABLE IF NOT EXISTS injuries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_name TEXT NOT NULL,
    team TEXT NOT NULL,
    sport TEXT NOT NULL,
    status TEXT NOT NULL,
    injury_type TEXT,
    body_part TEXT,
    expected_return TEXT,
    source TEXT,
    confidence REAL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_injuries_player ON injuries(player_name, team);
CREATE INDEX IF NOT EXISTS idx_injuries_sport ON injuries(sport);

-- Research adjustments table for persisting model adjustments across runs
CREATE TABLE IF NOT EXISTS research_adjustments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    adjustment_json TEXT NOT NULL,
    source TEXT,
    active INTEGER DEFAULT 1,
    created_at TEXT,
    promoted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_research_adj_sport_market ON research_adjustments(sport, market);
CREATE INDEX IF NOT EXISTS idx_research_adj_active ON research_adjustments(active);

-- Live microstructure alerts (VPIN, adverse selection, order flow)
CREATE TABLE IF NOT EXISTS microstructure_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    alert_type TEXT NOT NULL,  -- vpin_spike, adverse_selection, order_flow_imbalance
    value REAL NOT NULL,
    threshold REAL NOT NULL,
    confidence REAL,
    ts REAL NOT NULL,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_microstructure_event ON microstructure_alerts(event_id);
CREATE INDEX IF NOT EXISTS idx_microstructure_ts ON microstructure_alerts(ts);

-- News articles from beat reporters / RSS
CREATE TABLE IF NOT EXISTS news_articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT,
    sport TEXT,
    headline TEXT NOT NULL,
    summary TEXT,
    url TEXT,
    source TEXT NOT NULL,
    published_at TEXT NOT NULL,
    sentiment TEXT,  -- bullish, bearish, neutral
    sentiment_score REAL,
    relevance_score REAL,
    entities TEXT,  -- JSON: players, teams, injuries
    teams TEXT,  -- JSON array of team names
    players TEXT,  -- JSON array of player names
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_event ON news_articles(event_id);
CREATE INDEX IF NOT EXISTS idx_news_ts ON news_articles(ts);
CREATE INDEX IF NOT EXISTS idx_news_sport ON news_articles(sport);

-- Line move attributions (steam vs public)
CREATE TABLE IF NOT EXISTS line_move_attributions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    move_bps REAL NOT NULL,
    attribution TEXT NOT NULL,  -- sharp, public, noise
    attribution_confidence REAL,
    timestamp REAL NOT NULL,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS idx_line_move_event ON line_move_attributions(event_id);
CREATE INDEX IF NOT EXISTS idx_line_move_ts ON line_move_attributions(timestamp);

-- Live feature vectors (pre-computed for scheduled pipeline)
CREATE TABLE IF NOT EXISTS live_feature_vectors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    feature_json TEXT NOT NULL,  -- JSON: {vpin: {...}, steam: {...}, news: {...}, micro: {...}}
    computed_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    UNIQUE(event_id, sport)
);
CREATE INDEX IF NOT EXISTS idx_lfv_event ON live_feature_vectors(event_id);
CREATE INDEX IF NOT EXISTS idx_lfv_expires ON live_feature_vectors(expires_at);
"""


def connect(db_path="statscout.db"):
    """Open a connection with sensible defaults."""
    db = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA synchronous = NORMAL")
    init_schema(db)
    create_analytical_views(db)
    return db


def init_schema(db):
    """Create all tables if they don't exist. Safe to call on every connect."""
    # FIRST: add missing columns to existing tables BEFORE running SCHEMA
    # (SCHEMA contains partial index WHERE paper=0 which fails if column doesn't exist yet)
    # Check if columns exist before adding to avoid errors on very old schemas
    def _col_exists(table: str, col: str) -> bool:
        try:
            db.execute(f"SELECT {col} FROM {table} LIMIT 1")
            return True
        except sqlite3.OperationalError:
            return False
    
    migrations = [
        ("picks", "paper", "INTEGER DEFAULT 0"),
        ("picks", "live", "INTEGER DEFAULT 0"),
        ("picks", "win_prob", "REAL"),
        ("picks", "fallback_no_edge", "REAL"),
        ("picks", "espn_event_id", "TEXT"),
        ("picks", "model_price", "REAL"),
        ("picks", "result_graded_ts", "REAL"),
        ("picks", "clv_excluded", "INTEGER DEFAULT 0"),
        ("prop_picks", "model_price", "REAL"),
        ("picks", "model_version", "TEXT"),
        ("picks", "category_scores", "TEXT"),
        ("picks", "sport", "TEXT"),
        ("picks", "clv_delta", "REAL"),
        ("picks", "result", "TEXT"),
        ("picks", "model_prob", "REAL"),
        ("picks", "implied_prob", "REAL"),
        ("picks", "edge", "REAL"),
        ("picks", "ev_per_unit", "REAL"),
        ("picks", "venues", "TEXT"),
        ("picks", "confidence", "TEXT"),
        ("picks", "kelly_frac", "REAL"),
        ("picks", "stake", "REAL DEFAULT 0"),
        ("picks", "units", "REAL DEFAULT 0"),
        ("picks", "pinnacle_close_price", "REAL"),
        ("picks", "pinnacle_close_ts", "REAL"),
        ("picks", "side_role", "TEXT"),
        ("picks", "entry_price", "REAL"),
        ("picks", "entry_point", "REAL"),
        ("picks", "commence_time", "TEXT"),
        ("picks", "live", "INTEGER DEFAULT 0"),
        ("picks", "win_prob", "REAL"),
        ("picks", "fallback_no_edge", "REAL"),
        ("picks", "espn_event_id", "TEXT"),
        ("prop_picks", "paper", "INTEGER DEFAULT 0"),
        ("prop_picks", "min_at_pick", "REAL"),
        ("prop_picks", "clv_excluded", "INTEGER DEFAULT 0"),
        ("prop_picks", "stake", "REAL DEFAULT 0"),
        ("prop_picks", "result", "TEXT"),
        ("prop_picks", "espn_event_id", "TEXT"),
        ("prop_picks", "player", "TEXT"),
        ("odds_snapshots", "commence_time", "TEXT"),
        ("odds_snapshots", "market", "TEXT"),
        ("odds_snapshots", "outcome", "TEXT"),
        ("odds_snapshots", "price", "REAL"),
        ("odds_snapshots", "point", "REAL"),
        ("odds_snapshots", "last_update", "TEXT"),
    ]
    
    for table, col, col_type in migrations:
        if not _col_exists(table, col):
            try:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
            except sqlite3.OperationalError:
                pass
    
    # Normalize any legacy schema string (some versions accidentally appended indexes).
    db.executescript(SCHEMA.replace("CREATE INDEX IF NOT EXISTS idx_credit_day ON credit_log(day);", ""))
    # Ensure new columns exist (idempotent).
    # (Columns already added above; this block kept for any future columns)
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN commence_time TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN market TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN outcome TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN price REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN point REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN last_update TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN commence_time TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN model_version TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN category_scores TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN sport TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN clv_delta REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN result TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN result_graded_ts REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN clv_excluded INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE picks ADD COLUMN paper INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN paper INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN min_at_pick REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN clv_excluded INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN stake REAL DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN result TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN result_graded_ts REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN units REAL DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN clv_excluded INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN min_at_pick REAL")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN espn_event_id TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE prop_picks ADD COLUMN player TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE credit_log ADD COLUMN day TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE meta ADD COLUMN value TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE credit_log ADD COLUMN day TEXT")
    except sqlite3.OperationalError:
        pass
    # Research adjustments table is in SCHEMA, so it gets created by executescript above.


def migrate(db):
    """Run one-time migrations that need to be idempotent and ordered."""
    # Backfill paper columns with 0 where NULL (legacy rows).
    for t in ("picks", "prop_picks"):
        db.execute(f"UPDATE {t} SET paper=0 WHERE paper IS NULL")
    # Add missing columns that weren't in original schema.
    # (idempotent guards above already handle most, but explicit migration ensures order)
    # If you add a new table with a `paper` column, add it to the list above.
    ensure_game_results_table(db)
    ensure_glicko2_table(db)
    ensure_picks_schema(db)
    ensure_game_results_schema(db)
    ensure_cache_table(db)
    pass
    
    # Phase 1: Agent pipeline shadow tables
    db.executescript("""
        CREATE TABLE IF NOT EXISTS agent_picks_shadow (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            event_id TEXT NOT NULL,
            sport TEXT NOT NULL,
            market TEXT NOT NULL,
            side TEXT NOT NULL,
            line REAL,
            price INTEGER,
            edge REAL,
            model_prob REAL,
            confidence REAL,
            bet_type TEXT,
            kelly_units REAL,
            units REAL,
            source TEXT,
            metadata TEXT,
            ts REAL NOT NULL
        );
        
        CREATE INDEX IF NOT EXISTS idx_agent_picks_shadow_run ON agent_picks_shadow(run_id);
        CREATE INDEX IF NOT EXISTS idx_agent_picks_shadow_event ON agent_picks_shadow(event_id, market, side);
        
        CREATE TABLE IF NOT EXISTS pipeline_comparison (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            ts REAL NOT NULL,
            picks_agent INTEGER,
            picks_prod INTEGER,
            picks_match INTEGER,
            picks_overlap_pct REAL,
            props_agent INTEGER,
            props_prod INTEGER,
            props_match INTEGER,
            props_overlap_pct REAL,
            parlays_agent INTEGER,
            parlays_prod INTEGER,
            parlays_match INTEGER,
            parlays_overlap_pct REAL
        );
        
        CREATE INDEX IF NOT EXISTS idx_pipeline_comparison_run ON pipeline_comparison(run_id);
    """)
    db.commit()
    
    # News sources table for NewsSentimentAgent
    db.executescript("""
        CREATE TABLE IF NOT EXISTS news_sources (
            source_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            team TEXT,
            sport TEXT,
            twitter_handle TEXT,
            rss_url TEXT,
            bluesky_handle TEXT,
            bluesky_app_password TEXT,
            reliability_score REAL DEFAULT 0.7,
            latency_ms INTEGER DEFAULT 0,
            enabled INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS idx_news_sources_team ON news_sources(team);
        CREATE INDEX IF NOT EXISTS idx_news_sources_type ON news_sources(source_type);
    """)
    
    # Migration: add bluesky columns if they don't exist
    try:
        db.execute("ALTER TABLE news_sources ADD COLUMN bluesky_handle TEXT")
    except Exception:
        pass
    try:
        db.execute("ALTER TABLE news_sources ADD COLUMN bluesky_app_password TEXT")
    except Exception:
        pass
    db.commit()
    
    # Seed default news sources
    default_sources = [
        # National outlets - RSS (free)
        ("espn_nfl", "ESPN NFL", "national_outlet", "", "americanfootball_nfl", "@ESPNNFL", "https://www.espn.com/nfl/rss", "", "", 0.8, 500, 1),
        ("espn_nba", "ESPN NBA", "national_outlet", "", "basketball_nba", "@ESPNNBA", "https://www.espn.com/nba/rss", "", "", 0.8, 500, 1),
        ("espn_mlb", "ESPN MLB", "national_outlet", "", "baseball_mlb", "@ESPNMLB", "https://www.espn.com/mlb/rss", "", "", 0.8, 500, 1),
        ("espn_nhl", "ESPN NHL", "national_outlet", "", "icehockey_nhl", "@ESPNNHL", "https://www.espn.com/nhl/rss", "", "", 0.8, 500, 1),
        ("espn_cfb", "ESPN College Football", "national_outlet", "", "americanfootball_ncaaf", "@ESPNCFB", "https://www.espn.com/college-football/rss", "", "", 0.8, 500, 1),
        ("espn_cbb", "ESPN College Basketball", "national_outlet", "", "basketball_ncaab", "@ESPN_CBB", "https://www.espn.com/mens-college-basketball/rss", "", "", 0.8, 500, 1),
        ("si_nfl", "Sports Illustrated NFL", "national_outlet", "", "americanfootball_nfl", "@SInow", "https://www.si.com/nfl/rss.xml", "", "", 0.75, 500, 1),
        ("si_nba", "Sports Illustrated NBA", "national_outlet", "", "basketball_nba", "@SInow", "https://www.si.com/nba/rss.xml", "", "", 0.75, 500, 1),
        ("the_athletic_nfl", "The Athletic NFL", "national_outlet", "", "americanfootball_nfl", "@TheAthletic", "https://theathletic.com/nfl/rss/", "", "", 0.8, 500, 1),
        ("the_athletic_nba", "The Athletic NBA", "national_outlet", "", "basketball_nba", "@TheAthletic", "https://theathletic.com/nba/rss/", "", "", 0.8, 500, 1),
        ("cbs_nfl", "CBS Sports NFL", "national_outlet", "", "americanfootball_nfl", "@CBSSports", "https://www.cbssports.com/rss/headlines/nfl/", "", "", 0.8, 500, 1),
        ("cbs_nba", "CBS Sports NBA", "national_outlet", "", "basketball_nba", "@CBSSports", "https://www.cbssports.com/rss/headlines/nba/", "", "", 0.8, 500, 1),
        ("fox_nfl", "Fox Sports NFL", "national_outlet", "", "americanfootball_nfl", "@FoxSports", "https://www.foxsports.com/nfl/rss.xml", "", "", 0.75, 500, 1),
        ("nfl_com", "NFL.com", "national_outlet", "", "americanfootball_nfl", "@NFL", "https://www.nfl.com/rss.xml", "", "", 0.8, 500, 1),
        ("nba_com", "NBA.com", "national_outlet", "", "basketball_nba", "@NBA", "https://www.nba.com/rss.xml", "", "", 0.8, 500, 1),
        ("mlb_com", "MLB.com", "national_outlet", "", "baseball_mlb", "@MLB", "https://www.mlb.com/feeds/rss.xml", "", "", 0.8, 500, 1),
        
        # Local papers - RSS (free)
        ("local_kc_star", "Kansas City Star", "local_paper", "Kansas City Chiefs", "americanfootball_nfl", "@KCStar", "https://www.kansascity.com/rss", "", "", 0.75, 1000, 1),
        ("local_buffalo_news", "Buffalo News", "local_paper", "Buffalo Bills", "americanfootball_nfl", "@BuffaloNews", "https://buffalonews.com/rss", "", "", 0.75, 1000, 1),
        ("local_la_times", "LA Times", "local_paper", "Los Angeles Lakers", "basketball_nba", "@latimes", "https://www.latimes.com/rss2.0.xml", "", "", 0.75, 1000, 1),
        ("local_boston_globe", "Boston Globe", "local_paper", "Boston Celtics", "basketball_nba", "@BostonGlobe", "https://www.bostonglobe.com/rss/", "", "", 0.75, 1000, 1),
        ("local_ny_post", "NY Post", "local_paper", "New York Knicks", "basketball_nba", "@nypost", "https://nypost.com/feed/", "", "", 0.7, 500, 1),
        ("local_phil_inquirer", "Philly Inquirer", "local_paper", "Philadelphia 76ers", "basketball_nba", "@PhillyInquirer", "https://www.inquirer.com/arc/outboundfeeds/rss/", "", "", 0.75, 500, 1),
        ("local_denver_post", "Denver Post", "local_paper", "Denver Broncos", "americanfootball_nfl", "@denverpost", "https://www.denverpost.com/feed/", "", "", 0.75, 500, 1),
        ("local_dallas_news", "Dallas News", "local_paper", "Dallas Cowboys", "americanfootball_nfl", "@dallasnews", "https://www.dallasnews.com/feed/", "", "", 0.75, 500, 1),
        ("local_houston_chron", "Houston Chronicle", "local_paper", "Houston Texans", "americanfootball_nfl", "@HoustonChron", "https://www.houstonchronicle.com/feed/", "", "", 0.75, 500, 1),
        
        # Bluesky sources (real handles - free, firehose + polling)
        ("nfl_bluesky_1", "Adam Schefter", "beat_reporter_bluesky", "Kansas City Chiefs", "americanfootball_nfl", "", "", "adamschefter.bsky.social", "", 0.9, 1000, 1),
        ("nfl_bluesky_2", "Ian Rapoport", "beat_reporter_bluesky", "Buffalo Bills", "americanfootball_nfl", "", "", "rapoport.bsky.social", "", 0.9, 1000, 1),
        ("nfl_bluesky_3", "Tom Pelissero", "beat_reporter_bluesky", "San Francisco 49ers", "americanfootball_nfl", "", "", "pelissero.bsky.social", "", 0.9, 1000, 1),
        ("nfl_bluesky_4", "Mike Garafolo", "beat_reporter_bluesky", "New York Giants", "americanfootball_nfl", "", "", "garafolo.bsky.social", "", 0.9, 1000, 1),
        ("nfl_bluesky_5", "Dianna Russini", "beat_reporter_bluesky", "Philadelphia Eagles", "americanfootball_nfl", "", "", "diannarussini.bsky.social", "", 0.9, 1000, 1),
        ("nba_bluesky_1", "Shams Charania", "beat_reporter_bluesky", "Los Angeles Lakers", "basketball_nba", "", "", "shamscharania.bsky.social", "", 0.9, 1000, 1),
        ("nba_bluesky_2", "Adrian Wojnarowski", "beat_reporter_bluesky", "Boston Celtics", "basketball_nba", "", "", "wojnarowski.bsky.social", "", 0.9, 1000, 1),
        ("nba_bluesky_3", "Chris Haynes", "beat_reporter_bluesky", "Brooklyn Nets", "basketball_nba", "", "", "chrishaynes.bsky.social", "", 0.85, 1000, 1),
        ("nba_bluesky_4", "Jake Fischer", "beat_reporter_bluesky", "Phoenix Suns", "basketball_nba", "", "", "jakefischer.bsky.social", "", 0.85, 1000, 1),
        ("mlb_bluesky_1", "Jeff Passan", "beat_reporter_bluesky", "New York Yankees", "baseball_mlb", "", "", "jeffpassan.bsky.social", "", 0.9, 1000, 1),
        ("mlb_bluesky_2", "Ken Rosenthal", "beat_reporter_bluesky", "Los Angeles Dodgers", "baseball_mlb", "", "", "kenrosenthal.bsky.social", "", 0.9, 1000, 1),
        ("mlb_bluesky_3", "Jon Heyman", "beat_reporter_bluesky", "New York Mets", "baseball_mlb", "", "", "jonheyman.bsky.social", "", 0.85, 1000, 1),
        ("nhl_bluesky_1", "Elliotte Friedman", "beat_reporter_bluesky", "Toronto Maple Leafs", "icehockey_nhl", "", "", "friedge.bsky.social", "", 0.9, 1000, 1),
        ("nhl_bluesky_2", "Pierre LeBrun", "beat_reporter_bluesky", "Boston Bruins", "icehockey_nhl", "", "", "pierrelebrun.bsky.social", "", 0.85, 1000, 1),
        ("espn_bluesky_nfl", "ESPN NFL", "national_outlet", "", "americanfootball_nfl", "", "https://www.espn.com/nfl/rss", "espnnfl.bsky.social", "", 0.8, 500, 1),
        ("espn_bluesky_nba", "ESPN NBA", "national_outlet", "", "basketball_nba", "", "https://www.espn.com/nba/rss", "espnnba.bsky.social", "", 0.8, 500, 1),
        ("espn_bluesky_mlb", "ESPN MLB", "national_outlet", "", "baseball_mlb", "", "https://www.espn.com/mlb/rss", "espnmlb.bsky.social", "", 0.8, 500, 1),
        ("espn_bluesky_nhl", "ESPN NHL", "national_outlet", "", "icehockey_nhl", "", "https://www.espn.com/nhl/rss", "espnnhl.bsky.social", "", 0.8, 500, 1),
        ("si_bluesky_nfl", "Sports Illustrated NFL", "national_outlet", "", "americanfootball_nfl", "", "https://www.si.com/nfl/rss.xml", "si_nfl.bsky.social", "", 0.75, 500, 1),
        ("si_bluesky_nba", "Sports Illustrated NBA", "national_outlet", "", "basketball_nba", "", "https://www.si.com/nba/rss.xml", "si_nba.bsky.social", "", 0.75, 500, 1),
        ("the_athletic_bluesky_nfl", "The Athletic NFL", "national_outlet", "", "americanfootball_nfl", "", "https://theathletic.com/nfl/rss/", "theathleticnfl.bsky.social", "", 0.8, 500, 1),
        ("the_athletic_bluesky_nba", "The Athletic NBA", "national_outlet", "", "basketball_nba", "", "https://theathletic.com/nba/rss/", "theathleticnba.bsky.social", "", 0.8, 500, 1),
    ]
    
    for src in default_sources:
        try:
            db.execute("""
                INSERT OR IGNORE INTO news_sources 
                (source_id, name, source_type, team, sport, twitter_handle, rss_url, bluesky_handle, bluesky_app_password, reliability_score, latency_ms, enabled)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, src)
        except Exception:
            pass
    db.commit()




def meta_get(db, key):
    """Get a single meta value."""
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def meta_set(db, key, value):
    """Set a single meta value (upsert). Commits automatically."""
    db.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))
    db.commit()


def meta_inc(db, key, delta=1):
    """Increment a numeric meta value."""
    cur = meta_get(db, key)
    try:
        new_val = (int(cur) if cur is not None else 0) + delta
    except (ValueError, TypeError):
        new_val = delta
    meta_set(db, key, new_val)
    return new_val


def init_meta(db):
    """Ensure meta table has required keys with defaults."""
    defaults = {
        "rotation_offset": "0",
        "watchlist_offset": "0",
        "pinnacle_offset": "0",
        "weights_persisted_week": "",
        "edge_overrides_persisted_week": "",
        "auto_markets_week": "",
        "adaptive_gates_last_tune": "",
    }
    for k, v in defaults.items():
        if meta_get(db, k) is None:
            meta_set(db, k, v)


def meta_inc(db, key, delta=1):
    """Increment a numeric meta value."""
    cur = meta_get(db, key)
    try:
        new_val = (int(cur) if cur is not None else 0) + delta
    except (ValueError, TypeError):
        new_val = delta
    meta_set(db, key, new_val)
    return new_val


def log_credit(db, sport, market, credits, ts=None):
    """Log credit usage for daily pacing."""
    if ts is None:
        ts = time.time()
    day = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%d")
    db.execute(
        "INSERT INTO credit_log (ts, sport, market, credits, day) VALUES (?, ?, ?, ?, ?)",
        (ts, sport, market, credits, day)
    )
    db.commit()


def daily_credits(db):
    """Total credits spent today (all markets)."""
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    row = db.execute("SELECT SUM(credits) FROM credit_log WHERE day=?", (today,)).fetchone()
    return row[0] if row and row[0] is not None else 0.0


def daily_credits_us(db):
    """Total US-region credits spent today (matches server pacing)."""
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    row = db.execute(
        "SELECT SUM(credits) FROM credit_log WHERE day=? AND sport IN ('basketball_nba','americanfootball_nfl','icehockey_nhl','basketball_ncaab','americanfootball_ncaaf','baseball_mlb','basketball_wnba')",
        (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),)
    ).fetchone()
    return row[0] if row and row[0] is not None else 0.0


def monthly_credits(db):
    """Total credits spent this month (all markets)."""
    month = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    row = db.execute("SELECT SUM(credits) FROM credit_log WHERE day LIKE ?", (f"{month}%",)).fetchone()
    return row[0] if row and row[0] is not None else 0.0


def commit(db):
    """Commit the current transaction."""
    db.commit()


def get_unsent_alerts(db, limit=25):
    """Get unsent alerts for Telegram drain."""
    try:
        rows = db.execute("""
            SELECT id, ts, sport, market, event_id, event_label,
                   alert_type, side, point, price, prev_price,
                   prev_point, move_bps, sportsbook
            FROM alerts
            WHERE sent = 0
            ORDER BY ts ASC
            LIMIT ?
        """, (limit,)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def mark_alert_sent(db, alert_id):
    """Mark an alert as sent."""
    try:
        db.execute("UPDATE alerts SET sent = 1, ts_sent = ? WHERE id = ?",
                   (time.time(), alert_id))
        db.commit()
        return True
    except Exception:
        return False


def backfill_mlb_results(db):
    """Backfill MLB game results from ESPN."""
    try:
        import statscout.fetch.espn as espn
        from datetime import datetime, timezone, timedelta
        
        # Look back 7 days for ungraded MLB picks
        since = (datetime.now(timezone.utc) - timedelta(days=7)).timestamp()
        
        picks_to_grade = db.execute("""
            SELECT id, event_id, event_label, market, outcome, entry_price, entry_point, model_prob, sport
            FROM picks
            WHERE result IS NULL
            AND sport = 'baseball_mlb'
            AND ts >= ?
        """, (since,)).fetchall()
        
        if not picks_to_grade:
            return {"graded": 0, "skipped": 0}
        
        graded = 0
        skipped = 0
        
        for pick in picks_to_grade:
            # Fetch game result from ESPN
            result = espn.get_game_result(pick["event_id"])
            if result:
                db.execute("UPDATE picks SET result = ?, result_graded_ts = ? WHERE id = ?",
                          (result, time.time(), pick["id"]))
                graded += 1
            else:
                skipped += 1
        
        db.commit()
        return {"graded": graded, "skipped": skipped}
    except Exception as e:
        import sys
        print(f"backfill_mlb_results error: {e}", file=sys.stderr)
        return {"graded": 0, "skipped": 0}


def backfill_nhl_results(db):
    """Backfill NHL game results from ESPN scoreboard."""
    try:
        import statscout.fetch.espn as espn
        from datetime import datetime, timezone, timedelta
        import time
        
        # Look back 7 days for ungraded NHL picks
        since = (datetime.now(timezone.utc) - timedelta(days=7)).timestamp()
        
        picks_to_grade = db.execute("""
            SELECT id, event_id, event_label, market, outcome, entry_price, entry_point, model_prob, sport
            FROM picks
            WHERE result IS NULL
            AND sport = 'icehockey_nhl'
            AND ts >= ?
        """, (since,)).fetchall()
        
        if not picks_to_grade:
            return {"graded": 0, "skipped": 0}
        
        graded = 0
        skipped = 0
        
        # Build a cache of results for all relevant dates (last 7 days)
        result_cache = {}
        for days_back in range(1, 8):
            date_str = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime('%Y%m%d')
            sb = espn.scoreboard('icehockey_nhl', date=date_str)
            for ev in sb.get('events', []):
                comp = (ev.get('competitions') or [{}])[0]
                st = comp.get('status') or {}
                if st.get('type', {}).get('state') == 'post':
                    event_id = str(ev.get('id'))
                    for c in comp.get('competitors', []):
                        if c.get('winner'):
                            team = c.get('team', {})
                            team_name = team.get('displayName', '')
                            result_cache[event_id] = team_name
                            break
        
        graded = 0
        skipped = 0
        
        for pick in picks_to_grade:
            event_id = str(pick["event_id"])
            winner = result_cache.get(event_id)
            if winner:
                # Determine if our pick's outcome matches the winner
                # outcome could be team name, 'home', 'away', etc.
                our_side = pick.get("outcome", "")
                result = "win" if winner.lower() in our_side.lower() or our_side.lower() in winner.lower() else "loss"
                db.execute("UPDATE picks SET result = ?, result_graded_ts = ? WHERE id = ?",
                          (result, time.time(), pick["id"]))
                graded += 1
            else:
                skipped += 1
        
        db.commit()
        return {"graded": graded, "skipped": skipped}
    except Exception as e:
        import sys
        print(f"backfill_nhl_results error: {e}", file=sys.stderr)
        return {"graded": 0, "skipped": 0}


def edge_profit_bins_by_sport_market(db, days_back=90, min_n=8):
    """Mine edge profit bins by sport and market for grid search."""
    try:
        import datetime
        from collections import defaultdict
        since = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_back)).timestamp()
        
        rows = db.execute("""
            SELECT sport, market, edge, result, units
            FROM picks
            WHERE result IN ('win', 'loss')
            AND ts >= ?
            AND paper = 0
        """, (since,)).fetchall()
        
        bins = defaultdict(lambda: defaultdict(list))
        
        for r in rows:
            key = (r["sport"], r["market"])
            bins[key][r["edge"]].append(1 if r["result"] == "win" else 0)
        
        results = {}
        for (sport, market), edge_dict in bins.items():
            for edge, outcomes in edge_dict.items():
                if len(outcomes) >= 8:
                    win_rate = sum(outcomes) / len(outcomes)
                    avg_units = sum(outcomes) / len(outcomes)  # simplified
                    results[f"{sport}:{market}:{edge:.3f}"] = {
                        "sport": sport,
                        "market": market,
                        "edge": edge,
                        "n": len(outcomes),
                        "win_rate": win_rate,
                        "avg_units": avg_units,
                    }
        
        return results
    except Exception as e:
        import sys
        print(f"edge_profit_bins_by_sport_market error: {e}", file=sys.stderr)
        return {}


def log_prop_pick(db, pick):
  """Log a prop pick to the ledger."""
  # Dedupe against already-shipped props for same event/market/side
  exists = db.execute(
    "SELECT 1 FROM prop_picks WHERE event_id=? AND market=? AND side=?",
    (pick.get("event_id"), pick.get("market"), pick.get("side")),
  ).fetchone()
  if exists:
    return
  cols = ", ".join(pick.keys())
  placeholders = ", ".join("?" for _ in pick)
  sql = f"INSERT INTO prop_picks ({cols}) VALUES ({','.join(['?']*len(pick))})"
  db.execute(sql, tuple(pick.values()))
  db.commit()


# --- Research adjustments accessors ---

def save_research_adjustment(db, sport, market, adjustment_json, source=None):
    """Save a research adjustment for a sport:market."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    db.execute(
        """INSERT INTO research_adjustments (sport, market, adjustment_json, source, created_at, active)
           VALUES (?, ?, ?, ?, ?, 1)""",
        (sport, market, json.dumps(adjustment_json), source, datetime.datetime.now(datetime.timezone.utc).isoformat())
    )
    db.commit()


def get_active_adjustments(db, sport, market):
    """Get active adjustments for a sport:market."""
    rows = db.execute(
        "SELECT adjustment_json FROM research_adjustments WHERE sport=? AND market=? AND active=1",
        (sport, market)
    ).fetchall()
    return [json.loads(r[0]) for r in rows]


def deactivate_on_promotion(db, sport, market):
    """Mark adjustments as promoted (deactivate) when a market is promoted."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    db.execute(
        "UPDATE research_adjustments SET active=0, promoted_at=? WHERE sport=? AND market=? AND active=1",
        (datetime.datetime.now(datetime.timezone.utc).isoformat(), sport, market)
    )
    db.commit()


def deactivate_adjustment(db, adjustment_id):
    """Deactivate a specific adjustment by ID."""
    db.execute("UPDATE research_adjustments SET active=0 WHERE id=?", (adjustment_id,))
    db.commit()


def get_active_adjustments_for_sport(db, sport):
    """Get all active adjustments for a sport."""
    rows = db.execute(
        "SELECT market, adjustment_json FROM research_adjustments WHERE sport=? AND active=1",
        (sport,)
    ).fetchall()
    return {r[0]: json.loads(r[1]) for r in rows}


def get_all_active_adjustments(db):
    """Get all active adjustments across all sports."""
    rows = db.execute(
        "SELECT sport, market, adjustment_json FROM research_adjustments WHERE active=1"
    ).fetchall()
    result = {}
    for r in rows:
        result.setdefault(r[0], {})[r[1]] = json.loads(r[2])
    return result


def apply_adjustments_to_gates(adjustments, current_gates):
    """Apply adjustments to current gate configuration."""
    updated = current_gates.copy()
    for adj in adjustments:
        key = f"{adj['sport']}:{adj['target']}"
        if adj.get('market'):
            key += f":{adj['market']}"
        
        if adj.get('value') is not None:
            updated[key] = adj['value']
        elif adj.get('delta') is not None:
            updated[key] = updated.get(key, 0.0) + adj['delta']
    return updated

def seen_news_hash(db, hash_value: str) -> bool:
    """Check if a news hash has been seen before."""
    row = db.execute("SELECT 1 FROM seen_news WHERE h=?", (hash_value,)).fetchone()
    return row is not None


def mark_news(db, hash_value: str, sport: str, title: str) -> None:
    """Mark a news item as seen."""
    import datetime
    db.execute(
        "INSERT OR IGNORE INTO seen_news (h, league, headline, ts) VALUES (?, ?, ?, ?)",
        (hash_value, sport, title, datetime.datetime.now(datetime.timezone.utc).isoformat())
    )
    db.commit()



def log_snapshot(db, event_id: str, sport: str, book: str, market: str, outcome: str, price: int, point: float, last_update: str, commence_time: str) -> None:
    """Log an odds snapshot for CLV tracking and line-move attribution."""
    import datetime
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    db.execute(
        """INSERT OR REPLACE INTO odds_snapshots 
           (event_id, sport, book, market, outcome, price, point, last_update, commence_time, ts)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (event_id, sport, book, market, outcome, price, point, last_update, commence_time, ts)
    )
    db.commit()
    # Track line movement: compute move vs opening snapshot for attribution
    try:
        open_row = db.execute(
            """SELECT price FROM odds_snapshots
               WHERE event_id = ? AND market = ? AND outcome = ?
               ORDER BY ts ASC LIMIT 1""",
            (event_id, market, outcome)
        ).fetchone()
        if open_row:
            open_price = open_row["price"] if isinstance(open_row, dict) else open_row[0]
            if open_price and price:
                move_bps = abs(price - open_price) / open_price * 10000
                attribution = "sharp" if move_bps >= 50 else ("public" if move_bps >= 15 else "noise")
                conf = min(move_bps / 100, 1.0)
                db.execute(
                    """INSERT INTO line_move_attributions
                       (event_id, sport, market, move_bps, attribution, attribution_confidence, timestamp, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (event_id, sport, market, move_bps, attribution, conf, ts,
                     __import__('json').dumps({"book": book, "outcome": outcome, "open_price": open_price}))
                )
                db.commit()
    except Exception:
        pass


def upsert_game(db, event_id: str, sport: str, home_team: str, away_team: str, commence_time: str, venue: str = None) -> None:
    """Upsert a game from odds API event data."""
    import datetime
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    db.execute(
        """INSERT INTO games (event_id, sport, home_team, away_team, commence_time, venue, ts)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(event_id, sport) DO UPDATE SET
               home_team=excluded.home_team,
               away_team=excluded.away_team,
               commence_time=excluded.commence_time,
               venue=excluded.venue,
               ts=excluded.ts""",
        (event_id, sport, home_team, away_team, commence_time, venue, ts)
    )
    db.commit()


def latest_snapshot(db, event_id: str, market: str, outcome: str) -> dict | None:
    """Get the latest odds snapshot for a specific event/market/outcome."""
    row = db.execute(
        """SELECT book, price, point, last_update, commence_time, ts
           FROM odds_snapshots
           WHERE event_id = ? AND market = ? AND outcome = ?
           ORDER BY ts DESC LIMIT 1""",
        (event_id, market, outcome)
    ).fetchone()
    if row:
        return dict(row)
    return None


def open_line_snapshot(db, event_id: str, market: str, outcome: str) -> dict | None:
    """Get the opening line snapshot for a specific event/market/outcome (book="{book}:open" rows)."""
    row = db.execute(
        """SELECT book, price, point, last_update, commence_time, ts
           FROM odds_snapshots
           WHERE event_id = ? AND market = ? AND outcome = ? AND book LIKE '%:open'
           ORDER BY ts ASC LIMIT 1""",
        (event_id, market, outcome)
    ).fetchone()
    if row:
        return dict(row)
    return None


def opening_snapshot(db, event_id: str, market: str, outcome: str) -> dict | None:
    """Earliest snapshot for event/market/outcome across ALL books (steam/RLM reader).
    Distinct from open_line_snapshot, which only reads book="{book}:open" rows."""
    try:
        row = db.execute(
            """SELECT book, price, point, last_update, commence_time, ts
               FROM odds_snapshots
               WHERE event_id = ? AND market = ? AND outcome = ?
               ORDER BY ts ASC LIMIT 1""",
            (event_id, market, outcome)
        ).fetchone()
    except Exception:
        return None
    return dict(row) if row else None


def book_lag_minutes(db, event_id: str, market: str, outcome: str, books=None) -> float | None:
    """Max spread (in minutes) between the latest snapshot timestamps across books
    for the same event/market/outcome. Used to detect a slow book whose price is
    hours old relative to the others — that line isn't tradable.

    Returns None when fewer than 2 books have snapshots, or None when books
    filter leaves <2. books: optional list of book keys to restrict to.
    """
    import datetime as _dt
    rows = db.execute(
        """SELECT book, last_update
           FROM odds_snapshots
           WHERE event_id = ? AND market = ? AND outcome = ?
           ORDER BY ts DESC""",
        (event_id, market, outcome)
    ).fetchall()
    if not rows:
        return None
    if books:
        books = {str(b).lower() for b in books}
        rows = [r for r in rows if (r["book"] or "").lower() in books]
    if len(rows) < 2:
        return None
    stamps = []
    for r in rows:
        lu = r["last_update"]
        if not lu:
            continue
        try:
            stamps.append(_dt.datetime.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp())
        except Exception:
            continue
    if len(stamps) < 2:
        return None
    return (max(stamps) - min(stamps)) / 60.0


def book_prices(db, event_id: str, market: str, outcome: str, books=None) -> Dict[str, dict]:
    """Return {book_key: {"price": float, "last_update": str}} for all snapshots
    of an event/market/outcome. Used for multi-book steam detection — when multiple
    books move the same direction within a window, it's sharp money (steam/RLM),
    a stronger signal than any single book's move.

    books: optional set of book keys to restrict to (e.g. cfg["my_books"]).
    """
    rows = db.execute(
        """SELECT book, price, last_update, ts
           FROM odds_snapshots
           WHERE event_id = ? AND market = ? AND outcome = ?
           ORDER BY ts DESC""",
        (event_id, market, outcome)
    ).fetchall()
    out: Dict[str, dict] = {}
    for r in rows:
        bk = (r["book"] or "").lower()
        if books and bk not in books:
            continue
        if bk in out:
            continue  # keep latest per book (rows ordered by ts DESC)
        price = r["price"]
        try:
            price = float(price)
        except (TypeError, ValueError):
            continue
        out[bk] = {"price": price, "last_update": r["last_update"], "ts": r["ts"]}
    return out


def ensure_game_results_table(db) -> None:
    """Ensure the game_results table exists."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS game_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sport TEXT NOT NULL,
            event_id TEXT NOT NULL,
            home_team TEXT,
            away_team TEXT,
            home_score INTEGER,
            away_score INTEGER,
            game_date TEXT,
            result TEXT,  -- 'home', 'away', 'push'
            is_final INTEGER DEFAULT 0,
            ts REAL NOT NULL,
            UNIQUE(event_id, sport)
        )
    """)
    db.commit()


def ensure_glicko2_table(db) -> None:
    """Ensure the glicko2_updates table exists."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS glicko2_updates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT NOT NULL,
            sport TEXT NOT NULL,
            rating_a REAL,
            rating_b REAL,
            rd_a REAL,
            rd_b REAL,
            volatility_a REAL,
            volatility_b REAL,
            ts REAL NOT NULL,
            UNIQUE(game_id)
        )
    """)
    db.commit()


def ensure_game_results_schema(db) -> None:
    """Ensure game_results table has all required columns (add missing ones)."""
    cols = db.execute("PRAGMA table_info(game_results)").fetchall()
    col_names = [c[1] for c in cols]
    
    if "is_final" not in col_names:
        try:
            db.execute("ALTER TABLE game_results ADD COLUMN is_final INTEGER DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise


def ensure_picks_schema(db) -> None:
    """Ensure picks table has all required columns (add missing ones)."""
    cols = db.execute("PRAGMA table_info(picks)").fetchall()
    col_names = [c[1] for c in cols]
    
    if "live" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN live INTEGER DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "commence_time" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN commence_time TEXT")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "result_graded_ts" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN result_graded_ts REAL")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "paper" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN paper INTEGER DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "fallback_no_edge" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN fallback_no_edge REAL")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "win_prob" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN win_prob REAL")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "clv_excluded" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN clv_excluded INTEGER DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "espn_event_id" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN espn_event_id TEXT")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    prop_cols = [c[1] for c in db.execute("PRAGMA table_info(prop_picks)").fetchall()]
    prop_col_names = [c for c in prop_cols]
    if "live" not in prop_col_names:
        try:
            db.execute("ALTER TABLE prop_picks ADD COLUMN live INTEGER DEFAULT 0")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise
    if "model_price" not in col_names:
        try:
            db.execute("ALTER TABLE picks ADD COLUMN model_price REAL")
            db.commit()
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise


def ensure_cache_table(db) -> None:
    """Ensure cache table exists."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT,
            expires_at REAL NOT NULL
        )
    """)
    db.commit()


def _cache_conn(db):
    """Return (conn, owned). Threaded fetchers pass db=None (the run connection can't
    cross threads) — open a short-lived own connection instead of silently no-op'ing,
    which is what made the persistent cache dead for ~120 call sites."""
    if db is not None:
        try:
            db.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    expires_at REAL NOT NULL
                )
            """)
        except Exception:
            pass
        return db, False
    conn = sqlite3.connect("statscout.db", timeout=30.0)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT,
            expires_at REAL NOT NULL
        )
    """)
    conn.commit()
    return conn, True


def cache_get(db, key: str, ttl_seconds: int = 86400):
    """Get a cached value if not expired. Values round-trip through JSON, so
    dict/list callers get dict/list back (older code returned the raw JSON string)."""
    conn, owned = _cache_conn(db)
    if owned:
        with _CACHE_WRITE_LOCK:
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS cache (
                        key TEXT PRIMARY KEY,
                        value TEXT,
                        expires_at REAL NOT NULL
                    )
                """)
                row = conn.execute(
                    "SELECT value, expires_at FROM cache WHERE key = ? AND expires_at > ?",
                    (key, time.time())
                ).fetchone()
            except Exception:
                return None
            finally:
                if owned:
                    conn.close()
    else:
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    expires_at REAL NOT NULL
                )
            """)
            row = conn.execute(
                "SELECT value, expires_at FROM cache WHERE key = ? AND expires_at > ?",
                (key, time.time())
            ).fetchone()
        except Exception:
            return None
        finally:
            if owned:
                conn.close()
    if row:
        v = row[0]
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return v
        return v
    return None


def cache_set(db, key: str, value, ttl_seconds: int = 86400) -> None:
    """Set a cached value with expiration."""
    conn, owned = _cache_conn(db)
    if owned:
        with _CACHE_WRITE_LOCK:
            try:
                expires_at = time.time() + ttl_seconds
                conn.execute(
                    "INSERT OR REPLACE INTO cache (key, value, expires_at) VALUES (?, ?, ?)",
                    (key, json.dumps(value) if not isinstance(value, str) else value, expires_at)
                )
                conn.commit()
            except Exception:
                pass
            finally:
                if owned:
                    conn.close()
    else:
        try:
            expires_at = time.time() + ttl_seconds
            conn.execute(
                "INSERT OR REPLACE INTO cache (key, value, expires_at) VALUES (?, ?, ?)",
                (key, json.dumps(value) if not isinstance(value, str) else value, expires_at)
            )
            conn.commit()
        except Exception:
            pass
        finally:
            if owned:
                conn.close()


MODEL_VERSION = "1.0"


def log_pick(db, pick_data: dict) -> None:
    """Log a pick to the database."""
    import datetime
    # Dedupe against already-shipped picks for same event/market/outcome
    exists = db.execute(
        "SELECT 1 FROM picks WHERE event_label=? AND market=? AND outcome=?",
        (pick_data.get("event_label", ""), pick_data.get("market", "h2h"), pick_data.get("outcome", pick_data.get("side", ""))),
    ).fetchone()
    if exists:
        return
    db.execute(
        """INSERT INTO picks (
            ts, event_id, event_label, side_role, market, outcome,
            book, entry_price, entry_point, commence_time, live,
            model_prob, win_prob, implied_prob, fallback_no_edge, edge,
            ev_per_unit, venues, confidence, kelly_frac, stake, units,
            pinnacle_close_price, pinnacle_close_ts, clv_delta, result,
            clv_excluded, model_version, sport, category_scores, paper,
            result_graded_ts, model_price
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            pick_data.get("ts", datetime.datetime.now(datetime.timezone.utc).isoformat()),
            pick_data.get("event_id"),
            pick_data.get("event_label", ""),
            pick_data.get("side_role", pick_data.get("side", "")),
            pick_data.get("market", "h2h"),
            pick_data.get("outcome", pick_data.get("side", "")),
            pick_data.get("book", ""),
            pick_data.get("entry_price"),
            pick_data.get("entry_point"),
            pick_data.get("commence_time", ""),
            pick_data.get("live", 0),
            pick_data.get("model_prob"),
            pick_data.get("win_prob"),
            pick_data.get("implied_prob"),
            pick_data.get("fallback_no_edge", 0),
            pick_data.get("edge"),
            pick_data.get("ev"),
            str(pick_data.get("venues", {})),
            pick_data.get("confidence", ""),
            pick_data.get("kelly_frac", 0),
            pick_data.get("stake", 0),
            pick_data.get("units", 0),
            pick_data.get("pinnacle_close_price"),
            pick_data.get("pinnacle_close_ts"),
            pick_data.get("clv_delta"),
            pick_data.get("result"),
            pick_data.get("clv_excluded", 0),
            pick_data.get("model_version", "1.0"),
            pick_data.get("sport", ""),
            pick_data.get("category_scores", "{}"),
            pick_data.get("paper", 0),
            pick_data.get("result_graded_ts"),
            pick_data.get("model_price"),
        )
    )
    db.commit()


# ============================================================
# Analytical Views (created on connect for backtest/analysis)
# ============================================================

def create_analytical_views(db) -> None:
    """Create SQL views for hit%, ROI, Sharpe per market/sport/month.
    These are idempotent and safe to run on every connect."""
    
    views = [
        # Per-market performance (graded picks only)
        """
        CREATE VIEW IF NOT EXISTS v_picks_performance AS
        SELECT 
            sport,
            market,
            COUNT(*) as total_picks,
            SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
            SUM(CASE WHEN result = 'push' THEN 1 ELSE 0 END) as pushes,
            AVG(CASE WHEN result IN ('win','loss') THEN 
                CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END 
            END) as hit_rate,
            AVG(edge) as avg_edge,
            AVG(model_prob) as avg_model_prob,
            AVG(clv_delta) as avg_clv_delta,
            SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) * 1.0 / 
                NULLIF(SUM(CASE WHEN clv_delta IS NOT NULL THEN 1 ELSE 0 END), 0) as clv_beat_rate,
            SUM(units * 
                CASE 
                    WHEN result = 'win' THEN 
                        CASE WHEN entry_price > 0 THEN entry_price / 100.0 ELSE 100.0 / ABS(entry_price) END
                    WHEN result = 'loss' THEN -1.0
                    ELSE 0.0
                END
            ) as total_units_pnl,
            AVG(units * 
                CASE 
                    WHEN result = 'win' THEN 
                        CASE WHEN entry_price > 0 THEN entry_price / 100.0 ELSE 100.0 / ABS(entry_price) END
                    WHEN result = 'loss' THEN -1.0
                    ELSE 0.0
                END
            ) as avg_units_pnl
        FROM picks
        WHERE paper = 0 AND result IN ('win', 'loss', 'push')
        GROUP BY sport, market
        """,
        
        # Per-sport performance
        """
        CREATE VIEW IF NOT EXISTS v_picks_performance_sport AS
        SELECT 
            sport,
            COUNT(*) as total_picks,
            SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
            SUM(CASE WHEN result = 'push' THEN 1 ELSE 0 END) as pushes,
            AVG(CASE WHEN result IN ('win','loss') THEN 
                CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END 
            END) as hit_rate,
            AVG(edge) as avg_edge,
            AVG(model_prob) as avg_model_prob,
            AVG(clv_delta) as avg_clv_delta,
            SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) * 1.0 / 
                NULLIF(SUM(CASE WHEN clv_delta IS NOT NULL THEN 1 ELSE 0 END), 0) as clv_beat_rate
        FROM picks
        WHERE paper = 0 AND result IN ('win', 'loss', 'push')
        GROUP BY sport
        """,
        
        # Per-month performance (for seasonal analysis)
        """
        CREATE VIEW IF NOT EXISTS v_picks_performance_month AS
        SELECT 
            sport,
            strftime('%Y-%m', ts, 'unixepoch') as year_month,
            COUNT(*) as total_picks,
            SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
            AVG(CASE WHEN result IN ('win','loss') THEN 
                CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END 
            END) as hit_rate,
            AVG(edge) as avg_edge,
            AVG(model_prob) as avg_model_prob,
            AVG(clv_delta) as avg_clv_delta
        FROM picks
        WHERE paper = 0 AND result IN ('win', 'loss', 'push')
        GROUP BY sport, year_month
        ORDER BY sport, year_month
        """,
        
        # Prop picks performance
        """
        CREATE VIEW IF NOT EXISTS v_props_performance AS
        SELECT 
            sport,
            market,
            COUNT(*) as total_props,
            SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
            AVG(CASE WHEN result IN ('win','loss') THEN 
                CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END 
            END) as hit_rate,
            AVG(edge) as avg_edge,
            AVG(model_prob) as avg_model_prob,
            AVG(clv_delta) as avg_clv_delta,
            SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) * 1.0 / 
                NULLIF(SUM(CASE WHEN clv_delta IS NOT NULL THEN 1 ELSE 0 END), 0) as clv_beat_rate
        FROM prop_picks
        WHERE paper = 0 AND result IN ('win', 'loss')
        GROUP BY sport, market
        """,
        
        # CLV breakdown by market type
        """
        CREATE VIEW IF NOT EXISTS v_clv_breakdown AS
        SELECT 
            sport,
            market,
            AVG(clv_delta) as avg_clv_delta,
            MIN(clv_delta) as min_clv_delta,
            MAX(clv_delta) as max_clv_delta,
            SUM(CASE WHEN clv_delta > 0 THEN 1 ELSE 0 END) * 1.0 / 
                NULLIF(SUM(CASE WHEN clv_delta IS NOT NULL THEN 1 ELSE 0 END), 0) as clv_beat_rate,
            COUNT(*) as total_graded
        FROM picks
        WHERE paper = 0 AND result IN ('win', 'loss', 'push') AND clv_delta IS NOT NULL
        GROUP BY sport, market
        """,
        
        # Per-signal hit% correlation (parses category_scores JSON)
        """
        CREATE VIEW IF NOT EXISTS v_signal_hitrate AS
        WITH signal_expanded AS (
            SELECT 
                sport,
                market,
                result,
                json_each.key as signal_name,
                CAST(json_each.value AS REAL) as signal_score
            FROM picks,
            json_each(picks.category_scores)
            WHERE paper = 0 
              AND result IN ('win', 'loss')
              AND category_scores IS NOT NULL
              AND category_scores != '{}'
              AND CAST(json_each.value AS REAL) > 0
        )
        SELECT 
            sport,
            market,
            signal_name,
            COUNT(*) as bets_with_signal,
            SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) as losses,
            AVG(CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END) as hit_rate,
            AVG(signal_score) as avg_signal_score
        FROM signal_expanded
        GROUP BY sport, market, signal_name
        HAVING COUNT(*) >= 5
        """,
        
        # Signal correlation matrix (co-occurrence)
        """
        CREATE VIEW IF NOT EXISTS v_signal_correlation AS
        WITH signal_pairs AS (
            SELECT 
                p1.sport,
                p1.market,
                se1.key as signal_a,
                se2.key as signal_b,
                COUNT(*) as co_occurrences,
                SUM(CASE WHEN p1.result = 'win' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) as joint_hit_rate,
                (SELECT hit_rate FROM v_signal_hitrate v WHERE v.sport = p1.sport AND v.market = p1.market AND v.signal_name = se1.key) as hit_a,
                (SELECT hit_rate FROM v_signal_hitrate v WHERE v.sport = p1.sport AND v.market = p1.market AND v.signal_name = se2.key) as hit_b
            FROM picks p1,
            json_each(p1.category_scores) se1,
            json_each(p1.category_scores) se2
            WHERE p1.paper = 0
              AND p1.result IN ('win', 'loss')
              AND p1.category_scores IS NOT NULL
              AND p1.category_scores != '{}'
              AND se1.key < se2.key
              AND CAST(se1.value AS REAL) > 0
              AND CAST(se2.value AS REAL) > 0
            GROUP BY p1.sport, p1.market, se1.key, se2.key
            HAVING COUNT(*) >= 10
        )
        SELECT 
            sport,
            market,
            signal_a,
            signal_b,
            co_occurrences,
            joint_hit_rate,
            hit_a,
            hit_b,
            joint_hit_rate - (hit_a * hit_b) as correlation_excess
        FROM signal_pairs
        ORDER BY sport, market, ABS(correlation_excess) DESC
        """
    ]
    
    for view_sql in views:
        try:
            db.execute(view_sql)
        except sqlite3.OperationalError as e:
            print(f"[db] View creation skipped: {e}")
    
    db.commit()
