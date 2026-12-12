"""
Complete Feast Feature Definitions for Statscout.
Defines all feature views for odds, player, team, and market data.
"""

from datetime import timedelta
from feast import (
    Entity,
    FeatureView,
    FeatureService,
    Field,
    FileSource,
    PushSource,
    RequestSource,
)
from feast.types import Float32, Float64, Int64, String, Bool, UnixTimestamp


# ============================================================
# ENTITIES
# ============================================================

event_entity = Entity(
    name="event_id",
    join_keys=["event_id"],
    description="Sports event identifier",
)

player_entity = Entity(
    name="player_id",
    join_keys=["player_id"],
    description="Player identifier",
)

team_entity = Entity(
    name="team_id",
    join_keys=["team_id"],
    description="Team identifier",
)

book_entity = Entity(
    name="book",
    join_keys=["book"],
    description="Sportsbook identifier",
)

market_entity = Entity(
    name="market",
    join_keys=["market"],
    description="Market type (h2h, spreads, totals, etc.)",
)

venue_entity = Entity(
    name="venue_id",
    join_keys=["venue_id"],
    description="Venue identifier",
)

coach_entity = Entity(
    name="coach_id",
    join_keys=["coach_id"],
    description="Coach identifier",
)


# ============================================================
# DATA SOURCES
# ============================================================

# Offline source: Parquet files (could be S3/GCS in production)
odds_snapshots_source = FileSource(
    name="odds_snapshots",
    path="data/offline/odds_snapshots.parquet",
    timestamp_field="ts",
    created_timestamp_column="created_at",
    field_mapping={
        "event_id": "event_id",
        "book": "book",
        "market": "market",
        "outcome": "outcome",
        "price": "price",
        "point": "point",
        "last_update": "last_update",
        "commence_time": "commence_time",
    },
    description="Historical odds snapshots from all books",
)

odds_historical_source = FileSource(
    name="odds_historical",
    path="data/offline/odds_historical.parquet",
    timestamp_field="ts",
    created_timestamp_column="created_at",
    field_mapping={
        "event_id": "event_id",
        "book": "book",
        "market": "market",
        "outcome": "outcome",
        "price": "price",
        "point": "point",
        "last_update": "last_update",
        "commence_time": "commence_time",
        "closing_price": "closing_price",
        "clv_bps": "clv_bps",
        "line_movement": "line_movement",
    },
    description="Historical odds with closing lines and CLV",
)

player_stats_source = FileSource(
    name="player_stats",
    path="data/offline/player_stats.parquet",
    timestamp_field="updated_at",
    created_timestamp_column="created_at",
    field_mapping={
        "player_id": "player_id",
        "team_id": "team_id",
        "sport": "sport",
    },
    description="Season and recent game player statistics",
)

player_h2h_source = FileSource(
    name="player_h2h",
    path="data/offline/player_h2h.parquet",
    timestamp_field="updated_at",
    created_timestamp_column="created_at",
    field_mapping={
        "player_id": "player_id",
        "opponent_id": "opponent_id",
    },
    description="Player head-to-head stats vs opponents",
)

team_stats_source = FileSource(
    name="team_stats",
    path="data/offline/team_stats.parquet",
    timestamp_field="updated_at",
    created_timestamp_column="created_at",
    field_mapping={
        "team_id": "team_id",
        "sport": "sport",
    },
    description="Team-level advanced stats and ratings",
)

team_cfbd_elo_source = FileSource(
    name="team_cfbd_elo",
    path="data/offline/team_cfbd_elo.parquet",
    timestamp_field="updated_at",
    created_timestamp_column="created_at",
    field_mapping={
        "team_id": "team_id",
        "sport": "sport",
    },
    description="CFBD Elo ratings for college football",
)

injuries_source = FileSource(
    name="injuries",
    path="data/offline/injuries.parquet",
    timestamp_field="updated_at",
    created_timestamp_column="created_at",
    field_mapping={
        "player_id": "player_id",
        "team_id": "team_id",
        "sport": "sport",
        "status": "status",
        "injury_type": "injury_type",
        "body_part": "body_part",
    },
    description="Player injury reports",
)

weather_source = FileSource(
    name="weather",
    path="data/offline/weather.parquet",
    timestamp_field="forecast_time",
    created_timestamp_column="created_at",
    field_mapping={
        "venue_id": "venue_id",
        "sport": "sport",
    },
    description="Venue weather forecasts",
)

news_source = FileSource(
    name="news",
    path="data/offline/news.parquet",
    timestamp_field="published_at",
    created_timestamp_column="created_at",
    field_mapping={
        "article_id": "article_id",
        "sport": "sport",
    },
    description="News articles with sentiment",
)

# Push source for real-time odds updates
odds_push_source = PushSource(
    name="odds_push",
    batch_source=FileSource(
        name="odds_push_batch",
        path="data/offline/odds_push.parquet",
        timestamp_field="ts",
        created_timestamp_column="created_at",
    ),
    description="Real-time odds updates via Feast push API",
)

picks_source = FileSource(
    name="picks",
    path="data/offline/picks.parquet",
    timestamp_field="ts",
    created_timestamp_column="created_at",
    field_mapping={
        "event_id": "event_id",
        "market": "market",
        "outcome": "outcome",
        "book": "book",
        "price": "price",
        "point": "point",
    },
    description="Historical picks for CLV calculation",
)


# ============================================================
# FEATURE VIEWS - ODDS
# ============================================================

odds_realtime = FeatureView(
    name="odds_realtime",
    entities=[event_entity, book_entity, market_entity],
    ttl=timedelta(hours=24),
    schema=[
        Field(name="price", dtype=Int64, description="American odds price"),
        Field(name="point", dtype=Float32, description="Spread/total point"),
        Field(name="outcome", dtype=String, description="Outcome identifier"),
        Field(name="last_update", dtype=UnixTimestamp, description="Book's last update timestamp"),
        Field(name="commence_time", dtype=UnixTimestamp, description="Game start time"),
        Field(name="implied_prob", dtype=Float32, description="Implied probability from price"),
        Field(name="vig", dtype=Float32, description="Book's vig/hold on this line"),
        Field(name="is_sharp", dtype=Bool, description="Whether book is considered sharp"),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "odds", "refresh": "realtime"},
    description="Real-time odds features for model inference",
)

odds_historical = FeatureView(
    name="odds_historical",
    entities=[event_entity, book_entity, market_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="price", dtype=Int64),
        Field(name="point", dtype=Float32),
        Field(name="outcome", dtype=String),
        Field(name="implied_prob", dtype=Float32),
        Field(name="vig", dtype=Float32),
        Field(name="is_sharp", dtype=Bool),
        Field(name="closing_price", dtype=Int64, description="Pinnacle closing price"),
        Field(name="clv_bps", dtype=Float32, description="Closing line value in basis points"),
        Field(name="line_movement", dtype=Float32, description="Price movement from open to now"),
    ],
    online=False,
    source=odds_historical_source,
    tags={"domain": "odds", "refresh": "batch"},
    description="Historical odds features for training",
)

sharp_consensus = FeatureView(
    name="sharp_consensus",
    entities=[event_entity, market_entity],
    ttl=timedelta(hours=6),
    schema=[
        Field(name="sharp_price", dtype=Int64, description="Consensus sharp book price"),
        Field(name="sharp_point", dtype=Float32, description="Consensus sharp book point"),
        Field(name="sharp_prob", dtype=Float32, description="Devigged sharp probability"),
        Field(name="sharp_books_count", dtype=Int64, description="Number of sharp books"),
        Field(name="rec_price", dtype=Int64, description="Consensus recreational book price"),
        Field(name="rec_point", dtype=Float32, description="Consensus recreational book point"),
        Field(name="rec_prob", dtype=Float32, description="Recreational probability"),
        Field(name="rec_books_count", dtype=Int64, description="Number of recreational books"),
        Field(name="sharp_rec_gap_bps", dtype=Float32, description="Sharp vs rec gap in bps"),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "odds", "type": "consensus"},
    description="Sharp vs recreational consensus for steam detection",
)

line_movement = FeatureView(
    name="line_movement",
    entities=[event_entity, market_entity],
    ttl=timedelta(hours=24),
    schema=[
        Field(name="movement_bps", dtype=Float32, description="Price movement in basis points"),
        Field(name="direction", dtype=String, description="Direction: towards_sharp, towards_rec, neutral"),
        Field(name="velocity_bps_per_min", dtype=Float32, description="Movement speed in bps/min"),
        Field(name="books_moved", dtype=Int64, description="Number of books that moved"),
        Field(name="is_steam", dtype=Bool, description="Whether movement exceeds steam threshold"),
        Field(name="first_mover", dtype=String, description="First book to move"),
        Field(name="last_update", dtype=UnixTimestamp),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "odds", "type": "movement"},
    description="Real-time line movement detection",
)


# ============================================================
# FEATURE VIEWS - PLAYER
# ============================================================

player_season = FeatureView(
    name="player_season",
    entities=[player_entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="season_pts_per_game", dtype=Float32),
        Field(name="season_reb_per_game", dtype=Float32),
        Field(name="season_ast_per_game", dtype=Float32),
        Field(name="season_min_per_game", dtype=Float32),
        Field(name="season_fg_pct", dtype=Float32),
        Field(name="season_3pt_pct", dtype=Float32),
        Field(name="season_ft_pct", dtype=Float32),
        Field(name="season_usg_pct", dtype=Float32),
        Field(name="season_per", dtype=Float32),
        Field(name="season_ortg", dtype=Float32),
        Field(name="season_drtg", dtype=Float32),
        Field(name="games_played", dtype=Int64),
    ],
    online=True,
    source=player_stats_source,
    tags={"domain": "player", "period": "season"},
    description="Current season per-game averages",
)

player_recent = FeatureView(
    name="player_recent",
    entities=[player_entity],
    ttl=timedelta(days=3),
    schema=[
        Field(name="last5_pts_per_game", dtype=Float32),
        Field(name="last5_reb_per_game", dtype=Float32),
        Field(name="last5_ast_per_game", dtype=Float32),
        Field(name="last5_min_per_game", dtype=Float32),
        Field(name="last5_fg_pct", dtype=Float32),
        Field(name="last5_3pt_pct", dtype=Float32),
        Field(name="pts_std", dtype=Float32, description="Points standard deviation"),
        Field(name="reb_std", dtype=Float32),
        Field(name="ast_std", dtype=Float32),
        Field(name="trend_pts", dtype=Float32, description="Points trend over last 5 games"),
        Field(name="home_pts_avg", dtype=Float32),
        Field(name="away_pts_avg", dtype=Float32),
        Field(name="last_game_pts", dtype=Float32),
        Field(name="days_rest", dtype=Int64),
    ],
    online=True,
    source=player_stats_source,
    tags={"domain": "player", "period": "recent"},
    description="Last 5 games per-game averages and trends",
)

player_h2h = FeatureView(
    name="player_h2h",
    entities=[player_entity],
    ttl=timedelta(days=30),
    schema=[
        Field(name="vs_opp_pts_avg", dtype=Float32, description="Points vs specific opponent"),
        Field(name="vs_opp_games", dtype=Int64),
        Field(name="vs_opp_reb_avg", dtype=Float32),
        Field(name="vs_opp_ast_avg", dtype=Float32),
        Field(name="vs_opp_fg_pct", dtype=Float32),
        Field(name="vs_opp_min_avg", dtype=Float32),
    ],
    online=True,
    source=player_h2h_source,
    tags={"domain": "player", "context": "h2h"},
    description="Head-to-head vs opponent averages",
)

player_props = FeatureView(
    name="player_props",
    entities=[player_entity, event_entity],
    ttl=timedelta(hours=12),
    schema=[
        Field(name="prop_line", dtype=Float32, description="Prop line (e.g., 25.5 pts)"),
        Field(name="prop_market", dtype=String, description="Market type (pts, reb, ast, etc.)"),
        Field(name="over_price", dtype=Int64),
        Field(name="under_price", dtype=Int64),
        Field(name="model_prob_over", dtype=Float32),
        Field(name="edge_over", dtype=Float32),
        Field(name="edge_under", dtype=Float32),
        Field(name="kelly_over", dtype=Float32),
        Field(name="kelly_under", dtype=Float32),
    ],
    online=True,
    source=FileSource(
        name="player_props_source",
        path="data/offline/player_props.parquet",
        timestamp_field="ts",
        created_timestamp_column="created_at",
    ),
    tags={"domain": "player", "type": "props"},
    description="Player prop market features",
)


# ============================================================
# FEATURE VIEWS - TEAM
# ============================================================

team_advanced = FeatureView(
    name="team_advanced",
    entities=[team_entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="pace", dtype=Float32),
        Field(name="off_rtg", dtype=Float32),
        Field(name="def_rtg", dtype=Float32),
        Field(name="net_rtg", dtype=Float32),
        Field(name="efg_pct", dtype=Float32),
        Field(name="ts_pct", dtype=Float32),
        Field(name="orb_pct", dtype=Float32),
        Field(name="drb_pct", dtype=Float32),
        Field(name="to_rate", dtype=Float32),
        Field(name="ftr", dtype=Float32),
        Field(name="home_off_rtg", dtype=Float32),
        Field(name="away_def_rtg", dtype=Float32),
        Field(name="home_win_pct", dtype=Float32),
        Field(name="away_win_pct", dtype=Float32),
        Field(name="last5_win_pct", dtype=Float32),
        Field(name="last10_win_pct", dtype=Float32),
        Field(name="streak", dtype=Int64),
    ],
    online=True,
    source=team_stats_source,
    tags={"domain": "team", "type": "advanced"},
    description="Team advanced stats (pace, ratings, four factors)",
)

team_cfbd_elo = FeatureView(
    name="team_cfbd_elo",
    entities=[team_entity],
    ttl=timedelta(days=1),
    schema=[
        Field(name="elo", dtype=Float32),
        Field(name="elo_rank", dtype=Int64),
        Field(name="elo_trend", dtype=Float32),
        Field(name="elo_last_game_change", dtype=Float32),
    ],
    online=True,
    source=team_cfbd_elo_source,
    tags={"domain": "team", "sport": "ncaaf", "type": "elo"},
    description="CFBD Elo ratings for college football",
)

team_schedule = FeatureView(
    name="team_schedule",
    entities=[team_entity],
    ttl=timedelta(days=3),
    schema=[
        Field(name="days_rest", dtype=Int64),
        Field(name="is_home", dtype=Bool),
        Field(name="opponent_id", dtype=String),
        Field(name="opponent_elo", dtype=Float32),
        Field(name="travel_distance", dtype=Float32),
        Field(name="back_to_back", dtype=Bool),
        Field(name="games_in_5_days", dtype=Int64),
        Field(name="games_in_10_days", dtype=Int64),
    ],
    online=True,
    source=FileSource(
        name="team_schedule_source",
        path="data/offline/team_schedule.parquet",
        timestamp_field="game_date",
        created_timestamp_column="created_at",
    ),
    tags={"domain": "team", "context": "schedule"},
    description="Upcoming schedule and rest features",
)

team_injuries = FeatureView(
    name="team_injuries",
    entities=[team_entity],
    ttl=timedelta(hours=6),
    schema=[
        Field(name="injury_count", dtype=Int64),
        Field(name="key_players_out", dtype=Int64),
        Field(name="starters_out", dtype=Int64),
        Field(name="key_positions_affected", dtype=String),  # JSON
        Field(name="total_games_missed", dtype=Int64),
        Field(name="impact_score", dtype=Float32),  # Aggregate injury impact
    ],
    online=True,
    source=FileSource(
        name="team_injuries_source",
        path="data/offline/team_injuries.parquet",
        timestamp_field="updated_at",
        created_timestamp_column="created_at",
    ),
    tags={"domain": "team", "context": "injuries"},
    description="Aggregated team injury impact",
)


# ============================================================
# FEATURE VIEWS - INJURIES
# ============================================================

injury_current = FeatureView(
    name="injury_current",
    entities=[player_entity],
    ttl=timedelta(hours=12),
    schema=[
        Field(name="is_injured", dtype=Bool),
        Field(name="status", dtype=String, description="out, doubtful, questionable, probable"),
        Field(name="injury_type", dtype=String),
        Field(name="body_part", dtype=String),
        Field(name="days_out_estimate", dtype=Int64),
        Field(name="confidence", dtype=Float32),
        Field(name="source", dtype=String),
        Field(name="last_update", dtype=UnixTimestamp),
    ],
    online=True,
    source=injuries_source,
    tags={"domain": "injury", "refresh": "hourly"},
    description="Current injury status for players",
)

injury_history = FeatureView(
    name="injury_history",
    entities=[player_entity],
    ttl=timedelta(days=365),
    schema=[
        Field(name="injury_count", dtype=Int64),
        Field(name="games_missed", dtype=Int64),
        Field(name="recurring_body_parts", dtype=String),  # JSON
        Field(name="avg_recovery_days", dtype=Float32),
        Field(name="recurring_injury", dtype=Bool),
    ],
    online=True,
    source=injuries_source,
    tags={"domain": "injury", "context": "history"},
    description="Player injury history and recurrence patterns",
)


# ============================================================
# FEATURE VIEWS - WEATHER
# ============================================================

weather_current = FeatureView(
    name="weather_current",
    entities=[venue_entity],
    ttl=timedelta(hours=6),
    schema=[
        Field(name="temperature_f", dtype=Float32),
        Field(name="wind_mph", dtype=Float32),
        Field(name="wind_direction", dtype=Int64),
        Field(name="humidity", dtype=Float32),
        Field(name="precipitation_prob", dtype=Float32),
        Field(name="is_dome", dtype=Bool),
        Field(name="condition", dtype=String),
        Field(name="wind_chill", dtype=Float32),
        Field(name="heat_index", dtype=Float32),
    ],
    online=True,
    source=weather_source,
    tags={"domain": "weather", "refresh": "hourly"},
    description="Venue weather forecast features",
)

weather_impact = FeatureView(
    name="weather_impact",
    entities=[event_entity],
    ttl=timedelta(hours=12),
    schema=[
        Field(name="temperature_f", dtype=Float32),
        Field(name="wind_mph", dtype=Float32),
        Field(name="wind_direction", dtype=Int64),
        Field(name="precipitation_prob", dtype=Float32),
        Field(name="is_dome", dtype=Bool),
        Field(name="wind_adjustment_pts", dtype=Float32, description="Points adjustment for wind"),
        Field(name="temp_adjustment_pts", dtype=Float32, description="Points adjustment for temperature"),
        Field(name="precip_adjustment_pts", dtype=Float32, description="Points adjustment for precipitation"),
    ],
    online=True,
    source=weather_source,
    tags={"domain": "weather", "context": "impact"},
    description="Weather impact on game totals",
)


# ============================================================
# FEATURE VIEWS - NEWS/SENTIMENT
# ============================================================

news_sentiment = FeatureView(
    name="news_sentiment",
    entities=[event_entity, player_entity, team_entity],
    ttl=timedelta(hours=24),
    schema=[
        Field(name="sentiment", dtype=Float32, description="Article sentiment -1 to 1"),
        Field(name="relevance", dtype=Float32, description="Relevance to entity 0-1"),
        Field(name="entity_type", dtype=String, description="player, team, or event"),
        Field(name="article_count", dtype=Int64, description="Number of articles"),
        Field(name="avg_sentiment", dtype=Float32),
        Field(name="sentiment_std", dtype=Float32),
    ],
    online=True,
    source=news_source,
    tags={"domain": "news", "type": "sentiment"},
    description="Aggregated news sentiment per entity",
)


# ============================================================
# FEATURE VIEWS - MARKET DERIVED
# ============================================================

market_efficiency = FeatureView(
    name="market_efficiency",
    entities=[event_entity, market_entity],
    ttl=timedelta(hours=12),
    schema=[
        Field(name="books_count", dtype=Int64),
        Field(name="sharp_books_count", dtype=Int64),
        Field(name="price_range", dtype=Float32, description="Max - min price"),
        Field(name="price_stddev", dtype=Float32),
        Field(name="vig_range", dtype=Float32),
        Field(name="consensus_prob", dtype=Float32),
        Field(name="disagreement_bps", dtype=Float32, description="Max deviation from consensus"),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "market", "type": "efficiency"},
    description="Market efficiency and liquidity metrics",
)

arb_opportunities = FeatureView(
    name="arb_opportunities",
    entities=[event_entity, market_entity],
    ttl=timedelta(minutes=5),
    schema=[
        Field(name="has_arb", dtype=Bool),
        Field(name="arb_profit_bps", dtype=Float32),
        Field(name="legs", dtype=String),  # JSON
        Field(name="max_stake_pct", dtype=Float32),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "market", "type": "arbitrage"},
    description="Real-time arbitrage opportunities",
)

middles = FeatureView(
    name="middles",
    entities=[event_entity, market_entity],
    ttl=timedelta(minutes=10),
    schema=[
        Field(name="has_middle", dtype=Bool),
        Field(name="middle_range", dtype=Float32, description="Point range for middle"),
        Field(name="middle_prob", dtype=Float32, description="Probability middle hits"),
        Field(name="legs", dtype=String),  # JSON
        Field(name="ev_per_unit", dtype=Float32),
    ],
    online=True,
    source=odds_push_source,
    tags={"domain": "market", "type": "middle"},
    description="Real-time middle opportunities",
)


# ============================================================
# FEATURE VIEWS - CLV TRACKING
# ============================================================

clv_tracking = FeatureView(
    name="clv_tracking",
    entities=[event_entity, market_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="bet_price", dtype=Int64),
        Field(name="bet_point", dtype=Float32),
        Field(name="closing_price", dtype=Int64),
        Field(name="closing_point", dtype=Float32),
        Field(name="clv_bps", dtype=Float32),
        Field(name="bet_time", dtype=UnixTimestamp),
        Field(name="close_time", dtype=UnixTimestamp),
        Field(name="book", dtype=String),
    ],
    online=False,
    source=picks_source,
    tags={"domain": "clv", "refresh": "batch"},
    description="Closing line value tracking for picks",
)


# ============================================================
# FEATURE VIEWS - COACHING
# ============================================================

coaching_profile = FeatureView(
    name="coaching_profile",
    entities=[coach_entity, team_entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="philosophy", dtype=String),
        Field(name="aggressiveness", dtype=Float32),  # 4th down, 2pt conversions
        Field(name="pace_preference", dtype=Float32),
        Field(name="home_vs_away_pace_diff", dtype=Float32),
        Field(name="fourth_down_rate", dtype=Float32),
        Field(name="two_point_rate", dtype=Float32),
        Field(name="challenge_rate", dtype=Float32),
        Field(name="timeout_usage", dtype=Float32),
    ],
    online=True,
    source=FileSource(
        name="coaching_source",
        path="data/offline/coaching.parquet",
        timestamp_field="updated_at",
        created_timestamp_column="created_at",
    ),
    tags={"domain": "coaching", "type": "profile"},
    description="Coaching tendencies and philosophy",
)


# ============================================================
# REQUEST SOURCES
# ============================================================

request_features = RequestSource(
    name="request_features",
    schema=[
        Field(name="model_prob", dtype=Float32),
        Field(name="implied_prob", dtype=Float32),
        Field(name="edge", dtype=Float32),
        Field(name="kelly_frac", dtype=Float32),
        Field(name="venue_altitude", dtype=Float32),
        Field(name="travel_distance", dtype=Float32),
        Field(name="rest_days", dtype=Int64),
        Field(name="is_playoff", dtype=Bool),
        Field(name="is_primetime", dtype=Bool),
    ],
)


# ============================================================
# FEATURE SERVICES
# ============================================================

pregame_model = FeatureService(
    name="pregame_model",
    features=[
        odds_realtime,
        odds_historical,
        sharp_consensus,
        line_movement,
        player_season,
        player_recent,
        player_h2h,
        player_props,
        team_advanced,
        team_cfbd_elo,
        team_schedule,
        team_injuries,
        injury_current,
        injury_history,
        weather_current,
        weather_impact,
        news_sentiment,
        market_efficiency,
        arb_opportunities,
        middles,
        coaching_profile,
        request_features,
    ],
    tags={"model": "pregame", "version": "v2"},
    description="Full feature set for pregame model inference",
)

live_model = FeatureService(
    name="live_model",
    features=[
        odds_realtime,
        sharp_consensus,
        line_movement,
        player_recent,
        injury_current,
        weather_current,
        market_efficiency,
        request_features,
    ],
    tags={"model": "live", "version": "v1"},
    description="Reduced feature set for live/in-play model",
)

props_model = FeatureService(
    name="props_model",
    features=[
        player_season,
        player_recent,
        player_h2h,
        player_props,
        injury_current,
        team_advanced,
        team_injuries,
        news_sentiment,
        weather_impact,
        request_features,
    ],
    tags={"model": "props", "version": "v1"},
    description="Feature set for player prop models",
)

training = FeatureService(
    name="training",
    features=[
        odds_historical,
        player_season,
        player_recent,
        player_h2h,
        team_advanced,
        team_cfbd_elo,
        team_schedule,
        injury_current,
        injury_history,
        weather_current,
        news_sentiment,
        clv_tracking,
        sharp_consensus,
        line_movement,
        market_efficiency,
        arb_opportunities,
        middles,
    ],
    tags={"purpose": "training", "version": "v2"},
    description="Historical features for model training with point-in-time correctness",
)

clv_analysis = FeatureService(
    name="clv_analysis",
    features=[
        clv_tracking,
        odds_historical,
        sharp_consensus,
        line_movement,
    ],
    tags={"purpose": "clv_analysis", "version": "v1"},
    description="Features for CLV analysis and calibration",
)

market_analysis = FeatureService(
    name="market_analysis",
    features=[
        odds_realtime,
        odds_historical,
        sharp_consensus,
        line_movement,
        market_efficiency,
        arb_opportunities,
        middles,
        sharp_consensus,
    ],
    tags={"purpose": "market_analysis", "version": "v1"},
    description="Features for market structure analysis",
)

injury_analysis = FeatureService(
    name="injury_analysis",
    features=[
        injury_current,
        injury_history,
        team_injuries,
        player_season,
        player_recent,
        weather_impact,
    ],
    tags={"purpose": "injury_analysis", "version": "v1"},
    description="Features for injury impact analysis",
)

weather_analysis = FeatureService(
    name="weather_analysis",
    features=[
        weather_current,
        weather_impact,
        odds_historical,
        team_schedule,
    ],
    tags={"purpose": "weather_analysis", "version": "v1"},
    description="Features for weather impact analysis",
)

# Export all feature views and services
__all__ = [
    # Entities
    "event_entity", "player_entity", "team_entity", "book_entity",
    "market_entity", "venue_entity", "coach_entity",
    
    # Feature Views - Odds
    "odds_realtime", "odds_historical", "sharp_consensus", "line_movement",
    # Feature Views - Player
    "player_season", "player_recent", "player_h2h", "player_props",
    # Feature Views - Team
    "team_advanced", "team_cfbd_elo", "team_schedule", "team_injuries",
    # Feature Views - Injuries
    "injury_current", "injury_history",
    # Feature Views - Weather
    "weather_current", "weather_impact",
    # Feature Views - News
    "news_sentiment",
    # Feature Views - Market
    "market_efficiency", "arb_opportunities", "middles",
    # Feature Views - CLV
    "clv_tracking",
    # Feature Views - Coaching
    "coaching_profile",
    
    # Feature Services
    "pregame_model", "live_model", "props_model", "training",
    "clv_analysis", "market_analysis", "injury_analysis", "weather_analysis",
    
    # Request
    "request_features",
]