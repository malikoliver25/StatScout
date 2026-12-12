"""
Feast feature definitions for Statscout.
Defines entities, feature views, and feature services for odds, player, and team data.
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
    name="book_id",
    join_keys=["book"],
    description="Sportsbook identifier",
)

market_entity = Entity(
    name="market_id",
    join_keys=["market"],
    description="Market type (h2h, spreads, totals, etc.)",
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

# Push source for real-time odds updates
odds_push_source = PushSource(
    name="odds_push",
    batch_source=odds_snapshots_source,
    description="Real-time odds updates via Feast push API",
)


# ============================================================
# FEATURE VIEWS
# ============================================================

odds_features = FeatureView(
    name="odds_features",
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

odds_historical_features = FeatureView(
    name="odds_historical_features",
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
    source=odds_snapshots_source,
    tags={"domain": "odds", "refresh": "batch"},
    description="Historical odds features for training",
)

player_season_features = FeatureView(
    name="player_season_features",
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
        Field(name="games_played", dtype=Int64),
    ],
    online=True,
    source=player_stats_source,
    tags={"domain": "player", "period": "season"},
    description="Current season per-game averages",
)

player_recent_features = FeatureView(
    name="player_recent_features",
    entities=[player_entity],
    ttl=timedelta(days=3),
    schema=[
        Field(name="last5_pts_per_game", dtype=Float32),
        Field(name="last5_reb_per_game", dtype=Float32),
        Field(name="last5_ast_per_game", dtype=Float32),
        Field(name="last5_min_per_game", dtype=Float32),
        Field(name="last5_fg_pct", dtype=Float32),
        Field(name="pts_std", dtype=Float32, description="Points standard deviation"),
        Field(name="reb_std", dtype=Float32),
        Field(name="ast_std", dtype=Float32),
        Field(name="trend_pts", dtype=Float32, description="Points trend over last 5 games"),
        Field(name="home_pts_avg", dtype=Float32),
        Field(name="away_pts_avg", dtype=Float32),
    ],
    online=True,
    source=player_stats_source,
    tags={"domain": "player", "period": "recent"},
    description="Last 5 games per-game averages and trends",
)

player_h2h_features = FeatureView(
    name="player_h2h_features",
    entities=[player_entity],
    ttl=timedelta(days=30),
    schema=[
        Field(name="vs_opp_pts_avg", dtype=Float32, description="Points vs specific opponent"),
        Field(name="vs_opp_games", dtype=Int64),
        Field(name="vs_opp_reb_avg", dtype=Float32),
        Field(name="vs_opp_ast_avg", dtype=Float32),
    ],
    online=True,
    source=player_stats_source,
    tags={"domain": "player", "context": "h2h"},
    description="Head-to-head vs opponent averages",
)

team_advanced_features = FeatureView(
    name="team_advanced_features",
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
        Field(name="home_off_rtg", dtype=Float32),
        Field(name="away_def_rtg", dtype=Float32),
    ],
    online=True,
    source=team_stats_source,
    tags={"domain": "team", "type": "advanced"},
    description="Team advanced stats (pace, ratings, four factors)",
)

team_cfbd_elo_features = FeatureView(
    name="team_cfbd_elo_features",
    entities=[team_entity],
    ttl=timedelta(days=1),
    schema=[
        Field(name="elo", dtype=Float32),
        Field(name="elo_rank", dtype=Int64),
        Field(name="elo_trend", dtype=Float32),
    ],
    online=True,
    source=team_stats_source,
    tags={"domain": "team", "sport": "ncaaf", "type": "elo"},
    description="CFBD Elo ratings for college football",
)

injury_features = FeatureView(
    name="injury_features",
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
    ],
    online=True,
    source=injuries_source,
    tags={"domain": "injury", "refresh": "hourly"},
    description="Current injury status for players",
)

weather_features = FeatureView(
    name="weather_features",
    entities=[Entity(name="venue_id", join_keys=["venue_id"])],
    ttl=timedelta(hours=6),
    schema=[
        Field(name="temperature_f", dtype=Float32),
        Field(name="wind_mph", dtype=Float32),
        Field(name="wind_direction", dtype=Int64),
        Field(name="humidity", dtype=Float32),
        Field(name="precipitation_prob", dtype=Float32),
        Field(name="is_dome", dtype=Bool),
        Field(name="condition", dtype=String),
    ],
    online=True,
    source=weather_source,
    tags={"domain": "weather", "refresh": "hourly"},
    description="Venue weather forecast features",
)

# Derived/engineered features computed at request time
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
    ],
)


# ============================================================
# FEATURE SERVICES
# ============================================================

pregame_model_features = FeatureService(
    name="pregame_model_features",
    features=[
        odds_features,
        odds_historical_features,
        player_season_features,
        player_recent_features,
        player_h2h_features,
        team_advanced_features,
        team_cfbd_elo_features,
        injury_features,
        weather_features,
        request_features,
    ],
    tags={"model": "pregame", "version": "v2"},
    description="Full feature set for pregame model inference",
)

live_model_features = FeatureService(
    name="live_model_features",
    features=[
        odds_features,
        player_recent_features,
        injury_features,
        weather_features,
        request_features,
    ],
    tags={"model": "live", "version": "v1"},
    description="Reduced feature set for live/in-play model",
)

prop_model_features = FeatureService(
    name="prop_model_features",
    features=[
        player_season_features,
        player_recent_features,
        player_h2h_features,
        injury_features,
        team_advanced_features,
        request_features,
    ],
    tags={"model": "props", "version": "v1"},
    description="Feature set for player prop models",
)

training_feature_set = FeatureService(
    name="training_feature_set",
    features=[
        odds_historical_features,
        player_season_features,
        player_recent_features,
        player_h2h_features,
        team_advanced_features,
        team_cfbd_elo_features,
        injury_features,
        weather_features,
    ],
    tags={"purpose": "training", "version": "v2"},
    description="Historical features for model training with point-in-time correctness",
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_feature_store(repo_path: str = "/Users/malikoliver/statscout/feast_repo"):
    """Get or create Feast feature store."""
    from feast import FeatureStore
    return FeatureStore(repo_path=repo_path)


def push_odds_update(fs, event_id: str, book: str, market: str, outcome: str,
                     price: int, point: float, last_update: float, commence_time: float):
    """Push real-time odds update to Feast online store."""
    import pandas as pd
    from datetime import datetime

    df = pd.DataFrame([{
        "event_id": event_id,
        "book": book,
        "market": market,
        "outcome": outcome,
        "price": price,
        "point": point,
        "last_update": last_update,
        "commence_time": commence_time,
        "implied_prob": 100/(price+100) if price > 0 else abs(price)/(abs(price)+100),
        "vig": 0.0,  # computed elsewhere
        "is_sharp": book.lower() in ("pinnacle", "circa", "betonline", "lowvig"),
    }])

    fs.push("odds_push", df)


def get_online_features(fs, entity_rows: list, features: list):
    """Get online features for inference."""
    return fs.get_online_features(
        entity_rows=entity_rows,
        features=features,
    )


def get_historical_features(fs, entity_df, features: list):
    """Get historical features for training with point-in-time correctness."""
    return fs.get_historical_features(
        entity_df=entity_df,
        features=features,
    )


if __name__ == "__main__":
    # Example usage
    fs = get_feature_store()
    print("Feature store initialized")
    print("Feature services:", [fs.name for fs in [pregame_model_features, live_model_features, prop_model_features]])