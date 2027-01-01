"""
Feature Registry - Feature definitions, metadata, and discovery.
"""
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union, Callable
from enum import Enum
import hashlib


class FeatureType(str, Enum):
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    TEXT = "text"
    EMBEDDING = "embedding"
    TIMESTAMP = "timestamp"
    BOOLEAN = "boolean"


class FeatureStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


@dataclass
class FeatureDefinition:
    """Feature definition with metadata."""
    name: str
    feature_type: FeatureType
    description: str
    owner: str
    tags: List[str] = field(default_factory=list)
    
    # Versioning
    version: int = 1
    status: FeatureStatus = FeatureStatus.DRAFT
    
    # Transformation
    transformation_fn: Optional[Callable] = None
    dependencies: List[str] = field(default_factory=list)  # Other feature names
    
    # Validation
    validation_rules: List[Dict] = field(default_factory=list)
    
    # Serving
    serving_ttl_seconds: int = 3600  # 1 hour default
    is_online: bool = True
    is_offline: bool = True
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    created_by: str = ""
    
    # Lineage
    source_tables: List[str] = field(default_factory=list)
    transformation_sql: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "feature_type": self.feature_type.value,
            "description": self.description,
            "owner": self.owner,
            "tags": self.tags,
            "version": self.version,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "validation_rules": self.validation_rules,
            "serving_ttl_seconds": self.serving_ttl_seconds,
            "is_online": self.is_online,
            "is_offline": self.is_offline,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "created_by": self.created_by,
            "source_tables": self.source_tables,
            "transformation_sql": self.transformation_sql,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "FeatureDefinition":
        return cls(
            name=data["name"],
            feature_type=FeatureType(data["feature_type"]),
            description=data["description"],
            owner=data["owner"],
            tags=data.get("tags", []),
            version=data.get("version", 1),
            status=FeatureStatus(data.get("status", "draft")),
            dependencies=data.get("dependencies", []),
            validation_rules=data.get("validation_rules", []),
            serving_ttl_seconds=data.get("serving_ttl_seconds", 3600),
            is_online=data.get("is_online", True),
            is_offline=data.get("is_offline", True),
            created_at=datetime.fromisoformat(data["created_at"]) if isinstance(data.get("created_at"), str) else data.get("created_at", datetime.utcnow()),
            updated_at=datetime.fromisoformat(data["updated_at"]) if isinstance(data.get("updated_at"), str) else data.get("updated_at", datetime.utcnow()),
            created_by=data.get("created_by", ""),
            source_tables=data.get("source_tables", []),
            transformation_sql=data.get("transformation_sql", ""),
        )


class FeatureRegistry:
    """Registry for feature definitions with versioning and discovery."""
    
    def __init__(self, redis_client=None):
        self._features: Dict[str, List] = {}  # name -> list of versions
        self._redis = redis_client
    
    def register(self, feature: FeatureDefinition) -> FeatureDefinition:
        """Register a new feature or new version."""
        if feature.name not in self._features:
            self._features[feature.name] = []
        
        # Check if version already exists
        existing_versions = [f.version for f in self._features[feature.name]]
        if feature.version in existing_versions:
            # Update existing
            for i, f in enumerate(self._features[feature.name]):
                if f.version == feature.version:
                    self._features[feature.name][i] = feature
                    break
        else:
            self._features[feature.name].append(feature)
        
        return feature
    
    def get(self, name: str, version: int = None) -> Optional[FeatureDefinition]:
        """Get feature definition by name and version."""
        if name not in self._features:
            return None
        
        features = self._features[name]
        if version is None:
            return max(features, key=lambda f: f.version)
        
        for f in features:
            if f.version == version:
                return f
        return None
    
    def get_latest(self, name: str) -> Optional[FeatureDefinition]:
        """Get latest version of feature."""
        if name not in self._features or not self._features[name]:
            return None
        return max(self._features[name], key=lambda f: f.version)
    
    def list_features(self, status: str = None, tags: List[str] = None) -> List[FeatureDefinition]:
        """List all features with optional filters."""
        results = []
        for features in self._features.values():
            for f in features:
                if status and f.status.value != status:
                    continue
                if tags and not all(tag in f.tags for tag in tags):
                    continue
                results.append(f)
        return results
    
    def get_lineage(self, name: str, version: int = None) -> Dict:
        """Get feature lineage (dependencies and dependents)."""
        feature = self.get(name)
        if not feature:
            return {}
        
        # Find dependents
        dependents = []
        for name, features in self._features.items():
            for f in features:
                if name in f.dependencies:
                    dependents.append(f.name)
        
        return {
            "feature": name,
            "dependencies": feature.dependencies,
            "dependents": dependents,
        }
    
    def search(self, query: str) -> List[FeatureDefinition]:
        """Search features by name, description, or tags."""
        query_lower = query.lower()
        results = []
        for features in self._features.values():
            for f in features:
                if (query_lower in f.name.lower() or 
                    query_lower in f.description.lower() or
                    any(query_lower in tag.lower() for tag in f.tags)):
                    results.append(f)
        return results


# Global registry instance
default_registry = FeatureRegistry()


# ============================================================
# CORE SPORTS BETTING FEATURES - Register on import
# ============================================================

def register_core_features():
    """Register all core sports betting features."""
    features = [
        # NFL Features
        FeatureDefinition(
            name="nfl_qb_epa_per_play",
            feature_type=FeatureType.NUMERICAL,
            description="QB Expected Points Added per play (Next Gen Stats)",
            owner="player_tracking",
            tags=["nfl", "qb", "epa", "efficiency"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.epa_per_play') as epa_per_play FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position='QB'",
        ),
        FeatureDefinition(
            name="nfl_qb_cpoe",
            feature_type=FeatureType.NUMERICAL,
            description="QB Completion Percentage Over Expected",
            owner="player_tracking",
            tags=["nfl", "qb", "cpoe", "passing"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.cpoe') as cpoe FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position='QB'",
        ),
        FeatureDefinition(
            name="nfl_rb_yards_after_contact",
            feature_type=FeatureType.NUMERICAL,
            description="RB Yards After Contact per attempt",
            owner="player_tracking",
            tags=["nfl", "rb", "yac", "rushing"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.yards_after_contact') as yards_after_contact FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position='RB'",
        ),
        FeatureDefinition(
            name="nfl_wr_separation",
            feature_type=FeatureType.NUMERICAL,
            description="WR Average Separation (yards)",
            owner="player_tracking",
            tags=["nfl", "wr", "separation", "receiving"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.separation') as separation FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position='WR'",
        ),
        FeatureDefinition(
            name="nfl_wr_yac_per_reception",
            feature_type=FeatureType.NUMERICAL,
            description="WR Yards After Catch per reception",
            owner="player_tracking",
            tags=["nfl", "wr", "yac", "receiving"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.yac_per_reception') as yac_per_reception FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position='WR'",
        ),
        FeatureDefinition(
            name="nfl_def_vs_pos_epa_allowed",
            feature_type=FeatureType.NUMERICAL,
            description="Defense EPA allowed vs position (QB/RB/WR/TE)",
            owner="player_tracking",
            tags=["nfl", "defense", "epa_allowed", "matchup"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.epa_allowed') as epa_allowed FROM player_tracking_profiles WHERE sport='americanfootball_nfl' AND position IN ('QB','RB','WR','TE')",
        ),
        FeatureDefinition(
            name="nfl_team_pace",
            feature_type=FeatureType.NUMERICAL,
            description="Team plays per game (pace)",
            owner="player_tracking",
            tags=["nfl", "team", "pace", "tempo"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.pace') as pace FROM player_tracking_profiles WHERE sport='americanfootball_nfl'",
        ),
        
        # NBA Features
        FeatureDefinition(
            name="nba_player_usage_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Player Usage Rate (%)",
            owner="player_tracking",
            tags=["nba", "usage", "role"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.usage_rate') as usage_rate FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_efg_pct",
            feature_type=FeatureType.NUMERICAL,
            description="Player Effective FG%",
            owner="player_tracking",
            tags=["nba", "shooting", "efficiency"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.efg_pct') as efg_pct FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_ts_pct",
            feature_type=FeatureType.NUMERICAL,
            description="Player True Shooting%",
            owner="player_tracking",
            tags=["nba", "shooting", "efficiency"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.ts_pct') as ts_pct FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_pace",
            feature_type=FeatureType.NUMERICAL,
            description="Team Pace (possessions per 48 min)",
            owner="player_tracking",
            tags=["nba", "team", "pace", "tempo"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.pace') as pace FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_def_vs_pos_rating",
            feature_type=FeatureType.NUMERICAL,
            description="Defensive rating vs position (PG/SG/SF/PF/C)",
            owner="player_tracking",
            tags=["nba", "defense", "matchup"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.def_vs_pos_rating') as def_vs_pos_rating FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_recent_form_3g",
            feature_type=FeatureType.NUMERICAL,
            description="Player fantasy points last 3 games (recency weighted)",
            owner="player_tracking",
            tags=["nba", "form", "recency"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.recent_form_3g') as recent_form_3g FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_recent_form_5g",
            feature_type=FeatureType.NUMERICAL,
            description="Player fantasy points last 5 games (recency weighted)",
            owner="player_tracking",
            tags=["nba", "form", "recency"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.recent_form_5g') as recent_form_5g FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_defensive_versatility",
            feature_type=FeatureType.NUMERICAL,
            description="Player Defensive Versatility Rating (positions defended)",
            owner="player_tracking",
            tags=["nba", "defense", "versatility", "matchup"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.defensive_versatility') as defensive_versatility FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_pnr_frequency",
            feature_type=FeatureType.NUMERICAL,
            description="Player Pick-and-Roll Frequency (%)",
            owner="player_tracking",
            tags=["nba", "play_type", "pnr", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.pnr_frequency') as pnr_frequency FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_isolation_frequency",
            feature_type=FeatureType.NUMERICAL,
            description="Player Isolation Frequency (%)",
            owner="player_tracking",
            tags=["nba", "play_type", "isolation", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.isolation_frequency') as isolation_frequency FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_catch_shoot_frequency",
            feature_type=FeatureType.NUMERICAL,
            description="Player Catch-and-Shoot Frequency (%)",
            owner="player_tracking",
            tags=["nba", "play_type", "catch_shoot", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.catch_shoot_frequency') as catch_shoot_frequency FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_rim_protection",
            feature_type=FeatureType.NUMERICAL,
            description="Player Rim Protection (blocks + contests per 36)",
            owner="player_tracking",
            tags=["nba", "defense", "rim_protection", "paint"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.rim_protection') as rim_protection FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        FeatureDefinition(
            name="nba_player_pnr_defense_rating",
            feature_type=FeatureType.NUMERICAL,
            description="Player PnR Defense Rating",
            owner="player_tracking",
            tags=["nba", "defense", "pnr", "matchup"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.pnr_defense_rating') as pnr_defense_rating FROM player_tracking_profiles WHERE sport='basketball_nba'",
        ),
        
        # MLB Features
        FeatureDefinition(
            name="mlb_pitcher_xera",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Expected ERA (xERA)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "xera", "projection"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xera') as xera FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_pitcher_k_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Strikeout Rate (K/9)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "strikeout"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.k_rate') as k_rate FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_pitcher_bb_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Walk Rate (BB/9)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "control"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.bb_rate') as bb_rate FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_woba",
            feature_type=FeatureType.NUMERICAL,
            description="Batter Weighted On-Base Average",
            owner="player_tracking",
            tags=["mlb", "batter", "woba", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.woba') as woba FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_xwoba",
            feature_type=FeatureType.NUMERICAL,
            description="Batter Expected wOBA (Statcast)",
            owner="player_tracking",
            tags=["mlb", "batter", "xwoba", "quality_of_contact"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xwoba') as xwoba FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_barrel_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Batter Barrel Rate (%)",
            owner="player_tracking",
            tags=["mlb", "batter", "power", "hard_hit"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.barrel_rate') as barrel_rate FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_xba",
            feature_type=FeatureType.NUMERICAL,
            description="Batter Expected Batting Average (xBA)",
            owner="player_tracking",
            tags=["mlb", "batter", "xba", "statcast"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xba') as xba FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_xslg",
            feature_type=FeatureType.NUMERICAL,
            description="Batter Expected Slugging (xSLG)",
            owner="player_tracking",
            tags=["mlb", "batter", "xslg", "statcast"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xslg') as xslg FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_pitcher_spin_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Average Spin Rate (RPM)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "spin_rate", "statcast"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.spin_rate_avg') as spin_rate FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_pitcher_horizontal_break",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Horizontal Break (inches)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "movement", "statcast"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.horizontal_break') as horizontal_break FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_pitcher_vertical_break",
            feature_type=FeatureType.NUMERICAL,
            description="Pitcher Vertical Break (inches)",
            owner="player_tracking",
            tags=["mlb", "pitcher", "movement", "statcast"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.vertical_break') as vertical_break FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_vs_lhp_woba",
            feature_type=FeatureType.NUMERICAL,
            description="Batter wOBA vs Left-Handed Pitching",
            owner="player_tracking",
            tags=["mlb", "batter", "platoon", "vs_lhp"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.woba_vs_lhp') as woba_vs_lhp FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_batter_vs_rhp_woba",
            feature_type=FeatureType.NUMERICAL,
            description="Batter wOBA vs Right-Handed Pitching",
            owner="player_tracking",
            tags=["mlb", "batter", "platoon", "vs_rhp"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.woba_vs_rhp') as woba_vs_rhp FROM player_tracking_profiles WHERE sport='baseball_mlb' AND position!='P'",
        ),
        FeatureDefinition(
            name="mlb_park_factor",
            feature_type=FeatureType.NUMERICAL,
            description="Stadium Park Factor (100 = neutral)",
            owner="player_tracking",
            tags=["mlb", "park_factor", "venue"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.park_factor') as park_factor FROM player_tracking_profiles WHERE sport='baseball_mlb'",
        ),
        FeatureDefinition(
            name="mlb_team_bullpen_fatigue",
            feature_type=FeatureType.NUMERICAL,
            description="Team bullpen innings last 3/5/7 days",
            owner="player_tracking",
            tags=["mlb", "bullpen", "fatigue", "team"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.bullpen_innings_3d') as bullpen_innings_3d FROM player_tracking_profiles WHERE sport='baseball_mlb'",
        ),
        
        # NHL Features
        FeatureDefinition(
            name="nhl_player_corsi_for_pct",
            feature_type=FeatureType.NUMERICAL,
            description="Player Corsi For% (5v5)",
            owner="player_tracking",
            tags=["nhl", "possession", "corsi", "5v5"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.corsi_for_pct') as corsi_for_pct FROM player_tracking_profiles WHERE sport='icehockey_nhl'",
        ),
        FeatureDefinition(
            name="nhl_player_expected_goals",
            feature_type=FeatureType.NUMERICAL,
            description="Player Expected Goals (xG)",
            owner="player_tracking",
            tags=["nhl", "xg", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.expected_goals') as expected_goals FROM player_tracking_profiles WHERE sport='icehockey_nhl'",
        ),
        FeatureDefinition(
            name="nhl_goalie_goals_saved_above_expected",
            feature_type=FeatureType.NUMERICAL,
            description="Goalie Goals Saved Above Expected (GSAx)",
            owner="player_tracking",
            tags=["nhl", "goalie", "gsax", "performance"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.goals_saved_above_expected') as goals_saved_above_expected FROM player_tracking_profiles WHERE sport='icehockey_nhl' AND position='G'",
        ),
        FeatureDefinition(
            name="nhl_player_shot_rate",
            feature_type=FeatureType.NUMERICAL,
            description="Player Shots per 60 (5v5)",
            owner="player_tracking",
            tags=["nhl", "shots", "volume"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.shots_per_60') as shots_per_60 FROM player_tracking_profiles WHERE sport='icehockey_nhl'",
        ),
        
        # Soccer Features
        FeatureDefinition(
            name="soccer_player_xg_per_90",
            feature_type=FeatureType.NUMERICAL,
            description="Player Expected Goals per 90 min",
            owner="player_tracking",
            tags=["soccer", "xg", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xg_per_90') as xg_per_90 FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_player_xa_per_90",
            feature_type=FeatureType.NUMERICAL,
            description="Player Expected Assists per 90 min",
            owner="player_tracking",
            tags=["soccer", "xa", "creativity"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.xa_per_90') as xa_per_90 FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_player_progressive_passes",
            feature_type=FeatureType.NUMERICAL,
            description="Player Progressive Passes per 90",
            owner="player_tracking",
            tags=["soccer", "passing", "progression"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.progressive_passes') as progressive_passes FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_team_xg_for_per_game",
            feature_type=FeatureType.NUMERICAL,
            description="Team xG For per game",
            owner="player_tracking",
            tags=["soccer", "team", "xg"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.team_xg_for_per_game') as team_xg_for_per_game FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_team_ppda",
            feature_type=FeatureType.NUMERICAL,
            description="Team PPDA (Passes Per Defensive Action)",
            owner="player_tracking",
            tags=["soccer", "ppda", "defense", "pressing"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.ppda') as ppda FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_team_high_press_success",
            feature_type=FeatureType.NUMERICAL,
            description="Team High Press Success Rate (%)",
            owner="player_tracking",
            tags=["soccer", "high_press", "pressing", "defense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.high_press_success') as high_press_success FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_team_set_piece_xg",
            feature_type=FeatureType.NUMERICAL,
            description="Team Set Piece Expected Goals per game",
            owner="player_tracking",
            tags=["soccer", "set_piece", "xg", "offense"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.set_piece_xg') as set_piece_xg FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        FeatureDefinition(
            name="soccer_team_buildup_xg",
            feature_type=FeatureType.NUMERICAL,
            description="Team Build-up Play Expected Goals per game",
            owner="player_tracking",
            tags=["soccer", "buildup", "xg", "offense", "progression"],
            source_tables=["player_tracking_profiles"],
            transformation_sql="SELECT player_id, json_extract(metrics_json, '$.buildup_xg') as buildup_xg FROM player_tracking_profiles WHERE sport='soccer'",
        ),
        
        # Universal Features (cross-sport)
        FeatureDefinition(
            name="player_recent_form_3g",
            feature_type=FeatureType.NUMERICAL,
            description="Recency-weighted performance last 3 games",
            owner="player_tracking",
            tags=["form", "recency", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_recent_form_5g",
            feature_type=FeatureType.NUMERICAL,
            description="Recency-weighted performance last 5 games",
            owner="player_tracking",
            tags=["form", "recency", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_recent_form_10g",
            feature_type=FeatureType.NUMERICAL,
            description="Recency-weighted performance last 10 games",
            owner="player_tracking",
            tags=["form", "recency", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_home_away_split",
            feature_type=FeatureType.NUMERICAL,
            description="Home vs Away performance differential",
            owner="player_tracking",
            tags=["split", "home_away", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_rest_days",
            feature_type=FeatureType.NUMERICAL,
            description="Days since last game",
            owner="player_tracking",
            tags=["rest", "schedule", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_vs_opponent_history",
            feature_type=FeatureType.NUMERICAL,
            description="Historical performance vs specific opponent",
            owner="player_tracking",
            tags=["matchup", "history", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        FeatureDefinition(
            name="player_venue_performance",
            feature_type=FeatureType.NUMERICAL,
            description="Performance at specific venue/stadium",
            owner="player_tracking",
            tags=["venue", "stadium", "universal"],
            source_tables=["player_tracking_profiles"],
        ),
        
        # Market Features
        FeatureDefinition(
            name="market_line_movement",
            feature_type=FeatureType.NUMERICAL,
            description="Line movement from open to current",
            owner="market_microstructure",
            tags=["market", "line_move", "clv"],
            source_tables=["odds_snapshots"],
        ),
        FeatureDefinition(
            name="market_sharp_action",
            feature_type=FeatureType.NUMERICAL,
            description="Sharp book action indicator",
            owner="market_microstructure",
            tags=["market", "sharp", "steam"],
            source_tables=["odds_snapshots"],
        ),
        FeatureDefinition(
            name="market_public_pct",
            feature_type=FeatureType.NUMERICAL,
            description="Public betting percentage on side",
            owner="market_microstructure",
            tags=["market", "public", "fade"],
            source_tables=["public_betting_pct"],
        ),
        FeatureDefinition(
            name="market_vig",
            feature_type=FeatureType.NUMERICAL,
            description="Market vigorish/overround",
            owner="market_microstructure",
            tags=["market", "vig", "efficiency"],
            source_tables=["odds_snapshots"],
        ),
        FeatureDefinition(
            name="market_clv",
            feature_type=FeatureType.NUMERICAL,
            description="Closing Line Value (CLV)",
            owner="market_microstructure",
            tags=["market", "clv", "edge"],
            source_tables=["odds_snapshots", "picks"],
        ),
    ]
    
    for feature in features:
        default_registry.register(feature)
    
    print(f"Registered {len(features)} core features")


# Auto-register core features on import
register_core_features()


async def create_feature_registry(redis_client=None) -> FeatureRegistry:
    """Create and initialize feature registry."""
    return FeatureRegistry(redis_client)