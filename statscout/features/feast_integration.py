"""
Feast Integration for Statscout Feature Store.
Bridges existing feature computation with Feast feature store.
"""

from __future__ import annotations
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from .store import (
    FeatureSpec, FeatureVector, FeatureRegistry,
    TeamFeatureComputer, PlayerFeatureComputer, GameFeatureComputer,
    FEATURE_REGISTRY
)
from .feast_adapter import FeastAdapter, FeastFeatureComputer, get_feast_adapter, get_feast_computer

logger = logging.getLogger(__name__)


class FeastIntegratedFeatureStore:
    """
    Unified feature store that combines existing SQLite-based computation
    with Feast for online serving and point-in-time correctness.
    """

    def __init__(
        self,
        db,
        cache=None,
        feast_repo_path: str = "/Users/malikoliver/statscout/feast_repo",
        redis_url: str = "redis://localhost:6379/0",
        use_feast_online: bool = True,
        use_feast_offline: bool = True,
    ):
        self.db = db
        self.cache = cache
        self.use_feast_online = use_feast_online
        self.use_feast_offline = use_feast_offline

        # Initialize Feast adapter
        self.feast_adapter = FeastAdapter(
            repo_path="/Users/malikoliver/statscout/feast_repo",
            redis_url=redis_url,
        )

        # Initialize Feast feature computer
        self.feast_computer = FeastFeatureComputer(db, cache, self.feast_adapter)

        # Legacy computers for fallback
        self.team_computer = TeamFeatureComputer(db, cache)
        self.player_computer = PlayerFeatureComputer(db, cache)
        self.game_computer = GameFeatureComputer(db, cache)

        # Feature registry
        self.registry = FEATURE_REGISTRY

        # Register all features
        self._register_all_features()

        # State
        self._feast_initialized = False
        self._fallback_mode = False

    def _register_all_features(self) -> None:
        """Register all feature specifications from existing registry."""
        # Team features
        team_features = [
            "off_rtg", "def_rtg", "pace", "home_win_pct", "away_win_pct",
            "last5_win_pct", "last10_win_pct", "streak",
            "venue_home_win_pct", "venue_away_win_pct",
            "net_rtg", "home_away_win_pct_diff", "form_trend",
        ]
        for fname in team_features:
            self.registry.register(FeatureSpec(
                name=fname,
                dtype="float",
                description=f"Team feature: {fname}",
                dependencies=[],
                freshness=timedelta(hours=24),
            ))

        # Player features
        player_features = [
            "usage_rate", "ts_pct", "rztgt_per_game",
            "PTS", "REB", "AST", "STL", "BLK",
            "FG_PCT", "FG3_PCT", "FT_PCT",
            "MIN", "USAGE", "TOV", "PF",
            "RZ_TGT", "RZ_TD", "RZ_REC",
        ]
        for fname in player_features:
            self.registry.register(FeatureSpec(
                name=fname,
                dtype="float",
                description=f"Player feature: {fname}",
                dependencies=[],
                freshness=timedelta(hours=24),
            ))

        # Game features
        game_features = [
            "wind_adjustment", "home_field_advantage",
            "injury_impact", "travel_fatigue",
            "rest_advantage", "matchup_history",
            "market_efficiency", "sharp_consensus",
        ]
        for fname in game_features:
            self.registry.register(FeatureSpec(
                name=fname,
                dtype="float",
                description=f"Game feature: {fname}",
                dependencies=[],
                freshness=timedelta(hours=12),
            ))

        logger.info(f"Registered {len(self.registry.get_all())} feature specifications")

    async def initialize(self) -> bool:
        """Initialize Feast adapter."""
        try:
            self._feast_initialized = await self.feast_adapter.initialize()
            if self._feast_initialized:
                logger.info("Feast integrated feature store initialized")
            else:
                logger.warning("Feast initialization failed, using fallback mode")
                self._fallback_mode = True
            return self._feast_initialized
        except Exception as e:
            logger.warning(f"Feast initialization failed: {e}")
            self._fallback_mode = True
            return False

    @property
    def is_feast_available(self) -> bool:
        return self._feast_initialized and not self._fallback_mode

    # ============================================================
    # ONLINE FEATURES (Serving)
    # ============================================================

    async def get_online_features(
        self,
        entity_type: str,
        entity_ids: List[str],
        feature_names: List[str],
        as_of: datetime = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get online features for real-time inference.
        Uses Feast for online serving if available, else falls back to SQLite.
        """
        as_of = as_of or datetime.utcnow()

        if entity_type == "team":
            return await self._get_team_features_online(entity_ids, feature_names, as_of)
        elif entity_type == "player":
            return await self._get_player_features_online(entity_ids, feature_names, as_of)
        elif entity_type == "game":
            return await self._get_game_features_online(entity_ids, feature_names, as_of)
        else:
            logger.warning(f"Unknown entity type: {entity_type}")
            return {eid: {} for eid in entity_ids}

    async def _get_team_features_online(
        self,
        team_ids: List[str],
        feature_names: List[str],
        as_of: datetime,
    ) -> Dict[str, Dict[str, Any]]:
        """Get team features using Feast online store if available."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_team_features(team_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast team features failed, falling back: {e}")

        # Fallback to legacy computer
        return await self.team_computer.compute(team_ids, as_of, feature_names)

    async def _get_player_features_online(
        self,
        player_ids: List[str],
        feature_names: List[str],
        as_of: datetime,
    ) -> Dict[str, Dict[str, Any]]:
        """Get player features using Feast online store if available."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_player_features(player_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast player features failed, falling back: {e}")

        # Fallback to legacy computer
        return await self.player_computer.compute(player_ids, as_of, feature_names)

    async def _get_game_features_online(
        self,
        game_ids: List[str],
        feature_names: List[str],
        as_of: datetime,
    ) -> Dict[str, Dict[str, Any]]:
        """Get game features using Feast online store if available."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_game_features(game_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast game features failed, falling back: {e}")

        # Fallback to legacy computer
        return await self.game_computer.compute(game_ids, as_of, feature_names)

    # ============================================================
    # OFFLINE FEATURES (Training)
    # ============================================================

    async def get_training_dataset(
        self,
        start_date: datetime,
        end_date: datetime,
        feature_service: str = "training",
    ) -> pd.DataFrame:
        """
        Get historical training dataset with point-in-time correctness.
        Uses Feast offline store for point-in-time correct feature joins.
        """
        if self.use_feast_offline and self.is_feast_available:
            try:
                return self.feast_adapter.get_training_data_from_db(
                    self.db, start_date, end_date, "training"
                )
            except Exception as e:
                logger.warning(f"Feast offline features failed: {e}")

        # Fallback: build training dataset from existing pipeline
        return await self._build_training_dataset_legacy(start_date, end_date)

    async def _build_training_dataset_legacy(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Build training dataset using legacy pipeline."""
        # Query settled picks
        query = """
            SELECT event_id, ts
            FROM picks
            WHERE result IN ('win', 'loss', 'push')
              AND ts BETWEEN ? AND ?
            ORDER BY ts
        """
        entity_df = pd.read_sql_query(
            query, self.db.connection,
            params=(start_date.timestamp(), end_date.timestamp())
        )

        if entity_df.empty:
            logger.warning("No training entities found in date range")
            return pd.DataFrame()

        # Convert ts to datetime for Feast
        entity_df['event_timestamp'] = pd.to_datetime(entity_df['ts'], unit='s')
        entity_df = entity_df.rename(columns={'event_id': 'event_id'})

        # For legacy, compute features per event
        features_list = []
        for _, row in entity_df.iterrows():
            game_id = row['event_id']
            as_of = pd.Timestamp(row['event_timestamp']).to_pydatetime()

            # Get features for this game
            game_features = await self._get_game_features_online(
                [game_id],
                ["wind_adjustment", "home_field_advantage", "injury_impact",
                 "travel_fatigue", "rest_advantage", "matchup_history",
                 "market_efficiency", "sharp_consensus"],
                as_of
            )

            # Get odds features
            odds_query = """
                SELECT market, outcome, price, point, book, last_update
                FROM odds_snapshots
                WHERE event_id = ? AND ts <= ?
                ORDER BY ts DESC
            """
            odds_rows = self.db.execute(odds_query, (game_id, as_of.timestamp())).fetchall()

            # Build feature row
            feature_row = {
                "event_id": game_id,
                "event_timestamp": as_of,
            }
            feature_row.update(game_features.get(game_id, {}))

            # Add odds features
            for odds in odds_rows:
                feature_row[f"odds_{odds['market']}_{odds['outcome']}_price"] = odds['price']
                feature_row[f"odds_{odds['market']}_{odds['outcome']}_point"] = odds['point']

            features_list.append(feature_row)

        return pd.DataFrame(features_list)

    # ============================================================
    # MATERIALIZATION
    # ============================================================

    async def materialize_features(self, end_date: datetime = None) -> bool:
        """Materialize features to online store."""
        if not self.is_feast_available:
            return False

        try:
            return self.feast_adapter.materialize_incremental(end_date)
        except Exception as e:
            logger.warning(f"Feast materialization failed: {e}")
            return False

    async def materialize_feature_view(self, feature_view: str, end_date: datetime = None) -> bool:
        """Materialize a specific feature view."""
        if not self.is_feast_available:
            return False

        try:
            return self.feast_adapter.materialize_single_feature_view(feature_view)
        except Exception as e:
            logger.warning(f"Feast materialization for {feature_view} failed: {e}")
            return False

    # ============================================================
    # PUSH UPDATES
    # ============================================================

    async def push_odds_update(
        self,
        event_id: str,
        book: str,
        market: str,
        outcome: str,
        price: int,
        point: float,
        last_update: float,
        commence_time: float,
    ) -> bool:
        """Push real-time odds update to Feast online store."""
        if not self.is_feast_available:
            return False

        return self.feast_adapter.push_odds_update(
            event_id, book, market, outcome, price, point,
            last_update, commence_time
        )

    # ============================================================
    # FEATURE COMPUTATION WITH FEAST FALLBACK
    # ============================================================

    async def compute_team_features(
        self,
        team_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute team features with Feast fallback."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_team_features(team_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast team features failed, falling back: {e}")

        return await self.team_computer.compute(team_ids, as_of, feature_names)

    async def compute_player_features(
        self,
        player_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute player features with Feast fallback."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_player_features(player_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast player features failed, falling back: {e}")

        return await self.player_computer.compute(player_ids, as_of, feature_names)

    async def compute_game_features(
        self,
        game_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute game features with Feast fallback."""
        if self.is_feast_available:
            try:
                return await self.feast_computer.compute_game_features(game_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast game features failed, falling back: {e}")

        return await self.game_computer.compute(game_ids, as_of, feature_names)

    async def get_training_dataset(
        self,
        start_date: datetime,
        end_date: datetime,
        feature_service: str = "training",
    ) -> pd.DataFrame:
        """Get training dataset with point-in-time correctness."""
        if self.use_feast_offline and self.is_feast_available:
            try:
                return self.feast_adapter.get_training_data_from_db(self.db, start_date, end_date, "training")
            except Exception as e:
                logger.warning(f"Feast offline features failed: {e}")

        return await self._build_training_dataset_legacy(start_date, end_date)


# ============================================================
# FACTORY
# ============================================================

_feast_integrated_store: Optional['FeastIntegratedFeatureStore'] = None


def get_feast_integrated_store(
    db,
    cache=None,
    feast_repo_path: str = "/Users/malikoliver/statscout/feast_repo",
    redis_url: str = "redis://localhost:6379/0",
    use_feast_online: bool = True,
    use_feast_offline: bool = True,
) -> 'FeastIntegratedFeatureStore':
    """Get or create global Feast integrated feature store."""
    global _feast_integrated_store
    if _feast_integrated_store is None:
        _feast_integrated_store = FeastIntegratedFeatureStore(
            db=db,
            cache=cache,
            feast_repo_path=feast_repo_path,
            redis_url=redis_url,
            use_feast_online=use_feast_online,
            use_feast_offline=use_feast_offline,
        )
    return _feast_integrated_store


async def initialize_feast_integrated_store(
    db,
    cache=None,
    feast_repo_path: str = "/Users/malikoliver/statscout/feast_repo",
    redis_url: str = "redis://localhost:6379/0",
    use_feast_online: bool = True,
    use_feast_offline: bool = True,
) -> 'FeastIntegratedFeatureStore':
    """Initialize Feast integrated feature store."""
    store = get_feast_integrated_store(db, cache, feast_repo_path, redis_url, True, True)
    await store.initialize()
    return store


# ============================================================
# BACKWARD COMPATIBILITY WRAPPER
# ============================================================

class FeastCompatibleFeatureCache:
    """
    Drop-in replacement for existing FeatureCache that adds Feast support.
    """

    def __init__(self, db, feast_store: 'FeastIntegratedFeatureStore' = None):
        self.db = db
        self.feast_store = feast_store
        self._legacy_cache = {}  # In-memory cache for legacy compatibility

    async def get(self, key: str) -> Optional[Any]:
        """Get from cache (legacy + Feast)."""
        # Try legacy cache first
        if key in self._legacy_cache:
            return self._legacy_cache[key]
        return None

    async def set(self, key: str, value: Any, ttl: int = 3600) -> None:
        """Set in cache."""
        self._legacy_cache[key] = value

    async def get_features(
        self,
        entity_type: str,
        entity_ids: List[str],
        feature_names: List[str],
        as_of: datetime = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get features with Feast integration."""
        # This would be called by the integrated store
        pass


def wrap_feature_store_with_feast(feature_store_class):
    """
    Decorator to wrap existing feature store with Feast integration.
    
    Usage:
        @wrap_feature_store_with_feast
        class MyFeatureStore:
            ...
    """
    def wrapper(*args, **kwargs):
        # Create integrated store
        db = kwargs.get('db') or args[0] if args else None
        if db:
            feast_store = get_feast_integrated_store(db)
            
            # Create instance of original class
            instance = feature_store_class(*args, **kwargs)
            
            # Add Feast integration
            instance.feast_store = get_feast_integrated_store(db)
            instance.use_feast = True
            
            # Wrap compute methods
            original_compute = getattr(instance, 'compute', None)
            if original_compute:
                async def feast_compute(*a, **kw):
                    if hasattr(instance, 'feast_store') and instance.feast_store.is_feast_available:
                        try:
                            # Try Feast first
                            return await instance.feast_store.compute_team_features(*a, **kw)
                        except Exception:
                            pass
                    # Fallback to original
                    return await original_compute(*a, **kw)
                instance.compute = feast_compute
            
            return instance
        return feature_store_class(*args, **kwargs)
    
    return wrapper