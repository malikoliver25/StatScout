"""
Feast Feature Store Adapter for Statscout.
Integrates Feast with existing feature computation pipeline.
"""

from __future__ import annotations
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


class FeastAdapter:
    """
    Adapter to bridge Statscout's feature pipeline with Feast.
    Handles both offline (training) and online (serving) feature retrieval.
    """

    def __init__(
        self,
        repo_path: str = "/Users/malikoliver/statscout/feast_repo",
        redis_url: str = "redis://localhost:6379/0",
    ):
        self.repo_path = Path(repo_path)
        self.redis_url = redis_url
        self._fs = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize Feast feature store."""
        try:
            from feast import FeatureStore
            self._fs = FeatureStore(repo_path=str(self.repo_path))
            self._initialized = True
            logger.info("Feast feature store initialized")
            return True
        except Exception as e:
            logger.warning(f"Feast initialization failed: {e}")
            return False

    @property
    def fs(self):
        if not self._initialized:
            self.initialize()
        return self._fs

    def is_available(self) -> bool:
        return self._initialized and self._fs is not None

    # ============================================================
    # OFFLINE FEATURES (Training)
    # ============================================================

    def get_training_data(
        self,
        entity_df: pd.DataFrame,
        feature_service: str = "training_feature_set",
    ) -> pd.DataFrame:
        """
        Get historical features for training with point-in-time correctness.
        
        Args:
            entity_df: DataFrame with columns [event_id, ts] (or entity_id, timestamp)
            feature_service: Name of feature service to use
            
        Returns:
            DataFrame with joined features, point-in-time correct
        """
        if not self.is_available():
            raise RuntimeError("Feast not initialized")

        from feast import FeatureStore
        fs = self.fs
        
        # Get feature service
        feature_svc = fs.get_feature_service(feature_service)
        
        # Retrieve historical features
        training_df = fs.get_historical_features(
            entity_df=entity_df,
            features=feature_svc,
        ).to_df()
        
        logger.info(f"Retrieved {len(training_df)} training rows with {len(training_df.columns)} features")
        return training_df

    def get_training_data_from_db(
        self,
        db,
        start_date: datetime,
        end_date: datetime,
        feature_service: str = "training_feature_set",
    ) -> pd.DataFrame:
        """
        Build entity_df from database picks and retrieve training features.
        """
        # Query settled picks for training
        query = """
            SELECT event_id as event_id, ts
            FROM picks
            WHERE result IN ('win', 'loss', 'push')
              AND ts BETWEEN ? AND ?
            ORDER BY ts
        """
        entity_df = pd.read_sql_query(query, db.connection, params=(start_date.timestamp(), end_date.timestamp()))
        
        if entity_df.empty:
            logger.warning("No training entities found in date range")
            return pd.DataFrame()
        
        # Convert ts to datetime for Feast
        entity_df['event_timestamp'] = pd.to_datetime(entity_df['ts'], unit='s')
        
        return self.get_training_data(entity_df, feature_service)

    # ============================================================
    # ONLINE FEATURES (Serving)
    # ============================================================

    def get_online_features(
        self,
        entity_rows: List[Dict],
        feature_service: str = "pregame_model_features",
    ) -> Dict[str, List]:
        """
        Get online features for real-time inference.
        
        Args:
            entity_rows: List of dicts with entity keys, e.g. 
                [{"event_id": "abc123"}, {"event_id": "def456"}]
            feature_service: Name of feature service to use
            
        Returns:
            Dict of feature_name -> list of values
        """
        if not self.is_available():
            raise RuntimeError("Feast not initialized")

        from feast import FeatureStore
        fs = self.fs
        
        feature_svc = fs.get_feature_service(feature_service)
        
        feature_vector = fs.get_online_features(
            entity_rows=entity_rows,
            features=feature_svc,
        )
        
        # Convert to dict of lists
        return feature_vector.to_dict()

    async def get_online_features_async(
        self,
        entity_rows: List[Dict],
        feature_service: str = "pregame_model_features",
    ) -> Dict[str, List]:
        """Async version for use in pipeline."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.get_online_features, entity_rows, feature_service)

    def push_odds_update(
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
        if not self.is_available():
            return False

        try:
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
                "vig": 0.0,
                "is_sharp": book.lower() in ("pinnacle", "circa", "betonline", "lowvig"),
                "created_at": datetime.utcnow().timestamp(),
            }])

            self.fs.push("odds_push", df)
            return True
        except Exception as e:
            logger.warning(f"Feast push failed: {e}")
            return False

    # ============================================================
    # MATERIALIZATION
    # ============================================================

    def materialize_incremental(self, end_date: datetime = None) -> bool:
        """Materialize features up to end_date (default: now)."""
        if not self.is_available():
            return False

        try:
            end = end_date or datetime.utcnow()
            start = end - timedelta(days=7)
            
            self.fs.materialize(start, end)
            logger.info(f"Feast materialization complete: {start} to {end}")
            return True
        except Exception as e:
            logger.warning(f"Feast materialization failed: {e}")
            return False

    def materialize_single_feature_view(self, feature_view: str, end_date: datetime = None) -> bool:
        """Materialize a single feature view."""
        if not self.is_available():
            return False

        try:
            end = end_date or datetime.utcnow()
            start = end - timedelta(days=1)
            
            self.fs.materialize(start, end, feature_views=[feature_view])
            logger.info(f"Feast materialization for {feature_view} complete")
            return True
        except Exception as e:
            logger.warning(f"Feast materialization for {feature_view} failed: {e}")
            return False


class FeastFeatureComputer:
    """
    Feast-backed feature computer that integrates with existing pipeline.
    Falls back to SQLite computation if Feast unavailable.
    """

    def __init__(
        self,
        db,
        cache=None,
        feast_adapter: Optional[FeastAdapter] = None,
    ):
        self.db = db
        self.cache = cache
        self.feast = feast_adapter or FeastAdapter()
        self._fallback_computers = {}

    def _get_fallback(self, computer_type: str):
        """Lazy-load fallback computer from existing pipeline."""
        if computer_type not in self._fallback_computers:
            from ..features.store import (
                TeamFeatureComputer, PlayerFeatureComputer, GameFeatureComputer
            )
            if computer_type == "team":
                self._fallback_computers[computer_type] = TeamFeatureComputer(self.db, self.cache)
            elif computer_type == "player":
                self._fallback_computers[computer_type] = PlayerFeatureComputer(self.db, self.cache)
            elif computer_type == "game":
                self._fallback_computers[computer_type] = GameFeatureComputer(self.db, self.cache)
        return self._fallback_computers.get(computer_type)

    async def compute_team_features(
        self,
        team_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute team features using Feast if available, else fallback."""
        # Try Feast online features first
        if self.feast.is_available() and len(feature_names) > 5:  # Use Feast for bulk
            try:
                entity_rows = [{"team_id": tid} for tid in team_ids]
                # Note: Would need team feature view in Feast
                # For now, fallback to SQLite
                pass
            except Exception as e:
                logger.debug(f"Feast team features failed, falling back: {e}")

        # Fallback to existing computer
        fallback = self._get_fallback("team")
        if fallback:
            return await fallback.compute(team_ids, as_of, feature_names)
        
        return {tid: {} for tid in team_ids}

    async def compute_player_features(
        self,
        player_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute player features with Feast fallback."""
        fallback = self._get_fallback("player")
        if fallback:
            return await fallback.compute(player_ids, as_of, feature_names)
        return {pid: {} for pid in player_ids}

    async def compute_game_features(
        self,
        game_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute game features with Feast fallback."""
        # Try Feast for pregame features
        if self.feast.is_available():
            try:
                entity_rows = [{"event_id": gid} for gid in game_ids]
                features = await self.feast.get_online_features_async(
                    entity_rows, "pregame_model_features"
                )
                # Reorganize to per-game dict
                results = {}
                for i, gid in enumerate(game_ids):
                    results[gid] = {k: v[i] for k, v in features.items() 
                                   if k in feature_names}
                return results
            except Exception as e:
                logger.debug(f"Feast game features failed: {e}")

        fallback = self._get_fallback("game")
        if fallback:
            return await fallback.compute(game_ids, as_of, feature_names)
        
        return {gid: {} for gid in game_ids}

    async def get_training_dataset(
        self,
        db,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """Get full training dataset from Feast offline store."""
        if not self.feast.is_available():
            logger.warning("Feast not available for training data")
            return pd.DataFrame()

        return self.feast.get_training_data_from_db(db, start_date, end_date)


# ============================================================
# FACTORY & HELPERS
# ============================================================

_feast_adapter: Optional[FeastAdapter] = None
_feast_computer: Optional[FeastFeatureComputer] = None


def get_feast_adapter(
    repo_path: str = "/Users/malikoliver/statscout/feast_repo",
    redis_url: str = "redis://localhost:6379/0",
) -> FeastAdapter:
    """Get or create global Feast adapter."""
    global _feast_adapter
    if _feast_adapter is None:
        _feast_adapter = FeastAdapter(repo_path, redis_url)
    return _feast_adapter


def get_feast_computer(
    db,
    cache=None,
    feast_adapter: Optional[FeastAdapter] = None,
) -> FeastFeatureComputer:
    """Get or create global Feast feature computer."""
    global _feast_computer
    if _feast_computer is None:
        adapter = feast_adapter or get_feast_adapter()
        _feast_computer = FeastFeatureComputer(db, cache, adapter)
    return _feast_computer


def initialize_feast(
    repo_path: str = "/Users/malikoliver/statscout/feast_repo",
    redis_url: str = "redis://localhost:6379/0",
) -> bool:
    """Initialize Feast feature store globally."""
    adapter = get_feast_adapter(repo_path, redis_url)
    return adapter.initialize()


# ============================================================
# INTEGRATION WITH EXISTING PIPELINE
# ============================================================

def wrap_feature_computer_with_feast(computer_fn):
    """
    Decorator to wrap existing feature computer with Feast fallback.
    Usage:
        @wrap_feature_computer_with_feast
        async def compute_team_features(...):
            ...
    """
    async def wrapper(*args, **kwargs):
        feast_computer = get_feast_computer(kwargs.get('db') or args[0] if args else None)
        
        # Try Feast first for bulk operations
        if hasattr(feast_computer, f"compute_{kwargs.get('entity_type', 'team')}_features"):
            try:
                return await getattr(feast_computer, f"compute_{kwargs.get('entity_type', 'team')}_features")(
                    *args, **kwargs
                )
            except Exception as e:
                logger.debug(f"Feast failed, using original: {e}")
        
        # Fallback to original
        return await computer_fn(*args, **kwargs)
    
    return wrapper