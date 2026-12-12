"""
Feast-Integrated Feature Store for Statscout.
Drop-in replacement for existing features/store.py with Feast integration.
"""

from __future__ import annotations
import asyncio
import logging
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union, Callable
from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd
import numpy as np
from contextlib import asynccontextmanager

import logging
logger = logging.getLogger(__name__)


# ============================================================
# ORIGINAL CLASSES (kept for backward compatibility)
# ============================================================

@dataclass
class FeatureSpec:
    """Specification for a feature."""
    name: str
    dtype: str  # 'float', 'int', 'bool', 'category', 'embedding'
    description: str
    default: Any = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    categories: Optional[List[str]] = None
    computation: Optional[str] = None  # SQL or Python expression
    dependencies: List[str] = field(default_factory=list)  # Other features this depends on
    freshness: timedelta = timedelta(hours=24)  # Max age before recompute


@dataclass
class FeatureVector:
    """Point-in-time feature vector for an entity."""
    entity_id: str
    entity_type: str  # 'team', 'player', 'game', 'market'
    as_of: datetime
    features: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    computed_at: datetime = field(default_factory=datetime.utcnow)
    version: str = "1.0"


class FeatureRegistry:
    """Registry of all feature specifications."""
    
    def __init__(self):
        self._specs: Dict[str, FeatureSpec] = {}
        self._by_entity_type: Dict[str, List[str]] = {}
    
    def register(self, spec: FeatureSpec) -> None:
        if spec.name in self._specs:
            logger.warning(f"Feature {spec.name} already registered, overwriting")
        self._specs[spec.name] = spec
        
        if spec.dependencies:
            for dep in spec.dependencies:
                if dep not in self._specs:
                    logger.warning(f"Feature {spec.name} depends on unregistered feature: {dep}")
        
        # Track by entity type (inferred from name prefix)
        entity_type = spec.name.split('_')[0] if '_' in spec.name else 'unknown'
        if entity_type not in self._by_entity_type:
            self._by_entity_type[entity_type] = []
        self._by_entity_type[entity_type].append(spec.name)
    
    def get(self, name: str) -> Optional[FeatureSpec]:
        return self._specs.get(name)
    
    def get_for_entity_type(self, entity_type: str) -> List[FeatureSpec]:
        names = self._by_entity_type.get(entity_type, [])
        return [self._specs[n] for n in names if n in self._specs]
    
    def get_all(self) -> List[FeatureSpec]:
        return list(self._specs.values())
    
    def validate_dependencies(self) -> List[str]:
        """Check for circular dependencies."""
        visited = set()
        path = set()
        errors = []
        
        def visit(name: str):
            if name in path:
                errors.append(f"Circular dependency detected: {' -> '.join(list(path) + [name])}")
                return
            if name in visited:
                return
            path.add(name)
            visited.add(name)
            
            spec = self._specs.get(name)
            if spec:
                for dep in spec.dependencies:
                    visit(dep)
            path.remove(name)
        
        for name in self._specs:
            visit(name)
        
        return errors


# Global registry
FEATURE_REGISTRY = FeatureRegistry()


# ============================================================
# FEAST INTEGRATION
# ============================================================

try:
    from .feast_integration import FeastIntegratedFeatureStore, get_feast_integrated_store, initialize_feast_integrated_store
    FEAST_AVAILABLE = True
except ImportError:
    FEAST_AVAILABLE = False
    logger.warning("Feast integration not available")


# ============================================================
# FEATURE COMPUTATION ENGINE
# ============================================================

class FeatureComputer(ABC):
    """Abstract base class for feature computation."""
    
    @abstractmethod
    async def compute(
        self,
        entity_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute features for entities as of a point in time."""
        pass
    
    @abstractmethod
    async def compute_batch(
        self,
        entity_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
        batch_size: int = 100,
    ) -> Dict[str, Dict[str, Any]]:
        """Compute features in batches."""
        pass


class TeamFeatureComputer:
    """Compute team-level features."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        team_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute team features."""
        results = {}
        
        # Batch fetch from DB
        team_placeholders = ','.join(['?'] * len(team_ids))
        query = f"""
            SELECT team_id, name, sport, 
                   off_rtg, def_rtg, pace,
                   home_win_pct, away_win_pct,
                   last5_win_pct, last10_win_pct,
                   streak, venue_home_win_pct, venue_away_win_pct
            FROM team_ratings
            WHERE team_id IN ({team_placeholders})
              AND as_of_date <= ?
            ORDER BY as_of_date DESC
        """
        
        params = team_ids + [as_of.date().isoformat()]
        rows = self.db.execute(query, params).fetchall()
        
        # Group by team_id, take latest
        team_data = {}
        for row in rows:
            if row['team_id'] not in team_data:
                team_data[row['team_id']] = dict(row)
        
        # Compute derived features
        for team_id in team_ids:
            data = team_data.get(team_id, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'net_rtg':
                    features[fname] = data.get('off_rtg', 0) - data.get('def_rtg', 0)
                elif fname == 'home_away_win_pct_diff':
                    features[fname] = data.get('home_win_pct', 0.5) - data.get('away_win_pct', 0.5)
                elif fname == 'form_trend':
                    features[fname] = data.get('last5_win_pct', 0.5) - data.get('last10_win_pct', 0.5)
                elif fname in data:
                    features[fname] = data[fname]
                else:
                    features[fname] = 0.0
            
            results[team_id] = features
        
        return results


class PlayerFeatureComputer:
    """Compute player-level features."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        player_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute player features."""
        results = {}
        
        # Fetch from player_stats table
        player_placeholders = ','.join(['?'] * len(player_ids))
        query = f"""
            SELECT player_id, sport, PTS, REB, AST, STL, BLK,
                   FG_PCT, FG3_PCT, FT_PCT,
                   MIN, USAGE, TOV, PF,
                   RZ_TGT, RZ_TD, RZ_REC
            FROM player_stats
            WHERE player_id IN ({player_placeholders})
              AND season = (
                  SELECT MAX(season) FROM player_stats 
                  WHERE player_id = player_stats.player_id
              )
        """
        
        rows = self.db.execute(query, player_ids).fetchall()
        player_data = {row['player_id']: dict(row) for row in rows}
        
        for pid in player_ids:
            data = player_data.get(pid, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'usage_rate':
                    features[fname] = data.get('USAGE', 0.0)
                elif fname == 'ts_pct':
                    features[fname] = data.get('FG_PCT', 0.0)  # placeholder
                elif fname == 'rztgt_per_game':
                    features[fname] = data.get('RZ_TGT', 0.0)
                elif fname in data:
                    features[fname] = data.get(fname, 0.0)
                else:
                    features[fname] = 0.0
            
            results[pid] = features
        
        return results


class GameFeatureComputer:
    """Compute game-level features from market data and context."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        game_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute game-level features."""
        results = {}
        
        # Fetch market data, weather, injuries, etc.
        game_placeholders = ','.join(['?'] * len(game_ids))
        query = f"""
            SELECT g.*, 
                   w.wind_mph, w.temp, w.precip,
                   i.injury_count,
                   o.open_price, o.open_point
            FROM games g
            LEFT JOIN weather w ON g.event_id = w.event_id
            LEFT JOIN injuries i ON g.event_id = i.event_id
            LEFT JOIN opening_lines o ON g.event_id = o.event_id
            WHERE g.id IN ({game_placeholders})
        """
        
        rows = self.db.execute(query, game_ids).fetchall()
        game_data = {row['id']: dict(row) for row in rows}
        
        for gid in game_ids:
            data = game_data.get(gid, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'wind_adjustment':
                    wind = data.get('wind_mph', 0)
                    features[fname] = -0.5 * wind if wind > 15 else 0.0
                elif fname == 'home_field_advantage':
                    features[fname] = 2.5  # Default HFA
                elif fname == 'injury_impact':
                    features[fname] = -0.5 * data.get('injury_count', 0)
                elif fname == 'travel_fatigue':
                    features[fname] = 0.0  # Placeholder
                elif fname == 'rest_advantage':
                    features[fname] = 0.0  # Placeholder
                elif fname == 'matchup_history':
                    features[fname] = 0.0  # Placeholder
                elif fname == 'market_efficiency':
                    features[fname] = 0.0  # Placeholder
                elif fname == 'sharp_consensus':
                    features[fname] = 0.0  # Placeholder
                elif fname in data:
                    features[fname] = data[fname]
                else:
                    features[fname] = 0.0
            
            results[gid] = features
        
        return results


# ============================================================
# FEATURE CACHE
# ============================================================

class FeatureCache:
    """Cache for computed features with TTL."""
    
    def __init__(self, db, default_ttl: timedelta = timedelta(hours=1)):
        self.db = db
        self.default_ttl = default_ttl
        self._memory_cache: Dict[str, Tuple[Any, float]] = {}  # key -> (value, expiry)
        self._db_cache_prefix = "feature_cache_"
    
    def _make_key(self, entity_type: str, entity_id: str, feature_names: List[str], as_of: datetime) -> str:
        """Generate cache key."""
        feature_hash = hashlib.md5('|'.join(sorted(feature_names)).encode()).hexdigest()[:8]
        return f"{self._db_cache_prefix}{entity_type}:{entity_id}:{feature_hash}:{as_of.date().isoformat()}"
    
    async def get(self, key: str) -> Optional[Any]:
        """Get from memory cache first, then DB."""
        # Memory cache
        if key in self._memory_cache:
            value, expiry = self._memory_cache[key]
            if time.time() < expiry:
                return value
            else:
                del self._memory_cache[key]
        
        # DB cache
        try:
            row = self.db.execute(
                "SELECT payload FROM fetch_cache WHERE k = ?", (key,)
            ).fetchone()
            if row:
                payload = pickle.loads(row['payload'])
                if payload['expiry'] > time.time():
                    self._memory_cache[key] = (payload['value'], payload['expiry'])
                    return payload['value']
        except Exception:
            pass
        
        return None
    
    async def set(self, key: str, value: Any, ttl: timedelta = None) -> None:
        """Set in cache."""
        ttl = ttl or self.default_ttl
        expiry = time.time() + ttl.total_seconds()
        
        # Memory cache
        self._memory_cache[key] = (value, expiry)
        
        # DB cache
        try:
            payload = pickle.dumps({'value': value, 'expiry': expiry})
            self.db.execute(
                "INSERT OR REPLACE INTO fetch_cache (k, ts, payload) VALUES (?, ?, ?)",
                (key, time.time(), payload)
            )
            self.db.commit()
        except Exception:
            pass
    
    async def get_or_compute(
        self,
        entity_type: str,
        entity_ids: List[str],
        feature_names: List[str],
        as_of: datetime,
        computer: Callable,
        ttl: timedelta = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get from cache or compute if missing."""
        results = {}
        missing_ids = []
        
        # Check cache for each entity
        for eid in entity_ids:
            key = self._make_key(entity_type, eid, feature_names, as_of)
            cached = await self.get(key)
            if cached is not None:
                results[eid] = cached
            else:
                missing_ids.append(eid)
        
        # Compute missing
        if missing_ids:
            computed = await computer(missing_ids, as_of, feature_names)
            results.update(computed)
            
            # Cache results
            for eid, features in computed.items():
                key = self._make_key(entity_type, eid, feature_names, as_of)
                await self.set(key, features)
        
        return results


# ============================================================
# FEAST INTEGRATION (Optional)
# ============================================================

class FeastEnabledFeatureStore:
    """
    Feature store with optional Feast integration.
    Automatically uses Feast if available, falls back to SQLite.
    """
    
    def __init__(self, db, cache=None):
        self.db = db
        self.cache = FeatureCache(db) if cache is None else cache
        
        # Legacy computers
        self.team_computer = TeamFeatureComputer(db, self.cache)
        self.player_computer = PlayerFeatureComputer(db, self.cache)
        self.game_computer = GameFeatureComputer(db, self.cache)
        
        # Feast integration
        self._feast_store = None
        self._feast_available = False
        self._use_feast = True
        self._initialized = False
    
    async def initialize(self, use_feast: bool = True) -> bool:
        """Initialize feature store with optional Feast."""
        self._use_feast = use_feast
        
        if self._use_feast:
            try:
                from .feast_integration import initialize_feast_integrated_store
                self._feast_store = await initialize_feast_integrated_store(self.db)
                self._feast_available = self._feast_store.is_feast_available
                if self._feast_available:
                    logger.info("Feast-enabled feature store initialized")
                    return True
                else:
                    logger.warning("Feast not available, using legacy mode")
            except Exception as e:
                logger.warning(f"Feast initialization failed: {e}")
        
        self._use_feast = False
        self._initialized = True
        return True
    
    @property
    def use_feast(self) -> bool:
        return self._use_feast and hasattr(self, '_feast_store') and self._feast_store is not None
    
    async def compute_team_features(
        self,
        team_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute team features with Feast fallback."""
        if self.use_feast:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_team_features(team_ids, as_of, feature_names)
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
        if self.use_feast:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_player_features(player_ids, as_of, feature_names)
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
        if self.use_feast:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_game_features(game_ids, as_of, feature_names)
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
        if self.use_feast:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.get_training_dataset(start_date, end_date)
            except Exception as e:
                logger.debug(f"Feast training data failed, falling back: {e}")
        
        # Legacy fallback
        return await self._build_training_legacy(start_date, end_date)
    
    async def _build_training_legacy(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Legacy training dataset construction."""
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
            return pd.DataFrame()
        
        entity_df['event_timestamp'] = pd.to_datetime(entity_df['ts'], unit='s')
        
        features_list = []
        for _, row in entity_df.iterrows():
            game_id = row['event_id']
            as_of = pd.Timestamp(row['event_timestamp']).to_pydatetime()
            
            game_features = await self.compute_game_features(
                [game_id],
                as_of,
                ["wind_adjustment", "home_field_advantage", "injury_impact",
                 "travel_fatigue", "rest_advantage", "matchup_history",
                 "market_efficiency", "sharp_consensus"]
            )
            
            feature_row = {
                "event_id": game_id,
                "event_timestamp": as_of,
            }
            feature_row.update(game_features.get(game_id, {}))
            features_list.append(feature_row)
        
        return pd.DataFrame(features_list)
    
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
        """Push real-time odds update."""
        try:
            from .feast_integration import get_feast_integrated_store
            feast_store = get_feast_integrated_store(self.db)
            if feast_store.is_feast_available:
                return await feast_store.push_odds_update(
                    event_id, book, market, outcome, price, point,
                    last_update, commence_time
                )
        except Exception:
            pass
        return False


# ============================================================
# FACTORY & BACKWARD COMPATIBILITY
# ============================================================

class FeatureStore:
    """
    Unified feature store with optional Feast integration.
    Maintains full backward compatibility with existing code.
    """
    
    def __init__(self, db, cache=None, use_feast: bool = True):
        self.db = db
        self.cache = FeatureCache(db) if cache is None else cache
        
        # Legacy computers (always available)
        self.team_computer = TeamFeatureComputer(db, self.cache)
        self.player_computer = PlayerFeatureComputer(db, self.cache)
        self.game_computer = GameFeatureComputer(db, self.cache)
        
        # Feast integration
        self._use_feast = True
        self._feast_initialized = False
    
    async def initialize(self, use_feast: bool = True) -> bool:
        """Initialize feature store."""
        if not self._initialized:
            if use_feast:
                try:
                    from .feast_integration import initialize_feast_integrated_store
                    self._feast_store = await initialize_feast_integrated_store(self.db)
                    self._feast_available = self._feast_store.is_feast_available
                    self._feast_initialized = True
                    logger.info(f"Feature store initialized (Feast: {self._feast_available})")
                except Exception as e:
                    logger.warning(f"Feast initialization failed: {e}")
            self._initialized = True
        return True
    
    @property
    def is_feast_available(self) -> bool:
        return getattr(self, '_feast_available', False)
    
    # --- Team Features ---
    async def compute_team_features(
        self, team_ids: List[str], as_of: datetime, feature_names: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        if self.is_feast_available:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_team_features(team_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast team features failed: {e}")
        return await TeamFeatureComputer(self.db, self.cache).compute(team_ids, as_of, feature_names)
    
    # --- Player Features ---
    async def compute_player_features(
        self, player_ids: List[str], as_of: datetime, feature_names: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        if self._feast_available:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_player_features(player_ids, feature_names, datetime.utcnow())
            except Exception as e:
                logger.debug(f"Feast player features failed: {e}")
        return await PlayerFeatureComputer(self.db, self.cache).compute(player_ids, as_of, feature_names)
    
    # --- Game Features ---
    async def compute_game_features(
        self, game_ids: List[str], as_of: datetime, feature_names: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        if self.is_feast_available:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.compute_game_features(game_ids, as_of, feature_names)
            except Exception as e:
                logger.debug(f"Feast game features failed: {e}")
        return await GameFeatureComputer(self.db, self.cache).compute(game_ids, as_of, feature_names)
    
    # --- Training Data ---
    async def get_training_dataset(
        self, start_date: datetime, end_date: datetime, feature_service: str = "training"
    ) -> pd.DataFrame:
        if self.is_feast_available:
            try:
                from .feast_integration import get_feast_integrated_store
                feast_store = get_feast_integrated_store(self.db)
                if feast_store.is_feast_available:
                    return await feast_store.get_training_dataset(start_date, end_date)
            except Exception as e:
                logger.debug(f"Feast training data failed: {e}")
        
        # Legacy fallback
        return await self._build_training_legacy(start_date, end_date)
    
    async def _build_training_legacy(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Legacy training dataset construction."""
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
            return pd.DataFrame()
        
        entity_df['event_timestamp'] = pd.to_datetime(entity_df['ts'], unit='s')
        
        features_list = []
        for _, row in entity_df.iterrows():
            game_id = row['event_id']
            as_of = pd.Timestamp(row['event_timestamp']).to_pydatetime()
            
            game_features = await self.compute_game_features(
                [game_id],
                as_of,
                ["wind_adjustment", "home_field_advantage", "injury_impact",
                 "travel_fatigue", "rest_advantage", "matchup_history",
                 "market_efficiency", "sharp_consensus"]
            )
            
            feature_row = {
                "event_id": game_id,
                "event_timestamp": as_of,
            }
            feature_row.update(game_features.get(game_id, {}))
            features_list.append(feature_row)
        
        return pd.DataFrame(features_list)
    
    # --- Push Updates ---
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
        """Push real-time odds update to Feast."""
        try:
            from .feast_integration import get_feast_integrated_store
            feast_store = get_feast_integrated_store(self.db)
            if feast_store.is_feast_available:
                return await feast_store.push_odds_update(
                    event_id, book, market, outcome, price, point,
                    last_update, commence_time
                )
        except Exception:
            pass
        return False
    
    # --- Legacy Computers (for direct access) ---
    @property
    def team_computer(self):
        if not hasattr(self, '_team_computer'):
            self._team_computer = TeamFeatureComputer(self.db, self.cache)
        return self._team_computer
    
    @property
    def player_computer(self):
        if not hasattr(self, '_player_computer'):
            self._player_computer = PlayerFeatureComputer(self.db, self.cache)
        return self._player_computer
    
    @property
    def game_computer(self):
        if not hasattr(self, '_game_computer'):
            self._game_computer = GameFeatureComputer(self.db, self.cache)
        return self._game_computer


# ============================================================
# FACTORY
# ============================================================

_feature_store: Optional['FeatureStore'] = None


def get_feature_store(
    db,
    cache=None,
    use_feast: bool = True,
) -> 'FeatureStore':
    """Get or create global feature store."""
    global _feature_store
    if _feature_store is None:
        _feature_store = FeatureStore(db, cache)
        # Note: async initialize must be called separately
    return _feature_store


async def initialize_feature_store(
    db,
    cache=None,
    use_feast: bool = True,
) -> 'FeatureStore':
    """Initialize feature store."""
    store = FeatureStore(db, cache)
    await store.initialize(use_feast=True)
    return store