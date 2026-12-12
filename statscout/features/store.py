"""
Feature store for point-in-time correct feature computation.
Eliminates train/serve skew by ensuring consistent feature computation
between training and serving.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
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
        # Simple cycle detection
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


# --- Feature Computation Engine ---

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
        # Batch fetch from DB
        placeholders = ','.join(['?'] * len(team_ids))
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
        placeholders = ','.join(['?'] * len(player_ids))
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
        placeholders = ','.join(['?'] * len(game_ids))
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
                    features[fname] = -0.04 if wind >= 15 else 0.0
                elif fname == 'indoor':
                    features[fname] = 1.0 if data.get('indoor') else 0.0
                elif fname == 'injury_count':
                    features[fname] = data.get('injury_count', 0)
                elif fname == 'line_movement':
                    open_p = data.get('open_price')
                    curr_p = data.get('price')
                    if open_p and curr_p:
                        features[fname] = (curr_p - open_p) / 100.0
                    else:
                        features[fname] = 0.0
                elif fname in data:
                    features[fname] = data[fname]
                else:
                    features[fname] = 0.0
            
            results[gid] = features
        
        return results


class MarketFeatureComputer:
    """Compute market-level features (odds, line movement, etc.)."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        market_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute market-level features."""
        results = {}
        
        # Fetch market data
        placeholders = ','.join(['?'] * len(market_ids))
        query = f"""
            SELECT m.*,
                   o.open_price, o.open_point,
                   l.price as latest_price, l.point as latest_point
            FROM markets m
            LEFT JOIN opening_lines o ON m.id = o.market_id
            LEFT JOIN latest_lines l ON m.id = l.market_id
            WHERE m.id IN ({market_placeholders})
        """
        
        rows = self.db.execute(query, market_ids).fetchall()
        market_data = {row['id']: dict(row) for row in rows}
        
        for mid in market_ids:
            data = market_data.get(mid, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'line_movement':
                    open_p = data.get('open_price')
                    curr_p = data.get('latest_price')
                    if open_p and curr_p:
                        features[fname] = (curr_p - open_p) / 100.0
                    else:
                        features[fname] = 0.0
                elif fname == 'odds_spread':
                    # Price spread across books
                    features[fname] = 0.0  # placeholder
                elif fname in data:
                    features[fname] = data[fname]
                else:
                    features[fname] = 0.0
            
            results[mid] = features
        
        return results


# --- Feature Cache ---

class FeatureCache:
    """Multi-level cache for features with TTL and invalidation."""
    
    def __init__(
        self,
        db,
        l1_max_size: int = 10000,  # In-memory
        l2_ttl_hours: int = 24,    # SQLite TTL
        enable_l2: bool = True,
    ):
        self.db = db
        self.l1_cache: Dict[str, Tuple[Any, float]] = {}  # value, timestamp
        self.l1_max_size = l1_max_size
        self.l2_ttl = timedelta(hours=l2_ttl_hours)
        self.enable_l2 = enable_l2
        self._lru_order: List[str] = []
        
        if enable_l2:
            self._init_l2()
    
    def _init_l2(self):
        """Initialize L2 persistent cache table."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS feature_cache (
                key TEXT PRIMARY KEY,
                value BLOB NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                version TEXT DEFAULT '1.0'
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_feature_cache_expires ON feature_cache(expires_at)")
        self.db.commit()
    
    def _make_key(self, entity_type: str, entity_id: str, feature_names: List[str], as_of: datetime) -> str:
        """Create deterministic cache key."""
        key_parts = [
            entity_type,
            entity_id,
            ','.join(sorted(feature_names)),
            as_of.date().isoformat(),
            as_of.hour,  # Hourly granularity
        ]
        key_str = '|'.join(str(p) for p in key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()[:32]
    
    def get(
        self,
        entity_type: str,
        entity_id: str,
        feature_names: List[str],
        as_of: datetime,
    ) -> Optional[Dict[str, Any]]:
        """Get features from cache (L1 then L2)."""
        key = self._make_key(entity_type, entity_id, feature_names, as_of)
        
        # L1 check
        if key in self.l1_cache:
            value, ts = self.l1_cache[key]
            if time.time() - ts < 3600:  # 1 hour L1 TTL
                self._touch_lru(key)
                return value
            else:
                del self.l1_cache[key]
        
        # L2 check
        if self.enable_l2:
            try:
                row = self.db.execute(
                    "SELECT value FROM feature_cache WHERE key = ? AND expires_at > ?",
                    (key, time.time())
                ).fetchone()
                if row:
                    value = pickle.loads(row['value'])
                    self._set_l1(key, value)
                    return value
            except Exception:
                pass
        
        return None
    
    def set(
        self,
        entity_type: str,
        entity_id: str,
        feature_names: List[str],
        as_of: datetime,
        value: Dict[str, Any],
    ) -> None:
        """Set features in cache (L1 and L2)."""
        key = self._make_key(entity_type, entity_id, feature_names, as_of)
        
        # L1
        self._set_l1(key, value)
        
        # L2
        if self.enable_l2:
            try:
                expires = time.time() + self.l2_ttl.total_seconds()
                self.db.execute(
                    "INSERT OR REPLACE INTO feature_cache (key, value, created_at, expires_at, version) VALUES (?, ?, ?, ?, ?)",
                    (key, pickle.dumps(value), time.time(), expires, "1.0")
                )
                self.db.commit()
            except Exception as e:
                logger.warning(f"L2 cache write failed: {e}")
    
    def _set_l1(self, key: str, value: Dict) -> None:
        """Set in L1 with LRU eviction."""
        if len(self.l1_cache) >= self.l1_max_size and key not in self.l1_cache:
            # Evict LRU
            if self._lru_order:
                lru_key = self._lru_order.pop(0)
                self.l1_cache.pop(lru_key, None)
        
        self.l1_cache[key] = (value, time.time())
        self._touch_lru(key)
    
    def _touch_lru(self, key: str):
        if key in self._lru_order:
            self._lru_order.remove(key)
        self._lru_order.append(key)
    
    def invalidate(self, entity_type: str, entity_id: str) -> None:
        """Invalidate all cached features for an entity."""
        prefix = f"{entity_type}|{entity_id}|"
        
        # L1
        to_delete = [k for k in self.l1_cache if k.startswith(prefix)]
        for k in to_delete:
            del self.l1_cache[k]
            if k in self._lru_order:
                self._lru_order.remove(k)
        
        # L2
        if self.enable_l2:
            try:
                self.db.execute(
                    "DELETE FROM feature_cache WHERE key LIKE ?",
                    (f"{prefix}%",)
                )
                self.db.commit()
            except Exception:
                pass
    
    def clear_expired(self) -> int:
        """Clear expired L2 entries."""
        if not self.enable_l2:
            return 0
        try:
            cursor = self.db.execute(
                "DELETE FROM feature_cache WHERE expires_at <= ?",
                (time.time(),)
            )
            self.db.commit()
            return cursor.rowcount
        except Exception:
            return 0


# --- Feature Store ---

class FeatureStore:
    """Central feature store coordinating all feature computation and caching."""
    
    def __init__(self, db):
        self.db = db
        self.cache = FeatureCache(db)
        self.registry = FEATURE_REGISTRY
        
        # Initialize computers
        self.team_computer = TeamFeatureComputer(db, self.cache)
        self.player_computer = PlayerFeatureComputer(db, self.cache)
        self.game_computer = GameFeatureComputer(db, self.cache)
        self.market_computer = MarketFeatureComputer(db, self.cache)
        
        self.computers = {
            'team': self.team_computer,
            'player': self.player_computer,
            'game': self.game_computer,
            'market': self.market_computer,
        }
    
    async def get_features(
        self,
        entity_type: str,
        entity_ids: List[str],
        feature_names: List[str],
        as_of: Optional[datetime] = None,
        use_cache: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Get features for entities, using cache when possible."""
        as_of = as_of or datetime.utcnow()
        results = {}
        missing = []
        missing_ids = []
        
        if use_cache:
            for eid in entity_ids:
                cached = self.cache.get('team', eid, feature_names, as_of)
                if cached is not None:
                    results[eid] = cached
                else:
                    missing_ids.append(eid)
        else:
            missing_ids = entity_ids
        
        # Compute missing
        if missing_ids:
            computer = self.computers.get(entity_type)
            if computer:
                computed = await computer.compute(missing_ids, as_of, feature_names)
                for eid, features in computed.items():
                    results[eid] = features
                    if use_cache:
                        self.cache.set('team', eid, feature_names, as_of, features)
        
        return results
    
    async def get_team_features(
        self,
        team_ids: List[str],
        feature_names: List[str] = None,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get team features with defaults."""
        if feature_names is None:
            feature_names = [
                'off_rtg', 'def_rtg', 'pace', 'net_rtg',
                'home_win_pct', 'away_win_pct',
                'last5_win_pct', 'last10_win_pct',
                'net_rtg', 'home_away_win_pct_diff', 'form_trend',
            ]
        return await self.get_features('team', team_ids, feature_names, as_of)
    
    async def get_player_features(
        self,
        player_ids: List[str],
        feature_names: List[str] = None,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get player features with defaults."""
        if feature_names is None:
            feature_names = [
                'PTS', 'REB', 'AST', 'STL', 'BLK',
                'FG_PCT', 'FG3_PCT', 'FT_PCT',
                'MIN', 'USAGE', 'TOV',
                'usage_rate', 'ts_pct', 'rztgt_per_game',
            ]
        return await self.get_features('player', player_ids, feature_names, as_of)
    
    async def get_game_features(
        self,
        game_ids: List[str],
        feature_names: List[str] = None,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get game features with defaults."""
        if feature_names is None:
            feature_names = [
                'wind_adjustment', 'indoor', 'injury_count',
                'line_movement', 'home_team', 'away_team',
            ]
        return await self.get_features('game', game_ids, feature_names, as_of)
    
    async def get_market_features(
        self,
        market_ids: List[str],
        feature_names: List[str] = None,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Get market features with defaults."""
        if feature_names is None:
            feature_names = [
                'line_movement', 'odds_spread', 'sharp_side',
                'steam_indicator', 'reverse_line_movement',
            ]
        return await self.get_features('market', market_ids, feature_names, as_of)
    
    def get_feature_vector(
        self,
        entity_type: str,
        entity_id: str,
        feature_names: List[str],
        as_of: Optional[datetime] = None,
    ) -> Optional[FeatureVector]:
        """Get a single feature vector with metadata."""
        as_of = as_of or datetime.utcnow()
        results = asyncio.run(self.get_features(entity_type, [entity_id], feature_names, as_of))
        features = results.get(entity_id)
        
        if features is None:
            return None
        
        return FeatureVector(
            entity_id=entity_id,
            entity_type=entity_type,
            as_of=as_of,
            features=features,
            computed_at=datetime.utcnow(),
        )
    
    def invalidate_entity(self, entity_type: str, entity_id: str) -> None:
        """Invalidate cached features for an entity."""
        self.cache.invalidate(entity_type, entity_id)
    
    def register_feature(self, spec: FeatureSpec) -> None:
        """Register a new feature specification."""
        self.registry.register(spec)
    
    def get_feature_spec(self, name: str) -> Optional[FeatureSpec]:
        return self.registry.get(name)
    
    def list_features(self, entity_type: str = None) -> List[FeatureSpec]:
        if entity_type:
            return self.registry.get_for_entity_type(entity_type)
        return self.registry.get_all()


# --- Default Feature Definitions ---

def register_default_features():
    """Register default feature specifications."""
    
    # Team features
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_off_rtg',
        dtype='float',
        description='Team offensive rating (points per 100 possessions)',
        min_val=80, max_val=130,
        computation='team_off_rtg',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_def_rtg',
        dtype='float',
        description='Team defensive rating (points allowed per 100 possessions)',
        min_val=80, max_val=130,
        computation='team_def_rtg',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_pace',
        dtype='float',
        description='Team pace (possessions per game)',
        min_val=80, max_val=110,
        computation='team_pace',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_net_rtg',
        dtype='float',
        description='Team net rating (off_rtg - def_rtg)',
        min_val=-20, max_val=20,
        computation='off_rtg - def_rtg',
        dependencies=['team_off_rtg', 'team_def_rtg'],
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_home_win_pct',
        dtype='float',
        description='Team home win percentage',
        min_val=0, max_val=1,
        computation='team_home_win_pct',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_away_win_pct',
        dtype='float',
        description='Team away win percentage',
        min_val=0, max_val=1,
        computation='team_away_win_pct',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_last5_win_pct',
        dtype='float',
        description='Team win percentage over last 5 games',
        min_val=0, max_val=1,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='team_last10_win_pct',
        dtype='float',
        description='Team win percentage over last 10 games',
        min_val=0, max_val=1,
    ))
    
    # Player features
    FEATURE_REGISTRY.register(FeatureSpec(
        name='player_usage_rate',
        dtype='float',
        description='Player usage rate (% of team possessions used)',
        min_val=0, max_val=0.5,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='player_ts_pct',
        dtype='float',
        description='Player true shooting percentage',
        min_val=0, max_val=1,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='player_rz_tgt',
        dtype='float',
        description='Player red zone targets per game',
        min_val=0, max_val=5,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='player_xwoba',
        dtype='float',
        description='Player expected wOBA',
        min_val=0.2, max_val=0.5,
    ))
    
    # Game features
    FEATURE_REGISTRY.register(FeatureSpec(
        name='wind_adjustment',
        dtype='float',
        description='Wind impact on totals',
        min_val=-0.1, max_val=0.05,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='indoor',
        dtype='bool',
        description='Whether game is indoors',
        computation='game.venue_indoor',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='injury_count',
        dtype='int',
        description='Number of significant injuries for game',
        min_val=0, max_val=10,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='line_movement',
        dtype='float',
        description='Line movement from open to current (in %)',
        min_val=-0.2, max_val=0.2,
    ))
    
    # Market features
    FEATURE_REGISTRY.register(FeatureSpec(
        name='line_movement_pct',
        dtype='float',
        description='Line movement from open to current as %',
        min_val=-0.5, max_val=0.5,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='odds_spread',
        dtype='float',
        description='Spread of odds across books',
        min_val=0, max_val=100,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='sharp_side',
        dtype='bool',
        description='Whether sharp money is on this side',
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='steam_indicator',
        dtype='float',
        description='Steam move indicator (0-1)',
        min_val=0, max_val=1,
    ))
    
    FEATURE_REGISTRY.register(FeatureSpec(
        name='reverse_line_movement',
        dtype='bool',
        description='Whether line moved opposite to public betting',
    ))


# Initialize default features on import
register_default_features()


# --- Convenience Functions ---

async def create_feature_store(db) -> FeatureStore:
    """Create and initialize feature store."""
    store = FeatureStore(db)
    return store


@asynccontextmanager
async def feature_store_context(db):
    """Context manager for feature store."""
    store = await create_feature_store(db)
    try:
        yield store
    finally:
        pass  # Cleanup if needed