"""
Feature store for point-in-time correct feature computation.
Eliminates train/serve skew by ensuring consistent feature computation
between training and serving.

Rewritten to use real tables from db.py:
- odds_snapshots (primary market data)
- picks (graded picks for team/player performance)
- weather (venue-based, joined on venue_id)
- injuries (player_name + team based)
- fetch_cache (for raw data caching)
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
    """Compute team-level features from odds_snapshots and picks history."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        team_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute team features from historical odds and graded picks."""
        results = {}
        
        if not team_ids:
            return results
        
        team_placeholders = ','.join(['?'] * len(team_ids))
        as_of_ts = as_of.timestamp()
        
        # Query 1: Team performance from graded picks
        # We normalize team names from event_id (format: "TEAM1 vs TEAM2" or similar)
        pick_query = f"""
            SELECT 
                CASE 
                    WHEN p.side_role = 'home' THEN SUBSTR(p.event_label, 1, INSTR(p.event_label, ' vs ') - 1)
                    ELSE TRIM(SUBSTR(p.event_label, INSTR(p.event_label, ' vs ') + 4))
                END as team_name,
                COUNT(*) as games_played,
                AVG(CASE WHEN p.result = 'win' THEN 1.0 ELSE 0.0 END) as win_rate,
                AVG(p.edge) as avg_edge,
                AVG(p.clv_delta) as avg_clv_delta,
                AVG(p.model_prob) as avg_model_prob,
                AVG(p.implied_prob) as avg_implied_prob
            FROM picks p
            WHERE p.ts <= ? 
              AND p.result IS NOT NULL
              AND p.paper = 0
              AND (
                p.event_label LIKE ? 
                OR p.event_label LIKE ? 
                OR p.event_label LIKE ?
              )
            GROUP BY team_name
        """
        
        # Also query odds snapshots for team line movement patterns
        odds_query = f"""
            SELECT 
                CASE 
                    WHEN o.outcome = 'home' THEN SUBSTR(o.event_id, 1, INSTR(o.event_id, ' vs ') - 1)
                    ELSE TRIM(SUBSTR(o.event_id, INSTR(o.event_id, ' vs ') + 4))
                END as team_name,
                AVG(o.price) as avg_price,
                COUNT(DISTINCT o.book) as book_count,
                MAX(o.ts) as last_update
            FROM odds_snapshots o
            WHERE o.ts <= ?
              AND o.event_id LIKE ?
            GROUP BY team_name
        """
        
        team_data = {}
        
        # Fetch picks data
        try:
            for team_id in team_ids:
                like_patterns = [f'%{team_id}%', f'%{team_id} %', f'% {team_id}']
                params = [as_of_ts] + like_patterns
                rows = self.db.execute(pick_query, params).fetchall()
                for row in rows:
                    team_name = row['team_name']
                    if team_name not in team_data:
                        team_data[team_name] = {}
                    team_data[team_name].update(dict(row))
        except Exception as e:
            logger.warning(f"Picks query failed for team features: {e}")
        
        # Fetch odds data
        try:
            for team_id in team_ids:
                like_pattern = f'%{team_id}%'
                params = [as_of_ts, like_pattern]
                rows = self.db.execute(odds_query, params).fetchall()
                for row in rows:
                    team_name = row['team_name']
                    if team_name not in team_data:
                        team_data[team_name] = {}
                    team_data[team_name].update(dict(row))
        except Exception as e:
            logger.warning(f"Odds query failed for team features: {e}")
        
        # Compute derived features
        for team_id in team_ids:
            data = team_data.get(team_id, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'win_rate':
                    features[fname] = data.get('win_rate', 0.5)
                elif fname == 'games_played':
                    features[fname] = data.get('games_played', 0)
                elif fname == 'avg_edge':
                    features[fname] = data.get('avg_edge', 0.0)
                elif fname == 'avg_clv_delta':
                    features[fname] = data.get('avg_clv_delta', 0.0)
                elif fname == 'avg_model_prob':
                    features[fname] = data.get('avg_model_prob', 0.5)
                elif fname == 'avg_implied_prob':
                    features[fname] = data.get('avg_implied_prob', 0.5)
                elif fname == 'avg_price':
                    features[fname] = data.get('avg_price', -110)
                elif fname == 'book_count':
                    features[fname] = data.get('book_count', 0)
                elif fname == 'last_update_hours_ago':
                    last_update = data.get('last_update')
                    if last_update:
                        features[fname] = (as_of_ts - last_update) / 3600.0
                    else:
                        features[fname] = 168.0  # 1 week default
                else:
                    features[fname] = 0.0
            
            results[team_id] = features
        
        return results


class PlayerFeatureComputer:
    """Compute player-level features from injuries and picks history."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        player_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute player features from injuries table and prop picks."""
        results = {}
        
        if not player_ids:
            return results
        
        as_of_ts = as_of.timestamp()
        player_placeholders = ','.join(['?'] * len(player_ids))
        
        # Query injuries for these players
        injury_query = f"""
            SELECT player_name, team, status, injury_type, body_part, confidence
            FROM injuries
            WHERE player_name IN ({player_placeholders})
              AND updated_at <= ?
        """
        
        # Query prop picks for player performance
        prop_query = f"""
            SELECT side as player_name, 
                   AVG(edge) as avg_edge,
                   AVG(model_prob) as avg_model_prob,
                   AVG(CASE WHEN result = 'win' THEN 1.0 ELSE 0.0 END) as win_rate,
                   COUNT(*) as games_played
            FROM prop_picks
            WHERE ts <= ?
              AND result IS NOT NULL
              AND side IN ({player_placeholders})
            GROUP BY side
        """
        
        player_data = {}
        
        try:
            params = player_ids + [as_of.date().isoformat()]
            rows = self.db.execute(injury_query, params).fetchall()
            for row in rows:
                key = f"{row['player_name']}|{row['team']}"
                if key not in player_data:
                    player_data[key] = {}
                player_data[key].update(dict(row))
        except Exception as e:
            logger.warning(f"Injuries query failed for player features: {e}")
        
        try:
            params = [as_of_ts] + player_ids
            rows = self.db.execute(prop_query, params).fetchall()
            for row in rows:
                key = row['player_name']
                if key not in player_data:
                    player_data[key] = {}
                player_data[key].update(dict(row))
        except Exception as e:
            logger.warning(f"Prop picks query failed for player features: {e}")
        
        for pid in player_ids:
            data = player_data.get(pid, {})
            features = {}
            
            for fname in feature_names:
                if fname == 'injury_status':
                    status = data.get('status', 'healthy')
                    features[fname] = 1.0 if status != 'healthy' else 0.0
                elif fname == 'injury_confidence':
                    features[fname] = data.get('confidence', 0.0)
                elif fname == 'avg_edge':
                    features[fname] = data.get('avg_edge', 0.0)
                elif fname == 'avg_model_prob':
                    features[fname] = data.get('avg_model_prob', 0.5)
                elif fname == 'win_rate':
                    features[fname] = data.get('win_rate', 0.5)
                elif fname == 'games_played':
                    features[fname] = data.get('games_played', 0)
                else:
                    features[fname] = 0.0
            
            results[pid] = features
        
        return results


class GameFeatureComputer:
    """Compute game-level features from market data, weather, and injuries."""
    
    def __init__(self, db, cache: 'FeatureCache'):
        self.db = db
        self.cache = cache
    
    async def compute(
        self,
        game_ids: List[str],
        as_of: datetime,
        feature_names: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute game-level features from real tables."""
        results = {}
        
        if not game_ids:
            return results
        
        game_placeholders = ','.join(['?'] * len(game_ids))
        as_of_ts = as_of.timestamp()
        
        # Query odds snapshots for these games (event_ids)
        odds_query = f"""
            SELECT 
                o.event_id,
                o.market,
                o.outcome,
                o.price,
                o.point,
                o.last_update,
                o.commence_time,
                AVG(o.price) as avg_price,
                MIN(o.price) as min_price,
                MAX(o.price) as max_price,
                COUNT(DISTINCT o.book) as book_count,
                MAX(o.ts) as latest_ts
            FROM odds_snapshots o
            WHERE o.event_id IN ({game_placeholders})
              AND o.ts <= ?
            GROUP BY o.event_id, o.market, o.outcome
        """
        
        # Query weather for these games (join on venue_id - we need to extract venue from event_id)
        # For now, use a simplified query - event_id contains venue info in practice
        weather_query = f"""
            SELECT venue_id, temperature_f, wind_mph, humidity, precipitation_prob, 
                   condition, is_dome, forecast_time
            FROM weather
            WHERE venue_id IN ({game_placeholders})
              AND forecast_time <= ?
            ORDER BY forecast_time DESC
        """
        
        # Query injuries for teams in these games
        injury_query = f"""
            SELECT player_name, team, status, confidence
            FROM injuries
            WHERE team IN ({game_placeholders})
              AND updated_at <= ?
        """
        
        game_data = {}
        
        try:
            params = game_ids + [as_of_ts]
            rows = self.db.execute(odds_query, params).fetchall()
            for row in rows:
                eid = row['event_id']
                if eid not in game_data:
                    game_data[eid] = {'odds': []}
                game_data[eid]['odds'].append(dict(row))
        except Exception as e:
            logger.warning(f"Odds query failed for game features: {e}")
        
        try:
            params = game_ids + [as_of.date().isoformat()]
            rows = self.db.execute(weather_query, params).fetchall()
            for row in rows:
                vid = row['venue_id']
                if vid not in game_data:
                    game_data[vid] = {}
                if 'weather' not in game_data[vid]:
                    game_data[vid]['weather'] = []
                game_data[vid]['weather'].append(dict(row))
        except Exception as e:
            logger.warning(f"Weather query failed for game features: {e}")
        
        try:
            params = game_ids + [as_of.date().isoformat()]
            rows = self.db.execute(injury_query, params).fetchall()
            for row in rows:
                team = row['team']
                if team not in game_data:
                    game_data[team] = {}
                if 'injuries' not in game_data[team]:
                    game_data[team]['injuries'] = []
                game_data[team]['injuries'].append(dict(row))
        except Exception as e:
            logger.warning(f"Injuries query failed for game features: {e}")
        
        # Compute features for each game
        for gid in game_ids:
            data = game_data.get(gid, {})
            features = {}
            
            # Extract odds data
            odds_list = data.get('odds', [])
            home_odds = [o for o in odds_list if o.get('outcome') == 'home']
            away_odds = [o for o in odds_list if o.get('outcome') == 'away']
            
            for fname in feature_names:
                if fname == 'home_price':
                    features[fname] = home_odds[0]['price'] if home_odds else -110
                elif fname == 'away_price':
                    features[fname] = away_odds[0]['price'] if away_odds else -110
                elif fname == 'home_point':
                    features[fname] = home_odds[0]['point'] if home_odds else 0.0
                elif fname == 'away_point':
                    features[fname] = away_odds[0]['point'] if away_odds else 0.0
                elif fname == 'book_count':
                    features[fname] = max(
                        home_odds[0]['book_count'] if home_odds else 0,
                        away_odds[0]['book_count'] if away_odds else 0
                    )
                elif fname == 'line_spread':
                    hp = home_odds[0]['price'] if home_odds else -110
                    ap = away_odds[0]['price'] if away_odds else -110
                    features[fname] = abs(hp - ap) / 100.0
                elif fname == 'wind_adjustment':
                    weather = data.get('weather', [])
                    if weather:
                        wind = weather[0].get('wind_mph', 0)
                        features[fname] = -0.04 if wind >= 15 else 0.0
                    else:
                        features[fname] = 0.0
                elif fname == 'indoor':
                    weather = data.get('weather', [])
                    if weather:
                        features[fname] = 1.0 if weather[0].get('is_dome', 0) else 0.0
                    else:
                        features[fname] = 0.0
                elif fname == 'precipitation':
                    weather = data.get('weather', [])
                    if weather:
                        features[fname] = weather[0].get('precipitation_prob', 0.0)
                    else:
                        features[fname] = 0.0
                elif fname == 'temperature':
                    weather = data.get('weather', [])
                    if weather:
                        features[fname] = weather[0].get('temperature_f', 70.0)
                    else:
                        features[fname] = 70.0
                elif fname == 'injury_count':
                    injuries = data.get('injuries', [])
                    features[fname] = len(injuries)
                elif fname == 'key_injury':
                    injuries = data.get('injuries', [])
                    features[fname] = 1.0 if any(i.get('confidence', 0) > 0.7 for i in injuries) else 0.0
                elif fname == 'commence_time_hours':
                    if odds_list:
                        ct = odds_list[0].get('commence_time')
                        if ct:
                            try:
                                commence = datetime.fromisoformat(ct.replace('Z', '+00:00'))
                                features[fname] = (commence - as_of).total_seconds() / 3600.0
                            except Exception:
                                features[fname] = 24.0
                        else:
                            features[fname] = 24.0
                    else:
                        features[fname] = 24.0
                else:
                    features[fname] = 0.0
            
            results[gid] = features
        
        return results


class MarketFeatureComputer:
    """Compute market-level features from odds_snapshots."""
    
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
        
        if not market_ids:
            return results
        
        # market_ids are event_id|market|outcome combinations
        as_of_ts = as_of.timestamp()
        
        for mid in market_ids:
            parts = mid.split('|')
            if len(parts) != 3:
                results[mid] = {fname: 0.0 for fname in feature_names}
                continue
            
            event_id, market, outcome = parts
            
            query = """
                SELECT 
                    price, point, book, ts,
                    MIN(price) as min_price,
                    MAX(price) as max_price,
                    AVG(price) as avg_price,
                    COUNT(DISTINCT book) as book_count,
                    MAX(ts) as latest_ts
                FROM odds_snapshots
                WHERE event_id = ? AND market = ? AND outcome = ? AND ts <= ?
                GROUP BY book
                ORDER BY ts DESC
                LIMIT 50
            """
            
            try:
                rows = self.db.execute(query, (event_id, market, outcome, as_of_ts)).fetchall()
            except Exception as e:
                logger.warning(f"Market query failed: {e}")
                rows = []
            
            features = {}
            
            for fname in feature_names:
                if fname == 'avg_price':
                    features[fname] = np.mean([r['price'] for r in rows]) if rows else -110
                elif fname == 'price_spread':
                    prices = [r['price'] for r in rows]
                    features[fname] = (max(prices) - min(prices)) / 100.0 if prices else 0.0
                elif fname == 'book_count':
                    features[fname] = len(set(r['book'] for r in rows))
                elif fname == 'latest_price':
                    features[fname] = rows[0]['price'] if rows else -110
                elif fname == 'latest_point':
                    features[fname] = rows[0]['point'] if rows else 0.0
                elif fname == 'hours_since_update':
                    if rows:
                        features[fname] = (as_of_ts - rows[0]['ts']) / 3600.0
                    else:
                        features[fname] = 168.0
                elif fname == 'line_movement':
                    prices = [r['price'] for r in rows]
                    if len(prices) >= 2:
                        features[fname] = (prices[0] - prices[-1]) / 100.0
                    else:
                        features[fname] = 0.0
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
        
        # L1 cache
        if key in self.l1_cache:
            value, ts = self.l1_cache[key]
            if time.time() - ts < 3600:  # 1 hour L1 TTL
                self._lru_order.remove(key)
                self._lru_order.append(key)
                return value
            else:
                del self.l1_cache[key]
        
        # L2 cache
        if self.enable_l2:
            row = self.db.execute(
                "SELECT value, expires_at FROM feature_cache WHERE key = ?",
                (key,)
            ).fetchone()
            if row and row['expires_at'] > time.time():
                value = pickle.loads(row['value'])
                self._put_l1(key, value)
                return value
        
        return None
    
    def _put_l1(self, key: str, value: Any):
        if len(self.l1_cache) >= self.l1_max_size and self._lru_order:
            oldest = self._lru_order.pop(0)
            self.l1_cache.pop(oldest, None)
        self.l1_cache[key] = (value, time.time())
        self._lru_order.append(key)
    
    def set(
        self,
        entity_type: str,
        entity_id: str,
        feature_names: List[str],
        as_of: datetime,
        value: Dict[str, Any],
    ):
        """Set features in cache (L1 and L2)."""
        key = self._make_key(entity_type, entity_id, feature_names, as_of)
        self._put_l1(key, value)
        
        if self.enable_l2:
            now = time.time()
            self.db.execute(
                """INSERT OR REPLACE INTO feature_cache 
                   (key, value, created_at, expires_at, version)
                   VALUES (?, ?, ?, ?, ?)""",
                (key, pickle.dumps(value), now, now + self.l2_ttl.total_seconds(), '1.0')
            )
            self.db.commit()
    
    def invalidate(self, entity_type: str, entity_id: str):
        """Invalidate all cache entries for an entity."""
        prefix = f"{entity_type}|{entity_id}|"
        # L1
        to_delete = [k for k in self.l1_cache if k.startswith(prefix)]
        for k in to_delete:
            del self.l1_cache[k]
            if k in self._lru_order:
                self._lru_order.remove(k)
        # L2
        if self.enable_l2:
            self.db.execute("DELETE FROM feature_cache WHERE key LIKE ?", (f"{prefix}%",))
            self.db.commit()


class FeatureStore:
    """Main feature store interface."""
    
    def __init__(self, db, config: Optional[Dict] = None):
        self.db = db
        self.cache = FeatureCache(db, **(config or {}))
        
        self._team_computer = TeamFeatureComputer(db, self.cache)
        self._player_computer = PlayerFeatureComputer(db, self.cache)
        self._game_computer = GameFeatureComputer(db, self.cache)
        self._market_computer = MarketFeatureComputer(db, self.cache)
    
    async def get_features(
        self,
        entity_type: str,
        entity_ids: List[str],
        feature_names: List[str],
        as_of: Optional[datetime] = None,
        use_cache: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Get features for entities."""
        as_of = as_of or datetime.utcnow()
        
        if use_cache:
            cached_results = {}
            missing_ids = []
            missing_features = feature_names.copy()
            
            for eid in entity_ids:
                cached = self.cache.get(entity_type, eid, feature_names, as_of)
                if cached is not None:
                    cached_results[eid] = cached
                else:
                    missing_ids.append(eid)
            
            if not missing_ids:
                return cached_results
            
            # Compute missing
            computer = self._get_computer(entity_type)
            if computer:
                computed = await computer.compute(missing_ids, as_of, missing_features)
                for eid, feats in computed.items():
                    self.cache.set(entity_type, eid, missing_features, as_of, feats)
                cached_results.update(computed)
            
            return cached_results
        
        # No cache
        computer = self._get_computer(entity_type)
        if computer:
            return await computer.compute(entity_ids, as_of, feature_names)
        return {}
    
    def _get_computer(self, entity_type: str):
        if entity_type == 'team':
            return self._team_computer
        elif entity_type == 'player':
            return self._player_computer
        elif entity_type == 'game':
            return self._game_computer
        elif entity_type == 'market':
            return self._market_computer
        return None
    
    @property
    def team_computer(self):
        return self._team_computer
    
    @property
    def player_computer(self):
        return self._player_computer
    
    @property
    def game_computer(self):
        return self._game_computer
    
    @property
    def market_computer(self):
        return self._market_computer


# Global feature store instance
_feature_store: Optional['FeatureStore'] = None


def get_feature_store(db=None) -> 'FeatureStore':
    """Get or create global feature store."""
    global _feature_store
    if _feature_store is None and db is not None:
        _feature_store = FeatureStore(db)
    return _feature_store


async def initialize_feature_store(db) -> 'FeatureStore':
    """Initialize feature store."""
    global _feature_store
    _feature_store = FeatureStore(db)
    return _feature_store