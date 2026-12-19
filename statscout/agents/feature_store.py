"""
Feature Store - Reuse computed features across agents.
Local file-based implementation with optional Redis backend.
"""
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import pickle
import hashlib
from pathlib import Path

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Game, Team
from ..notify import send_agent_alert
from .. import db as dbmod


class StorageBackend(str, Enum):
    """Storage backend for feature store."""
    LOCAL = "local"  # File-based
    REDIS = "redis"  # Redis backend
    MEMORY = "memory"  # In-memory only


@dataclass
class FeatureSet:
    """A set of features for an entity."""
    entity_id: str
    entity_type: str  # "team", "player", "game", "market"
    features: Dict[str, Any]
    computed_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    version: int = 1
    source: str = ""  # Which agent computed these
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureStoreConfig:
    """Configuration for Feature Store."""
    # Storage
    backend: StorageBackend = StorageBackend.LOCAL
    local_path: str = "/tmp/statscout_features"
    redis_url: str = "redis://localhost:6379/0"
    
    # TTL
    default_ttl_hours: int = 24
    max_ttl_hours: int = 168  # 1 week
    
    # Caching
    max_memory_cache_size: int = 10000
    enable_compression: bool = True
    
    # Feature groups
    feature_groups: Dict[str, List[str]] = field(default_factory=lambda: {
        "team": [
            "recent_form", "home_away_splits", "rest_days", "travel_distance",
            "injuries", "pace", "offensive_rating", "defensive_rating",
            "net_rating", "turnover_rate", "rebound_rate", "efg_pct"
        ],
        "player": [
            "recent_stats", "season_averages", "vs_opponent_history",
            "home_away_splits", "rest_days", "injury_status", "usage_rate",
            "true_shooting", "assist_rate", "rebound_rate", "pace_impact"
        ],
        "game": [
            "matchup_history", "pace_projection", "total_projection",
            "spread_projection", "weather_impact", "rest_advantage",
            "travel_impact", "revenge_factor", "primetime_factor"
        ],
        "market": [
            "line_movement", "public_betting", "sharp_money", "steam_moves",
            "rlm_signals", "closing_line_value", "market_efficiency"
        ],
    })
    
    # Computation
    enable_async_computation: bool = True
    max_concurrent_computations: int = 5
    
    # Freshness Alerting
    alert_thresholds: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "americanfootball_nfl": {
            "player": 6.0,    # hours before alert
            "team": 12.0,
            "game": 2.0,
            "market": 1.0
        },
        "basketball_nba": {
            "player": 4.0,
            "team": 8.0,
            "game": 2.0,
            "market": 1.0
        },
        "baseball_mlb": {
            "player": 8.0,
            "team": 16.0,
            "game": 4.0,
            "market": 2.0
        },
        "icehockey_nhl": {
            "player": 6.0,
            "team": 12.0,
            "game": 2.0,
            "market": 1.0
        },
        "soccer": {
            "player": 12.0,
            "team": 24.0,
            "game": 4.0,
            "market": 2.0
        },
        "default": {
            "player": 6.0,
            "team": 12.0,
            "game": 2.0,
            "market": 1.0
        }
    })


class FeatureStoreAgent(BaseAgent):
    """
    Feature Store Agent - Centralized feature computation and storage.
    
    Provides:
    - Centralized feature computation and caching
    - Reuse features across agents (Scout, Portfolio, Live, etc.)
    - Versioning and TTL management
    - Multiple storage backends (local, Redis, memory)
    - Async computation with caching
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.fs_config = FeatureStoreConfig(**config.config.get("feature_store", {}))
        self._db = None
        self._memory_cache: Dict[str, FeatureSet] = {}
        self._redis_client = None
        self._local_path = Path(self.fs_config.local_path)
        self._local_path.mkdir(parents=True, exist_ok=True)
        self._computation_semaphore = asyncio.Semaphore(
            self.fs_config.max_concurrent_computations
        )
    
    async def _on_start(self) -> None:
        """Initialize feature store."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Initialize Redis if configured
        if self.fs_config.backend == StorageBackend.REDIS:
            await self._init_redis()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("feature.get", self._on_feature_get)
            self.event_bus.subscribe("feature.set", self._on_feature_set)
            self.event_bus.subscribe("feature.compute", self._on_feature_compute)
            self.event_bus.subscribe("feature.invalidate", self._on_feature_invalidate)
            self.event_bus.subscribe("feature.freshness.check", self._on_freshness_check)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Feature Store started - backend: {self.fs_config.backend.value}",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        if self._redis_client:
            await self._redis_client.close()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Feature Store stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        await self._cleanup_expired()
        await self._warm_cache()
        await self._check_freshness()
    
    async def _check_freshness(self) -> None:
        """Check feature freshness and alert on stale features using sport-specific thresholds."""
        stale_features = []
        now = datetime.utcnow()
        
        # Get thresholds for each sport
        thresholds = self.fs_config.alert_thresholds
        
        for cache_key, fs in self._memory_cache.items():
            if not fs.expires_at:
                continue
                
            hours_until_expiry = (fs.expires_at - now).total_seconds() / 3600
            age_hours = (now - fs.computed_at).total_seconds() / 3600
            
            # Get sport from metadata or features
            sport = fs.features.get("sport", "default")
            entity_type = fs.entity_type
            
            # Get threshold for this sport/entity_type
            sport_thresholds = thresholds.get(sport, thresholds.get("default", {}))
            threshold_hours = sport_thresholds.get(entity_type, sport_thresholds.get("player", 6.0))
            
            if hours_until_expiry <= 0:
                # Already expired
                stale_features.append({
                    "cache_key": cache_key,
                    "entity_id": fs.entity_id,
                    "entity_type": fs.entity_type,
                    "sport": sport,
                    "expired_at": fs.expires_at.isoformat(),
                    "age_hours": age_hours,
                    "hours_overdue": -hours_until_expiry,
                    "severity": "expired",
                    "threshold_hours": threshold_hours
                })
            elif hours_until_expiry < threshold_hours:
                # Within threshold - expiring soon
                stale_features.append({
                    "cache_key": cache_key,
                    "entity_id": fs.entity_id,
                    "entity_type": fs.entity_type,
                    "sport": sport,
                    "expires_at": fs.expires_at.isoformat(),
                    "age_hours": age_hours,
                    "hours_until_expiry": hours_until_expiry,
                    "threshold_hours": threshold_hours,
                    "severity": "warning" if hours_until_expiry > threshold_hours / 2 else "critical",
                    "warning": "expiring_soon"
                })
        
        # Also check persistent storage for features not in memory
        if self.fs_config.backend == StorageBackend.LOCAL:
            for file_path in self._local_path.glob("*.json"):
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    if data.get("expires_at"):
                        expires_at = datetime.fromisoformat(data["expires_at"])
                        sport = data.get("features", {}).get("sport", "default")
                        entity_type = data.get("entity_type", "player")
                        sport_thresholds = thresholds.get(sport, thresholds.get("default", {}))
                        threshold_hours = sport_thresholds.get(entity_type, sport_thresholds.get("player", 6.0))
                        
                        if expires_at < now:
                            stale_features.append({
                                "cache_key": file_path.stem,
                                "sport": sport,
                                "entity_type": entity_type,
                                "expired_at": expires_at.isoformat(),
                                "age_hours": (now - expires_at).total_seconds() / 3600,
                                "hours_overdue": (now - expires_at).total_seconds() / 3600,
                                "severity": "expired",
                                "threshold_hours": threshold_hours
                            })
                        elif (expires_at - now).total_seconds() / 3600 < threshold_hours:
                            hours_until = (expires_at - now).total_seconds() / 3600
                            stale_features.append({
                                "cache_key": file_path.stem,
                                "sport": sport,
                                "entity_type": entity_type,
                                "expires_at": expires_at.isoformat(),
                                "hours_until_expiry": hours_until,
                                "threshold_hours": threshold_hours,
                                "severity": "warning" if hours_until > threshold_hours / 2 else "critical",
                                "warning": "expiring_soon"
                            })
                except Exception:
                    pass
        
        if stale_features:
            await self.event_bus.publish("feature.freshness.alert", {
                "stale_count": len(stale_features),
                "stale_features": stale_features,
                "checked_at": datetime.utcnow().isoformat()
            })
    
    async def _on_freshness_check(self, event: Event) -> None:
        """Handle explicit freshness check request."""
        await self._check_freshness()
        
        # Return freshness status
        fresh_count = 0
        stale_count = 0
        expiring_soon_count = 0
        
        for fs in self._memory_cache.values():
            if fs.expires_at:
                if datetime.utcnow() > fs.expires_at:
                    stale_count += 1
                elif (fs.expires_at - datetime.utcnow()).total_seconds() / 3600 < 1.0:
                    expiring_soon_count += 1
                else:
                    fresh_count += 1
        
        await self.event_bus.publish("feature.freshness.status", {
            "fresh_count": fresh_count,
            "stale_count": stale_count,
            "expiring_soon_count": expiring_soon_count,
            "total_cached": len(self._memory_cache),
            "checked_at": datetime.utcnow().isoformat()
        })
    
    # ============================================================
    # Core Feature Store Operations
    # ============================================================
    
    def _cache_key(self, entity_id: str, entity_type: str) -> str:
        """Generate cache key."""
        return f"{entity_type}:{entity_id}"
    
    def _is_valid(self, fs: FeatureSet, max_age_hours: int = None) -> bool:
        """Check if feature set is valid."""
        if fs.expires_at and datetime.utcnow() > fs.expires_at:
            return False
        
        if max_age_hours:
            age = datetime.utcnow() - fs.computed_at
            if age > timedelta(hours=max_age_hours):
                return False
        
        return True
    
    async def _load_features(self, cache_key: str) -> Optional[FeatureSet]:
        """Load features from storage backend."""
        if self.fs_config.backend == StorageBackend.REDIS and self._redis_client:
            try:
                data = await self._redis_client.get(f"features:{cache_key}")
                if data:
                    return FeatureSet(**json.loads(data))
            except Exception:
                pass
        
        # Local file storage
        file_path = self._local_path / f"{cache_key.replace(':', '_')}.json"
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    # Convert datetime strings back
                    data["computed_at"] = datetime.fromisoformat(data["computed_at"])
                    if data.get("expires_at"):
                        data["expires_at"] = datetime.fromisoformat(data["expires_at"])
                    return FeatureSet(**data)
            except Exception:
                pass
        
        return None
    
    async def _save_features(self, cache_key: str, fs: FeatureSet) -> None:
        """Save features to storage backend."""
        # Prepare data for serialization
        data = {
            "entity_id": fs.entity_id,
            "entity_type": fs.entity_type,
            "features": fs.features,
            "computed_at": fs.computed_at.isoformat(),
            "expires_at": fs.expires_at.isoformat() if fs.expires_at else None,
            "version": fs.version,
            "source": fs.source,
            "metadata": fs.metadata,
        }
        
        if self.fs_config.backend == StorageBackend.REDIS and self._redis_client:
            try:
                await self._redis_client.set(
                    f"features:{cache_key}",
                    json.dumps(data),
                    ex=int((fs.expires_at - datetime.utcnow()).total_seconds()) if fs.expires_at else 86400
                )
            except Exception:
                pass
        
        # Local file storage
        file_path = self._local_path / f"{cache_key.replace(':', '_')}.json"
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f)
        except Exception:
            pass
    
    async def _delete_features(self, cache_key: str) -> None:
        """Delete features from storage backend."""
        if self.fs_config.backend == StorageBackend.REDIS and self._redis_client:
            try:
                await self._redis_client.delete(f"features:{cache_key}")
            except Exception:
                pass
        
        # Local file storage
        file_path = self._local_path / f"{cache_key.replace(':', '_')}.json"
        if file_path.exists():
            file_path.unlink()
    
    async def _init_redis(self) -> None:
        """Initialize Redis connection."""
        try:
            import aioredis
            self._redis_client = await aioredis.from_url(
                self.fs_config.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
        except ImportError:
            print("aioredis not installed, falling back to local storage")
            self.fs_config.backend = StorageBackend.LOCAL
        except Exception as e:
            print(f"Failed to connect to Redis: {e}, falling back to local storage")
            self.fs_config.backend = StorageBackend.LOCAL
    
    async def _cleanup_expired(self) -> None:
        """Clean up expired features from memory cache."""
        now = datetime.utcnow()
        expired_keys = [
            key for key, fs in self._memory_cache.items()
            if fs.expires_at and now > fs.expires_at
        ]
        for key in expired_keys:
            del self._memory_cache[key]
        
        # Also clean up local files
        if self.fs_config.backend == StorageBackend.LOCAL:
            for file_path in self._local_path.glob("*.json"):
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    if data.get("expires_at"):
                        expires_at = datetime.fromisoformat(data["expires_at"])
                        if expires_at < datetime.utcnow():
                            file_path.unlink()
                except Exception:
                    pass
    
    async def _warm_cache(self) -> None:
        """Warm up cache with frequently accessed features."""
        # In production: query upcoming games, pre-compute features
        pass
    
    async def get_features(
        self,
        entity_id: str,
        entity_type: str,
        feature_names: List[str] = None,
        max_age_hours: int = None
    ) -> Optional[Dict[str, Any]]:
        """Get features for an entity."""
        cache_key = self._cache_key(entity_id, entity_type)
        
        # Try memory cache first
        if cache_key in self._memory_cache:
            fs = self._memory_cache[cache_key]
            if self._is_valid(fs, max_age_hours):
                features = fs.features
                if feature_names:
                    features = {k: v for k, v in features.items() if k in feature_names}
                return features
        
        # Try persistent storage
        fs = await self._load_features(cache_key)
        if fs and self._is_valid(fs, max_age_hours):
            # Update memory cache
            if len(self._memory_cache) < self.fs_config.max_memory_cache_size:
                self._memory_cache[cache_key] = fs
            
            features = fs.features
            if feature_names:
                features = {k: v for k, v in features.items() if k in feature_names}
            return features
        
        return None
    
    def _cache_key(self, entity_id: str, entity_type: str) -> str:
        """Generate cache key."""
        return f"{entity_type}:{entity_id}"
    
    def _is_valid(self, fs: FeatureSet, max_age_hours: int = None) -> bool:
        """Check if feature set is valid."""
        if fs.expires_at and datetime.utcnow() > fs.expires_at:
            return False
        
        if max_age_hours:
            age = datetime.utcnow() - fs.computed_at
            if age > timedelta(hours=max_age_hours):
                return False
        
        return True
    
    async def set_features(
        self,
        entity_id: str,
        entity_type: str,
        features: Dict[str, Any],
        source: str = "",
        ttl_hours: int = None,
        metadata: Dict = None
    ) -> bool:
        """Set features for an entity."""
        cache_key = self._cache_key(entity_id, entity_type)
        
        fs = FeatureSet(
            entity_id=entity_id,
            entity_type=entity_type,
            features=features,
            source=source,
            metadata=metadata or {},
        )
        
        if ttl_hours:
            fs.expires_at = datetime.utcnow() + timedelta(hours=ttl_hours)
        elif self.fs_config.default_ttl_hours:
            fs.expires_at = datetime.utcnow() + timedelta(hours=self.fs_config.default_ttl_hours)
        
        # Save to memory cache
        self._memory_cache[cache_key] = fs
        
        # Save to persistent storage
        await self._save_features(cache_key, fs)
        
        return True
    
    async def compute_features(
        self,
        entity_id: str,
        entity_type: str,
        feature_names: List[str],
        compute_func: callable,
        force_refresh: bool = False,
        ttl_hours: int = None
    ) -> Dict[str, Any]:
        """Compute features with caching."""
        # Check cache first
        if not force_refresh:
            cached = await self.get_features(entity_id, entity_type, feature_names)
            if cached:
                return cached
        
        # Compute features
        async with self._computation_semaphore:
            # Double-check cache after acquiring semaphore
            if not force_refresh:
                cached = await self.get_features(entity_id, entity_type, feature_names)
                if cached:
                    return cached
            
            # Compute
            try:
                features = await compute_func(entity_id, entity_type, feature_names)
                
                # Save to cache
                await self.set_features(
                    entity_id, entity_type, features,
                    source="computed", ttl_hours=ttl_hours
                )
                
                return features
            except Exception as e:
                print(f"Feature computation failed for {entity_type}:{entity_id}: {e}")
                return {}
    
    async def invalidate(self, entity_id: str, entity_type: str) -> bool:
        """Invalidate cached features."""
        cache_key = self._cache_key(entity_id, entity_type)
        
        # Remove from memory
        self._memory_cache.pop(cache_key, None)
        
        # Remove from persistent storage
        await self._delete_features(cache_key)
        
        return True
    
    async def get_feature_group(
        self,
        entity_id: str,
        entity_type: str,
        group_name: str
    ) -> Optional[Dict[str, Any]]:
        """Get a predefined feature group."""
        if group_name not in self.fs_config.feature_groups:
            return None
        
        feature_names = self.fs_config.feature_groups[group_name]
        return await self.get_features(entity_id, entity_type, feature_names)
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_feature_get(self, event: Event) -> None:
        """Handle feature get request."""
        data = event.data
        features = await self.get_features(
            data.get("entity_id"),
            data.get("entity_type"),
            data.get("feature_names"),
            data.get("max_age_hours")
        )
        
        await self.event_bus.publish("feature.get_response", {
            "request_id": event.correlation_id,
            "entity_id": data.get("entity_id"),
            "entity_type": data.get("entity_type"),
            "features": features,
        })
    
    async def _on_feature_set(self, event: Event) -> None:
        """Handle feature set request."""
        data = event.data
        success = await self.set_features(
            data.get("entity_id"),
            data.get("entity_type"),
            data.get("features", {}),
            data.get("source", ""),
            data.get("ttl_hours"),
            data.get("metadata")
        )
        
        await self.event_bus.publish("feature.set_response", {
            "request_id": event.correlation_id,
            "success": success,
        })
    
    async def _on_feature_compute(self, event: Event) -> None:
        """Handle feature compute request."""
        data = event.data
        # This would need the compute function to be passed somehow
        # For now, just return cached
        features = await self.get_features(
            data.get("entity_id"),
            data.get("entity_type"),
            data.get("feature_names")
        )
        
        await self.event_bus.publish("feature.compute_response", {
            "request_id": event.correlation_id,
            "features": features,
        })
    
    async def _on_feature_invalidate(self, event: Event) -> None:
        """Handle feature invalidation request."""
        data = event.data
        success = await self.invalidate(
            data.get("entity_id"),
            data.get("entity_type")
        )
        
        await self.event_bus.publish("feature.invalidate_response", {
            "request_id": event.correlation_id,
            "success": success,
        })
    
    # ============================================================
    # Utility Methods
    # ============================================================
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "memory_cache_size": len(self._memory_cache),
            "backend": self.fs_config.backend.value,
            "local_path": str(self._local_path),
            "max_memory_cache_size": self.fs_config.max_memory_cache_size,
            "default_ttl_hours": self.fs_config.default_ttl_hours,
        }
    
    async def precompute_for_upcoming_games(self) -> None:
        """Pre-compute features for upcoming games."""
        # In production: query upcoming games, pre-compute features
        pass


async def create_feature_store(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    fs_config: Dict = None
) -> 'FeatureStoreAgent':
    """Create and start Feature Store agent."""
    if config is None:
        config = AgentConfig(
            name="FeatureStore",
            interval_seconds=300,
            config={"feature_store": fs_config or {}}
        )
    
    agent = FeatureStoreAgent(config, event_bus)
    await agent.start()
    return agent