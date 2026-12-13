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
        
        send_agent_alert(
            self.config.name, "started",
            f"Feature Store started - backend: {self.fs_config.backend.value}",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        if self._redis_client:
            await self._redis_client.close()
        
        send_agent_alert(
            self.config.name, "stopped",
            "Feature Store stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        await self._cleanup_expired()
        await self._warm_cache()
    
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
    
    # ============================================================
    # Core Feature Store Operations
    # ============================================================
    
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
    # Storage Backend Operations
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
        
        # Save to memory
        self._memory_cache[cache_key] = fs
        
        # Save to persistent storage
        if self.fs_config.backend == StorageBackend.REDIS and self._redis_client:
            try:
                await self._redis_client.setex(
                    f"features:{cache_key}",
                    int((fs.expires_at - datetime.utcnow()).total_seconds()) if fs.expires_at else 86400,
                    json.dumps(data)
                )
            except Exception as e:
                print(f"Redis save failed: {e}")
        
        # Local file storage
        try:
            file_path = self._local_path / f"{cache_key.replace(':', '_')}.json"
            with open(file_path, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            print(f"Local save failed: {e}")
    
    async def _delete_features(self, cache_key: str) -> None:
        """Delete features from storage."""
        # Memory
        self._memory_cache.pop(cache_key, None)
        
        # Redis
        if self.fs_config.backend == StorageBackend.REDIS and self._redis_client:
            try:
                await self._redis_client.delete(f"features:{cache_key}")
            except Exception:
                pass
        
        # Local file
        try:
            file_path = self._local_path / f"{cache_key.replace(':', '_')}.json"
            if file_path.exists():
                file_path.unlink()
        except Exception:
            pass
    
    async def _cleanup_expired(self) -> None:
        """Clean up expired features."""
        # Clean memory cache
        now = datetime.utcnow()
        expired_keys = [
            k for k, v in self._memory_cache.items()
            if v.expires_at and now > v.expires_at
        ]
        for k in expired_keys:
            del self._memory_cache[k]
        
        # Clean local files (files older than max TTL)
        try:
            max_age = timedelta(hours=self.fs_config.max_ttl_hours)
            for file_path in self._local_path.glob("*.json"):
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    expires_at = data.get("expires_at")
                    if expires_at:
                        exp = datetime.fromisoformat(expires_at)
                        if now > exp + max_age:
                            file_path.unlink()
                except Exception:
                    pass
        except Exception:
            pass
    
    async def _warm_cache(self) -> None:
        """Pre-warm cache with frequently accessed features."""
        # In production: pre-compute features for upcoming games/teams
        pass
    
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