"""
Serving Module - Online/Offline feature serving implementations.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union, Callable
from enum import Enum
import asyncio

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class ServingMode(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    HYBRID = "hybrid"


class FeatureValueType(str, Enum):
    SCALAR = "scalar"
    VECTOR = "vector"
    TENSOR = "tensor"


@dataclass
class FeatureValue:
    """A feature value with metadata."""
    feature_name: str
    value: Any
    entity_id: str
    event_timestamp: datetime
    created_timestamp: datetime = field(default_factory=datetime.utcnow)
    value_type: FeatureValueType = FeatureValueType.SCALAR
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureVector:
    """A vector of feature values for an entity."""
    entity_id: str
    features: Dict[str, Any]
    event_timestamp: datetime
    feature_names: List[str] = field(default_factory=list)


@dataclass
class FeatureStoreConfig:
    """Configuration for feature store."""
    # Online store
    online_store_type: str = "redis"  # redis, memory
    redis_url: str = "redis://localhost:6379"
    online_ttl_seconds: int = 3600
    
    # Offline store
    offline_store_type: str = "parquet"  # parquet, delta, iceberg
    offline_path: str = "./feature_store/offline"
    
    # Registry
    registry_type: str = "memory"  # memory, redis, sql
    
    # Serving
    default_ttl_seconds: int = 3600
    max_vector_size: int = 1000
    
    # Materialization
    materialization_interval_minutes: int = 60
    materialization_lookback_hours: int = 24


class OnlineStore:
    """Online feature store for low-latency serving."""
    
    def __init__(self, config: FeatureStoreConfig, redis_client=None):
        self.config = config
        self._redis = redis_client
        self._local_cache: Dict[str, Any] = {}
        self._cache_ttl = config.online_ttl_seconds
    
    async def initialize(self):
        """Initialize the online store."""
        if not REDIS_AVAILABLE and self.config.online_store_type == "redis":
            raise RuntimeError("redis-py not installed")
        
        if self.config.online_store_type == "redis" and not self._redis:
            self._redis = redis.from_url(self.config.redis_url)
    
    async def get(self, entity_id: str, feature_names: List[str]) -> Dict[str, Any]:
        """Get feature values for entity."""
        if not self._redis:
            # Fallback to local cache
            return {k: v for k, v in self._local_cache.get(f"entity:{entity_id}", {}).items() 
                   if k in feature_names}
        
        # Get from Redis
        key = f"features:{entity_id}"
        values = await self._redis.hmget(key, *feature_names)
        return {name: json.loads(v) if v else None 
                for name, v in zip(feature_names, values)}
    
    async def get_many(self, entity_ids: List[str], feature_names: List[str]) -> Dict[str, Dict[str, Any]]:
        """Get feature values for multiple entities."""
        if not self._redis:
            return {eid: {k: v for k, v in self._local_cache.get(f"entity:{eid}", {}).items() 
                         if k in feature_names} 
                    for eid in entity_ids}
        
        # Batch get from Redis
        pipe = self._redis.pipeline()
        for eid in entity_ids:
            pipe.hmget(f"features:{eid}", *feature_names)
        results = await pipe.execute()
        
        return {eid: {name: json.loads(v) if v else None 
                      for name, v in zip(feature_names, values)}
                for eid, values in zip(entity_ids, results)}
    
    async def put(self, entity_id: str, features: Dict[str, Any], 
                 timestamp: datetime = None, ttl: int = None) -> bool:
        """Put feature values for entity."""
        timestamp = timestamp or datetime.utcnow()
        ttl = ttl or self.config.online_ttl_seconds
        
        if not self._redis:
            # Local cache
            if entity_id not in self._local_cache:
                self._local_cache[entity_id] = {}
            self._local_cache[entity_id].update(features)
            self._local_cache[entity_id]["_timestamp"] = datetime.utcnow().isoformat()
            return True
        
        # Store in Redis with TTL
        key = f"features:{entity_id}"
        mapping = {k: json.dumps(v) for k, v in features.items()}
        await self._redis.hset(key, mapping=mapping)
        await self._redis.expire(key, ttl)
        
        # Update timestamp
        await self._redis.hset(key, "_timestamp", datetime.utcnow().isoformat())
        return True
    
    async def delete(self, entity_id: str, feature_names: List[str] = None) -> bool:
        """Delete feature values."""
        if not self._redis:
            if entity_id in self._local_cache:
                if feature_names:
                    for f in feature_names:
                        self._local_cache[entity_id].pop(f, None)
                else:
                    self._local_cache.pop(entity_id, None)
            return True
        
        if feature_names:
            await self._redis.hdel(f"features:{entity_id}", *feature_names)
        else:
            await self._redis.delete(f"features:{entity_id}")
        return True
    
    async def get_entity_ids(self, prefix: str = "") -> List[str]:
        """Get all entity IDs matching prefix."""
        if not self._redis:
            return [k.replace("entity:", "") for k in self._local_cache.keys() 
                   if k.startswith(f"entity:{prefix}")]
        
        pattern = f"features:{prefix}*"
        keys = await self._redis.keys(pattern)
        return [k.decode().replace("features:", "") for k in keys]
    
    async def get_ttl(self, entity_id: str) -> int:
        """Get TTL for entity."""
        if not self._redis:
            return 0
        return await self._redis.ttl(f"features:{entity_id}")


class OfflineStore:
    """Offline feature store for batch processing and training."""
    
    def __init__(self, config: FeatureStoreConfig):
        self.config = config
        self._path = config.offline_path
        self._ensure_path()
    
    def _ensure_path(self):
        """Ensure offline store path exists."""
        import os
        os.makedirs(self._path, exist_ok=True)
    
    async def write_feature_vector(self, 
                                  feature_vector: Dict[str, Any],
                                  feature_names: List[str],
                                  entity_ids: List[str],
                                  event_timestamps: List[datetime],
                                  feature_group: str = "default") -> str:
        """Write feature vectors to offline store."""
        if not PANDAS_AVAILABLE:
            raise RuntimeError("pandas not installed. Install with: pip install pandas")
        
        # Create DataFrame
        data = {
            "entity_id": entity_ids,
            "event_timestamp": event_timestamps,
        }
        for name in feature_names:
            data[name] = [fv.get(name) for fv in feature_vector]
        
        df = pd.DataFrame(data)
        
        # Partition by date
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        file_path = f"{self._path}/{feature_group}/date={date_str}/features.parquet"
        
        import os
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        # Append or create
        if os.path.exists(file_path):
            existing = pd.read_parquet(file_path)
            df = pd.concat([existing, df], ignore_index=True)
        
        df.to_parquet(file_path, index=False)
        return file_path
    
    async def read_feature_vectors(self,
                                  entity_ids: List[str],
                                  feature_names: List[str],
                                  start_time: datetime,
                                  end_time: datetime,
                                  feature_group: str = "default") -> "pd.DataFrame":
        """Read feature vectors from offline store."""
        if not PANDAS_AVAILABLE:
            raise RuntimeError("pandas not installed")
        
        # Read all parquet files in date range
        import os
        import glob
        
        files = []
        current = start_time
        while current <= end_time:
            date_str = current.strftime("%Y-%m-%d")
            file_path = f"{self._path}/{feature_group}/date={date_str}/features.parquet"
            if os.path.exists(file_path):
                files.append(file_path)
            current += timedelta(days=1)
        
        if not files:
            return pd.DataFrame()
        
        # Read and filter
        dfs = [pd.read_parquet(f) for f in files]
        df = pd.concat(dfs, ignore_index=True)
        
        # Filter
        df = df[df["entity_id"].isin(entity_ids)]
        df = df[(df["event_timestamp"] >= start_time) & (df["event_timestamp"] <= end_time)]
        
        return df[["entity_id", "event_timestamp"] + feature_names]
    
    async def get_feature_statistics(self, 
                                    feature_names: List[str],
                                    start_time: datetime,
                                    end_time: datetime,
                                    feature_group: str = "default") -> Dict[str, Dict]:
        """Get feature statistics for monitoring."""
        df = await self.read_feature_vectors(
            entity_ids=[],  # All entities
            feature_names=feature_names,
            start_time=start_time,
            end_time=end_time,
            feature_group=feature_group,
        )
        
        if df.empty:
            return {}
        
        stats = {}
        for name in feature_names:
            if name in df.columns:
                col = df[name].dropna()
                if len(col) > 0:
                    stats[name] = {
                        "count": len(col),
                        "mean": float(col.mean()) if col.dtype.kind in 'fc' else None,
                        "std": float(col.std()) if col.dtype.kind in 'fc' else None,
                        "min": float(col.min()) if col.dtype.kind in 'fc' else None,
                        "max": float(col.max()) if col.dtype.kind in 'fc' else None,
                        "null_count": int(df[name].isna().sum()),
                    }
        
        return stats


# ============================================================
# Convenience
# ============================================================

async def create_online_store(config: FeatureStoreConfig = None, redis_client=None) -> OnlineStore:
    """Create and initialize online store."""
    config = config or FeatureStoreConfig()
    store = OnlineStore(config, redis_client)
    await store.initialize()
    return store


async def create_offline_store(config: FeatureStoreConfig = None) -> OfflineStore:
    """Create and initialize offline store."""
    config = config or FeatureStoreConfig()
    return OfflineStore(config)