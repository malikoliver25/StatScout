"""
CacheManager - Centralized cache management with TTL and eviction.
Replaces all function-attribute caches scattered across modules.
"""
import time
import threading
from typing import Any, Dict, Optional, Callable
from functools import wraps
from dataclasses import dataclass


@dataclass
class CacheEntry:
    """Single cache entry with TTL."""
    value: Any
    timestamp: float
    ttl: float


class CacheManager:
    """Thread-safe cache manager with TTL support."""
    
    def __init__(self, default_ttl: float = 3600.0):
        self._caches: Dict[str, Dict[str, 'CacheEntry']] = {}
        self._lock = threading.RLock()
        self._default_ttl = default_ttl
    
    def get(self, namespace: str, key: str) -> Optional[Any]:
        """Get value from cache if not expired."""
        with self._lock:
            if namespace not in self._caches:
                return None
            entry = self._caches[namespace].get(key)
            if entry is None:
                return None
            if time.time() - entry.timestamp > entry.ttl:
                del self._caches[namespace][key]
                return None
            return entry.value
    
    def set(self, namespace: str, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Set value in cache with TTL."""
        with self._lock:
            if namespace not in self._caches:
                self._caches[namespace] = {}
            self._caches[namespace][key] = CacheEntry(
                value=value,
                timestamp=time.time(),
                ttl=ttl or self._default_ttl
            )
    
    def delete(self, namespace: str, key: str) -> bool:
        """Delete a specific key from cache."""
        with self._lock:
            if namespace in self._caches and key in self._caches[namespace]:
                del self._caches[namespace][key]
                return True
            return False
    
    def clear_namespace(self, namespace: str) -> int:
        """Clear all keys in a namespace. Returns count of deleted entries."""
        with self._lock:
            if namespace in self._caches:
                count = len(self._caches[namespace])
                del self._caches[namespace]
                return count
            return 0
    
    def clear_all(self) -> int:
        """Clear all caches. Returns total count of deleted entries."""
        with self._lock:
            total = sum(len(c) for c in self._caches.values())
            self._caches.clear()
            return total
    
    def get_or_compute(self, namespace: str, key: str, 
                       compute_fn: Callable[[], Any], 
                       ttl: Optional[float] = None) -> Any:
        """Get from cache or compute and cache."""
        value = self.get(namespace, key)
        if value is not None:
            return value
        value = compute_fn()
        self.set(namespace, key, value, ttl)
        return value
    
    def clear_expired(self) -> int:
        """Remove all expired entries. Returns count of deleted entries."""
        with self._lock:
            count = 0
            now = time.time()
            for namespace in list(self._caches.keys()):
                for key in list(self._caches[namespace].keys()):
                    entry = self._caches[namespace][key]
                    if now - entry.timestamp > entry.ttl:
                        del self._caches[namespace][key]
                        count += 1
                if not self._caches[namespace]:
                    del self._caches[namespace]
            return count


# Global cache manager instance
_cache_manager = CacheManager()


def get_cache_manager() -> 'CacheManager':
    """Get the global cache manager instance."""
    return _cache_manager


# Decorator for easy caching
def cached(namespace: str, ttl: float = 3600.0, key_fn: Callable = None):
    """Decorator to cache function results."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_fn:
                key = key_fn(*args, **kwargs)
            else:
                key = f"{fn.__name__}:{args}:{tuple(sorted(kwargs.items()))}"
            
            return get_cache_manager().get_or_compute(
                namespace=namespace,
                key=key,
                compute_fn=lambda: fn(*args, **kwargs),
                ttl=ttl
            )
        return wrapper
    return decorator


# Migration helpers for existing function-attribute caches
def migrate_function_cache(fn, namespace: str, key: str, ttl: float = 3600.0) -> None:
    """Migrate a function-attribute cache to CacheManager."""
    cache_attr = getattr(fn, '_cache', None)
    if cache_attr is not None:
        timestamp, value = cache_attr
        if time.time() - timestamp < 3600:  # Only migrate if not expired
            get_cache_manager().set(namespace, key, value, ttl=ttl)
        # Clear the old cache
        if hasattr(fn, '_cache'):
            delattr(fn, '_cache')


# Backward-compatible cache access for existing code
def get_cache(namespace: str, key: str) -> Optional[Any]:
    """Get value from cache (backward compatible)."""
    return get_cache_manager().get(namespace, key)


def set_cache(namespace: str, key: str, value: Any, ttl: Optional[float] = None) -> None:
    """Set value in cache (backward compatible)."""
    get_cache_manager().set(namespace, key, value, ttl)


def clear_namespace(namespace: str) -> int:
    """Clear namespace (backward compatible)."""
    return get_cache_manager().clear_namespace(namespace)


def clear_all_caches() -> int:
    """Clear all caches."""
    return get_cache_manager().clear_all()


@dataclass
class CacheEntry:
    """Single cache entry with TTL."""
    value: Any
    timestamp: float
    ttl: float