"""
Cache Adapter - Implements CacheAdapter protocol using CacheManager.
"""
from typing import Any, Optional
from statscout.core.protocols import CacheAdapter
from statscout.engine.cache import get_cache_manager


class CacheAdapterImpl:
    """Concrete implementation of CacheAdapter using CacheManager."""
    
    def __init__(self):
        self._cache = get_cache_manager()
    
    def get(self, namespace: str, key: str) -> Optional[Any]:
        """Get cached value."""
        return self._cache.get(namespace, key)
    
    def set(self, namespace: str, key: str, value: Any, ttl: int = 3600) -> None:
        """Set cached value with TTL."""
        self._cache.set(namespace, key, value, ttl)
    
    def delete(self, namespace: str, key: str) -> None:
        """Delete cached value."""
        self._cache.delete(namespace, key)
    
    def clear_namespace(self, namespace: str) -> None:
        """Clear all keys in namespace."""
        self._cache.clear_namespace(namespace)