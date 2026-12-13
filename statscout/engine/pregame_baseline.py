"""
PregameBaselineStore - Encapsulates pregame baseline storage.
Replaces the global _pregame_baseline dict with a proper class.
"""
from typing import Dict, Any, Optional
import threading


class PregameBaselineStore:
    """Thread-safe store for pregame baseline data (spread/total)."""
    
    def __init__(self):
        self._data: Dict[str, Dict[str, float]] = {}
        self._lock = threading.RLock()
    
    def set_spread(self, event_id: str, spread: float) -> None:
        """Set pregame spread for an event."""
        with self._lock:
            if event_id not in self._data:
                self._data[event_id] = {}
            self._data[event_id]["game_spread"] = spread
    
    def set_total(self, event_id: str, total: float) -> None:
        """Set pregame total for an event."""
        with self._lock:
            if event_id not in self._data:
                self._data[event_id] = {}
            self._data[event_id]["game_total"] = total
    
    def get_spread(self, event_id: str) -> Optional[float]:
        """Get pregame spread for an event."""
        with self._lock:
            return self._data.get(event_id, {}).get("game_spread")
    
    def get_total(self, event_id: str) -> Optional[float]:
        """Get pregame total for an event."""
        with self._lock:
            return self._data.get(event_id, {}).get("game_total")
    
    def get(self, event_id: str) -> Dict[str, float]:
        """Get all baseline data for an event."""
        with self._lock:
            return self._data.get(event_id, {}).copy()
    
    def clear(self) -> None:
        """Clear all data."""
        with self._lock:
            self._data.clear()
    
    def __contains__(self, event_id: str) -> bool:
        with self._lock:
            return event_id in self._data
    
    def items(self):
        """Iterate over all event baselines."""
        with self._lock:
            return list(self._data.items())


# Global instance
_pregame_baseline_store = PregameBaselineStore()


def get_pregame_baseline_store() -> PregameBaselineStore:
    """Get the global pregame baseline store."""
    return _pregame_baseline_store