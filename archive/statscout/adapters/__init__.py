"""
Adapters Layer - External service implementations.
Wraps external APIs, databases, caches, notifications.
"""
from .odds_adapter import OddsProviderAdapter
from .espn_adapter import ESPNProviderAdapter
from .db_adapter import DatabaseAdapter
from .cache_adapter import CacheAdapter
from .notification_adapter import NotificationAdapter
from .csv_cache_adapter import CSVCacheAdapter
from .league_api_adapter import LeagueAPIAdapter

__all__ = [
    "OddsProviderAdapter",
    "ESPNProviderAdapter", 
    "DatabaseAdapter",
    "CacheAdapter",
    "NotificationAdapter",
    "CSVCacheAdapter",
    "LeagueAPIAdapter",
]