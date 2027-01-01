"""
Core infrastructure for StatScout.
DI container, protocols, and shared utilities.
"""
from .di import ServiceContainer, get_container, configure_services, resolve, register, register_instance
from .protocols import (
    OddsProvider,
    ESPNProvider,
    DatabaseAdapter,
    CacheAdapter,
    NotificationAdapter,
    CSVCacheAdapter,
    LeagueAPIAdapter,
    ResearchAdapter,
    GameEvent,
    Pick,
    TeamContext,
)

__all__ = [
    # DI
    "ServiceContainer",
    "get_container",
    "configure_services",
    "resolve",
    "register",
    "register_instance",
    # Protocols
    "OddsProvider",
    "ESPNProvider",
    "DatabaseAdapter",
    "CacheAdapter",
    "NotificationAdapter",
    "CSVCacheAdapter",
    "LeagueAPIAdapter",
    "ResearchAdapter",
    # DTOs
    "GameEvent",
    "Pick",
    "TeamContext",
]