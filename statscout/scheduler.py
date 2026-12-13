"""
League scheduler and active league detection.
Extracted from main.py for clean separation of concerns.
"""
import time
from typing import List

from statscout.fetch import odds as odds_api
from statscout.fetch import schedule as schedule_mod
from statscout.engine.cache import get_cache_manager


def _active_leagues_today(rotation: List[str]) -> List[str]:
    """Return configured leagues that have events today, using the free
    /sports/ endpoint (no Odds-API credits consumed). Skips offseason leagues
    so we never burn 3 credits on an empty Odds API call."""
    cache = get_cache_manager()
    cached = cache.get("active_leagues_today", tuple(rotation))
    if cached is not None:
        return cached

    try:
        sports_list = odds_api.sports(None)
    except Exception:
        # network error: serve the last good active list (or full rotation only if never probed)
        cached = cache.get("active_leagues_today", tuple(rotation))
        return cached if cached is not None else list(rotation)

    active_keys = {s.get("key") for s in sports_list if s.get("active")}
    active = [s for s in rotation if s in active_keys]
    cache.set("active_leagues_today", tuple(rotation), active, ttl=3600)
    return active


def get_slate_events(sport: str) -> dict:
    """Get slate events for a sport from schedule module."""
    return schedule_mod.get_slate_events(sport)


def set_slate_events(sport: str, events: list) -> None:
    """Store slate events for a sport."""
    schedule_mod.set_slate_events(sport, events)


def warm_match_espn_ev(sport: str) -> None:
    """Warm _MATCH_ESPN_EV for all events in the slate."""
    schedule_mod.warm_match_espn_ev(sport)


def clear_schedule_memos() -> None:
    """Clear all per-run schedule memos."""
    schedule_mod.clear_memos()


def get_slate_event(sport: str, odds_event_id: str):
    """Get event from slate cache."""
    return schedule_mod.get_slate_event(sport, odds_event_id)