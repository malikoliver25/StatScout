"""
CSV Cache Adapter - Implements CSVCacheAdapter protocol.
"""
from typing import Dict, List, Any, Optional
from statscout.core.protocols import CSVCacheAdapter
from statscout.fetch.csv_cache import (
    get_depth_chart,
    get_injuries,
    get_team_injuries,
    get_schedule,
    get_game_weather,
    download_csv,
)


class CSVCacheAdapterImpl:
    """Concrete implementation of CSVCacheAdapter."""
    
    def get_depth_chart(self, season: int) -> Dict[str, Dict[str, str]]:
        """Get QB depth chart (starter + backup)."""
        return get_depth_chart(season)
    
    def get_injuries(self, season: int) -> List[Dict[str, Any]]:
        """Get injuries for season."""
        return get_injuries(season)
    
    def get_team_injuries(self, team: str, season: int) -> List[Dict[str, Any]]:
        """Get injuries for a specific team."""
        return get_team_injuries(team, season)
    
    def get_schedules(self, season: int) -> List[Dict[str, Any]]:
        """Get schedules with weather."""
        return get_schedule(season)
    
    def get_game_weather(self, game_id: str, season: int) -> Optional[Dict[str, Any]]:
        """Get weather for a specific game."""
        return get_game_weather(game_id, season)
    
    def warm_cache(self, season: int) -> None:
        """Pre-warm all caches for a season."""
        for name in ['depth_charts', 'injuries', 'schedules']:
            download_csv(name, season, force=True)