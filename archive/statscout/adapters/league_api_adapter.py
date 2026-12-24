"""
League API Adapter - Implements LeagueAPIAdapter protocol.
"""
from typing import List, Dict, Any, Optional
from statscout.core.protocols import LeagueAPIAdapter
from statscout.fetch.league_apis import (
    cfbd_drives,
    nba_team_advanced,
    wnba_team_advanced,
    nfl_pbp_matchup,
)


class LeagueAPIAdapterImpl:
    """Concrete implementation of LeagueAPIAdapter."""
    
    async def get_team_pace(self, league: str, team_abbr: str) -> float:
        """Get team pace (possessions per 48 min for NBA, plays per game for NFL)."""
        if "nba" in league or "wnba" in league:
            data = await nba_team_advanced()
            return data.get(team_abbr, {}).get("pace", 100.0)
        elif "nfl" in league or "ncaaf" in league:
            data = await cfbd_drives()
            return data.get(team_abbr, {}).get("pace", 65.0)
        return 100.0
    
    async def get_h2h_history(
        self,
        league: str,
        team_a: str,
        team_b: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get head-to-head history."""
        if "nfl" in league:
            return await nfl_pbp_matchup(team_a, team_b)
        return []
    
    async def get_recent_form(
        self,
        league: str,
        team_abbr: str,
        n_games: int = 5,
    ) -> Dict[str, Any]:
        """Get recent form/streak."""
        # Placeholder - could use scoreboard history
        return {}