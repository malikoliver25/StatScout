"""
ESPN Provider Adapter - Implements ESPNProvider protocol.
"""
from typing import List, Dict, Any, Optional
from statscout.core.protocols import ESPNProvider
from statscout.fetch.espn import scoreboard, event_details, teams


class ESPNProviderAdapter:
    """Concrete implementation of ESPNProvider."""
    
    async def fetch_scoreboard(
        self,
        sport: str,
        date: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch scoreboard/events for a sport."""
        return await scoreboard(sport, date)
    
    async def fetch_team_details(
        self,
        sport: str,
        team_id: str,
    ) -> Dict[str, Any]:
        """Fetch team roster, injuries, etc."""
        return await event_details(sport, team_id)
    
    async def fetch_schedule(
        self,
        sport: str,
        season: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch full season schedule."""
        return await teams(sport)