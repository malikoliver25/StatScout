"""
Odds Provider Adapter - Implements OddsProvider protocol.
"""
from typing import List, Dict, Any, Optional
from statscout.core.protocols import OddsProvider
from statscout.fetch.odds import events, event_odds
from statscout import db as dbmod


class OddsProviderAdapter:
    """Concrete implementation of OddsProvider using The Odds API."""
    
    def __init__(self, db=None):
        self._db = db or dbmod.connect()
        self._bookmakers = "pinnacle,draftkings,fanduel,betmgm,caesars,espnbet"
    
    async def fetch_odds(
        self,
        sport: str,
        markets: List[str],
        regions: Optional[List[str]] = None,
        date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch odds for a sport/markets."""
        return await events(
            self._db, sport, self._bookmakers, markets, date_from=date
        )
    
    async def fetch_live_odds(
        self,
        sport: str,
        event_ids: List[str],
        markets: List[str],
    ) -> List[Dict[str, Any]]:
        """Fetch live odds for specific events."""
        results = []
        for event_id in event_ids:
            data = await event_odds(self._db, sport, event_id, self._bookmakers, markets)
            if data:
                results.append(data)
        return results