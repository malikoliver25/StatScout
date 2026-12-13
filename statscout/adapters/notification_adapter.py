"""
Notification Adapter - Implements NotificationAdapter protocol using Telegram.
"""
from typing import List, Dict, Any, Optional
from statscout.core.protocols import NotificationAdapter
from statscout.notify.telegram import push, digest


class NotificationAdapterImpl:
    """Concrete implementation of NotificationAdapter (Telegram)."""
    
    async def send_message(self, message: str, parse_mode: Optional[str] = None) -> bool:
        """Send text message."""
        return await push("StatScout", message, priority=3)
    
    async def send_picks(self, picks: List[Dict], summary: str) -> bool:
        """Send formatted picks."""
        return await digest(picks)
    
    async def send_parlays(self, parlays: List[Dict], teaser: Dict = None) -> bool:
        """Send formatted parlays."""
        from statscout.notify.telegram import parlay_digest
        return await parlay_digest(parlays, teaser)
    
    async def send_dfs_digest(self, props: List[Dict], event_notes: Dict = None, rank_by: str = "win_prob") -> bool:
        """Send DFS digest."""
        from statscout.notify.telegram import dfs_digest
        return await dfs_digest(props, event_notes, rank_by)