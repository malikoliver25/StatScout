"""
Unified Notification Agent - handles all outbound notifications.
Replaces direct telegram calls scattered in main.py.
"""
import asyncio
import uuid
from typing import Dict, List, Optional, Any

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..notify import telegram
from .. import db as dbmod


class NotificationAgent(BaseAgent):
    """Centralized notification handler."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._config = config.config if hasattr(config, 'config') else {}
    
    async def _on_start(self) -> None:
        """Initialize notification agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("notification.send", self._on_send_notification)
            self.event_bus.subscribe("picks.generated", self._on_picks_generated)
            self.event_bus.subscribe("daily.summary.request", self._on_daily_summary_request)
            self.event_bus.subscribe("alert.send", self._on_alert)
        
        print("[NotificationAgent] Started")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        if self._db:
            self._db.close()
        print("[NotificationAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic check."""
        pass
    
    async def _on_send_notification(self, event: Event) -> None:
        """Send a single notification (pick alert, etc.)."""
        data = event.data
        message = data.get("message", "")
        priority = data.get("priority", 2)
        tags = data.get("tags", [])
        
        try:
            telegram.push(message, priority=priority, tags=tags)
            print(f"[NotificationAgent] Sent notification: {message[:50]}...")
        except Exception as e:
            print(f"[NotificationAgent] Failed to send notification: {e}")
    
    async def _on_picks_generated(self, event: Event) -> None:
        """Send individual pick alerts + batch summary."""
        data = event.data
        picks = data.get("picks", [])
        run_id = data.get("run_id", "")
        
        if not picks:
            return
        
        # Send individual pick alerts
        for pick in picks:
            await self._send_pick_alert(pick)
        
        # Send batch summary
        await self._send_batch_summary(picks, run_id)
    
    async def _send_pick_alert(self, pick: Dict) -> None:
        """Format and send a single pick alert."""
        sport = pick.get("sport", "").replace("_", " ").upper()
        market = pick.get("market", "")
        side = pick.get("side", "")
        model_prob = pick.get("model_prob", 0)
        edge = pick.get("edge", 0)
        best_price = pick.get("best_price")
        point = pick.get("point")
        stake = pick.get("stake", 0)
        
        # Format point
        pt_str = f" {point:+.1f}" if point is not None else ""
        
        # Format price
        price_str = f" @ {best_price}" if best_price else ""
        
        # Format stake
        stake_str = f" | {stake:.1f}u" if stake else ""
        
        # Format edge
        edge_str = f" | Edge: {edge:+.1%}" if edge else ""
        
        # Format model prob
        prob_str = f" | P={model_prob:.0%}" if model_prob else ""
        
        message = f"🎯 {sport}: {market}{pt_str}{price_str}{stake_str}{prob_str}{edge_str}"
        
        try:
            telegram.push(message, priority=3, tags=["pick", "alert"])
        except Exception as e:
            print(f"[NotificationAgent] Pick alert failed: {e}")
    
    async def _send_batch_summary(self, picks: List[Dict], run_id: str) -> None:
        """Send batch summary of all picks."""
        if not picks:
            return
        
        total_stake = sum((p.get("stake") or 0) for p in picks)
        sports = {}
        for p in picks:
            s = p.get("sport", "").replace("_", " ").upper()
            sports[s] = sports.get(s, 0) + 1
        
        sport_str = ", ".join(f"{s}: {c}" for s, c in sports.items())
        
        message = (
            f"📋 StatScout Picks — {run_id}\n"
            f"Total: {len(picks)} picks | Exposure: {total_stake:.1f}u\n"
            f"Sports: {sport_str}"
        )
        
        try:
            telegram.push(message, priority=2, tags=["summary", "batch"])
        except Exception as e:
            print(f"[NotificationAgent] Batch summary failed: {e}")
    
    async def _on_daily_summary_request(self, event: Event) -> None:
        """Generate and send daily summary (P&L, CLV, etc.)."""
        data = event.data
        request_id = data.get("request_id")
        
        # Query recent performance from DB
        summary = await self._generate_daily_summary()
        
        if self.event_bus:
            await self.event_bus.publish("daily.summary.response", {
                "request_id": request_id,
                "summary": summary,
            })
    
    async def _generate_daily_summary(self) -> str:
        """Generate daily performance summary."""
        if not self._db:
            return "No DB connection"
        
        try:
            # Last 24 hours performance
            rows = self._db.execute("""
                SELECT result, units, sport, clv_delta
                FROM picks 
                WHERE ts > (SELECT COALESCE(MAX(ts), 0) - 86400 FROM picks)
                AND result IN ('win', 'loss', 'push')
                ORDER BY ts DESC
            """).fetchall()
            
            if not rows:
                return "📋 Daily Summary: No graded picks in last 24h"
            
            wins = sum(1 for r in rows if r["result"] == "win")
            losses = sum(1 for r in rows if r["result"] == "loss")
            pushes = sum(1 for r in rows if r["result"] == "push")
            units = sum(r["units"] or 0 for r in rows)
            avg_clv = sum(r["clv_delta"] or 0 for r in rows) / len(rows) if rows else 0
            
            return (
                f"📋 Daily Summary (24h)\n"
                f"Record: {wins}W-{losses}L-{pushes}P\n"
                f"Units: {units:+.2f}u\n"
                f"Avg CLV: {avg_clv:+.1%}"
            )
        except Exception as e:
            return f"Daily summary error: {e}"
    
    async def _on_alert(self, event: Event) -> None:
        """Send high-priority alert."""
        data = event.data
        title = data.get("title", "Alert")
        message = data.get("message", "")
        priority = data.get("priority", 5)
        
        full_message = f"🚨 {title}: {message}"
        
        try:
            telegram.push(full_message, priority=priority, tags=["alert"])
        except Exception as e:
            print(f"[NotificationAgent] Alert failed: {e}")


async def create_notification_agent(config: AgentConfig = None, event_bus: EventBus = None) -> NotificationAgent:
    """Create and start NotificationAgent."""
    if config is None:
        config = AgentConfig(
            name="NotificationAgent",
            interval_seconds=0,  # Event-driven
            config={}
        )
    agent = NotificationAgent(config, event_bus)
    await agent.start()
    return agent