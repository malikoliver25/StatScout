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
            self.event_bus.subscribe("backtest.report.request", self._on_backtest_report)
        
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
        """Send detailed picks digest with 2-3 sentence summaries, ranked by win% then edge."""
        data = event.data
        picks = data.get("picks", [])
        run_id = data.get("run_id", "")
        
        if not picks:
            return
        
        # Rank by model_prob (win%) then edge
        picks_sorted = sorted(picks, key=lambda p: (p.get("model_prob", 0), p.get("edge", 0)), reverse=True)
        
        # Send detailed picks digest (uses telegram.digest which includes fmt_pick with summaries)
        try:
            telegram.digest(picks_sorted)
            print(f"[NotificationAgent] Sent {len(picks_sorted)} picks digest to Telegram")
        except Exception as e:
            print(f"[NotificationAgent] Picks digest failed: {e}")
    
    async def _on_props_batch(self, event: Event) -> None:
        """Send detailed props digest with 2-3 sentence LLM summaries, ranked by win% then edge."""
        data = event.data
        props = data.get("props", [])
        run_id = data.get("run_id", "")
        
        if not props:
            return
        
        # Rank by model_prob (win%) then edge
        props_sorted = sorted(props, key=lambda p: (p.get("model_prob", 0), p.get("edge", 0)), reverse=True)
        
        # Send detailed props digest (uses telegram.dfs_digest which includes LLM summaries)
        try:
            telegram.dfs_digest(props_sorted, rank_by="win_prob")
            print(f"[NotificationAgent] Sent {len(props_sorted)} props digest to Telegram")
        except Exception as e:
            print(f"[NotificationAgent] Props digest failed: {e}")
    
    async def _on_parlays_generated(self, event: Event) -> None:
        """Send detailed parlays digest with 2-3 sentence LLM summaries, ranked by win% then EV."""
        data = event.data
        parlays = data.get("parlays", [])
        run_id = data.get("run_id", "")
        
        if not parlays:
            return
        
        # Rank by model_prob (win%) then EV
        parlays_sorted = sorted(parlays, key=lambda p: (p.get("model_prob", 0), p.get("ev", 0)), reverse=True)
        
        # Send detailed parlays digest (uses telegram.parlay_digest which includes LLM summaries)
        try:
            telegram.parlay_digest(parlays_sorted)
            print(f"[NotificationAgent] Sent {len(parlays_sorted)} parlays digest to Telegram")
        except Exception as e:
            print(f"[NotificationAgent] Parlays digest failed: {e}")
    
    async def _on_sgps_generated(self, event: Event) -> None:
        """Send detailed SGPs digest with 2-3 sentence LLM summaries, ranked by win% then EV."""
        data = event.data
        sgps = data.get("sgps", [])
        run_id = data.get("run_id", "")
        
        if not sgps:
            return
        
        # Rank by joint win% (SGP dicts carry joint_prob, not model_prob) then EV
        sgps_sorted = sorted(sgps, key=lambda p: (p.get("joint_prob") or p.get("model_prob", 0), p.get("ev", 0)), reverse=True)
        
        # SGPs are same format as parlays with same_game flag
        try:
            telegram.parlay_digest(sgps_sorted)
            print(f"[NotificationAgent] Sent {len(sgps_sorted)} SGPs digest to Telegram")
        except Exception as e:
            print(f"[NotificationAgent] SGPs digest failed: {e}")
    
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

    async def _on_backtest_report(self, event: Event) -> None:
        """Generate and send weekly backtest report to Telegram."""
        data = event.data
        sport = data.get("sport", "all")
        market = data.get("market", "all")
        days_back = data.get("days_back", 7)
        
        try:
            report = await self._generate_backtest_report(sport, market, days_back)
            telegram.push(f"StatScout Weekly Backtest Report ({days_back}d)", report)
            print(f"[NotificationAgent] Weekly backtest report sent to Telegram")
        except Exception as e:
            print(f"[NotificationAgent] Backtest report failed: {e}")

    async def _generate_backtest_report(self, sport: str, market: str, days_back: int) -> str:
        """Generate weekly backtest report using analytical views."""
        if not self._db:
            return "No DB connection for backtest report"
        
        try:
            # Build WHERE clause
            sport_where = "" if sport == "all" else f"AND sport = '{sport}'"
            market_where = "" if market == "all" else f"AND market = '{market}'"
            
            # Get performance from views
            perf_rows = self._db.execute(f"""
                SELECT sport, market, total_picks, hit_rate, avg_edge, avg_model_prob,
                       avg_clv_delta, clv_beat_rate, total_units_pnl, avg_units_pnl
                FROM v_picks_performance
                WHERE total_picks > 0 {sport_where} {market_where}
                ORDER BY sport, market
            """).fetchall()
            
            # Get sport-level summary
            sport_rows = self._db.execute(f"""
                SELECT sport, total_picks, hit_rate, avg_edge, avg_model_prob,
                       avg_clv_delta, clv_beat_rate
                FROM v_picks_performance_sport
                WHERE total_picks > 0 {sport_where}
                ORDER BY sport
            """).fetchall()
            
            # Get monthly trend (last 6 months)
            month_rows = self._db.execute(f"""
                SELECT sport, year_month, total_picks, hit_rate, avg_edge, avg_model_prob, avg_clv_delta
                FROM v_picks_performance_month
                WHERE year_month >= strftime('%Y-%m', 'now', '-{days_back} days')
                ORDER BY sport, year_month
            """).fetchall()
            
            # Get prop performance if available
            prop_rows = self._db.execute(f"""
                SELECT sport, market, total_props, hit_rate, avg_edge, avg_model_prob,
                       avg_clv_delta, clv_beat_rate
                FROM v_props_performance
                WHERE total_props > 0 {sport_where} {market_where}
                ORDER BY sport, market
            """).fetchall()
            
            # Get CLV breakdown
            clv_rows = self._db.execute(f"""
                SELECT sport, market, avg_clv_delta, clv_beat_rate, total_graded
                FROM v_clv_breakdown
                WHERE total_graded > 0 {sport_where} {market_where}
                ORDER BY sport, market
            """).fetchall()
            
            # Build report
            lines = [
                f"📊 Weekly Backtest Report (Last {days_back} days)",
                f"{'='*40}",
                ""
            ]
            
            # Sport summary
            if sport_rows:
                lines.append("🏈 SPORT SUMMARY")
                for r in sport_rows:
                    lines.append(
                        f"  {r['sport'].replace('_', ' ').title()}: "
                        f"{r['total_picks']} picks | "
                        f"{r['hit_rate']:.1%} hit | "
                        f"{r['avg_edge']:+.2%} edge | "
                        f"{r['avg_model_prob']:.0%} model | "
                        f"CLV {r['avg_clv_delta']:+.1%} ({r['clv_beat_rate']:.0%} beat)"
                    )
                lines.append("")
            
            # Market breakdown
            if perf_rows:
                lines.append("📈 MARKET BREAKDOWN")
                for r in perf_rows:
                    lines.append(
                        f"  {r['sport'].replace('_', ' ').title()} {r['market'].title()}: "
                        f"{r['total_picks']} picks | "
                        f"{r['hit_rate']:.1%} hit | "
                        f"{r['avg_edge']:+.2%} edge | "
                        f"CLV {r['avg_clv_delta']:+.1%} ({r['clv_beat_rate']:.0%} beat) | "
                        f"PnL {r['total_units_pnl']:+.2f}u"
                    )
                lines.append("")
            
            # CLV breakdown
            if clv_rows:
                lines.append("🎯 CLV BREAKDOWN")
                for r in clv_rows:
                    lines.append(
                        f"  {r['sport'].replace('_', ' ').title()} {r['market'].title()}: "
                        f"{r['avg_clv_delta']:+.1%} avg | "
                        f"{r['clv_beat_rate']:.0%} beat rate | "
                        f"{r['total_graded']} graded"
                    )
                lines.append("")
            
            # Monthly trend (last 3 months)
            if month_rows:
                lines.append("📅 RECENT MONTHLY TREND")
                current_sport = None
                for r in month_rows:
                    if r['sport'] != current_sport:
                        current_sport = r['sport']
                        lines.append(f"  {r['sport'].replace('_', ' ').title()}:")
                    lines.append(
                        f"    {r['year_month']}: {r['total_picks']} picks | "
                        f"{r['hit_rate']:.1%} hit | "
                        f"{r['avg_edge']:+.2%} edge | "
                        f"CLV {r['avg_clv_delta']:+.1%}"
                    )
                lines.append("")
            
            # Props summary
            if prop_rows:
                lines.append("🎲 PROP PERFORMANCE")
                for r in prop_rows:
                    lines.append(
                        f"  {r['sport'].replace('_', ' ').title()} {r['market'].title()}: "
                        f"{r['total_props']} props | "
                        f"{r['hit_rate']:.1%} hit | "
                        f"{r['avg_edge']:+.2%} edge | "
                        f"CLV {r['avg_clv_delta']:+.1%} ({r['clv_beat_rate']:.0%} beat)"
                    )
                lines.append("")
            
            lines.append(f"{'='*40}")
            lines.append("Generated from analytical views (v_picks_performance, etc.)")
            
            return "\n".join(lines)
            
        except Exception as e:
            return f"Backtest report error: {e}"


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