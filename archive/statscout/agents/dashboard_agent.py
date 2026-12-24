"""
Performance Comparison Dashboard Agent - Phase 2 & 4.
Compares agent vs production performance, shows CLV tracking, win rates, ROI.
"""
import asyncio
import datetime
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .shadow import ShadowLedger, get_shadow_ledger
from .. import db as dbmod


class ComparisonPeriod(str, Enum):
    """Time periods for comparison."""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    ALL_TIME = "all_time"


@dataclass
class ComparisonMetrics:
    """Metrics for agent vs production comparison."""
    period: ComparisonPeriod
    period_start: str
    period_end: str
    
    # Agent metrics
    agent_picks: int = 0
    agent_wins: int = 0
    agent_losses: int = 0
    agent_pushes: int = 0
    agent_win_rate: float = 0.0
    agent_roi: float = 0.0
    agent_total_pnl: float = 0.0
    agent_clv_pct: float = 0.0
    agent_avg_clv: float = 0.0
    
    # Production metrics
    prod_picks: int = 0
    prod_wins: int = 0
    prod_losses: int = 0
    prod_pushes: int = 0
    prod_win_rate: float = 0.0
    prod_roi: float = 0.0
    prod_total_pnl: float = 0.0
    prod_clv_pct: float = 0.0
    prod_avg_clv: float = 0.0
    
    # Comparison
    pick_overlap: int = 0
    pick_overlap_pct: float = 0.0
    win_rate_diff: float = 0.0  # agent - production
    roi_diff: float = 0.0
    pnl_diff: float = 0.0


class PerformanceDashboardAgent(BaseAgent):
    """
    Performance Dashboard Agent - Compares agent vs production picks.
    
    Features:
    - Real-time CLV tracking for both systems
    - Win rate, ROI, P&L comparison
    - Pick overlap analysis
    - Per-sport/market breakdown
    - Telegram alerts on significant divergences
    - Historical trend tracking
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.shadow_ledger: Optional[ShadowLedger] = None
        self._db = None
        self._comparison_history: List[ComparisonMetrics] = []
        self._alert_thresholds = {
            "win_rate_diff": 0.05,    # Alert if agent win rate >5% different
            "roi_diff": 0.02,         # Alert if agent ROI >2% different
            "clv_diff": 0.10,         # Alert if agent CLV% >10% different
        }
    
    async def _on_start(self) -> None:
        """Initialize dashboard agent."""
        self.event_bus.subscribe("dashboard.compare", self._on_compare_request)
        self.event_bus.subscribe("dashboard.get_metrics", self._on_get_metrics)
        self.event_bus.subscribe("dashboard.report", self._on_report_request)
        
        print("[PerformanceDashboardAgent] Started")
    
    async def _on_compare_request(self, event: Event) -> None:
        """Handle comparison request."""
        period = event.data.get("period", ComparisonPeriod.WEEKLY)
        metrics = await self.compare(period)
        
        await self.event_bus.publish("dashboard.compare_response", {
            "run_id": event.data.get("run_id"),
            "metrics": self._metrics_to_dict(metrics),
        })
    
    async def _on_get_metrics(self, event: Event) -> None:
        """Return current metrics."""
        period = event.data.get("period", ComparisonPeriod.WEEKLY)
        metrics = await self.compare(period)
        
        await self.event_bus.publish("dashboard.metrics_response", {
            "metrics": self._metrics_to_dict(metrics),
        })
    
    async def _on_report_request(self, event: Event) -> None:
        """Generate full report and optionally send to Telegram."""
        metrics = await self.compare(ComparisonPeriod.WEEKLY)
        report = self._generate_report(metrics)
        
        if event.data.get("send_telegram", False):
            from ..notify import telegram
            telegram.push("StatScout Performance Report", report, priority=3)
        
        await self.event_bus.publish("dashboard.report_response", {
            "report": report,
            "metrics": self._metrics_to_dict(metrics),
        })
    
    async def compare(self, period: ComparisonPeriod = ComparisonPeriod.WEEKLY) -> ComparisonMetrics:
        """Compare agent vs production performance."""
        if not self._db:
            return ComparisonMetrics(
                period=period,
                period_start="",
                period_end="",
            )
        
        # Get time bounds
        now = datetime.datetime.now(datetime.timezone.utc)
        if period == ComparisonPeriod.DAILY:
            start = now - datetime.timedelta(days=1)
        elif period == ComparisonPeriod.WEEKLY:
            start = now - datetime.timedelta(days=7)
        elif period == ComparisonPeriod.MONTHLY:
            start = now - datetime.timedelta(days=30)
        else:
            start = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
        
        start_ts = start.timestamp()
        end_ts = now.timestamp()
        
        # Agent metrics from shadow ledger
        agent_metrics = await self._get_agent_metrics(start_ts, end_ts)
        
        # Production metrics from picks table
        prod_metrics = await self._get_production_metrics(start_ts, end_ts)
        
        # Pick overlap
        overlap = await self._get_pick_overlap(start_ts, end_ts)
        
        return ComparisonMetrics(
            period=period,
            period_start=start.isoformat(),
            period_end=now.isoformat(),
            **agent_metrics,
            **prod_metrics,
            pick_overlap=overlap["matching"],
            pick_overlap_pct=overlap["overlap_pct"],
            win_rate_diff=agent_metrics.get("agent_win_rate", 0) - prod_metrics.get("prod_win_rate", 0),
            roi_diff=agent_metrics.get("agent_roi", 0) - prod_metrics.get("prod_roi", 0),
            pnl_diff=agent_metrics.get("agent_total_pnl", 0) - prod_metrics.get("prod_total_pnl", 0),
        )
    
    async def _get_agent_metrics(self, start_ts: float, end_ts: float) -> Dict:
        """Get metrics from shadow ledger."""
        if not self.shadow_ledger:
            self.shadow_ledger = get_shadow_ledger(self._db)
        
        return self.shadow_ledger.compute_performance(days_back=7)
    
    async def _get_production_metrics(self, start_ts: float, end_ts: float) -> Dict:
        """Get metrics from production picks table."""
        rows = self._db.execute("""
            SELECT result, units, clv_delta
            FROM picks
            WHERE ts >= ? AND ts <= ? AND result IS NOT NULL AND result != 'void'
            AND paper = 0
        """, (start_ts, end_ts)).fetchall()
        
        if not rows:
            return {
                "prod_picks": 0, "prod_wins": 0, "prod_losses": 0, "prod_pushes": 0,
                "prod_win_rate": 0.0, "prod_roi": 0.0, "prod_total_pnl": 0.0,
                "prod_clv_pct": 0.0, "prod_avg_clv": 0.0,
            }
        
        total = len(rows)
        wins = sum(1 for r in rows if r["result"] == "win")
        losses = sum(1 for r in rows if r["result"] == "loss")
        pushes = sum(1 for r in rows if r["result"] == "push")
        
        total_units = sum(r["units"] or 0 for r in rows)
        total_pnl = sum(
            (r["units"] or 0) * (1 if r["result"] == "win" else -1 if r["result"] == "loss" else 0)
            for r in rows
        )
        
        clv_rows = [r for r in rows if r["clv_delta"] is not None]
        clv_positive = sum(1 for r in clv_rows if r["clv_delta"] > 0)
        clv_pct = clv_positive / len(clv_rows) if clv_rows else 0.0
        avg_clv = sum(r["clv_delta"] for r in clv_rows) / len(clv_rows) if clv_rows else 0.0
        
        return {
            "prod_picks": total,
            "prod_wins": wins,
            "prod_losses": losses,
            "prod_pushes": pushes,
            "prod_win_rate": wins / max(1, total - pushes),
            "prod_roi": total_pnl / max(1, total_units),
            "prod_total_pnl": total_pnl,
            "prod_clv_pct": clv_pct,
            "prod_avg_clv": avg_clv,
        }
    
    async def _get_pick_overlap(self, start_ts: float, end_ts: float) -> Dict:
        """Compute pick overlap between agent and production."""
        # Agent picks from shadow
        agent_rows = self._db.execute("""
            SELECT event_id, market, side FROM agent_picks_shadow
            WHERE ts >= ? AND ts <= ? AND result != 'pending'
        """, (start_ts, end_ts)).fetchall()
        
        # Production picks
        prod_rows = self._db.execute("""
            SELECT event_id, market, outcome FROM picks
            WHERE ts >= ? AND ts <= ? AND result IS NOT NULL AND result != 'void' AND paper = 0
        """, (start_ts, end_ts)).fetchall()
        
        agent_keys = {(r["event_id"], r["market"], r["side"]) for r in agent_rows}
        prod_keys = {(r["event_id"], r["market"], r["outcome"]) for r in prod_rows}
        
        matching = len(agent_keys & prod_keys)
        total = len(agent_keys) + len(prod_keys)
        overlap_pct = (2 * matching / total * 100) if total > 0 else 0.0
        
        return {
            "agent_count": len(agent_keys),
            "prod_count": len(prod_keys),
            "matching": matching,
            "overlap_pct": overlap_pct,
        }
    
    def _generate_report(self, metrics: ComparisonMetrics) -> str:
        """Generate human-readable comparison report."""
        lines = [
            "📊 STATSCOUT PERFORMANCE COMPARISON",
            f"Period: {metrics.period.value} ({metrics.period_start[:10]} to {metrics.period_end[:10]})",
            "━" * 40,
            "",
            "🤖 AGENT PIPELINE:",
            f"  Picks:      {metrics.agent_picks}",
            f"  Record:     {metrics.agent_wins}W-{metrics.agent_losses}L-{metrics.agent_pushes}P",
            f"  Win Rate:   {metrics.agent_win_rate:.1%}",
            f"  ROI:        {metrics.agent_roi:+.2%}",
            f"  P&L:        {metrics.agent_total_pnl:+.2f}u",
            f"  CLV%:       {metrics.agent_clv_pct:.1%}",
            f"  Avg CLV:    {metrics.agent_avg_clv:+.2f}",
            "",
            "🏭 PRODUCTION (main.py):",
            f"  Picks:      {metrics.prod_picks}",
            f"  Record:     {metrics.prod_wins}W-{metrics.prod_losses}L-{metrics.prod_pushes}P",
            f"  Win Rate:   {metrics.prod_win_rate:.1%}",
            f"  ROI:        {metrics.prod_roi:+.2%}",
            f"  P&L:        {metrics.prod_total_pnl:+.2f}u",
            f"  CLV%:       {metrics.prod_clv_pct:.1%}",
            f"  Avg CLV:    {metrics.prod_avg_clv:+.2f}",
            "",
            "🔄 COMPARISON:",
            f"  Pick Overlap:    {metrics.pick_overlap} ({metrics.pick_overlap_pct:.1f}%)",
            f"  Win Rate Diff:   {metrics.win_rate_diff:+.1%}",
            f"  ROI Diff:        {metrics.roi_diff:+.2%}",
            f"  P&L Diff:        {metrics.pnl_diff:+.2f}u",
            "",
        ]
        
        # Alert flags
        if abs(metrics.win_rate_diff) > self._alert_thresholds["win_rate_diff"]:
            lines.append(f"⚠️ WIN RATE DIVERGENCE > {self._alert_thresholds['win_rate_diff']:.0%}")
        if abs(metrics.roi_diff) > self._alert_thresholds["roi_diff"]:
            lines.append(f"⚠️ ROI DIVERGENCE > {self._alert_thresholds['roi_diff']:.1%}")
        if abs(metrics.agent_clv_pct - metrics.prod_clv_pct) > self._alert_thresholds["clv_diff"]:
            lines.append(f"⚠️ CLV% DIVERGENCE > {self._alert_thresholds['clv_diff']:.0%}")
        
        return "\n".join(lines)
    
    def _metrics_to_dict(self, metrics: ComparisonMetrics) -> Dict:
        """Convert metrics to dict for event publishing."""
        return {
            "period": metrics.period.value,
            "period_start": metrics.period_start,
            "period_end": metrics.period_end,
            "agent": {
                "picks": metrics.agent_picks,
                "wins": metrics.agent_wins,
                "losses": metrics.agent_losses,
                "pushes": metrics.agent_pushes,
                "win_rate": metrics.agent_win_rate,
                "roi": metrics.agent_roi,
                "total_pnl": metrics.agent_total_pnl,
                "clv_pct": metrics.agent_clv_pct,
                "avg_clv": metrics.agent_avg_clv,
            },
            "production": {
                "picks": metrics.prod_picks,
                "wins": metrics.prod_wins,
                "losses": metrics.prod_losses,
                "pushes": metrics.prod_pushes,
                "win_rate": metrics.prod_win_rate,
                "roi": metrics.prod_roi,
                "total_pnl": metrics.prod_total_pnl,
                "clv_pct": metrics.prod_clv_pct,
                "avg_clv": metrics.prod_avg_clv,
            },
            "comparison": {
                "pick_overlap": metrics.pick_overlap,
                "pick_overlap_pct": metrics.pick_overlap_pct,
                "win_rate_diff": metrics.win_rate_diff,
                "roi_diff": metrics.roi_diff,
                "pnl_diff": metrics.pnl_diff,
            },
        }
    
    def set_db(self, db) -> None:
        """Set database connection."""
        self._db = db
        self.shadow_ledger = get_shadow_ledger(db)


async def create_dashboard_agent(config: AgentConfig = None, event_bus: EventBus = None) -> PerformanceDashboardAgent:
    """Create and start Performance Dashboard Agent."""
    agent = PerformanceDashboardAgent(config or AgentConfig(name="performance_dashboard"), event_bus)
    await agent.start()
    return agent