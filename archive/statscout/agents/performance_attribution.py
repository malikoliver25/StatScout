"""
Performance Attribution Agent - Decomposes P&L into edge, sizing, timing, correlation, luck.

Features:
- Brinson-style attribution for betting portfolios
- Edge capture vs market
- Sizing contribution (Kelly vs fixed)
- Timing contribution (early vs late bets)
- Correlation contribution
- Luck/residual analysis
"""
import asyncio
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import statistics
import math

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


@dataclass
class AttributionResult:
    """Complete attribution result for a period."""
    period_start: datetime
    period_end: datetime
    total_pnl: float
    total_bets: int
    
    # Attribution components
    edge_capture: float      # P&L from edge vs market
    sizing_alpha: float      # P&L from Kelly vs fixed sizing
    timing_alpha: float      # P&L from bet timing (early/late)
    correlation_alpha: float # P&L from correlation management
    luck_residual: float     # Unexplained P&L
    
    # Breakdowns
    by_sport: Dict[str, float]
    by_market: Dict[str, float]
    by_book: Dict[str, float]
    by_bet_type: Dict[str, float]
    
    # Risk-adjusted
    sharpe_contribution: Dict[str, float]
    information_ratio: float


@dataclass
class BetAttribution:
    """Attribution for a single bet."""
    bet_id: str
    sport: str
    market: str
    pnl: float
    edge_capture: float
    sizing_alpha: float
    timing_alpha: float
    correlation_alpha: float
    luck: float


class PerformanceAttributionAgent(BaseAgent):
    """
    Performance Attribution Agent.
    
    Decomposes P&L using Brinson-style attribution adapted for betting:
    
    Total P&L = Edge Capture + Sizing Alpha + Timing Alpha + Correlation Alpha + Luck
    
    Where:
    - Edge Capture = Σ (model_edge * units) - what we expected to win from edge
    - Sizing Alpha = P&L from Kelly sizing vs flat sizing
    - Timing Alpha = P&L from getting better/worse lines than average
    - Correlation Alpha = P&L from diversification benefits
    - Luck = Residual unexplained P&L
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.attr_config = config.config.get("performance_attribution", {})
        
        # State
        self._bet_attributions: List[BetAttribution] = []
        self._period_results: Dict[str, AttributionResult] = {}
        
        # Configuration
        self.lookback_days = self.attr_config.get("lookback_days", 30)
        self.min_bets_for_attribution = self.attr_config.get("min_bets", 30)
        
        # Database
        self._db = None
    
    async def _on_start(self) -> None:
        """Initialize attribution agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS bet_attributions (
                bet_id TEXT PRIMARY KEY,
                sport TEXT NOT NULL,
                market TEXT NOT NULL,
                pnl REAL NOT NULL,
                edge_capture REAL NOT NULL,
                sizing_alpha REAL NOT NULL,
                timing_alpha REAL NOT NULL,
                correlation_alpha REAL NOT NULL,
                luck REAL NOT NULL,
                timestamp TIMESTAMP NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS attribution_results (
                id TEXT PRIMARY KEY,
                period_start TIMESTAMP NOT NULL,
                period_end TIMESTAMP NOT NULL,
                total_pnl REAL NOT NULL,
                total_bets INTEGER NOT NULL,
                edge_capture REAL NOT NULL,
                sizing_alpha REAL NOT NULL,
                timing_alpha REAL NOT NULL,
                correlation_alpha REAL NOT NULL,
                luck_residual REAL NOT NULL,
                by_sport_json TEXT,
                by_market_json TEXT,
                by_book_json TEXT,
                by_bet_type_json TEXT,
                sharpe_contribution_json TEXT,
                information_ratio REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Load recent attributions
        await self._load_recent_attributions()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Performance Attribution started - decomposing P&L",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Performance Attribution stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Run periodic attribution."""
        await self._run_attribution()
        await self._cleanup_old_data()
    
    async def _load_recent_attributions(self) -> None:
        """Load recent attributions from database."""
        cutoff = datetime.utcnow() - timedelta(days=90)
        cursor = self._db.execute(
            "SELECT * FROM bet_attributions WHERE timestamp > ? ORDER BY timestamp DESC",
            (cutoff.isoformat(),)
        )
        for row in cursor.fetchall():
            attr = BetAttribution(
                bet_id=row[0],
                sport=row[1],
                market=row[2],
                pnl=row[3],
                edge_capture=row[4],
                sizing_alpha=row[5],
                timing_alpha=row[6],
                correlation_alpha=row[7],
                luck=row[8]
            )
            self._bet_attributions.append(attr)
    
    async def attribute_bet(self, bet_data: Dict[str, Any]) -> BetAttribution:
        """Attribute a single bet's P&L."""
        bet_id = bet_data.get("id") or bet_data.get("bet_id")
        sport = bet_data.get("sport", "")
        market = bet_data.get("market", "")
        pnl = bet_data.get("pnl", 0.0)
        units = bet_data.get("units", 1.0)
        edge = bet_data.get("edge", 0.0)
        kelly_units = bet_data.get("kelly_units", units)
        entry_price = bet_data.get("entry_price", 0)
        closing_price = bet_data.get("closing_price", entry_price)
        avg_entry_price = bet_data.get("avg_entry_price", entry_price)
        correlation_exposure = bet_data.get("correlation_exposure", 0.0)
        
        # 1. Edge Capture: Expected P&L from edge
        # Expected P&L = edge * units * price_factor
        price_factor = abs(edge) * 100  # Simplified
        edge_capture = edge * units * 100
        
        # 2. Sizing Alpha: Kelly vs flat sizing
        # If Kelly > 1 unit, we're sizing up on high edge; if < 1, sizing down
        flat_pnl = pnl * (1.0 / kelly_units) if kelly_units > 0 else pnl
        sizing_alpha = pnl - flat_pnl
        
        # 3. Timing Alpha: Got better/worse line than average
        # Compare entry price to closing price
        if closing_price != entry_price:
            line_improvement = (closing_price - entry_price) / 100.0  # Simplified
            timing_alpha = line_improvement * units
        else:
            timing_alpha = 0.0
        
        # 4. Correlation Alpha: Benefit from diversification
        # Negative correlation exposure = diversification benefit
        correlation_alpha = -correlation_exposure * pnl * 0.1  # Scaled
        
        # 5. Luck = Residual
        luck = pnl - edge_capture - sizing_alpha - timing_alpha - correlation_alpha
        
        attribution = BetAttribution(
            bet_id=bet_id,
            sport=bet_data.get("sport", ""),
            market=bet_data.get("market", ""),
            pnl=pnl,
            edge_capture=edge_capture,
            sizing_alpha=sizing_alpha,
            timing_alpha=timing_alpha,
            correlation_alpha=correlation_alpha,
            luck=luck
        )
        
        self._bet_attributions.append(attribution)
        self._store_attribution(attribution)
        
        return attribution
    
    async def _run_attribution(self) -> None:
        """Run full attribution for recent period."""
        cutoff = datetime.utcnow() - timedelta(days=self.lookback_days)
        
        # Get graded bets from database
        cursor = self._db.execute(
            """SELECT * FROM picks WHERE result IN ('win','loss','push') 
               AND graded_at > ? ORDER BY graded_at""",
            (cutoff.isoformat(),)
        )
        
        bets = []
        for row in cursor.fetchall():
            bet = {
                "id": row[0],
                "sport": row[1] if len(row) > 1 else "",
                "market": row[2] if len(row) > 2 else "",
                "pnl": row[8] if len(row) > 8 else 0.0,
                "units": row[9] if len(row) > 9 else 1.0,
                "edge": row[10] if len(row) > 10 else 0.0,
                "kelly_units": row[11] if len(row) > 11 else 1.0,
                "entry_price": row[12] if len(row) > 12 else 0,
                "closing_price": row[13] if len(row) > 13 else 0,
                "correlation_exposure": 0.0
            }
            bets.append(bet)
        
        if len(bets) < self.min_bets_for_attribution:
            return
        
        # Attribute each bet
        attributions = []
        for bet in bets:
            attr = await self.attribute_bet(bet)
            attributions.append(attr)
        
        # Aggregate results
        result = self._aggregate_attributions(attributions, cutoff, datetime.utcnow())
        self._store_result(result)
        self._period_results[result.id] = result
    
    def _aggregate_attributions(self, attributions: List[BetAttribution], 
                               start: datetime, end: datetime) -> AttributionResult:
        """Aggregate individual attributions into period result."""
        if not attributions:
            return AttributionResult(
                period_start=start, period_end=end,
                total_pnl=0, total_bets=0,
                edge_capture=0, sizing_alpha=0, timing_alpha=0,
                correlation_alpha=0, luck_residual=0,
                by_sport={}, by_market={}, by_book={}, by_bet_type={},
                sharpe_contribution={}, information_ratio=0.0
            )
        
        total_pnl = sum(a.pnl for a in attributions)
        total_bets = len(attributions)
        
        edge_capture = sum(a.edge_capture for a in attributions)
        sizing_alpha = sum(a.sizing_alpha for a in attributions)
        timing_alpha = sum(a.timing_alpha for a in attributions)
        correlation_alpha = sum(a.correlation_alpha for a in attributions)
        luck_residual = sum(a.luck for a in attributions)
        
        # Breakdowns
        by_sport = defaultdict(float)
        by_market = defaultdict(float)
        by_bet_type = defaultdict(float)
        
        for a in attributions:
            by_sport[a.sport] += a.pnl
            by_market[a.market] += a.pnl
            # Would need bet_type field
        
        # Information ratio
        if len(attributions) > 1:
            pnls = [a.pnl for a in attributions]
            mean_pnl = statistics.mean(pnls)
            std_pnl = statistics.stdev(pnls) if len(pnls) > 1 else 0
            information_ratio = mean_pnl / std_pnl if std_pnl > 0 else 0
        else:
            information_ratio = 0.0
        
        # Sharpe contribution by component
        sharpe_contribution = {
            "edge_capture": edge_capture,
            "sizing_alpha": sizing_alpha,
            "timing_alpha": timing_alpha,
            "correlation_alpha": correlation_alpha,
            "luck": luck_residual
        }
        
        return AttributionResult(
            id=f"attr_{uuid.uuid4().hex[:12]}",
            period_start=datetime.utcnow() - timedelta(days=self.lookback_days),
            period_end=datetime.utcnow(),
            total_pnl=total_pnl,
            total_bets=total_bets,
            edge_capture=edge_capture,
            sizing_alpha=sizing_alpha,
            timing_alpha=timing_alpha,
            correlation_alpha=correlation_alpha,
            luck_residual=luck_residual,
            by_sport=dict(by_sport),
            by_market=dict(by_market),
            by_book={},
            by_bet_type=dict(by_bet_type),
            sharpe_contribution=sharpe_contribution,
            information_ratio=information_ratio
        )
    
    def _store_attribution(self, attr: BetAttribution) -> None:
        """Store attribution in database."""
        self._db.execute(
            """INSERT OR REPLACE INTO bet_attributions
               (bet_id, sport, market, pnl, edge_capture, sizing_alpha,
                timing_alpha, correlation_alpha, luck, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (attr.bet_id, attr.sport, attr.market, attr.pnl,
             attr.edge_capture, attr.sizing_alpha, attr.timing_alpha,
             attr.correlation_alpha, attr.luck, datetime.utcnow().isoformat())
        )
        self._db.commit()
    
    def _store_result(self, result: AttributionResult) -> None:
        """Store attribution result."""
        import json
        self._db.execute(
            """INSERT INTO attribution_results
               (id, period_start, period_end, total_pnl, total_bets,
                edge_capture, sizing_alpha, timing_alpha, correlation_alpha,
                luck_residual, by_sport_json, by_market_json, by_book_json,
                by_bet_type_json, sharpe_contribution_json, information_ratio)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (result.id, result.period_start.isoformat(), result.period_end.isoformat(),
             result.total_pnl, result.total_bets,
             result.edge_capture, result.sizing_alpha, result.timing_alpha,
             result.correlation_alpha, result.luck_residual,
             json.dumps(result.by_sport), json.dumps(result.by_market),
             json.dumps(result.by_book), json.dumps(result.by_bet_type),
             json.dumps(result.sharpe_contribution), result.information_ratio)
        )
        self._db.commit()
    
    async def _cleanup_old_data(self) -> None:
        cutoff = datetime.utcnow() - timedelta(days=180)
        self._db.execute(
            "DELETE FROM bet_attributions WHERE timestamp < ?",
            (cutoff.isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_latest_result(self) -> Optional[AttributionResult]:
        """Get latest attribution result."""
        if not self._period_results:
            return None
        return max(self._period_results.values(), key=lambda r: r.period_end)
    
    def get_attribution_summary(self, days: int = 30) -> Dict[str, Any]:
        """Get attribution summary."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        recent = [a for a in self._bet_attributions if a.__dict__.get('timestamp', datetime.utcnow()) > cutoff]
        
        if not recent:
            return {"status": "insufficient_data", "bets": 0}
        
        total_pnl = sum(a.pnl for a in recent)
        edge = sum(a.edge_capture for a in recent)
        sizing = sum(a.sizing_alpha for a in recent)
        timing = sum(a.timing_alpha for a in recent)
        corr = sum(a.correlation_alpha for a in recent)
        luck = sum(a.luck for a in recent)
        
        return {
            "period_days": days,
            "total_bets": len(recent),
            "total_pnl": total_pnl,
            "attribution": {
                "edge_capture": edge,
                "sizing_alpha": sizing,
                "timing_alpha": timing,
                "correlation_alpha": corr,
                "luck_residual": luck
            },
            "percentages": {
                "edge_capture_pct": edge / total_pnl * 100 if total_pnl != 0 else 0,
                "sizing_alpha_pct": sizing / total_pnl * 100 if total_pnl != 0 else 0,
                "timing_alpha_pct": timing / total_pnl * 100 if total_pnl != 0 else 0,
                "correlation_alpha_pct": corr / total_pnl * 100 if total_pnl != 0 else 0,
                "luck_pct": luck / total_pnl * 100 if total_pnl != 0 else 0
            },
            "by_sport": self._breakdown_by_field(recent, "sport"),
            "by_market": self._breakdown_by_field(recent, "market")
        }
    
    def _breakdown_by_field(self, attributions: List[BetAttribution], field: str) -> Dict[str, float]:
        """Breakdown P&L by field."""
        result = defaultdict(float)
        for a in attributions:
            key = getattr(a, field, "unknown")
            result[key] += a.pnl
        return dict(result)


# ============================================================
# Convenience
# ============================================================

async def create_performance_attribution_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> PerformanceAttributionAgent:
    """Create and start performance attribution agent."""
    agent_config = AgentConfig(
        name="performance_attribution",
        interval_seconds=3600,  # Hourly
        config=config or {}
    )
    agent = PerformanceAttributionAgent(agent_config, event_bus)
    await agent.start()
    return agent