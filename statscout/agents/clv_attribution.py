"""
CLV Attribution Agent - Decomposes CLV per CATEGORY and adjusts Kelly weights.
Tracks which categories (matchup, context, roster_news, market_clv) beat the close,
which decayed, and feeds Kelly sizing. Works with actual category_scores stored in picks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event
from .. import db as dbmod
from ..engine.clv import decompose_clv, rolling_clv

logger = logging.getLogger(__name__)


CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]


@dataclass
class CategoryCLVRecord:
    """CLV record for a single category on a single bet."""
    category: str
    entry_price: float
    close_price: float
    clv_capture: float  # (entry - close) / close
    clv_capture_pct: float  # as percentage
    bet_id: str
    event_id: str
    sport: str
    market: str
    category_score: float  # 0-1 score for this category
    timestamp: datetime
    hours_to_game: float
    regime: Optional[str] = None


@dataclass
class CategoryCLVSummary:
    """Aggregated CLV metrics for a category."""
    category: str
    total_bets: int
    winning_bets: int
    losing_bets: int
    avg_clv_capture: float
    median_clv_capture: float
    clv_capture_rate: float  # % of bets with positive CLV
    avg_category_score: float
    avg_hours_to_game: float
    clv_trend_7d: float
    clv_trend_30d: float
    kelly_weight_multiplier: float = 1.0
    last_updated: datetime = field(default_factory=datetime.utcnow)


class CLVAttributionAgent(BaseAgent):
    """Agent that tracks and attributes CLV per CATEGORY (matchup, context, roster_news, market_clv)."""

    def __init__(self, config: AgentConfig, event_bus: Optional[EventBus] = None):
        super().__init__(config, event_bus)
        self._db = None
        self._category_clv_records: List[CategoryCLVRecord] = []
        self._category_summaries: Dict[str, CategoryCLVSummary] = {}
        self._kelly_weight_multipliers: Dict[str, float] = defaultdict(lambda: 1.0)
        self._clv_decay_rates: Dict[str, float] = {}
        self._last_analysis: Optional[datetime] = None
        self._min_bets_for_adjustment = 20
        self._adjustment_threshold = 0.005  # 0.5% CLV edge to adjust
        self._max_multiplier = 1.25
        self._min_multiplier = 0.75

    async def _on_start(self) -> None:
        """Initialize CLV attribution agent."""
        self._db = dbmod.connect()
        await self._load_historical_clv()
        await self._compute_category_summaries()
        await self._compute_kelly_multipliers()
        
        if self.event_bus:
            self.event_bus.subscribe("clv.record", self._on_clv_record)
            self.event_bus.subscribe("clv.query", self._on_clv_query)
            self.event_bus.subscribe("clv.get_multipliers", self._on_get_multipliers)
            self.event_bus.subscribe("clv.analyze_decay", self._on_analyze_decay)
        
        print(f"[CLVAttributionAgent] Started - tracking {len(self._category_summaries)} categories")

    async def _on_stop(self) -> None:
        pass

    async def _run_once(self) -> None:
        """Periodic CLV analysis update."""
        await self._load_recent_clv()
        await self._compute_category_summaries()
        await self._compute_kelly_multipliers()
        await self._analyze_clv_decay()
        await self._publish_weight_updates()

    async def _load_historical_clv(self) -> None:
        """Load historical CLV data from picks table."""
        if not self._db:
            self._db = dbmod.connect()
        
        # Load last 90 days of settled bets with CLV data
        cutoff = datetime.utcnow() - timedelta(days=90)
        rows = self._db.execute("""
            SELECT p.id, p.event_id, p.sport, p.market, p.entry_price, p.model_prob,
                   p.implied_prob, p.edge, p.clv_delta, p.category_scores,
                   p.result, p.ts
            FROM picks p
            WHERE p.ts > ? AND p.result IS NOT NULL AND p.clv_delta IS NOT NULL
            ORDER BY p.ts DESC
        """, (cutoff.timestamp(),)).fetchall()
        
        self._category_clv_records = []
        
        for row in rows:
            category_scores = row["category_scores"]
            if not category_scores:
                continue
            
            try:
                scores = json.loads(category_scores)
                entry_price = row["entry_price"]
                close_price = entry_price / (1 + row["clv_delta"]) if row["clv_delta"] != -1 else entry_price
                clv_capture = row["clv_delta"]
                
                for category in CATEGORIES:
                    if category in scores:
                        category_score = scores[category]
                        record = CategoryCLVRecord(
                            category=category,
                            entry_price=entry_price,
                            close_price=close_price,
                            clv_capture=clv_capture,
                            clv_capture_pct=clv_capture * 100,
                            bet_id=str(row["id"]),
                            event_id=row["event_id"],
                            sport=row["sport"],
                            market=row["market"],
                            category_score=category_score,
                            timestamp=datetime.fromtimestamp(row["ts"]),
                            hours_to_game=0.0,  # Would need game commence_time
                            regime=None
                        )
                        self._category_clv_records.append(record)
            except (json.JSONDecodeError, KeyError):
                continue

    async def _load_recent_clv(self) -> None:
        """Load recent CLV data (last 7 days)."""
        if not self._db:
            self._db = dbmod.connect()
        
        cutoff = datetime.utcnow() - timedelta(days=7)
        rows = self._db.execute("""
            SELECT p.id, p.event_id, p.sport, p.market, p.entry_price, p.model_prob,
                   p.implied_prob, p.edge, p.clv_delta, p.category_scores,
                   p.result, p.ts
            FROM picks p
            WHERE p.ts > ? AND p.result IS NOT NULL AND p.clv_delta IS NOT NULL
            ORDER BY p.ts DESC
        """, (cutoff.timestamp(),)).fetchall()
        
        for row in rows:
            category_scores = row["category_scores"]
            if not category_scores:
                continue
            
            try:
                scores = json.loads(category_scores)
                entry_price = row["entry_price"]
                close_price = entry_price / (1 + row["clv_delta"]) if row["clv_delta"] != -1 else entry_price
                clv_capture = row["clv_delta"]
                
                for category in CATEGORIES:
                    if category in scores:
                        category_score = scores[category]
                        record = CategoryCLVRecord(
                            category=category,
                            entry_price=entry_price,
                            close_price=close_price,
                            clv_capture=clv_capture,
                            clv_capture_pct=clv_capture * 100,
                            bet_id=str(row["id"]),
                            event_id=row["event_id"],
                            sport=row["sport"],
                            market=row["market"],
                            category_score=category_score,
                            timestamp=datetime.fromtimestamp(row["ts"]),
                            hours_to_game=0.0,
                            regime=None
                        )
                        self._category_clv_records.append(record)
            except (json.JSONDecodeError, KeyError):
                continue

    async def _compute_category_summaries(self) -> None:
        """Compute aggregated CLV metrics per category."""
        category_groups = defaultdict(list)
        
        for record in self._category_clv_records:
            category_groups[record.category].append(record)
        
        self._category_summaries = {}
        
        for category, records in category_groups.items():
            if len(records) < 5:
                continue
            
            clv_values = [r.clv_capture for r in records]
            winning = [r for r in records if r.clv_capture > 0]
            losing = [r for r in records if r.clv_capture <= 0]
            
            # Calculate trends
            now = datetime.utcnow()
            recent_7d = [r.clv_capture for r in records if (now - r.timestamp).days <= 7]
            recent_30d = [r.clv_capture for r in records if (now - r.timestamp).days <= 30]
            
            clv_trend_7d = sum(recent_7d) / len(recent_7d) if recent_7d else 0
            clv_trend_30d = sum(recent_30d) / len(recent_30d) if recent_30d else 0
            
            summary = CategoryCLVSummary(
                category=category,
                total_bets=len(records),
                winning_bets=len(winning),
                losing_bets=len(losing),
                avg_clv_capture=sum(clv_values) / len(clv_values),
                median_clv_capture=sorted(clv_values)[len(clv_values) // 2],
                clv_capture_rate=len(winning) / len(records),
                avg_category_score=sum(r.category_score for r in records) / len(records),
                avg_hours_to_game=sum(r.hours_to_game for r in records) / len(records),
                clv_trend_7d=clv_trend_7d,
                clv_trend_30d=clv_trend_30d,
                kelly_weight_multiplier=self._kelly_weight_multipliers.get(category, 1.0),
                last_updated=datetime.utcnow()
            )
            self._category_summaries[category] = summary

    async def _compute_kelly_multipliers(self) -> None:
        """Compute Kelly weight multipliers based on CLV capture performance per category."""
        for category, summary in self._category_summaries.items():
            if summary.total_bets < self._min_bets_for_adjustment:
                self._kelly_weight_multipliers[category] = 1.0
                continue
            
            # Adjust based on CLV capture rate and average CLV
            clv_edge = summary.avg_clv_capture
            capture_rate = summary.clv_capture_rate
            
            # Base adjustment: positive CLV -> boost, negative CLV -> reduce
            if clv_edge > self._adjustment_threshold and capture_rate > 0.55:
                # Strong positive CLV: boost weight
                multiplier = 1.0 + min(0.25, clv_edge * 10)  # Cap at 1.25
            elif clv_edge < -self._adjustment_threshold or capture_rate < 0.45:
                # Negative CLV or poor capture rate: reduce weight
                multiplier = 1.0 - min(0.25, abs(clv_edge) * 10)
            else:
                multiplier = 1.0
            
            # Apply trend adjustment
            if summary.clv_trend_7d < summary.clv_trend_30d * 0.8:
                # CLV degrading recently
                multiplier *= 0.95
            elif summary.clv_trend_7d > summary.clv_trend_30d * 1.2:
                # CLV improving recently
                multiplier *= 1.02
            
            # Clamp
            multiplier = max(self._min_multiplier, min(self._max_multiplier, multiplier))
            
            self._kelly_weight_multipliers[category] = multiplier
            summary.kelly_weight_multiplier = multiplier

    async def _analyze_clv_decay(self) -> None:
        """Analyze CLV decay rates per category."""
        category_groups = defaultdict(list)
        
        for record in self._category_clv_records:
            category_groups[record.category].append(record)
        
        for category, records in category_groups.items():
            if len(records) < 10:
                continue
            
            # Sort by hours to game
            records_with_time = [r for r in records if r.hours_to_game > 0]
            if len(records_with_time) < 10:
                continue
            
            records_with_time.sort(key=lambda r: r.hours_to_game)
            
            # Calculate decay rate: CLV capture vs hours to game
            hours = [r.hours_to_game for r in records_with_time]
            clv = [r.clv_capture for r in records_with_time]
            
            # Simple linear regression for decay rate
            n = len(hours)
            sum_h = sum(hours)
            sum_c = sum(clv)
            sum_hc = sum(h * c for h, c in zip(hours, clv))
            sum_h2 = sum(h * h for h in hours)
            
            if n * sum_h2 - sum_h * sum_h != 0:
                slope = (n * sum_hc - sum_h * sum_c) / (n * sum_h2 - sum_h * sum_h)
                self._clv_decay_rates[category] = slope
                
                # Alert if decay is significant
                if slope < -0.001:  # CLV decays more than 0.1% per hour
                    await self.event_bus.publish("clv.decay_alert", {
                        "category": category,
                        "decay_rate_per_hour": slope,
                        "avg_clv_capture": sum_c / n,
                        "sample_size": n
                    })

    async def _publish_weight_updates(self) -> None:
        """Publish Kelly weight multiplier updates."""
        for category, multiplier in self._kelly_weight_multipliers.items():
            if multiplier != 1.0:
                await self.event_bus.publish("clv.kelly_multiplier_updated", {
                    "category": category,
                    "multiplier": multiplier,
                    "timestamp": datetime.utcnow().isoformat()
                })

    async def _on_clv_record(self, event: Event) -> None:
        """Handle new CLV record from a settled bet."""
        data = event.data
        category_scores = data.get("category_scores", {})
        clv_delta = data.get("clv_delta", 0)
        
        if not category_scores or clv_delta == 0:
            return
        
        try:
            scores = category_scores if isinstance(category_scores, dict) else json.loads(category_scores)
            
            for category in CATEGORIES:
                if category not in scores:
                    continue
                
                category_score = scores[category]
                record = CategoryCLVRecord(
                    category=category,
                    entry_price=data.get("entry_price", 0),
                    close_price=data.get("close_price", 0),
                    clv_capture=clv_delta,
                    clv_capture_pct=clv_delta * 100,
                    bet_id=str(data.get("bet_id", "")),
                    event_id=data.get("event_id", ""),
                    sport=data.get("sport", ""),
                    market=data.get("market", ""),
                    category_score=category_score,
                    timestamp=datetime.utcnow(),
                    hours_to_game=data.get("hours_to_game", 0),
                    regime=data.get("regime")
                )
                self._category_clv_records.append(record)
                
                # Update summary incrementally
                if category in self._category_summaries:
                    summary = self._category_summaries[category]
                    summary.total_bets += 1
                    if clv_delta > 0:
                        summary.winning_bets += 1
                    else:
                        summary.losing_bets += 1
                    summary.clv_capture_rate = summary.winning_bets / summary.total_bets
        except (json.JSONDecodeError, KeyError):
            pass

    async def _on_clv_query(self, event: Event) -> None:
        """Handle query for category CLV summary."""
        data = event.data
        category = data.get("category")
        
        if category and category in self._category_summaries:
            summary = self._category_summaries[category]
            response = {
                "category": category,
                "total_bets": summary.total_bets,
                "clv_capture_rate": summary.clv_capture_rate,
                "avg_clv_capture": summary.avg_clv_capture,
                "kelly_weight_multiplier": summary.kelly_weight_multiplier,
                "clv_trend_7d": summary.clv_trend_7d,
                "clv_trend_30d": summary.clv_trend_30d,
                "decay_rate_per_hour": self._clv_decay_rates.get(category, 0)
            }
        else:
            response = {
                "all_categories": {
                    name: {
                        "total_bets": s.total_bets,
                        "clv_capture_rate": s.clv_capture_rate,
                        "avg_clv_capture": s.avg_clv_capture,
                        "kelly_weight_multiplier": s.kelly_weight_multiplier,
                        "decay_rate_per_hour": self._clv_decay_rates.get(name, 0)
                    }
                    for name, s in self._category_summaries.items()
                }
            }
        
        await self.event_bus.publish("clv.query_response", {
            "request_id": data.get("request_id"),
            "response": response
        })

    async def _on_get_multipliers(self, event: Event) -> None:
        """Handle request for Kelly weight multipliers."""
        data = event.data
        categories = data.get("categories", [])
        
        if categories:
            multipliers = {name: self._kelly_weight_multipliers.get(name, 1.0) 
                          for name in categories}
        else:
            multipliers = dict(self._kelly_weight_multipliers)
        
        await self.event_bus.publish("clv.multipliers_response", {
            "request_id": data.get("request_id"),
            "multipliers": multipliers
        })

    async def _on_analyze_decay(self, event: Event) -> None:
        """Handle request for CLV decay analysis."""
        await self._analyze_clv_decay()
        
        decay_data = {
            name: rate for name, rate in self._clv_decay_rates.items() 
            if rate < -0.001
        }
        
        await self.event_bus.publish("clv.decay_analysis", {
            "decay_alerts": decay_data,
            "timestamp": datetime.utcnow().isoformat()
        })

    async def get_category_clv_summary(self, category: str) -> Optional[CategoryCLVSummary]:
        """Get CLV summary for a specific category."""
        return self._category_summaries.get(category)

    async def get_all_multipliers(self) -> Dict[str, float]:
        """Get all Kelly weight multipliers."""
        return dict(self._kelly_weight_multipliers)

    async def get_clv_decay_rates(self) -> Dict[str, float]:
        """Get CLV decay rates per category."""
        return dict(self._clv_decay_rates)


async def create_clv_attribution_agent(config: AgentConfig = None, event_bus: EventBus = None) -> CLVAttributionAgent:
    """Create and start CLVAttributionAgent."""
    agent = CLVAttributionAgent(config or AgentConfig(
        name="CLVAttributionAgent",
        interval_seconds=3600,  # Run hourly
        config={
            "min_bets_for_adjustment": 20,
            "adjustment_threshold": 0.005,
            "max_multiplier": 1.25,
            "min_multiplier": 0.75
        }
    ), event_bus)
    await agent.start()
    return agent