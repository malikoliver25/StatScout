"""
ArbitrageDetectorAgent - Detects cross-book arbitrage and middles.
Risk-free profit opportunities from line discrepancies.
All free data from Odds API.
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple
from .. import db as dbmod
from ..engine import odds_math as om
from .base import BaseAgent, AgentConfig, Event, EventBus


@dataclass
class ArbitrageOpportunity:
    """Cross-book arbitrage (guaranteed profit)."""
    event_id: str
    sport: str
    market: str
    outcomes: List[Dict]  # Each: {outcome, book, price, point, implied_prob}
    total_implied: float
    profit_pct: float
    stake_distribution: Dict[str, float]  # outcome -> stake %


@dataclass
class MiddleOpportunity:
    """Middle opportunity (win both sides if line lands in middle)."""
    event_id: str
    sport: str
    market: str
    side_a: Dict  # {outcome, book, price, point}
    side_b: Dict  # {outcome, book, price, point}
    middle_range: Tuple[float, float]
    risk_free: bool  # True if both sides at +EV


class ArbitrageDetectorAgent(BaseAgent):
    """Detects arbitrage and middle opportunities across books."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._opportunities: List[ArbitrageOpportunity] = []
        self._middles: List[MiddleOpportunity] = []
        self._running = False
        self.min_profit_pct = config.config.get("min_profit_pct", 0.01)  # 1% minimum
        self.max_stake_pct = config.config.get("max_stake_pct", 0.05)  # 5% bankroll max
    
    async def _on_start(self) -> None:
        self._running = True
        self.logger.info("ArbitrageDetectorAgent started")
    
    async def _on_stop(self) -> None:
        self._running = False
        self.logger.info("ArbitrageDetectorAgent stopped")
    
    async def _run_once(self) -> None:
        """Scan for arb/middle opportunities."""
        if not self._running:
            return
        
        try:
            await self._scan_arbitrage()
            await self._scan_middles()
        except Exception as e:
            self.logger.error(f"Arb scan failed: {e}")
    
    async def _scan_arbitrage(self) -> None:
        """Scan for cross-book arbitrage opportunities."""
        db = dbmod.connect()
        cutoff = time.time() - 300  # Last 5 minutes
        
        # Get current lines for all events
        rows = db.execute("""
            SELECT event_id, sport, market, outcome, book, price, point
            FROM odds_snapshots
            WHERE ts >= ?
            ORDER BY event_id, market, outcome
        """, (cutoff,)).fetchall()
        
        # Group by event/market
        by_em = defaultdict(lambda: defaultdict(list))
        for r in rows:
            key = (r["event_id"], r["market"])
            by_em[key][r["outcome"]].append(r)
        
        for (event_id, market), outcomes in by_em.items():
            if len(outcomes) < 2:
                continue
            
            sport = self._get_sport(event_id, db)
            arb = self._check_arbitrage(event_id, sport, market, outcomes)
            if arb:
                self._opportunities.append(arb)
                await self._emit_arbitrage(arb)
        
        db.close()
    
    def _get_sport(self, event_id: str, db) -> str:
        row = db.execute("SELECT sport FROM events WHERE id = ?", (event_id,)).fetchone()
        return row["sport"] if row else ""
    
    def _check_arbitrage(self, event_id: str, sport: str, market: str,
                         outcomes: Dict[str, List[dict]]) -> Optional[ArbitrageOpportunity]:
        """Check if arbitrage exists across books for this market."""
        # Find best price for each outcome
        best_prices = {}
        for outcome, books in outcomes.items():
            best = max(books, key=lambda x: x["price"])  # Higher price = better for bettor
            best_prices[outcome] = best
        
        if len(best_prices) < 2:
            return None
        
        # Calculate total implied probability
        total_implied = 0.0
        for outcome, book_data in best_prices.items():
            imp = om.breakeven_pct(book_data["price"])
            total_implied += imp
        
        # Arbitrage if total implied < 1.0
        if total_implied < 1.0 - 1e-6:
            profit_pct = 1.0 - total_implied
            if profit_pct >= self.min_profit_pct:
                # Calculate stake distribution
                stake_dist = {}
                for outcome, book_data in best_prices.items():
                    imp = om.breakeven_pct(book_data["price"])
                    stake_dist[outcome] = imp / total_implied
                
                return ArbitrageOpportunity(
                    event_id=event_id,
                    sport=sport,
                    market=market,
                    outcomes=[
                        {
                            "outcome": o,
                            "book": d["book"],
                            "price": d["price"],
                            "point": d["point"],
                            "implied_prob": om.breakeven_pct(d["price"])
                        }
                        for o, d in best_prices.items()
                    ],
                    total_implied=total_implied,
                    profit_pct=profit_pct,
                    stake_distribution=stake_dist
                )
        return None
    
    async def _scan_middles(self) -> None:
        """Scan for middle opportunities (different points at different books)."""
        db = dbmod.connect()
        cutoff = time.time() - 300
        
        rows = db.execute("""
            SELECT event_id, sport, market, outcome, book, price, point
            FROM odds_snapshots
            WHERE ts >= ? AND market IN ('spreads', 'spread', 'totals', 'total')
            AND point IS NOT NULL
            ORDER BY event_id, market, outcome, point
        """, (cutoff,)).fetchall()
        
        # Group by event/market/outcome
        by_emo = defaultdict(list)
        for r in rows:
            key = (r["event_id"], r["market"], r["outcome"])
            by_emo[key].append(r)
        
        # Check for middles (same side, different points)
        for (event_id, market, outcome), books in by_emo.items():
            if len(books) < 2:
                continue
            
            sport = self._get_sport(event_id, db)
            points = sorted(set(b["point"] for b in books))
            
            for i in range(len(points) - 1):
                p1, p2 = points[i], points[i+1]
                gap = abs(p2 - p1)
                
                # NFL/NCAAF: key numbers 3, 7, 10 -> gap >= 0.5 around key = middle
                # NBA: gap >= 1.0
                # MLB/NHL: gap >= 0.5
                min_gap = self._min_middle_gap(sport, market)
                
                if gap >= min_gap:
                    # Find best prices at each point
                    b1 = max([b for b in books if b["point"] == p1], key=lambda x: x["price"])
                    b2 = max([b for b in books if b["point"] == p2], key=lambda x: x["price"])
                    
                    # Check if both sides are +EV (risk-free middle)
                    imp1 = om.breakeven_pct(b1["price"])
                    imp2 = om.breakeven_pct(b2["price"])
                    
                    if imp1 + imp2 < 1.0:
                        self._middles.append(MiddleOpportunity(
                            event_id=event_id,
                            sport=sport,
                            market=market,
                            side_a={"outcome": outcome, "book": b1["book"], "price": b1["price"], "point": p1},
                            side_b={"outcome": outcome, "book": b2["book"], "price": b2["price"], "point": p2},
                            middle_range=(min(p1, p2), max(p1, p2)),
                            risk_free=True
                        ))
                        await self._emit_middle(event_id, sport, market, outcome, p1, p2, b1, b2)
        
        db.close()
    
    def _min_middle_gap(self, sport: str, market: str) -> float:
        if "football" in sport:
            return 0.5  # Key numbers: 3, 7, 10
        elif "basketball" in sport:
            return 1.0
        else:
            return 0.5
    
    async def _emit_arbitrage(self, arb: ArbitrageOpportunity) -> None:
        if self.event_bus:
            await self.event_bus.publish("arbitrage.opportunity", {
                "event_id": arb.event_id,
                "sport": arb.sport,
                "market": arb.market,
                "outcomes": arb.outcomes,
                "total_implied": arb.total_implied,
                "profit_pct": arb.profit_pct,
                "stake_distribution": arb.stake_distribution,
                "ts": time.time()
            })
    
    async def _emit_middle(self, event_id: str, sport: str, market: str, outcome: str,
                           p1: float, p2: float, b1: dict, b2: dict) -> None:
        if self.event_bus:
            await self.event_bus.publish("arbitrage.middle", {
                "event_id": event_id,
                "sport": sport,
                "market": market,
                "outcome": outcome,
                "point_a": p1,
                "point_b": p2,
                "book_a": b1["book"],
                "price_a": b1["price"],
                "book_b": b2["book"],
                "price_b": b2["price"],
                "gap": abs(p2 - p1),
                "ts": time.time()
            })
    
    def get_recent_arbitrage(self, hours: float = 24) -> List[ArbitrageOpportunity]:
        cutoff = time.time() - hours * 3600
        return [a for a in self._opportunities if time.time() - cutoff < hours * 3600]
    
    def get_recent_middles(self, hours: float = 24) -> List[MiddleOpportunity]:
        cutoff = time.time() - hours * 3600
        return [m for m in self._middles if time.time() - cutoff < hours * 3600]


async def create_arbitrage_detector(config: AgentConfig = None, event_bus: EventBus = None) -> ArbitrageDetectorAgent:
    if config is None:
        config = AgentConfig(
            name="arbitrage_detector",
            enabled=True,
            interval_seconds=60,  # Every minute
            config={"min_profit_pct": 0.01, "max_stake_pct": 0.05}
        )
    agent = ArbitrageDetectorAgent(config, event_bus)
    return agent