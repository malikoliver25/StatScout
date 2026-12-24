"""
ClosingLineAnalyzerAgent - Tracks CLV (Closing Line Value) per book, market, sport.
Compares bet price vs closing line to measure edge quality.
All free data from Odds API + internal picks DB.
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple
from .. import db as dbmod
from ..engine import odds_math as om
from .base import BaseAgent, AgentConfig, Event, EventBus
from .sharp_book_tracker import _calculate_sharp_consensus_fair_value, EXCHANGE_BOOKS


@dataclass
class CLVRecord:
    """Single CLV measurement."""
    pick_id: int
    event_id: str
    sport: str
    market: str
    book: str
    bet_price: int
    bet_point: Optional[float]
    closing_price: int
    closing_point: Optional[float]
    clv_pp: float  # CLV in percentage points
    clv_cents: float  # CLV in cents (American odds)
    ts: float


@dataclass
class BookCLVSummary:
    """Aggregated CLV per book."""
    book: str
    sport: str
    market: str
    n_picks: int
    avg_clv_pp: float
    avg_clv_cents: float
    win_rate: float
    profit_per_unit: float


class ClosingLineAnalyzerAgent(BaseAgent):
    """Tracks and analyzes Closing Line Value per book/market/sport."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._clv_records: List[CLVRecord] = []
        self._summaries: Dict[str, BookCLVSummary] = {}
        self._running = False
        
        # Read leak detection thresholds from config
        cl_config = config.config.get("closing_line_analyzer", {}) if config and config.config else {}
        self._leak_min_n = cl_config.get("clv_leak_min_n", 10)
        self._leak_max_avg_clv = cl_config.get("clv_leak_max_avg_clv", -0.02)
        self._leak_alert_enabled = cl_config.get("clv_leak_alert_enabled", True)
    
    async def _on_start(self) -> None:
        self._running = True
        await self._load_historical_clv()
        self.logger.info("ClosingLineAnalyzerAgent started")
    
    async def _on_stop(self) -> None:
        self._running = False
        self.logger.info("ClosingLineAnalyzerAgent stopped")
    
    async def _run_once(self) -> None:
        """Periodic CLV calculation for settled picks."""
        if not self._running:
            return
        
        try:
            await self._calculate_recent_clv()
            await self._update_summaries()
            await self._persist_clv()
            await self._check_and_alert_leaks()
        except Exception as e:
            self.logger.error(f"CLV calculation failed: {e}")
    
    async def _load_historical_clv(self) -> None:
        """Load existing CLV from database."""
        db = dbmod.connect()
        rows = db.execute("""
            SELECT pick_id, event_id, sport, market, book, 
                   bet_price, bet_point, closing_price, closing_point,
                   clv_pp, clv_cents, ts
            FROM clv_records
            WHERE ts >= ?
        """, (time.time() - 30 * 86400,)).fetchall()  # Last 30 days
        
        for r in rows:
            self._clv_records.append(CLVRecord(
                pick_id=r["pick_id"],
                event_id=r["event_id"],
                sport=r["sport"],
                market=r["market"],
                book=r["book"],
                bet_price=r["bet_price"],
                bet_point=r["bet_point"],
                closing_price=r["closing_price"],
                closing_point=r["closing_point"],
                clv_pp=r["clv_pp"],
                clv_cents=r["clv_cents"],
                ts=r["ts"]
            ))
        db.close()
        self.logger.info(f"Loaded {len(self._clv_records)} historical CLV records")
    
    async def _calculate_recent_clv(self) -> None:
        """Calculate CLV for recently settled picks without closing lines."""
        db = dbmod.connect()
        
        # Find settled picks without CLV
        rows = db.execute("""
            SELECT p.id, p.event_id, p.sport, p.market, p.outcome, p.price, p.point,
                   p.book, p.ts, p.result
            FROM picks p
            LEFT JOIN clv_records c ON c.pick_id = p.id
            WHERE p.result IN ('win', 'loss', 'push')
            AND c.pick_id IS NULL
            AND p.ts >= ?
        """, (time.time() - 7 * 86400,)).fetchall()  # Last 7 days
        
        for row in rows:
            clv = await self._calculate_pick_clv(db, row)
            if clv:
                self._clv_records.append(clv)
        
        db.close()
    
    async def _calculate_pick_clv(self, db, row: dict) -> Optional[CLVRecord]:
        """Calculate CLV for a single pick."""
        event_id = row["event_id"]
        market = row["market"]
        book = row["book"] or "pinnacle"  # Default to Pinnacle for closing
        bet_price = row["price"]
        bet_point = row["point"]
        
        # Get closing line (last snapshot before game start)
        close_row = db.execute("""
            SELECT price, point
            FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND book = ?
            ORDER BY ts DESC
            LIMIT 1
        """, (event_id, market, book)).fetchone()
        
        if not close_row:
            # Try any book
            close_row = db.execute("""
                SELECT price, point, book
                FROM odds_snapshots
                WHERE event_id = ? AND market = ?
                ORDER BY ts DESC
                LIMIT 1
            """, (event_id, market)).fetchone()
        
        if not close_row:
            return None
        
        closing_price = close_row["price"]
        closing_point = close_row["point"]
        closing_book = close_row.get("book", book)
        
        # Calculate exchange fair value if available
        fair_value = None
        try:
            snaps = db.execute("""
                SELECT book, price, point
                FROM odds_snapshots
                WHERE event_id = ? AND market = ? AND book IN ({})
                ORDER BY ts DESC
                LIMIT 10
            """.format(','.join(['?'] * len(EXCHANGE_BOOKS))), 
                [event_id, market] + EXCHANGE_BOOKS).fetchall()
            
            if snaps:
                from .sharp_book_tracker import LineSnapshot
                fair_value = _calculate_sharp_consensus_fair_value(
                    event_id, market,
                    [LineSnapshot(s["book"], market, row.get("outcome", ""), s["price"], s["point"], 0) for s in snaps]
                )
        except Exception:
            pass  # Fair value optional
        
        # Calculate CLV
        if market in ("spreads", "spread", "totals", "total"):
            if bet_point is not None and closing_point is not None:
                # Point spread CLV
                clv_pp = (bet_point - closing_point) * 0.1  # Rough: 1 point = 10%
                clv_cents = self._price_to_cents(closing_price) - self._price_to_cents(bet_price)
            else:
                return None
        elif market in ("h2h", "moneyline"):
            # Moneyline CLV
            bet_imp = om.breakeven_pct(bet_price)
            close_imp = om.breakeven_pct(closing_price)
            clv_pp = bet_imp - close_imp
            clv_cents = self._price_to_cents(closing_price) - self._price_to_cents(bet_price)
        else:
            # Player props - use price only
            bet_imp = om.breakeven_pct(bet_price)
            close_imp = om.breakeven_pct(closing_price)
            clv_pp = bet_imp - close_imp
            clv_cents = self._price_to_cents(closing_price) - self._price_to_cents(bet_price)
        
        # Use sharp consensus fair value if available
        if fair_value and fair_value.get("fair_probs"):
            # Get the fair probability for our outcome
            outcome = row.get("outcome", "")
            fair_imp = fair_value["fair_probs"].get(outcome)
            if fair_imp is not None:
                # Compare bet price to fair probability
                if market in ("h2h", "moneyline"):
                    bet_imp = om.breakeven_pct(bet_price)
                    clv_pp = bet_imp - fair_imp
                    clv_cents = (fair_imp - bet_imp) * 100
                elif market in ("spreads", "spread", "totals", "total"):
                    # For spreads/totals, fair is ~50% per side
                    clv_pp = 0.5 - fair_imp
                    clv_cents = (fair_imp - 0.5) * 100
        
        # Also use consensus line for spreads/totals CLV
        if fair_value and fair_value.get("consensus_line"):
            consensus_line = fair_value["consensus_line"]
            if market in ("spreads", "spread", "totals", "total") and bet_point is not None:
                consensus_point = consensus_line.get("consensus_point")
                if consensus_point is not None:
                    # CLV based on line movement vs consensus
                    clv_pp = (bet_point - consensus_point) * 0.1
                    consensus_ml = consensus_line.get("consensus_moneyline")
                    if consensus_ml is not None:
                        clv_cents = self._price_to_cents(consensus_ml) - self._price_to_cents(bet_price)
        
        return CLVRecord(
            pick_id=row["id"],
            event_id=event_id,
            sport=row["sport"],
            market=market,
            book=closing_book,
            bet_price=bet_price,
            bet_point=bet_point,
            closing_price=closing_price,
            closing_point=closing_point,
            clv_pp=clv_pp,
            clv_cents=clv_cents,
            ts=time.time()
        )
    
    def _price_to_cents(self, price: int) -> float:
        """Convert American odds to cents (breakeven %)."""
        if price > 0:
            return 100.0 / (price + 100.0)
        else:
            return abs(price) / (abs(price) + 100.0)
    
    async def _update_summaries(self) -> None:
        """Update aggregated CLV summaries."""
        by_key = defaultdict(list)
        for r in self._clv_records:
            key = (r.book, r.sport, r.market)
            by_key[key].append(r)
        
        for key, records in by_key.items():
            book, sport, market = key
            n = len(records)
            avg_pp = sum(r.clv_pp for r in records) / n
            avg_cents = sum(r.clv_cents for r in records) / n
            
            # Get win rate from picks
            db = dbmod.connect()
            win_row = db.execute("""
                SELECT result FROM picks
                WHERE book = ? AND sport = ? AND market = ?
                AND result IN ('win', 'loss')
            """, (book, sport, market)).fetchall()
            db.close()
            
            if win_row:
                wins = sum(1 for r in win_row if r["result"] == "win")
                win_rate = wins / len(win_row)
            else:
                win_rate = 0.0
            
            # Profit per unit (assuming 1 unit bets)
            profit_per_unit = avg_cents * win_rate - (1 - win_rate)
            
            self._summaries[key] = BookCLVSummary(
                book=book,
                sport=sport,
                market=market,
                n_picks=n,
                avg_clv_pp=avg_pp,
                avg_clv_cents=avg_cents,
                win_rate=win_rate,
                profit_per_unit=profit_per_unit
            )
    
    async def _persist_clv(self) -> None:
        """Persist new CLV records to database."""
        db = dbmod.connect()
        new_records = [r for r in self._clv_records if not self._exists_in_db(db, r.pick_id)]
        
        for r in new_records:
            db.execute("""
                INSERT OR REPLACE INTO clv_records
                (pick_id, event_id, sport, market, book, bet_price, bet_point,
                 closing_price, closing_point, clv_pp, clv_cents, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (r.pick_id, r.event_id, r.sport, r.market, r.book,
                  r.bet_price, r.bet_point, r.closing_price, r.closing_point,
                  r.clv_pp, r.clv_cents, r.ts))
        
        dbmod.commit(db)
        db.close()
        
        if new_records:
            self.logger.info(f"Persisted {len(new_records)} new CLV records")
    
    def _exists_in_db(self, db, pick_id: int) -> bool:
        row = db.execute("SELECT 1 FROM clv_records WHERE pick_id = ?", (pick_id,)).fetchone()
        return row is not None
    
    def get_summary(self, book: str = None, sport: str = None, market: str = None) -> List[BookCLVSummary]:
        """Get CLV summaries with optional filters."""
        results = []
        for key, summary in self._summaries.items():
            b, s, m = key
            if book and b != book:
                continue
            if sport and s != sport:
                continue
            if market and m != market:
                continue
            results.append(summary)
        return sorted(results, key=lambda x: x.avg_clv_pp, reverse=True)
    
    def get_leaks(self, min_n: int = 10, max_avg_clv: float = -0.02) -> Dict[str, BookCLVSummary]:
        """Find CLV leaks (negative avg CLV with sufficient samples)."""
        leaks = {}
        for key, summary in self._summaries.items():
            if summary.n_picks >= min_n and summary.avg_clv_pp <= max_avg_clv:
                leaks[f"{summary.book}:{summary.sport}:{summary.market}"] = summary
        return leaks


    async def _check_and_alert_leaks(self) -> None:
        """Check for CLV leaks and emit alerts."""
        if not self._leak_alert_enabled:
            return
        try:
            leaks = self.get_leaks(min_n=self._leak_min_n, max_avg_clv=self._leak_max_avg_clv)
            if leaks:
                for key, summary in leaks.items():
                    if self.event_bus:
                        await self.event_bus.publish("clv.leak_detected", {
                            "book": summary.book,
                            "sport": summary.sport,
                            "market": summary.market,
                            "avg_clv_pp": summary.avg_clv_pp,
                            "n_picks": summary.n_picks,
                            "win_rate": summary.win_rate,
                            "ts": time.time()
                        })
                    self.logger.warning(f"CLV leak detected: {summary.book}:{summary.sport}:{summary.market} "
                                      f"avg_clv={summary.avg_clv_pp:.4f} n={summary.n_picks}")
        except Exception as e:
            self.logger.error(f"Leak check failed: {e}")


async def create_closing_line_analyzer(config: AgentConfig = None, event_bus: EventBus = None) -> ClosingLineAnalyzerAgent:
    """Factory function to create ClosingLineAnalyzerAgent."""
    if config is None:
        config = AgentConfig(
            name="closing_line_analyzer",
            enabled=True,
            interval_seconds=300,  # Every 5 minutes
            config={}
        )
    agent = ClosingLineAnalyzerAgent(config, event_bus)
    return agent