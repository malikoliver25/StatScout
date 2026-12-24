"""
Shadow Ledger - Phase 2: Paper trading ledger for agent picks.
Tracks agent picks as paper=1 entries, grades them, computes CLV.
"""
import asyncio
import datetime
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum

from .. import db as dbmod


class ShadowResult(str, Enum):
    """Result of a shadow pick."""
    PENDING = "pending"
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"
    VOID = "void"


@dataclass
class ShadowPick:
    """A pick tracked in the shadow ledger."""
    id: int = 0
    run_id: str = ""
    event_id: str = ""
    sport: str = ""
    market: str = ""
    side: str = ""
    line: float = 0.0
    price: int = 0
    edge: float = 0.0
    model_prob: float = 0.0
    confidence: float = 0.0
    bet_type: str = "pick"  # pick, prop, parlay
    kelly_units: float = 0.0
    units: float = 0.0
    source: str = "agent"
    metadata: Dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    result: ShadowResult = ShadowResult.PENDING
    result_graded_ts: Optional[float] = None
    clv_delta: Optional[float] = None
    pinnacle_close_price: Optional[int] = None
    pinnacle_close_ts: Optional[float] = None
    clv_excluded: int = 0
    paper: int = 1


class ShadowLedger:
    """
    Paper trading ledger for agent picks.
    
    Logs all agent picks as paper=1 entries, grades them against results,
    computes CLV against Pinnacle close, tracks performance metrics.
    """
    
    def __init__(self, db):
        self.db = db
        self._init_tables()
    
    def _init_tables(self) -> None:
        """Initialize shadow ledger tables."""
        # Drop and recreate to ensure schema is correct (handles migration)
        self.db.executescript("""
            DROP TABLE IF EXISTS agent_picks_shadow;
            DROP TABLE IF EXISTS shadow_performance;
            
            CREATE TABLE agent_picks_shadow (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                market TEXT NOT NULL,
                side TEXT NOT NULL,
                line REAL,
                price INTEGER,
                edge REAL,
                model_prob REAL,
                confidence REAL,
                bet_type TEXT,
                kelly_units REAL,
                units REAL,
                source TEXT,
                metadata TEXT,
                ts REAL NOT NULL,
                result TEXT DEFAULT 'pending',
                result_graded_ts REAL,
                clv_delta REAL,
                pinnacle_close_price INTEGER,
                pinnacle_close_ts REAL,
                clv_excluded INTEGER DEFAULT 0,
                paper INTEGER DEFAULT 1
            );
            
            CREATE INDEX idx_agent_picks_shadow_run ON agent_picks_shadow(run_id);
            CREATE INDEX idx_agent_picks_shadow_event ON agent_picks_shadow(event_id, market, side);
            CREATE INDEX idx_agent_picks_shadow_result ON agent_picks_shadow(result);
            CREATE INDEX idx_agent_picks_shadow_ts ON agent_picks_shadow(ts);
            
            CREATE TABLE shadow_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                period_start TEXT NOT NULL,
                period_end TEXT NOT NULL,
                sport TEXT,
                market TEXT,
                total_picks INTEGER,
                wins INTEGER,
                losses INTEGER,
                pushes INTEGER,
                win_rate REAL,
                avg_edge REAL,
                avg_model_prob REAL,
                total_units REAL,
                total_pnl REAL,
                roi REAL,
                clv_pct REAL,
                avg_clv_delta REAL,
                ts REAL NOT NULL
            );
            
            CREATE INDEX idx_shadow_perf_period ON shadow_performance(period_start, period_end);
        """)
        self.db.commit()
    
    def log_pick(self, pick: Dict) -> int:
        """Log a pick to the shadow ledger. Returns the pick ID."""
        cursor = self.db.execute("""
            INSERT INTO agent_picks_shadow (
                run_id, event_id, sport, market, side, line, price,
                edge, model_prob, confidence, bet_type, kelly_units,
                units, source, metadata, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pick.get("run_id", ""),
            pick.get("event_id", ""),
            pick.get("sport", ""),
            pick.get("market", ""),
            pick.get("side", ""),
            pick.get("line", 0.0),
            pick.get("price", 0),
            pick.get("edge", 0.0),
            pick.get("model_prob", 0.0),
            pick.get("confidence", 0.0),
            pick.get("bet_type", "pick"),
            pick.get("kelly_units", 0.0),
            pick.get("units", 0.0),
            pick.get("source", "agent"),
            str(pick.get("metadata", {})),
            pick.get("ts", time.time()),
        ))
        self.db.commit()
        return cursor.lastrowid
    
    def log_picks_batch(self, picks: List[Dict]) -> List[int]:
        """Log multiple picks at once."""
        ids = []
        for pick in picks:
            ids.append(self.log_pick(pick))
        return ids
    
    def grade_pick(self, pick_id: int, result: ShadowResult, 
                   clv_delta: float = None, pinnacle_close_price: int = None) -> bool:
        """Grade a shadow pick with result and CLV."""
        ts = time.time()
        self.db.execute("""
            UPDATE agent_picks_shadow
            SET result = ?, result_graded_ts = ?, clv_delta = ?,
                pinnacle_close_price = ?, pinnacle_close_ts = ?
            WHERE id = ?
        """, (result.value, ts, clv_delta, pinnacle_close_price, ts, pick_id))
        self.db.commit()
        return True
    
    def get_ungraded_picks(self) -> List[Dict]:
        """Get all picks pending grading."""
        rows = self.db.execute("""
            SELECT * FROM agent_picks_shadow
            WHERE result = 'pending'
            ORDER BY ts
        """).fetchall()
        return [dict(r) for r in rows]
    
    def get_picks_for_grading(self, hours_ago: float = 3) -> List[Dict]:
        """Get picks old enough to grade (game should be finished)."""
        cutoff = time.time() - (hours_ago * 3600)
        rows = self.db.execute("""
            SELECT * FROM agent_picks_shadow
            WHERE result = 'pending' AND ts < ?
            ORDER BY ts
        """, (cutoff,)).fetchall()
        return [dict(r) for r in rows]
    
    def compute_clv(self, pick: Dict) -> Optional[float]:
        """Compute CLV delta for a pick against Pinnacle close."""
        try:
            from ..engine import odds_math as om, clv as clv_mod
            
            close_price = pick.get("pinnacle_close_price")
            entry_price = pick.get("price")
            market = pick.get("market", "h2h")
            point = pick.get("line")
            side = pick.get("side", "")
            
            if close_price is None or entry_price is None:
                return None
            
            return clv_mod.clv_delta(entry_price, close_price, market, point, None, side)
        except Exception:
            return None
    
    def auto_grade_from_results(self) -> int:
        """
        Auto-grade shadow picks by matching with graded production picks.
        Returns number of picks graded.
        """
        ungraded = self.get_picks_for_grading(hours_ago=3)
        graded_count = 0
        
        for pick in ungraded:
            # Look for matching production pick
            prod = self.db.execute("""
                SELECT result, units, clv_delta, pinnacle_close_price
                FROM picks
                WHERE event_id = ? AND market = ? AND outcome = ?
                AND result IS NOT NULL AND result != 'void'
                AND paper = 0
                ORDER BY ts DESC LIMIT 1
            """, (pick["event_id"], pick["market"], pick["side"])).fetchone()
            
            if prod:
                result_map = {"win": ShadowResult.WIN, "loss": ShadowResult.LOSS, "push": ShadowResult.PUSH}
                result = result_map.get(prod["result"], ShadowResult.VOID)
                
                self.grade_pick(
                    pick["id"],
                    result,
                    clv_delta=prod["clv_delta"],
                    pinnacle_close_price=prod["pinnacle_close_price"]
                )
                graded_count += 1
        
        return graded_count
    
    def compute_performance(self, days_back: int = 7) -> Dict:
        """Compute performance metrics for shadow picks."""
        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_back)
        cutoff_ts = cutoff.timestamp()
        
        rows = self.db.execute("""
            SELECT * FROM agent_picks_shadow
            WHERE ts >= ? AND result != 'pending'
        """, (cutoff_ts,)).fetchall()
        
        if not rows:
            return {
                "period_days": days_back,
                "total_picks": 0,
                "wins": 0,
                "losses": 0,
                "pushes": 0,
                "win_rate": 0.0,
                "avg_edge": 0.0,
                "avg_model_prob": 0.0,
                "total_units": 0.0,
                "total_pnl": 0.0,
                "roi": 0.0,
                "clv_pct": 0.0,
                "avg_clv_delta": 0.0,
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
            "period_days": days_back,
            "total_picks": total,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate": wins / max(1, total - pushes),
            "avg_edge": sum(r["edge"] or 0 for r in rows) / total,
            "avg_model_prob": sum(r["model_prob"] or 0 for r in rows) / total,
            "total_units": total_units,
            "total_pnl": total_pnl,
            "roi": total_pnl / max(1, total_units),
            "clv_pct": clv_pct,
            "avg_clv_delta": avg_clv,
        }
    
    def compute_performance_by_sport_market(self, days_back: int = 30) -> List[Dict]:
        """Compute performance broken down by sport and market."""
        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_back)
        cutoff_ts = cutoff.timestamp()
        
        rows = self.db.execute("""
            SELECT sport, market, result, units, edge, model_prob, clv_delta
            FROM agent_picks_shadow
            WHERE ts >= ? AND result != 'pending'
        """, (cutoff_ts,)).fetchall()
        
        from collections import defaultdict
        by_sm = defaultdict(list)
        for r in rows:
            key = (r["sport"], r["market"])
            by_sm[key].append(r)
        
        results = []
        for (sport, market), picks in by_sm.items():
            total = len(picks)
            wins = sum(1 for p in picks if p["result"] == "win")
            losses = sum(1 for p in picks if p["result"] == "loss")
            pushes = sum(1 for p in picks if p["result"] == "push")
            
            total_units = sum(p["units"] or 0 for p in picks)
            total_pnl = sum(
                (p["units"] or 0) * (1 if p["result"] == "win" else -1 if p["result"] == "loss" else 0)
                for p in picks
            )
            
            clv_picks = [p for p in picks if p["clv_delta"] is not None]
            clv_pct = sum(1 for p in clv_picks if p["clv_delta"] > 0) / len(clv_picks) if clv_picks else 0.0
            
            results.append({
                "sport": sport,
                "market": market,
                "total_picks": total,
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "win_rate": wins / max(1, total - pushes),
                "avg_edge": sum(p["edge"] or 0 for p in picks) / total,
                "avg_model_prob": sum(p["model_prob"] or 0 for p in picks) / total,
                "total_units": total_units,
                "total_pnl": total_pnl,
                "roi": total_pnl / max(1, total_units),
                "clv_pct": clv_pct,
            })
        
        return sorted(results, key=lambda x: x["total_pnl"], reverse=True)
    
    def persist_performance_snapshot(self, days_back: int = 7) -> None:
        """Persist a performance snapshot to shadow_performance table."""
        perf = self.compute_performance(days_back)
        by_sm = self.compute_performance_by_sport_market(days_back)
        
        period_end = datetime.datetime.now(datetime.timezone.utc)
        period_start = period_end - datetime.timedelta(days=days_back)
        
        # Overall snapshot
        self.db.execute("""
            INSERT INTO shadow_performance (
                period_start, period_end, sport, market,
                total_picks, wins, losses, pushes, win_rate,
                avg_edge, avg_model_prob, total_units, total_pnl,
                roi, clv_pct, avg_clv_delta, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            period_start.isoformat(), period_end.isoformat(), None, None,
            perf["total_picks"], perf["wins"], perf["losses"], perf["pushes"],
            perf["win_rate"], perf["avg_edge"], perf["avg_model_prob"],
            perf["total_units"], perf["total_pnl"], perf["roi"],
            perf["clv_pct"], perf["avg_clv_delta"], time.time()
        ))
        
        # Per sport/market snapshots
        for sm in by_sm:
            self.db.execute("""
                INSERT INTO shadow_performance (
                    period_start, period_end, sport, market,
                    total_picks, wins, losses, pushes, win_rate,
                    avg_edge, avg_model_prob, total_units, total_pnl,
                    roi, clv_pct, ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                period_start.isoformat(), period_end.isoformat(),
                sm["sport"], sm["market"],
                sm["total_picks"], sm["wins"], sm["losses"], sm["pushes"],
                sm["win_rate"], sm["avg_edge"], sm["avg_model_prob"],
                sm["total_units"], sm["total_pnl"], sm["roi"],
                sm["clv_pct"], time.time()
            ))
        
        self.db.commit()


class ShadowGrader:
    """
    Background task that continuously grades shadow picks.
    Runs every 5 minutes, grades picks 3+ hours old.
    """
    
    def __init__(self, db):
        self.ledger = ShadowLedger(db)
        self._running = False
        self._task: Optional[asyncio.Task] = None
    
    async def start(self, interval: int = 300) -> None:
        """Start the background grader."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop(interval))
    
    async def stop(self) -> None:
        """Stop the background grader."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
    
    async def _run_loop(self, interval: int) -> None:
        """Main grading loop."""
        while self._running:
            try:
                # Auto-grade from production results
                graded = self.ledger.auto_grade_from_results()
                if graded > 0:
                    print(f"[ShadowGrader] Auto-graded {graded} shadow picks")
                
                # Persist performance snapshot (hourly)
                if int(time.time()) % 3600 < interval:
                    self.ledger.persist_performance_snapshot(days_back=7)
                    self.ledger.persist_performance_snapshot(days_back=30)
                
            except Exception as e:
                print(f"[ShadowGrader] Error: {e}")
            
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break


# Convenience functions
_shadow_ledger: Optional[ShadowLedger] = None
_shadow_grader: Optional[ShadowGrader] = None


def get_shadow_ledger(db) -> ShadowLedger:
    """Get or create shadow ledger instance."""
    global _shadow_ledger
    if _shadow_ledger is None:
        _shadow_ledger = ShadowLedger(db)
    return _shadow_ledger


async def start_shadow_grader(db, interval: int = 300) -> ShadowGrader:
    """Start the shadow grader background task."""
    global _shadow_grader
    _shadow_grader = ShadowGrader(db)
    await _shadow_grader.start(interval)
    return _shadow_grader


async def stop_shadow_grader() -> None:
    """Stop the shadow grader."""
    global _shadow_grader
    if _shadow_grader:
        await _shadow_grader.stop()
        _shadow_grader = None