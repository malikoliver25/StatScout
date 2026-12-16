"""
Paper Trading Ledger - Tracks hypothetical picks with point-in-time timestamps.
Integrates with walk-forward certification and agent pipeline.
"""

from __future__ import annotations
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
from pathlib import Path

from .. import db as dbmod
# Lazy imports to avoid circular dependency
# from ..engine import calibrate
# from ..engine.sharp_book import compute_calibration_metrics

logger = logging.getLogger(__name__)


class LedgerEntryType(str, Enum):
    """Types of ledger entries."""
    PICK_PLACED = "pick_placed"
    PICK_VOIDED = "pick_voided"
    PICK_GRADED = "pick_graded"
    CLV_UPDATE = "clv_update"
    DAILY_SNAPSHOT = "daily_snapshot"
    REGIME_CHANGE = "regime_change"
    CIRCUIT_BREAKER = "circuit_breaker"


@dataclass
class PaperPick:
    """A paper trading pick with full metadata."""
    # Identity
    pick_id: str
    run_id: str
    event_id: str
    sport: str
    market: str
    outcome: str
    side: str
    
    # Pricing (point-in-time)
    entry_price: float
    entry_point: float
    entry_ts: float  # Unix timestamp when pick was placed
    commence_ts: float  # Game start time
    
    # Model
    model_prob: float
    implied_prob: float
    edge: float
    ev_per_unit: float
    kelly_fraction: float
    stake_units: float
    confidence: str
    category_scores: Dict[str, float] = field(default_factory=dict)
    
    # Context
    regime: str = ""
    active_features: Dict[str, bool] = field(default_factory=dict)
    regime_weights: Dict[str, float] = field(default_factory=dict)
    
    # Grading
    actual_result: Optional[str] = None  # win/loss/push/void
    graded_ts: Optional[float] = None
    clv_delta: Optional[float] = None
    clv_excluded: bool = False
    close_price: Optional[float] = None
    close_ts: Optional[float] = None
    
    # Metadata
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'PaperPick':
        return cls(**data)
    
    def is_graded(self) -> bool:
        return self.actual_result in ("win", "loss", "push")
    
    def pnl_units(self) -> float:
        """P&L in units."""
        if self.actual_result == "win":
            return self.stake_units
        elif self.actual_result == "loss":
            return -self.stake_units
        return 0.0


@dataclass
class DailySnapshot:
    """Daily portfolio snapshot."""
    date: date
    timestamp: float
    bankroll: float
    peak_bankroll: float
    open_positions: int
    daily_pnl: float
    cumulative_pnl: float
    max_drawdown: float
    open_picks: List[str]  # pick_ids
    
    def to_dict(self) -> Dict:
        return asdict(self)


class PaperLedger:
    """
    Paper trading ledger with point-in-time correctness.
    Stores all picks, grades, and daily snapshots for backtesting.
    """
    
    def __init__(self, db, run_id: str, initial_bankroll: float = 10000.0):
        self.db = db
        self.run_id = run_id
        self.initial_bankroll = initial_bankroll
        self._picks: Dict[str, PaperPick] = {}
        self._daily_snapshots: List[DailySnapshot] = []
        self._bankroll = initial_bankroll
        self._peak_bankroll = initial_bankroll
        self._max_drawdown = 0.0
        self._cumulative_pnl = 0.0
        self._current_date: Optional[date] = None
        
        # Initialize database tables
        self._init_tables()
    
    def _init_tables(self):
        """Create ledger tables if they don't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS paper_ledger (
                run_id TEXT NOT NULL,
                pick_id TEXT NOT NULL,
                event_id TEXT,
                sport TEXT,
                market TEXT,
                outcome TEXT,
                side TEXT,
                entry_price REAL,
                entry_point REAL,
                entry_ts REAL,
                commence_ts REAL,
                model_prob REAL,
                implied_prob REAL,
                edge REAL,
                ev_per_unit REAL,
                kelly_fraction REAL,
                stake_units REAL,
                confidence TEXT,
                category_scores TEXT,
                regime TEXT,
                active_features TEXT,
                regime_weights TEXT,
                actual_result TEXT,
                graded_ts REAL,
                clv_delta REAL,
                clv_excluded INTEGER DEFAULT 0,
                close_price REAL,
                close_ts REAL,
                notes TEXT,
                tags TEXT,
                PRIMARY KEY (run_id, pick_id)
            )
        """)
        
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS paper_daily_snapshots (
                run_id TEXT NOT NULL,
                snapshot_date TEXT NOT NULL,
                timestamp REAL,
                bankroll REAL,
                peak_bankroll REAL,
                open_positions INTEGER,
                daily_pnl REAL,
                cumulative_pnl REAL,
                max_drawdown REAL,
                open_picks TEXT,
                PRIMARY KEY (run_id, snapshot_date)
            )
        """)
        
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_paper_ledger_run ON paper_ledger(run_id)
        """)
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_paper_ledger_event ON paper_ledger(run_id, event_id)
        """)
        self.db.execute("""
            CREATE INDEX IF NOT EXISTS idx_paper_ledger_graded ON paper_ledger(run_id, actual_result)
        """)
        self.db.commit()
    
    def place_pick(self, pick: PaperPick) -> None:
        """Record a new paper pick."""
        pick.run_id = self.run_id
        self._picks[pick.pick_id] = pick
        
        # Insert into database
        self.db.execute("""
            INSERT OR REPLACE INTO paper_ledger 
            (run_id, pick_id, event_id, sport, market, outcome, side,
             entry_price, entry_point, entry_ts, commence_ts,
             model_prob, implied_prob, edge, ev_per_unit, kelly_fraction,
             stake_units, confidence, category_scores, regime, active_features,
             regime_weights, actual_result, graded_ts, clv_delta, clv_excluded,
             close_price, close_ts, notes, tags)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pick.run_id, pick.pick_id, pick.event_id, pick.sport, pick.market,
            pick.outcome, pick.side, pick.entry_price, pick.entry_point,
            pick.entry_ts, pick.commence_ts, pick.model_prob, pick.implied_prob,
            pick.edge, pick.ev_per_unit, pick.kelly_fraction, pick.stake_units,
            pick.confidence, json.dumps(pick.category_scores), pick.regime,
            json.dumps(pick.active_features), json.dumps(pick.regime_weights),
            pick.actual_result, pick.graded_ts, pick.clv_delta,
            1 if pick.clv_excluded else 0, pick.close_price, pick.close_ts,
            pick.notes, json.dumps(pick.tags)
        ))
        self.db.commit()
    
    def grade_pick(self, pick_id: str, result: str, graded_ts: float,
                   close_price: Optional[float] = None,
                   close_ts: Optional[float] = None,
                   clv_delta: Optional[float] = None) -> None:
        """Grade a pick with actual result."""
        pick = self._picks.get(pick_id)
        if not pick:
            # Try loading from DB
            pick = self._load_pick(pick_id)
            if not pick:
                logger.warning(f"Pick {pick_id} not found for grading")
                return
        
        pick.actual_result = result
        pick.graded_ts = graded_ts
        pick.close_price = close_price
        pick.close_ts = close_ts
        pick.clv_delta = clv_delta
        
        # Update database
        self.db.execute("""
            UPDATE paper_ledger SET
                actual_result = ?, graded_ts = ?, close_price = ?,
                close_ts = ?, clv_delta = ?
            WHERE run_id = ? AND pick_id = ?
        """, (result, graded_ts, close_price, close_ts, clv_delta,
              self.run_id, pick_id))
        self.db.commit()
        
        # Update bankroll tracking
        if result in ("win", "loss"):
            pnl = pick.pnl_units()
            self._bankroll *= (1 + pnl / 100.0)
            self._cumulative_pnl += pnl
            if self._bankroll > self._peak_bankroll:
                self._peak_bankroll = self._bankroll
            dd = (self._peak_bankroll - self._bankroll) / self._peak_bankroll
            if dd > self._max_drawdown:
                self._max_drawdown = dd
    
    def update_clv(self, pick_id: str, clv_delta: float, close_price: float, close_ts: float) -> None:
        """Update CLV for a pick."""
        pick = self._picks.get(pick_id)
        if pick:
            pick.clv_delta = clv_delta
            pick.close_price = close_price
            pick.close_ts = close_ts
            pick.clv_excluded = False
            
            self.db.execute("""
                UPDATE paper_ledger SET
                    clv_delta = ?, close_price = ?, close_ts = ?, clv_excluded = 0
                WHERE run_id = ? AND pick_id = ?
            """, (clv_delta, close_price, close_ts, self.run_id, pick_id))
            self.db.commit()
    
    def snapshot_daily(self, current_date: date, open_pick_ids: List[str]) -> DailySnapshot:
        """Create daily snapshot."""
        snapshot = DailySnapshot(
            date=current_date,
            timestamp=time.time(),
            bankroll=self._bankroll,
            peak_bankroll=self._peak_bankroll,
            open_positions=len(open_pick_ids),
            daily_pnl=self._cumulative_pnl if self._current_date != current_date else 0.0,
            cumulative_pnl=self._cumulative_pnl,
            max_drawdown=self._max_drawdown,
            open_picks=open_pick_ids
        )
        
        self._daily_snapshots.append(snapshot)
        self._current_date = current_date
        self._cumulative_pnl = 0.0  # Reset daily P&L
        
        # Save to database
        self.db.execute("""
            INSERT OR REPLACE INTO paper_daily_snapshots
            (run_id, snapshot_date, timestamp, bankroll, peak_bankroll,
             open_positions, daily_pnl, cumulative_pnl, max_drawdown, open_picks)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            self.run_id, current_date.isoformat(), snapshot.timestamp,
            snapshot.bankroll, snapshot.peak_bankroll, snapshot.open_positions,
            snapshot.daily_pnl, snapshot.cumulative_pnl, snapshot.max_drawdown,
            json.dumps(open_pick_ids)
        ))
        self.db.commit()
        
        return snapshot
    
    def _load_pick(self, pick_id: str) -> Optional[PaperPick]:
        """Load pick from database."""
        row = self.db.execute("""
            SELECT * FROM paper_ledger WHERE run_id = ? AND pick_id = ?
        """, (self.run_id, pick_id)).fetchone()
        
        if not row:
            return None
        
        pick = PaperPick(
            pick_id=row["pick_id"],
            run_id=row["run_id"],
            event_id=row["event_id"],
            sport=row["sport"],
            market=row["market"],
            outcome=row["outcome"],
            side=row["side"],
            entry_price=row["entry_price"],
            entry_point=row["entry_point"],
            entry_ts=row["entry_ts"],
            commence_ts=row["commence_ts"],
            model_prob=row["model_prob"],
            implied_prob=row["implied_prob"],
            edge=row["edge"],
            ev_per_unit=row["ev_per_unit"],
            kelly_fraction=row["kelly_fraction"],
            stake_units=row["stake_units"],
            confidence=row["confidence"],
            category_scores=json.loads(row["category_scores"] or "{}"),
            regime=row["regime"] or "",
            active_features=json.loads(row["active_features"] or "{}"),
            regime_weights=json.loads(row["regime_weights"] or "{}"),
            actual_result=row["actual_result"],
            graded_ts=row["graded_ts"],
            clv_delta=row["clv_delta"],
            clv_excluded=bool(row["clv_excluded"]),
            close_price=row["close_price"],
            close_ts=row["close_ts"],
            notes=row["notes"] or "",
            tags=json.loads(row["tags"] or "[]")
        )
        self._picks[pick_id] = pick
        return pick
    
    def get_all_picks(self) -> List[PaperPick]:
        """Get all picks for this run."""
        if not self._picks:
            rows = self.db.execute("""
                SELECT * FROM paper_ledger WHERE run_id = ?
            """, (self.run_id,)).fetchall()
            
            for row in rows:
                pick = PaperPick(
                    pick_id=row["pick_id"],
                    run_id=row["run_id"],
                    event_id=row["event_id"],
                    sport=row["sport"],
                    market=row["market"],
                    outcome=row["outcome"],
                    side=row["side"],
                    entry_price=row["entry_price"],
                    entry_point=row["entry_point"],
                    entry_ts=row["entry_ts"],
                    commence_ts=row["commence_ts"],
                    model_prob=row["model_prob"],
                    implied_prob=row["implied_prob"],
                    edge=row["edge"],
                    ev_per_unit=row["ev_per_unit"],
                    kelly_fraction=row["kelly_fraction"],
                    stake_units=row["stake_units"],
                    confidence=row["confidence"],
                    category_scores=json.loads(row["category_scores"] or "{}"),
                    regime=row["regime"] or "",
                    active_features=json.loads(row["active_features"] or "{}"),
                    regime_weights=json.loads(row["regime_weights"] or "{}"),
                    actual_result=row["actual_result"],
                    graded_ts=row["graded_ts"],
                    clv_delta=row["clv_delta"],
                    clv_excluded=bool(row["clv_excluded"]),
                    close_price=row["close_price"],
                    close_ts=row["close_ts"],
                    notes=row["notes"] or "",
                    tags=json.loads(row["tags"] or "[]")
                )
                self._picks[pick.pick_id] = pick
        
        return list(self._picks.values())
    
    def get_graded_picks(self) -> List[PaperPick]:
        """Get only graded picks."""
        return [p for p in self.get_all_picks() if p.is_graded()]
    
    def get_picks_by_sport(self, sport: str) -> List[PaperPick]:
        """Get picks filtered by sport."""
        return [p for p in self.get_all_picks() if p.sport == sport]
    
    def get_picks_by_market(self, market: str) -> List[PaperPick]:
        """Get picks filtered by market."""
        return [p for p in self.get_all_picks() if p.market == market]
    
    def compute_metrics(self) -> Dict[str, Any]:
        """Compute comprehensive backtest metrics."""
        picks = self.get_all_picks()
        graded = self.get_graded_picks()
        
        if not graded:
            return {"error": "No graded picks"}
        
        total = len(graded)
        wins = sum(1 for p in graded if p.actual_result == "win")
        losses = sum(1 for p in graded if p.actual_result == "loss")
        pushes = sum(1 for p in graded if p.actual_result == "push")
        
        total_units = sum(p.pnl_units() for p in graded)
        win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0
        roi = (self._bankroll - self.initial_bankroll) / self.initial_bankroll
        
        # CLV metrics
        clv_picks = [p for p in graded if p.clv_delta is not None and not p.clv_excluded]
        clv_pct = sum(1 for p in clv_picks if p.clv_delta > 0) / len(clv_picks) if clv_picks else 0
        avg_clv = sum(p.clv_delta for p in clv_picks) / len(clv_picks) if clv_picks else 0
        
        # Calibration
        preds = []
        outcomes = []
        for p in graded:
            if p.actual_result in ("win", "loss"):
                preds.append(p.model_prob)
                outcomes.append(1 if p.actual_result == "win" else 0)
        
        cal = {}
        if preds:
            from ..engine.sharp_book import compute_calibration_metrics
            cal = compute_calibration_metrics(preds, outcomes)
        
        # Sharpe from daily snapshots
        daily_returns = []
        prev_bankroll = self.initial_bankroll
        for snap in self._daily_snapshots:
            if prev_bankroll > 0:
                daily_returns.append((snap.bankroll - prev_bankroll) / prev_bankroll)
            prev_bankroll = snap.bankroll
        
        sharpe = 0.0
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = np.mean(daily_returns) / np.std(daily_returns) * math.sqrt(252)
        
        # By sport/market
        by_sport = {}
        by_market = {}
        for p in graded:
            for d in [by_sport, by_market]:
                key = p.sport if d is by_sport else p.market
                if key not in d:
                    d[key] = {"picks": 0, "wins": 0, "losses": 0, "units": 0.0}
                d[key]["picks"] += 1
                if p.actual_result == "win":
                    d[key]["wins"] += 1
                elif p.actual_result == "loss":
                    d[key]["losses"] += 1
                d[key]["units"] += p.pnl_units()
        
        return {
            "run_id": self.run_id,
            "total_picks": total,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate": win_rate,
            "total_units": total_units,
            "roi": roi,
            "bankroll": self._bankroll,
            "max_drawdown": self._max_drawdown,
            "sharpe_ratio": sharpe,
            "clv_pct": clv_pct,
            "avg_clv": avg_clv,
            "brier": cal.get("brier", 0.0),
            "log_loss": cal.get("log_loss", 0.0),
            "ece": cal.get("ece", 0.0),
            "by_sport": by_sport,
            "by_market": by_market,
            "daily_snapshots": len(self._daily_snapshots),
        }


# Import numpy at module level for metrics
import numpy as np