"""
Backtest runner for full pipeline replay.
Integrates: Paper Ledger, Walk-Forward Validation, Agent Orchestration.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import pickle
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from enum import Enum

import numpy as np
import pandas as pd

from ..fetch import odds as odds_api
from ..fetch import async_client as async_fetch
from ..engine import score as score_mod
from ..engine import odds_math as om
from ..engine import calibrate
from ..models.registry import get_model_registry, ModelRegistry
from ..engine.sharp_book import compute_calibration_metrics

# New backtest modules
from .ledger import PaperLedger, PaperPick, DailySnapshot
from .walkforward import WalkForwardValidator, WalkForwardConfig, WalkForwardResult
from .agent_orchestrator import AgentPipelineOrchestrator, AgentPipelineConfig, AgentPipelineResult

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for backtest run."""
    start_date: date
    end_date: date
    db: Any
    model_version: str = "production"
    initial_bankroll: float = 10000.0
    min_edge: float = 0.02
    min_ev_per_unit: float = 0.01
    min_confidence: str = "medium"
    kelly_fraction: float = 0.25
    max_units_per_pick: float = 2.0
    max_daily_units: float = 20.0
    replay_mode: str = "full"  # "full", "scoring_only", "filter_only", "agent_pipeline"
    
    # Agent pipeline config
    enable_agent_pipeline: bool = False
    
    # Walk-forward config
    run_walkforward: bool = True
    wf_min_train: int = 30
    wf_min_test: int = 10
    
    # Ledger config
    ledger_run_id: Optional[str] = None


@dataclass
class BacktestPick:
    """A pick made during backtest."""
    event_id: str
    sport: str
    market: str
    outcome: str
    side: str
    price: float
    point: float
    stake: float
    model_prob: float
    implied_prob: float
    edge: float
    ev_per_unit: float
    kelly_frac: float
    units: float
    confidence: str
    category_scores: Dict[str, float] = field(default_factory=dict)
    actual_result: Optional[str] = None


@dataclass
class DailyResult:
    """Results for a single day."""
    date: date
    picks: List[BacktestPick]
    wins: int
    losses: int
    pushes: int
    units: float
    bankroll: float


@dataclass
class BacktestResult:
    """Complete backtest results."""
    model_version: str
    start_date: date
    end_date: date
    total_picks: int
    total_wins: int
    total_losses: int
    total_pushes: int
    total_units: float
    roi: float
    max_drawdown: float
    sharpe_ratio: float
    clv_pct: float
    avg_clv: float
    execution_time_sec: float
    by_sport: Dict[str, Any] = field(default_factory=dict)
    by_market: Dict[str, Any] = field(default_factory=dict)
    brier: float = 0.0
    log_loss: float = 0.0
    ece: float = 0.0


class BacktestRunner:
    """
    Full pipeline backtest runner.
    Replays the entire pipeline on historical data with point-in-time correctness.
    """

    def __init__(
        self,
        config: BacktestConfig,
        db,
        registry: Optional[ModelRegistry] = None,
    ):
        self.config = config
        self.db = db
        self.registry = get_model_registry()
        self.model_version = config.model_version
        self._model = None
        self._model_meta = None

    async def run(self) -> BacktestResult:
        """Run the full backtest (legacy mode) or agent pipeline."""
        if self.config.enable_agent_pipeline:
            return await self._run_agent_pipeline()
        
        start_time = time.time()

        # Load model
        await self._load_model()

        # Initialize tracking
        daily_results = []
        bankroll = self.config.initial_bankroll
        peak_bankroll = bankroll
        max_drawdown = 0.0
        all_picks = []

        # Iterate through each day
        current_date = self.config.start_date
        while current_date <= self.config.end_date:
            logger.info(f"Backtesting {current_date}...")

            # Fetch historical odds for this date
            odds = await self._fetch_historical_odds(current_date)

            # Build events
            events = self._build_events(odds)

            # Score events
            scored = await self._score_events(events, current_date)

            # Filter and select picks
            picks = self._select_picks(scored)

            # Simulate results
            daily_result = self._simulate_day(picks, current_date, bankroll)

            # Update tracking
            bankroll = daily_result.bankroll
            if bankroll > peak_bankroll:
                peak_bankroll = bankroll
            drawdown = (peak_bankroll - bankroll) / peak_bankroll
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            daily_results.append(daily_result)
            all_picks.extend(picks)

            current_date += timedelta(days=1)

        # Compute final metrics
        result = self._compute_metrics(daily_results, all_picks, start_time)

        # Save to database
        await self._save_results(result)

        return result

    async def _run_agent_pipeline(self) -> BacktestResult:
        """Run the agent pipeline backtest."""
        from .agent_orchestrator import run_agent_pipeline_backtest
        
        result = await run_agent_pipeline_backtest(
            db=self.db,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            initial_bankroll=self.config.initial_bankroll,
            model_version=self.config.model_version,
            min_edge=self.config.min_edge,
            kelly_fraction=self.config.kelly_fraction,
            max_units_per_pick=self.config.max_units_per_pick,
            max_daily_units=self.config.max_daily_units,
        )
        
        # Convert AgentPipelineResult to BacktestResult for compatibility
        ledger_metrics = result.ledger_metrics
        
        return BacktestResult(
            model_version=result.model_version,
            start_date=result.start_date,
            end_date=result.end_date,
            total_picks=ledger_metrics.get("total_picks", 0),
            total_wins=ledger_metrics.get("wins", 0),
            total_losses=ledger_metrics.get("losses", 0),
            total_pushes=ledger_metrics.get("pushes", 0),
            total_units=ledger_metrics.get("total_units", 0.0),
            roi=ledger_metrics.get("roi", 0.0),
            max_drawdown=ledger_metrics.get("max_drawdown", 0.0),
            sharpe_ratio=ledger_metrics.get("sharpe_ratio", 0.0),
            clv_pct=ledger_metrics.get("clv_pct", 0.0),
            avg_clv=ledger_metrics.get("avg_clv", 0.0),
            brier=ledger_metrics.get("brier", 0.0),
            log_loss=ledger_metrics.get("log_loss", 0.0),
            ece=ledger_metrics.get("ece", 0.0),
            by_sport=ledger_metrics.get("by_sport", {}),
            by_market=ledger_metrics.get("by_market", {}),
            execution_time_sec=result.execution_time_sec,
        )

    async def _load_model(self):
        """Load the model for backtesting."""
        try:
            self._model = self.registry.load_model(self.model_version)
            meta = self.registry._metadata.get(self.model_version)
            self._model_meta = meta
        except Exception as e:
            logger.warning(f"Could not load model {self.model_version}: {e}")
            self._model = None

    async def _fetch_historical_odds(self, date: date) -> List[Dict]:
        """Fetch historical odds for a date from database."""
        date_str = date.strftime("%Y-%m-%d")

        rows = self.db.execute("""
            SELECT DISTINCT event_id, sport, market, outcome, price, point, 
                   book, ts, commence_time
            FROM odds_snapshots
            WHERE date(ts, 'unixepoch') = ?
            ORDER BY event_id, market, outcome, book
        """, (date_str,)).fetchall()

        if rows:
            events = {}
            for row in rows:
                eid = row["event_id"]
                if eid not in events:
                    events[eid] = {
                        "event_id": eid,
                        "sport": row["sport"],
                        "commence_time": row["commence_time"],
                        "markets": {}
                    }
                market_key = (row["market"], row["outcome"])
                if market_key not in events[eid]["markets"]:
                    events[eid]["markets"][market_key] = []
                events[eid]["markets"][market_key].append({
                    "book": row["book"],
                    "price": row["price"],
                    "point": row["point"],
                    "ts": row["ts"]
                })
            return list(events.values())
        return []

    def _build_events(self, odds: List[Dict]) -> List[Dict]:
        """Build event structures from odds data."""
        events = []
        for event in odds:
            eid = event["event_id"]
            sport = event["sport"]
            commence = event["commence_time"]
            
            # Group by market
            markets = {}
            for (market, outcome), books in event["markets"].items():
                if market not in markets:
                    markets[market] = {"outcomes": {}}
                markets[market]["outcomes"][outcome] = books
            
            events.append({
                "event_id": eid,
                "sport": sport,
                "commence_time": commence,
                "markets": markets
            })
        return events

    async def _score_events(self, events: List[Dict], current_date: date) -> List[Dict]:
        """Score events using the model."""
        scored = []
        for event in events:
            # Get model prediction
            model_prob = self._get_model_prob(event)
            
            # Get sharp book probabilities for devig
            sharp_probs = {}
            for market_name, market_data in event["markets"].items():
                for outcome, books in market_data["outcomes"].items():
                    key = (market_name, outcome)
                    prob = self._get_sharp_prob(books)
                    if prob is not None:
                        sharp_probs[key] = prob
            
            # Score each market/outcome
            for market_name, market_data in event["markets"].items():
                for outcome, books in market_data["outcomes"].items():
                    if not books:
                        continue
                    
                    # Get best price
                    best_book = max(books, key=lambda b: b["price"])
                    price = best_book["price"]
                    point = best_book.get("point", 0)
                    
                    # Model probability
                    mp = model_prob.get((market_name, outcome), 0.5)
                    
                    # Sharp probability
                    sp = sharp_probs.get((market_name, outcome))
                    
                    # Implied probability
                    ip = om.implied_prob(price)
                    
                    # Edge
                    edge = mp - ip
                    ev_per_unit = edge * om.decimal_odds(price)
                    
                    if edge >= self.config.min_edge and ev_per_unit >= self.config.min_ev_per_unit:
                        # Kelly fraction
                        kelly = om.kelly_fraction(mp, price)
                        kelly_adj = kelly * self.config.kelly_fraction
                        units = min(kelly_adj * 100, self.config.max_units_per_pick)
                        
                        scored.append({
                            "event_id": eid,
                            "sport": sport,
                            "market": market_name,
                            "outcome": outcome,
                            "side": "model",
                            "price": price,
                            "point": point,
                            "stake": 0,
                            "model_prob": mp,
                            "implied_prob": ip,
                            "edge": edge,
                            "ev_per_unit": ev_per_unit,
                            "kelly_frac": kelly_adj,
                            "units": units,
                            "confidence": "high" if edge > 0.05 else "medium",
                            "category_scores": {}
                        })
        return scored

    def _get_model_prob(self, event: Dict) -> Dict[Tuple[str, str], float]:
        """Get model probabilities for an event."""
        # Placeholder - in real implementation would use loaded model
        probs = {}
        for market_name, market_data in event["markets"].items():
            for outcome in market_data["outcomes"]:
                probs[(market_name, outcome)] = 0.5
        return probs

    def _get_sharp_prob(self, books: List[Dict]) -> Optional[float]:
        """Get sharp book probability from available books."""
        # Filter to sharp books
        sharp_books = [b for b in books if b["book"] in ["pinnacle", "lowvig", "betonline", "circa", "bookmaker"]]
        if len(sharp_books) < 2:
            return None
        
        # Use best two sharp books
        prices = sorted([b["price"] for b in sharp_books])
        if len(prices) >= 2:
            return om.devig_two_way(prices[0], prices[1])
        return None

    def _select_picks(self, scored: List[Dict]) -> List[BacktestPick]:
        """Filter and select final picks."""
        picks = []
        for s in scored:
            pick = BacktestPick(
                event_id=s["event_id"],
                sport=s["sport"],
                market=s["market"],
                outcome=s["outcome"],
                side=s["side"],
                price=s["price"],
                point=s["point"],
                stake=s["stake"],
                model_prob=s["model_prob"],
                implied_prob=s["implied_prob"],
                edge=s["edge"],
                ev_per_unit=s["ev_per_unit"],
                kelly_frac=s["kelly_frac"],
                units=s["units"],
                confidence=s["confidence"],
                category_scores=s.get("category_scores", {})
            )
            picks.append(pick)
        return picks

    def _simulate_day(self, picks: List[BacktestPick], date: date, bankroll: float) -> DailyResult:
        """Simulate results for a day."""
        wins = 0
        losses = 0
        pushes = 0
        units = 0.0
        
        for pick in picks:
            result = self._get_actual_result(pick.event_id, pick.market, pick.outcome)
            pick.actual_result = result  # Cache for later calibration
            
            if result == "win":
                wins += 1
                units += pick.units
            elif result == "loss":
                losses += 1
                units -= pick.units
            else:
                pushes += 1
        
        new_bankroll = bankroll * (1 + units / 100.0)
        
        return DailyResult(
            date=date,
            picks=picks,
            wins=wins,
            losses=losses,
            pushes=pushes,
            units=units,
            bankroll=new_bankroll,
        )

    def _get_actual_result(self, event_id: str, market: str, outcome: str) -> str:
        """Get actual result from database."""
        # Check picks table for graded result
        row = self.db.execute("""
            SELECT result FROM picks
            WHERE event_id = ? AND market = ? AND outcome = ?
            AND result IN ('win','loss','push')
            ORDER BY ts DESC LIMIT 1
        """, (event_id, market, outcome)).fetchone()
        
        if row:
            return row["result"]
        return "void"

    def _compute_metrics(self, daily_results: List[DailyResult], all_picks: List[BacktestPick], start_time: float) -> BacktestResult:
        """Compute final backtest metrics."""
        total_picks = len(all_picks)
        total_wins = sum(d.wins for d in daily_results)
        total_losses = sum(d.losses for d in daily_results)
        total_pushes = sum(d.pushes for d in daily_results)
        total_units = sum(d.units for d in daily_results)
        
        if total_wins + total_losses > 0:
            win_rate = total_wins / (total_wins + total_losses)
        else:
            win_rate = 0
        
        final_bankroll = daily_results[-1].bankroll if daily_results else self.config.initial_bankroll
        roi = (final_bankroll - self.config.initial_bankroll) / self.config.initial_bankroll
        
        # Max drawdown
        peak = self.config.initial_bankroll
        max_dd = 0.0
        for d in daily_results:
            if d.bankroll > peak:
                peak = d.bankroll
            dd = (peak - d.bankroll) / peak
            if dd > max_dd:
                max_dd = dd
        
        # Sharpe ratio
        daily_returns = [d.units / 100.0 for d in daily_results]
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252)
        else:
            sharpe = 0
        
        # CLV
        clv_pct = 0.0
        avg_clv = 0.0
        
        # Calibration metrics (Brier, Log Loss, ECE) - reuse cached actual_result
        brier = 0.0
        log_loss = 0.0
        ece = 0.0
        preds = []
        outcomes = []
        for pick in all_picks:
            actual = pick.actual_result  # Reuse cached result from _simulate_day
            if actual in ("win", "loss"):
                preds.append(pick.model_prob)
                outcomes.append(1 if actual == "win" else 0)
        if preds:
            cal = compute_calibration_metrics(preds, outcomes)
            brier = cal.get("brier", 0.0)
            log_loss = cal.get("log_loss", 0.0)
            ece = cal.get("ece", 0.0)
        
        # By sport/market
        by_sport = {}
        by_market = {}
        for pick in all_picks:
            sport = pick.sport
            if sport not in by_sport:
                by_sport[sport] = {"picks": 0, "wins": 0, "losses": 0, "units": 0}
            by_sport[sport]["picks"] += 1
            
            market = pick.market
            if market not in by_market:
                by_market[market] = {"picks": 0, "wins": 0, "losses": 0, "units": 0}
            by_market[market]["picks"] += 1
        
        return BacktestResult(
            model_version=self.model_version,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            total_picks=total_picks,
            total_wins=total_wins,
            total_losses=total_losses,
            total_pushes=total_pushes,
            total_units=total_units,
            roi=roi,
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            clv_pct=clv_pct,
            avg_clv=avg_clv,
            brier=brier,
            log_loss=log_loss,
            ece=ece,
            by_sport=by_sport,
            by_market=by_market,
            execution_time_sec=time.time() - start_time,
        )

    async def _save_results(self, result: BacktestResult):
        """Save backtest results to database."""
        run_id = f"{self.model_version}_{self.config.start_date}_{self.config.end_date}"
        win_rate = result.total_wins / max(1, result.total_wins + result.total_losses) if (result.total_wins + result.total_losses) > 0 else 0
        self.db.execute("""
            INSERT INTO backtest_results 
            (run_id, start_date, end_date, total_picks, wins, losses, pushes,
             win_rate, roi, sharpe, max_drawdown, calmar, brier, log_loss, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            str(self.config.start_date),
            str(self.config.end_date),
            result.total_picks,
            result.total_wins,
            result.total_losses,
            result.total_pushes,
            win_rate,
            result.roi,
            result.sharpe_ratio,
            result.max_drawdown,
            0.0,  # calmar - not computed
            result.brier,
            result.log_loss,
            datetime.utcnow().isoformat()
        ))
        self.db.commit()

    def _generate_report(self, result: BacktestResult) -> str:
        """Generate human-readable report."""
        lines = [
            f"BACKTEST REPORT: {result.model_version}",
            f"Period: {result.start_date} to {result.end_date}",
            f"",
            f"Total Picks: {result.total_picks}",
            f"Record: {result.total_wins}-{result.total_losses}-{result.total_pushes}",
            f"Units: {result.total_units:+.2f}",
            f"ROI: {result.roi:.2%}",
            f"Max Drawdown: {result.max_drawdown:.2%}",
            f"Sharpe: {result.sharpe_ratio:.2f}",
            f"CLV%: {result.clv_pct:.1%}",
            f"Avg CLV: {result.avg_clv:+.3f}",
            f"Brier: {result.brier:.4f}",
            f"Log Loss: {result.log_loss:.4f}",
            f"ECE: {result.ece:.4f}",
            f"",
        ]
        return "\n".join(lines)


# Convenience function
async def run_backtest(
    start_date: date,
    end_date: date,
    db,
    model_version: str = "production",
    initial_bankroll: float = 10000.0,
    min_edge: float = 0.02,
    min_ev_per_unit: float = 0.01,
    min_confidence: str = "medium",
    kelly_fraction: float = 0.25,
    max_units_per_pick: float = 2.0,
    max_daily_units: float = 20.0,
    replay_mode: str = "full",
) -> BacktestResult:
    """Run a backtest with given parameters."""
    config = BacktestConfig(
        start_date=start_date,
        end_date=end_date,
        db=db,
        model_version=model_version,
        initial_bankroll=initial_bankroll,
        min_edge=min_edge,
        min_ev_per_unit=min_ev_per_unit,
        min_confidence=min_confidence,
        kelly_fraction=kelly_fraction,
        max_units_per_pick=max_units_per_pick,
        max_daily_units=max_daily_units,
        replay_mode=replay_mode,
    )
    runner = BacktestRunner(config, db)
    return await runner.run()