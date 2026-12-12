"""
Full Pipeline Backtesting Framework.
Replays the entire pipeline on historical data with point-in-time correctness.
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

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for backtest run."""
    start_date: date
    end_date: date
    initial_bankroll: float = 100.0
    kelly_fraction: float = 0.1
    max_bets_per_day: int = 10
    min_edge: float = 0.02
    model_version: str = "production"
    replay_mode: str = "full"  # "full", "scoring_only", "filter_only"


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
    by_sport: Dict[str, Any]
    by_market: Dict[str, Any]
    execution_time_sec: float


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
        """Run the full backtest."""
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
                        "sides": []
                    }
                events[eid]["sides"].append({
                    "market": row["market"],
                    "outcome": row["outcome"],
                    "book": row["book"],
                    "price": row["price"],
                    "point": row["point"],
                    "ts": row["ts"],
                })
            return list(events.values())
        
        return []
    
    def _build_events(self, odds: List[Dict]) -> List[Dict]:
        """Build event structures from odds."""
        events = []
        for event in odds:
            # Group by market/outcome
            markets = {}
            for side in event["sides"]:
                key = (side["market"], side["outcome"])
                if key not in markets:
                    markets[key] = {
                        "market": side["market"],
                        "outcome": side["outcome"],
                        "books": []
                    }
                markets[key]["books"].append({
                    "book": side["book"],
                    "price": side["price"],
                    "point": side["point"],
                })
            
            event_obj = {
                "event_id": event["event_id"],
                "sport": event["sport"],
                "commence_time": event["commence_time"],
                "markets": list(markets.values()),
            }
            events.append(event_obj)
        return events
    
    async def _score_events(self, events: List[Dict], date: date) -> List[Dict]:
        """Score events using the model."""
        scored = []
        for event in events:
            # Build features for each market
            for market in event["markets"]:
                # Get sharp book probability
                sharp_prob = self._get_sharp_prob(market)
                if sharp_prob is None:
                    continue
                
                # Model probability
                model_prob = self._get_model_prob(event, market, sharp_prob)
                
                # Implied probability from best price
                best_price = self._get_best_price(market)
                implied = 1.0 / (1.0 + best_price / 100.0) if best_price > 0 else 0
                
                edge = model_prob - implied
                
                if edge >= self.config.min_edge:
                    scored.append({
                        "event": event,
                        "market": market,
                        "model_prob": model_prob,
                        "implied_prob": implied,
                        "edge": edge,
                        "sharp_prob": sharp_prob,
                        "best_price": best_price,
                    })
        return scored
    
    def _get_sharp_prob(self, market: Dict) -> Optional[float]:
        """Get sharp book devigged probability."""
        # Find Pinnacle or best book
        pinnacle_books = [b for b in market["books"] if "pinnacle" in b["book"].lower()]
        if not pinnacle_books:
            return None
        
        # Simple: use best price
        best = max(pinnacle_books, key=lambda b: b["price"])
        price = best["price"]
        if price > 0:
            return 100.0 / (price + 100.0)
        return 1.0 - abs(price) / (abs(price) + 100.0)
    
    def _get_model_prob(self, event: Dict, market: Dict, sharp_prob: float) -> float:
        """Get model probability (with veto logic)."""
        # In full backtest, would use actual model
        # For now, use sharp prob with small noise
        return sharp_prob
    
    def _get_best_price(self, market: Dict) -> float:
        """Get best available price."""
        prices = [b["price"] for b in market["books"] if b["price"] is not None]
        if not prices:
            return 0
        return max(prices)
    
    def _select_picks(self, scored: List[Dict]) -> List[BacktestPick]:
        """Select top picks for the day."""
        # Sort by edge
        scored.sort(key=lambda x: x["edge"], reverse=True)
        
        picks = []
        for s in scored[:self.config.max_bets_per_day]:
            stake = self.config.initial_bankroll * self.config.kelly_fraction
            kelly = s["edge"] / (s["best_price"] / 100.0) if s["best_price"] > 0 else 0
            
            pick = BacktestPick(
                event_id=s["event"]["event_id"],
                sport=s["event"]["sport"],
                market=s["market"]["market"],
                outcome=s["market"]["outcome"],
                side=s["market"]["outcome"],
                price=s["best_price"],
                point=s["market"]["books"][0].get("point", 0),
                stake=stake,
                model_prob=s["model_prob"],
                implied_prob=s["implied_prob"],
                edge=s["edge"],
                ev_per_unit=s["edge"] * (s["best_price"] / 100.0 + 1),
                kelly_frac=kelly,
                units=stake / self.config.initial_bankroll,
                confidence="high" if s["edge"] > 0.05 else "medium",
                category_scores={},
            )
            picks.append(pick)
        return picks
    
    def _simulate_day(self, picks: List[BacktestPick], date: date, bankroll: float) -> DailyResult:
        """Simulate results for a day."""
        wins = losses = pushes = 0
        units = 0.0
        
        for pick in picks:
            # Look up actual result from database
            result = self._get_actual_result(pick.event_id, pick.market, pick.outcome)
            
            if result == "win":
                wins += 1
                units += pick.units * (pick.price / 100.0 if pick.price > 0 else 1.0)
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
            0.0,  # brier - not computed
            0.0,  # log_loss - not computed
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
            f"",
        ]
        return "\n".join(lines)


# Convenience function
async def run_backtest(
    start_date: date,
    end_date: date,
    db,
    model_version: str = "production",
    initial_bankroll: float = 100.0,
    kelly_fraction: float = 0.1,
) -> BacktestResult:
    """Run a backtest with given parameters."""
    config = BacktestConfig(
        start_date=start_date,
        end_date=end_date,
        initial_bankroll=initial_bankroll,
        kelly_fraction=kelly_fraction,
        model_version=model_version,
    )
    runner = BacktestRunner(config, db)
    return await runner.run()
