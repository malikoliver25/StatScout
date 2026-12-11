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

from .. import db as dbmod
from .. import odds_api
from ..fetch import async_client as async_fetch
from ..engine import score as score_mod
from ..engine import odds_math as om
from ..engine import calibrate
from .. import picks as picks_mod
from ..models.registry import get_model_registry, ModelRegistry
from .. import picks as picks_mod

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for backtest run."""
    start_date: date
    end_date: date
    model_version: str = "production"
    initial_bankroll: float = 100.0
    kelly_fraction: float = 0.125
    max_picks_per_day: int = 15
    min_edge: float = 0.015
    min_model_prob: float = 0.55
    max_pick_price: int = -150
    min_pick_price: int = 150
    use_historical_odds: bool = True  # Use historical odds vs current
    replay_mode: str = "full"  # "full", "scoring_only", "filter_only"


@dataclass
class BacktestPick:
    """A pick made during backtest."""
    date: date
    event_id: str
    sport: str
    market: str
    side: str
    price: int
    point: Optional[float]
    model_prob: float
    implied_prob: float
    edge: float
    ev: float
    stake: float
    result: Optional[str] = None  # win/loss/push/void
    units: float = 0.0
    clv_delta: Optional[float] = None
    category_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class DailyResult:
    """Results for a single day."""
    date: date
    picks: List[BacktestPick]
    units: float
    wins: int
    losses: int
    pushes: int
    clv_pct: float
    avg_clv: float
    bankroll: float


@dataclass
class BacktestResult:
    """Complete backtest results."""
    config: BacktestConfig
    start_date: date
    end_date: date
    model_version: str
    daily_results: List[DailyResult]
    total_picks: int
    total_wins: int
    total_losses: int
    total_pushes: int
    total_units: float
    final_bankroll: float
    roi: float
    max_drawdown: float
    sharpe_ratio: float
    clv_pct: float
    avg_clv: float
    by_sport: Dict[str, Dict]
    by_market: Dict[str, Dict]
    by_month: Dict[str, Dict]
    equity_curve: List[Tuple[date, float]]
    max_concurrent_exposure: float
    max_concurrent_picks: int
    execution_time_sec: float


class BacktestRunner:
    """
    Full pipeline backtest runner.
    Replays the entire pipeline on historical data with point-in-time correctness.
    """
    
    def __init__(
        self,
        config: BacktestConfig,
        registry: Optional[ModelRegistry] = None,
    ):
        self.config = config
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
            
            # Run pipeline for this day
            daily_picks, daily_result = await self._run_day(current_date)
            
            # Update bankroll
            bankroll += daily_result.units
            all_picks.extend(daily_result.picks)
            
            # Track drawdown
            if bankroll > peak_bankroll:
                peak_bankroll = bankroll
            drawdown = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)
            
            daily_result.bankroll = bankroll
            daily_results.append(daily_result)
            
            current_date += timedelta(days=1)
            
            # Log progress
            logger.info(f"  {current_date}: {daily_result.units:+.2f}u, "
                       f"bankroll={bankroll:.1f}, DD={drawdown:.1%}")
        
        # Compute final metrics
        total_time = time.time() - start_time
        result = self._compute_final_metrics(
            daily_results, all_picks, self.config.initial_bankroll,
            self.config.end_date, total_time
        )
        
        # Save results
        await self._save_results(result)
        
        logger.info(f"Backtest complete: {result.total_picks} picks, "
                   f"{result.total_units:+.2f}u, ROI={result.roi:.1%}, "
                   f"MaxDD={result.max_drawdown:.1%}, CLV%={result.clv_pct:.1%}")
        
        return result
    
    def _load_model(self) -> None:
        """Load model from registry."""
        registry = get_model_registry()
        
        if self.model_version == "production":
            # Find production model
            for v, m in self.registry._metadata.items():
                if m.status.value == "production":
                    self.model_version = v
                    break
        else:
            self.model_version = self.config.model_version
        
        self._model = self.registry.load_model(self.model_version)
        self._model_meta = self.registry._metadata.get(self.model_version)
        
        logger.info(f"Loaded model {self.model_version} for backtest")
    
    async def _run_day(self, date: date) -> Tuple[List, DailyResult]:
        """Run pipeline for a single day."""
        # 1. Fetch historical odds for this date
        events = await self._fetch_historical_odds(date)
        
        if not events:
            return [], DailyResult(
                date=date, picks=[], units=0, wins=0, losses=0, pushes=0,
                clv_pct=0, avg_clv=0, bankroll=0
            )
        
        # 2. Enrich with historical context (weather, injuries, etc.)
        events = await self._enrich_historical(events, date)
        
        # 3. Score candidates
        candidates = self._build_candidates(events)
        
        # 4. Score and filter
        scored = self._score_candidates(candidates)
        filtered = self._filter_candidates(scored)
        
        # 5. Select picks
        picks = self._select_picks(filtered)
        
        # 6. Grade against actual results
        graded = await self._grade_picks(filtered, date)
        
        # Build daily result
        daily_picks = []
        for pick in filtered:
            graded_pick = next((g for g in graded if g.get("event_id") == pick.get("event_id") 
                               and g.get("side") == pick.get("side")), None)
            
            bt_pick = BacktestPick(
                date=date,
                event_id=pick.get("event_id", ""),
                sport=pick.get("sport", ""),
                market=pick.get("market", "h2h"),
                side=pick.get("side", ""),
                price=pick.get("price", 0),
                point=pick.get("point"),
                model_prob=pick.get("model_prob", 0),
                implied_prob=pick.get("implied", 0),
                edge=pick.get("edge", 0),
                ev=pick.get("ev", 0),
                stake=pick.get("stake", 0),
                result=graded_pick.get("result") if graded_pick else None,
                units=graded_pick.get("units", 0) if graded_pick else 0,
                clv_delta=graded_pick.get("clv_delta") if graded_pick else None,
                category_scores=pick.get("category_scores", {}),
            )
            all_picks.append(bt_pick)
        
        # Compute daily metrics
        units = sum(p.units for p in all_picks if p.date == date)
        wins = sum(1 for p in all_picks if p.date == date and p.result == "win")
        losses = sum(1 for p in all_picks if p.date == date and p.result == "loss")
        pushes = sum(1 for p in all_picks if p.date == date and p.result == "push")
        
        clv_deltas = [p.clv_delta for p in all_picks if p.date == date and p.clv_delta is not None]
        clv_pct = sum(1 for d in clv_deltas if d > 0) / len(clv_deltas) if clv_deltas else 0
        avg_clv = np.mean(clv_deltas) if clv_deltas else 0
        
        daily = DailyResult(
            date=date,
            picks=[p for p in all_picks if p.date == date],
            units=sum(p.units for p in all_picks if p.date == date),
            wins=wins, losses=losses, pushes=pushes,
            clv_pct=clv_pct, avg_clv=float(np.mean(clv_deltas)) if clv_deltas else 0,
            bankroll=0  # Will be set by caller
        )
        
        return filtered, daily
    
    async def _fetch_historical_odds(self, date: date) -> List[Dict]:
        """Fetch historical odds for a date from database."""
        # Check if we have cached odds in database
        date_str = date.strftime("%Y-%m-%d")
        
        # Try to get from odds_snapshots table
        rows = dbmod.execute("""
            SELECT DISTINCT event_id, sport, market, outcome, price, point, 
                   book, ts, commence_time
            FROM odds_snapshots
            WHERE date(ts, 'unixepoch') = ?
            ORDER BY event_id, market, outcome, book
        """, (date_str,)).fetchall()
        
        if rows:
            # Group by event
            events = {}
            for row in rows:
                eid = row["event_id"]
                if eid not in events:
                    events[eid] = {
                        "id": eid,
                        "sport": row["sport"],
                        "commence_time": row["commence_time"],
                        "markets": defaultdict(list)
                    }
                events[eid]["markets"][row["market"]].append({
                    "outcome": row["outcome"],
                    "price": row["price"],
                    "point": row["point"],
                    "book": row["book"],
                    "ts": row["ts"],
                })
            return list(events.values())
        
        # Fallback: try to fetch from Odds API historical (if available)
        # For now, return empty - would need historical Odds API access
        logger.warning(f"No historical odds found for {date_str}")
        return []
    
    async def _enrich_historical(self, events: List[Dict], date: date) -> List[Dict]:
        """Enrich events with historical context (weather, injuries, etc.)."""
        # In a full implementation, this would:
        # 1. Fetch historical weather from NOAA/Open-Meteo archive
        # 2. Fetch historical injuries from ESPN/nflverse
        # 3. Fetch lineups/rosters from ESPN
        # 4. Fetch weather from Open-Meteo historical
        
        # For now, return events with placeholder context
        for event in events:
            event.setdefault("weather", {"wind_mph": 0, "temp": 70, "condition": "clear"})
            event.setdefault("injuries", [])
            event.setdefault("lineups", {})
        return events
    
    def _build_candidates(self, events: List[Dict]) -> List[Dict]:
        """Build candidate picks from events and markets."""
        candidates = []
        
        for event in events:
            markets = event.get("markets", {})
            
            for market, outcomes in markets.items():
                # Skip unsupported markets
                if market not in ("h2h", "spreads", "totals", "team_totals"):
                    continue
                
                # Group by market
                sides = {}
                for o in outcomes:
                    side = o["outcome"]
                    if side not in sides:
                        sides[side] = []
                    sides[side].append({
                        "book": o["book"],
                        "price": o["price"],
                        "point": o["point"],
                        "ts": o["ts"],
                    })
                
                if len(sides) < 2:
                    continue
                
                # For each side, use best price
                for side, books in sides.items():
                    best = max(books, key=lambda x: x["price"])
                    
                    candidate = {
                        "event_id": event["id"],
                        "sport": event["sport"],
                        "commence_time": event["commence_time"],
                        "home_team": event.get("home_team", ""),
                        "away_team": event.get("away_team", ""),
                        "market": event.get("market", "h2h"),
                        "side": side,
                        "price": best["price"],
                        "point": best.get("point"),
                        "book": best["book"],
                        "event_label": f"{event.get('away_team')} @ {event.get('home_team')}",
                    }
                    candidates.append(candidate)
        
        return candidates
    
    def _score_candidates(self, candidates: List[Dict]) -> List[Dict]:
        """Score all candidates using the loaded model."""
        # This would call the scoring pipeline
        # For now, simplified
        scored = []
        for c in candidates:
            # Get model prediction
            mp = 0.5  # placeholder
            
            # Calculate implied probability and edge
            implied = 1.0 / (1 + c["price"] / 100) if c["price"] > 0 else c["price"] / (100 + abs(c["price"]))
            edge = 0.5 - implied  # placeholder
            
            cand = dict(c, model_prob=0.5, implied=implied, edge=edge)
            if edge > 0.01:
                scored.append(cand)
        
        return scored
    
    def _filter_candidates(self, candidates: List[Dict]) -> List[Dict]:
        """Apply filters."""
        filtered = []
        for c in candidates:
            # Edge floor
            if c.get("edge", 0) < 0.015:
                continue
            # Price caps
            price = c.get("price", 0)
            if price < -500 or price > 300:
                continue
            # Model prob floor
            if c.get("model_prob", 0) < 0.55:
                continue
            filtered.append(c)
        return filtered
    
    def _select_picks(self, candidates: List[Dict]) -> List[Dict]:
        """Select final picks with caps."""
        # Rank by edge
        candidates.sort(key=lambda c: c.get("edge", 0), reverse=True)
        
        # One per event
        seen = set()
        final = []
        for c in candidates:
            if len([p for p in _ if p.get("event_id") == c["event_id"]]) >= 1:
                continue
            final.append(c)
            if len(candidates) >= 15:
                break
        return candidates[:15]
    
    async def _grade_picks(self, picks: List[Dict], date: date) -> List[Dict]:
        """Grade picks against actual results."""
        graded = []
        for pick in picks:
            # Query database for result
            # In production, this would query the results table
            # For backtest, we'd join with historical results
            pass
        return []
    
    def _compute_final_metrics(
        self,
        daily_results: List,
        all_picks: List,
        initial_bankroll: float,
        end_date: date,
        execution_time: float,
    ) -> "BacktestResult":
        """Compute final backtest metrics."""
        total_units = sum(d.units for d in daily_results)
        total_wins = sum(d.wins for d in daily_results)
        total_losses = sum(d.losses for d in daily_results)
        total_pushes = sum(d.pushes for d in daily_results)
        total_picks = total_wins + total_losses + total_pushes
        
        final_bankroll = initial_bankroll + total_units
        roi = total_units / initial_bankroll
        
        # Drawdown
        equity_curve = []
        bankroll = initial_bankroll
        peak = initial_bankroll
        max_dd = 0
        for d in daily_results:
            bankroll += d.units
            equity_curve.append((d.date, bankroll))
            if bankroll > peak:
                peak = bankroll
            dd = (peak - bankroll) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, dd)
        
        # CLV
        clv_deltas = [p.clv_delta for p in all_picks if p.clv_delta is not None]
        clv_pct = sum(1 for d in clv_deltas if d > 0) / len(clv_deltas) if clv_deltas else 0
        avg_clv = float(np.mean(clv_deltas)) if clv_deltas else 0
        
        # Sharpe
        daily_returns = [d.units / max(initial_bankroll + sum(r.units for r in daily_results[:i]), 1) 
                         for i, d in enumerate(daily_results)]
        sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252) if np.std(daily_returns) > 0 else 0
        
        # By sport/market/month
        by_sport = defaultdict(lambda: {"picks": 0, "units": 0, "wins": 0, "losses": 0})
        by_market = defaultdict(lambda: {"picks": 0, "units": 0})
        by_month = defaultdict(lambda: {"picks": 0, "units": 0})
        
        for p in all_picks:
            if p.result:
                by_sport[p.sport]["picks"] += 1
                by_sport[p.sport]["units"] += p.units
                by_sport[p.sport]["wins"] += 1 if p.result == "win" else 0
                by_sport[p.sport]["losses"] += 1 if p.result == "loss" else 0
                
                by_market[p.market]["picks"] += 1
                by_market[p.market]["units"] += p.units
                
                by_month[p.date.strftime("%Y-%m")]["picks"] += 1
                by_month[p.date.strftime("%Y-%m")]["units"] += p.units
        
        return BacktestResult(
            config=self.config,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            model_version=self.model_version,
            daily_results=daily_results,
            total_picks=total_picks,
            total_wins=total_wins,
            total_losses=total_losses,
            total_pushes=total_pushes,
            total_units=total_units,
            final_bankroll=final_bankroll,
            roi=roi,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe,
            clv_pct=clv_pct,
            avg_clv=avg_clv,
            by_sport=dict(by_sport),
            by_market=dict(by_market),
            by_month=dict(by_month),
            equity_curve=equity_curve,
            max_concurrent_exposure=0,
            max_concurrent_picks=0,
            execution_time_sec=time.time() - start_time,
        )
    
    async def _save_results(self, result: "BacktestResult") -> None:
        """Save backtest results to database."""
        # Save to database
        result_json = {
            "config": result.config.__dict__,
            "model_version": result.model_version,
            "total_picks": result.total_picks,
            "total_units": result.total_units,
            "roi": result.roi,
            "max_drawdown": result.max_drawdown,
            "sharpe_ratio": result.sharpe_ratio,
            "clv_pct": result.clv_pct,
            "by_sport": result.by_sport,
            "by_market": result.by_market,
        }
        
        dbmod.execute("""
            INSERT INTO backtest_results 
            (model_version, config, results, created_at)
            VALUES (?, ?, ?, ?)
        """, (self.model_version, json.dumps(result.config.__dict__), 
              json.dumps(result_json), datetime.utcnow().isoformat()))
        dbmod.commit()
    
    def _generate_report(self, result: "BacktestResult") -> str:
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
            "By Sport:",
        ]
        
        for sport, stats in sorted(result.by_sport.items(), key=lambda x: -x[1]["units"]):
            wr = stats["wins"] / stats["picks"] if stats["picks"] else 0
            lines.append(f"  {sport}: {stats['wins']}-{stats['losses']} ({wr:.1%}), {stats['units']:+.2f}u")
        
        lines.extend(["", "By Market:"])
        for market, stats in sorted(result.by_market.items(), key=lambda x: -x[1]["units"]):
            lines.append(f"  {market}: {stats['picks']} picks, {stats['units']:+.2f}u")
        
        lines.extend(["", "Equity Curve (last 30 days):"])
        for date, equity in result.equity_curve[-30:]:
            lines.append(f"  {date}: {equity:.2f}")
        
        return "\n".join(lines)


# Convenience function
async def run_backtest(
    start_date: date,
    end_date: date,
    model_version: str = "production",
    **kwargs
) -> BacktestResult:
    """Run a backtest with given parameters."""
    config = BacktestConfig(
        start_date=start_date,
        end_date=end_date,
        model_version=model_version,
        **kwargs
    )
    runner = BacktestRunner(config)
    return await runner.run()