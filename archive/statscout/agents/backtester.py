"""
Backtester Agent - Historical simulation with walk-forward validation.
Validates gates before real money.
"""
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, GateConfig, Market, MarketType, BetType
from ..domain.services import calculate_kelly, evaluate_pick, filter_picks_by_gates, calculate_edge
from ..notify import send_agent_alert, send_backtest_alert
from .. import db as dbmod


class BacktestMode(str, Enum):
    """Backtest modes."""
    WALK_FORWARD = "walk_forward"      # Rolling window, retrain periodically
    EXPANDING_WINDOW = "expanding"     # Expanding training window
    FIXED_WINDOW = "fixed"             # Fixed training window
    MONTE_CARLO = "monte_carlo"        # Monte Carlo simulation


@dataclass
class BacktestConfig:
    """Configuration for backtest."""
    mode: BacktestMode = BacktestMode.WALK_FORWARD
    
    # Training/validation windows
    train_window_days: int = 90       # Days of training data
    test_window_days: int = 30        # Days of test data
    step_days: int = 7                # Step forward for walk-forward
    min_train_samples: int = 50       # Minimum samples to train
    
    # Gate parameters to test
    gate_param_grid: Dict[str, List[float]] = field(default_factory=lambda: {
        "min_edge": [0.02, 0.03, 0.05, 0.08, 0.10],
        "min_model_prob": [0.52, 0.55, 0.58, 0.60, 0.62],
        "max_edge": [0.15, 0.20, 0.25, 0.30],
        "max_cv": [0.35, 0.45, 0.55, 0.65],
    })
    
    # Simulation
    initial_bankroll: float = 100.0
    kelly_fraction: float = 0.25
    max_kelly: float = 0.5
    commission_per_bet: float = 0.0  # Transaction cost
    
    # Validation criteria
    min_sharpe_ratio: float = 1.0
    min_win_rate: float = 0.52
    min_total_return: float = 0.05  # 5% over test period
    max_drawdown_pct: float = 0.25
    min_trades: int = 20
    
    # Regime detection
    detect_regimes: bool = True
    regime_lookback_days: int = 60


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    config_name: str
    gate_params: Dict[str, float]
    
    # Performance metrics
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    
    # Trade stats
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    push_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    
    # Risk metrics
    var_95: float = 0.0  # Value at Risk 95%
    cvar_95: float = 0.0  # Conditional VaR
    skewness: float = 0.0
    kurtosis: float = 0.0
    
    # Gate-specific
    avg_edge: float = 0.0
    avg_model_prob: float = 0.0
    avg_units: float = 0.0
    
    # CLV metrics
    avg_clv: float = 0.0
    clv_beat_rate: float = 0.0
    
    # Per-market breakdown
    by_market: Dict[str, Dict] = field(default_factory=dict)
    by_sport: Dict[str, Dict] = field(default_factory=dict)
    by_month: Dict[str, Dict] = field(default_factory=dict)
    
    # Walk-forward periods
    periods: List[Dict] = field(default_factory=list)
    
    # Validation
    passed: bool = False
    failure_reasons: List[str] = field(default_factory=list)
    
    # Metadata
    start_date: date = None
    end_date: date = None
    total_days: int = 0
    run_time_seconds: float = 0.0


@dataclass
class WalkForwardPeriod:
    """Single walk-forward period result."""
    period: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    best_params: Dict[str, float]
    test_result: BacktestResult
    parameter_stability: float = 0.0  # How stable params are across periods


class BacktesterAgent(BaseAgent):
    """
    Backtester Agent - Walk-forward validation of gates.
    
    Responsibilities:
    - Run walk-forward backtests on historical data
    - Optimize gate parameters
    - Validate gates before deployment
    - Detect regime changes
    - Generate backtest reports
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.bt_config = BacktestConfig(**config.config.get("backtester", {}))
        self._db = None
        self._results_cache: Dict[str, BacktestResult] = {}
    
    async def _on_start(self) -> None:
        """Initialize backtester."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("backtest.requested", self._on_backtest_requested)
            self.event_bus.subscribe("gates.optimization_requested", self._on_optimization_requested)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Backtester started - ready for walk-forward validation",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        """Save any pending results."""
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Backtester stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic check for scheduled backtests."""
        # Check for scheduled backtests (e.g., weekly)
        pass
    
    async def _on_backtest_requested(self, event: Event) -> None:
        """Handle backtest request."""
        request = event.data
        sport = request.get("sport")
        market = request.get("market")
        start_date = request.get("start_date")
        end_date = request.get("end_date")
        config_override = request.get("config", {})
        
        result = await self.run_backtest(
            sport=sport,
            market=market,
            start_date=start_date,
            end_date=end_date,
            config_override=config_override
        )
        
        # Publish result
        await self.event_bus.publish("backtest.completed", {
            "request_id": event.correlation_id,
            "result": self._result_to_dict(result),
        })
    
    async def _on_optimization_requested(self, event: Event) -> None:
        """Handle gate optimization request."""
        request = event.data
        sport = request.get("sport")
        market = request.get("market")
        param_grid = request.get("param_grid")
        
        result = await self.optimize_gates(
            sport=sport,
            market=market,
            param_grid=param_grid
        )
        
        await self.event_bus.publish("gates.optimization_completed", {
            "request_id": event.correlation_id,
            "result": result,
        })
    
    # ============================================================
    # Core Backtest Logic
    # ============================================================
    
    async def run_backtest(
        self,
        sport: str,
        market: str,
        start_date: str = None,
        end_date: str = None,
        config_override: Dict = None
    ) -> BacktestResult:
        """Run a backtest for a sport/market combination."""
        start_time = datetime.utcnow()
        
        # Parse dates
        if start_date is None:
            start_date = (date.today() - timedelta(days=365)).isoformat()
        if end_date is None:
            end_date = date.today().isoformat()
        
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        
        # Merge config
        config = self.bt_config
        if config_override:
            for k, v in config_override.items():
                if hasattr(config, k):
                    setattr(config, k, v)
        
        # Load historical picks/results
        picks = await self._load_historical_picks(sport, market, start, end)
        
        if len(picks) < config.min_train_samples:
            return BacktestResult(
                config_name=f"{sport}:{market}",
                gate_params={},
                passed=False,
                failure_reasons=[f"Insufficient data: {len(picks)} picks < {config.min_train_samples}"],
                start_date=start,
                end_date=end,
            )
        
        # Run based on mode
        if config.mode == BacktestMode.WALK_FORWARD:
            result = await self._run_walk_forward(picks, config, start, end, sport, market)
        elif config.mode == BacktestMode.EXPANDING_WINDOW:
            result = await self._run_expanding_window(picks, config, start, end, sport, market)
        elif config.mode == BacktestMode.FIXED_WINDOW:
            result = await self._run_fixed_window(picks, config, start, end, sport, market)
        else:
            result = await self._run_monte_carlo(picks, config, start, end, sport, market)
        
        result.run_time_seconds = (datetime.utcnow() - start_time).total_seconds()
        
        # Validate
        result = self._validate_result(result, config)
        
        # Cache and alert
        self._results_cache[f"{sport}:{market}"] = result
        await send_backtest_alert(
            strategy=f"{sport}:{market}",
            metric="total_return",
            value=result.total_return,
            threshold=config.min_total_return,
            passed=result.passed
        )
        
        return result
    
    async def _run_walk_forward(
        self,
        picks: List[Pick],
        config: BacktestConfig,
        start: date,
        end: date,
        sport: str,
        market: str
    ) -> BacktestResult:
        """Run walk-forward backtest."""
        # Sort picks by date
        picks.sort(key=lambda p: p.metadata.get("game_date", ""))
        
        # Determine periods
        periods = self._generate_walk_forward_periods(start, end, config)
        
        period_results = []
        all_test_picks = []
        
        for i, (train_start, train_end, test_start, test_end) in enumerate(periods):
            # Filter picks for this period
            train_picks = [p for p in picks if self._pick_date(p) >= train_start and self._pick_date(p) <= train_end]
            test_picks = [p for p in picks if self._pick_date(p) >= test_start and self._pick_date(p) <= test_end]
            
            if len(train_picks) < config.min_train_samples or len(test_picks) < 10:
                continue
            
            # Optimize gates on training data
            best_params = await self._optimize_params_on_train(train_picks, config)
            
            # Test on out-of-sample data
            test_result = await self._simulate_period(test_picks, best_params, config)
            test_result.start_date = test_start
            test_result.end_date = test_end
            
            # Create period result
            period_result = WalkForwardPeriod(
                period=i + 1,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                best_params=best_params,
                test_result=test_result,
            )
            
            period_results.append(period_result)
            all_test_picks.extend(test_picks)
        
        # Aggregate results
        if not period_results:
            return BacktestResult(
                config_name=f"walk_forward",
                gate_params={},
                passed=False,
                failure_reasons=["No valid walk-forward periods"],
            )
        
        # Aggregate all test picks
        final_result = await self._simulate_period(all_test_picks, period_results[-1].best_params, config)
        final_result.periods = [self._period_to_dict(pr) for pr in period_results]
        final_result.gate_params = period_results[-1].best_params
        
        # Parameter stability
        final_result.metadata = {
            "parameter_stability": self._calculate_parameter_stability(period_results),
            "num_periods": len(period_results),
        }
        
        return final_result
    
    def _generate_walk_forward_periods(
        self,
        start: date,
        end: date,
        config: BacktestConfig
    ) -> List[Tuple[date, date, date, date]]:
        """Generate walk-forward periods."""
        periods = []
        current = start
        
        while current + timedelta(days=config.train_window_days + config.test_window_days) <= end:
            train_start = current
            train_end = current + timedelta(days=config.train_window_days)
            test_start = train_end + timedelta(days=1)
            test_end = min(test_start + timedelta(days=config.test_window_days), end)
            
            periods.append((train_start, train_end, test_start, test_end))
            current += timedelta(days=config.step_days)
        
        return periods
    
    async def _optimize_params_on_train(
        self,
        train_picks: List[Pick],
        config: BacktestConfig
    ) -> Dict[str, float]:
        """Optimize gate parameters on training data."""
        best_score = -float('inf')
        best_params = {}
        
        # Grid search (could be replaced with Bayesian optimization)
        param_names = list(config.gate_param_grid.keys())
        param_values = list(config.gate_param_grid.values())
        
        from itertools import product
        for combo in product(*param_values):
            params = dict(zip(param_names, combo))
            
            # Create gate config
            gate = GateConfig(
                market="",
                min_edge=params.get("min_edge", 0.03),
                min_model_prob=params.get("min_model_prob", 0.55),
                max_edge=params.get("max_edge", 0.15),
                max_cv=params.get("max_cv", 0.45),
            )
            
            # Filter picks
            filtered = filter_picks_by_gates(train_picks, {"": gate})
            
            if len(filtered) < 10:
                continue
            
            # Simulate
            result = await self._simulate_picks(filtered, config)
            
            # Score: Sharpe ratio * sqrt(trades) for stability
            score = result.sharpe_ratio * math.sqrt(len(filtered))
            
            if score > best_score:
                best_score = score
                best_params = params
        
        return best_params if best_params else {
            "min_edge": 0.03,
            "min_model_prob": 0.55,
            "max_edge": 0.15,
            "max_cv": 0.45,
        }
    
    async def _simulate_period(
        self,
        picks: List[Pick],
        params: Dict[str, float],
        config: BacktestConfig
    ) -> BacktestResult:
        """Simulate a period with given parameters."""
        gate = GateConfig(
            market="",
            min_edge=params.get("min_edge", 0.03),
            min_model_prob=params.get("min_model_prob", 0.55),
            max_edge=params.get("max_edge", 0.15),
            max_cv=params.get("max_cv", 0.45),
        )
        
        filtered = filter_picks_by_gates(picks, {"": gate})
        return await self._simulate_picks(filtered, config)
    
    async def _simulate_picks(
        self,
        picks: List[Pick],
        config: BacktestConfig
    ) -> BacktestResult:
        """Simulate betting on filtered picks."""
        if not picks:
            return BacktestResult(
                config_name="simulation",
                gate_params={},
                passed=False,
                failure_reasons=["No picks after filtering"],
            )
        
        bankroll = config.initial_bankroll
        peak = bankroll
        returns = []
        trades = []
        
        for pick in picks:
            # Kelly sizing
            kelly_units = calculate_kelly(
                pick.edge,
                pick.price,
                kelly_fraction=config.kelly_fraction,
                max_kelly=config.max_kelly
            )
            
            units = min(kelly_units, bankroll * 0.03)  # Cap at 3% of bankroll
            
            if units <= 0:
                continue
            
            # Simulate result (in real backtest, use actual result from pick.metadata)
            result = pick.metadata.get("result", "loss")  # "win", "loss", "push"
            price = pick.price
            
            if price > 0:
                decimal_odds = 1 + price / 100
            else:
                decimal_odds = 1 + 100 / abs(price)
            
            if result == "win":
                pnl = units * (decimal_odds - 1)
            elif result == "loss":
                pnl = -units
            else:  # push
                pnl = 0
            
            # Commission
            pnl -= abs(units) * config.commission_per_bet
            
            bankroll += pnl
            returns.append(pnl / max(config.initial_bankroll, 1))
            # Include CLV from pick metadata
            clv_delta = pick.metadata.get("clv_delta")
            trades.append({
                "units": units,
                "pnl": pnl,
                "result": result,
                "bankroll": bankroll,
                "clv_delta": clv_delta,
            })
            
            if bankroll > peak:
                peak = bankroll
            drawdown = (peak - bankroll) / peak if peak > 0 else 0
        
        if not returns:
            return BacktestResult(
                config_name="simulation",
                gate_params={},
                passed=False,
                failure_reasons=["No trades executed"],
            )
        
        # Calculate metrics
        return self._calculate_metrics(returns, trades, config.initial_bankroll, peak)
    
    def _calculate_metrics(
        self,
        returns: List[float],
        trades: List[Dict],
        initial_bankroll: float,
        peak_bankroll: float
    ) -> BacktestResult:
        """Calculate backtest metrics."""
        if not returns:
            return BacktestResult(config_name="", gate_params={}, passed=False, failure_reasons=["No returns"])
        
        import numpy as np
        
        returns_arr = np.array(returns)
        final_bankroll = initial_bankroll * (1 + np.sum(returns_arr))
        total_return = (final_bankroll - initial_bankroll) / initial_bankroll
        
        # Annualized return (assuming daily returns)
        n_days = len(returns)
        annualized = (1 + total_return) ** (252 / max(n_days, 1)) - 1
        
        # Sharpe ratio
        mean_return = np.mean(returns_arr)
        std_return = np.std(returns_arr, ddof=1)
        sharpe = mean_return / std_return * math.sqrt(252) if std_return > 0 else 0
        
        # Sortino (downside deviation)
        downside_returns = returns_arr[returns_arr < 0]
        downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else 0
        sortino = mean_return / downside_std * math.sqrt(252) if downside_std > 0 else 0
        
        # Max drawdown
        cumulative = np.cumsum(returns_arr)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0
        
        # Trade stats
        wins = sum(1 for t in trades if t["result"] == "win")
        losses = sum(1 for t in trades if t["result"] == "loss")
        pushes = sum(1 for t in trades if t["result"] == "push")
        total_trades = len(trades)
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        win_amounts = [t["pnl"] for t in trades if t["result"] == "win"]
        loss_amounts = [t["pnl"] for t in trades if t["result"] == "loss"]
        avg_win = np.mean(win_amounts) if win_amounts else 0
        avg_loss = np.mean(loss_amounts) if loss_amounts else 0
        profit_factor = abs(np.sum(win_amounts) / np.sum(loss_amounts)) if loss_amounts and np.sum(loss_amounts) != 0 else 0
        
        # CLV stats
        clv_deltas = [t.get("clv_delta", 0) for t in trades if t.get("clv_delta") is not None]
        avg_clv = np.mean(clv_deltas) if clv_deltas else 0
        clv_beat_rate = sum(1 for c in clv_deltas if c > 0) / len(clv_deltas) if clv_deltas else 0
        
        # VaR / CVaR
        var_95 = np.percentile(returns_arr, 5) if len(returns_arr) > 0 else 0
        cvar_95 = np.mean(returns_arr[returns_arr <= var_95]) if len(returns_arr) > 0 else 0
        
        # Skewness / Kurtosis
        from scipy import stats
        skewness = stats.skew(returns_arr) if len(returns_arr) > 2 else 0
        kurtosis = stats.kurtosis(returns_arr) if len(returns_arr) > 3 else 0
        
        return BacktestResult(
            config_name="simulation",
            gate_params={},
            total_return=total_return,
            annualized_return=annualized,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            total_trades=total_trades,
            winning_trades=wins,
            losing_trades=losses,
            push_trades=pushes,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            var_95=var_95,
            cvar_95=cvar_95,
            skewness=skewness,
            kurtosis=kurtosis,
            avg_clv=avg_clv,
            clv_beat_rate=clv_beat_rate,
        )
    
    def _validate_result(self, result: BacktestResult, config: BacktestConfig) -> BacktestResult:
        """Validate backtest result against criteria."""
        failures = []
        
        if result.sharpe_ratio < config.min_sharpe_ratio:
            failures.append(f"Sharpe {result.sharpe_ratio:.2f} < {config.min_sharpe_ratio}")
        
        if result.win_rate < config.min_win_rate:
            failures.append(f"Win rate {result.win_rate:.2%} < {config.min_win_rate:.2%}")
        
        if result.total_return < config.min_total_return:
            failures.append(f"Return {result.total_return:.2%} < {config.min_total_return:.2%}")
        
        if result.max_drawdown > config.max_drawdown_pct:
            failures.append(f"Max DD {result.max_drawdown:.2%} > {config.max_drawdown_pct:.2%}")
        
        if result.total_trades < config.min_trades:
            failures.append(f"Trades {result.total_trades} < {config.min_trades}")
        
        result.passed = len(failures) == 0
        result.failure_reasons = failures
        
        return result
    
    def _calculate_parameter_stability(self, periods: List[WalkForwardPeriod]) -> float:
        """Calculate how stable optimal parameters are across periods."""
        if len(periods) < 2:
            return 1.0
        
        param_names = list(periods[0].best_params.keys())
        stabilities = []
        
        for param in param_names:
            values = [p.best_params.get(param, 0) for p in periods]
            if len(set(values)) == 1:
                stabilities.append(1.0)
            else:
                # Coefficient of variation
                mean_v = np.mean(values)
                std_v = np.std(values)
                cv = std_v / mean_v if mean_v != 0 else 1.0
                stabilities.append(max(0, 1 - cv))
        
        return np.mean(stabilities) if stabilities else 0
    
    def _period_to_dict(self, period: WalkForwardPeriod) -> Dict:
        return {
            "period": period.period,
            "train_start": period.train_start.isoformat(),
            "train_end": period.train_end.isoformat(),
            "test_start": period.test_start.isoformat(),
            "test_end": period.test_end.isoformat(),
            "best_params": period.best_params,
            "test_return": period.test_result.total_return,
            "test_sharpe": period.test_result.sharpe_ratio,
            "test_trades": period.test_result.total_trades,
            "parameter_stability": period.parameter_stability,
        }
    
    def _result_to_dict(self, result: BacktestResult) -> Dict:
        return {
            "config_name": result.config_name,
            "gate_params": result.gate_params,
            "total_return": result.total_return,
            "annualized_return": result.annualized_return,
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": result.sortino_ratio,
            "max_drawdown": result.max_drawdown,
            "total_trades": result.total_trades,
            "win_rate": result.win_rate,
            "profit_factor": result.profit_factor,
            "passed": result.passed,
            "failure_reasons": result.failure_reasons,
            "periods": result.periods,
        }
    
    def _pick_date(self, pick: Pick) -> date:
        """Extract date from pick metadata."""
        date_str = pick.metadata.get("game_date", "")
        if date_str:
            return date.fromisoformat(date_str.split("T")[0])
        return date.today()
    
    async def _load_historical_picks(
        self,
        sport: str,
        market: str,
        start: date,
        end: date
    ) -> List[Pick]:
        """Load historical picks from database."""
        from .. import db as dbmod
        
        db = dbmod.connect()
        
        # Build date range filter
        start_ts = start.strftime("%Y-%m-%d")
        end_ts = end.strftime("%Y-%m-%d")
        
        # Query graded picks with CLV data
        query = """
            SELECT 
                id, ts, event_id, event_label, outcome as side_role,
                market, outcome, book, entry_price, entry_point,
                model_prob, implied_prob, edge, ev_per_unit,
                kelly_frac, stake, units,
                pinnacle_close_price, pinnacle_close_ts,
                model_version, category_scores,
                sport, clv_delta, result, result_graded_ts,
                paper, commence_time, live, win_prob
            FROM picks
            WHERE sport = ? AND market = ?
              AND paper = 0
              AND result IN ('win', 'loss', 'push')
              AND date(ts, 'unixepoch') >= ?
              AND date(ts, 'unixepoch') <= ?
            ORDER BY ts ASC
        """
        
        rows = db.execute(query, (sport, market, start_ts, end_ts)).fetchall()
        db.close()
        
        picks = []
        for row in rows:
            # Convert to Pick-like object (dict for now)
            pick = Pick(
                metadata={
                    "game_date": row["commence_time"] or row["ts"],
                    "result": row["result"],
                    "graded_ts": row["result_graded_ts"],
                    "clv_delta": row["clv_delta"],
                    "pinnacle_close_price": row["pinnacle_close_price"],
                },
                sport=row["sport"],
                market=row["market"],
                outcome=row["outcome"],
                book=row["book"],
                price=row["entry_price"],
                point=row["entry_point"],
                model_prob=row["model_prob"],
                implied_prob=row["implied_prob"],
                edge=row["edge"],
                ev_per_unit=row["ev_per_unit"],
                kelly_frac=row["kelly_frac"] or 0.125,
            )
            picks.append(pick)
        
        print(f"[Backtester] Loaded {len(picks)} historical picks for {sport} {market} from {start} to {end}")
        return picks
    
    # ============================================================
    # Other Backtest Modes
    # ============================================================
    
    async def _run_expanding_window(
        self,
        picks: List[Pick],
        config: BacktestConfig,
        start: date,
        end: date,
        sport: str,
        market: str
    ) -> BacktestResult:
        """Run expanding window backtest."""
        # Similar to walk-forward but training window expands
        return await self._run_walk_forward(picks, config, start, end, sport, market)
    
    async def _run_fixed_window(
        self,
        picks: List[Pick],
        config: BacktestConfig,
        start: date,
        end: date,
        sport: str,
        market: str
    ) -> BacktestResult:
        """Run fixed window backtest."""
        return await self._run_walk_forward(picks, config, start, end, sport, market)
    
    async def _run_monte_carlo(
        self,
        picks: List[Pick],
        config: BacktestConfig,
        start: date,
        end: date,
        sport: str,
        market: str
    ) -> BacktestResult:
        """Run Monte Carlo simulation."""
        # Run multiple simulations with bootstrapped samples
        return await self._run_walk_forward(picks, config, start, end, sport, market)
    
    # ============================================================
    # Gate Optimization
    # ============================================================
    
    async def optimize_gates(
        self,
        sport: str,
        market: str,
        param_grid: Dict[str, List[float]] = None,
        start_date: str = None,
        end_date: str = None
    ) -> Dict[str, Any]:
        """Optimize gate parameters for a sport/market."""
        config = self.bt_config
        if param_grid:
            config.gate_param_grid = param_grid
        
        result = await self.run_backtest(
            sport=sport,
            market=market,
            start_date=start_date,
            end_date=end_date,
            config_override={"gate_param_grid": config.gate_param_grid}
        )
        
        return {
            "sport": sport,
            "market": market,
            "best_params": result.gate_params,
            "best_return": result.total_return,
            "best_sharpe": result.sharpe_ratio,
            "passed": result.passed,
            "validation": {
                "sharpe": result.sharpe_ratio,
                "win_rate": result.win_rate,
                "max_drawdown": result.max_drawdown,
                "total_trades": result.total_trades,
            },
            "passed_criteria": {
                "sharpe": result.sharpe_ratio >= self.bt_config.min_sharpe_ratio,
                "win_rate": result.win_rate >= self.bt_config.min_win_rate,
                "return": result.total_return >= self.bt_config.min_total_return,
                "drawdown": result.max_drawdown <= self.bt_config.max_drawdown_pct,
                "trades": result.total_trades >= self.bt_config.min_trades,
            }
        }


async def create_backtester(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    bt_config: Dict = None
) -> BacktesterAgent:
    """Create and start a Backtester agent."""
    if config is None:
        config = AgentConfig(
            name="Backtester",
            interval_seconds=3600,  # Run hourly
            config={"backtester": bt_config or {}}
        )
    
    agent = BacktesterAgent(config, event_bus)
    await agent.start()
    return agent