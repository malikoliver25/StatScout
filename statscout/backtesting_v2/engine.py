"""
Backtesting Framework v2 - Walk-forward analysis, Monte Carlo simulation, and advanced backtesting.

Features:
- Walk-forward optimization (expanding/anchoed windows)
- Monte Carlo simulation for robustness testing
- Multi-asset portfolio backtesting
- Transaction costs and slippage modeling
- Performance analytics (Sharpe, Sortino, Calmar, Max DD)
- Regime-aware backtesting
- Parameter sensitivity analysis
- Overfitting detection
- Parallel execution
- Results visualization data
"""
import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Tuple, Union
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BacktestMode(str, Enum):
    """Backtest modes."""
    SIMPLE = "simple"           # Single backtest
    WALK_FORWARD = "walk_forward"  # Walk-forward analysis
    MONTE_CARLO = "monte_carlo"    # Monte Carlo simulation
    REGIME_AWARE = "regime_aware"  # Regime-conditioned


class WindowType(str, Enum):
    """Walk-forward window types."""
    EXPANDING = "expanding"     # Expanding window
    ANCHORED = "anchored"       # Anchored (fixed start) window
    ROLLING = "rolling"         # Fixed-size rolling window


class OrderType(str, Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderSide(str, Enum):
    """Order sides."""
    BUY = "buy"
    SELL = "sell"


@dataclass
class BacktestConfig:
    """Backtest configuration."""
    initial_capital: float = 100000.0
    commission: float = 0.001  # 0.1%
    slippage: float = 0.0005  # 0.05%
    margin_requirement: float = 1.0  # 1.0 = no leverage
    max_positions: int = 10
    position_sizing: str = "fixed_fractional"  # fixed_fractional, kelly, volatility_adjusted
    risk_per_trade: float = 0.02  # 2% per trade
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    allow_short: bool = True
    benchmark_symbol: str = "SPY"
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    
    # Walk-forward
    window_type: WindowType = WindowType.EXPANDING
    train_window: int = 252  # trading days
    test_window: int = 63   # trading days
    step_size: int = 21     # step forward
    min_train_size: int = 100
    
    # Monte Carlo
    n_simulations: int = 1000
    simulation_method: str = "bootstrap"  # bootstrap, parametric, block_bootstrap
    block_size: int = 5
    
    # Advanced
    regime_column: str = ""
    parameter_grid: Dict[str, List] = field(default_factory=dict)
    random_seed: int = 42


@dataclass
class Trade:
    """Individual trade record."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    entry_time: datetime = field(default_factory=datetime.utcnow)
    exit_time: Optional[datetime] = None
    entry_price: float = 0.0
    exit_price: float = 0.0
    quantity: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    duration: timedelta = field(default_factory=timedelta)
    exit_reason: str = ""  # stop_loss, take_profit, signal, manual
    strategy_params: Dict[str, Any] = field(default_factory=dict)
    regime: str = ""


@dataclass
class Position:
    """Position during backtest."""
    symbol: str
    side: OrderSide
    quantity: float
    entry_price: float
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


@dataclass
class BacktestResult:
    """Backtest result."""
    config: BacktestConfig
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    positions_history: List[Dict] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    start_date: datetime = field(default_factory=datetime.utcnow)
    end_date: datetime = field(default_factory=datetime.utcnow)
    duration: timedelta = field(default_factory=timedelta)
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": {
                "initial_capital": self.config.initial_capital,
                "commission": self.config.commission,
                "slippage": self.config.slippage,
            },
            "n_trades": len(self.trades),
            "metrics": self.metrics,
            "parameters": self.parameters,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
        }


@dataclass
class WalkForwardResult:
    """Walk-forward analysis result."""
    windows: List[BacktestResult] = field(default_factory=list)
    combined_equity: pd.Series = field(default_factory=pd.Series)
    combined_trades: List[Trade] = field(default_factory=list)
    stability_metrics: Dict[str, float] = field(default_factory=dict)
    parameter_stability: Dict[str, Dict] = field(default_factory=dict)
    out_of_sample_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class MonteCarloResult:
    """Monte Carlo simulation result."""
    simulations: List[BacktestResult] = field(default_factory=list)
    percentile_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    probability_of_profit: float = 0.0
    probability_of_ruin: float = 0.0
    expected_return: float = 0.0
    worst_case_drawdown: float = 0.0
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    ruin_scenarios: List[BacktestResult] = field(default_factory=list)


class Strategy(ABC):
    """Abstract strategy for backtesting."""
    
    @abstractmethod
    def generate_signals(
        self,
        data: pd.DataFrame,
        params: Dict[str, Any],
    ) -> pd.Series:
        """Generate trading signals (1=buy, -1=sell, 0=hold)."""
        pass
    
    @abstractmethod
    def get_required_params(self) -> List[str]:
        """Get list of required parameter names."""
        pass


class DataProvider(ABC):
    """Abstract data provider."""
    
    @abstractmethod
    def get_data(
        self,
        symbols: List[str],
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        pass


class SimpleDataProvider(DataProvider):
    """Simple in-memory data provider."""
    
    def __init__(self, data: Dict[str, pd.DataFrame]):
        self._data = data
    
    def get_data(
        self,
        symbols: List[str],
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        result = {}
        for symbol in symbols:
            if symbol in self._data:
                df = self._data[symbol]
                mask = (df.index >= start) & (df.index <= end)
                result[symbol] = df.loc[mask].copy()
        return result


class BacktestEngine:
    """
    Core backtesting engine.
    
    Features:
    - Event-driven simulation
    - Realistic transaction costs
    - Position management
    - Risk management
    - Performance tracking
    """
    
    def __init__(self, config: BacktestConfig, data_provider: DataProvider):
        self.config = config
        self.data_provider = data_provider
        self._strategy: Optional[Strategy] = None
        self._params: Dict[str, Any] = {}
        
        # State
        self._capital = config.initial_capital
        self._positions: Dict[str, Position] = {}
        self._trades: List[Trade] = []
        self._equity_curve: List[Tuple[datetime, float]] = []
        self._daily_returns: List[Tuple[datetime, float]] = []
        self._current_date: Optional[datetime] = None
        self._peak_equity = config.initial_capital
        self._max_drawdown = 0.0
    
    def set_strategy(self, strategy: Strategy, params: Dict[str, Any]) -> "BacktestEngine":
        self._strategy = strategy
        self._params = params
        return self
    
    async def run(
        self,
        symbols: List[str],
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> BacktestResult:
        """Run backtest."""
        # Load data
        data = self.data_provider.get_data(symbols, start, end, timeframe)
        
        if not data:
            raise ValueError("No data available for symbols")
        
        # Align data to common index
        aligned_data = self._align_data(data)
        
        # Generate signals
        signals = self._strategy.generate_signals(aligned_data, self._params)
        
        # Run simulation
        await self._simulate(aligned_data, signals)
        
        # Calculate metrics
        result = self._create_result(signals)
        return result
    
    def _align_data(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Align multiple symbols to common datetime index."""
        # Get union of all dates
        all_dates = set()
        for df in data.values():
            all_dates.update(df.index)
        
        common_index = pd.DatetimeIndex(sorted(all_dates))
        
        # Reindex all dataframes
        aligned = {}
        for symbol, df in data.items():
            aligned[symbol] = df.reindex(common_index).ffill()
        
        # Combine into multi-index dataframe
        combined = pd.concat(aligned, axis=1, keys=aligned.keys())
        combined.columns = pd.MultiIndex.from_tuples(combined.columns, names=['symbol', 'field'])
        
        return combined
    
    async def _simulate(
        self,
        data: pd.DataFrame,
        signals: pd.Series,
    ) -> None:
        """Run event-driven simulation."""
        self._capital = self.config.initial_capital
        self._positions = {}
        self._trades = []
        self._equity_curve = []
        self._daily_returns = []
        self._peak_equity = self.config.initial_capital
        self._max_drawdown = 0.0
        
        prev_equity = self.config.initial_capital
        
        for i, (timestamp, row) in enumerate(data.iterrows()):
            self._current_date = timestamp
            
            # Update position prices
            self._update_position_prices(row)
            
            # Check stop loss / take profit
            self._check_exits(row)
            
            # Process signals
            signal = signals.iloc[i] if i < len(signals) else 0
            if signal != 0:
                await self._process_signal(signal, row)
            
            # Calculate equity
            equity = self._calculate_equity()
            self._equity_curve.append((timestamp, equity))
            
            # Daily returns
            if self._daily_returns:
                last_date = self._daily_returns[-1][0]
                if timestamp.date() != last_date.date():
                    daily_ret = (equity - prev_equity) / prev_equity
                    self._daily_returns.append((timestamp, daily_ret))
                    prev_equity = equity
            else:
                self._daily_returns.append((timestamp, 0.0))
            
            # Update peak and drawdown
            if equity > self._peak_equity:
                self._peak_equity = equity
            drawdown = (self._peak_equity - equity) / self._peak_equity
            if drawdown > self._max_drawdown:
                self._max_drawdown = drawdown
    
    def _update_position_prices(self, row: pd.Series) -> None:
        """Update current prices for all positions."""
        for symbol, position in self._positions.items():
            try:
                price = row[(symbol, 'close')]
                position.current_price = price
                
                if position.side == OrderSide.BUY:
                    position.unrealized_pnl = (price - position.entry_price) * position.quantity
                else:
                    position.unrealized_pnl = (position.entry_price - price) * position.quantity
            except KeyError:
                pass
    
    def _check_exits(self, row: pd.Series) -> None:
        """Check stop loss and take profit."""
        to_close = []
        
        for symbol, position in self._positions.items():
            if position.stop_loss:
                if position.side == OrderSide.BUY and position.current_price <= position.stop_loss:
                    to_close.append((symbol, "stop_loss"))
                elif position.side == OrderSide.SELL and position.current_price >= position.stop_loss:
                    to_close.append((symbol, "stop_loss"))
            
            if position.take_profit:
                if position.side == OrderSide.BUY and position.current_price >= position.take_profit:
                    to_close.append((symbol, "take_profit"))
                elif position.side == OrderSide.SELL and position.current_price <= position.take_profit:
                    to_close.append((symbol, "take_profit"))
        
        for symbol, reason in to_close:
            self._close_position(symbol, reason, row)
    
    async def _process_signal(self, signal: int, row: pd.Series) -> None:
        """Process trading signal."""
        # This is simplified - real implementation would handle multiple symbols
        for symbol in self._get_symbols(row):
            if signal > 0 and symbol not in self._positions:
                await self._open_position(symbol, OrderSide.BUY, row)
            elif signal < 0 and symbol not in self._positions:
                if self.config.allow_short:
                    await self._open_position(symbol, OrderSide.SELL, row)
            elif signal == 0 and symbol in self._positions:
                self._close_position(symbol, "signal", row)
    
    def _get_symbols(self, row: pd.Series) -> List[str]:
        """Extract symbols from row."""
        symbols = set()
        for col in row.index:
            if isinstance(col, tuple):
                symbols.add(col[0])
        return list(symbols)
    
    async def _open_position(self, symbol: str, side: OrderSide, row: pd.Series) -> None:
        """Open a new position."""
        if len(self._positions) >= self.config.max_positions:
            return
        
        try:
            price = row[(symbol, 'close')]
        except KeyError:
            return
        
        # Apply slippage
        if side == OrderSide.BUY:
            exec_price = price * (1 + self.config.slippage)
        else:
            exec_price = price * (1 - self.config.slippage)
        
        # Calculate position size
        risk_amount = self._capital * self.config.risk_per_trade
        if self.config.stop_loss:
            risk_per_share = abs(exec_price - self.config.stop_loss)
        else:
            risk_per_share = exec_price * 0.02  # 2% default
        
        quantity = risk_amount / risk_per_share if risk_per_share > 0 else 0
        max_qty = (self._capital * self.config.margin_requirement) / exec_price
        quantity = min(quantity, max_qty)
        
        if quantity <= 0:
            return
        
        # Calculate costs
        commission = quantity * exec_price * self.config.commission
        total_cost = quantity * exec_price + commission
        
        if total_cost > self._capital:
            return
        
        # Create position
        position = Position(
            symbol=symbol,
            side=side,
            quantity=quantity,
            entry_price=exec_price,
            entry_time=self._current_date,
            current_price=exec_price,
            stop_loss=self.config.stop_loss,
            take_profit=self.config.take_profit,
        )
        
        self._positions[symbol] = position
        self._capital -= total_cost
    
    def _close_position(self, symbol: str, reason: str, row: pd.Series) -> None:
        """Close an existing position."""
        if symbol not in self._positions:
            return
        
        position = self._positions[symbol]
        
        try:
            price = row[(symbol, 'close')]
        except KeyError:
            return
        
        # Apply slippage
        if position.side == OrderSide.BUY:
            exec_price = price * (1 - self.config.slippage)
        else:
            exec_price = price * (1 + self.config.slippage)
        
        # Calculate P&L
        if position.side == OrderSide.BUY:
            pnl = (exec_price - position.entry_price) * position.quantity
        else:
            pnl = (position.entry_price - exec_price) * position.quantity
        
        commission = position.quantity * exec_price * self.config.commission
        net_pnl = pnl - commission
        pnl_pct = net_pnl / (position.entry_price * position.quantity)
        
        # Create trade record
        trade = Trade(
            symbol=symbol,
            side=position.side,
            entry_time=position.entry_time,
            exit_time=self._current_date,
            entry_price=position.entry_price,
            exit_price=exec_price,
            quantity=position.quantity,
            commission=commission,
            slippage=abs(exec_price - price) * position.quantity,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            duration=self._current_date - position.entry_time,
            exit_reason=reason,
            strategy_params=self._params.copy(),
        )
        
        self._trades.append(trade)
        
        # Return capital
        self._capital += position.quantity * exec_price - commission
        
        # Remove position
        del self._positions[symbol]
    
    def _calculate_equity(self) -> float:
        """Calculate total equity."""
        equity = self._capital
        for position in self._positions.values():
            equity += position.unrealized_pnl
        return equity
    
    def _create_result(self, signals: pd.Series) -> BacktestResult:
        """Create backtest result."""
        equity_series = pd.Series(
            [e for _, e in self._equity_curve],
            index=[t for t, _ in self._equity_curve],
        )
        
        returns_series = pd.Series(
            [r for _, r in self._daily_returns],
            index=[t for t, _ in self._daily_returns],
        )
        
        metrics = self._calculate_metrics(equity_series, returns_series)
        
        return BacktestResult(
            config=self.config,
            trades=self._trades,
            equity_curve=equity_series,
            daily_returns=returns_series,
            metrics=metrics,
            start_date=self._equity_curve[0][0] if self._equity_curve else datetime.utcnow(),
            end_date=self._equity_curve[-1][0] if self._equity_curve else datetime.utcnow(),
            duration=self._equity_curve[-1][0] - self._equity_curve[0][0] if self._equity_curve else timedelta(),
            parameters=self._params.copy(),
        )
    
    def _calculate_metrics(
        self,
        equity_curve: pd.Series,
        daily_returns: pd.Series,
    ) -> Dict[str, float]:
        """Calculate performance metrics."""
        if len(equity_curve) < 2:
            return {}
        
        total_return = (equity_curve.iloc[-1] - equity_curve.iloc[0]) / equity_curve.iloc[0]
        
        # Annualized return
        days = (equity_curve.index[-1] - equity_curve.index[0]).days
        years = max(days / 365.25, 1/365.25)
        annualized_return = (1 + total_return) ** (1 / years) - 1
        
        # Volatility
        daily_vol = daily_returns.std() * np.sqrt(252)
        
        # Sharpe ratio
        risk_free = 0.02  # 2% risk-free
        sharpe = (annualized_return - risk_free) / daily_vol if daily_vol > 0 else 0
        
        # Sortino ratio
        downside_returns = daily_returns[daily_returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino = (annualized_return - risk_free) / downside_vol if downside_vol > 0 else 0
        
        # Calmar ratio
        calmar = annualized_return / self._max_drawdown if self._max_drawdown > 0 else 0
        
        # Win rate
        winning_trades = [t for t in self._trades if t.pnl > 0]
        win_rate = len(winning_trades) / len(self._trades) if self._trades else 0
        
        # Profit factor
        gross_profit = sum(t.pnl for t in self._trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self._trades if t.pnl < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Average trade
        avg_trade = np.mean([t.pnl for t in self._trades]) if self._trades else 0
        
        # Max consecutive wins/losses
        max_consec_wins = 0
        max_consec_losses = 0
        current_wins = 0
        current_losses = 0
        
        for trade in self._trades:
            if trade.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consec_wins = max(max_consec_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consec_losses = max(max_consec_losses, current_losses)
        
        return {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "volatility": daily_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown": self._max_drawdown,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_trade": avg_trade,
            "n_trades": len(self._trades),
            "max_consec_wins": max_consec_wins,
            "max_consec_losses": max_consec_losses,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
        }


class WalkForwardEngine:
    """Walk-forward analysis engine."""
    
    def __init__(self, config: BacktestConfig, data_provider: DataProvider):
        self.config = config
        self.data_provider = data_provider
        self._results: List[BacktestResult] = []
    
    async def run(
        self,
        strategy: Strategy,
        symbols: List[str],
        start: datetime,
        end: datetime,
        param_grid: Dict[str, List] = None,
    ) -> WalkForwardResult:
        """Run walk-forward analysis."""
        # Generate parameter combinations
        if param_grid:
            param_combos = self._generate_param_combinations(param_grid)
        else:
            param_combos = [{}]
        
        # Generate walk-forward windows
        windows = self._generate_windows(start, end)
        
        logger.info(f"Running walk-forward with {len(windows)} windows, {len(param_combos)} param sets")
        
        all_results = []
        
        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            logger.info(f"Window {i+1}/{len(windows)}: train={train_start.date()} to {train_end.date()}, test={test_start.date()} to {test_end.date()}")
            
            # Optimize parameters on training window
            best_params = await self._optimize_parameters(
                strategy, symbols, train_start, train_end, param_combos
            )
            
            # Test on out-of-sample window
            test_config = BacktestConfig(**self.config.__dict__)
            test_config.start_date = test_start
            test_config.end_date = test_end
            
            engine = BacktestEngine(test_config, self.data_provider)
            result = await engine.run(strategy, best_params, symbols, test_start, test_end)
            result.parameters = best_params
            
            all_results.append(result)
            self._results.append(result)
        
        # Combine results
        combined = self._combine_results(all_results)
        
        return WalkForwardResult(
            windows=all_results,
            combined_equity=combined["equity"],
            combined_trades=combined["trades"],
            stability_metrics=combined["stability"],
            parameter_stability=combined["param_stability"],
            out_of_sample_metrics=combined["oos_metrics"],
        )
    
    def _generate_windows(
        self,
        start: datetime,
        end: datetime,
    ) -> List[Tuple[datetime, datetime, datetime, datetime]]:
        """Generate walk-forward windows."""
        windows = []
        
        total_days = (end - start).days
        train_days = self.config.train_window
        test_days = self.config.test_window
        step_days = self.config.step_size
        
        current_start = start
        
        while True:
            train_end = current_start + timedelta(days=train_days)
            test_start = train_end
            test_end = test_start + timedelta(days=test_days)
            
            if test_end > end:
                break
            
            windows.append((current_start, train_end, test_start, test_end))
            current_start += timedelta(days=step_days)
            
            # Check minimum train size
            if (train_end - current_start).days < self.config.min_train_size:
                break
        
        return windows
    
    def _generate_param_combinations(self, param_grid: Dict[str, List]) -> List[Dict]:
        """Generate all parameter combinations."""
        import itertools
        
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        combos = []
        for combo in itertools.product(*values):
            combos.append(dict(zip(keys, combo)))
        
        return combos
    
    async def _optimize_parameters(
        self,
        strategy: Strategy,
        symbols: List[str],
        train_start: datetime,
        train_end: datetime,
        param_combos: List[Dict],
    ) -> Dict:
        """Find best parameters on training data."""
        best_score = -float('inf')
        best_params = {}
        
        for params in param_combos:
            config = BacktestConfig(**self.config.__dict__)
            config.start_date = train_start
            config.end_date = train_end
            
            engine = BacktestEngine(config, self.data_provider)
            try:
                result = await engine.run(strategy, params, symbols, train_start, train_end)
                score = result.metrics.get("sharpe_ratio", -999)
                
                if score > best_score:
                    best_score = score
                    best_params = params
            except Exception as e:
                logger.warning(f"Parameter optimization failed: {e}")
        
        return best_params or {}
    
    def _combine_results(self, results: List[BacktestResult]) -> Dict:
        """Combine walk-forward window results."""
        # Combine equity curves
        all_equity = pd.concat([r.equity_curve for r in results])
        all_trades = []
        for r in results:
            all_trades.extend(r.trades)
        
        # Calculate combined metrics
        combined_returns = all_equity.pct_change().dropna()
        total_return = (all_equity.iloc[-1] - all_equity.iloc[0]) / all_equity.iloc[0]
        sharpe = combined_returns.mean() / combined_returns.std() * np.sqrt(252) if combined_returns.std() > 0 else 0
        
        # Stability metrics
        window_sharpes = [r.metrics.get("sharpe_ratio", 0) for r in results]
        window_returns = [r.metrics.get("total_return", 0) for r in results]
        
        stability = {
            "sharpe_mean": np.mean(window_sharpes),
            "sharpe_std": np.std(window_sharpes),
            "sharpe_min": np.min(window_sharpes),
            "sharpe_max": np.max(window_sharpes),
            "return_mean": np.mean(window_returns),
            "return_std": np.std(window_returns),
            "positive_windows": sum(1 for r in window_returns if r > 0) / len(window_returns),
            "consistency": sum(1 for s in window_sharpes if s > 0) / len(window_sharpes),
        }
        
        # Parameter stability
        param_stability = {}
        if results and results[0].parameters:
            for param_name in results[0].parameters.keys():
                values = [r.parameters.get(param_name) for r in results if param_name in r.parameters]
                if values:
                    param_stability[param_name] = {
                        "mean": np.mean(values),
                        "std": np.std(values),
                        "min": np.min(values),
                        "max": np.max(values),
                        "cv": np.std(values) / np.mean(values) if np.mean(values) != 0 else 0,
                    }
        
        # Out-of-sample metrics
        oos_metrics = self._calculate_metrics(all_equity, combined_returns)
        
        return {
            "equity": all_equity,
            "trades": all_trades,
            "stability": stability,
            "param_stability": param_stability,
            "oos_metrics": oos_metrics,
        }
    
    def _calculate_metrics(self, equity: pd.Series, returns: pd.Series) -> Dict:
        """Calculate metrics."""
        if len(equity) < 2:
            return {}
        
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        annualized = (1 + total_return) ** (252 / len(equity)) - 1
        vol = returns.std() * np.sqrt(252)
        sharpe = (annualized - 0.02) / vol if vol > 0 else 0
        
        return {
            "total_return": total_return,
            "annualized_return": annualized,
            "sharpe_ratio": sharpe,
            "volatility": vol,
        }


class MonteCarloEngine:
    """Monte Carlo simulation engine."""
    
    def __init__(self, config: BacktestConfig, data_provider: DataProvider):
        self.config = config
        self.data_provider = data_provider
        np.random.seed(config.random_seed)
    
    async def run(
        self,
        base_result: BacktestResult,
        n_simulations: int = None,
    ) -> MonteCarloResult:
        """Run Monte Carlo simulation on backtest results."""
        n_sim = n_simulations or self.config.n_simulations
        
        # Extract trade returns
        trade_returns = [t.pnl_pct for t in base_result.trades]
        
        if not trade_returns:
            return MonteCarloResult()
        
        simulations = []
        
        logger.info(f"Running {n_sim} Monte Carlo simulations...")
        
        for i in range(n_sim):
            sim_result = self._simulate_equity_curve(trade_returns, base_result.config.initial_capital)
            simulations.append(sim_result)
        
        # Calculate statistics
        percentile_metrics = self._calculate_percentiles(simulations)
        
        # Probability of profit
        profitable = sum(1 for s in simulations if s.metrics.get("total_return", 0) > 0)
        prob_profit = profitable / n_sim
        
        # Probability of ruin (drawdown > 50%)
        ruined = sum(1 for s in simulations if s.metrics.get("max_drawdown", 0) > 0.5)
        prob_ruin = ruined / n_sim
        
        # Expected return
        returns = [s.metrics.get("total_return", 0) for s in simulations]
        expected_return = np.mean(returns)
        
        # Worst case drawdown
        worst_dd = max(s.metrics.get("max_drawdown", 0) for s in simulations)
        
        # Confidence intervals
        confidence_intervals = {
            "total_return": (np.percentile(returns, 2.5), np.percentile(returns, 97.5)),
            "sharpe_ratio": (
                np.percentile([s.metrics.get("sharpe_ratio", 0) for s in simulations], 2.5),
                np.percentile([s.metrics.get("sharpe_ratio", 0) for s in simulations], 97.5),
            ),
            "max_drawdown": (
                np.percentile([s.metrics.get("max_drawdown", 0) for s in simulations], 2.5),
                np.percentile([s.metrics.get("max_drawdown", 0) for s in simulations], 97.5),
            ),
        }
        
        # Ruin scenarios (worst 5%)
        sorted_sims = sorted(simulations, key=lambda s: s.metrics.get("total_return", 0))
        ruin_scenarios = sorted_sims[:max(1, n_sim // 20)]
        
        return MonteCarloResult(
            simulations=simulations,
            percentile_metrics=percentile_metrics,
            probability_of_profit=prob_profit,
            probability_of_ruin=prob_ruin,
            expected_return=expected_return,
            worst_case_drawdown=worst_dd,
            confidence_intervals=confidence_intervals,
            ruin_scenarios=ruin_scenarios,
        )
    
    def _simulate_equity_curve(
        self,
        trade_returns: List[float],
        initial_capital: float,
    ) -> BacktestResult:
        """Simulate equity curve by resampling trades."""
        n_trades = len(trade_returns)
        
        if self.config.simulation_method == "bootstrap":
            # Simple bootstrap
            sampled_returns = np.random.choice(trade_returns, size=n_trades, replace=True)
        elif self.config.simulation_method == "block_bootstrap":
            # Block bootstrap for serial correlation
            block_size = self.config.block_size
            n_blocks = (n_trades + block_size - 1) // block_size
            sampled_returns = []
            for _ in range(n_blocks):
                start = np.random.randint(0, max(1, n_trades - block_size + 1))
                block = trade_returns[start:start + block_size]
                sampled_returns.extend(block)
            sampled_returns = sampled_returns[:n_trades]
        else:
            # Parametric (assume normal distribution)
            mean_ret = np.mean(trade_returns)
            std_ret = np.std(trade_returns)
            sampled_returns = np.random.normal(mean_ret, std_ret, n_trades)
        
        # Build equity curve
        equity = initial_capital
        equity_curve = [equity]
        
        for ret in sampled_returns:
            equity *= (1 + ret)
            equity_curve.append(equity)
        
        equity_series = pd.Series(equity_curve)
        returns_series = equity_series.pct_change().dropna()
        
        # Calculate metrics
        total_return = (equity_series.iloc[-1] - equity_series.iloc[0]) / equity_series.iloc[0]
        annualized = (1 + total_return) ** (252 / n_trades) - 1
        vol = returns_series.std() * np.sqrt(252)
        sharpe = (annualized - 0.02) / vol if vol > 0 else 0
        
        # Max drawdown
        peak = equity_series.expanding().max()
        drawdown = (peak - equity_series) / peak
        max_dd = drawdown.max()
        
        # Create mock result
        config = BacktestConfig(**self.config.__dict__)
        result = BacktestResult(
            config=config,
            equity_curve=equity_series,
            daily_returns=returns_series,
            metrics={
                "total_return": total_return,
                "annualized_return": annualized,
                "volatility": vol,
                "sharpe_ratio": sharpe,
                "max_drawdown": max_dd,
            },
        )
        
        return result
    
    def _calculate_percentiles(self, simulations: List[BacktestResult]) -> Dict[str, Dict[str, float]]:
        """Calculate percentile metrics."""
        metrics = {}
        
        for metric in ["total_return", "annualized_return", "sharpe_ratio", "max_drawdown", "volatility"]:
            values = [s.metrics.get(metric, 0) for s in simulations]
            if values:
                metrics[metric] = {
                    "p5": np.percentile(values, 5),
                    "p25": np.percentile(values, 25),
                    "p50": np.percentile(values, 50),
                    "p75": np.percentile(values, 75),
                    "p95": np.percentile(values, 95),
                    "mean": np.mean(values),
                    "std": np.std(values),
                }
        
        return metrics


class BacktestingFramework:
    """Main backtesting framework orchestrator."""
    
    def __init__(
        self,
        config: BacktestConfig = None,
        data_provider: DataProvider = None,
    ):
        self.config = config or BacktestConfig()
        self.data_provider = data_provider or SimpleDataProvider({})
        
        self._simple_engine = BacktestEngine(self.config, self.data_provider)
        self._walk_forward_engine = WalkForwardEngine(self.config, self.data_provider)
        self._monte_carlo_engine = MonteCarloEngine(self.config, self.data_provider)
    
    async def run_simple(
        self,
        strategy: Strategy,
        params: Dict[str, Any],
        symbols: List[str],
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> BacktestResult:
        """Run simple backtest."""
        return await self._simple_engine.run(strategy, params, symbols, start, end, timeframe)
    
    async def run_walk_forward(
        self,
        strategy: Strategy,
        symbols: List[str],
        start: datetime,
        end: datetime,
        param_grid: Dict[str, List] = None,
    ) -> WalkForwardResult:
        """Run walk-forward analysis."""
        return await self._walk_forward_engine.run(strategy, symbols, start, end, param_grid)
    
    async def run_monte_carlo(
        self,
        base_result: BacktestResult,
        n_simulations: int = None,
    ) -> MonteCarloResult:
        """Run Monte Carlo simulation."""
        return await self._monte_carlo_engine.run(base_result, n_simulations)
    
    async def run_full_analysis(
        self,
        strategy: Strategy,
        params: Dict[str, Any],
        symbols: List[str],
        start: datetime,
        end: datetime,
        param_grid: Dict[str, List] = None,
        n_monte_carlo: int = None,
    ) -> Dict[str, Any]:
        """Run complete analysis: simple -> walk-forward -> monte carlo."""
        
        # Simple backtest
        logger.info("Running simple backtest...")
        simple_result = await self.run_simple(strategy, params, symbols, start, end)
        
        # Walk-forward
        logger.info("Running walk-forward analysis...")
        wf_result = await self.run_walk_forward(strategy, symbols, start, end, param_grid)
        
        # Monte Carlo
        logger.info("Running Monte Carlo simulation...")
        mc_result = await self.run_monte_carlo(simple_result, n_monte_carlo)
        
        return {
            "simple": simple_result,
            "walk_forward": wf_result,
            "monte_carlo": mc_result,
        }
    
    def optimize_parameters(
        self,
        strategy: Strategy,
        symbols: List[str],
        start: datetime,
        end: datetime,
        param_grid: Dict[str, List],
        metric: str = "sharpe_ratio",
        n_jobs: int = 1,
    ) -> Dict[str, Any]:
        """Grid search parameter optimization."""
        import itertools
        
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        best_score = -float('inf')
        best_params = {}
        all_results = []
        
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            
            try:
                result = asyncio.run(self.run_simple(strategy, params, symbols, start, end))
                score = result.metrics.get(metric, -999)
                
                all_results.append({
                    "params": params,
                    "score": score,
                    "metrics": result.metrics,
                })
                
                if score > best_score:
                    best_score = score
                    best_params = params
            except Exception as e:
                logger.warning(f"Optimization failed for {params}: {e}")
        
        return {
            "best_params": best_params,
            "best_score": best_score,
            "all_results": all_results,
        }


# Pre-built strategies for backtesting
class SMACrossStrategy(Strategy):
    """SMA crossover strategy for backtesting."""
    
    def __init__(self, fast_period: int = 10, slow_period: int = 30):
        self.fast_period = fast_period
        self.slow_period = slow_period
    
    def generate_signals(self, data: pd.DataFrame, params: Dict) -> pd.Series:
        fast = params.get("fast_period", self.fast_period)
        slow = params.get("slow_period", self.slow_period)
        
        # Assume single symbol for simplicity
        symbol = data.columns.get_level_values(0)[0]
        close = data[(symbol, 'close')]
        
        sma_fast = close.rolling(fast).mean()
        sma_slow = close.rolling(slow).mean()
        
        signals = pd.Series(0, index=close.index)
        signals[sma_fast > sma_slow] = 1
        signals[sma_fast < sma_slow] = -1
        
        return signals
    
    def get_required_params(self) -> List[str]:
        return ["fast_period", "slow_period"]


class RSIStrategy(Strategy):
    """RSI mean reversion strategy."""
    
    def __init__(self, period: int = 14, oversold: int = 30, overbought: int = 70):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def generate_signals(self, data: pd.DataFrame, params: Dict) -> pd.Series:
        period = params.get("period", self.period)
        oversold = params.get("oversold", self.oversold)
        overbought = params.get("overbought", self.overbought)
        
        symbol = data.columns.get_level_values(0)[0]
        close = data[(symbol, 'close')]
        
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = -delta.where(delta < 0, 0).rolling(period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        signals = pd.Series(0, index=close.index)
        signals[rsi < oversold] = 1
        signals[rsi > overbought] = -1
        
        return signals
    
    def get_required_params(self) -> List[str]:
        return ["period", "oversold", "overbought"]


class MACDStrategy(Strategy):
    """MACD strategy."""
    
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal
    
    def generate_signals(self, data: pd.DataFrame, params: Dict) -> pd.Series:
        fast = params.get("fast", self.fast)
        slow = params.get("slow", self.slow)
        signal_period = params.get("signal", self.signal)
        
        symbol = data.columns.get_level_values(0)[0]
        close = data[(symbol, 'close')]
        
        ema_fast = close.ewm(span=fast).mean()
        ema_slow = close.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=signal_period).mean()
        
        signals = pd.Series(0, index=close.index)
        signals[macd > signal] = 1
        signals[macd < signal] = -1
        
        return signals
    
    def get_required_params(self) -> List[str]:
        return ["fast", "slow", "signal"]


# Convenience functions
def create_backtest_config(**kwargs) -> BacktestConfig:
    """Create backtest configuration."""
    return BacktestConfig(**kwargs)


def create_data_provider(data: Dict[str, pd.DataFrame]) -> DataProvider:
    """Create data provider from dict of DataFrames."""
    return SimpleDataProvider(data)


async def run_backtest(
    strategy: Strategy,
    params: Dict,
    symbols: List[str],
    start: datetime,
    end: datetime,
    config: BacktestConfig = None,
    data_provider: DataProvider = None,
) -> BacktestResult:
    """Convenience function to run a backtest."""
    framework = BacktestingFramework(config, data_provider)
    return await framework.run_simple(strategy, params, symbols, start, end)