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
from .engine import (
    BacktestingFramework,
    BacktestEngine,
    WalkForwardEngine,
    MonteCarloEngine,
    BacktestConfig,
    BacktestResult,
    WalkForwardResult,
    MonteCarloResult,
    Trade,
    Position,
    Strategy,
    DataProvider,
    SimpleDataProvider,
    BacktestMode,
    WindowType,
    OrderType,
    OrderSide,
    SMACrossStrategy,
    RSIStrategy,
    MACDStrategy,
    create_backtest_config,
    create_data_provider,
    run_backtest,
)

__all__ = [
    "BacktestingFramework",
    "BacktestEngine",
    "WalkForwardEngine",
    "MonteCarloEngine",
    "BacktestConfig",
    "BacktestResult",
    "WalkForwardResult",
    "MonteCarloResult",
    "Trade",
    "Position",
    "Strategy",
    "DataProvider",
    "SimpleDataProvider",
    "BacktestMode",
    "WindowType",
    "OrderType",
    "OrderSide",
    "SMACrossStrategy",
    "RSIStrategy",
    "MACDStrategy",
    "create_backtest_config",
    "create_data_provider",
    "run_backtest",
]

__version__ = "1.0.0"