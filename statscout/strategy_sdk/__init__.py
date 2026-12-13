"""
Strategy SDK - Python framework for building custom trading/betting strategies.

Features:
- Base strategy classes with lifecycle management
- Signal generation and validation
- Position sizing and risk management
- Backtesting integration
- Live trading execution
- Strategy composition and chaining
- Configuration and parameter management
- Performance tracking and analytics
- Plugin architecture for extensions
"""
from .sdk import (
    Strategy,
    StrategyConfig,
    StrategyEngine,
    StrategyRegistry,
    SignalStrategy,
    ExecutionStrategy,
    DataProvider,
    ExecutionEngine,
    MarketData,
    Signal,
    SignalType,
    Position,
    Order,
    OrderType,
    OrderSide,
    TimeInForce,
    StrategyStatus,
    RiskManager,
    PositionSizer,
    Indicator,
    MovingAverageCrossover,
    MeanReversion,
    MomentumStrategy,
    create_strategy_config,
    create_strategy_engine,
    get_strategy_registry,
)

__all__ = [
    "Strategy",
    "StrategyConfig",
    "StrategyEngine",
    "StrategyRegistry",
    "SignalStrategy",
    "ExecutionStrategy",
    "DataProvider",
    "ExecutionEngine",
    "MarketData",
    "Signal",
    "SignalType",
    "Position",
    "Order",
    "OrderType",
    "OrderSide",
    "TimeInForce",
    "StrategyStatus",
    "RiskManager",
    "PositionSizer",
    "Indicator",
    "MovingAverageCrossover",
    "MeanReversion",
    "MomentumStrategy",
    "create_strategy_config",
    "create_strategy_engine",
    "get_strategy_registry",
]

__version__ = "1.0.0"