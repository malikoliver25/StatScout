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
import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set, Union, Type
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SignalType(str, Enum):
    """Signal types."""
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    CLOSE = "close"
    LONG = "long"
    SHORT = "short"
    STRONG_BUY = "strong_buy"
    STRONG_SELL = "strong_sell"


class OrderType(str, Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class OrderSide(str, Enum):
    """Order sides."""
    BUY = "buy"
    SELL = "sell"


class TimeInForce(str, Enum):
    """Time in force."""
    GTC = "gtc"          # Good till cancelled
    IOC = "ioc"          # Immediate or cancel
    FOK = "fok"          # Fill or kill
    DAY = "day"          # Day order


class StrategyStatus(str, Enum):
    """Strategy status."""
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class MarketData:
    """Market data point."""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    bid_size: Optional[float] = None
    ask_size: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def mid_price(self) -> float:
        if self.bid and self.ask:
            return (self.bid + self.ask) / 2
        return self.close
    
    @property
    def spread(self) -> Optional[float]:
        if self.bid and self.ask:
            return self.ask - self.bid
        return None


@dataclass
class Signal:
    """Trading signal."""
    strategy_name: str
    symbol: str
    signal_type: SignalType
    strength: float = 1.0  # 0-1
    confidence: float = 0.5  # 0-1
    timestamp: datetime = field(default_factory=datetime.utcnow)
    price: Optional[float] = None
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    expires_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "signal_type": self.signal_type.value,
            "strength": self.strength,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
            "price": self.price,
            "target_price": self.target_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "metadata": self.metadata,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }


@dataclass
class Position:
    """Position representation."""
    symbol: str
    side: OrderSide
    size: float
    entry_price: float
    current_price: float
    entry_time: datetime
    strategy_name: str
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def notional(self) -> float:
        return self.size * self.current_price
    
    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        if self.side == OrderSide.BUY:
            return (self.current_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - self.current_price) / self.entry_price


@dataclass
class Order:
    """Order representation."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = 0.0
    price: Optional[float] = None
    stop_price: Optional[float] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    strategy_name: str = ""
    status: str = "pending"
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyConfig:
    """Strategy configuration."""
    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    symbols: List[str] = field(default_factory=list)
    timeframes: List[str] = field(default_factory=list)
    risk_params: Dict[str, Any] = field(default_factory=dict)
    position_sizing: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    
    def get_param(self, key: str, default: Any = None) -> Any:
        return self.parameters.get(key, default)
    
    def set_param(self, key: str, value: Any) -> None:
        self.parameters[key] = value


class DataProvider(ABC):
    """Abstract data provider."""
    
    @abstractmethod
    async def get_market_data(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        pass
    
    @abstractmethod
    async def get_latest_price(self, symbol: str) -> MarketData:
        pass
    
    @abstractmethod
    async def subscribe(self, symbols: List[str], callback: Callable[[MarketData], Awaitable[None]]) -> None:
        pass
    
    @abstractmethod
    async def unsubscribe(self, symbols: List[str]) -> None:
        pass


class ExecutionEngine(ABC):
    """Abstract execution engine."""
    
    @abstractmethod
    async def place_order(self, order: Order) -> Order:
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        pass
    
    @abstractmethod
    async def get_order(self, order_id: str) -> Optional[Order]:
        pass
    
    @abstractmethod
    async def get_positions(self) -> List[Position]:
        pass
    
    @abstractmethod
    async def get_balance(self) -> Dict[str, float]:
        pass


class Indicator:
    """Technical indicator base class."""
    
    @staticmethod
    def sma(data: pd.Series, period: int) -> pd.Series:
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data: pd.Series, period: int) -> pd.Series:
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(data: pd.Series, period: int = 20, std_dev: float = 2) -> tuple:
        sma = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        return upper, sma, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()
    
    @staticmethod
    def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        typical_price = (high + low + close) / 3
        return (typical_price * volume).cumsum() / volume.cumsum()


class Strategy(ABC):
    """
    Base strategy class.
    
    All custom strategies should inherit from this class and implement
    the required methods.
    """
    
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.status = StrategyStatus.INITIALIZING
        self._data_provider: Optional[DataProvider] = None
        self._execution_engine: Optional[ExecutionEngine] = None
        self._signals: List[Signal] = []
        self._positions: Dict[str, Position] = {}
        self._orders: Dict[str, Order] = {}
        self._performance: Dict[str, Any] = {}
        self._running = False
        self._tasks: List[asyncio.Task] = []
    
    def set_data_provider(self, provider: DataProvider) -> "Strategy":
        self._data_provider = provider
        return self
    
    def set_execution_engine(self, engine: ExecutionEngine) -> "Strategy":
        self._execution_engine = engine
        return self
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the strategy (load data, compute indicators, etc.)."""
        pass
    
    @abstractmethod
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        """Process new market data and generate signals."""
        pass
    
    @abstractmethod
    async def on_signal(self, signal: Signal) -> None:
        """Handle a generated signal (place orders, etc.)."""
        pass
    
    @abstractmethod
    async def on_order_fill(self, order: Order) -> None:
        """Handle order fill."""
        pass
    
    async def on_position_update(self, position: Position) -> None:
        """Handle position update."""
        pass
    
    async def on_stop_loss(self, position: Position) -> None:
        """Handle stop loss trigger."""
        pass
    
    async def on_take_profit(self, position: Position) -> None:
        """Handle take profit trigger."""
        pass
    
    async def start(self) -> None:
        """Start the strategy."""
        if self._running:
            return
        
        self._running = True
        self.status = StrategyStatus.RUNNING
        await self.initialize()
        
        # Subscribe to market data
        if self._data_provider and self.config.symbols:
            await self._data_provider.subscribe(
                self.config.symbols,
                self._handle_market_data
            )
        
        logger.info(f"Strategy {self.name} started")
    
    async def stop(self) -> None:
        """Stop the strategy."""
        self._running = False
        self.status = StrategyStatus.STOPPED
        
        # Unsubscribe from market data
        if self._data_provider and self.config.symbols:
            await self._data_provider.unsubscribe(self.config.symbols)
        
        # Cancel pending orders
        for order in self._orders.values():
            if order.status == "pending":
                await self._execution_engine.cancel_order(order.id)
        
        # Wait for tasks
        for task in self._tasks:
            task.cancel()
        
        logger.info(f"Strategy {self.name} stopped")
    
    async def pause(self) -> None:
        """Pause the strategy."""
        self.status = StrategyStatus.PAUSED
        logger.info(f"Strategy {self.name} paused")
    
    async def resume(self) -> None:
        """Resume the strategy."""
        if self.status == StrategyStatus.PAUSED:
            self.status = StrategyStatus.RUNNING
            logger.info(f"Strategy {self.name} resumed")
    
    async def _handle_market_data(self, data: MarketData) -> None:
        """Internal market data handler."""
        if not self._running or self.status != StrategyStatus.RUNNING:
            return
        
        try:
            signals = await self.on_market_data(data)
            for signal in signals:
                signal.strategy_name = self.name
                self._signals.append(signal)
                await self.on_signal(signal)
        except Exception as e:
            logger.error(f"Error in strategy {self.name}: {e}")
            self.status = StrategyStatus.ERROR
    
    def get_signals(self, since: datetime = None) -> List[Signal]:
        """Get generated signals."""
        if since:
            return [s for s in self._signals if s.timestamp >= since]
        return self._signals
    
    def get_positions(self) -> Dict[str, Position]:
        """Get current positions."""
        return self._positions
    
    def get_performance(self) -> Dict[str, Any]:
        """Get strategy performance metrics."""
        return self._performance
    
    def update_performance(self, metrics: Dict[str, Any]) -> None:
        """Update performance metrics."""
        self._performance.update(metrics)


class SignalStrategy(Strategy):
    """Signal-based strategy (generates signals, doesn't execute)."""
    
    async def initialize(self) -> None:
        pass
    
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        return []
    
    async def on_signal(self, signal: Signal) -> None:
        pass
    
    async def on_order_fill(self, order: Order) -> None:
        pass


class ExecutionStrategy(Strategy):
    """Execution strategy (executes signals)."""
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self._signal_queue: asyncio.Queue = asyncio.Queue()
    
    async def initialize(self) -> None:
        pass
    
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        return []
    
    async def on_signal(self, signal: Signal) -> None:
        await self._signal_queue.put(signal)
    
    async def on_order_fill(self, order: Order) -> None:
        pass
    
    async def process_signals(self) -> None:
        """Process signals from queue."""
        while self._running:
            try:
                signal = await asyncio.wait_for(self._signal_queue.get(), timeout=1.0)
                await self._execute_signal(signal)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error processing signal: {e}")
    
    async def _execute_signal(self, signal: Signal) -> None:
        """Execute a signal as orders."""
        # To be implemented by subclasses
        pass


class RiskManager:
    """Risk management for strategies."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self._max_position_size = self.config.get("max_position_size", 0.1)
        self._max_portfolio_risk = self.config.get("max_portfolio_risk", 0.02)
        self._max_drawdown = self.config.get("max_drawdown", 0.1)
        self._stop_loss_pct = self.config.get("stop_loss_pct", 0.05)
        self._take_profit_pct = self.config.get("take_profit_pct", 0.1)
        self._max_positions = self.config.get("max_positions", 10)
        self._correlation_limit = self.config.get("correlation_limit", 0.7)
    
    def validate_signal(self, signal: Signal, positions: Dict[str, Position], balance: float) -> bool:
        """Validate a signal against risk rules."""
        # Check max positions
        if len(positions) >= self._max_positions:
            if signal.symbol not in positions:
                return False
        
        # Check position size
        if signal.target_price and signal.price:
            risk_per_share = abs(signal.price - signal.stop_loss) if signal.stop_loss else signal.price * self._stop_loss_pct
            position_value = signal.strength * balance * self._max_position_size
            shares = position_value / signal.price if signal.price > 0 else 0
            risk = shares * risk_per_share
            
            if risk > balance * self._max_portfolio_risk:
                return False
        
        return True
    
    def calculate_position_size(self, signal: Signal, balance: float, volatility: float = None) -> float:
        """Calculate position size based on risk."""
        risk_per_trade = balance * self._max_portfolio_risk
        
        if signal.stop_loss and signal.price:
            risk_per_share = abs(signal.price - signal.stop_loss)
        else:
            risk_per_share = signal.price * (self._stop_loss_pct or 0.05)
        
        if risk_per_share > 0:
            size = risk_per_trade / risk_per_share
        else:
            size = balance * self._max_position_size / signal.price if signal.price else 0
        
        # Apply volatility scaling
        if volatility:
            size *= (0.02 / volatility)  # Target 2% daily vol
        
        return max(0, min(size, balance * self._max_position_size / signal.price if signal.price else 0))
    
    def check_stop_loss(self, position: Position) -> bool:
        """Check if stop loss should trigger."""
        if not position.stop_loss:
            return False
        
        if position.side == OrderSide.BUY:
            return position.current_price <= position.stop_loss
        else:
            return position.current_price >= position.stop_loss
    
    def check_take_profit(self, position: Position) -> bool:
        """Check if take profit should trigger."""
        if not position.take_profit:
            return False
        
        if position.side == OrderSide.BUY:
            return position.current_price >= position.take_profit
        else:
            return position.current_price <= position.take_profit


class PositionSizer:
    """Position sizing algorithms."""
    
    @staticmethod
    def fixed_fractional(balance: float, fraction: float, price: float) -> float:
        """Fixed fractional position sizing."""
        return (balance * fraction) / price
    
    @staticmethod
    def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float, balance: float, price: float) -> float:
        """Kelly criterion position sizing."""
        if avg_loss <= 0:
            return 0
        kelly_fraction = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Cap at 25%
        return (balance * kelly_fraction) / price
    
    @staticmethod
    def volatility_adjusted(balance: float, target_vol: float, current_vol: float, price: float) -> float:
        """Volatility-adjusted position sizing."""
        if current_vol <= 0:
            return 0
        scale = target_vol / current_vol
        return (balance * scale * 0.02) / price  # 2% base risk
    
    @staticmethod
    def equal_weight(balance: float, n_positions: int, price: float) -> float:
        """Equal weight position sizing."""
        if n_positions <= 0:
            return 0
        return (balance / n_positions) / price


class StrategyRegistry:
    """Registry for strategy classes."""
    
    def __init__(self):
        self._strategies: Dict[str, Type[Strategy]] = {}
        self._instances: Dict[str, Strategy] = {}
    
    def register(self, name: str, strategy_class: Type[Strategy]) -> None:
        """Register a strategy class."""
        self._strategies[name] = strategy_class
        logger.info(f"Registered strategy: {name}")
    
    def unregister(self, name: str) -> bool:
        """Unregister a strategy class."""
        if name in self._strategies:
            del self._strategies[name]
            return True
        return False
    
    def get(self, name: str) -> Optional[Type[Strategy]]:
        """Get a strategy class."""
        return self._strategies.get(name)
    
    def create(self, name: str, config: StrategyConfig, **kwargs) -> Optional[Strategy]:
        """Create a strategy instance."""
        strategy_class = self._strategies.get(name)
        if not strategy_class:
            return None
        
        instance = strategy_class(config, **kwargs)
        self._instances[config.name] = instance
        return instance
    
    def get_instance(self, name: str) -> Optional[Strategy]:
        """Get a running strategy instance."""
        return self._instances.get(name)
    
    def list_strategies(self) -> List[str]:
        """List registered strategy names."""
        return list(self._strategies.keys())
    
    def list_instances(self) -> List[str]:
        """List running instance names."""
        return list(self._instances.keys())


class StrategyEngine:
    """Manages multiple strategies."""
    
    def __init__(self):
        self._registry = StrategyRegistry()
        self._data_provider: Optional[DataProvider] = None
        self._execution_engine: Optional[ExecutionEngine] = None
        self._risk_manager = RiskManager()
        self._running = False
    
    def set_data_provider(self, provider: DataProvider) -> "StrategyEngine":
        self._data_provider = provider
        return self
    
    def set_execution_engine(self, engine: ExecutionEngine) -> "StrategyEngine":
        self._execution_engine = engine
        return self
    
    def set_risk_manager(self, risk_manager: RiskManager) -> "StrategyEngine":
        self._risk_manager = risk_manager
        return self
    
    def register_strategy(self, name: str, strategy_class: Type[Strategy]) -> None:
        self._registry.register(name, strategy_class)
    
    async def create_strategy(
        self,
        name: str,
        config: StrategyConfig,
        **kwargs
    ) -> Optional[Strategy]:
        strategy = self._registry.create(name, config, **kwargs)
        if strategy:
            strategy.set_data_provider(self._data_provider)
            strategy.set_execution_engine(self._execution_engine)
        return strategy
    
    async def start_strategy(self, name: str) -> bool:
        strategy = self._registry.get_instance(name)
        if strategy:
            await strategy.start()
            return True
        return False
    
    async def stop_strategy(self, name: str) -> bool:
        strategy = self._registry.get_instance(name)
        if strategy:
            await strategy.stop()
            return True
        return False
    
    async def start_all(self) -> None:
        self._running = True
        for name in self._registry.list_instances():
            await self.start_strategy(name)
    
    async def stop_all(self) -> None:
        self._running = False
        for name in self._registry.list_instances():
            await self.stop_strategy(name)
    
    def get_strategy(self, name: str) -> Optional[Strategy]:
        return self._registry.get_instance(name)
    
    def list_strategies(self) -> List[str]:
        return self._registry.list_strategies()
    
    def list_running(self) -> List[str]:
        return self._registry.list_instances()


# Pre-built strategies
class MovingAverageCrossover(Strategy):
    """Simple moving average crossover strategy."""
    
    async def initialize(self) -> None:
        self.fast_period = self.config.get_param("fast_period", 10)
        self.slow_period = self.config.get_param("slow_period", 30)
    
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        # Would need historical data to compute MAs
        # This is a simplified version
        return []
    
    async def on_signal(self, signal: Signal) -> None:
        pass
    
    async def on_order_fill(self, order: Order) -> None:
        pass


class MeanReversion(Strategy):
    """Mean reversion strategy using Bollinger Bands."""
    
    async def initialize(self) -> None:
        self.period = self.config.get_param("period", 20)
        self.std_dev = self.config.get_param("std_dev", 2.0)
    
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        return []
    
    async def on_signal(self, signal: Signal) -> None:
        pass
    
    async def on_order_fill(self, order: Order) -> None:
        pass


class MomentumStrategy(Strategy):
    """Momentum strategy using RSI and MACD."""
    
    async def initialize(self) -> None:
        self.rsi_period = self.config.get_param("rsi_period", 14)
        self.rsi_overbought = self.config.get_param("rsi_overbought", 70)
        self.rsi_oversold = self.config.get_param("rsi_oversold", 30)
    
    async def on_market_data(self, data: MarketData) -> List[Signal]:
        return []
    
    async def on_signal(self, signal: Signal) -> None:
        pass
    
    async def on_order_fill(self, order: Order) -> None:
        pass


# Convenience functions
def create_strategy_config(
    name: str,
    parameters: Dict[str, Any] = None,
    symbols: List[str] = None,
    **kwargs
) -> StrategyConfig:
    """Create a strategy configuration."""
    return StrategyConfig(
        name=name,
        parameters=parameters or {},
        symbols=symbols or [],
        **kwargs
    )


def create_strategy_engine(
    data_provider: DataProvider = None,
    execution_engine: ExecutionEngine = None,
) -> StrategyEngine:
    """Create a strategy engine."""
    engine = StrategyEngine()
    if data_provider:
        engine.set_data_provider(data_provider)
    if execution_engine:
        engine.set_execution_engine(execution_engine)
    return engine


# Register built-in strategies
_registry = StrategyRegistry()
_registry.register("moving_average_crossover", MovingAverageCrossover)
_registry.register("mean_reversion", MeanReversion)
_registry.register("momentum", MomentumStrategy)

# Global registry
def get_strategy_registry() -> StrategyRegistry:
    return _registry