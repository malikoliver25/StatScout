"""
Multi-Portfolio Support Agent - Strategy isolation, multiple portfolios, risk limits per strategy.

Features:
- Multiple independent portfolios with isolated risk limits
- Strategy-specific configuration (conservative, aggressive, balanced)
- Cross-portfolio correlation monitoring
- Capital allocation and rebalancing
- Per-strategy risk limits and drawdown controls
- Performance attribution per strategy
- Regulatory compliance reporting
"""
import asyncio
import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable
import statistics

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.agents.portfolio_manager import PortfolioManagerAgent, PortfolioState, RiskLimits
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class StrategyType(str, Enum):
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    MARKET_NEUTRAL = "market_neutral"
    HIGH_FREQUENCY = "high_frequency"
    CUSTOM = "custom"


class AllocationMethod(str, Enum):
    FIXED = "fixed"
    VOLATILITY_TARGET = "volatility_target"
    RISK_PARITY = "risk_parity"
    MAX_SHARPE = "max_sharpe"
    KELLY = "kelly"


@dataclass
class StrategyConfig:
    """Configuration for a trading strategy."""
    name: str
    strategy_type: StrategyType
    description: str = ""
    
    # Capital allocation
    initial_capital: float = 10000.0
    max_allocation_pct: float = 1.0  # Max % of total capital
    min_allocation_pct: float = 0.0
    
    # Risk limits (override portfolio manager defaults)
    max_drawdown_pct: float = 0.15
    max_bankroll_pct_per_bet: float = 0.03
    max_bankroll_pct_per_sport: float = 0.20
    max_bankroll_pct_per_team: float = 0.10
    max_correlation_exposure: float = 0.30
    kelly_fraction: float = 0.25
    max_kelly_per_bet: float = 0.5
    
    # Allocation method
    allocation_method: AllocationMethod = AllocationMethod.KELLY
    volatility_target: float = 0.15
    
    # Sports/markets allowed
    allowed_sports: List[str] = field(default_factory=list)  # Empty = all
    allowed_markets: List[str] = field(default_factory=list)
    excluded_sports: List[str] = field(default_factory=list)
    excluded_markets: List[str] = field(default_factory=list)
    
    # Time constraints
    trading_hours_start: int = 0  # UTC hour
    trading_hours_end: int = 23
    timezone: str = "UTC"
    
    # Rebalancing
    rebalance_frequency: str = "weekly"  # daily, weekly, monthly
    rebalance_threshold_pct: float = 0.05  # 5% drift triggers rebalance


@dataclass
class PortfolioSnapshot:
    """Snapshot of a portfolio at a point in time."""
    portfolio_id: str
    timestamp: datetime
    total_capital: float
    available_capital: float
    invested_capital: float
    unrealized_pnl: float
    realized_pnl: float
    total_pnl: float
    drawdown_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    win_rate: float
    open_positions: int
    open_orders: int


@dataclass
class StrategyAllocation:
    """Capital allocation for a strategy."""
    portfolio_id: str
    strategy_id: str
    allocated_capital: float
    used_capital: float
    available_capital: float
    target_allocation_pct: float
    actual_allocation_pct: float
    last_rebalance: datetime
    drift_pct: float = 0.0


@dataclass
class MultiPortfolioConfig:
    """Configuration for multi-portfolio system."""
    total_capital: float = 100000.0
    reserve_pct: float = 0.10  # 10% reserve
    max_strategies: int = 10
    enable_cross_strategy_hedging: bool = True
    correlation_limit: float = 0.7
    global_drawdown_limit: float = 0.25
    rebalance_enabled: bool = True


@dataclass
class CrossPortfolioRisk:
    """Cross-portfolio risk metrics."""
    total_exposure: float = 0.0
    correlation_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)
    concentration_risk: float = 0.0
    sector_exposure: Dict[str, float] = field(default_factory=dict)
    sport_exposure: Dict[str, float] = field(default_factory=dict)
    global_drawdown_pct: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0


class MultiPortfolioAgent(BaseAgent):
    """
    Multi-Portfolio Support Agent - Strategy isolation, multiple portfolios.
    
    Features:
    - Multiple independent portfolios with isolated risk limits
    - Strategy-specific configuration and risk limits
    - Cross-portfolio correlation monitoring
    - Capital allocation and automatic rebalancing
    - Per-strategy risk limits and drawdown controls
    - Performance attribution per strategy
    - Regulatory compliance reporting
    - Strategy lifecycle management (create, pause, stop, archive)
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.mp_config = config.config.get("multi_portfolio", {})
        
        # Portfolio and strategy management
        self._strategies: Dict[str, StrategyConfig] = {}
        self._portfolios: Dict[str, PortfolioManagerAgent] = {}
        self._allocations: Dict[str, StrategyAllocation] = {}
        self._snapshots: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        
        # Multi-portfolio config
        self.global_config = MultiPortfolioConfig(**self.mp_config.get("global", {}))
        
        # Cross-portfolio risk
        self._cross_portfolio_risk = CrossPortfolioRisk()
        
        # Performance tracking
        self._performance_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        
        # Configuration
        self.rebalance_check_interval = self.mp_config.get("rebalance_check_interval_seconds", 3600)
        self.snapshot_interval = self.mp_config.get("snapshot_interval_seconds", 300)
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "total_strategies": 0,
            "active_strategies": 0,
            "total_capital": self.global_config.total_capital,
            "allocated_capital": 0.0,
            "available_capital": 0.0,
            "total_pnl": 0.0,
        }
    
    async def _on_start(self) -> None:
        """Initialize multi-portfolio agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS strategy_configs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                strategy_type TEXT NOT NULL,
                config_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'active'
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                snapshot_json TEXT NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS strategy_allocations (
                portfolio_id TEXT NOT NULL,
                strategy_id TEXT NOT NULL,
                allocated_capital REAL NOT NULL,
                used_capital REAL NOT NULL,
                available_capital REAL NOT NULL,
                target_allocation_pct REAL NOT NULL,
                actual_allocation_pct REAL NOT NULL,
                last_rebalance TIMESTAMP NOT NULL,
                drift_pct REAL DEFAULT 0,
                PRIMARY KEY (portfolio_id, strategy_id)
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS cross_portfolio_risk (
                id TEXT PRIMARY KEY,
                timestamp TIMESTAMP NOT NULL,
                risk_json TEXT NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS strategy_performance (
                id TEXT PRIMARY KEY,
                strategy_id TEXT NOT NULL,
                period_start TIMESTAMP NOT NULL,
                period_end TIMESTAMP NOT NULL,
                total_pnl REAL NOT NULL,
                total_bets INTEGER NOT NULL,
                win_rate REAL NOT NULL,
                sharpe_ratio REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                information_ratio REAL NOT NULL
            )
        """)
        self._db.commit()
        
        # Load strategies
        await self._load_strategies()
        
        # Create default strategies if none exist
        if not self._strategies:
            await self._create_default_strategies()
        
        # Initialize portfolios
        await self._initialize_portfolios()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("bet.graded", self._on_bet_result)
            self.event_bus.subscribe("portfolio.rebalance", self._on_rebalance_request)
            self.event_bus.subscribe("strategy.signal", self._on_strategy_signal)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Multi-Portfolio Agent started - {len(self._strategies)} strategies, ${self.global_config.total_capital:,.0f} total capital",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Multi-Portfolio Agent stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic portfolio management."""
        await self._update_snapshots()
        await self._check_rebalance()
        await self._update_cross_portfolio_risk()
        await self._update_metrics()
    
    async def _load_strategies(self) -> None:
        """Load strategy configs from database."""
        cursor = self._db.execute("SELECT * FROM strategy_configs WHERE status = 'active'")
        for row in cursor.fetchall():
            import json
            config = StrategyConfig(**json.loads(row[3]))
            self._strategies[config.name] = config
    
    async def _create_default_strategies(self) -> None:
        """Create default strategy configurations."""
        defaults = {
            "conservative": StrategyConfig(
                name="conservative",
                strategy_type=StrategyType.CONSERVATIVE,
                description="Low risk, steady returns",
                initial_capital=30000.0,
                max_allocation_pct=0.30,
                max_drawdown_pct=0.10,
                max_bankroll_pct_per_bet=0.02,
                max_bankroll_pct_per_sport=0.15,
                max_correlation_exposure=0.20,
                kelly_fraction=0.15,
                allowed_markets=["spreads", "totals"],
                rebalance_frequency="monthly",
            ),
            "balanced": StrategyConfig(
                name="balanced",
                strategy_type=StrategyType.BALANCED,
                description="Moderate risk, balanced returns",
                initial_capital=40000.0,
                max_allocation_pct=0.40,
                max_drawdown_pct=0.15,
                max_bankroll_pct_per_bet=0.025,
                max_bankroll_pct_per_sport=0.20,
                max_correlation_exposure=0.30,
                kelly_fraction=0.25,
                rebalance_frequency="weekly",
            ),
            "aggressive": StrategyConfig(
                name="aggressive",
                strategy_type=StrategyType.AGGRESSIVE,
                description="Higher risk, higher potential returns",
                initial_capital=20000.0,
                max_allocation_pct=0.20,
                max_drawdown_pct=0.25,
                max_bankroll_pct_per_bet=0.05,
                max_bankroll_pct_per_sport=0.30,
                max_correlation_exposure=0.40,
                kelly_fraction=0.40,
                allowed_markets=["spreads", "totals", "player_props"],
                rebalance_frequency="daily",
            ),
        }
        
        for name, config in defaults.items():
            await self.register_strategy(config)
    
    async def _initialize_portfolios(self) -> None:
        """Initialize portfolio managers for each strategy."""
        for name, config in self._strategies.items():
            portfolio_config = {
                "risk_limits": {
                    "max_drawdown_pct": config.max_drawdown_pct,
                    "max_bankroll_pct_per_bet": config.max_bankroll_pct_per_bet,
                    "max_bankroll_pct_per_sport": config.max_bankroll_pct_per_sport,
                    "max_bankroll_pct_per_team": config.max_bankroll_pct_per_team,
                    "max_correlation_exposure": config.max_correlation_exposure,
                    "kelly_fraction": config.kelly_fraction,
                    "max_kelly_per_bet": config.max_kelly_per_bet,
                }
            }
            
            portfolio = PortfolioManagerAgent(
                AgentConfig(
                    name=f"portfolio_{config.name}",
                    config=portfolio_config
                ),
                self.event_bus
            )
            
            # Initialize with strategy's capital
            await portfolio.start()
            
            # Set initial bankroll
            portfolio.portfolio_state.total_bankroll = config.initial_capital
            portfolio.portfolio_state.peak_bankroll = config.initial_capital
            
            self._portfolios[config.name] = portfolio
            
            # Create allocation record
            allocation = StrategyAllocation(
                portfolio_id=config.name,
                strategy_id=config.name,
                allocated_capital=config.initial_capital,
                used_capital=0.0,
                available_capital=config.initial_capital,
                target_allocation_pct=config.max_allocation_pct,
                actual_allocation_pct=config.max_allocation_pct,
                last_rebalance=datetime.utcnow(),
            )
            self._allocations[f"{config.name}:{config.name}"] = allocation
            
            # Save to database
            await self._persist_allocation(allocation)
        
        # Update total allocated
        self._update_allocated_capital()
    
    async def register_strategy(self, config: StrategyConfig) -> StrategyConfig:
        """Register a new strategy configuration."""
        if config.name in self._strategies:
            raise ValueError(f"Strategy already exists: {config.name}")
        
        # Validate capital allocation
        total_allocated = sum(s.max_allocation_pct for s in self._strategies.values())
        if total_allocated + config.max_allocation_pct > 1.0:
            raise ValueError("Total allocation would exceed 100%")
        
        self._strategies[config.name] = config
        
        # Persist
        import json
        self._db.execute(
            "INSERT OR REPLACE INTO strategy_configs (id, name, strategy_type, config_json) VALUES (?, ?, ?, ?)",
            (config.name, config.name, config.strategy_type.value, json.dumps(config.__dict__, default=str))
        )
        self._db.commit()
        
        # Initialize portfolio for new strategy
        await self._initialize_portfolio_for_strategy(config)
        
        return config
    
    async def _initialize_portfolio_for_strategy(self, config: StrategyConfig) -> None:
        """Initialize portfolio for a newly registered strategy."""
        portfolio_config = {
            "risk_limits": {
                "max_drawdown_pct": config.max_drawdown_pct,
                "max_bankroll_pct_per_bet": config.max_bankroll_pct_per_bet,
                "max_bankroll_pct_per_sport": config.max_bankroll_pct_per_sport,
                "max_bankroll_pct_per_team": config.max_bankroll_pct_per_team,
                "max_correlation_exposure": config.max_correlation_exposure,
                "kelly_fraction": config.kelly_fraction,
                "max_kelly_per_bet": config.max_kelly_per_bet,
            }
        }
        
        portfolio = PortfolioManagerAgent(
            AgentConfig(
                name=f"portfolio_{config.name}",
                config=portfolio_config
            ),
            self.event_bus
        )
        
        await portfolio.start()
        portfolio.portfolio_state.total_bankroll = config.initial_capital
        portfolio.portfolio_state.peak_bankroll = config.initial_capital
        
        self._portfolios[config.name] = portfolio
        
        allocation = StrategyAllocation(
            portfolio_id=config.name,
            strategy_id=config.name,
            allocated_capital=config.initial_capital,
            used_capital=0.0,
            available_capital=config.initial_capital,
            target_allocation_pct=config.max_allocation_pct,
            actual_allocation_pct=config.max_allocation_pct,
            last_rebalance=datetime.utcnow(),
        )
        self._allocations[f"{config.name}:{config.name}"] = allocation
        await self._persist_allocation(allocation)
        
        self._update_allocated_capital()
    
    async def _persist_allocation(self, allocation: StrategyAllocation) -> None:
        """Persist allocation to database."""
        self._db.execute(
            """INSERT OR REPLACE INTO strategy_allocations
               (portfolio_id, strategy_id, allocated_capital, used_capital,
                available_capital, target_allocation_pct, actual_allocation_pct,
                last_rebalance, drift_pct)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (allocation.portfolio_id, allocation.strategy_id,
             allocation.allocated_capital, allocation.used_capital,
             allocation.available_capital, allocation.target_allocation_pct,
             allocation.actual_allocation_pct, allocation.last_rebalance.isoformat(),
             allocation.drift_pct)
        )
        self._db.commit()
    
    def _update_allocated_capital(self) -> None:
        """Update total allocated capital metric."""
        self.metrics["allocated_capital"] = sum(
            a.allocated_capital for a in self._allocations.values()
        )
        self.metrics["available_capital"] = self.global_config.total_capital - self.metrics["allocated_capital"]
        self.metrics["total_strategies"] = len(self._strategies)
        self.metrics["active_strategies"] = sum(1 for s in self._strategies.values() if s.initial_capital > 0)
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_bet_result(self, event: Event) -> None:
        """Handle bet result event."""
        data = event.data
        strategy_id = data.get("strategy_id") or data.get("metadata", {}).get("strategy_id")
        
        if strategy_id and strategy_id in self._portfolios:
            portfolio = self._portfolios[strategy_id]
            # Portfolio manager will handle the bet result
            pass
        
        # Update allocation
        await self._update_allocation_from_bet(data)
    
    async def _on_rebalance_request(self, event: Event) -> None:
        """Handle rebalance request."""
        await self._rebalance_all()
    
    async def _on_strategy_signal(self, event: Event) -> None:
        """Handle strategy signal event."""
        # Route signal to appropriate portfolio
        pass
    
    # ============================================================
    # Portfolio Management
    # ============================================================
    
    async def _update_allocation_from_bet(self, bet_data: Dict) -> None:
        """Update allocation tracking from bet result."""
        strategy_id = bet_data.get("strategy_id") or bet_data.get("metadata", {}).get("strategy_id")
        if not strategy_id:
            return
        
        allocation = self._allocations.get(f"{strategy_id}:{strategy_id}")
        if not allocation:
            return
        
        pnl = bet_data.get("pnl", 0)
        units = bet_data.get("units", 0)
        
        allocation.used_capital += abs(units) * 100  # Simplified
        allocation.available_capital = allocation.allocated_capital - allocation.used_capital
        allocation.actual_allocation_pct = allocation.used_capital / self.global_config.total_capital
        allocation.drift_pct = allocation.actual_allocation_pct - allocation.target_allocation_pct
        
        await self._persist_allocation(allocation)
    
    async def _update_snapshots(self) -> None:
        """Take snapshots of all portfolios."""
        for strategy_id, portfolio in self._portfolios.items():
            state = portfolio.portfolio_state
            
            snapshot = PortfolioSnapshot(
                portfolio_id=strategy_id,
                timestamp=datetime.utcnow(),
                total_capital=state.total_bankroll,
                available_capital=state.total_bankroll - state.current_exposure,
                invested_capital=state.current_exposure,
                unrealized_pnl=state.daily_pnl,
                realized_pnl=state.daily_pnl,  # Simplified
                total_pnl=state.daily_pnl,
                drawdown_pct=state.current_drawdown,
                max_drawdown_pct=state.max_drawdown,
                sharpe_ratio=0.0,  # Would calculate from history
                sortino_ratio=0.0,
                win_rate=0.0,
                open_positions=len(state.open_positions),
                open_orders=0,
            )
            
            self._snapshots[strategy_id].append(snapshot)
            
            # Persist snapshot
            import json
            self._db.execute(
                "INSERT INTO portfolio_snapshots (id, portfolio_id, timestamp, snapshot_json) VALUES (?, ?, ?, ?)",
                (f"snap_{strategy_id}_{datetime.utcnow().isoformat()}", strategy_id,
                 datetime.utcnow().isoformat(), json.dumps(snapshot.__dict__, default=str))
            )
            self._db.commit()
    
    async def _check_rebalance(self) -> None:
        """Check if any portfolio needs rebalancing."""
        for strategy_id, allocation in self._allocations.items():
            if abs(allocation.drift_pct) > self._strategies[strategy_id].rebalance_threshold_pct:
                await self._rebalance_strategy(strategy_id)
    
    async def _rebalance_all(self) -> None:
        """Rebalance all strategies."""
        for strategy_id in self._strategies.keys():
            await self._rebalance_strategy(strategy_id)
    
    async def _rebalance_strategy(self, strategy_id: str) -> bool:
        """Rebalance a single strategy to target allocation."""
        config = self._strategies.get(strategy_id)
        allocation = self._allocations.get(f"{strategy_id}:{strategy_id}")
        portfolio = self._portfolios.get(strategy_id)
        
        if not config or not allocation or not portfolio:
            return False
        
        target_capital = self.global_config.total_capital * config.max_allocation_pct
        current_capital = allocation.allocated_capital
        
        if abs(target_capital - current_capital) / target_capital < config.rebalance_threshold_pct:
            return False  # Within threshold
        
        # Calculate adjustment
        adjustment = target_capital - current_capital
        
        if adjustment > 0:
            # Need to add capital - check if available
            available = self.global_config.total_capital - self.metrics["allocated_capital"]
            if available >= adjustment:
                allocation.allocated_capital = target_capital
                portfolio.portfolio_state.total_bankroll = target_capital
            else:
                return False
        else:
            # Reduce capital - withdraw excess
            allocation.allocated_capital = target_capital
            portfolio.portfolio_state.total_bankroll = target_capital
        
        allocation.actual_allocation_pct = allocation.allocated_capital / self.global_config.total_capital
        allocation.drift_pct = 0.0
        allocation.last_rebalance = datetime.utcnow()
        
        await self._persist_allocation(allocation)
        
        send_agent_alert(
            self.config.name, "rebalance",
            f"Rebalanced {strategy_id}: ${current_capital:,.0f} -> ${target_capital:,.0f}",
            priority=2
        )
        
        return True
    
    async def _update_cross_portfolio_risk(self) -> None:
        """Update cross-portfolio risk metrics."""
        # Calculate correlation matrix
        self._cross_portfolio_risk.correlation_matrix = self._calculate_correlation_matrix()
        
        # Calculate exposures
        self._cross_portfolio_risk.sport_exposure = self._calculate_sport_exposure()
        self._cross_portfolio_risk.sector_exposure = self._calculate_sector_exposure()
        
        # Global drawdown
        total_capital = sum(p.portfolio_state.total_bankroll for p in self._portfolios.values())
        total_peak = sum(p.portfolio_state.peak_bankroll for p in self._portfolios.values())
        if total_peak > 0:
            self._cross_portfolio_risk.global_drawdown_pct = (total_peak - total_capital) / total_peak
        
        # VaR calculation (simplified)
        self._cross_portfolio_risk.var_95 = self._calculate_var(0.95)
        self._cross_portfolio_risk.var_99 = self._calculate_var(0.99)
        
        # Concentration risk
        self._cross_portfolio_risk.concentration_risk = self._calculate_concentration_risk()
        
        # Persist
        import json
        self._db.execute(
            "INSERT INTO cross_portfolio_risk (id, timestamp, risk_json) VALUES (?, ?, ?)",
            (f"risk_{datetime.utcnow().isoformat()}", datetime.utcnow().isoformat(),
             json.dumps(self._cross_portfolio_risk.__dict__, default=str))
        )
        self._db.commit()
    
    def _calculate_correlation_matrix(self) -> Dict[str, Dict[str, float]]:
        """Calculate correlation matrix between strategies."""
        # Simplified - would use actual returns
        strategies = list(self._strategies.keys())
        matrix = {}
        for s1 in strategies:
            matrix[s1] = {}
            for s2 in strategies:
                matrix[s1][s2] = 1.0 if s1 == s2 else 0.3  # Mock correlation
        return matrix
    
    def _calculate_sport_exposure(self) -> Dict[str, float]:
        """Calculate exposure by sport."""
        exposure = defaultdict(float)
        for portfolio in self._portfolios.values():
            for pos in portfolio.portfolio_state.open_positions.values():
                sport = pos.get("sport", "unknown")
                exposure[sport] += pos.get("units", 0)
        return dict(exposure)
    
    def _calculate_sector_exposure(self) -> Dict[str, float]:
        """Calculate exposure by sector/market type."""
        exposure = defaultdict(float)
        for portfolio in self._portfolios.values():
            for pos in portfolio.portfolio_state.open_positions.values():
                market = pos.get("market", "unknown")
                exposure[market] += pos.get("units", 0)
        return dict(exposure)
    
    def _calculate_var(self, confidence: float) -> float:
        """Calculate Value at Risk."""
        # Simplified - would use actual returns
        total_capital = sum(p.portfolio_state.total_bankroll for p in self._portfolios.values())
        return total_capital * 0.05  # Mock 5% VaR
    
    def _calculate_concentration_risk(self) -> float:
        """Calculate concentration risk (Herfindahl index)."""
        total = sum(a.allocated_capital for a in self._allocations.values())
        if total == 0:
            return 0.0
        
        hhi = sum((a.allocated_capital / total) ** 2 for a in self._allocations.values())
        return hhi  # 0 = diversified, 1 = concentrated
    
    # ============================================================
    # Strategy Lifecycle
    # ============================================================
    
    async def pause_strategy(self, strategy_id: str, reason: str = "Manual pause") -> bool:
        """Pause a strategy (stop accepting new bets)."""
        if strategy_id not in self._strategies:
            return False
        
        self._strategies[strategy_id].initial_capital = 0  # Mark as paused
        
        # Persist
        import json
        self._db.execute(
            "UPDATE strategy_configs SET config_json = ? WHERE id = ?",
            (json.dumps(self._strategies[strategy_id].__dict__, default=str), strategy_id)
        )
        self._db.commit()
        
        send_agent_alert(
            self.config.name, "strategy_paused",
            f"Strategy paused: {strategy_id} - {reason}",
            priority=2
        )
        
        return True
    
    async def resume_strategy(self, strategy_id: str, capital: float = None) -> bool:
        """Resume a paused strategy."""
        if strategy_id not in self._strategies:
            return False
        
        if capital is not None:
            self._strategies[strategy_id].initial_capital = capital
        
        # Re-initialize portfolio
        await self._initialize_portfolio_for_strategy(self._strategies[strategy_id])
        
        send_agent_alert(
            self.config.name, "strategy_resumed",
            f"Strategy resumed: {strategy_id}",
            priority=2
        )
        
        return True
    
    async def archive_strategy(self, strategy_id: str) -> bool:
        """Archive a strategy (stop and remove from active)."""
        if strategy_id not in self._strategies:
            return False
        
        # Stop portfolio
        if strategy_id in self._portfolios:
            await self._portfolios[strategy_id].stop()
            del self._portfolios[strategy_id]
        
        # Update status
        import json
        config = self._strategies[strategy_id]
        config.initial_capital = 0
        self._db.execute(
            "UPDATE strategy_configs SET status = 'archived', config_json = ? WHERE id = ?",
            (json.dumps(config.__dict__, default=str), strategy_id)
        )
        self._db.commit()
        
        # Remove from active
        del self._strategies[strategy_id]
        if f"{strategy_id}:{strategy_id}" in self._allocations:
            del self._allocations[f"{strategy_id}:{strategy_id}"]
        
        self._update_allocated_capital()
        
        send_agent_alert(
            self.config.name, "strategy_archived",
            f"Strategy archived: {strategy_id}",
            priority=2
        )
        
        return True
    
    # ============================================================
    # Performance Tracking
    # ============================================================
    
    async def _update_metrics(self) -> None:
        """Update portfolio metrics."""
        total_pnl = 0.0
        for portfolio in self._portfolios.values():
            total_pnl += portfolio.portfolio_state.daily_pnl
        
        self.metrics["total_pnl"] = total_pnl
        
        # Update performance history
        for strategy_id, portfolio in self._portfolios.items():
            self._performance_history[strategy_id].append({
                "timestamp": datetime.utcnow(),
                "bankroll": portfolio.portfolio_state.total_bankroll,
                "daily_pnl": portfolio.portfolio_state.daily_pnl,
                "drawdown": portfolio.portfolio_state.current_drawdown,
            })
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_strategy(self, strategy_id: str) -> Optional[StrategyConfig]:
        """Get strategy configuration."""
        return self._strategies.get(strategy_id)
    
    def get_all_strategies(self) -> List[StrategyConfig]:
        """Get all strategies."""
        return list(self._strategies.values())
    
    def get_portfolio(self, strategy_id: str) -> Optional[PortfolioManagerAgent]:
        """Get portfolio for a strategy."""
        return self._portfolios.get(strategy_id)
    
    def get_allocation(self, strategy_id: str) -> Optional[StrategyAllocation]:
        """Get allocation for a strategy."""
        return self._allocations.get(f"{strategy_id}:{strategy_id}")
    
    def get_all_allocations(self) -> Dict[str, StrategyAllocation]:
        """Get all allocations."""
        return self._allocations
    
    def get_portfolio_snapshot(self, strategy_id: str) -> Optional[PortfolioSnapshot]:
        """Get latest portfolio snapshot."""
        snapshots = self._snapshots.get(strategy_id)
        return snapshots[-1] if snapshots else None
    
    def get_all_snapshots(self) -> Dict[str, PortfolioSnapshot]:
        """Get latest snapshot for all strategies."""
        return {sid: snaps[-1] for sid, snaps in self._snapshots.items() if snaps}
    
    def get_cross_portfolio_risk(self) -> CrossPortfolioRisk:
        """Get cross-portfolio risk metrics."""
        return self._cross_portfolio_risk
    
    def get_strategy_performance(self, strategy_id: str, days: int = 30) -> Dict:
        """Get performance metrics for a strategy."""
        cutoff = datetime.utcnow() - timedelta(days=days)
        history = [h for h in self._performance_history.get(strategy_id, []) 
                  if h["timestamp"] > cutoff]
        
        if not history:
            return {"status": "no_data"}
        
        pnls = [h["daily_pnl"] for h in history]
        drawdowns = [h["drawdown"] for h in history]
        
        return {
            "strategy_id": strategy_id,
            "period_days": days,
            "total_pnl": sum(pnls),
            "avg_daily_pnl": statistics.mean(pnls) if pnls else 0,
            "pnl_volatility": statistics.stdev(pnls) if len(pnls) > 1 else 0,
            "max_drawdown": max(drawdowns) if drawdowns else 0,
            "avg_drawdown": statistics.mean(drawdowns) if drawdowns else 0,
            "win_rate": sum(1 for p in pnls if p > 0) / len(pnls) if pnls else 0,
            "sharpe_ratio": statistics.mean(pnls) / statistics.stdev(pnls) if len(pnls) > 1 and statistics.stdev(pnls) > 0 else 0,
            "data_points": len(history),
        }
    
    def get_global_summary(self) -> Dict:
        """Get global portfolio summary."""
        total_bankroll = sum(p.portfolio_state.total_bankroll for p in self._portfolios.values())
        total_peak = sum(p.portfolio_state.peak_bankroll for p in self._portfolios.values())
        
        return {
            "total_capital": self.global_config.total_capital,
            "allocated_capital": self.metrics["allocated_capital"],
            "available_capital": self.metrics["available_capital"],
            "current_bankroll": total_bankroll,
            "total_pnl": self.metrics["total_pnl"],
            "global_drawdown_pct": (total_peak - total_bankroll) / total_peak if total_peak > 0 else 0,
            "active_strategies": self.metrics["active_strategies"],
            "total_strategies": self.metrics["total_strategies"],
            "cross_portfolio_risk": {
                "global_drawdown": self._cross_portfolio_risk.global_drawdown_pct,
                "concentration_risk": self._cross_portfolio_risk.concentration_risk,
                "var_95": self._cross_portfolio_risk.var_95,
                "var_99": self._cross_portfolio_risk.var_99,
                "sport_exposure": self._cross_portfolio_risk.sport_exposure,
            },
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent metrics."""
        return self.metrics.copy()


# ============================================================
# Convenience
# ============================================================

async def create_multi_portfolio_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> MultiPortfolioAgent:
    """Create and start multi-portfolio agent."""
    agent_config = AgentConfig(
        name="multi_portfolio",
        interval_seconds=300,  # 5 minutes
        config=config or {}
    )
    agent = MultiPortfolioAgent(agent_config, event_bus)
    await agent.start()
    return agent