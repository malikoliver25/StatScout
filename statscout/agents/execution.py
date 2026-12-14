"""
ExecutionAgent - Converts portfolio allocations into actual bets with line shopping, timing, and slippage control.

Subscribes to portfolio.allocation, places bets across configured books, tracks fills, manages order lifecycle.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import uuid

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class TimeInForce(str, Enum):
    DAY = "day"
    GTC = "gtc"          # Good till cancelled
    IOC = "ioc"          # Immediate or cancel
    FOK = "fok"          # Fill or kill


@dataclass
class ExecutionOrder:
    """Order to be executed."""
    order_id: str
    event_id: str
    market: str
    side: str
    bet_type: str              # pick, prop, parlay, sgp
    stake_units: float
    target_price: float        # American odds
    target_point: Optional[float] = None
    order_type: OrderType = OrderType.LIMIT
    time_in_force: TimeInForce = TimeInForce.DAY
    max_slippage_pct: float = 0.02  # 2% max slippage
    books: List[str] = field(default_factory=list)  # preferred books
    status: OrderStatus = OrderStatus.PENDING
    filled_units: float = 0.0
    avg_fill_price: float = 0.0
    fills: List[Dict] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None


@dataclass
class Fill:
    """Order fill record."""
    fill_id: str
    order_id: str
    book: str
    price: float
    point: Optional[float]
    units: float
    timestamp: datetime
    fees: float = 0.0


class ExecutionAgent(BaseAgent):
    """
    Executes portfolio allocations as actual bets.
    
    Features:
    - Line shopping across multiple books
    - Smart order routing (best price, liquidity)
    - Slippage control with configurable limits
    - Partial fill handling
    - Order lifecycle management (pending → submitted → filled/partial/rejected)
    - Retry logic for partial fills
    - Expiration handling
    - Fill tracking and reporting
    
    Subscribes to:
    - portfolio.allocation (final allocations with stakes)
    - odds.updated (for line shopping)
    - regime.change (adjust execution params)
    
    Publishes:
    - execution.order_submitted
    - execution.fill
    - execution.order_filled
    - execution.order_rejected
    - execution.order_expired
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._cfg = None
        self._active_orders: Dict[str, ExecutionOrder] = {}
        self._book_clients: Dict[str, Any] = {}  # broker clients
        self._current_regime = "normal"
        self._execution_params = {}
        
    async def _on_start(self) -> None:
        """Initialize execution agent."""
        self.event_bus.subscribe("portfolio.allocation", self._on_portfolio_allocation)
        self.event_bus.subscribe("odds.updated", self._on_odds_updated)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("order.fill", self._on_order_fill)
        self.event_bus.subscribe("order.status", self._on_order_status)
        
        # Initialize book clients
        await self._init_book_clients()
        
        # Start order management loop
        asyncio.create_task(self._order_management_loop())
        
        print("[Execution] Agent started")
    
    async def _on_portfolio_allocation(self, event: Event) -> None:
        """Receive portfolio allocation and create execution orders."""
        data = event.data
        allocation = data.get("allocation", {})
        positions = allocation.get("positions", [])
        run_id = data.get("run_id", "")
        
        if not positions:
            return
        
        print(f"[Execution] Received allocation: {len(positions)} positions")
        
        for pos in positions:
            order = self._create_order_from_position(pos, run_id)
            if order:
                self._active_orders[order.order_id] = order
                await self._submit_order(order)
        
        print(f"[Execution] Submitted {len([o for o in self._active_orders.values() if o.run_id == run_id])} orders")
    
    def _create_order_from_position(self, pos: Dict, run_id: str) -> Optional[ExecutionOrder]:
        """Create execution order from portfolio position."""
        try:
            event_id = pos.get("event_id", "")
            market = pos.get("market", "")
            side = pos.get("side", "")
            stake = pos.get("stake_units", 0)
            bet_type = pos.get("bet_type", "pick")
            
            if stake <= 0:
                return None
            
            # Get target price from database (entry_price)
            if self._db:
                row = self._db.execute("""
                    SELECT entry_price, entry_point FROM picks WHERE event_id=? AND market=? AND outcome=?
                    UNION ALL
                    SELECT price, point FROM prop_picks WHERE event_id=? AND market=? AND side=?
                """, (event_id, market, side, event_id, market, side)).fetchone()
                
                if row:
                    target_price = row['entry_price'] or row['price'] or -110
                    target_point = row['entry_point'] or row['point']
                else:
                    target_price = -110
                    target_point = pos.get("entry_point")
            else:
                target_price = -110
                target_point = pos.get("entry_point")
            
            order = ExecutionOrder(
                order_id=f"exec_{uuid.uuid4().hex[:12]}",
                event_id=event_id,
                market=market,
                side=side,
                bet_type=bet_type,
                stake_units=stake,
                target_price=target_price,
                target_point=target_point,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                max_slippage_pct=self._execution_params.get("max_slippage_pct", 0.02),
                books=self._execution_params.get("preferred_books", ["fanduel", "draftkings", "betmgm", "caesars", "betrivers"]),
            )
            
            # Set expiration based on game time
            if self._db:
                game_row = self._db.execute("SELECT commence_time FROM picks WHERE event_id=?", (event_id,)).fetchone()
                if game_row and game_row['commence_time']:
                    try:
                        commence = datetime.fromisoformat(game_row['commence_time'].replace('Z', '+00:00'))
                        order.expires_at = commence - timedelta(minutes=30)  # Expire 30 min before game
                    except:
                        order.expires_at = datetime.now() + timedelta(hours=24)
            
            return order
            
        except Exception as e:
            print(f"[Execution] Error creating order: {e}")
            return None
    
    async def _submit_order(self, order: ExecutionOrder) -> None:
        """Submit order to best available book."""
        try:
            order.status = OrderStatus.SUBMITTED
            order.updated_at = datetime.now()
            
            # Line shopping: find best price across books
            best_book, best_price, best_point = await self._find_best_price(order)
            
            if not best_book:
                order.status = OrderStatus.REJECTED
                await self._publish_order_rejected(order, "No book available")
                return
            
            # Check slippage
            slippage = abs(best_price - order.target_price) / max(abs(order.target_price), 100)
            if slippage > order.max_slippage_pct:
                order.status = OrderStatus.REJECTED
                await self._publish_order_rejected(order, f"Slippage {slippage:.1%} exceeds limit {order.max_slippage_pct:.1%}")
                return
            
            # Place order with book
            fill = await self._place_order_with_book(order, best_book, best_price, best_point)
            
            if fill:
                order.fills.append(fill)
                order.filled_units += fill["units"]
                order.avg_fill_price = (
                    (order.avg_fill_price * (order.filled_units - fill["units"]) + 
                     fill["price"] * fill["units"]) / order.filled_units
                )
                
                if order.filled_units >= order.stake_units:
                    order.status = OrderStatus.FILLED
                    await self._publish_order_filled(order)
                else:
                    order.status = OrderStatus.PARTIAL
                    await self._publish_order_fill(fill, order)
            else:
                order.status = OrderStatus.REJECTED
                await self._publish_order_rejected(order, "Book rejected order")
            
            order.updated_at = datetime.now()
            
        except Exception as e:
            print(f"[Execution] Order submission error: {e}")
            order.status = OrderStatus.REJECTED
            await self._publish_order_rejected(order, str(e))
    
    async def _find_best_price(self, order: ExecutionOrder) -> Tuple[Optional[str], Optional[float], Optional[float]]:
        """Line shopping: find best price across books."""
        # This would query live odds from each book
        # For now, use database snapshots
        if not self._db:
            return None, None, None
        
        try:
            rows = self._db.execute("""
                SELECT book, price, point FROM odds_snapshots
                WHERE event_id=? AND market=? AND outcome=?
                AND ts >= datetime('now', '-10 minutes')
                ORDER BY 
                    CASE WHEN ?='home' OR ?='over' THEN -price ELSE price END DESC
                LIMIT 5
            """, (order.event_id, order.market, order.side, order.side, order.side)).fetchall()
            
            if not rows:
                return None, None, None
            
            # Filter by preferred books
            preferred = {b: i for i, b in enumerate(order.books)}
            best = None
            best_rank = 999
            
            for row in rows:
                book = row['book']
                rank = preferred.get(book, 999)
                if rank < best_rank:
                    best = row
                    best_rank = rank
            
            if best:
                return best['book'], best['price'], best['point']
            
            return None, None, None
            
        except Exception as e:
            print(f"[Execution] Line shopping error: {e}")
            return None, None, None
    
    async def _place_order_with_book(self, order: ExecutionOrder, book: str, price: float, point: Optional[float]) -> Optional[Dict]:
        """Place order with specific book."""
        # This would call actual book API
        # For now, simulate fill
        try:
            # In production: call book API
            # response = await self._book_clients[book].place_order(...)
            
            # Simulate fill
            fill = {
                "fill_id": f"fill_{uuid.uuid4().hex[:8]}",
                "order_id": order.order_id,
                "book": book,
                "price": price,
                "point": point,
                "units": order.stake_units,
                "timestamp": datetime.now().isoformat(),
                "fees": 0.0,
            }
            
            return fill
            
        except Exception as e:
            print(f"[Execution] Place order error: {e}")
            return None
    
    async def _order_management_loop(self) -> None:
        """Manage active orders: retry partials, expire old, etc."""
        while self.state.status == "running":
            try:
                await self._manage_active_orders()
            except Exception as e:
                print(f"[Execution] Order management error: {e}")
            await asyncio.sleep(30)  # Check every 30 seconds
    
    async def _manage_active_orders(self) -> None:
        """Check active orders for timeouts, partials, expirations."""
        now = datetime.now()
        
        for order_id, order in list(self._active_orders.items()):
            # Expire old orders
            if order.expires_at and now > order.expires_at:
                if order.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL):
                    order.status = OrderStatus.EXPIRED
                    await self._publish_order_expired(order)
                    del self._active_orders[order_id]
                    continue
            
            # Retry partial fills
            if order.status == OrderStatus.PARTIAL:
                remaining = order.stake_units - order.filled_units
                if remaining > 0.01:
                    # Try to fill remaining
                    await self._retry_partial_fill(order)
            
            # Remove filled orders after delay
            if order.status == OrderStatus.FILLED:
                if (now - order.updated_at).total_seconds() > 300:  # 5 min
                    del self._active_orders[order_id]
    
    async def _retry_partial_fill(self, order: ExecutionOrder) -> None:
        """Retry filling remaining units for partial order."""
        remaining = order.stake_units - order.filled_units
        if remaining <= 0.01:
            return
        
        # Create new order for remaining
        retry_order = ExecutionOrder(
            order_id=f"{order.order_id}_retry",
            event_id=order.event_id,
            market=order.market,
            side=order.side,
            bet_type=order.bet_type,
            stake_units=order.stake_units - order.filled_units,
            target_price=order.target_price,
            target_point=order.target_point,
            order_type=order.order_type,
            time_in_force=order.time_in_force,
            max_slippage_pct=order.max_slippage_pct,
            books=order.books,
        )
        
        self._active_orders[retry_order.order_id] = retry_order
        await self._submit_order(retry_order)
    
    async def _publish_order_filled(self, order: ExecutionOrder) -> None:
        """Publish order filled event."""
        await self.event_bus.publish("execution.order_filled", {
            "order_id": order.order_id,
            "event_id": order.event_id,
            "market": order.market,
            "side": order.side,
            "bet_type": order.bet_type,
            "stake_units": order.stake_units,
            "filled_units": order.filled_units,
            "avg_fill_price": order.avg_fill_price,
            "fills": order.fills,
            "timestamp": datetime.now().isoformat()
        })
    
    async def _publish_order_fill(self, fill: Dict, order: ExecutionOrder) -> None:
        """Publish partial fill event."""
        await self.event_bus.publish("execution.fill", {
            "fill_id": fill["fill_id"],
            "order_id": order.order_id,
            "event_id": order.event_id,
            "market": order.market,
            "side": order.side,
            "book": fill["book"],
            "price": fill["price"],
            "point": fill["point"],
            "units": fill["units"],
            "timestamp": fill["timestamp"]
        })
    
    async def _publish_order_rejected(self, order: ExecutionOrder, reason: str) -> None:
        """Publish order rejected event."""
        await self.event_bus.publish("execution.order_rejected", {
            "order_id": order.order_id,
            "event_id": order.event_id,
            "market": order.market,
            "side": order.side,
            "reason": reason,
            "timestamp": datetime.now().isoformat()
        })
    
    async def _publish_order_expired(self, order: ExecutionOrder) -> None:
        """Publish order expired event."""
        await self.event_bus.publish("execution.order_expired", {
            "order_id": order.order_id,
            "event_id": order.event_id,
            "market": order.market,
            "side": order.side,
            "filled_units": order.filled_units,
            "timestamp": datetime.now().isoformat()
        })
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Handle odds updates for line shopping."""
        pass
    
    async def _on_regime_change(self, event: Event) -> None:
        """Adjust execution params based on regime."""
        regime = event.data.get("regime", "normal")
        self._current_regime = regime
        
        regime_params = {
            "crisis": {"max_slippage_pct": 0.01, "preferred_books": ["fanduel", "draftkings"]},
            "high_vol": {"max_slippage_pct": 0.015, "preferred_books": ["fanduel", "draftkings", "betmgm"]},
            "low_vol": {"max_slippage_pct": 0.03, "preferred_books": ["fanduel", "draftkings", "betmgm", "caesars", "betrivers", "espnbet"]},
            "trending": {"max_slippage_pct": 0.02, "preferred_books": ["fanduel", "draftkings", "betmgm"]},
            "mean_reverting": {"max_slippage_pct": 0.02, "preferred_books": ["fanduel", "draftkings"]},
            "normal": {"max_slippage_pct": 0.02, "preferred_books": ["fanduel", "draftkings", "betmgm", "caesars", "betrivers"]},
        }
        
        self._execution_params = regime_params.get(regime, regime_params["normal"])
        print(f"[Execution] Updated params for {regime} regime")
    
    async def _on_regime_adjustments(self, event: Event) -> None:
        """Receive regime adjustments."""
        pass
    
    async def _on_order_fill(self, event: Event) -> None:
        """Handle fill from book."""
        pass
    
    async def _on_order_status(self, event: Event) -> None:
        """Handle order status update from book."""
        pass
    
    async def _init_book_clients(self) -> None:
        """Initialize book API clients."""
        # In production: initialize actual book API clients
        # self._book_clients["fanduel"] = FanDuelClient(...)
        pass
    
    async def _on_start(self) -> None:
        """Initialize execution agent."""
        self.event_bus.subscribe("portfolio.allocation", self._on_portfolio_allocation)
        self.event_bus.subscribe("odds.updated", self._on_odds_updated)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("order.fill", self._on_order_fill)
        self.event_bus.subscribe("order.status", self._on_order_status)
        
        await self._init_book_clients()
        asyncio.create_task(self._order_management_loop())
        print("[Execution] Agent started")


async def create_execution_agent(config: AgentConfig = None, event_bus: EventBus = None) -> ExecutionAgent:
    """Factory function to create and start ExecutionAgent."""
    if config is None:
        config = AgentConfig(name="execution", enabled=True, interval_seconds=0)
    agent = ExecutionAgent(config, event_bus)
    await agent.start()
    return agent