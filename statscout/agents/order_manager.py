"""
Order Management System for StatScout.

Handles smart routing, partial fills, cancel/replace, retry logic,
fill tracking, and order lifecycle management.
"""
import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable

from statscout.core.protocols import (
    BrokerAdapter, Order, OrderResult, OrderStatus, Fill, Position
)
from statscout.agents.broker_adapter import create_broker_adapter, get_broker_adapter
from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class OrderType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class TimeInForce(str, Enum):
    GTC = "GTC"      # Good Till Cancelled
    IOC = "IOC"      # Immediate Or Cancel
    FOK = "FOK"      # Fill Or Kill
    DAY = "DAY"      # Day order
    GTD = "GTD"      # Good Till Date


class OrderPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class OrderRequest:
    """Internal order request with metadata."""
    order: Order
    priority: OrderPriority = OrderPriority.NORMAL
    max_retries: int = 3
    retry_delay: float = 1.0
    smart_routing: bool = True
    parent_order_id: Optional[str] = None  # For child orders (partial fills)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderState:
    """Complete order state tracking."""
    request: OrderRequest
    broker: str
    broker_order_id: Optional[str] = None
    status: OrderStatus = OrderStatus.PENDING
    fills: List[Fill] = field(default_factory=list)
    total_filled: float = 0.0
    avg_fill_price: Optional[int] = None
    remaining_size: float = 0.0
    retry_count: int = 0
    last_error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None


class SmartRouter:
    """Smart order routing across multiple brokers."""
    
    def __init__(self, brokers: Dict[str, BrokerAdapter]):
        self.brokers = brokers
        self._broker_health: Dict[str, bool] = {name: True for name in brokers}
        self._broker_latency: Dict[str, float] = {name: 0.0 for name in brokers}
        self._broker_fill_rates: Dict[str, float] = {name: 1.0 for name in brokers}
    
    def select_broker(self, order: Order, available_brokers: List[str] = None) -> Optional[str]:
        """Select best broker for order."""
        candidates = available_brokers or [name for name, healthy in self._broker_health.items() if healthy]
        
        if not candidates:
            return None
        
        if len(candidates) == 1:
            return candidates[0]
        
        # Score brokers by: health, latency, fill rate, price
        best = None
        best_score = -1
        
        for name in candidates:
            if name not in self.brokers:
                continue
            
            score = 0
            # Health
            score += 10 if self._broker_health.get(name, False) else 0
            # Latency (lower is better)
            latency = self._broker_latency.get(name, 1.0)
            score += max(0, 5 - latency * 10)
            # Fill rate
            score += self._broker_fill_rates.get(name, 1.0) * 5
            
            if score > best_score:
                best_score = score
                best = name
        
        return best
    
    def record_latency(self, broker: str, latency: float) -> None:
        """Record broker latency."""
        self._broker_latency[broker] = 0.9 * self._broker_latency.get(broker, 0) + 0.1 * latency
    
    def record_fill(self, broker: str, filled: bool) -> None:
        """Record fill rate."""
        current = self._broker_fill_rates.get(broker, 1.0)
        self._broker_fill_rates[broker] = 0.95 * current + 0.05 * (1.0 if filled else 0.0)
    
    def set_health(self, broker: str, healthy: bool) -> None:
        """Set broker health status."""
        self._broker_health[broker] = healthy


class OrderManagerAgent(BaseAgent):
    """
    Order Management System Agent.
    
    Responsibilities:
    - Order lifecycle management (create, route, track, retry)
    - Smart routing across multiple brokers
    - Partial fill handling
    - Cancel/replace logic
    - Retry with exponential backoff
    - Fill tracking and reconciliation
    - Order expiration handling
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.om_config = config.config.get("order_manager", {})
        
        # Brokers
        self.brokers: Dict[str, BrokerAdapter] = {}
        self.router = None
        
        # Order tracking
        self._orders: Dict[str, OrderState] = {}
        self._pending_requests: asyncio.Queue = asyncio.Queue()
        self._processing = False
        
        # Configuration
        self.max_concurrent_orders = self.om_config.get("max_concurrent_orders", 50)
        self.retry_base_delay = self.om_config.get("retry_base_delay", 1.0)
        self.max_retry_delay = self.om_config.get("max_retry_delay", 60.0)
        self.order_timeout = self.om_config.get("order_timeout_seconds", 300)
        self.enable_smart_routing = self.om_config.get("enable_smart_routing", True)
        
        # Default brokers
        self.default_brokers = self.om_config.get("default_brokers", ["pinnacle"])
        self.broker_configs = self.om_config.get("broker_configs", {})
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "orders_placed": 0,
            "orders_filled": 0,
            "orders_rejected": 0,
            "orders_cancelled": 0,
            "partial_fills": 0,
            "retries": 0,
        }
    
    async def _on_start(self) -> None:
        """Initialize order manager."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Initialize brokers
        for broker_name in self.default_brokers:
            config = self.broker_configs.get(broker_name, {})
            config["dry_run"] = self.om_config.get("dry_run", True)
            adapter = create_broker_adapter(broker_name, config)
            # Test connection with a minimal valid order
            test_order = Order(
                id="test_connection",
                event_id="test",
                sport="test",
                market="test",
                side="test",
                line=0.0,
                price=-110,
                size=0.0,
                order_type="limit",
                time_in_force="DAY",
                broker=broker_name,
                metadata={}
            )
            await adapter.place_order(test_order)  # Test connection with minimal valid order
            self.brokers[broker_name] = adapter
        
        self.router = SmartRouter(self.brokers)
        
        # Initialize order tracking tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS order_requests (
                id TEXT PRIMARY KEY,
                request_json TEXT NOT NULL,
                state_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Start processing loop
        self._processing = True
        asyncio.create_task(self._process_orders())
        asyncio.create_task(self._monitor_orders())
        asyncio.create_task(self._health_check_loop())
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("order.request", self._on_order_request)
            self.event_bus.subscribe("order.cancel", self._on_cancel_request)
            self.event_bus.subscribe("order.replace", self._on_replace_request)
            self.event_bus.subscribe("bets_ready", self._on_bets_ready)
            self.event_bus.subscribe("portfolio.rebalance", self._on_rebalance)
        
        send_agent_alert(
            self.config.name, "started",
            f"Order Manager started with brokers: {list(self.brokers.keys())}",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        """Stop order manager."""
        self._processing = False
        
        # Cancel all pending orders
        for order_id, state in self._orders.items():
            if state.status in [OrderStatus.PENDING, OrderStatus.PARTIAL]:
                await self._cancel_order_internal(order_id, "Manager stopping")
        
        send_agent_alert(
            self.config.name, "stopped",
            "Order Manager stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        await self._cleanup_expired_orders()
        await self._reconcile_fills()
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_order_request(self, event: Event) -> None:
        """Handle new order request."""
        request_data = event.data
        order = Order(**request_data["order"])
        request = OrderRequest(
            order=order,
            priority=OrderPriority(request_data.get("priority", "normal")),
            max_retries=request_data.get("max_retries", 3),
            smart_routing=request_data.get("smart_routing", True),
            metadata=request_data.get("metadata", {})
        )
        await self._pending_requests.put(request)
    
    async def _on_cancel_request(self, event: Event) -> None:
        """Handle cancel request."""
        order_id = event.data.get("order_id")
        reason = event.data.get("reason", "Manual cancel")
        if order_id:
            await self._cancel_order_internal(order_id, reason)
    
    async def _on_replace_request(self, event: Event) -> None:
        """Handle replace request."""
        order_id = event.data.get("order_id")
        new_order = Order(**event.data["order"])
        if order_id:
            await self._replace_order_internal(order_id, new_order)
    
    async def _on_bets_ready(self, event: Event) -> None:
        """Handle sized bets from Portfolio Manager."""
        bets = event.data.get("bets", [])
        for bet in bets:
            order = Order(
                id=str(uuid.uuid4()),
                event_id=bet["pick"]["event_id"],
                sport=bet["pick"]["sport"],
                market=bet["pick"]["market"],
                side=bet["pick"]["side"],
                line=bet["pick"]["line"],
                price=bet["pick"]["price"],
                size=bet["final_units"],
                order_type="limit",
                time_in_force="GTC",
                broker=self.default_brokers[0] if self.default_brokers else "pinnacle",
                metadata={
                    "pick_id": bet["pick"].get("id"),
                    "kelly_units": bet.get("kelly_units"),
                    "risk_score": bet.get("risk_score"),
                    "portfolio_sized": True
                }
            )
            
            request = OrderRequest(
                order=order,
                priority=OrderPriority.HIGH,
                smart_routing=True,
                metadata={"source": "portfolio_manager"}
            )
            await self._pending_requests.put(request)
    
    async def _on_rebalance(self, event: Event) -> None:
        """Handle portfolio rebalance request."""
        # Generate orders to rebalance portfolio
        pass
    
    # ============================================================
    # Order Processing Loop
    # ============================================================
    
    async def _process_orders(self) -> None:
        """Main order processing loop."""
        while self._processing:
            try:
                # Wait for request with timeout
                request = await asyncio.wait_for(
                    self._pending_requests.get(),
                    timeout=1.0
                )
                
                # Check concurrency limit
                active = sum(1 for s in self._orders.values() 
                           if s.status in [OrderStatus.PENDING, OrderStatus.PARTIAL])
                if active >= self.max_concurrent_orders:
                    # Re-queue with delay
                    await asyncio.sleep(0.5)
                    await self._pending_requests.put(request)
                    continue
                
                # Process order
                asyncio.create_task(self._execute_order(request))
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"Error processing order: {e}")
    
    async def _execute_order(self, request: OrderRequest) -> None:
        """Execute a single order request."""
        order = request.order
        order_id = order.id
        
        # Create order state
        state = OrderState(
            request=request,
            broker=request.smart_routing and "auto" or order.broker,
            remaining_size=order.size
        )
        self._orders[order_id] = state
        
        # Store in database
        self._store_order_state(order_id, state)
        
        # Select broker
        if request.smart_routing and self.router:
            broker_name = self.router.select_broker(order, list(self.brokers.keys()))
        else:
            broker_name = order.broker
        
        if not broker_name or broker_name not in self.brokers:
            state.status = OrderStatus.REJECTED
            state.last_error = f"Broker not available: {broker_name}"
            self._store_order_state(order_id, state)
            self._notify_order_update(order_id, state)
            self.metrics["orders_rejected"] += 1
            return
        
        broker = self.brokers[broker_name]
        state.broker = broker_name
        
        # Retry loop
        while request.retry_count <= request.max_retries:
            try:
                start_time = datetime.utcnow()
                
                # Place order
                result = await broker.place_order(order)
                
                latency = (datetime.utcnow() - start_time).total_seconds()
                if self.router:
                    self.router.record_latency(broker_name, latency)
                
                if result.status == OrderStatus.FILLED:
                    await self._handle_fill(order_id, state, result, broker_name)
                    self.metrics["orders_filled"] += 1
                    break
                
                elif result.status == OrderStatus.PARTIAL:
                    await self._handle_partial_fill(order_id, state, result, broker_name)
                    # Continue loop for remaining size
                    order.size = state.remaining_size
                    if state.remaining_size <= 0:
                        break
                    continue
                
                elif result.status == OrderStatus.REJECTED:
                    # Try next broker if smart routing
                    if request.smart_routing and self.router:
                        alt_broker = self.router.select_broker(
                            order, [b for b in self.brokers if b != broker_name]
                        )
                        if alt_broker:
                            broker_name = alt_broker
                            broker = self.brokers[broker_name]
                            state.broker = broker_name
                            request.retry_count += 1
                            self.metrics["retries"] += 1
                            await asyncio.sleep(self._calculate_retry_delay(request.retry_count))
                            continue
                    
                    state.status = OrderStatus.REJECTED
                    state.last_error = result.error_message
                    self.metrics["orders_rejected"] += 1
                    break
                
                else:  # PENDING - wait and check
                    state.broker_order_id = result.broker_order_id
                    state.status = OrderStatus.PENDING
                    self._store_order_state(order_id, state)
                    await asyncio.sleep(1)  # Brief wait before status check
                    continue
                    
            except Exception as e:
                state.last_error = str(e)
                request.retry_count += 1
                self.metrics["retries"] += 1
                
                if request.retry_count <= request.max_retries:
                    delay = self._calculate_retry_delay(request.retry_count)
                    await asyncio.sleep(delay)
                    continue
                else:
                    state.status = OrderStatus.REJECTED
                    self.metrics["orders_rejected"] += 1
                    break
        
        self._store_order_state(order_id, state)
        self._notify_order_update(order_id, state)
        self.metrics["orders_placed"] += 1
    
    async def _handle_fill(self, order_id: str, state: OrderState, 
                          result: OrderResult, broker_name: str) -> None:
        """Handle complete fill."""
        state.status = OrderStatus.FILLED
        state.total_filled = result.filled_size
        state.avg_fill_price = result.avg_fill_price
        state.remaining_size = 0
        state.completed_at = datetime.utcnow()
        
        # Create fill record
        fill = Fill(
            id=f"fill_{uuid.uuid4().hex[:12]}",
            order_id=order_id,
            size=result.filled_size,
            price=result.avg_fill_price or order.price,
            timestamp=datetime.utcnow(),
            fee=result.filled_size * 0.001,
            broker_fill_id=result.broker_order_id
        )
        state.fills.append(fill)
        
        if self.router:
            self.router.record_fill(broker_name, True)
        
        # Publish fill event
        await self._publish_fill_event(order_id, fill, state)
    
    async def _handle_partial_fill(self, order_id: str, state: OrderState,
                                  result: OrderResult, broker_name: str) -> None:
        """Handle partial fill."""
        state.status = OrderStatus.PARTIAL
        state.total_filled += result.filled_size
        state.remaining_size = state.request.order.size - state.total_filled
        
        # Update avg fill price
        if state.avg_fill_price is None:
            state.avg_fill_price = result.avg_fill_price
        else:
            # Weighted average
            total = state.total_filled
            state.avg_fill_price = int(
                (state.avg_fill_price * (total - result.filled_size) + 
                 result.avg_fill_price * result.filled_size) / total
            )
        
        # Create fill record
        fill = Fill(
            id=f"fill_{uuid.uuid4().hex[:12]}",
            order_id=order_id,
            size=result.filled_size,
            price=result.avg_fill_price or order.price,
            timestamp=datetime.utcnow(),
            fee=result.filled_size * 0.001,
            broker_fill_id=result.broker_order_id
        )
        state.fills.append(fill)
        
        self.metrics["partial_fills"] += 1
        
        if self.router:
            self.router.record_fill(broker_name, True)
        
        # Publish partial fill event
        await self._publish_fill_event(order_id, fill, state)
        
        # Update original order for remaining
        state.request.order.size = state.remaining_size
    
    async def _cancel_order_internal(self, order_id: str, reason: str) -> bool:
        """Internal cancel order."""
        state = self._orders.get(order_id)
        if not state:
            return False
        
        if state.status not in [OrderStatus.PENDING, OrderStatus.PARTIAL]:
            return False
        
        broker = self.brokers.get(state.broker)
        if broker and state.broker_order_id:
            success = await broker.cancel_order(state.broker_order_id)
            if success:
                state.status = OrderStatus.CANCELLED
                state.completed_at = datetime.utcnow()
                state.last_error = reason
                self._store_order_state(order_id, state)
                self.metrics["orders_cancelled"] += 1
                self._notify_order_update(order_id, state)
                return True
        
        return False
    
    async def _replace_order_internal(self, order_id: str, new_order: Order) -> bool:
        """Internal replace order."""
        await self._cancel_order_internal(order_id, "Replaced")
        new_order.id = order_id
        request = OrderRequest(order=new_order, smart_routing=True)
        await self._pending_requests.put(request)
        return True
    
    # ============================================================
    # Monitoring & Maintenance
    # ============================================================
    
    async def _monitor_orders(self) -> None:
        """Monitor pending orders for timeouts."""
        while self._processing:
            await asyncio.sleep(10)
            
            for order_id, state in list(self._orders.items()):
                if state.status not in [OrderStatus.PENDING, OrderStatus.PARTIAL]:
                    continue
                
                # Check timeout
                elapsed = (datetime.utcnow() - state.created_at).total_seconds()
                if elapsed > self.order_timeout:
                    await self._cancel_order_internal(order_id, "Order timeout")
                    continue
                
                # Check order status with broker
                if state.broker_order_id and state.broker in self.brokers:
                    broker = self.brokers[state.broker]
                    try:
                        status = await broker.get_order_status(state.broker_order_id)
                        if status != state.status:
                            state.status = status
                            self._store_order_state(order_id, state)
                            self._notify_order_update(order_id, state)
                    except Exception:
                        pass
    
    async def _health_check_loop(self) -> None:
        """Periodic health checks on brokers."""
        while self._processing:
            await asyncio.sleep(60)
            
            for name, broker in self.brokers.items():
                try:
                    healthy = await broker.health_check()
                    if self.router:
                        self.router.set_health(name, healthy)
                except Exception:
                    if self.router:
                        self.router.set_health(name, False)
    
    async def _cleanup_expired_orders(self) -> None:
        """Clean up old completed orders."""
        cutoff = datetime.utcnow() - timedelta(days=7)
        to_remove = []
        
        for order_id, state in self._orders.items():
            if state.completed_at and state.completed_at < cutoff:
                to_remove.append(order_id)
        
        for order_id in to_remove:
            del self._orders[order_id]
    
    async def _reconcile_fills(self) -> None:
        """Reconcile fills with broker."""
        for name, broker in self.brokers.items():
            try:
                fills = await broker.get_fills(since=datetime.utcnow() - timedelta(hours=24))
                # Compare with local fills, reconcile differences
            except Exception:
                pass
    
    # ============================================================
    # Helpers
    # ============================================================
    
    def _calculate_retry_delay(self, retry_count: int) -> float:
        """Exponential backoff with jitter."""
        delay = min(self.retry_base_delay * (2 ** (retry_count - 1)), self.max_retry_delay)
        import random
        return delay * (0.5 + random.random())  # Add jitter
    
    def _store_order_state(self, order_id: str, state: OrderState) -> None:
        """Store order state in database."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO order_requests 
               (id, request_json, state_json) VALUES (?, ?, ?)""",
            (order_id, 
             json.dumps(state.request.order.__dict__, default=str),
             json.dumps({
                 "broker": state.broker,
                 "broker_order_id": state.broker_order_id,
                 "status": state.status.value,
                 "fills": [f.__dict__ for f in state.fills],
                 "total_filled": state.total_filled,
                 "avg_fill_price": state.avg_fill_price,
                 "remaining_size": state.remaining_size,
                 "retry_count": state.retry_count,
                 "last_error": state.last_error,
                 "created_at": state.created_at.isoformat(),
                 "updated_at": datetime.utcnow().isoformat(),
                 "completed_at": state.completed_at.isoformat() if state.completed_at else None,
             }, default=str))
        )
        self._db.commit()
    
    def _notify_order_update(self, order_id: str, state: OrderState) -> None:
        """Publish order update event."""
        if self.event_bus:
            asyncio.create_task(self.event_bus.publish("order.updated", {
                "order_id": order_id,
                "status": state.status.value,
                "filled": state.total_filled,
                "remaining": state.remaining_size,
                "avg_price": state.avg_fill_price,
                "broker": state.broker,
            }))
    
    async def _publish_fill_event(self, order_id: str, fill: Fill, state: OrderState) -> None:
        """Publish fill event."""
        if self.event_bus:
            await self.event_bus.publish("order.filled", {
                "order_id": order_id,
                "fill": fill.__dict__,
                "total_filled": state.total_filled,
                "remaining": state.remaining_size,
            })
    
    # ============================================================
    # Public API
    # ============================================================
    
    async def submit_order(self, order: Order, priority: OrderPriority = OrderPriority.NORMAL,
                          smart_routing: bool = True) -> str:
        """Submit order for processing."""
        request = OrderRequest(
            order=order,
            priority=priority,
            smart_routing=smart_routing
        )
        await self._pending_requests.put(request)
        return order.id
    
    async def cancel_order(self, order_id: str, reason: str = "Manual cancel") -> bool:
        """Cancel an order."""
        return await self._cancel_order_internal(order_id, reason)
    
    async def replace_order(self, order_id: str, new_order: Order) -> bool:
        """Replace an order."""
        return await self._replace_order_internal(order_id, new_order)
    
    def get_order_state(self, order_id: str) -> Optional[OrderState]:
        """Get order state."""
        return self._orders.get(order_id)
    
    def get_metrics(self) -> Dict[str, int]:
        """Get order manager metrics."""
        return self.metrics.copy()


# ============================================================
# Convenience
# ============================================================

async def create_order_manager(config: Dict[str, Any] = None, event_bus: EventBus = None) -> OrderManagerAgent:
    """Create and start order manager."""
    agent_config = AgentConfig(
        name="order_manager",
        config=config or {}
    )
    agent = OrderManagerAgent(agent_config, event_bus)
    await agent.start()
    return agent