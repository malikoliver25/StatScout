"""
Broker Agent - Wraps BrokerAdapter + OrderManager for execution flow.

This agent sits between Portfolio Manager (sized bets) and Broker Adapter
(placing orders). Handles the complete execution flow.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.agents.broker_adapter import (
    BrokerAdapter, create_broker_adapter, get_broker_adapter
)
from statscout.agents.order_manager import (
    OrderManagerAgent, OrderRequest, OrderPriority,
    create_order_manager
)
from statscout.core.protocols import Order, Fill
from statscout import db as dbmod
from statscout.notify import send_agent_alert


@dataclass
class BrokerConfig:
    """Broker agent configuration."""
    default_broker: str = "pinnacle"
    brokers: List[str] = field(default_factory=lambda: ["pinnacle"])
    broker_configs: Dict[str, Dict] = field(default_factory=dict)
    dry_run: bool = True
    
    # Order manager settings
    max_concurrent_orders: int = 50
    retry_base_delay: float = 1.0
    max_retry_delay: float = 60.0
    order_timeout_seconds: int = 300
    enable_smart_routing: bool = True


class BrokerAgent(BaseAgent):
    """
    Broker Agent - Complete execution layer.
    
    Wraps:
    - BrokerAdapter (Pinnacle, Betfair, ProphetX)
    - OrderManagerAgent (routing, retry, partial fills)
    
    Flow:
    Portfolio Manager → sized bets → Broker Agent → OrderManager → BrokerAdapter
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.broker_config = BrokerConfig(**config.config.get("broker_agent", {}))
        
        # Components
        self.order_manager: Optional[OrderManagerAgent] = None
        self.broker_adapters: Dict[str, BrokerAdapter] = {}
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "bets_received": 0,
            "orders_placed": 0,
            "orders_filled": 0,
            "total_volume": 0.0,
        }
    
    async def _on_start(self) -> None:
        """Initialize broker agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Initialize broker adapters
        for broker_name in self.broker_config.brokers:
            config = self.broker_config.broker_configs.get(broker_name, {})
            config["dry_run"] = self.broker_config.dry_run
            adapter = create_broker_adapter(broker_name, config)
            self.broker_adapters[broker_name] = adapter
        
        # Initialize order manager with our brokers
        om_config = {
            "max_concurrent_orders": self.broker_config.max_concurrent_orders,
            "retry_base_delay": self.broker_config.retry_base_delay,
            "max_retry_delay": self.broker_config.max_retry_delay,
            "order_timeout_seconds": self.broker_config.order_timeout_seconds,
            "enable_smart_routing": self.broker_config.enable_smart_routing,
            "default_brokers": self.broker_config.brokers,
            "broker_configs": {k: {**v, "dry_run": self.broker_config.dry_run} 
                             for k, v in self.broker_config.broker_configs.items()},
            "dry_run": self.broker_config.dry_run,
        }
        
        self.order_manager = await create_order_manager(om_config, self.event_bus)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("bets_ready", self._on_bets_ready)
            self.event_bus.subscribe("order.request", self._on_order_request)
            self.event_bus.subscribe("portfolio.rebalance", self._on_rebalance)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Broker Agent started with brokers: {list(self.broker_adapters.keys())}",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        """Stop broker agent."""
        if self.order_manager:
            await self.order_manager.stop()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Broker Agent stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        # Sync metrics from order manager
        if self.order_manager:
            om_metrics = self.order_manager.get_metrics()
            self.metrics.update({
                "orders_placed": om_metrics.get("orders_placed", 0),
                "orders_filled": om_metrics.get("orders_filled", 0),
                "orders_rejected": om_metrics.get("orders_rejected", 0),
            })
    
    async def _on_bets_ready(self, event: Event) -> None:
        """Handle sized bets from Portfolio Manager."""
        bets = event.data.get("bets", [])
        correlation_id = event.data.get("correlation_id", str(uuid.uuid4()))
        
        for bet in bets:
            self.metrics["bets_received"] += 1
            
            # Create order from sized bet
            pick = bet["pick"]
            order = Order(
                id=str(uuid.uuid4()),
                event_id=pick["event_id"],
                sport=pick["sport"],
                market=pick["market"],
                side=pick["side"],
                line=pick["line"],
                price=pick["price"],
                size=bet["final_units"],
                order_type="limit",
                time_in_force="GTC",
                broker=self.broker_config.default_broker,
                metadata={
                    "pick_id": pick.get("id"),
                    "kelly_units": bet.get("kelly_units"),
                    "risk_score": bet.get("risk_score"),
                    "portfolio_sized": True,
                    "correlation_id": correlation_id,
                }
            )
            
            # Submit to order manager
            request = OrderRequest(
                order=order,
                priority=OrderPriority.HIGH,
                smart_routing=True,
                metadata={"source": "portfolio_manager", "correlation_id": correlation_id}
            )
            await self.order_manager.submit_order(order, priority=OrderPriority.HIGH)
    
    async def _on_order_request(self, event: Event) -> None:
        """Handle direct order requests."""
        request_data = event.data
        order = Order(**request_data["order"])
        request = OrderRequest(
            order=order,
            priority=OrderPriority(request_data.get("priority", "normal")),
            smart_routing=request_data.get("smart_routing", True),
        )
        await self.order_manager.submit_order(order, priority=request.priority)
    
    async def _on_rebalance(self, event: Event) -> None:
        """Handle portfolio rebalance."""
        # Could generate orders to rebalance
        pass
    
    # ============================================================
    # Public API
    # ============================================================
    
    async def submit_order(self, order: Order, priority: str = "normal") -> str:
        """Submit order for execution."""
        return await self.order_manager.submit_order(
            order, priority=OrderPriority(priority)
        )
    
    async def cancel_order(self, order_id: str, reason: str = "Manual") -> bool:
        """Cancel an order."""
        return await self.order_manager.cancel_order(order_id, reason)
    
    async def replace_order(self, order_id: str, new_order: Order) -> bool:
        """Replace an order."""
        return await self.order_manager.replace_order(order_id, new_order)
    
    def get_order_state(self, order_id: str):
        """Get order state."""
        return self.order_manager.get_order_state(order_id) if self.order_manager else None
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get broker agent metrics."""
        return {
            **self.metrics,
            "brokers": list(self.broker_adapters.keys()),
            "dry_run": self.broker_config.dry_run,
        }
    
    async def get_balances(self) -> Dict[str, float]:
        """Get combined balances from all brokers."""
        total = defaultdict(float)
        for name, adapter in self.broker_adapters.items():
            try:
                balances = await adapter.get_balances()
                for currency, amount in balances.items():
                    total[currency] += amount
            except Exception:
                pass
        return dict(total)
    
    async def get_all_positions(self) -> List:
        """Get all positions from all brokers."""
        all_positions = []
        for name, adapter in self.broker_adapters.items():
            try:
                positions = await adapter.get_positions()
                all_positions.extend(positions)
            except Exception:
                pass
        return all_positions


# ============================================================
# Convenience
# ============================================================

async def create_broker_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> BrokerAgent:
    """Create and start broker agent."""
    # The config dict contains broker_agent settings, wrap it properly
    agent_config = AgentConfig(
        name="broker_agent",
        config={"broker_agent": config or {}}
    )
    agent = BrokerAgent(agent_config, event_bus)
    await agent.start()
    return agent