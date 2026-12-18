"""
Broker/Exchange Adapters for StatScout.

Implements BrokerAdapter protocol for:
- Pinnacle (sharp book, API-based)
- Betfair (exchange, betting exchange API)
- ProphetX (exchange, REST API)

All adapters support dry-run mode for testing.
"""
import asyncio
import hashlib
import json
import os
import uuid
from dataclasses import asdict
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

from statscout.core.protocols import (
    BrokerAdapter, Order, OrderResult, OrderStatus, Fill, Position
)
from statscout import db as dbmod


def _serialize_dataclass(obj) -> dict:
    """Serialize a dataclass to dict with datetime handling."""
    d = asdict(obj)
    for k, v in d.items():
        if isinstance(v, datetime):
            d[k] = v.isoformat()
    return d


# ============================================================
# Base Broker Adapter
# ============================================================

class BaseBrokerAdapter(BrokerAdapter, ABC):
    """Base class for broker adapters with common functionality."""
    
    def __init__(self, broker_name: str, config: Dict[str, Any] = None):
        self.broker_name = broker_name
        self.config = config or {}
        self.dry_run = self.config.get("dry_run", True)
        self._orders: Dict[str, Dict] = {}  # In-memory order tracking
        self._fills: List[Fill] = []
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Initialize orders table
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS broker_orders (
                id TEXT PRIMARY KEY,
                broker TEXT NOT NULL,
                broker_order_id TEXT,
                order_json TEXT NOT NULL,
                result_json TEXT,
                status TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS broker_fills (
                id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                fill_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
    
    def _generate_order_id(self) -> str:
        """Generate unique order ID."""
        return f"{self.broker_name}_{uuid.uuid4().hex[:12]}"
    
    def _generate_fill_id(self) -> str:
        """Generate unique fill ID."""
        return f"fill_{uuid.uuid4().hex[:12]}"
    
    async def place_order(self, order: Order) -> OrderResult:
        """Place a new order."""
        # Assign broker and generate ID if not provided
        order.broker = self.broker_name
        if not order.id:
            order.id = self._generate_order_id()
        
        # Store order
        self._store_order(order)
        
        if self.dry_run:
            return await self._simulate_fill(order)
        
        return await self._execute_order(order)
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an existing order."""
        order_data = self._get_order(order_id)
        if not order_data:
            return False
        
        if self.dry_run:
            order_data["status"] = OrderStatus.CANCELLED.value
            self._store_order_data(order_id, order_data)
            return True
        
        success = await self._execute_cancel(order_id)
        if success:
            order_data["status"] = OrderStatus.CANCELLED.value
            self._store_order_data(order_id, order_data)
        return success
    
    async def replace_order(self, order_id: str, new_order: Order) -> OrderResult:
        """Replace an existing order with new parameters."""
        await self.cancel_order(order_id)
        new_order.id = order_id
        return await self.place_order(new_order)
    
    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order."""
        order_data = self._get_order(order_id)
        if not order_data:
            return OrderStatus.REJECTED
        
        if self.dry_run:
            return OrderStatus(order_data.get("status", OrderStatus.PENDING.value))
        
        return await self._fetch_order_status(order_id)
    
    async def get_positions(self) -> List[Position]:
        """Get current open positions."""
        # For dry-run, reconstruct from fills
        if self.dry_run:
            return self._reconstruct_positions()
        
        return await self._fetch_positions()
    
    async def get_balances(self) -> Dict[str, float]:
        """Get account balances per currency."""
        if self.dry_run:
            return {"USD": 10000.0}  # Mock balance
        
        return await self._fetch_balances()
    
    async def get_fills(self, since: Optional[datetime] = None) -> List[Fill]:
        """Get fill history."""
        cursor = self._db.execute(
            "SELECT fill_json FROM broker_fills WHERE created_at >= ?",
            (since.isoformat() if since else "1970-01-01",)
        )
        fills = []
        for row in cursor.fetchall():
            data = json.loads(row[0])
            fills.append(Fill(**data))
        return fills
    
    async def health_check(self) -> bool:
        """Check broker connectivity."""
        if self.dry_run:
            return True
        return await self._check_health()
    
    # ========================================================
    # Abstract methods for broker-specific implementation
    # ========================================================
    
    @abstractmethod
    async def _execute_order(self, order: Order) -> OrderResult:
        """Execute order with real broker API."""
        pass
    
    @abstractmethod
    async def _execute_cancel(self, order_id: str) -> bool:
        """Cancel order with real broker API."""
        pass
    
    @abstractmethod
    async def _fetch_order_status(self, order_id: str) -> OrderStatus:
        """Fetch order status from real broker."""
        pass
    
    @abstractmethod
    async def _fetch_positions(self) -> List[Position]:
        """Fetch positions from real broker."""
        pass
    
    @abstractmethod
    async def _fetch_balances(self) -> Dict[str, float]:
        """Fetch balances from real broker."""
        pass
    
    @abstractmethod
    async def _check_health(self) -> bool:
        """Check real broker health."""
        pass
    
    # ========================================================
    # Helper methods
    # ========================================================
    
    def _store_order(self, order: Order) -> None:
        """Store order in database."""
        self._db.execute(
            """INSERT OR REPLACE INTO broker_orders 
               (id, broker, order_json, status) VALUES (?, ?, ?, ?)""",
            (order.id, self.broker_name, json.dumps(_serialize_dataclass(order)), OrderStatus.PENDING.value)
        )
        self._db.commit()
    
    def _store_order_data(self, order_id: str, data: Dict) -> None:
        """Update order in database."""
        self._db.execute(
            "UPDATE broker_orders SET order_json = ?, status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (json.dumps(data), data.get("status"), order_id)
        )
        self._db.commit()
    
    def _get_order(self, order_id: str) -> Optional[Dict]:
        """Get order from database."""
        cursor = self._db.execute(
            "SELECT order_json, result_json, status FROM broker_orders WHERE id = ?",
            (order_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None
        return {
            **json.loads(row[0]),
            "result": json.loads(row[1]) if row[1] else None,
            "status": row[2]
        }
    
    def _store_fill(self, fill: Fill) -> None:
        """Store fill in database."""
        # Convert datetime to ISO string for JSON serialization
        fill_dict = _serialize_dataclass(fill)
        self._db.execute(
            "INSERT INTO broker_fills (id, order_id, fill_json) VALUES (?, ?, ?)",
            (fill.id, fill.order_id, json.dumps(fill_dict))
        )
        self._db.commit()
    
    def _reconstruct_positions(self) -> List[Position]:
        """Reconstruct positions from fill history (dry-run)."""
        cursor = self._db.execute(
            "SELECT order_json, result_json FROM broker_orders WHERE status IN (?, ?)",
            (OrderStatus.FILLED.value, OrderStatus.PARTIAL.value)
        )
        positions = {}
        for row in cursor.fetchall():
            order = json.loads(row[0])
            result = json.loads(row[1]) if row[1] else {}
            filled = result.get("filled_size", 0)
            if filled > 0:
                key = f"{order['event_id']}:{order['market']}:{order['side']}"
                if key not in positions:
                    positions[key] = {
                        "event_id": order["event_id"],
                        "sport": order["sport"],
                        "market": order["market"],
                        "side": order["side"],
                        "line": order["line"],
                        "entry_price": result.get("avg_fill_price", order["price"]),
                        "current_price": order["price"],
                        "size": 0,
                        "unrealized_pnl": 0.0,
                        "realized_pnl": 0.0,
                        "opened_at": datetime.utcnow()
                    }
                positions[key]["size"] += filled
        
        return [Position(id=k, **v) for k, v in positions.items()]
    
    async def _simulate_fill(self, order: Order) -> OrderResult:
        """Simulate order fill for dry-run mode."""
        # Simulate immediate fill at requested price
        order_result = OrderResult(
            order_id=order.id,
            status=OrderStatus.FILLED.value,
            filled_size=order.size,
            avg_fill_price=order.price,
            broker_order_id=f"sim_{order.id}"
        )
        
        # Store fill
        fill = Fill(
            id=self._generate_fill_id(),
            order_id=order.id,
            size=order.size,
            price=order.price,
            timestamp=datetime.utcnow(),
            fee=order.size * 0.001,  # 0.1% fee
            broker_fill_id=f"sim_fill_{order.id}"
        )
        self._store_fill(fill)
        
        # Update order
        self._store_order_data(order.id, {
            **json.loads(json.dumps(order.__dict__)),
            "status": OrderStatus.FILLED.value,
            "filled_size": order.size,
            "avg_fill_price": order.price
        })
        
        return order_result


# ============================================================
# Pinnacle Adapter
# ============================================================

class PinnacleAdapter(BaseBrokerAdapter):
    """Pinnacle Sportsbook adapter.
    
    Pinnacle API: https://github.com/pinnacleapi/pinnacle-api-docs
    Requires: PINNACLE_USERNAME, PINNACLE_PASSWORD
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("pinnacle", config)
        self.base_url = "https://api.pinnacle.com/v1"
        self.username = os.getenv("PINNACLE_USERNAME") or self.config.get("username")
        self.password = os.getenv("PINNACLE_PASSWORD") or self.config.get("password")
        self._session = None
    
    async def _execute_order(self, order: Order) -> OrderResult:
        """Place order via Pinnacle API."""
        # Pinnacle uses line IDs for placing bets
        # This is a simplified implementation
        endpoint = f"{self.base_url}/wagers/straight"
        
        payload = {
            "uniqueRequestId": order.id,
            "sportId": self._get_sport_id(order.sport),
            "eventId": int(order.event_id),
            "periodNumber": 0,
            "wagerType": "straight",
            "lineId": self._get_line_id(order),  # Would need line shopping
            "side": order.side.upper(),
            "riskAmount": order.size,
            "oddsFormat": "AMERICAN",
            "fillOrKill": order.time_in_force == "FOK"
        }
        
        # In production: make actual HTTP request
        # For now, simulate
        return await self._simulate_fill(order)
    
    async def _execute_cancel(self, order_id: str) -> bool:
        # Pinnacle: PUT /v1/wagers/{wagerId}/cancel
        return True
    
    async def _fetch_order_status(self, order_id: str) -> OrderStatus:
        # Pinnacle: GET /v1/wagers
        return OrderStatus.FILLED
    
    async def _fetch_positions(self) -> List[Position]:
        # Pinnacle: GET /v1/wagers/open
        return []
    
    async def _fetch_balances(self) -> Dict[str, float]:
        # Pinnacle: GET /v1/client/balance
        return {"USD": 10000.0}
    
    async def _check_health(self) -> bool:
        return True
    
    def _get_sport_id(self, sport: str) -> int:
        """Map sport to Pinnacle sport ID."""
        mapping = {
            "americanfootball_nfl": 1,
            "basketball_nba": 4,
            "icehockey_nhl": 3,
            "americanfootball_ncaaf": 13,
            "basketball_ncaab": 5,
            "baseball_mlb": 2,
            "mma": 27,
            "boxing": 28,
        }
        return mapping.get(sport, 1)
    
    def _get_line_id(self, order: Order) -> int:
        """Get line ID for order. In production, query lines first."""
        return 12345  # Placeholder


# ============================================================
# Betfair Adapter (Exchange)
# ============================================================

class BetfairAdapter(BaseBrokerAdapter):
    """Betfair Exchange adapter.
    
    Betfair API: https://docs.developer.betfair.com/betfair/
    Requires: BETFAIR_APP_KEY, BETFAIR_USERNAME, BETFAIR_PASSWORD
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("betfair", config)
        self.app_key = os.getenv("BETFAIR_APP_KEY") or self.config.get("app_key")
        self.username = os.getenv("BETFAIR_USERNAME") or self.config.get("username")
        self.password = os.getenv("BETFAIR_PASSWORD") or self.config.get("password")
        self.base_url = "https://api.betfair.com/exchange/betting/json-rpc/v1"
        self._session_token = None
    
    async def _execute_order(self, order: Order) -> OrderResult:
        """Place order via Betfair placeOrders API."""
        # Betfair uses placeOrders JSON-RPC
        payload = {
            "jsonrpc": "2.0",
            "method": "SportsAPING/v1.0/placeOrders",
            "params": {
                "marketId": order.event_id,
                "instructions": [{
                    "selectionId": self._get_selection_id(order),
                    "handicap": order.line,
                    "side": "BACK" if order.side in ["home", "over"] else "LAY",
                    "orderType": "LIMIT",
                    "limitOrder": {
                        "size": order.size,
                        "price": self._american_to_decimal(order.price),
                        "persistenceType": "LAPSE"
                    }
                }],
                "customerRef": order.id
            },
            "id": 1
        }
        
        # In production: make actual JSON-RPC call
        return await self._simulate_fill(order)
    
    async def _execute_cancel(self, order_id: str) -> bool:
        # Betfair: cancelOrders
        return True
    
    async def _fetch_order_status(self, order_id: str) -> OrderStatus:
        return OrderStatus.FILLED
    
    async def _fetch_positions(self) -> List[Position]:
        return []
    
    async def _fetch_balances(self) -> Dict[str, float]:
        return {"GBP": 10000.0}
    
    async def _check_health(self) -> bool:
        return True
    
    def _get_selection_id(self, order: Order) -> int:
        """Map market/side to Betfair selection ID."""
        return 123456
    
    def _american_to_decimal(self, american: int) -> float:
        """Convert American odds to decimal."""
        if american > 0:
            return 1 + american / 100
        else:
            return 1 + 100 / abs(american)


# ============================================================
# ProphetX Adapter (Exchange)
# ============================================================

class ProphetXAdapter(BaseBrokerAdapter):
    """ProphetX Exchange adapter.
    
    ProphetX API: https://docs.prophetx.com
    Requires: PROPHETX_API_KEY
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("prophetex", config)
        self.api_key = os.getenv("PROPHETX_API_KEY") or self.config.get("api_key")
        self.base_url = "https://api.prophetx.com/v1"
        self._headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
    
    async def _execute_order(self, order: Order) -> OrderResult:
        """Place order via ProphetX REST API."""
        endpoint = f"{self.base_url}/orders"
        
        payload = {
            "market_id": order.event_id,
            "selection_id": self._get_selection_id(order),
            "side": "buy" if order.side in ["home", "over"] else "sell",
            "size": order.size,
            "price": self._american_to_decimal(order.price),
            "order_type": "limit",
            "time_in_force": "GTC",
            "client_order_id": order.id
        }
        
        # In production: POST to /orders
        return await self._simulate_fill(order)
    
    async def _execute_cancel(self, order_id: str) -> bool:
        return True
    
    async def _fetch_order_status(self, order_id: str) -> OrderStatus:
        return OrderStatus.FILLED
    
    async def _fetch_positions(self) -> List[Position]:
        return []
    
    async def _fetch_balances(self) -> Dict[str, float]:
        return {"USD": 10000.0}
    
    async def _check_health(self) -> bool:
        return True
    
    def _get_selection_id(self, order: Order) -> str:
        """Map to ProphetX selection ID."""
        return f"sel_{order.event_id}_{order.side}"
    
    def _american_to_decimal(self, american: int) -> float:
        if american > 0:
            return 1 + american / 100
        else:
            return 1 + 100 / abs(american)


# ============================================================
# Factory
# ============================================================

def create_broker_adapter(broker: str, config: Dict[str, Any] = None) -> BrokerAdapter:
    """Create broker adapter by name."""
    brokers = {
        "pinnacle": PinnacleAdapter,
        "betfair": BetfairAdapter,
        "prophetex": ProphetXAdapter,
    }
    
    if broker.lower() not in brokers:
        raise ValueError(f"Unknown broker: {broker}. Available: {list(brokers.keys())}")
    
    return brokers[broker.lower()](config)


# ============================================================
# Convenience
# ============================================================

async def get_broker_adapter(
    broker: str = "pinnacle",
    config: Dict[str, Any] = None
) -> BrokerAdapter:
    """Get configured broker adapter."""
    adapter = create_broker_adapter(broker, config)
    # Could add connection pooling, health checks here
    return adapter