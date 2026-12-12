"""
Execution Engine.
Places bets via bookmaker APIs with idempotency, retry logic, and fill confirmation.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Any, Callable
from abc import ABC, abstractmethod

import aiohttp

from .. import db as dbmod
from ..engine import odds_math as om

logger = logging.getLogger(__name__)


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass
class ExecutionConfig:
    """Configuration for execution engine."""
    # Paper trading mode - if True, simulate fills without calling live APIs
    paper: bool = True
    
    # Retry settings
    max_retries: int = 3
    base_retry_delay: float = 1.0
    max_retry_delay: float = 30.0
    
    # Timeouts
    submit_timeout: float = 10.0
    confirm_timeout: float = 30.0
    poll_interval: float = 2.0
    
    # Idempotency
    idempotency_ttl_hours: int = 24
    
    # Price validation
    max_price_slippage_pct: float = 0.02  # 2% max slippage
    min_liquidity_usd: float = 100.0      # Minimum book liquidity
    
    # Risk checks
    max_position_pct: float = 0.05        # Max 5% of bankroll per order
    require_positive_ev: bool = True


@dataclass
class OrderRequest:
    """Request to place an order."""
    # Required
    event_id: str
    market: str
    outcome: str
    side: str          # "over"/"under" or team name
    price: int         # American odds
    
    # Optional with defaults
    point: Optional[float] = None
    stake: float = 0.0
    
    # Metadata
    sport: str = ""
    model_prob: float = 0.5
    implied_prob: float = 0.5
    edge: float = 0.0
    kelly_fraction: float = 0.0
    
    # Execution params
    max_slippage_pct: float = 0.02
    time_in_force: str = "GTC"  # GTC, IOC, FOK
    
    # Idempotency
    idempotency_key: str = ""
    
    def __post_init__(self):
        if not self.idempotency_key:
            self.idempotency_key = hashlib.sha256(
                f"{self.event_id}:{self.market}:{self.side}:{self.price}:{self.stake}".encode()
            ).hexdigest()[:16]


@dataclass
class OrderResult:
    """Result of order execution."""
    order_id: str
    status: OrderStatus
    filled_price: Optional[int] = None
    filled_point: Optional[float] = None
    filled_stake: float = 0.0
    remaining_stake: float = 0.0
    filled_at: Optional[datetime] = None
    error: Optional[str] = None
    book_order_id: Optional[str] = None
    fills: List[Dict] = field(default_factory=list)


class BookAdapter(ABC):
    """Abstract base class for bookmaker adapters."""
    
    def __init__(self, book_name: str, config: Dict):
        self.book_name = book_name
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to book API."""
        pass
    
    @abstractmethod
    async def submit_order(self, order: OrderRequest) -> OrderResult:
        """Submit order to book."""
        pass
    
    @abstractmethod
    async def check_order_status(self, order_id: str, book_order_id: str) -> OrderResult:
        """Check order status."""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str, book_order_id: str) -> bool:
        """Cancel an order."""
        pass
    
    @abstractmethod
    async def get_account_balance(self) -> float:
        """Get available balance."""
        pass
    
    @abstractmethod
    async def get_open_orders(self) -> List[Dict]:
        """Get open orders."""
        pass
    
    async def close(self):
        if self.session and not self.session.closed:
            await self.session.close()


class PinnacleAdapter(BookAdapter):
    """Pinnacle API adapter."""
    
    def __init__(self, config: Dict):
        super().__init__("pinnacle", config)
        self.base_url = "https://api.pinnacle.com/v1"
        self.username = config.get("username")
        self.password = config.get("password")
    
    async def connect(self) -> bool:
        import base64
        auth = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
        headers = {"Authorization": f"Basic {auth}"}
        
        self.session = aiohttp.ClientSession(
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30)
        )
        
        try:
            async with self.session.get(f"{self.base_url}/client/balance") as resp:
                return resp.status == 200
        except Exception:
            return False
    
    async def submit_order(self, order: OrderRequest) -> OrderResult:
        # Convert to Pinnacle format
        payload = {
            "uniqueRequestId": order.idempotency_key,
            "sportId": self._get_sport_id(order.sport),
            "eventId": order.event_id,
            "periodNumber": 0,
            "betType": self._get_bet_type(order.market),
            "side": self._get_side(order.side, order.market),
            "oddsFormat": "AMERICAN",
            "price": order.price,
            "stake": order.stake,
        }
        
        if order.point is not None:
            payload["handicap"] = order.point
        
        try:
            async with self.session.post(
                f"{self.base_url}/bets/place",
                json=payload
            ) as resp:
                data = await resp.json()
                
                if resp.status == 200:
                    return OrderResult(
                        order_id=order.idempotency_key,
                        status=OrderStatus.SUBMITTED,
                        book_order_id=data.get("betId", ""),
                        filled_price=order.price,
                        filled_point=order.point,
                        filled_stake=order.stake,
                    )
                else:
                    return OrderResult(
                        order_id=order.idempotency_key,
                        status=OrderStatus.REJECTED,
                        error=data.get("message", f"HTTP {resp.status}")
                    )
        except Exception as e:
            return OrderResult(
                order_id=order.idempotency_key,
                status=OrderStatus.REJECTED,
                error=str(e)
            )
    
    async def check_order_status(self, order_id: str, book_order_id: str) -> OrderResult:
        try:
            async with self.session.get(f"{self.base_url}/bets/{book_order_id}") as resp:
                data = await resp.json()
                
                status_map = {
                    "ACCEPTED": OrderStatus.SUBMITTED,
                    "PENDING_ACCEPTANCE": OrderStatus.PENDING,
                    "ACCEPTED_PARTIAL": OrderStatus.PARTIAL,
                    "FILLED": OrderStatus.FILLED,
                    "REJECTED": OrderStatus.REJECTED,
                    "CANCELLED": OrderStatus.CANCELLED,
                }
                
                return OrderResult(
                    order_id=order_id,
                    status=status_map.get(data.get("status", ""), OrderStatus.PENDING),
                    filled_price=data.get("odds"),
                    filled_point=data.get("handicap"),
                    filled_stake=data.get("stake", 0),
                    book_order_id=book_order_id,
                )
        except Exception as e:
            return OrderResult(
                order_id=order_id,
                status=OrderStatus.REJECTED,
                error=str(e)
            )
    
    async def cancel_order(self, order_id: str, book_order_id: str) -> bool:
        try:
            async with self.session.delete(f"{self.base_url}/bets/{book_order_id}") as resp:
                return resp.status == 200
        except Exception:
            return False
    
    async def get_account_balance(self) -> float:
        try:
            async with self.session.get(f"{self.base_url}/client/balance") as resp:
                data = await resp.json()
                return float(data.get("availableBalance", 0))
        except Exception:
            return 0.0
    
    async def get_open_orders(self) -> List[Dict]:
        try:
            async with self.session.get(f"{self.base_url}/bets/open") as resp:
                data = await resp.json()
                return data.get("bets", [])
        except Exception:
            return []
    
    def _get_sport_id(self, sport: str) -> int:
        mapping = {
            "americanfootball_nfl": 1,
            "americanfootball_ncaaf": 2,
            "basketball_nba": 3,
            "basketball_ncaab": 4,
            "icehockey_nhl": 5,
            "baseball_mlb": 6,
            "soccer_epl": 5,
        }
        return mapping.get(sport, 1)
    
    def _get_bet_type(self, market: str) -> str:
        mapping = {
            "h2h": "MONEYLINE",
            "spreads": "POINT_SPREAD",
            "totals": "TOTAL_POINTS",
            "team_totals": "TEAM_TOTAL_POINTS",
        }
        return mapping.get(market, "MONEYLINE")
    
    def _get_side(self, side: str, market: str) -> str:
        if market == "h2h":
            return side.upper()
        return side.upper()


class DraftKingsAdapter(BookAdapter):
    """DraftKings API adapter (placeholder)."""
    
    def __init__(self, config: Dict):
        super().__init__("draftkings", config)
        self.base_url = "https://api.draftkings.com"
    
    async def connect(self) -> bool:
        return True
    
    async def submit_order(self, order: OrderRequest) -> OrderResult:
        return OrderResult(
            order_id=order.idempotency_key,
            status=OrderStatus.REJECTED,
            error="DraftKings adapter not fully implemented"
        )
    
    async def check_order_status(self, order_id: str, book_order_id: str) -> OrderResult:
        return OrderResult(order_id=order_id, status=OrderStatus.REJECTED, error="Not implemented")
    
    async def cancel_order(self, order_id: str, book_order_id: str) -> bool:
        return False
    
    async def get_account_balance(self) -> float:
        return 0.0
    
    async def get_open_orders(self) -> List[Dict]:
        return []


class ExecutionEngine:
    """
    Central execution engine.
    Manages book adapters, order routing, idempotency, and fill confirmation.
    """
    
    def __init__(
        self,
        db,
        config: Optional[ExecutionConfig] = None,
        book_configs: Optional[Dict[str, Dict]] = None,
    ):
        self.db = db
        self.config = config or ExecutionConfig()
        self.book_configs = book_configs or {}
        self.adapters: Dict[str, BookAdapter] = {}
        self._pending_orders: Dict[str, OrderRequest] = {}
        self._order_results: Dict[str, OrderResult] = {}
        self._idempotency_keys: Dict[str, str] = {}  # key -> order_id
        
    async def initialize(self) -> bool:
        """Initialize all book adapters."""
        results = {}
        
        # Initialize Pinnacle if configured
        if "pinnacle" in self.book_configs:
            adapter = PinnacleAdapter(self.book_configs["pinnacle"])
            connected = await adapter.connect()
            if connected:
                self.adapters["pinnacle"] = adapter
                results["pinnacle"] = True
            else:
                results["pinnacle"] = False
        
        # Initialize DraftKings if configured
        if "draftkings" in self.book_configs:
            adapter = DraftKingsAdapter(self.book_configs["draftkings"])
            connected = await adapter.connect()
            if connected:
                self.adapters["draftkings"] = adapter
                results["draftkings"] = True
            else:
                results["draftkings"] = False
        
        logger.info(f"Execution engine initialized: {results}")
        return any(results.values())
    
    async def place_order(self, order: OrderRequest) -> OrderResult:
        """Place an order with idempotency and routing."""
        # 1. Check idempotency
        if order.idempotency_key in self._idempotency_keys:
            existing_id = self._idempotency_keys[order.idempotency_key]
            return self._order_results[existing_id]
        
        # 2. Validate order
        valid, errors = self._validate_order(order)
        if not valid:
            return OrderResult(
                order_id=order.idempotency_key,
                status=OrderStatus.REJECTED,
                error="; ".join(errors)
            )
        
        # 2. Select best book for this order
        book = self._select_book(order)
        if not book:
            return OrderResult(
                order_id=order.idempotency_key,
                status=OrderStatus.REJECTED,
                error="No suitable book available"
            )
        
        # 3. Store for idempotency
        self._idempotency_keys[order.idempotency_key] = order.idempotency_key
        self._pending_orders[order.idempotency_key] = order
        
        # 4. Paper trading or live execution
        if self.config.paper:
            result = await self._simulate_fill(order, book)
        else:
            # 4. Submit to book
            adapter = self.adapters[book]
            result = await adapter.submit_order(order)
        
        # 5. Store result
        self._order_results[order.idempotency_key] = result
        
        # 6. Log to database
        await self._log_order(order, result)
        
        return result
    
    async def _simulate_fill(self, order: OrderRequest, book: str) -> OrderResult:
        """Simulate a fill for paper trading."""
        # Simulate immediate fill at requested price
        return OrderResult(
            order_id=order.idempotency_key,
            status=OrderStatus.FILLED,
            filled_price=order.price,
            filled_point=order.point,
            filled_stake=order.stake,
            remaining_stake=0.0,
            filled_at=datetime.utcnow(),
            book_order_id=f"paper_{order.idempotency_key}",
        )
    
    def _validate_order(self, order: OrderRequest) -> Tuple[bool, List[str]]:
        errors = []
        
        if order.stake <= 0:
            errors.append("Stake must be positive")
        
        if order.price == 0:
            errors.append("Price must be non-zero")
        
        if order.max_slippage_pct < 0 or order.max_slippage_pct > 0.1:
            errors.append("Max slippage must be 0-10%")
        
        if order.model_prob <= 0 or order.model_prob >= 1:
            errors.append("Model probability must be 0-1")
        
        if order.edge < 0:
            errors.append("Edge must be positive")
        
        return len(errors) == 0, errors
    
    def _select_book(self, order: OrderRequest) -> Optional[str]:
        """Select best book for this order."""
        # Priority: Pinnacle > other sharp books > recreational
        priority = ["pinnacle", "circa", "betonline", "lowvig", "draftkings", "fanduel", "betmgm", "betrivers"]
        
        for book in priority:
            if book in self.adapters:
                return book
        
        return list(self.adapters.keys())[0] if self.adapters else None
    
    async def _log_order(self, order: OrderRequest, result: OrderResult) -> None:
        """Log order to database."""
        try:
            self.db.execute("""
                INSERT INTO execution_orders 
                (order_id, event_id, market, side, price, point, stake,
                 model_prob, implied_prob, edge, status, book, book_order_id, 
                 error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                order.idempotency_key,
                order.event_id,
                order.market,
                order.side,
                order.price,
                order.point,
                order.stake,
                order.model_prob,
                order.implied_prob,
                order.edge,
                result.status.value,
                result.book_order_id if hasattr(result, 'book_order_id') else None,
                result.error,
                time.time()
            ))
            self.db.commit()
        except Exception as e:
            logger.warning(f"Failed to log order: {e}")
    
    async def check_pending_orders(self, db) -> List[OrderResult]:
        """Check status of all pending orders."""
        results = []
        
        for order_id, order in list(self._pending_orders.items()):
            result = self._order_results.get(order_id)
            if not result or result.status in (OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.CANCELLED):
                continue
            
            # Find which book was used
            book = self._select_book(order)
            if not book or book not in self.adapters:
                continue
            
            adapter = self.adapters[book]
            result = result or self._order_results.get(order_id)
            
            if result and result.book_order_id:
                updated = await adapter.check_order_status(order_id, result.book_order_id)
                self._order_results[order_id] = updated
                
                if updated.status in (OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.CANCELLED):
                    self._pending_orders.pop(order_id, None)
                    # Log final status
                    await self._log_order(
                        OrderRequest(**{**order.__dict__, "idempotency_key": order_id}), 
                        updated
                    )
        
        return list(self._order_results.values())
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        order = self._pending_orders.get(order_id)
        result = self._order_results.get(order_id)
        
        if not order or not result or not result.book_order_id:
            return False
        
        book = self._select_book(order)
        if not book or book not in self.adapters:
            return False
        
        adapter = self.adapters[book]
        success = await adapter.cancel_order(order_id, result.book_order_id)
        
        if success:
            result.status = OrderStatus.CANCELLED
            await self._log_order(order, result)
            self._pending_orders.pop(order_id, None)
        
        return success
    
    def get_order_status(self, order_id: str) -> Optional[OrderResult]:
        return self._order_results.get(order_id)
    
    def get_pending_orders(self) -> List[OrderRequest]:
        return list(self._pending_orders.values())
    
    async def close(self):
        for adapter in self.adapters.values():
            await adapter.close()


# Convenience function
async def create_execution_engine(db, config: Dict = None) -> ExecutionEngine:
    """Create and initialize execution engine."""
    from ..secrets import get_book_configs
    book_configs = get_book_configs() if hasattr(__import__('..secrets'), 'get_book_configs') else {}
    
    engine = ExecutionEngine(db, ExecutionConfig(), book_configs)
    await engine.initialize()
    return engine
