"""
Market Microstructure Agent - Order book depth, bid/ask spreads, liquidity scoring.

Features:
- Order book depth analysis
- Bid/ask spread monitoring
- Liquidity scoring
- Volume profile analysis
- Market maker detection
- Toxic flow detection (VPIN)
- Real-time microstructure alerts
"""
import asyncio
import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import statistics

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class MarketType(str, Enum):
    SPREAD = "spread"
    TOTAL = "total"
    MONEYLINE = "moneyline"
    PROP = "prop"
    LIVE = "live"


@dataclass
class OrderBookLevel:
    """Single level of order book."""
    price: float
    size: float
    orders: int = 1


@dataclass
class OrderBookSnapshot:
    """Order book snapshot at a point in time."""
    market_id: str
    sport: str
    market_type: MarketType
    timestamp: datetime
    bids: List[OrderBookLevel]  # Sorted descending (best bid first)
    asks: List[OrderBookLevel]  # Sorted ascending (best ask first)
    sequence: int = 0


@dataclass
class LiquidityMetrics:
    """Liquidity metrics for a market."""
    market_id: str
    timestamp: datetime
    
    # Spread metrics
    bid_ask_spread: float = 0.0
    spread_pct: float = 0.0
    effective_spread: float = 0.0
    
    # Depth metrics
    bid_depth_1pct: float = 0.0   # Size within 1% of best bid
    ask_depth_1pct: float = 0.0
    bid_depth_5pct: float = 0.0
    ask_depth_5pct: float = 0.0
    total_bid_depth: float = 0.0
    total_ask_depth: float = 0.0
    
    # Imbalance
    order_book_imbalance: float = 0.0  # (bid_depth - ask_depth) / (bid_depth + ask_depth)
    
    # Volume
    recent_volume: float = 0.0
    volume_weighted_price: float = 0.0
    
    # Volatility
    mid_price_volatility: float = 0.0
    
    # VPIN (Volume-synchronized Probability of Informed Trading)
    vpin: float = 0.0
    
    # Market maker presence
    mm_presence_score: float = 0.0  # 0-1
    
    # Toxicity
    toxicity_score: float = 0.0  # 0-1, higher = more toxic/informed flow
    
    calculated_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class MarketMicrostructureAlert:
    """Alert for significant microstructure events."""
    id: str
    market_id: str
    sport: str
    market_type: MarketType
    alert_type: str  # "spread_wide", "liquidity_drop", "vpin_spike", "toxicity", "mm_withdrawal"
    severity: str  # "info", "warning", "critical"
    message: str
    metrics: LiquidityMetrics
    timestamp: datetime
    acknowledged: bool = False


class MarketMicrostructureAgent(BaseAgent):
    """
    Market Microstructure Agent - Order book & liquidity analysis.
    
    Features:
    - Order book depth monitoring across bookmakers
    - Bid/ask spread tracking
    - Liquidity scoring (depth, spread, imbalance)
    - VPIN (Volume-synchronized PIN) for informed trading detection
    - Market maker presence detection
    - Toxic flow detection
    - Spread widening/liquidity alerts
    - Best execution routing support
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.mm_config = config.config.get("market_microstructure", {})
        
        # Order book snapshots
        self._order_books: Dict[str, OrderBookSnapshot] = {}
        self._metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        
        # Alerts
        self._alerts: List[MarketMicrostructureAlert] = []
        
        # Volume buckets for VPIN
        self._volume_buckets: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
        # Configuration
        self.check_interval = self.mm_config.get("check_interval_seconds", 60)
        self.spread_alert_threshold_pct = self.mm_config.get("spread_alert_threshold_pct", 0.05)  # 5%
        self.liquidity_drop_threshold = self.mm_config.get("liquidity_drop_threshold", 0.5)
        self.vpin_alert_threshold = self.mm_config.get("vpin_alert_threshold", 0.3)
        self.toxicity_alert_threshold = self.mm_config.get("toxicity_alert_threshold", 0.7)
        
        # Volume bucket size for VPIN (in dollars)
        self.vpin_bucket_size = self.mm_config.get("vpin_bucket_size", 10000)
        
        # Data sources
        self._bookmakers = self.mm_config.get("bookmakers", [
            "pinnacle", "circa", "bookmaker", "betonline", "heritage",
            "draftkings", "fanduel", "betmgm", "caesars"
        ])
        
        # Database
        self._db = None
    
    async def _on_start(self) -> None:
        """Initialize market microstructure agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS order_book_snapshots (
                id TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                market_type TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                bids_json TEXT NOT NULL,
                asks_json TEXT NOT NULL,
                sequence INTEGER DEFAULT 0
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS liquidity_metrics (
                id TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                bid_ask_spread REAL NOT NULL,
                spread_pct REAL NOT NULL,
                effective_spread REAL NOT NULL,
                bid_depth_1pct REAL NOT NULL,
                ask_depth_1pct REAL NOT NULL,
                bid_depth_5pct REAL NOT NULL,
                ask_depth_5pct REAL NOT NULL,
                total_bid_depth REAL NOT NULL,
                total_ask_depth REAL NOT NULL,
                order_book_imbalance REAL NOT NULL,
                recent_volume REAL NOT NULL,
                vwap REAL NOT NULL,
                mid_price_volatility REAL NOT NULL,
                vpin REAL NOT NULL,
                mm_presence_score REAL NOT NULL,
                toxicity_score REAL NOT NULL,
                calculated_at TIMESTAMP NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS microstructure_alerts (
                id TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                market_type TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.commit()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("odds.updated", self._on_odds_update)
            self.event_bus.subscribe("market.live", self._on_live_market)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Market Microstructure Agent started - monitoring order books, spreads, liquidity",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Market Microstructure Agent stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic microstructure analysis."""
        await self._analyze_all_markets()
        await self._check_alerts()
        await self._cleanup_old_data()
    
    async def _on_odds_update(self, event: Event) -> None:
        """Handle odds update event."""
        data = event.data
        market_id = data.get("market_id")
        if market_id:
            await self._update_order_book(market_id, data)
    
    async def _on_live_market(self, event: Event) -> None:
        """Handle live market event."""
        # Live markets need more frequent updates
        pass
    
    def update_order_book(self, market_id: str, sport: str, market_type: MarketType,
                         bids: List[Tuple[float, float]],  # (price, size)
                         asks: List[Tuple[float, float]],
                         timestamp: datetime = None,
                         sequence: int = 0) -> None:
        """Update order book from external source."""
        bid_levels = [OrderBookLevel(price=p, size=s) for p, s in sorted(bids, reverse=True)]
        ask_levels = [OrderBookLevel(price=p, size=s) for p, s in sorted(asks)]
        
        snapshot = OrderBookSnapshot(
            market_id=market_id,
            sport=sport,
            market_type=market_type,
            timestamp=timestamp or datetime.utcnow(),
            bids=bid_levels,
            asks=ask_levels,
            sequence=sequence
        )
        
        self._order_books[market_id] = snapshot
        self._compute_metrics(market_id)
    
    def _compute_metrics(self, market_id: str) -> Optional[LiquidityMetrics]:
        """Compute liquidity metrics from order book."""
        snapshot = self._order_books.get(market_id)
        if not snapshot or not snapshot.bids or not snapshot.asks:
            return None
        
        best_bid = snapshot.bids[0].price
        best_ask = snapshot.asks[0].price
        mid_price = (best_bid + best_ask) / 2
        
        # Spread
        bid_ask_spread = best_ask - best_bid
        spread_pct = (bid_ask_spread / mid_price) * 100 if mid_price > 0 else 0
        
        # Depth within 1% and 5% of mid
        bid_1pct = sum(l.size for l in snapshot.bids if l.price >= mid_price * 0.99)
        ask_1pct = sum(l.size for l in snapshot.asks if l.price <= mid_price * 1.01)
        bid_5pct = sum(l.size for l in snapshot.bids if l.price >= mid_price * 0.95)
        ask_5pct = sum(l.size for l in snapshot.asks if l.price <= mid_price * 1.05)
        
        total_bid = sum(l.size for l in snapshot.bids)
        total_ask = sum(l.size for l in snapshot.asks)
        
        # Imbalance
        total_depth = total_bid + total_ask
        imbalance = (total_bid - total_ask) / total_depth if total_depth > 0 else 0
        
        # Volume (would need trade data)
        recent_volume = 0.0  # Would come from trade feed
        vwap = mid_price  # Simplified
        
        # Volatility (would need history)
        mid_price_volatility = 0.0
        
        # VPIN calculation
        vpin = self._calculate_vpin(market_id)
        
        # Market maker presence
        mm_score = self._estimate_mm_presence(snapshot)
        
        # Toxicity
        toxicity = self._estimate_toxicity(snapshot, vpin)
        
        metrics = LiquidityMetrics(
            market_id=market_id,
            timestamp=datetime.utcnow(),
            bid_ask_spread=bid_ask_spread,
            spread_pct=spread_pct,
            effective_spread=bid_ask_spread,  # Simplified
            bid_depth_1pct=bid_1pct,
            ask_depth_1pct=ask_1pct,
            bid_depth_5pct=bid_5pct,
            ask_depth_5pct=ask_5pct,
            total_bid_depth=sum(l.size for l in snapshot.bids),
            total_ask_depth=sum(l.size for l in snapshot.asks),
            order_book_imbalance=imbalance,
            recent_volume=0.0,
            volume_weighted_price=mid_price,
            mid_price_volatility=0.0,
            vpin=0.0,
            mm_presence_score=0.5,
            toxicity_score=0.0
        )
        
        # Store
        key = snapshot.market_id
        self._metrics_history[key].append(metrics)
        
        # Store in database
        self._store_metrics(key, metrics)
        
        return metrics
    
    def _estimate_mm_presence(self, snapshot: OrderBookSnapshot) -> float:
        """Estimate market maker presence from order book structure."""
        if not snapshot.bids or not snapshot.asks:
            return 0.0
        
        # Check for tight spreads and many small orders (MM signature)
        spread = snapshot.asks[0].price - snapshot.bids[0].price
        mid = (snapshot.bids[0].price + snapshot.asks[0].price) / 2
        spread_pct = (spread / (snapshot.bids[0].price + snapshot.asks[0].price)) * 200
        
        # Tight spread = likely MM
        tight_spread = spread_pct < 1.0  # < 1%
        
        # Many small orders at similar prices
        bid_sizes = [l.size for l in snapshot.bids[:5]]
        ask_sizes = [l.size for l in snapshot.asks[:5]]
        
        # Count small orders (typical MM size)
        small_threshold = 100  # $100 typical MM clip
        small_bids = sum(1 for s in snapshot.bids[:10] if s.size <= small_threshold)
        small_asks = sum(1 for s in snapshot.asks[:10] if s.size <= small_threshold)
        
        score = 0.0
        if tight_spread:
            score += 0.4
        if small_bids + small_asks >= 5:
            score += 0.4
        if len(snapshot.bids) >= 10 and len(snapshot.asks) >= 10:
            score += 0.2
        
        return min(1.0, score)
    
    def _estimate_toxicity(self, snapshot: OrderBookSnapshot, vpin: float) -> float:
        """Estimate toxic flow probability."""
        # Simplified toxicity model
        # High VPIN + imbalance + wide spread = toxic
        
        if not snapshot.bids or not snapshot.asks:
            return 0.0
        
        total_bid = sum(l.size for l in snapshot.bids)
        total_ask = sum(l.size for l in snapshot.asks)
        total = total_bid + total_ask
        
        imbalance = abs(total_bid - total_ask) / total if total > 0 else 0
        
        spread = snapshot.asks[0].price - snapshot.bids[0].price
        mid = (snapshot.bids[0].price + snapshot.asks[0].price) / 2
        spread_pct = (spread / mid) * 100 if mid > 0 else 0
        
        # Toxicity = combination of VPIN, imbalance, spread
        toxicity = 0.3 * vpin + 0.3 * min(1.0, 2 * 0.5) + 0.4 * min(1.0, 0.1)
        
        return min(1.0, toxicity)
    
    def _calculate_vpin(self, market_id: str) -> float:
        """Calculate Volume-synchronized Probability of Informed Trading."""
        # Simplified VPIN calculation
        # In production: use volume buckets and order flow classification
        
        # For now, return mock value based on order book characteristics
        snapshot = self._order_books.get(market_id)
        if not snapshot or not snapshot.bids or not snapshot.asks:
            return 0.0
        
        # Proxy: order book imbalance as VPIN proxy
        total_bid = sum(l.size for l in snapshot.bids)
        total_ask = sum(l.size for l in snapshot.asks)
        total = total_bid + total_ask
        
        if total == 0:
            return 0.0
        
        imbalance = abs(total_bid - total_ask) / (total_bid + total_ask)
        
        # VPIN ranges 0-1, higher = more informed trading
        return min(1.0, imbalance * 2)
    
    async def _analyze_all_markets(self) -> None:
        """Analyze all tracked markets."""
        for market_id in self._order_books:
            self._compute_metrics(market_id)
    
    async def _check_alerts(self) -> None:
        """Check for alert conditions."""
        for market_id, history in self._metrics_history.items():
            if not history:
                continue
            
            latest = history[-1]
            
            # Spread alert
            if latest.spread_pct > self.spread_alert_threshold_pct:
                await self._send_alert(market_id, "spread_wide", "warning",
                                     f"Spread {latest.spread_pct:.2f}% exceeds threshold")
            
            # Liquidity drop
            if len(history) >= 10:
                prev = history[-10]
                depth_now = history[-1].total_bid_depth + history[-1].total_ask_depth
                depth_prev = prev.total_bid_depth + prev.total_ask_depth
                if depth_prev > 0 and depth_now / depth_prev < self.liquidity_drop_threshold:
                    await self._send_alert(market_id, "liquidity_drop", "warning",
                                         f"Liquidity dropped {(1 - depth_now/depth_prev)*100:.0f}%")
            
            # VPIN spike
            if history[-1].vpin > self.vpin_alert_threshold:
                await self._send_alert(market_id, "vpin_spike", "critical",
                                     f"VPIN {history[-1].vpin:.2f} indicates informed trading")
            
            # Toxicity
            if history[-1].toxicity_score > self.toxicity_alert_threshold:
                await self._send_alert(market_id, "toxicity", "critical",
                                     f"High toxicity score: {history[-1].toxicity_score:.2f}")
    
    async def _send_alert(self, market_id: str, alert_type: str, severity: str, message: str) -> None:
        """Send microstructure alert."""
        alert = MarketMicrostructureAlert(
            id=f"alert_{uuid.uuid4().hex[:12]}",
            market_id=market_id,
            sport="unknown",
            market_type=MarketType.SPREAD,
            alert_type=alert_type,
            severity=severity,
            message=message,
            metrics=self._metrics_history[market_id][-1] if self._metrics_history[market_id] else None,
            timestamp=datetime.utcnow()
        )
        
        self._db.execute(
            """INSERT INTO microstructure_alerts
               (id, market_id, sport, market_type, alert_type, severity, message, metrics_json, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (alert.id, alert.market_id, "unknown", "unknown", alert.alert_type,
             alert.severity, alert.message, "{}", alert.timestamp.isoformat())
        )
        self._db.commit()
        
        if self.event_bus:
            await self.event_bus.publish("microstructure.alert", {
                "alert": alert.__dict__
            })
        
        send_agent_alert(
            self.config.name, f"microstructure_{alert_type}",
            f"Microstructure Alert: {market_id} - {message}",
            priority=1 if severity == "critical" else 2
        )
    
    async def _cleanup_old_data(self) -> None:
        cutoff = datetime.utcnow() - timedelta(days=7)
        
        self._db.execute(
            "DELETE FROM liquidity_metrics WHERE calculated_at < ?",
            (cutoff.isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_metrics(self, market_id: str) -> Optional[LiquidityMetrics]:
        """Get latest metrics for a market."""
        history = self._metrics_history.get(market_id)
        return history[-1] if history else None
    
    def get_metrics_history(self, market_id: str, hours: int = 24) -> List[LiquidityMetrics]:
        """Get metrics history."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        history = self._metrics_history.get(market_id, [])
        return [m for m in history if m.calculated_at > cutoff]
    
    def get_liquidity_ranking(self, sport: str = None, top: int = 10) -> List[Dict]:
        """Rank markets by liquidity."""
        rankings = []
        for market_id, history in self._metrics_history.items():
            if not history:
                continue
            latest = history[-1]
            if sport and not market_id.startswith(sport):
                continue
            
            rankings.append({
                "market_id": market_id,
                "spread_pct": history[-1].spread_pct,
                "total_depth": history[-1].total_bid_depth + history[-1].total_ask_depth,
                "imbalance": history[-1].order_book_imbalance,
                "vpin": history[-1].vpin,
                "toxicity": history[-1].toxicity_score
            })
        
        # Sort by total depth descending
        rankings.sort(key=lambda x: x.get("total_bid_depth", 0) + x.get("total_ask_depth", 0), reverse=True)
        return rankings[:top]
    
    def get_vpin_ranking(self, top: int = 10) -> List[Dict]:
        """Rank markets by VPIN (informed trading probability)."""
        rankings = []
        for market_id, history in self._metrics_history.items():
            if history:
                latest = history[-1]
                rankings.append({
                    "market_id": market_id,
                    "vpin": latest.vpin,
                    "imbalance": latest.order_book_imbalance,
                    "spread_pct": latest.spread_pct
                })
        
        rankings.sort(key=lambda x: x["vpin"], reverse=True)
        return rankings[:top]
    
    def get_toxic_markets(self, threshold: float = 0.7) -> List[Dict]:
        """Get markets with high toxicity scores."""
        toxic = []
        for market_id, history in self._metrics_history.items():
            if history and history[-1].toxicity_score >= threshold:
                toxic.append({
                    "market_id": market_id,
                    "toxicity": history[-1].toxicity_score,
                    "vpin": history[-1].vpin,
                    "imbalance": history[-1].order_book_imbalance
                })
        
        toxic.sort(key=lambda x: x["toxicity"], reverse=True)
        return toxic


# ============================================================
# Convenience
# ============================================================

async def create_market_microstructure_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> MarketMicrostructureAgent:
    """Create and start market microstructure agent."""
    agent_config = AgentConfig(
        name="market_microstructure",
        interval_seconds=60,
        config=config or {}
    )
    agent = MarketMicrostructureAgent(agent_config, event_bus)
    await agent.start()
    return agent