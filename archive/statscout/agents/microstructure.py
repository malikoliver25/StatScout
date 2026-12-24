"""
MarketMicrostructureAgent - Market microstructure analysis for sports betting.

Implements:
- VPIN (Volume-synchronized Probability of Informed Trading)
- Adverse selection detection
- Toxicity score per book/market
- Order flow toxicity analysis
- Integration with SharpMoneyTracker
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum
import asyncio
import json
import math
import statistics

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class MicrostructureSignal(str, Enum):
    """Types of microstructure signals."""
    VPIN_HIGH = "vpin_high"                    # VPIN exceeds threshold
    ADVERSE_SELECTION = "adverse_selection"    # Detected informed flow
    TOXICITY_SPIKE = "toxicity_spike"          # Sudden toxicity increase
    ORDER_IMBALANCE = "order_imbalance"        # Large order flow imbalance
    LIQUIDITY_DROP = "liquidity_drop"          # Liquidity withdrawal


@dataclass
class OrderFlowData:
    """Order flow data point."""
    timestamp: datetime
    book: str
    market: str
    side: str  # "buy" (back) or "sell" (lay)
    volume: float
    price: float
    price_change: float = 0.0


@dataclass
class VPINResult:
    """VPIN calculation result."""
    book: str
    market: str
    vpin: float  # 0-1, probability of informed trading
    toxicity: float  # 0-1, order flow toxicity
    volume_buckets: int
    buy_volume: float
    sell_volume: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class AdverseSelectionResult:
    """Adverse selection detection result."""
    book: str
    market: str
    detected: bool
    confidence: float  # 0-1
    signal_type: MicrostructureSignal
    price_impact: float
    volume_imbalance: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ToxicityMetrics:
    """Toxicity metrics per book/market."""
    book: str
    market: str
    toxicity_score: float  # 0-1
    vpin: float
    adverse_selection_rate: float
    avg_price_impact: float
    liquidity_score: float
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class MicrostructureConfig:
    """Configuration for Market Microstructure Agent."""
    # VPIN parameters
    vpin_bucket_volume: float = 10000.0  # Volume per bucket
    vpin_window: int = 50  # Number of buckets for VPIN calculation
    vpin_threshold: float = 0.6  # VPIN alert threshold
    
    # Adverse selection
    adverse_selection_threshold: float = 0.7  # Confidence threshold
    min_volume_for_detection: float = 1000.0
    
    # Toxicity
    toxicity_window_hours: int = 24
    toxicity_spike_threshold: float = 0.3  # Relative increase
    
    # Order flow
    order_imbalance_threshold: float = 0.7  # Buy/sell imbalance ratio
    min_orders_for_imbalance: int = 10
    
    # Book-specific configs
    book_configs: Dict[str, Dict] = field(default_factory=dict)


class MarketMicrostructureAgent(BaseAgent):
    """
    Market Microstructure Agent - Analyzes order flow for informed trading.
    
    Responsibilities:
    - Calculate VPIN from order flow data
    - Detect adverse selection (informed flow vs noise)
    - Compute toxicity scores per book/market
    - Alert on microstructure anomalies
    - Integrate with SharpMoneyTracker for signal confirmation
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.mc_config = MicrostructureConfig(**config.config.get("microstructure", {}))
        self._db = None
        
        # Order flow buffers (book -> market -> deque of OrderFlowData)
        self._order_flows: Dict[str, Dict[str, deque]] = defaultdict(lambda: defaultdict(deque))
        
        # Volume buckets for VPIN (book -> market -> list of (buy_vol, sell_vol))
        self._volume_buckets: Dict[str, Dict[str, List[Tuple[float, float]]]] = \
            defaultdict(lambda: defaultdict(list))
        
        # Current bucket accumulation
        self._current_bucket: Dict[str, Dict[str, Dict[str, float]]] = \
            defaultdict(lambda: defaultdict(lambda: {"buy": 0.0, "sell": 0.0}))
        
        # Results cache
        self._vpin_results: Dict[str, VPINResult] = {}
        self._adverse_selection_results: Dict[str, AdverseSelectionResult] = {}
        self._toxicity_metrics: Dict[str, ToxicityMetrics] = {}
        
        # Last price per book/market for price impact
        self._last_prices: Dict[str, float] = {}
        
    async def _on_start(self) -> None:
        """Initialize microstructure agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("odds.tick", self._on_odds_tick)
            self.event_bus.subscribe("order.flow", self._on_order_flow)
            self.event_bus.subscribe("sharp.money.detected", self._on_sharp_money)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Market Microstructure Agent started",
        #     priority=2
        # )
        print("[MarketMicrostructureAgent] Started with VPIN, adverse selection, toxicity")
    
    async def _on_stop(self) -> None:
        if self._db:
            self._db.close()
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Market Microstructure Agent stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic microstructure analysis."""
        await self._compute_vpin_all()
        await self._detect_adverse_selection_all()
        await self._update_toxicity_metrics()
        await self._check_alerts()
    
    async def _on_odds_tick(self, event: Event) -> None:
        """Process odds tick for order flow inference."""
        data = event.data
        book = data.get("book", "")
        market = data.get("market", "")
        price = data.get("price", 0)
        volume = data.get("volume", 0)
        
        if not book or not market or price <= 0:
            return
        
        # Infer side from price movement
        key = f"{book}:{market}"
        last_price = self._last_prices.get(key, price)
        price_change = price - last_price
        self._last_prices[key] = price
        
        if volume > 0:
            side = "buy" if price_change > 0 else "sell" if price_change < 0 else "unknown"
            if side != "unknown":
                flow = OrderFlowData(
                    timestamp=datetime.utcnow(),
                    book=book,
                    market=market,
                    side=side,
                    volume=volume,
                    price=price,
                    price_change=price_change
                )
                await self._process_order_flow(flow)
    
    async def _on_order_flow(self, event: Event) -> None:
        """Process explicit order flow data."""
        data = event.data
        flow = OrderFlowData(
            timestamp=datetime.fromisoformat(data.get("timestamp", datetime.utcnow().isoformat())),
            book=data.get("book", ""),
            market=data.get("market", ""),
            side=data.get("side", ""),
            volume=data.get("volume", 0),
            price=data.get("price", 0),
            price_change=data.get("price_change", 0)
        )
        await self._process_order_flow(flow)
    
    async def _process_order_flow(self, flow: OrderFlowData) -> None:
        """Process order flow data point."""
        key = f"{flow.book}:{flow.market}"
        
        # Add to order flow buffer
        self._order_flows[flow.book][flow.market].append(flow)
        
        # Keep buffer bounded (last 10000 orders)
        if len(self._order_flows[flow.book][flow.market]) > 10000:
            self._order_flows[flow.book][flow.market].popleft()
        
        # Accumulate volume bucket
        bucket = self._current_bucket[flow.book][flow.market]
        bucket[flow.side] += flow.volume
        
        # Check if bucket is full
        total_vol = bucket["buy"] + bucket["sell"]
        if total_vol >= self.mc_config.vpin_bucket_volume:
            # Bucket complete - add to VPIN buckets
            self._volume_buckets[flow.book][flow.market].append(
                (bucket["buy"], bucket["sell"])
            )
            
            # Keep only last N buckets
            if len(self._volume_buckets[flow.book][flow.market]) > self.mc_config.vpin_window:
                self._volume_buckets[flow.book][flow.market] = \
                    self._volume_buckets[flow.book][flow.market][-self.mc_config.vpin_window:]
            
            # Reset bucket
            self._current_bucket[flow.book][flow.market] = {"buy": 0.0, "sell": 0.0}
    
    async def _on_sharp_money(self, event: Event) -> None:
        """Receive sharp money signals for confirmation."""
        data = event.data
        book = data.get("book", "")
        market = data.get("market", "")
        confidence = data.get("confidence", 0)
        
        # Could use this to validate VPIN/adverse selection signals
        pass
    
    async def _compute_vpin_all(self) -> None:
        """Compute VPIN for all book/market pairs."""
        for book, markets in self._volume_buckets.items():
            for market, buckets in markets.items():
                if len(buckets) < 10:  # Minimum buckets
                    continue
                
                vpin_result = self._compute_vpin(book, market, buckets)
                if vpin_result:
                    self._vpin_results[f"{book}:{market}"] = vpin_result
                    
                    # Publish VPIN result
                    if self.event_bus:
                        await self.event_bus.publish("microstructure.vpin", {
                            "book": book,
                            "market": market,
                            "vpin": vpin_result.vpin,
                            "toxicity": vpin_result.toxicity,
                            "buy_volume": vpin_result.buy_volume,
                            "sell_volume": vpin_result.sell_volume,
                            "timestamp": vpin_result.timestamp.isoformat()
                        })
    
    def _compute_vpin(self, book: str, market: str, 
                       buckets: List[Tuple[float, float]]) -> Optional[VPINResult]:
        """Compute VPIN using Easley et al. (2012) methodology.
        
        VPIN = (1/n) * sum(|buy_vol - sell_vol|) / (buy_vol + sell_vol)
        where n is number of volume buckets.
        
        Toxicity = buy_vol * sell_vol / (buy_vol + sell_vol)^2 * price_variance
        """
        if not buckets:
            return None
        
        # Use last N buckets
        n = min(len(buckets), self.mc_config.vpin_window)
        recent_buckets = buckets[-n:]
        
        # VPIN calculation
        total_vpin = 0.0
        total_buy = 0.0
        total_sell = 0.0
        
        for buy_vol, sell_vol in recent_buckets:
            total_vol = buy_vol + sell_vol
            if total_vol > 0:
                total_vpin += abs(buy_vol - sell_vol) / total_vol
                total_buy += buy_vol
                total_sell += sell_vol
        
        vpin = total_vpin / n if n > 0 else 0.0
        
        # Toxicity calculation (simplified)
        # High when both buy and sell volumes are high (disagreement)
        toxicity = 0.0
        if total_buy + total_sell > 0:
            toxicity = (total_buy * total_sell) / ((total_buy + total_sell) ** 2)
        
        # Price variance component (simplified)
        key = f"{book}:{market}"
        if key in self._order_flows and market in self._order_flows[book]:
            flows = list(self._order_flows[book][market])
            if len(flows) > 1:
                price_changes = [f.price_change for f in flows if f.price_change != 0]
                if price_changes:
                    price_var = statistics.variance(price_changes) if len(price_changes) > 1 else 0
                    toxicity *= (1 + min(price_var * 100, 1.0))  # Scale price variance
        
        return VPINResult(
            book=book,
            market=market,
            vpin=min(1.0, vpin),
            toxicity=min(1.0, toxicity),
            volume_buckets=n,
            buy_volume=total_buy,
            sell_volume=total_sell
        )
    
    async def _detect_adverse_selection_all(self) -> None:
        """Detect adverse selection for all book/market pairs."""
        for book, markets in self._order_flows.items():
            for market, flows in markets.items():
                if len(flows) < self.mc_config.min_orders_for_imbalance:
                    continue
                
                result = self._detect_adverse_selection(book, market, list(flows))
                if result and result.detected:
                    key = f"{book}:{market}"
                    self._adverse_selection_results[key] = result
                    
                    if self.event_bus:
                        await self.event_bus.publish("microstructure.adverse_selection", {
                            "book": book,
                            "market": market,
                            "detected": True,
                            "confidence": result.confidence,
                            "signal_type": result.signal_type.value,
                            "price_impact": result.price_impact,
                            "volume_imbalance": result.volume_imbalance,
                            "timestamp": result.timestamp.isoformat()
                        })
    
    def _detect_adverse_selection(self, book: str, market: str, 
                                   flows: List[OrderFlowData]) -> Optional[AdverseSelectionResult]:
        """Detect adverse selection using order flow toxicity.
        
        Informed traders:
        - Trade aggressively (large volume)
        - Move price in their direction
        - Cause permanent price impact
        """
        if len(flows) < self.mc_config.min_orders_for_imbalance:
            return None
        
        # Recent flows (last window)
        recent_flows = flows[-50:]
        
        # Volume imbalance
        buy_vol = sum(f.volume for f in recent_flows if f.side == "buy")
        sell_vol = sum(f.volume for f in recent_flows if f.side == "sell")
        total_vol = buy_vol + sell_vol
        
        if total_vol < self.mc_config.min_volume_for_detection:
            return None
        
        volume_imbalance = abs(buy_vol - sell_vol) / total_vol
        
        # Price impact analysis
        buy_flows = [f for f in recent_flows if f.side == "buy"]
        sell_flows = [f for f in recent_flows if f.side == "sell"]
        
        # Average price change after buy vs sell orders
        buy_price_impact = 0.0
        sell_price_impact = 0.0
        
        if buy_flows:
            # Price change following buy orders
            for i, f in enumerate(buy_flows[:-1]):
                if i + 1 < len(recent_flows):
                    next_flow = recent_flows[recent_flows.index(f) + 1]
                    buy_price_impact += next_flow.price - f.price
            buy_price_impact /= len(buy_flows)
        
        if sell_flows:
            for i, f in enumerate(sell_flows[:-1]):
                if i + 1 < len(recent_flows):
                    next_flow = recent_flows[recent_flows.index(f) + 1]
                    sell_price_impact += next_flow.price - f.price
            sell_price_impact /= len(sell_flows)
        
        # Net price impact (informed trades move price in their direction)
        net_price_impact = buy_price_impact - sell_price_impact
        
        # Adverse selection detected when:
        # 1. High volume imbalance
        # 2. Price moves in direction of larger side
        # 3. VPIN is elevated
        vpin_key = f"{book}:{market}"
        vpin = self._vpin_results.get(vpin_key)
        vpin_val = vpin.vpin if vpin else 0.0
        
        confidence = 0.0
        detected = False
        signal_type = MicrostructureSignal.ORDER_IMBALANCE
        
        if volume_imbalance > self.mc_config.order_imbalance_threshold:
            confidence += 0.4
            detected = True
        
        # Check if price moved with the larger side
        if buy_vol > sell_vol and net_price_impact > 0:
            confidence += 0.3
        elif sell_vol > buy_vol and net_price_impact < 0:
            confidence += 0.3
        
        if vpin_val > self.mc_config.vpin_threshold:
            confidence += 0.3
            signal_type = MicrostructureSignal.ADVERSE_SELECTION
        
        confidence = min(1.0, confidence)
        
        if detected and confidence >= self.mc_config.adverse_selection_threshold:
            return AdverseSelectionResult(
                book=book,
                market=market,
                detected=True,
                confidence=confidence,
                signal_type=signal_type,
                price_impact=net_price_impact,
                volume_imbalance=volume_imbalance
            )
        
        return AdverseSelectionResult(
            book=book,
            market=market,
            detected=False,
            confidence=confidence,
            signal_type=signal_type,
            price_impact=net_price_impact,
            volume_imbalance=volume_imbalance
        )
    
    async def _update_toxicity_metrics(self) -> None:
        """Update toxicity metrics per book/market."""
        for book, markets in self._vpin_results.items():
            book_name, market_name = book.split(":", 1)
            vpin_result = markets
            
            # Get adverse selection rate
            adverse_results = [r for k, r in self._adverse_selection_results.items() 
                              if k.startswith(f"{book_name}:{market_name}")]
            adverse_rate = sum(1 for r in adverse_results if r.detected) / max(len(adverse_results), 1)
            
            # Liquidity score (inverse of price impact per volume)
            flows = self._order_flows.get(book_name, {}).get(market_name, [])
            liquidity_score = 1.0
            if flows:
                total_vol = sum(f.volume for f in flows)
                total_price_change = sum(abs(f.price_change) for f in flows)
                if total_vol > 0:
                    liquidity_score = 1.0 / (1.0 + total_price_change / total_vol * 1000)
            
            toxicity = ToxicityMetrics(
                book=book_name,
                market=market_name,
                toxicity_score=vpin_result.toxicity,
                vpin=vpin_result.vpin,
                adverse_selection_rate=adverse_rate,
                avg_price_impact=0.0,  # Could compute from flows
                liquidity_score=liquidity_score
            )
            
            self._toxicity_metrics[book] = toxicity
            
            if self.event_bus:
                await self.event_bus.publish("microstructure.toxicity", {
                    "book": book_name,
                    "market": market_name,
                    "toxicity_score": toxicity.toxicity_score,
                    "vpin": toxicity.vpin,
                    "adverse_selection_rate": toxicity.adverse_selection_rate,
                    "liquidity_score": toxicity.liquidity_score,
                    "timestamp": toxicity.last_updated.isoformat()
                })
    
    async def _check_alerts(self) -> None:
        """Check for microstructure alerts."""
        for key, vpin_result in self._vpin_results.items():
            book, market = key.split(":", 1)
            
            # VPIN alert
            if vpin_result.vpin > self.mc_config.vpin_threshold:
                await self._emit_alert(MicrostructureSignal.VPIN_HIGH, {
                    "book": book,
                    "market": market,
                    "vpin": vpin_result.vpin,
                    "threshold": self.mc_config.vpin_threshold
                })
            
            # Toxicity spike alert
            if key in self._toxicity_metrics:
                tox = self._toxicity_metrics[key]
                # Compare to historical average (simplified)
                if tox.toxicity_score > 0.7:
                    await self._emit_alert(MicrostructureSignal.TOXICITY_SPIKE, {
                        "book": book,
                        "market": market,
                        "toxicity": tox.toxicity_score,
                        "vpin": tox.vpin
                    })
    
    async def _compute_live_feature_vectors(self) -> None:
        """Compute and store live feature vectors for scheduled pipeline consumption."""
        import time
        import json
        
        # Group by event_id - need to infer from market data
        # For now, use market as proxy for event grouping
        event_features = defaultdict(lambda: {
            "vpin": {},
            "steam": {},
            "news": {},
            "micro": {}
        })
        
        # Add VPIN and toxicity features
        for key, vpin_result in self._vpin_results.items():
            book, market = key.split(":", 1)
            tox = self._toxicity_metrics.get(key)
            adverse = self._adverse_selection_results.get(key)
            
            # Use market as event_id proxy (would need proper mapping in production)
            event_id = market
            
            event_features[event_id]["micro"][f"{book}_vpin"] = vpin_result.vpin
            event_features[event_id]["micro"][f"{book}_toxicity"] = tox.toxicity_score if tox else 0
            event_features[event_id]["micro"][f"{book}_buy_vol"] = vpin_result.buy_volume
            event_features[event_id]["micro"][f"{book}_sell_vol"] = vpin_result.sell_volume
            
            if adverse and adverse.detected:
                event_features[event_id]["micro"][f"{book}_adverse_sel"] = {
                    "confidence": adverse.confidence,
                    "signal_type": adverse.signal_type.value,
                    "price_impact": adverse.price_impact,
                    "vol_imbalance": adverse.volume_imbalance
                }
        
        # Store feature vectors in database
        now = time.time()
        expires_at = now + 3600  # 1 hour TTL
        
        # Clean up expired rows first
        try:
            self._db.execute("DELETE FROM live_feature_vectors WHERE expires_at < ?", (now,))
            self._db.commit()
        except Exception as e:
            print(f"[MarketMicrostructureAgent] Failed to clean expired feature vectors: {e}")
        
        for event_id, features in event_features.items():
            if not features["micro"]:
                continue
                
            feature_json = json.dumps(features)
            
            try:
                self._db.execute("""
                    INSERT INTO live_feature_vectors 
                    (event_id, sport, feature_json, computed_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (event_id, "live", feature_json, now, expires_at))
                self._db.commit()
            except Exception as e:
                print(f"[MarketMicrostructureAgent] Failed to store feature vector: {e}")
    
    async def _run_once(self) -> None:
        """Periodic microstructure analysis."""
        await self._compute_vpin_all()
        await self._detect_adverse_selection_all()
        await self._update_toxicity_metrics()
        await self._check_alerts()
        await self._compute_live_feature_vectors()  # Store feature vectors for scheduled pipeline
    
    async def _emit_alert(self, signal_type: MicrostructureSignal, data: Dict) -> None:
        """Emit alert via event bus."""
        if not self.event_bus:
            return
        
        await self.event_bus.publish("microstructure.alert", {
            "signal_type": signal_type.value,
            "data": data,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        send_agent_alert(
            self.config.name, "alert",
            f"Microstructure alert: {signal_type.value}",
            priority=1 if signal_type in [MicrostructureSignal.ADVERSE_SELECTION, MicrostructureSignal.TOXICITY_SPIKE] else 2
        )
    
    # Public methods for external queries
    
    def get_vpin(self, book: str, market: str) -> Optional[VPINResult]:
        """Get current VPIN for book/market."""
        return self._vpin_results.get(f"{book}:{market}")
    
    def get_toxicity(self, book: str, market: str) -> Optional[ToxicityMetrics]:
        """Get current toxicity metrics for book/market."""
        return self._toxicity_metrics.get(f"{book}:{market}")
    
    def get_adverse_selection(self, book: str, market: str) -> Optional[AdverseSelectionResult]:
        """Get latest adverse selection result."""
        return self._adverse_selection_results.get(f"{book}:{market}")
    
    def get_all_toxicity_metrics(self) -> Dict[str, ToxicityMetrics]:
        """Get all toxicity metrics."""
        return self._toxicity_metrics.copy()
    
    async def set_regime(self, regime: str) -> None:
        """Update regime for parameter adjustment."""
        # Could adjust thresholds based on regime
        if regime == "high_vol":
            self.mc_config.vpin_threshold = 0.5  # Lower threshold in high vol
            self.mc_config.adverse_selection_threshold = 0.6
        elif regime == "low_vol":
            self.mc_config.vpin_threshold = 0.7
            self.mc_config.adverse_selection_threshold = 0.8


async def create_microstructure_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> MarketMicrostructureAgent:
    """Create and start Market Microstructure Agent."""
    if config is None:
        config = AgentConfig(
            name="microstructure",
            interval_seconds=60,  # Run every minute
            enabled=True,
            config={
                "microstructure": {
                    "vpin_bucket_volume": 10000.0,
                    "vpin_window": 50,
                    "vpin_threshold": 0.6,
                    "adverse_selection_threshold": 0.7,
                    "min_volume_for_detection": 1000.0,
                    "toxicity_window_hours": 24,
                    "toxicity_spike_threshold": 0.3,
                    "order_imbalance_threshold": 0.7,
                    "min_orders_for_imbalance": 10
                }
            }
        )
    agent = MarketMicrostructureAgent(config, event_bus)
    await agent._on_start()
    return agent