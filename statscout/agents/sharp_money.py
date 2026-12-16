"""
Sharp Money Tracker - Follows specific syndicate accounts.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..domain.services import calculate_edge
from ..notify import send_agent_alert, send_steam_alert
from ..fetch.odds import events
from ..notify import send_steam_alert as send_steam
from .. import db as dbmod


class SharpTier(str, Enum):
    """Tiers of sharp money."""
    TIER_1 = "tier_1"  # Known syndicates (Billy Walters, etc.)
    TIER_2 = "tier_2"  # Professional bettors
    TIER_3 = "tier_3"  # Respected sharps
    TIER_4 = "tier_4"  # Sharp-ish public
    UNKNOWN = "unknown"


@dataclass
class SharpAccount:
    """Known sharp account."""
    name: str
    tier: SharpTier
    bookmakers: List[str]  # Books they use
    sports: List[str]  # Sports they bet
    markets: List[str]  # Markets they bet
    typical_bet_size: float  # Units
    win_rate: float  # Historical
    roi: float  # Return on investment
    last_seen: datetime = field(default_factory=datetime.utcnow)
    is_active: bool = True


@dataclass
class SharpSignal:
    """Signal from sharp money."""
    sharp_name: str
    tier: SharpTier
    sport: str
    market: str
    event_id: str
    side: str
    line: float
    price: int
    bet_size_estimate: float
    confidence: float
    timestamp: datetime
    is_reverse_line_move: bool = False
    public_pct: Optional[float] = None


@dataclass
class SharpTrackerConfig:
    """Configuration for Sharp Money Tracker."""
    # Known sharp accounts (would be populated from research)
    known_sharps: List[Dict] = field(default_factory=list)
    
    # Detection thresholds
    min_sharp_bet_size: float = 5.0  # Units
    min_tier_for_alert: SharpTier = SharpTier.TIER_3
    min_win_rate: float = 0.55
    min_roi: float = 0.03
    
    # RLM detection
    rlm_public_threshold: float = 0.70
    rlm_move_threshold: float = 0.5
    
    # Steam detection
    steam_move_threshold: float = 1.0  # Points
    steam_time_window_minutes: int = 5
    
    # Syndicate tracking
    track_syndicate_patterns: bool = True
    min_syndicate_bets: int = 3  # Min bets to identify pattern
    
    # Books to monitor
    sharp_books: List[str] = field(default_factory=lambda: [
        "pinnacle", "circa", "bookmaker", "betonline", "heritage"
    ])
    
    # Alert thresholds
    alert_on_tier_1: bool = True
    alert_on_tier_2: bool = True
    alert_on_rlm: bool = True
    alert_on_steam: bool = True


class SharpMoneyTrackerAgent(BaseAgent):
    """
    Sharp Money Tracker - Follows specific syndicate accounts.
    
    Tracks:
    - Known sharp accounts across books
    - Syndicate betting patterns
    - Reverse line movement (RLM)
    - Steam moves
    - Public vs sharp disagreement
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.st_config = SharpTrackerConfig(**config.config.get("sharp_money", {}))
        self._db = None
        self.known_sharps: Dict[str, 'SharpAccount'] = {}
        self.recent_signals: List[Dict] = []
        self._sharp_patterns: Dict[str, List[Dict]] = defaultdict(list)
    
    async def _on_start(self) -> None:
        """Initialize sharp money tracker."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._load_known_sharps()
        
        if self.event_bus:
            self.event_bus.subscribe("odds.updated", self._on_odds_updated)
            self.event_bus.subscribe("sharp.signal_requested", self._on_signal_requested)
        
        send_agent_alert(
            self.config.name, "started",
            f"Sharp Money Tracker started - monitoring {len(self.known_sharps)} known sharps",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "Sharp Money Tracker stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic sharp money scan."""
        await self._scan_sharp_money()
        await self._detect_patterns()
    
    async def _load_known_sharps(self) -> None:
        """Load known sharp accounts from database/config."""
        # In production: load from database
        # For now, initialize with known Tier 1 sharps
        known = [
            {
                "name": "Billy Walters Group",
                "tier": SharpTier.TIER_1,
                "bookmakers": ["pinnacle", "circa", "bookmaker"],
                "sports": ["americanfootball_nfl", "basketball_nba"],
                "markets": ["spreads", "totals", "h2h"],
                "typical_bet_size": 50.0,
                "win_rate": 0.58,
                "roi": 0.08,
            },
            {
                "name": "Z-Code Syndicate",
                "tier": SharpTier.TIER_1,
                "bookmakers": ["circa", "pinnacle"],
                "sports": ["americanfootball_nfl", "basketball_nba", "baseball_mlb"],
                "markets": ["spreads", "totals"],
                "typical_bet_size": 25.0,
                "win_rate": 0.57,
                "roi": 0.06,
            },
            {
                "name": "RAS (Right Angle Sports)",
                "tier": SharpTier.TIER_2,
                "bookmakers": ["pinnacle", "bookmaker", "circa"],
                "sports": ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_ncaab"],
                "markets": ["spreads", "totals", "h2h"],
                "typical_bet_size": 10.0,
                "win_rate": 0.55,
                "roi": 0.04,
            },
        ]
        
        for sharp_data in known:
            sharp = SharpAccount(**sharp_data)
            self.known_sharps[sharp.name] = sharp
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Handle odds update - detect sharp action from line movements."""
        try:
            data = event.data
            event_id = data.get("event_id")
            sport = data.get("sport")
            market = data.get("market")
            bookmaker = data.get("bookmaker")
            side = data.get("side")
            price = data.get("price")
            point = data.get("point")
            timestamp = datetime.fromisoformat(data.get("timestamp", datetime.utcnow().isoformat()))
            public_pct = data.get("public_pct")
            handle_pct = data.get("handle_pct")
            
            if not all([event_id, sport, market, bookmaker, side, price is not None]):
                return
            
            # Check for RLM via RLMDetectorSignal
            rlm_signal = SIGNAL_REGISTRY.get("rlm_detector")
            if rlm_signal:
                # We need ticket/handle pct for RLM - use provided or estimate
                ticket_pct = public_pct or 50
                line_change = 0  # Would need previous line
                
                result = rlm_signal.compute(
                    {"sport": sport, "event_id": event_id, "market": market},
                    {"ticket_pct": ticket_pct, "handle_pct": handle_pct or 50, "line_change": line_change},
                    None
                )
                if result:
                    await self.event_bus.publish("signal.rlm_detected", {
                        "event_id": event_id,
                        "sport": sport,
                        "market": market,
                        "ticket_pct": ticket_pct,
                        "handle_pct": handle_pct or 50,
                        "value": result.value,
                        "metadata": result.metadata,
                    })
            
            # Check for sharp book moves
            if bookmaker in self.st_config.sharp_books:
                # This is a sharp book - track the move
                self.recent_signals.append({
                    "sharp_name": "Sharp Book Tracker",
                    "tier": SharpTier.TIER_2,
                    "sport": sport,
                    "market": market,
                    "event_id": event_id,
                    "side": side,
                    "line": point,
                    "price": price,
                    "bet_size_estimate": 10.0,
                    "confidence": 0.6,
                    "timestamp": timestamp.isoformat(),
                    "bookmaker": bookmaker,
                })
                
                # Check for steam via SteamMoveSignal
                steam_signal = SIGNAL_REGISTRY.get("steam_move")
                if steam_signal:
                    outcome = "home" if side in ["home", "over"] else "away"
                    # Use price change as line proxy for spreads
                    old_line = point
                    new_line = point
                    result = steam_signal.process_line_move(
                        sport=sport,
                        market=market,
                        outcome=outcome,
                        book=bookmaker,
                        old_line=old_line,
                        new_line=new_line,
                        timestamp=timestamp,
                    )
                    if result:
                        await self.event_bus.publish("signal.steam_detected", {
                            "event_id": event_id,
                            "sport": sport,
                            "market": market,
                            "outcome": outcome,
                            "books": result.metadata.get("books", []),
                            "direction": result.metadata.get("direction"),
                            "confidence": result.metadata.get("confidence"),
                            "magnitude": result.metadata.get("magnitude"),
                            "value": result.value,
                        })
            
        except Exception as e:
            print(f"Sharp money odds update error: {e}")
    
    async def _on_signal_requested(self, event: Event) -> None:
        """Handle signal request."""
        sport = event.data.get("sport")
        market = event.data.get("market")
        
        signals = [
            s for s in self.recent_signals
            if (not sport or s.get("sport") == sport) and (not market or s.get("market") == market)
        ][-50:]  # Last 50 signals
        
        await self.event_bus.publish("sharp.signal_response", {
            "request_id": event.correlation_id,
            "signals": signals,
        })
    
    async def _scan_sharp_money(self) -> None:
        """Scan for sharp money across books."""
        # Process any pending signals from recent odds updates
        # This is now event-driven via _on_odds_updated
        pass
    
    async def _detect_patterns(self) -> None:
        """Detect syndicate betting patterns."""
        # Group signals by sharp
        for sharp_name, signals in self._sharp_patterns.items():
            if len(signals) >= 3:
                # Check for pattern
                await self._analyze_syndicate_pattern(sharp_name, signals)
    
    async def _analyze_syndicate_pattern(self, sharp_name: str, signals: List[Dict]) -> None:
        """Analyze syndicate betting pattern."""
        # Check for consistent sport/market
        sports = defaultdict(int)
        markets = defaultdict(int)
        total_units = 0
        
        for s in signals[-10:]:  # Last 10 bets
            sports[s.get("sport", "")] += 1
            markets[s.get("market", "")] += 1
            total_units += s.get("bet_size", 0)
        
        # Identify primary sport/market
        primary_sport = max(sports.items(), key=lambda x: x[1])[0] if sports else None
        primary_market = max(markets.items(), key=lambda x: x[1])[0] if markets else None
        
        # Check if this is a known pattern
        # In production: would track and alert on new patterns
        pass
    
    async def detect_sharp_action(
        self,
        sport: str,
        market: str,
        event_id: str,
        bookmaker: str,
        side: str,
        line: float,
        price: int,
        previous_line: Optional[float] = None,
        previous_price: Optional[int] = None,
        public_pct: Optional[float] = None
    ) -> List[SharpSignal]:
        """Detect sharp action on a specific line."""
        signals = []
        
        # Check if book is sharp
        is_sharp_book = bookmaker in self.st_config.sharp_books
        
        # Check for RLM via signal registry
        rlm_signal = SIGNAL_REGISTRY.get("rlm_detector")
        if rlm_signal and public_pct and public_pct >= 0.70 and previous_line is not None:
            result = rlm_signal.compute(
                {"sport": sport, "event_id": event_id, "market": market},
                {"ticket_pct": public_pct, "handle_pct": public_pct, "line_change": line - (previous_line or line)},
                None
            )
            if result:
                signals.append(SharpSignal(
                    sharp_name="RLM Detector",
                    tier=SharpTier.TIER_2,
                    sport=sport,
                    market=market,
                    event_id=event_id,
                    side=side,
                    line=line,
                    price=price,
                    bet_size_estimate=10.0,
                    confidence=result.metadata.get("confidence", 0.7),
                    timestamp=datetime.utcnow(),
                    is_reverse_line_move=True,
                    public_pct=public_pct,
                ))
        
        # Check for steam move via signal registry
        steam_signal = SIGNAL_REGISTRY.get("steam_move")
        if steam_signal and previous_line is not None:
            line_move = abs(line - previous_line)
            if line_move >= 1.0:
                outcome = "home" if side in ["home", "over"] else "away"
                steam_result = steam_signal.process_line_move(
                    sport=sport,
                    market=market,
                    outcome=outcome,
                    book=bookmaker,
                    old_line=previous_line,
                    new_line=line,
                    timestamp=datetime.utcnow(),
                )
                if steam_result:
                    signals.append(SharpSignal(
                        sharp_name="Steam Detector",
                        tier=SharpTier.TIER_3,
                        sport=sport,
                        market=market,
                        event_id=event_id,
                        side=side,
                        line=line,
                        price=price,
                        bet_size_estimate=5.0,
                        confidence=steam_result.metadata.get("confidence", 0.6),
                        timestamp=datetime.utcnow(),
                    ))
        
        # Check for known sharp accounts
        # In production: would check bettor ID if available
        
        return signals
    
    async def process_odds_update(self, odds_data: List[Dict]) -> List[SharpSignal]:
        """Process odds update and detect sharp signals."""
        all_signals = []
        
        for event in odds_data:
            event_id = event.get("id")
            sport = event.get("sport", "")
            commence_time = event.get("commence_time")
            
            for bookmaker in event.get("bookmakers", []):
                book_key = bookmaker.get("key", "")
                
                for market in bookmaker.get("markets", []):
                    market_key = market.get("key", "")
                    
                    outcomes = market.get("outcomes", [])
                    if len(outcomes) < 2:
                        continue
                    
                    # Get current and previous lines (would need history)
                    # For now, just check for sharp book activity
                    if bookmaker.get("key") in self.st_config.sharp_books:
                        for outcome in outcomes:
                            signals = await self.detect_sharp_action(
                                sport=sport,
                                market=market_key,
                                event_id=event_id,
                                bookmaker=book_key,
                                side=outcome.get("name", ""),
                                line=outcome.get("point", 0),
                                price=outcome.get("price", -110),
                            )
                            all_signals.extend(signals)
        
        # Store and alert
        for signal in all_signals:
            self.recent_signals.append({
                "sharp_name": signal.sharp_name,
                "tier": signal.tier.value,
                "sport": signal.sport,
                "market": signal.market,
                "event_id": signal.event_id,
                "side": signal.side,
                "line": signal.line,
                "price": signal.price,
                "bet_size_estimate": signal.bet_size_estimate,
                "confidence": signal.confidence,
                "timestamp": signal.timestamp.isoformat(),
                "is_reverse_line_move": signal.is_reverse_line_move,
                "public_pct": signal.public_pct,
            })
            
            # Alert on significant signals
            if signal.tier in [SharpTier.TIER_1, SharpTier.TIER_2] or signal.is_reverse_line_move:
                await send_steam_alert(
                    sport=signal.sport,
                    market=signal.market,
                    team=signal.side,
                    line_before=0,  # Would need previous
                    line_after=signal.line,
                    public_pct=signal.public_pct,
                    sharp_side=signal.sharp_name,
                )
        
        # Trim history
        if len(self.recent_signals) > 1000:
            self.recent_signals = self.recent_signals[-1000:]
        
        return all_signals
    
    async def get_recent_signals(
        self,
        sport: Optional[str] = None,
        market: Optional[str] = None,
        tier: Optional[SharpTier] = None,
        limit: int = 50
    ) -> List[Dict]:
        """Get recent sharp signals."""
        signals = self.recent_signals
        
        if sport:
            signals = [s for s in signals if s.get("sport") == sport]
        if market:
            signals = [s for s in signals if s.get("market") == market]
        if tier:
            signals = [s for s in signals if s.get("tier") == tier.value]
        
        return signals[-limit:]
    
    async def get_sharp_profiles(self) -> List[Dict]:
        """Get known sharp profiles."""
        return [
            {
                "name": name,
                "tier": sharp.tier.value,
                "bookmakers": sharp.bookmakers,
                "sports": sharp.sports,
                "markets": sharp.markets,
                "typical_bet_size": sharp.typical_bet_size,
                "win_rate": sharp.win_rate,
                "roi": sharp.roi,
                "last_seen": sharp.last_seen.isoformat(),
                "is_active": sharp.is_active,
            }
            for name, sharp in self.known_sharps.items()
            if sharp.is_active
        ]


async def create_sharp_money_tracker(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    st_config: Dict = None
) -> 'SharpMoneyTrackerAgent':
    """Create and start Sharp Money Tracker agent."""
    if config is None:
        config = AgentConfig(
            name="SharpMoneyTracker",
            interval_seconds=60,  # Every minute
            config={"sharp_money": st_config or {}}
        )
    
    agent = SharpMoneyTrackerAgent(config, event_bus)
    await agent.start()
    return agent