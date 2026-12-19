"""
LiveBettingAgent - Real-time in-play betting engine.

Handles:
- WebSocket feeds from multiple books
- Sub-500ms win probability updates
- Micro-arbitrage detection
- Live correlation updates
- In-play signal generation
"""
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum
import asyncio
import json
import math
import os
import statistics
import time
import uuid

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class InPlayState(str, Enum):
    """In-play game states."""
    PRE_GAME = "pre_game"
    Q1 = "q1"
    Q2 = "q2"
    Q3 = "q3"
    Q4 = "q4"
    HALFTIME = "halftime"
    OT = "overtime"
    FINAL = "final"
    LIVE = "live"


class LiveSignalType(str, Enum):
    """Types of live betting signals."""
    WIN_PROB_SHIFT = "win_prob_shift"          # Significant win prob change
    MICRO_ARBITRAGE = "micro_arbitrage"        # Cross-book arb window
    CORRELATION_BREAK = "correlation_break"    # Correlation breakdown
    MOMENTUM_SHIFT = "momentum_shift"          # Momentum indicator
    VALUE_APPEAR = "value_appear"              # Value bet appears
    LIQUIDITY_EVENT = "liquidity_event"        # Large liquidity change


@dataclass
class LiveOddsSnapshot:
    """Single odds snapshot from a book."""
    book: str
    event_id: str
    market: str
    side: str
    price: float
    implied_prob: float
    volume: float = 0.0
    sport: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class WinProbability:
    """Real-time win probability estimate."""
    event_id: str
    home_win_prob: float
    away_win_prob: float
    draw_prob: float = 0.0
    confidence: float = 0.5
    model: str = "ensemble"
    timestamp: datetime = field(default_factory=datetime.utcnow)
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class MicroArbitrage:
    """Micro-arbitrage opportunity."""
    event_id: str
    market: str
    book_a: str
    book_b: str
    side_a: str
    side_b: str
    price_a: float
    price_b: float
    profit_bps: float  # Basis points profit
    expiry_estimate_seconds: float
    detected_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LiveCorrelation:
    """Live correlation update."""
    event_id: str
    metric_a: str
    metric_b: str
    correlation: float
    regime: str
    confidence: float
    sample_size: int
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LiveSignal:
    """Live betting signal."""
    signal_id: str
    event_id: str
    signal_type: LiveSignalType
    strength: float  # 0-1
    description: str
    data: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LiveBettingConfig:
    """Configuration for Live Betting Agent."""
    # WebSocket
    ws_reconnect_delay: float = 5.0
    ws_max_retries: int = 10
    ws_heartbeat_interval: int = 30
    
    # Win probability updates
    win_prob_update_interval_ms: int = 500  # Sub-500ms
    min_prob_shift_for_signal: float = 0.03  # 3% shift
    
    # Micro-arbitrage
    min_arb_profit_bps: float = 50.0  # 0.5% minimum
    arb_expiry_seconds: float = 5.0  # Estimated arb window
    
    # Correlation
    correlation_update_interval_seconds: int = 30
    min_correlation_shift: float = 0.15
    
    # Book configs
    book_configs: Dict[str, Dict] = field(default_factory=dict)
    
    # Enabled features
    enable_win_prob: bool = True
    enable_micro_arb: bool = True
    enable_correlation: bool = True
    enable_momentum: bool = True


class LiveBettingAgent(BaseAgent):
    """
    Live Betting Agent - Real-time in-play betting engine.
    
    Responsibilities:
    - Manage WebSocket connections to books
    - Update win probabilities in real-time (<500ms)
    - Detect micro-arbitrage across books
    - Track live correlation dynamics
    - Generate in-play betting signals
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.lb_config = LiveBettingConfig(**config.config.get("live_betting", {}))
        self._db = None
        
        # WebSocket connections (book -> connection info)
        self._ws_connections: Dict[str, Any] = {}
        self._ws_tasks: Dict[str, asyncio.Task] = {}
        
        # Live odds cache (event_id -> market -> book -> LiveOddsSnapshot)
        self._live_odds: Dict[str, Dict[str, Dict[str, LiveOddsSnapshot]]] = \
            defaultdict(lambda: defaultdict(dict))
        
        # Win probability cache
        self._win_probs: Dict[str, WinProbability] = {}
        self._win_prob_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
        # Micro-arbitrage cache
        self._micro_arbs: List[MicroArbitrage] = []
        
        # Live correlations
        self._live_correlations: Dict[str, Dict[Tuple[str, str], LiveCorrelation]] = \
            defaultdict(dict)
        
        # Game state tracking
        self._game_states: Dict[str, InPlayState] = {}
        self._game_clocks: Dict[str, Dict] = {}  # time remaining, quarter, etc.
        
        # Signal history
        self._live_signals: Dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
        
        # Last update timestamps for rate limiting
        self._last_win_prob_update: Dict[str, datetime] = {}
        self._last_correlation_update: Dict[str, datetime] = {}
        
    async def _on_start(self) -> None:
        """Initialize live betting agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("odds.live", self._on_live_odds)
            self.event_bus.subscribe("game.state_change", self._on_game_state_change)
            self.event_bus.subscribe("game.play_event", self._on_play_event)
        
        # Start WebSocket connections (if configured with valid URLs)
        await self._start_websocket_feeds()
        
        # DISABLED: Continuous Odds API polling burns credits (8640+/day).
        # Live odds are fetched ONCE per scheduled run (3x/day) in scheduled_cycle.py.
        # To enable: await self.start_odds_api_polling(interval_seconds=30.0)
        
        # Start periodic tasks (WebSocket-based, no API cost)
        asyncio.create_task(self._win_prob_update_loop())
        asyncio.create_task(self._micro_arb_detection_loop())
        asyncio.create_task(self._correlation_update_loop())
        
        # Start live odds publisher (publishes cached/WebSocket data)
        await self.start_live_odds_publisher(interval_seconds=5.0)
        
        # Start live candidate emitter (uses cached/WebSocket data)
        await self.start_live_candidate_emitter(interval_seconds=10.0)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Live Betting Agent started with WebSocket feeds, Odds API polling, live odds publisher, and candidate emitter",
        #     priority=2
        # )
        print("[LiveBettingAgent] Started with real-time in-play engine, Odds API polling, live odds publisher, and candidate emitter")
    
    async def _on_stop(self) -> None:
        """Stop live betting agent."""
        # Close WebSocket connections
        for book, task in self._ws_tasks.items():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        # Stop Odds API polling
        await self.stop_odds_api_polling()
        
        # Stop live candidate emitter
        await self.stop_live_candidate_emitter()
        
        if self._db:
            self._db.close()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Live Betting Agent stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic maintenance."""
        await self._cleanup_stale_data()
        await self._check_book_health()
    
    # ============================================================
    # WebSocket Feed Management
    # ============================================================
    
    async def _start_websocket_feeds(self) -> None:
        """Start WebSocket connections to configured books."""
        books = self.lb_config.book_configs.keys()
        
        for book in books:
            if book in self._ws_tasks:
                continue
            
            task = asyncio.create_task(self._websocket_loop(book))
            self._ws_tasks[book] = task
    
    async def _websocket_loop(self, book: str) -> None:
        """WebSocket connection loop for a single book."""
        config = self.lb_config.book_configs.get(book, {})
        ws_url = config.get("ws_url", "")
        
        if not ws_url:
            print(f"[LiveBettingAgent] No WebSocket URL for {book}")
            return
        
        retries = 0
        while retries < self.lb_config.ws_max_retries:
            try:
                # Use websockets library for real connections
                import websockets
                
                # In dry-run mode, skip actual connection
                if os.environ.get('STATSCOUT_DRY_RUN') == '1':
                    print(f"[LiveBettingAgent] Dry-run: skipping WebSocket connection to {book} ({ws_url})")
                    await asyncio.sleep(3600)
                    return
                
                async with websockets.connect(
                    ws_url,
                    ping_interval=self.lb_config.ws_heartbeat_interval,
                    ping_timeout=10,
                    close_timeout=5
                ) as ws:
                    self._ws_connections[book] = ws
                    print(f"[LiveBettingAgent] WebSocket connected to {book}")
                    
                    async for message in ws:
                        await self._process_ws_message(book, message)
                        
            except websockets.exceptions.ConnectionClosed as e:
                retries += 1
                print(f"[LiveBettingAgent] WebSocket closed for {book}: {e}")
                if retries < self.lb_config.ws_max_retries:
                    await asyncio.sleep(self.lb_config.ws_reconnect_delay * retries)
                else:
                    print(f"[LiveBettingAgent] Max retries reached for {book}")
            except Exception as e:
                retries += 1
                print(f"[LiveBettingAgent] WebSocket error for {book}: {e}")
                if retries < self.lb_config.ws_max_retries:
                    await asyncio.sleep(self.lb_config.ws_reconnect_delay * retries)
                else:
                    print(f"[LiveBettingAgent] Max retries reached for {book}")
    
    async def _process_ws_message(self, book: str, message: str) -> None:
        """Process incoming WebSocket message."""
        try:
            data = json.loads(message)
            
            # Parse odds update
            if data.get("type") == "odds_update":
                await self._on_live_odds_from_ws(book, data)
            
            # Parse game state
            elif data.get("type") == "game_state":
                await self._on_game_state_from_ws(book, data)
                
        except json.JSONDecodeError:
            pass
    
    async def _on_live_odds_from_ws(self, book: str, data: Dict) -> None:
        """Process live odds from WebSocket."""
        event_id = data.get("event_id", "")
        market = data.get("market", "")
        side = data.get("side", "")
        price = data.get("price", 0)
        volume = data.get("volume", 0)
        
        if not event_id or not market or price <= 0:
            return
        
        implied_prob = self._american_to_implied_prob(price)
        
        snapshot = LiveOddsSnapshot(
            book=book,
            event_id=event_id,
            market=market,
            side=side,
            price=price,
            implied_prob=implied_prob,
            volume=volume,
            sport=data.get("sport", "")
        )
        
        self._live_odds[event_id][market][book] = snapshot
        
        # Trigger win probability update
        if self.lb_config.enable_win_prob:
            await self._update_win_probability(event_id)
        
        # Check for micro-arbitrage
        if self.lb_config.enable_micro_arb:
            await self._check_micro_arbitrage(event_id, market)
    
    async def _on_game_state_from_ws(self, book: str, data: Dict) -> None:
        """Process game state from WebSocket."""
        event_id = data.get("event_id", "")
        state = data.get("state", "")
        clock = data.get("clock", {})
        
        if not event_id or not state:
            return
        
        try:
            self._game_states[event_id] = InPlayState(state)
        except ValueError:
            self._game_states[event_id] = InPlayState.LIVE
        
        self._game_clocks[event_id] = clock
        
        if self.event_bus:
            await self.event_bus.publish("game.state_change", {
                "event_id": event_id,
                "state": state,
                "clock": clock,
                "source": book,
                "timestamp": datetime.utcnow().isoformat()
            })
    
    # ============================================================
    # Odds API Polling (Alternative to WebSockets)
    # ============================================================
    
    async def _poll_odds_api_live(self) -> None:
        """Poll Odds API for live/in-play odds periodically.
        
        Uses the existing odds_api.live_odds() function which supports
        the 'inPlay': 'true' filter. This is more reliable than WebSockets
        and works with existing credentials (ODDS_API_KEY).
        
        Runs blocking HTTP call in thread pool to avoid blocking event loop.
        """
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from ..fetch import odds as odds_api
        
        # Constant 16-sport list (matches leagues.rotation in config.yaml)
        sports = [
            "basketball_nba", "americanfootball_nfl", "icehockey_nhl",
            "basketball_ncaab", "americanfootball_ncaaf", "basketball_wnba",
            "baseball_mlb", "soccer_epl", "soccer_spain_la_liga",
            "soccer_germany_bundesliga", "soccer_italy_serie_a",
            "soccer_france_ligue_one", "soccer_usa_mls", "soccer_uefa_champs_league",
            "mma_mixed_martial_arts", "boxing_boxing"
        ]
        
        # Get bookmakers from config.yaml bookmakers line (excludes pinnacle which 422s)
        # Passed via agent config from CLI
        bookmakers = self.lb_config.bookmakers if hasattr(self.lb_config, 'bookmakers') else [
            "fanduel", "draftkings", "betmgm", "betrivers", "lowvig", 
            "espnbet", "hardrockbet", "prizepicks", "underdog"
        ]
        # Remove pinnacle - causes 422 on Odds API
        bookmakers = [b for b in bookmakers if b != "pinnacle"]
        
        # Get budget from config (fallback to reasonable default)
        budget = self.lb_config.poll_budget if hasattr(self.lb_config, 'poll_budget') else 100
        
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor(max_workers=4)
        
        async def poll_one_sport(sport: str):
            """Poll live odds for one sport in thread pool."""
            try:
                result = await loop.run_in_executor(
                    executor,
                    lambda: odds_api.live_odds(
                        self._db, 
                        sport, 
                        bookmakers=bookmakers,
                        markets=("h2h", "spreads", "totals"),
                        budget=budget,
                        credits=3
                    )
                )
                
                if result:
                    # Process the live odds data
                    for ev in result:
                        event_id = ev.get("id", "")
                        for bm in ev.get("bookmakers", []):
                            book = bm.get("key", "")
                            for market in bm.get("markets", []):
                                market_key = market.get("key", "")
                                for out in market.get("outcomes", []):
                                    side = out.get("name", "")
                                    price = out.get("price")
                                    point = out.get("point")
                                    
                                    if price is None:
                                        continue
                                    
                                    implied_prob = self._american_to_implied_prob(price)
                                    
                                    snapshot = LiveOddsSnapshot(
                                        book=book,
                                        event_id=event_id,
                                        market=market_key,
                                        side=side,
                                        price=price,
                                        implied_prob=implied_prob,
                                        volume=100.0,  # Odds API doesn't provide volume
                                        sport=sport
                                    )
                                    
                                    self._live_odds[event_id][market_key][book] = snapshot
                                    
                                    # Update game state to LIVE if we have live odds
                                    self._game_states[event_id] = InPlayState.LIVE
                                    
                                    # Trigger win prob update
                                    if self.lb_config.enable_win_prob:
                                        await self._update_win_probability(event_id)
                                    
                                    # Check for micro-arbitrage
                                    if self.lb_config.enable_micro_arb:
                                        await self._check_micro_arbitrage(event_id, market_key)
                                        
            except Exception as e:
                print(f"[LiveBettingAgent] Error polling live odds for {sport}: {e}")
        
        # Poll all sports concurrently (max 4 at a time via executor)
        tasks = [poll_one_sport(sport) for sport in sports]
        await asyncio.gather(*tasks, return_exceptions=True)
        executor.shutdown(wait=False)
    
    async def start_odds_api_polling(self, interval_seconds: float = 30.0) -> None:
        """Start periodic polling of Odds API for live odds."""
        async def _poll_loop():
            while True:
                try:
                    await self._poll_odds_api_live()
                except Exception as e:
                    print(f"[LiveBettingAgent] Error in odds API polling loop: {e}")
                await asyncio.sleep(interval_seconds)
        
        self._odds_api_poll_task = asyncio.create_task(_poll_loop())
        print(f"[LiveBettingAgent] Started Odds API live polling (every {interval_seconds}s)")
    
    async def stop_odds_api_polling(self) -> None:
        """Stop the Odds API polling task."""
        if hasattr(self, '_odds_api_poll_task'):
            self._odds_api_poll_task.cancel()
            try:
                await self._odds_api_poll_task
            except asyncio.CancelledError:
                pass
    
    # ============================================================
    # Event Handlers (from EventBus)
    # ============================================================
    
    async def _on_live_odds(self, event: Event) -> None:
        """Handle live odds from EventBus (fallback for non-WS books)."""
        data = event.data
        book = data.get("book", "")
        event_id = data.get("event_id", "")
        market = data.get("market", "")
        side = data.get("side", "")
        price = data.get("price", 0)
        volume = data.get("volume", 0)
        
        if not event_id or not market or price <= 0:
            return
        
        implied_prob = self._american_to_implied_prob(price)
        
        snapshot = LiveOddsSnapshot(
            book=book,
            event_id=event_id,
            market=market,
            side=side,
            price=price,
            implied_prob=implied_prob,
            volume=volume,
            sport=data.get("sport", "")
        )
        
        self._live_odds[event_id][market][book] = snapshot
        
        if self.lb_config.enable_win_prob:
            await self._update_win_probability(event_id)
        
        if self.lb_config.enable_micro_arb:
            await self._check_micro_arbitrage(event_id, market)
    
    async def _on_game_state_change(self, event: Event) -> None:
        """Handle game state change."""
        data = event.data
        event_id = data.get("event_id", "")
        state = data.get("state", "")
        clock = data.get("clock", {})
        
        if not event_id or not state:
            return
        
        try:
            self._game_states[event_id] = InPlayState(state)
        except ValueError:
            self._game_states[event_id] = InPlayState.LIVE
        
        self._game_clocks[event_id] = clock
    
    async def _on_play_event(self, event: Event) -> None:
        """Handle play-by-play event for momentum/shift detection."""
        data = event.data
        event_id = data.get("event_id", "")
        play_type = data.get("play_type", "")
        description = data.get("description", "")
        impact = data.get("impact", 0.0)  # Win prob impact
        
        if not event_id:
            return
        
        # Update win probability immediately
        if self.lb_config.enable_win_prob:
            await self._update_win_probability(event_id, play_impact=impact)
        
        # Generate momentum signal
        if self.lb_config.enable_momentum and abs(impact) > 0.02:
            signal = LiveSignal(
                signal_id=str(uuid.uuid4()),
                event_id=event_id,
                signal_type=LiveSignalType.MOMENTUM_SHIFT,
                strength=min(1.0, abs(impact) * 10),
                description=f"Momentum shift: {play_type} - {description}",
                data={
                    "play_type": play_type,
                    "description": description,
                    "impact": impact,
                    "direction": "home" if impact > 0 else "away"
                }
            )
            await self._emit_live_signal(signal)
    
    # ============================================================
    # Win Probability Updates (Sub-500ms target)
    # ============================================================
    
    async def _win_prob_update_loop(self) -> None:
        """Periodic win probability update loop."""
        while True:
            try:
                # Update all live games
                for event_id in list(self._game_states.keys()):
                    state = self._game_states.get(event_id)
                    if state in [InPlayState.LIVE, InPlayState.Q1, InPlayState.Q2, 
                                InPlayState.Q3, InPlayState.Q4, InPlayState.HALFTIME, InPlayState.OT]:
                        await self._update_win_probability(event_id)
                
                await asyncio.sleep(self.lb_config.win_prob_update_interval_ms / 1000.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[LiveBettingAgent] Win prob update error: {e}")
                await asyncio.sleep(1.0)
    
    async def _update_win_probability(self, event_id: str, play_impact: float = 0.0) -> None:
        """Update win probability for a live game.
        
        Target: <500ms from odds tick to updated probability.
        """
        start_time = datetime.utcnow()
        
        # Check rate limiting
        last_update = self._last_win_prob_update.get(event_id)
        if last_update:
            elapsed = (datetime.utcnow() - last_update).total_seconds() * 1000
            if elapsed < self.lb_config.win_prob_update_interval_ms:
                return
        
        # Get current odds for this event
        odds = self._live_odds.get(event_id, {})
        if not odds:
            return
        
        # Get moneyline odds (primary for win prob)
        moneyline_odds = odds.get("moneyline") or odds.get("h2h") or {}
        if not moneyline_odds:
            # Fallback to spread
            moneyline_odds = odds.get("spread") or {}
        
        if not moneyline_odds:
            return
        
        # Calculate implied probabilities from all books
        home_probs = []
        away_probs = []
        draw_probs = []
        weights = []
        
        for book, snapshot in moneyline_odds.items():
            if snapshot.side in ["home", "1", "team1"]:
                home_probs.append(snapshot.implied_prob)
                weights.append(snapshot.volume or 1.0)
            elif snapshot.side in ["away", "2", "team2"]:
                away_probs.append(snapshot.implied_prob)
                weights.append(snapshot.volume or 1.0)
            elif snapshot.side in ["draw", "x"]:
                draw_probs.append(snapshot.implied_prob)
                weights.append(snapshot.volume or 1.0)
        
        if not home_probs or not away_probs:
            return
        
        # Volume-weighted average
        home_win_prob = statistics.fmean(home_probs) if home_probs else 0.5
        away_win_prob = statistics.fmean(away_probs) if away_probs else 0.5
        draw_win_prob = statistics.fmean(draw_probs) if draw_probs else 0.0
        
        # Normalize (remove vig)
        total = home_win_prob + away_win_prob + draw_win_prob
        if total > 0:
            home_win_prob /= total
            away_win_prob /= total
            draw_win_prob /= total
        
        # Apply play impact if any
        if play_impact != 0:
            if play_impact > 0:
                home_win_prob = min(0.99, home_win_prob + play_impact)
                away_win_prob = max(0.01, 1 - home_win_prob - draw_win_prob)
            else:
                away_win_prob = min(0.99, away_win_prob - play_impact)
                home_win_prob = max(0.01, 1 - away_win_prob - draw_win_prob)
        
        # Confidence based on number of books and volume
        num_books = len(moneyline_odds)
        total_volume = sum(s.volume for s in moneyline_odds.values())
        confidence = min(1.0, (num_books / 5.0) * 0.7 + min(total_volume / 100000, 0.3))
        
        # Create win probability object
        wp = WinProbability(
            event_id=event_id,
            home_win_prob=home_win_prob,
            away_win_prob=away_win_prob,
            draw_win_prob=draw_win_prob,
            confidence=confidence,
            model="live_ensemble",
            features={
                "num_books": num_books,
                "total_volume": total_volume,
                "play_impact": play_impact,
                "game_state": self._game_states.get(event_id, InPlayState.LIVE).value
            }
        )
        
        # Check for significant shift
        old_wp = self._win_probs.get(event_id)
        if old_wp:
            home_shift = abs(home_win_prob - old_wp.home_win_prob)
            if home_shift >= self.lb_config.min_prob_shift_for_signal:
                signal = LiveSignal(
                    signal_id=str(uuid.uuid4()),
                    event_id=event_id,
                    signal_type=LiveSignalType.WIN_PROB_SHIFT,
                    strength=min(1.0, home_shift * 10),
                    description=f"Win prob shift: Home {old_wp.home_win_prob:.1%} -> {home_win_prob:.1%}",
                    data={
                        "old_home_prob": old_wp.home_win_prob,
                        "new_home_prob": home_win_prob,
                        "shift": home_shift,
                        "direction": "home" if home_win_prob > old_wp.home_win_prob else "away"
                    }
                )
                await self._emit_live_signal(signal)
        
        # Update cache
        self._win_probs[event_id] = wp
        self._win_prob_history[event_id].append(wp)
        self._last_win_prob_update[event_id] = datetime.utcnow()
        
        # Publish updated win probability
        if self.event_bus:
            await self.event_bus.publish("live.win_probability", {
                "event_id": event_id,
                "home_win_prob": home_win_prob,
                "away_win_prob": away_win_prob,
                "draw_win_prob": draw_win_prob,
                "confidence": confidence,
                "timestamp": wp.timestamp.isoformat(),
                "features": wp.features
            })
        
        # Log latency
        latency_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        if latency_ms > 500:
            print(f"[LiveBettingAgent] WARNING: Win prob update took {latency_ms:.1f}ms for {event_id}")
    
    # ============================================================
    # Micro-Arbitrage Detection
    # ============================================================
    
    async def _micro_arb_detection_loop(self) -> None:
        """Periodic micro-arbitrage detection."""
        while True:
            try:
                for event_id, markets in self._live_odds.items():
                    for market in markets:
                        await self._check_micro_arbitrage(event_id, market)
                
                await asyncio.sleep(1.0)  # Check every second
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[LiveBettingAgent] Micro-arb detection error: {e}")
                await asyncio.sleep(1.0)
    
    async def _check_micro_arbitrage(self, event_id: str, market: str) -> None:
        """Check for micro-arbitrage between books."""
        odds = self._live_odds[event_id].get(market, {})
        if len(odds) < 2:
            return
        
        # For each side, find best price across books
        sides = set(s.side for s in odds.values())
        
        for side in sides:
            side_odds = {b: s for b, s in odds.items() if s.side == side}
            if len(side_odds) < 2:
                continue
            
            # Find best and worst price
            best_book = max(side_odds, key=lambda b: side_odds[b].price)
            worst_book = min(side_odds, key=lambda b: side_odds[b].price)
            
            best_price = side_odds[best_book].price
            worst_price = side_odds[worst_book].price
            
            # Calculate potential profit
            # Need opposite side odds too
            opposite_sides = {"home": "away", "away": "home", "1": "2", "2": "1", "over": "under", "under": "over"}
            opposite = opposite_sides.get(side, side)
            
            # Find opposite side best price
            opposite_odds = {b: s for b, s in odds.items() if s.side == opposite}
            if not opposite_odds:
                continue
            
            opposite_best_book = max(opposite_odds, key=lambda b: opposite_odds[b].price)
            opposite_best_price = opposite_odds[opposite_best_book].price
            
            # Check if cross-book arb exists
            # Book A: side at best_price, Book B: opposite at opposite_best_price
            if best_book != opposite_best_book:
                # Calculate implied probs
                p1 = self._american_to_implied_prob(best_price)
                p2 = self._american_to_implied_prob(opposite_best_price)
                
                total_implied = p1 + p2
                
                if total_implied < 1.0:
                    profit_bps = (1.0 - total_implied) * 10000
                    
                    if profit_bps >= self.lb_config.min_arb_profit_bps:
                        arb = MicroArbitrage(
                            event_id=event_id,
                            market=market,
                            book_a=best_book,
                            book_b=opposite_best_book,
                            side_a=side,
                            side_b=opposite,
                            price_a=best_price,
                            price_b=opposite_best_price,
                            profit_bps=profit_bps,
                            expiry_estimate_seconds=self.lb_config.arb_expiry_seconds
                        )
                        
                        self._micro_arbs.append(arb)
                        
                        # Keep only recent arbs
                        if len(self._micro_arbs) > 1000:
                            self._micro_arbs = self._micro_arbs[-500:]
                        
                        # Emit signal
                        signal = LiveSignal(
                            signal_id=str(uuid.uuid4()),
                            event_id=event_id,
                            signal_type=LiveSignalType.MICRO_ARBITRAGE,
                            strength=min(1.0, profit_bps / 500),
                            description=f"Micro-arb: {market} {side}@{best_price} ({best_book}) + {opposite}@{opposite_best_price} ({opposite_best_book}) = {profit_bps:.0f}bps",
                            data={
                                "market": market,
                                "book_a": best_book,
                                "book_b": opposite_best_book,
                                "side_a": side,
                                "side_b": opposite,
                                "price_a": best_price,
                                "price_b": opposite_best_price,
                                "profit_bps": profit_bps
                            }
                        )
                        await self._emit_live_signal(signal)
    
    # ============================================================
    # Live Correlation Updates
    # ============================================================
    
    async def _correlation_update_loop(self) -> None:
        """Periodic live correlation update."""
        while True:
            try:
                for event_id in list(self._game_states.keys()):
                    state = self._game_states.get(event_id)
                    if state in [InPlayState.LIVE, InPlayState.Q1, InPlayState.Q2, 
                                InPlayState.Q3, InPlayState.Q4, InPlayState.OT]:
                        await self._update_live_correlations(event_id)
                
                await asyncio.sleep(self.lb_config.correlation_update_interval_seconds)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[LiveBettingAgent] Correlation update error: {e}")
                await asyncio.sleep(5.0)
    
    async def _update_live_correlations(self, event_id: str) -> None:
        """Update live correlations for an event."""
        last_update = self._last_correlation_update.get(event_id)
        if last_update:
            elapsed = (datetime.utcnow() - last_update).total_seconds()
            if elapsed < self.lb_config.correlation_update_interval_seconds:
                return
        
        # Get relevant markets for correlation
        odds = self._live_odds.get(event_id, {})
        if not odds:
            return
        
        # Get win probability history for correlation
        wp_history = self._win_prob_history.get(event_id)
        if not wp_history or len(wp_history) < 10:
            return
        
        # Calculate rolling correlations between metrics
        # For NFL: home_win_prob vs total, spread vs total, etc.
        metrics = ["home_win_prob", "away_win_prob", "draw_win_prob"]
        if len(wp_history) >= 20:
            for i, m1 in enumerate(metrics):
                for m2 in metrics[i+1:]:
                    vals1 = [getattr(wp, m1) for wp in list(wp_history)[-20:]]
                    vals2 = [getattr(wp, m2) for wp in list(wp_history)[-20:]]
                    
                    if len(vals1) >= 10:
                        corr = self._calculate_correlation(vals1, vals2)
                        
                        if abs(corr) > 0.1:
                            key = (m1, m2)
                            old_corr = self._live_correlations[event_id].get(key)
                            
                            # Check for correlation break
                            if old_corr and abs(corr - old_corr.correlation) > self.lb_config.min_correlation_shift:
                                signal = LiveSignal(
                                    signal_id=str(uuid.uuid4()),
                                    event_id=event_id,
                                    signal_type=LiveSignalType.CORRELATION_BREAK,
                                    strength=abs(corr - old_corr.correlation),
                                    description=f"Correlation break: {m1} vs {m2} changed from {old_corr.correlation:.2f} to {corr:.2f}",
                                    data={
                                        "metric_a": m1,
                                        "metric_b": m2,
                                        "old_correlation": old_corr.correlation,
                                        "new_correlation": corr,
                                        "shift": corr - old_corr.correlation
                                    }
                                )
                                await self._emit_live_signal(signal)
                            
                            self._live_correlations[event_id][key] = LiveCorrelation(
                                event_id=event_id,
                                metric_a=m1,
                                metric_b=m2,
                                correlation=corr,
                                regime=self._game_states.get(event_id, InPlayState.LIVE).value,
                                confidence=min(1.0, len(vals1) / 50),
                                sample_size=len(vals1)
                            )
        
        self._last_correlation_update[event_id] = datetime.utcnow()
        
        # Publish correlation update
        if self.event_bus and event_id in self._live_correlations:
            await self.event_bus.publish("live.correlation_update", {
                "event_id": event_id,
                "correlations": {
                    f"{k[0]}:{k[1]}": {
                        "correlation": v.correlation,
                        "confidence": v.confidence,
                        "sample_size": v.sample_size
                    }
                    for k, v in self._live_correlations[event_id].items()
                },
                "timestamp": datetime.utcnow().isoformat()
            })
    
    # ============================================================
    # Signal Emission
    # ============================================================
    
    async def _emit_live_signal(self, signal: LiveSignal) -> None:
        """Emit live betting signal."""
        self._live_signals[signal.event_id].append(signal)
        
        if self.event_bus:
            await self.event_bus.publish("live.signal", {
                "signal_id": signal.signal_id,
                "event_id": signal.event_id,
                "signal_type": signal.signal_type.value,
                "strength": signal.strength,
                "description": signal.description,
                "data": signal.data,
                "timestamp": signal.timestamp.isoformat()
            })
        
        # Also emit to specific topic for signal type
        if self.event_bus:
            await self.event_bus.publish(f"live.{signal.signal_type.value}", {
                "signal_id": signal.signal_id,
                "event_id": signal.event_id,
                "strength": signal.strength,
                "data": signal.data,
                "timestamp": signal.timestamp.isoformat()
            })
    
    # ============================================================
    # Utility Methods
    # ============================================================
    
    def _american_to_implied_prob(self, american: float) -> float:
        """Convert American odds to implied probability."""
        if american > 0:
            return 100.0 / (american + 100.0)
        else:
            return abs(american) / (abs(american) + 100.0)
    
    def _calculate_correlation(self, x: List[float], y: List[float]) -> float:
        """Calculate Pearson correlation."""
        if len(x) != len(y) or len(x) < 2:
            return 0.0
        
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        
        cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        std_x = math.sqrt(sum((x[i] - mean_x) ** 2 for i in range(n)))
        std_y = math.sqrt(sum((y[i] - mean_y) ** 2 for i in range(n)))
        
        if std_x == 0 or std_y == 0:
            return 0.0
        
        return cov / (std_x * std_y)
    
    async def _cleanup_stale_data(self) -> None:
        """Clean up stale data for finished games."""
        for event_id in list(self._game_states.keys()):
            state = self._game_states.get(event_id)
            if state == InPlayState.FINAL:
                # Keep data for 1 hour after final
                pass  # Could implement TTL cleanup
    
    async def _check_book_health(self) -> None:
        """Check health of book feeds."""
        for book, task in self._ws_tasks.items():
            if task.done():
                # Restart connection
                print(f"[LiveBettingAgent] Restarting WebSocket for {book}")
                new_task = asyncio.create_task(self._websocket_loop(book))
                self._ws_tasks[book] = new_task
    
    # Public query methods
    
    def get_live_odds(self, event_id: str, market: str) -> Dict[str, LiveOddsSnapshot]:
        """Get live odds for event/market."""
        return self._live_odds.get(event_id, {}).get(market, {})
    
    def get_win_probability(self, event_id: str) -> Optional[WinProbability]:
        """Get current win probability."""
        return self._win_probs.get(event_id)
    
    def get_micro_arbs(self, event_id: str = None) -> List[MicroArbitrage]:
        """Get micro-arbitrage opportunities."""
        if event_id:
            return [a for a in self._micro_arbs if a.event_id == event_id]
        return self._micro_arbs
    
    def get_live_correlations(self, event_id: str) -> Dict[Tuple[str, str], LiveCorrelation]:
        """Get live correlations for event."""
        return self._live_correlations.get(event_id, {})
    
    def get_game_state(self, event_id: str) -> Optional[InPlayState]:
        """Get current game state."""
        return self._game_states.get(event_id)
    
    def get_live_signals(self, event_id: str, signal_type: LiveSignalType = None) -> List[LiveSignal]:
        """Get live signals for event."""
        signals = list(self._live_signals.get(event_id, []))
        if signal_type:
            signals = [s for s in signals if s.signal_type == signal_type]
        return signals

    # ============================================================
    # Live Odds Publishing
    # ============================================================
    
    async def publish_live_odds_updates(self) -> None:
        """Publish live odds updates for all live events.
        
        This method emits events with full market data that can be used
        by the pipeline to generate live picks/props/parlays.
        """
        for event_id in list(self._live_odds.keys()):
            game_state = self._game_states.get(event_id)
            if game_state not in [InPlayState.LIVE, InPlayState.Q1, InPlayState.Q2, 
                                   InPlayState.Q3, InPlayState.Q4, InPlayState.HALFTIME, InPlayState.OT]:
                continue
            
            # Get signal data for context
            signal = self._live_signals.get(event_id)
            latest_signal = signal[-1] if signal else None
            
            for market, books in self._live_odds.get(event_id, {}).items():
                for book, snapshot in books.items():
                    if snapshot.volume and snapshot.volume > 0:
                        await self.event_bus.publish("live.odds_update", {
                            "event_id": event_id,
                            "market": market,
                            "book": snapshot.book,
                            "side": snapshot.side,
                            "price": snapshot.price,
                            "volume": snapshot.volume,
                            "implied_prob": snapshot.implied_prob,
                            "book": book,
                            "event_timestamp": snapshot.timestamp.isoformat(),
                            "game_state": game_state.value if game_state else None,
                            "sport": snapshot.sport,
                            "signal_context": {
                                "signal_type": latest_signal.signal_type.value if latest_signal else None,
                                "signal_strength": latest_signal.strength if latest_signal else 0,
                                "signal_description": latest_signal.description if latest_signal else None,
                            } if latest_signal else None
                        })
    
    async def start_live_odds_publisher(self, interval_seconds: float = 5.0) -> None:
        """Start periodic publishing of live odds updates."""
        async def _publish_loop():
            while True:
                try:
                    await self.publish_live_odds_updates()
                except Exception as e:
                    print(f"[LiveBettingAgent] Error publishing live odds: {e}")
                await asyncio.sleep(interval_seconds)
        
        self._odds_publisher_task = asyncio.create_task(_publish_loop())
    
    async def stop_live_odds_publisher(self) -> None:
        """Stop the live odds publisher."""
        if hasattr(self, '_odds_publisher_task'):
            self._odds_publisher_task.cancel()
            try:
                await self._odds_publisher_task
            except asyncio.CancelledError:
                pass
    
    def get_all_live_events(self) -> List[str]:
        """Get all events currently live."""
        return list(self._game_states.keys())

    # ============================================================
    # Live Candidate Generation & Scoring
    # ============================================================
    
    async def _emit_live_candidates(self) -> None:
        """Generate live candidates with scoring and run through full pipeline.
        
        This method:
        1. Gets live odds from _live_odds
        2. Requests model probability from SignalAttributionAgent via score.game.request
        2. Builds candidates with model_prob and edge
        3. Runs through GateCouncil via gates.evaluate_single
        4. Forwards passed candidates to PicksAgent via picks.generate_request
        """
        for event_id in list(self._live_odds.keys()):
            game_state = self._game_states.get(event_id)
            if game_state not in [InPlayState.LIVE, InPlayState.Q1, InPlayState.Q2, 
                                   InPlayState.Q3, InPlayState.Q4, InPlayState.HALFTIME, InPlayState.OT]:
                continue
            
            # Get signal data for context
            signal = self._live_signals.get(event_id)
            latest_signal = signal[-1] if signal else None
            
            # Get sport for this event
            sport = None
            for market, books in self._live_odds.get(event_id, {}).items():
                for book, snapshot in books.items():
                    if snapshot.volume and snapshot.volume > 0:
                        sport = snapshot.sport
                        break
                if not sport:
                    continue
            
            for market, books in self._live_odds.get(event_id, {}).items():
                for book, snapshot in books.items():
                    if not (snapshot.volume and snapshot.volume > 0):
                        continue
                    
                    price = snapshot.price
                    implied_prob = snapshot.implied_prob
                    
                    # Request model probability from SignalAttributionAgent
                    score_request_id = str(uuid.uuid4())
                    score_future = asyncio.Future()
                    
                    async def on_score_response(event):
                        if event.data.get("request_id") == score_request_id:
                            score_future.set_result(event.data)
                    
                    self.event_bus.subscribe("score.game.response", on_score_response)
                    
                    # Build the game context for scoring
                    game_context = {
                        "event_id": event_id,
                        "sport": snapshot.sport,
                        "market": market,
                        "side": snapshot.side,
                        "outcome": snapshot.side,
                        "price": snapshot.price,
                        "point": 0,  # Point spread not in LiveOddsSnapshot
                        "best_price": snapshot.price,
                        "bookmaker": book,
                    }
                    
                    await self.event_bus.publish("score.game.request", {
                        "request_id": score_request_id,
                        "game": game_context,
                        "ctx": {
                            "signal_context": {
                                "signal_type": latest_signal.signal_type.value if latest_signal else None,
                                "signal_strength": latest_signal.strength if latest_signal else 0,
                                "signal_description": latest_signal.description if latest_signal else None,
                            } if latest_signal else None,
                            "game_state": game_state.value if game_state else None,
                        }
                    })
                    
                    try:
                        score_response = await asyncio.wait_for(score_future, timeout=10.0)
                        model_prob = score_response.get("model_prob", 0.5)
                        category_scores = score_response.get("category_scores", {})
                        edge = model_prob - implied_prob
                        
                        # Build candidate with model_prob and edge
                        candidate = {
                            "event_id": event_id,
                            "market": market,
                            "side": snapshot.side,
                            "outcome": snapshot.side,
                            "price": price,
                            "point": 0,
                            "best_price": price,
                            "bookmaker": book,
                            "implied_prob": implied_prob,
                            "live": True,
                            "volume": snapshot.volume,
                            "sport": snapshot.sport,
                            "signal_context": {
                                "signal_type": latest_signal.signal_type.value if latest_signal else None,
                                "signal_strength": latest_signal.strength if latest_signal else 0,
                                "signal_description": latest_signal.description if latest_signal else None,
                            } if latest_signal else None,
                            "model_prob": model_prob,
                            "edge": edge,
                            "category_scores": category_scores,
                        }
                        
                        # Run through GateCouncil
                        eval_request_id = str(uuid.uuid4())
                        eval_future = asyncio.Future()
                        
                        async def on_gate_result(event):
                            if event.data.get("request_id") == eval_request_id:
                                eval_future.set_result(event.data)
                        
                        self.event_bus.subscribe("gates.single_result", on_gate_result)
                        
                        await self.event_bus.publish("gates.evaluate_single", {
                            "request_id": eval_request_id,
                            "candidate": candidate,
                            "context": {
                                "portfolio": {},
                                "run_id": f"live_{int(time.time())}",
                            }
                        })
                        
                        try:
                            gate_result = await asyncio.wait_for(eval_future, timeout=10.0)
                            decision = gate_result.get("decision", {})
                            if decision.get("final_decision", False):
                                # Passed gates, send to PicksAgent for stake sizing
                                picks_request_id = str(uuid.uuid4())
                                picks_future = asyncio.Future()
                                
                                def on_picks(event):
                                    if event.data.get("request_id") == picks_request_id:
                                        picks_future.set_result(event.data)
                                
                                self.event_bus.subscribe("picks.generated", on_picks)
                                
                                await self.event_bus.publish("picks.generate_request", {
                                    "request_id": picks_request_id,
                                    "candidates": [candidate],
                                    "run_id": f"live_{int(time.time())}"
                                })
                                
                                try:
                                    picks_data = await asyncio.wait_for(picks_future, timeout=10.0)
                                    picks = picks_data.get("picks", [])
                                    
                                    if picks:
                                        # Forward to portfolio_construction for allocation
                                        await self.event_bus.publish("portfolio.allocation", {
                                            "positions": picks,
                                            "run_id": f"live_{int(time.time())}"
                                        })
                                except asyncio.TimeoutError:
                                    print(f"[LiveBettingAgent] Gate evaluation timeout for {event_id}")
                                finally:
                                    self.event_bus.unsubscribe("gates.single_result", on_gate_result)
                                    self.event_bus.unsubscribe("picks.generated", on_picks)
                        
                        except asyncio.TimeoutError:
                            print(f"[LiveBettingAgent] Score request timeout for {event_id}")
                        finally:
                            self.event_bus.unsubscribe("score.game.response", on_score_response)
                    
                    except Exception as e:
                        print(f"[LiveBettingAgent] Error emitting live candidate for {event_id}: {e}")
                        continue


    async def start_live_candidate_emitter(self, interval_seconds: float = 10.0) -> None:
        """Start periodic emission of live candidates."""
        async def _emit_loop():
            while True:
                try:
                    await self._emit_live_candidates()
                except Exception as e:
                    print(f"[LiveBettingAgent] Error emitting live candidates: {e}")
                await asyncio.sleep(interval_seconds)
        
        self._candidate_emitter_task = asyncio.create_task(_emit_loop())

    async def stop_live_candidate_emitter(self) -> None:
        """Stop the live candidate emitter."""
        if hasattr(self, "_candidate_emitter_task"):
            self._candidate_emitter_task.cancel()
            try:
                await self._candidate_emitter_task
            except asyncio.CancelledError:
                pass


async def create_live_betting_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> LiveBettingAgent:
    """Create and start Live Betting Agent."""
    if config is None:
        config = AgentConfig(
            name="live_betting",
            interval_seconds=10,  # Run frequently for live updates
            enabled=True,
            config={
                "live_betting": {
                    "ws_reconnect_delay": 5.0,
                    "ws_max_retries": 10,
                    "ws_heartbeat_interval": 30,
                    "win_prob_update_interval_ms": 500,
                    "min_prob_shift_for_signal": 0.03,
                    "min_arb_profit_bps": 50.0,
                    "arb_expiry_seconds": 5.0,
                    "correlation_update_interval_seconds": 30,
                    "min_correlation_shift": 0.15,
                    "book_configs": {
                        "pinnacle": {"ws_url": "wss://api.pinnacle.com/v1/websocket"},
                        "draftkings": {"ws_url": "wss://api.draftkings.com/websocket"},
                        "fanduel": {"ws_url": "wss://api.fanduel.com/websocket"},
                    },
                    "enable_win_prob": True,
                    "enable_micro_arb": True,
                    "enable_correlation": True,
                    "enable_momentum": True
                }
            }
        )
    agent = LiveBettingAgent(config, event_bus)
    return agent