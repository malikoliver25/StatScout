"""
Line Watcher Agent - 24/7 monitors odds, detects steam/RLM/injury moves.
Catches moves Scout misses (pre-game, live).
"""
from typing import Dict, List, Optional, Any, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import asyncio
import json

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..notify import send_steam_alert, send_line_move_alert, send_injury_alert, send_agent_alert
from ..fetch.odds import events, event_odds
from .. import db as dbmod


@dataclass
class LineSnapshot:
    """Snapshot of a line at a point in time."""
    market_id: str
    sport: str
    market_type: str
    event_id: str
    bookmaker: str
    side: str  # "home", "away", "over", "under"
    price: int
    point: Optional[float]
    timestamp: datetime
    is_sharp_book: bool = False


@dataclass
class MarketTracking:
    """Tracks a market across time."""
    market_id: str
    sport: str
    market_type: str
    event_id: str
    event_label: str
    home_team: str
    away_team: str
    game_time: datetime
    
    # Line history per bookmaker
    line_history: Dict[str, List[LineSnapshot]] = field(default_factory=lambda: defaultdict(list))
    
    # Opening line (first sharp book)
    opening_line: Optional[LineSnapshot] = None
    opening_time: Optional[datetime] = None
    
    # Current best prices
    best_home_price: Optional[int] = None
    best_away_price: Optional[int] = None
    best_home_book: Optional[str] = None
    best_away_book: Optional[str] = None
    
    # Alerts already sent
    alerts_sent: Set[str] = field(default_factory=set)
    
    last_update: datetime = field(default_factory=datetime.utcnow)
    is_active: bool = True


@dataclass
class LineWatcherConfig:
    """Configuration for Line Watcher."""
    # Sharp books to watch
    sharp_books: List[str] = field(default_factory=lambda: [
        "pinnacle", "circa", "bookmaker", "betonline", "heritage"
    ])
    
    # All books to monitor
    all_books: List[str] = field(default_factory=lambda: [
        "pinnacle", "circa", "bookmaker", "betonline", "heritage",
        "draftkings", "fanduel", "betmgm", "caesars", "espnbet",
        "pointsbet", "wynnbet", "barstool", "unibet"
    ])
    
    # Sports to watch
    sports: List[str] = field(default_factory=lambda: [
        "americanfootball_nfl", "basketball_nba", "icehockey_nhl",
        "americanfootball_ncaaf", "basketball_ncaab", "baseball_mlb"
    ])
    
    # Markets to watch
    markets: List[str] = field(default_factory=lambda: [
        "h2h", "spreads", "totals"
    ])
    
    # Alert thresholds
    steam_threshold_points: float = 1.0  # Points move for steam
    steam_threshold_cents: int = 10  # Cents move for moneyline steam
    rlm_public_threshold: float = 0.70  # 70%+ public on one side
    rlm_move_threshold: float = 0.5  # Points move against public
    injury_alert_enabled: bool = True
    line_move_alert_min_points: float = 1.5
    line_move_alert_min_cents: int = 15
    
    # Polling
    poll_interval_seconds: int = 60  # Check every minute
    live_poll_interval_seconds: int = 15  # Live games more frequent
    
    # History
    max_history_per_book: int = 100
    retention_hours: int = 48


class LineWatcherAgent(BaseAgent):
    """
    Line Watcher Agent - 24/7 odds monitoring.
    
    Responsibilities:
    - Monitor all bookmakers for line movements
    - Detect steam moves (sharp money)
    - Detect reverse line movement (RLM)
    - Track opening vs current lines
    - Alert on significant moves
    - Monitor live odds during games
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.lw_config = LineWatcherConfig(**config.config.get("line_watcher", {}))
        self.tracked_markets: Dict[str, MarketTracking] = {}
        self._db = None
        self._last_odds_fetch = None
        self._fetch_task: Optional[asyncio.Task] = None
    
    async def _on_start(self) -> None:
        """Initialize line watcher."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._load_tracking_state()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("odds.updated", self._on_odds_updated)
            self.event_bus.subscribe("game.live", self._on_game_live)
            self.event_bus.subscribe("game.final", self._on_game_final)
        
        # Start continuous fetching
        self._fetch_task = asyncio.create_task(self._continuous_fetch())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Line Watcher started - monitoring {len(self.lw_config.sports)} sports",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        """Save state and stop fetcher."""
        if self._fetch_task:
            self._fetch_task.cancel()
            try:
                await self._fetch_task
            except asyncio.CancelledError:
                pass
        
        await self._save_tracking_state()
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Line Watcher stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Periodic analysis and alerting."""
        await self._analyze_movements()
        await self._check_live_games()
        await self._cleanup_old_markets()
    
    # ============================================================
    # Continuous Fetching
    # ============================================================
    
    async def _continuous_fetch(self) -> None:
        """Continuously fetch odds in background."""
        while not self._stop_event.is_set():
            try:
                await self._fetch_all_odds()
            except Exception as e:
                print(f"Error in continuous fetch: {e}")
            
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.lw_config.poll_interval_seconds
                )
                break
            except asyncio.TimeoutError:
                continue
    
    async def _fetch_all_odds(self) -> None:
        """Fetch odds for all configured sports/markets."""
        for sport in self.lw_config.sports:
            try:
                # Check if any games are live for this sport
                is_live = await self._has_live_games(sport)
                interval = self.lw_config.live_poll_interval_seconds if is_live else self.lw_config.poll_interval_seconds
                
                # Fetch odds
                data = await events(
                    self._db, sport, self.lw_config.all_books, self.lw_config.markets
                )
                
                await self._process_odds_data(sport, data)
                
            except Exception as e:
                print(f"Error fetching odds for {sport}: {e}")
    
    async def _has_live_games(self, sport: str) -> bool:
        """Check if any games are live for a sport."""
        try:
            from ..fetch.espn import scoreboard
            data = scoreboard(sport)
            for event in data.get("events", []):
                comp = event.get("competitions", [{}])[0]
                status = comp.get("status", {}).get("type", {}).get("name", "")
                if status in ["STATUS_IN_PROGRESS", "STATUS_HALFTIME"]:
                    return True
        except Exception:
            pass
        return False
    
    def _process_odds_data(self, sport: str, data: List[Dict]) -> None:
        """Process fetched odds data into tracking."""
        for event in data:
            event_id = event.get("id")
            if not event_id:
                continue
            
            commence_time = event.get("commence_time")
            if not commence_time:
                continue
            
            game_time = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
            
            # Get team names
            competitors = event.get("competitors", []) if "competitors" in event else []
            if not competitors and "bookmakers" in event and event["bookmakers"]:
                bm = event["bookmakers"][0]
                if bm.get("markets"):
                    outcomes = bm["markets"][0].get("outcomes", [])
                    if len(outcomes) >= 2:
                        home_team = outcomes[0].get("name", "")
                        away_team = outcomes[1].get("name", "")
                    else:
                        continue
                else:
                    continue
            else:
                if len(competitors) >= 2:
                    home = next((c for c in competitors if c.get("homeAway") == "home"), None)
                    away = next((c for c in competitors if c.get("homeAway") == "away"), None)
                    if home and away:
                        home_team = home.get("team", {}).get("abbreviation", "")
                        away_team = away.get("team", {}).get("abbreviation", "")
                    else:
                        continue
                else:
                    continue
            
            for bookmaker in event.get("bookmakers", []):
                book_key = bookmaker.get("key", "")
                is_sharp = book_key in self.lw_config.sharp_books
                
                for market in bookmaker.get("markets", []):
                    market_key = market.get("key", "")
                    market_id = f"{sport}:{event_id}:{market_key}"
                    
                    # Get or create tracking
                    if market_id not in self.tracked_markets:
                        self.tracked_markets[market_id] = MarketTracking(
                            market_id=market_id,
                            sport=sport,
                            market_type=market_key,
                            event_id=event_id,
                            event_label=f"{away_team} @ {home_team}",
                            home_team=home_team,
                            away_team=away_team,
                            game_time=game_time,
                        )
                    
                    tracking = self.tracked_markets[market_id]
                    
                    for outcome in market.get("outcomes", []):
                        name = outcome.get("name", "")
                        price = outcome.get("price")
                        point = outcome.get("point")
                        
                        if price is None:
                            continue
                        
                        # Determine side
                        side = self._determine_side(name, home_team, away_team, market_key, point)
                        if not side:
                            continue
                        
                        # Create snapshot
                        snapshot = LineSnapshot(
                            market_id=market_id,
                            sport=sport,
                            market_type=market_key,
                            event_id=event_id,
                            bookmaker=book_key,
                            side=side,
                            price=price,
                            point=point,
                            timestamp=datetime.utcnow(),
                            is_sharp_book=is_sharp,
                        )
                        
                        # Add to history
                        tracking.line_history[book_key].append(snapshot)
                        
                        # Trim history
                        if len(tracking.line_history[book_key]) > self.lw_config.max_history_per_book:
                            tracking.line_history[book_key] = tracking.line_history[book_key][-self.lw_config.max_history_per_book:]
                        
                        # Set opening line (first sharp book)
                        if is_sharp and tracking.opening_line is None:
                            tracking.opening_line = snapshot
                            tracking.opening_time = datetime.utcnow()
                        
                        # Update best prices
                        if side in ["home", "over"]:
                            if tracking.best_home_price is None or price > tracking.best_home_price:
                                tracking.best_home_price = price
                                tracking.best_home_book = book_key
                        else:
                            if tracking.best_away_price is None or price > tracking.best_away_price:
                                tracking.best_away_price = price
                                tracking.best_away_book = book_key
                        
                        tracking.last_update = datetime.utcnow()
        
        self._last_odds_fetch = datetime.utcnow()
    
    def _determine_side(self, name: str, home_team: str, away_team: str, 
                        market_key: str, point: Optional[float]) -> Optional[str]:
        """Determine which side an outcome represents."""
        name_lower = name.lower()
        home_lower = home_team.lower()
        away_lower = away_team.lower()
        
        if market_key == "h2h":
            if home_lower in name_lower:
                return "home"
            elif away_lower in name_lower:
                return "away"
        elif market_key == "spreads":
            if home_lower in name_lower:
                return "home"
            elif away_lower in name_lower:
                return "away"
        elif market_key == "totals":
            if "over" in name_lower:
                return "over"
            elif "under" in name_lower:
                return "under"
        
        return None
    
    # ============================================================
    # Movement Analysis & Alerts
    # ============================================================
    
    async def _analyze_movements(self) -> None:
        """Analyze all tracked markets for significant movements."""
        for market_id, tracking in list(self.tracked_markets.items()):
            if not tracking.is_active:
                continue
            
            # Skip if game already started
            if tracking.game_time < datetime.utcnow():
                tracking.is_active = False
                continue
            
            # Check for steam moves
            await self._check_steam_moves(tracking)
            
            # Check for RLM
            await self._check_rlm(tracking)
            
            # Check for significant line moves
            await self._check_line_moves(tracking)
            
            # Check opening vs current
            await self._check_opening_vs_current(tracking)
    
    async def _check_steam_moves(self, tracking: MarketTracking) -> None:
        """Detect steam moves (sharp book moves)."""
        for book_key, history in tracking.line_history.items():
            if book_key not in self.lw_config.sharp_books:
                continue
            
            if len(history) < 2:
                continue
            
            # Check last two snapshots
            latest = history[-1]
            previous = history[-2]
            
            # Calculate move
            if latest.side in ["home", "over"] and previous.side in ["home", "over"]:
                move_cents = latest.price - previous.price
                if abs(move_cents) >= self.lw_config.steam_threshold_cents:
                    alert_key = f"steam_{tracking.market_id}_{book_key}_{latest.timestamp.isoformat()}"
                    if alert_key not in tracking.alerts_sent:
                        tracking.alerts_sent.add(alert_key)
                        await send_steam_alert(
                            sport=tracking.sport,
                            market=tracking.market_type,
                            team=tracking.home_team if latest.side in ["home", "over"] else tracking.away_team,
                            line_before=previous.price,
                            line_after=latest.price,
                        )
            
            # Check point spread moves
            if latest.point is not None and previous.point is not None:
                move_points = abs(latest.point - previous.point)
                if move_points >= self.lw_config.steam_threshold_points:
                    alert_key = f"steam_spread_{tracking.market_id}_{book_key}_{latest.timestamp.isoformat()}"
                    if alert_key not in tracking.alerts_sent:
                        tracking.alerts_sent.add(alert_key)
                        await send_steam_alert(
                            sport=tracking.sport,
                            market=tracking.market_type,
                            team=tracking.home_team if latest.side in ["home", "over"] else tracking.away_team,
                            line_before=previous.point or 0,
                            line_after=latest.point or 0,
                        )
    
    async def _check_rlm(self, tracking: MarketTracking) -> None:
        """Detect Reverse Line Movement (RLM)."""
        # RLM: Public heavily on one side (>70%), but line moves opposite
        # Need public betting % data - for now, simulate with best price consensus
        
        # Get consensus public side (simplified: majority of books)
        home_count = 0
        away_count = 0
        
        for book_key, history in tracking.line_history.items():
            if not history:
                continue
            latest = history[-1]
            if latest.side in ["home", "over"]:
                home_count += 1
            else:
                away_count += 1
        
        total = home_count + away_count
        if total < 3:  # Need at least a few books
            return
        
        home_pct = home_count / total
        away_pct = away_count / total
        
        # Check if public heavily on one side but sharp line moves opposite
        public_side = "home" if home_pct > away_pct else "away"
        public_pct = max(home_pct, away_pct)
        
        if public_pct >= self.lw_config.rlm_public_threshold:
            # Public heavily on one side - check if sharp line moved opposite
            for book_key in self.lw_config.sharp_books:
                history = tracking.line_history.get(book_key, [])
                if len(history) < 2:
                    continue
                
                latest = history[-1]
                previous = history[-2]
                
                # Check if sharp moved against public
                sharp_side = latest.side
                if (public_side == "home" and sharp_side in ["away", "under"]) or \
                   (public_side == "away" and sharp_side in ["home", "over"]):
                    # RLM detected!
                    alert_key = f"rlm_{tracking.market_id}_{book_key}_{latest.timestamp.isoformat()}"
                    if alert_key not in tracking.alerts_sent:
                        tracking.alerts_sent.add(alert_key)
                        await send_steam_alert(
                            sport=tracking.sport,
                            market=tracking.market_type,
                            team=tracking.away_team if public_side == "home" else tracking.home_team,
                            line_before=previous.price,
                            line_after=latest.price,
                            public_pct=public_pct,
                            sharp_side="opposite public",
                        )
    
    async def _check_line_moves(self, tracking: MarketTracking) -> None:
        """Check for significant line moves across all books."""
        for book_key, history in tracking.line_history.items():
            if len(history) < 2:
                continue
            
            latest = history[-1]
            previous = history[-2]
            
            # Moneyline move
            if latest.price != previous.price:
                move_cents = abs(latest.price - previous.price)
                if move_cents >= self.lw_config.line_move_alert_min_cents:
                    alert_key = f"line_move_{tracking.market_id}_{book_key}_{latest.timestamp.isoformat()}"
                    if alert_key not in tracking.alerts_sent:
                        tracking.alerts_sent.add(alert_key)
                        await send_line_move_alert(
                            sport=tracking.sport,
                            market=tracking.market_type,
                            team=tracking.home_team if latest.side in ["home", "over"] else tracking.away_team,
                            old_line=previous.price,
                            new_line=latest.price,
                            move_size=move_cents,
                        )
            
            # Spread/total move
            if latest.point is not None and previous.point is not None:
                move_points = abs(latest.point - previous.point)
                if move_points >= self.lw_config.line_move_alert_min_points:
                    alert_key = f"line_move_spread_{tracking.market_id}_{book_key}_{latest.timestamp.isoformat()}"
                    if alert_key not in tracking.alerts_sent:
                        tracking.alerts_sent.add(alert_key)
                        await send_line_move_alert(
                            sport=tracking.sport,
                            market=tracking.market_type,
                            team=tracking.home_team if latest.side in ["home", "over"] else tracking.away_team,
                            old_line=previous.point or 0,
                            new_line=latest.point or 0,
                            move_size=move_points,
                        )
    
    async def _check_opening_vs_current(self, tracking: MarketTracking) -> None:
        """Compare current best line to opening line."""
        if tracking.opening_line is None:
            return
        
        # Get current best price
        current_best = tracking.best_home_price if tracking.opening_line.side in ["home", "over"] else tracking.best_away_price
        opening_price = tracking.opening_line.price
        
        if current_best is None:
            return
        
        move_cents = abs(current_best - opening_price)
        if move_cents >= self.lw_config.line_move_alert_min_cents * 2:  # Higher threshold for open->current
            alert_key = f"open_vs_current_{tracking.market_id}_{datetime.utcnow().isoformat()}"
            if alert_key not in tracking.alerts_sent:
                tracking.alerts_sent.add(alert_key)
                await send_line_move_alert(
                    sport=tracking.sport,
                    market=tracking.market_type,
                    team=tracking.home_team if tracking.opening_line.side in ["home", "over"] else tracking.away_team,
                    old_line=opening_price,
                    new_line=current_best,
                    move_size=move_cents,
                    time_elapsed=str(datetime.utcnow() - tracking.opening_time) if tracking.opening_time else None,
                )
    
    async def _check_live_games(self) -> None:
        """Check live games for in-play movements."""
        # In production: monitor live odds more frequently
        # For now, just check if any tracked games are live
        for market_id, tracking in list(self.tracked_markets.items()):
            if not tracking.is_active:
                continue
            
            # Check game status
            try:
                from ..fetch.espn import scoreboard
                data = scoreboard(tracking.sport)
                for event in data.get("events", []):
                    if event.get("id") == tracking.event_id:
                        comp = event.get("competitions", [{}])[0]
                        status = comp.get("status", {}).get("type", {}).get("name", "")
                        if status in ["STATUS_IN_PROGRESS", "STATUS_HALFTIME"]:
                            # Game is live - could increase polling frequency
                            pass
                        elif status == "STATUS_FINAL":
                            tracking.is_active = False
            except Exception:
                pass
    
    async def _cleanup_old_markets(self) -> None:
        """Remove old completed markets."""
        cutoff = datetime.utcnow() - timedelta(hours=self.lw_config.retention_hours)
        for market_id, tracking in list(self.tracked_markets.items()):
            if tracking.last_update < cutoff and not tracking.is_active:
                del self.tracked_markets[market_id]
    
    async def _load_tracking_state(self) -> None:
        """Load tracking state from database."""
        try:
            cursor = self._db.execute("""
                SELECT market_id, data FROM line_tracking
            """)
            for row in cursor.fetchall():
                data = json.loads(row[1])
                tracking = MarketTracking(
                    market_id=data["market_id"],
                    sport=data["sport"],
                    market_type=data["market_type"],
                    event_id=data["event_id"],
                    event_label=data["event_label"],
                    home_team=data["home_team"],
                    away_team=data["away_team"],
                    game_time=datetime.fromisoformat(data["game_time"]),
                    best_home_price=data.get("best_home_price"),
                    best_away_price=data.get("best_away_price"),
                    best_home_book=data.get("best_home_book"),
                    best_away_book=data.get("best_away_book"),
                    last_update=datetime.fromisoformat(data["last_update"]),
                    is_active=data.get("is_active", True),
                    alerts_sent=set(data.get("alerts_sent", [])),
                )
                self.tracked_markets[row[0]] = tracking
        except Exception:
            pass  # First run
    
    async def _save_tracking_state(self) -> None:
        """Save tracking state to database."""
        try:
            for market_id, tracking in self.tracked_markets.items():
                self._db.execute("""
                    INSERT OR REPLACE INTO line_tracking (market_id, data, updated_at)
                    VALUES (?, ?, ?)
                """, (
                    market_id,
                    json.dumps({
                        "market_id": tracking.market_id,
                        "sport": tracking.sport,
                        "market_type": tracking.market_type,
                        "event_id": tracking.event_id,
                        "event_label": tracking.event_label,
                        "home_team": tracking.home_team,
                        "away_team": tracking.away_team,
                        "game_time": tracking.game_time.isoformat(),
                        "best_home_price": tracking.best_home_price,
                        "best_away_price": tracking.best_away_price,
                        "best_home_book": tracking.best_home_book,
                        "best_away_book": tracking.best_away_book,
                        "last_update": tracking.last_update.isoformat(),
                        "is_active": tracking.is_active,
                        "alerts_sent": list(tracking.alerts_sent),
                    }),
                    datetime.utcnow().isoformat(),
                ))
            self._db.commit()
        except Exception as e:
            print(f"Failed to save tracking state: {e}")
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Handle odds update event - detect steam/RLM from real line movements."""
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
            
            if not all([event_id, sport, market, bookmaker, side, price is not None]):
                return
            
            # Find matching tracked market
            market_key = f"{event_id}_{market}"
            tracking = self.tracked_markets.get(market_key)
            
            if not tracking:
                return
            
            # Record line history
            snapshot = LineSnapshot(
                market_id=market_key,
                sport=sport,
                market_type=market,
                event_id=event_id,
                bookmaker=bookmaker,
                side=side,
                price=price,
                point=point,
                timestamp=timestamp,
                is_sharp_book=bookmaker in self.lw_config.sharp_books,
            )
            
            tracking.line_history[bookmaker].append(snapshot)
            
            # Detect steam moves via SteamMoveSignal
            from statscout.signals.registry import SIGNAL_REGISTRY
            steam_signal = SIGNAL_REGISTRY.get("steam_move")
            if steam_signal:
                outcome = "home" if side in ["home", "over"] else "away"
                result = steam_signal.process_line_move(
                    sport=sport,
                    market=market,
                    outcome=outcome,
                    book=bookmaker,
                    old_line=point or 0,
                    new_line=point or 0,
                    timestamp=timestamp,
                )
                if result:
                    # Steam detected - publish signal event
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
                    await send_steam_alert(
                        sport=sport,
                        market=market,
                        team=tracking.home_team if outcome == "home" else tracking.away_team,
                        line_before=point,
                        line_after=point,
                    )
            
            # Also feed bookmaker_behavior signal
            book_signal = SIGNAL_REGISTRY.get("bookmaker_behavior")
            if book_signal:
                book_result = book_signal.compute(
                    {"sport": sport, "event_id": event_id, "market": market},
                    {"line_moves": [{
                        "book": bookmaker,
                        "side": side,
                        "price": price,
                        "point": point,
                        "timestamp": timestamp.isoformat(),
                    }], "ticket_pct": 50, "handle_pct": 50, "line_change": 0},
                    None
                )
                if book_result and book_result.value > 0:
                    await self.event_bus.publish("signal.bookmaker_behavior", {
                        "event_id": event_id,
                        "sport": sport,
                        "market": market,
                        "value": book_result.value,
                        "metadata": book_result.metadata,
                    })
            
            # Run existing detection logic
            await self._check_steam_moves(tracking)
            await self._check_rlm(tracking)
            await self._check_line_moves(tracking)
            
        except Exception as e:
            print(f"Line watcher odds update error: {e}")
    
    async def _on_game_live(self, event: Event) -> None:
        """Handle game going live."""
        pass
    
    async def _on_game_final(self, event: Event) -> None:
        """Handle game final."""
        event_id = event.data.get("event_id")
        for market_id, tracking in self.tracked_markets.items():
            if tracking.event_id == event_id:
                tracking.is_active = False
    
    def get_tracked_markets(self) -> List[Dict]:
        """Get all tracked markets."""
        return [
            {
                "market_id": mid,
                "sport": t.sport,
                "market": t.market_type,
                "event": t.event_label,
                "game_time": t.game_time.isoformat(),
                "opening_line": t.opening_line.price if t.opening_line else None,
                "best_home": t.best_home_price,
                "best_away": t.best_away_price,
                "is_active": t.is_active,
                "alerts_count": len(t.alerts_sent),
            }
            for mid, t in self.tracked_markets.items()
        ]


async def create_line_watcher(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    lw_config: Dict = None
) -> LineWatcherAgent:
    """Create and start a Line Watcher agent."""
    if config is None:
        config = AgentConfig(
            name="LineWatcher",
            interval_seconds=60,  # Analyze every minute
            config={"line_watcher": lw_config or {}}
        )
    
    agent = LineWatcherAgent(config, event_bus)
    await agent.start()
    return agent