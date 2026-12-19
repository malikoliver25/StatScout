"""
Market Maker Agent - Posts 2-sided lines, earns vig.
Captures spread, not just edge.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import asyncio
import random
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..domain.services import implied_probability, calculate_vig, remove_vig, american_to_decimal, decimal_to_american
from ..notify import send_agent_alert
from .. import db as dbmod


@dataclass
class MarketLine:
    """A two-sided market line."""
    sport: str
    market_type: MarketType
    event_id: str
    event_label: str
    home_team: str
    away_team: str
    game_time: datetime
    
    # Our posted lines
    our_home_price: int
    our_away_price: int
    our_line: float
    
    # Market reference (sharp books)
    sharp_home_price: int
    sharp_away_price: int
    sharp_line: float
    
    # Our edge on each side
    home_edge: float
    away_edge: float
    
    # Volume tracking
    volume_home: float = 0.0
    volume_away: float = 0.0
    max_volume: float = 10.0  # Max units per side
    
    # Status
    is_active: bool = True
    last_update: datetime = field(default_factory=datetime.utcnow)
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class MarketMakerConfig:
    """Configuration for Market Maker."""
    min_edge_to_post: float = 0.02  # Minimum edge to post a line
    max_vig: float = 0.05  # Maximum vig we charge
    target_vig: float = 0.03  # Target vig
    max_position_per_market: float = 5.0  # Max units per market
    max_total_exposure: float = 50.0  # Max total exposure
    line_move_threshold: float = 0.5  # Points before we adjust
    rebalance_interval_minutes: int = 5
    sharp_books: List[str] = field(default_factory=lambda: ["pinnacle", "circa", "bookmaker"])
    min_time_to_game_hours: float = 1.0  # Don't post within 1 hour of game


class MarketMakerAgent(BaseAgent):
    """
    Market Maker Agent - Posts two-sided lines, earns vig.
    
    Responsibilities:
    - Monitor sharp book lines
    - Post two-sided lines with built-in vig
    - Manage inventory/risk on each side
    - Rebalance when lines move
    - Earn spread/vig regardless of outcome
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.mm_config = MarketMakerConfig(**config.config.get("market_maker", {}))
        self.active_markets: Dict[str, MarketLine] = {}
        self._db = None
        self._sharp_lines_cache: Dict[str, Any] = {}
    
    async def _on_start(self) -> None:
        """Initialize market maker."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._load_active_markets()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("odds.updated", self._on_odds_updated)
            self.event_bus.subscribe("market.close", self._on_market_close)
            self.event_bus.subscribe("bet.filled", self._on_bet_filled)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Market Maker started - posting two-sided lines",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        """Save state and close markets."""
        await self._close_all_markets("Agent stopped")
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Market Maker stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        """Main loop: refresh lines, rebalance, post new markets."""
        await self._refresh_sharp_lines()
        await self._rebalance_active_markets()
        await self._post_new_markets()
        await self._cleanup_expired_markets()
    
    # ============================================================
    # Core Market Making Logic
    # ============================================================
    
    async def _refresh_sharp_lines(self) -> None:
        """Fetch latest lines from sharp books."""
        # In production: fetch from Pinnacle, Circa, Bookmaker APIs
        # For now: simulate or fetch from our odds cache
        try:
            from ..fetch.odds import events
            from .. import db as dbmod
            
            db = dbmod.connect()
            sports = ["americanfootball_nfl", "basketball_nba", "icehockey_nhl"]
            markets = ["h2h", "spreads", "totals"]
            
            for sport in sports:
                try:
                    data = await events(db, sport, self.mm_config.sharp_books, markets)
                    self._process_sharp_lines(sport, data)
                except Exception as e:
                    print(f"Error fetching sharp lines for {sport}: {e}")
                    
        except Exception as e:
            print(f"Error refreshing sharp lines: {e}")
    
    def _process_sharp_lines(self, sport: str, data: List[Dict]) -> None:
        """Process sharp book lines into our cache."""
        for event in data:
            event_id = event.get("id")
            if not event_id:
                continue
            
            commence_time = event.get("commence_time")
            if not commence_time:
                continue
            
            game_time = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
            hours_to_game = (game_time - datetime.utcnow()).total_seconds() / 3600
            
            if hours_to_game < self.mm_config.min_time_to_game_hours:
                continue  # Too close to game time
            
            # Extract best lines from sharp books
            for bookmaker in event.get("bookmakers", []):
                book_key = bookmaker.get("key", "")
                if book_key not in self.mm_config.sharp_books:
                    continue
                
                for market in bookmaker.get("markets", []):
                    market_key = market.get("key", "")
                    
                    # Store best price per outcome
                    cache_key = f"{sport}:{event_id}:{market_key}"
                    if cache_key not in self._sharp_lines_cache:
                        self._sharp_lines_cache[cache_key] = {
                            "event_id": event_id,
                            "sport": sport,
                            "market": market_key,
                            "game_time": game_time,
                            "outcomes": {},
                        }
                    
                    for outcome in market.get("outcomes", []):
                        name = outcome.get("name", "")
                        price = outcome.get("price")
                        point = outcome.get("point")
                        
                        if name not in self._sharp_lines_cache[cache_key]["outcomes"]:
                            self._sharp_lines_cache[cache_key]["outcomes"][name] = {
                                "price": price,
                                "point": point,
                                "book": book_key,
                            }
                        elif price and price > self._sharp_lines_cache[cache_key]["outcomes"][name]["price"]:
                            # Better price
                            self._sharp_lines_cache[cache_key]["outcomes"][name] = {
                                "price": price,
                                "point": point,
                                "book": book_key,
                            }
    
    async def _post_new_markets(self) -> None:
        """Post new two-sided markets where we have edge."""
        for cache_key, data in self._sharp_lines_cache.items():
            if not data["outcomes"]:
                continue
            
            # Check if we already have this market
            market_id = f"{data['sport']}:{data['event_id']}:{data['market']}"
            if market_id in self.active_markets:
                continue
            
            # Need at least 2 outcomes for two-sided market
            outcomes = list(data["outcomes"].keys())
            if len(outcomes) < 2:
                continue
            
            # Calculate our two-sided line
            our_line = self._calculate_two_sided_line(data)
            if not our_line:
                continue
            
            home_edge, away_edge = our_line["home_edge"], our_line["away_edge"]
            
            # Only post if we have edge on at least one side
            if max(home_edge, away_edge) < self.mm_config.min_edge_to_post:
                continue
            
            # Create market line
            market_line = MarketLine(
                sport=data["sport"],
                market_type=MarketType(data["market"]),
                event_id=data["event_id"],
                event_label=f"{outcomes[0]} vs {outcomes[1]}",
                home_team=outcomes[0],
                away_team=outcomes[1],
                game_time=data["game_time"],
                our_home_price=our_line["home_price"],
                our_away_price=our_line["away_price"],
                our_line=our_line["line"],
                sharp_home_price=our_line["sharp_home_price"],
                sharp_away_price=our_line["sharp_away_price"],
                sharp_line=our_line["sharp_line"],
                home_edge=home_edge,
                away_edge=away_edge,
            )
            
            self.active_markets[market_id] = market_line
            await self._save_market_line(market_line)
            
            send_agent_alert(
                self.config.name, "milestone",
                f"Posted new market: {market_line.event_label} - Home {home_edge:.1%}, Away {away_edge:.1%}",
                priority=2,
                details={"market_id": market_id}
            )
    
    def _calculate_two_sided_line(self, data: Dict) -> Optional[Dict]:
        """Calculate our two-sided line from sharp book lines."""
        outcomes = data["outcomes"]
        if len(outcomes) != 2:
            return None  # Only handle 2-outcome markets for now
        
        names = list(outcomes.keys())
        outcome_a = outcomes[names[0]]
        outcome_b = outcomes[names[1]]
        
        # Get sharp prices
        price_a = outcome_a["price"]
        price_b = outcome_b["price"]
        point_a = outcome_a.get("point")
        point_b = outcome_b.get("point")
        
        if price_a is None or price_b is None:
            return None
        
        # Remove vig to get fair probabilities
        fair_a, fair_b = remove_vig(price_a, price_b)
        
        # Add our target vig
        # We want to offer slightly worse prices than fair to capture vig
        target_vig = self.mm_config.target_vig
        
        # Adjust prices to include our vig
        # fair_prob * (1 + target_vig) = our_implied_prob
        our_prob_a = fair_a * (1 + target_vig)
        our_prob_b = fair_b * (1 + target_vig)
        
        # Normalize
        total = our_prob_a + our_prob_b
        our_prob_a /= total
        our_prob_b /= total
        
        # Convert back to American odds
        our_price_a = decimal_to_american(1 / our_prob_a)
        our_price_b = decimal_to_american(1 / our_prob_b)
        
        # Calculate edges
        edge_a = our_prob_a * (1 + (price_a / 100 if price_a > 0 else 100 / abs(price_a))) - 1
        edge_b = our_prob_b * (1 + (price_b / 100 if price_b > 0 else 100 / abs(price_b))) - 1
        
        # Use sharp line as reference (average of points)
        sharp_line = 0
        if point_a is not None and point_b is not None:
            sharp_line = (point_a + point_b) / 2
        
        return {
            "home_price": our_price_a,
            "away_price": our_price_b,
            "line": sharp_line,
            "sharp_home_price": price_a,
            "sharp_away_price": price_b,
            "sharp_line": sharp_line,
            "home_edge": edge_a,
            "away_edge": edge_b,
        }
    
    async def _rebalance_active_markets(self) -> None:
        """Rebalance active markets when sharp lines move."""
        for market_id, market in list(self.active_markets.items()):
            if not market.is_active:
                continue
            
            # Check if sharp line moved significantly
            cache_key = f"{market.sport}:{market.event_id}:{market.market_type.value}"
            sharp_data = self._sharp_lines_cache.get(cache_key)
            
            if not sharp_data or not sharp_data["outcomes"]:
                continue
            
            # Recalculate our line
            new_line = self._calculate_two_sided_line(sharp_data)
            if not new_line:
                continue
            
            line_move = abs(new_line["line"] - market.our_line)
            if line_move >= self.mm_config.line_move_threshold:
                # Significant move - rebalance
                await self._rebalance_market(market_id, new_line)
    
    async def _rebalance_market(self, market_id: str, new_line: Dict) -> None:
        """Rebalance a market by adjusting our posted lines."""
        market = self.active_markets.get(market_id)
        if not market:
            return
        
        old_home_price = market.our_home_price
        old_away_price = market.our_away_price
        
        market.our_home_price = new_line["home_price"]
        market.our_away_price = new_line["away_price"]
        market.our_line = new_line["line"]
        market.home_edge = new_line["home_edge"]
        market.away_edge = new_line["away_edge"]
        market.last_update = datetime.utcnow()
        
        await self._save_market_line(market)
        
        send_agent_alert(
            self.config.name, "info",
            f"Rebalanced market {market_id}: Home {old_home_price}→{new_line['home_price']}, Away {old_away_price}→{new_line['away_price']}",
            priority=2,
            details={"market_id": market_id}
        )
    
    async def _on_bet_filled(self, event: Event) -> None:
        """Handle bet filled on our market."""
        data = event.data
        market_id = data.get("market_id")
        side = data.get("side")  # "home" or "away"
        units = data.get("units", 0)
        price = data.get("price", 0)
        
        market = self.active_markets.get(market_id)
        if not market:
            return
        
        # Update volume
        if side == "home":
            market.volume_home += units
        else:
            market.volume_away += units
        
        # Check if we need to hedge or adjust
        total_volume = market.volume_home + market.volume_away
        if total_volume > market.max_volume:
            # Max exposure reached - close market or adjust prices
            await self._manage_exposure(market_id)
        
        await self._save_market_line(market)
    
    async def _manage_exposure(self, market_id: str) -> None:
        """Manage exposure when one side gets too much action."""
        market = self.active_markets.get(market_id)
        if not market:
            return
        
        # If heavily imbalanced, worsen price on heavy side
        total = market.volume_home + market.volume_away
        if total == 0:
            return
        
        home_pct = market.volume_home / total
        away_pct = market.volume_away / total
        
        if home_pct > 0.7:  # Too much home action
            # Worsen home price by 5-10 cents
            market.our_home_price -= 10
            market.last_update = datetime.utcnow()
            await self._save_market_line(market)
            
            send_agent_alert(
                self.config.name, "warning",
                f"Exposure management: worsened home price on {market_id} (home {home_pct:.0%})",
                priority=2
            )
        elif away_pct > 0.7:
            market.our_away_price -= 10
            market.last_update = datetime.utcnow()
            await self._save_market_line(market)
            
            send_agent_alert(
                self.config.name, "warning",
                f"Exposure management: worsened away price on {market_id} (away {away_pct:.0%})",
                priority=2
            )
    
    async def _cleanup_expired_markets(self) -> None:
        """Remove expired or completed markets."""
        now = datetime.utcnow()
        for market_id, market in list(self.active_markets.items()):
            if not market.is_active:
                continue
            
            # Check if game started
            if market.game_time < now:
                market.is_active = False
                await self._close_market(market_id, "Game started")
            
            # Check if too old (no action for 24 hours)
            elif (now - market.last_update).total_seconds() > 86400:
                market.is_active = False
                await self._close_market(market_id, "Stale market")
    
    async def _close_market(self, market_id: str, reason: str) -> None:
        """Close a market."""
        market = self.active_markets.get(market_id)
        if not market:
            return
        
        market.is_active = False
        await self._save_market_line(market)
        
        send_agent_alert(
            self.config.name, "info",
            f"Closed market {market_id}: {reason}",
            priority=2,
            details={"market_id": market_id, "reason": reason}
        )
    
    async def _close_all_markets(self, reason: str) -> None:
        """Close all active markets."""
        for market_id in list(self.active_markets.keys()):
            await self._close_market(market_id, reason)
    
    async def _on_market_close(self, event: Event) -> None:
        """Handle market close event."""
        market_id = event.data.get("market_id")
        if market_id in self.active_markets:
            await self._close_market(market_id, "External close signal")
    
    async def _on_odds_updated(self, event: Event) -> None:
        """Handle odds update event."""
        # Trigger refresh
        pass
    
    async def _on_bet_filled(self, event: Event) -> None:
        """Handle bet filled on our market."""
        # Handled in _run_once via event subscription
        pass
    
    async def _save_market_line(self, market: MarketLine) -> None:
        """Save market line to database."""
        try:
            import json
            self._db.execute("""
                INSERT OR REPLACE INTO market_lines 
                (market_id, sport, event_id, market_type, data, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                f"{market.sport}:{market.event_id}:{market.market_type.value}",
                market.sport,
                market.event_id,
                market.market_type.value,
                json.dumps({
                    "our_home_price": market.our_home_price,
                    "our_away_price": market.our_away_price,
                    "our_line": market.our_line,
                    "sharp_home_price": market.sharp_home_price,
                    "sharp_away_price": market.sharp_away_price,
                    "sharp_line": market.sharp_line,
                    "home_edge": market.home_edge,
                    "away_edge": market.away_edge,
                    "volume_home": market.volume_home,
                    "volume_away": market.volume_away,
                    "is_active": market.is_active,
                    "created_at": market.created_at.isoformat(),
                    "last_update": market.last_update.isoformat(),
                }),
                datetime.utcnow().isoformat(),
            ))
            self._db.commit()
        except Exception as e:
            print(f"Failed to save market line: {e}")
    
    async def _load_active_markets(self) -> None:
        """Load active markets from database."""
        try:
            import json
            cursor = self._db.execute("""
                SELECT market_id, data FROM market_lines
                WHERE json_extract(data, '$.is_active') = 1
            """)
            for row in cursor.fetchall():
                data = json.loads(row[1])
                market = MarketLine(
                    sport=data.get("sport", ""),
                    market_type=MarketType(data.get("market_type", "spreads")),
                    event_id=data.get("event_id", ""),
                    event_label=data.get("event_label", ""),
                    home_team=data.get("home_team", ""),
                    away_team=data.get("away_team", ""),
                    game_time=datetime.fromisoformat(data.get("game_time", datetime.utcnow().isoformat())),
                    our_home_price=data.get("our_home_price", 0),
                    our_away_price=data.get("our_away_price", 0),
                    our_line=data.get("our_line", 0),
                    sharp_home_price=data.get("sharp_home_price", 0),
                    sharp_away_price=data.get("sharp_away_price", 0),
                    sharp_line=data.get("sharp_line", 0),
                    home_edge=data.get("home_edge", 0),
                    away_edge=data.get("away_edge", 0),
                    volume_home=data.get("volume_home", 0),
                    volume_away=data.get("volume_away", 0),
                    is_active=data.get("is_active", True),
                    created_at=datetime.fromisoformat(data.get("created_at", datetime.utcnow().isoformat())),
                    last_update=datetime.fromisoformat(data.get("last_update", datetime.utcnow().isoformat())),
                )
                self.active_markets[row[0]] = market
        except Exception as e:
            print(f"Failed to load active markets: {e}")
    
    def get_active_markets(self) -> List[Dict]:
        """Get all active markets."""
        return [
            {
                "market_id": mid,
                "sport": m.sport,
                "event": m.event_label,
                "market_type": m.market_type.value,
                "home_price": m.our_home_price,
                "away_price": m.our_away_price,
                "line": m.our_line,
                "home_edge": f"{m.home_edge:.2%}",
                "away_edge": f"{m.away_edge:.2%}",
                "volume_home": m.volume_home,
                "volume_away": m.volume_away,
                "is_active": m.is_active,
            }
            for mid, m in self.active_markets.items()
            if m.is_active
        ]


async def create_market_maker(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    mm_config: Dict = None
) -> MarketMakerAgent:
    """Create and start a Market Maker agent."""
    if config is None:
        config = AgentConfig(
            name="MarketMaker",
            interval_seconds=300,  # Every 5 minutes
            config={"market_maker": mm_config or {}}
        )
    
    agent = MarketMakerAgent(config, event_bus)
    await agent.start()
    return agent