"""
Automated Prop Scanner.
Auto-discovers +EV player props across all markets using model baselines and market prices.
"""

from __future__ import annotations
import asyncio
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

from .. import db as dbmod
from ..fetch import odds as odds_api
from ..fetch import async_client as async_fetch
from ..engine import odds_math as om
from ..engine import calibrate
from ..models.registry import get_model_registry
from ..engine import picks as picks_mod

logger = logging.getLogger(__name__)


@dataclass
class PropScanConfig:
    """Configuration for prop scanning."""
    # Edge floors
    min_edge: float = 0.02          # 2% minimum edge
    min_model_prob: float = 0.55    # Minimum model probability
    max_model_prob: float = 0.90    # Maximum model probability
    
    # Market quality
    min_liquidity_usd: float = 500  # Minimum liquidity (implied from book count)
    min_books: int = 3              # Minimum books offering the market
    max_vig_pct: float = 0.05       # Maximum 5% vig
    
    # Filters
    min_model_prob_leg: float = 0.52  # For SGP legs
    max_model_prob_leg: float = 0.90
    
    # Prop types to scan
    scan_player_props: bool = True
    scan_game_props: bool = True
    scan_team_props: bool = True
    
    # Sports to scan
    sports: List[str] = field(default_factory=lambda: [
        "basketball_nba", "basketball_ncaab", "basketball_wnba",
        "americanfootball_nfl", "americanfootball_ncaaf",
        "icehockey_nhl", "baseball_mlb",
        "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
        "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls", "soccer_uefa_champs_league",
        "mma_mixed_martial_arts", "boxing_boxing",
    ])
    
    # Key numbers for middle detection per sport
    key_numbers: Dict[str, List[float]] = field(default_factory=lambda: {
        "americanfootball_nfl": [3, 7, 10, 14, 17, 20, 24, 27],
        "americanfootball_ncaaf": [3, 7, 10, 14, 17, 21, 24, 28, 31, 35],
        "basketball_nba": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "basketball_ncaab": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "baseball_mlb": [1, 2, 3, 4, 5],  # Run line key numbers
        "soccer_epl": [1, 2, 3],  # Goal key numbers
        "soccer_spain_la_liga": [1, 2, 3],
        "soccer_germany_bundesliga": [1, 2, 3],
        "soccer_italy_serie_a": [1, 2, 3],
        "soccer_france_ligue_one": [1, 2, 3],
        "soccer_usa_mls": [1, 2, 3],
        "soccer_uefa_champs_league": [1, 2, 3],
    })
    
    # Alternate lines to scan per sport (for middles/arbitrage)
    alt_lines_by_sport: Dict[str, Dict[str, List[float]]] = field(default_factory=lambda: {
        "americanfootball_nfl": {
            "spread": [-2.5, -3.5, -4.5, -5.5, -6.5, -7.5, -8.5, -9.5, -10.5, -11.5, -12.5, -13.5, -14.5],
            "total": [35.5, 36.5, 37.5, 38.5, 39.5, 40.5, 41.5, 42.5, 43.5, 44.5, 45.5, 46.5, 47.5, 48.5, 49.5, 50.5, 51.5, 52.5, 53.5, 54.5, 55.5],
        },
        "americanfootball_ncaaf": {
            "spread": [-3.5, -7.5, -10.5, -14.5, -17.5, -21.5, -24.5, -28.5, -31.5, -35.5],
            "total": [40.5, 42.5, 44.5, 46.5, 48.5, 50.5, 52.5, 54.5, 56.5, 58.5, 60.5, 62.5, 64.5, 66.5, 68.5, 70.5, 72.5, 74.5],
        },
        "basketball_nba": {
            "spread": [-1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5, -8.5, -9.5, -10.5, -11.5, -12.5],
            "total": [200.5, 202.5, 204.5, 206.5, 208.5, 210.5, 212.5, 214.5, 216.5, 218.5, 220.5, 222.5, 224.5, 226.5, 228.5, 230.5, 232.5, 234.5, 236.5, 238.5],
        },
        "basketball_ncaab": {
            "spread": [-1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5, -8.5, -9.5, -10.5, -11.5, -12.5],
            "total": [120.5, 122.5, 124.5, 126.5, 128.5, 130.5, 132.5, 134.5, 136.5, 138.5, 140.5, 142.5, 144.5, 146.5, 148.5, 150.5, 152.5, 154.5, 156.5, 158.5],
        },
        "baseball_mlb": {
            "total": [4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5],
        },
        "soccer_epl": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_spain_la_liga": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_germany_bundesliga": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_italy_serie_a": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_france_ligue_one": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_usa_mls": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
        "soccer_uefa_champs_league": {
            "spread": [-0.5, -1.5, -2.5],
            "total": [1.5, 2.5, 3.5],
        },
    })
    
    # Prop markets to scan per sport
    markets_by_sport: Dict[str, List[str]] = field(default_factory=lambda: {
        "basketball_nba": [
            "player_points", "player_rebounds", "player_assists",
            "player_points_rebounds_assists", "player_points_rebounds",
            "player_points_assists", "player_threes_made",
            "player_steals", "player_blocks", "player_turnovers",
            "player_fouls", "player_free_throws_made",
            "player_first_basket", "player_anytime_td",  # NFL cross-sport
        ],
        "basketball_ncaab": [
            "player_points", "player_rebounds", "player_assists",
            "player_points_rebounds_assists", "player_threes_made",
        ],
        "basketball_wnba": [
            "player_points", "player_rebounds", "player_assists",
        ],
        "americanfootball_nfl": [
            "player_pass_yds", "player_pass_tds", "player_rush_yds",
            "player_rush_tds", "player_reception_yds", "player_receptions",
            "player_anytime_td", "player_first_td", "player_last_td",
            "player_reception_tds", "player_interceptions",
        ],
        "americanfootball_ncaaf": [
            "player_pass_yds", "player_pass_tds", "player_rush_yds",
            "player_rush_tds", "player_reception_yds", "player_receptions",
        ],
        "icehockey_nhl": [
            "player_shots_on_goal", "player_goals", "player_assists",
            "player_points", "player_saves", "player_blocked_shots",
            "player_goal_scorer_first", "player_goal_scorer_anytime",
        ],
        "baseball_mlb": [
            "batter_hits", "batter_total_bases", "batter_home_runs",
            "batter_hits_runs_rbis", "batter_rbis", "batter_runs",
            "pitcher_strikeouts", "pitcher_hits_allowed",
            "pitcher_earned_runs", "pitcher_outs_recorded",
        ],
        "soccer_epl": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
            "player_fouls", "player_to_receive_card",
        ],
        "soccer_spain_la_liga": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
        ],
        "soccer_germany_bundesliga": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
        ],
        "soccer_italy_serie_a": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
        ],
        "soccer_france_ligue_one": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
        ],
        "soccer_uefa_champs_league": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
        ],
        "soccer_italy_serie_a": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
            "player_fouls", "player_saves",
        ],
        "soccer_france_ligue_one": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
            "player_fouls", "player_saves",
        ],
        "soccer_usa_mls": [
            "player_first_goal_scorer", "player_goal_scorer_anytime",
            "player_shots", "player_shots_on_target", "player_assists",
            "player_fouls", "player_saves",
        ],
        "mma_mixed_martial_arts": [
            "player_significant_strikes", "player_takedowns", "player_knockdowns",
        ],
        "boxing_boxing": [
            "player_significant_strikes", "player_takedowns", "player_knockdowns",
        ],
    })


@dataclass
class PropCandidate:
    """A candidate prop bet."""
    event_id: str
    sport: str
    market: str
    player: str
    side: str  # "over" or "under"
    price: int
    point: float
    model_prob: float
    implied_prob: float
    edge: float
    ev: float
    model_prob_season: float
    model_prob_last5: float
    usage_rate: float
    minutes_projection: float
    liquidity_score: float
    book_count: int
    vig_pct: float
    best_book: str
    best_price: int
    category_scores: Dict[str, float]


class PropScanner:
    """
    Automated prop scanner.
    Scans all available prop markets for +EV opportunities.
    """
    
    def __init__(
        self,
        db,
        config: Optional[PropScanConfig] = None,
        model_registry: Optional[Any] = None,
    ):
        self.db = db
        self.config = config or PropScanConfig()
        self.registry = get_model_registry()
    
    async def scan_all(self, events: List[Dict]) -> List[Dict]:
        """Scan all events for +EV props."""
        all_props = []
        
        for event in events:
            sport = event.get("sport", "")
            if sport not in self.config.sports:
                continue
            
            # Get markets to scan for this sport
            markets = self.config.markets_by_sport.get(sport, [])
            if not markets:
                continue
            
            # Get event odds for prop markets
            event_props = await self._fetch_event_props(event, markets)
            
            for prop in event_props:
                prop["event_id"] = event.get("id", "")
                prop["sport"] = sport
                prop["home_team"] = event.get("home_team", "")
                prop["away_team"] = event.get("away_team", "")
                prop["commence_time"] = event.get("commence_time", "")
                
                # Score and filter
                scored = self._score_prop(prop)
                if scored and self._passes_filters(scored):
                    all_props.append(scored)
        
        # Sort by edge descending
        all_props.sort(key=lambda x: x.get("edge", 0), reverse=True)
        return all_props
    
    async def _fetch_event_props(self, event: Dict, markets: List[str]) -> List[Dict]:
        """Fetch all prop markets for an event."""
        props = []
        event_id = event.get("id", "")
        sport = event.get("sport", "")
        
        # Get odds from database (already fetched by main pipeline)
        # In production, this would query odds_snapshots table
        for market in markets:
            market_key = f"player_{market}" if not market.startswith("player_") else market
            
            # Query database for this event/market
            rows = self.db.execute("""
                SELECT outcome, price, point, book, market
                FROM odds_snapshots
                WHERE event_id = ? AND market = ?
                AND ts IN (
                    SELECT MAX(ts) FROM odds_snapshots i
                    WHERE i.event_id = o.event_id AND i.market = o.market
                    GROUP BY i.book, i.outcome
                )
            """, (event.get("id", ""), market_key)).fetchall()
            
            if not rows:
                continue
            
            # Group by outcome (player + over/under)
            by_outcome = defaultdict(list)
            for row in rows:
                key = (row["outcome"], row.get("point"))
                by_outcome[key].append({
                    "book": row["book"],
                    "price": row["price"],
                    "point": row["point"],
                    "market": row["market"],
                })
            
            # Process each outcome (player + over/under)
            for (outcome, point), books in by_outcome.items():
                if len(books) < 3:  # Minimum liquidity
                    continue
                
                # Parse player and side from outcome
                # Outcome format: "Player Name Over" or "Player Name Under"
                parts = outcome.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                player, side = parts[0], parts[1].lower()
                if side not in ("over", "under"):
                    continue
                
                # Get best price
                best = max(books, key=lambda b: b["price"] if side == "over" else -b["price"])
                
                prop = {
                    "player": player,
                    "side": side,
                    "point": point,
                    "price": best["price"],
                    "best_book": best["book"],
                    "best_price": best["price"],
                    "book_count": len(books),
                    "vig_pct": self._calc_vig(books),
                    "market": market_key,
                }
                props.append(prop)
        
        return props
    
    def _calc_vig(self, books: List[Dict]) -> float:
        """Calculate vig from book prices."""
        prices = [b["price"] for b in books if b["price"] != 0]
        if len(prices) < 2:
            return 1.0
        implied = sum(1.0 / (p/100 + 1) if p > 0 else abs(p)/(100+abs(p)) for p in prices)
        return implied - 1.0
    
    def _score_prop(self, prop: Dict) -> Optional[Dict]:
        """Score a prop using model probability."""
        # Get model probability from player stats
        player = prop.get("player", "")
        sport = prop.get("sport", "")  # Would need to pass this
        market = prop.get("market", "")
        point = prop.get("point", 0)
        side = prop.get("side", "over")
        
        # Get player season stats
        # This would query the player_stats table
        # For now, use placeholder
        model_prob = self._estimate_model_prob(prop)
        
        if model_prob is None or model_prob < 0.52 or model_prob > 0.90:
            return None
        
        # Get implied probability from price
        price = prop.get("best_price", 0)
        implied = american_to_implied(price)
        
        # Calculate edge
        edge = model_prob - implied
        
        if edge < 0.02:  # 2% minimum
            return None
        
        # Calculate EV
        ev = om.ev_per_unit(model_prob, price, 0.0)
        
        # Calculate liquidity score
        liquidity = self._calc_liquidity(prop)
        
        return {
            **prop,
            "model_prob": model_prob,
            "implied_prob": implied,
            "edge": edge,
            "ev": ev,
            "liquidity_score": liquidity,
        }
    
    def _estimate_model_prob(self, prop: Dict) -> Optional[float]:
        """Estimate model probability for a prop."""
        # This would use the player_stats table and game context
        # Placeholder implementation
        player = prop.get("player", "").lower()
        sport = prop.get("sport", "")
        market = prop.get("market", "")
        point = prop.get("point", 0)
        side = prop.get("side", "over")
        
        # Try to get from player_stats table
        rows = self.db.execute("""
            SELECT * FROM player_stats 
            WHERE LOWER(player_name) = ? AND sport = ?
        """, (player, sport)).fetchone()
        
        if not rows:
            return None
        
        # Map market to stat key
        stat_key_map = {
            "player_points": "PTS",
            "player_rebounds": "REB",
            "player_assists": "AST",
            "player_receptions": "REC",
            "player_rushing_yards": "RUSH_YDS",
            "player_passing_yards": "PASS_YDS",
            "player_goals": "GOALS",
            "player_shots_on_goal": "SHOTS",
            "player_saves": "SAVES",
            "player_strikeouts": "K",
            "player_hits": "HITS",
            "player_home_runs": "HR",
            "player_rbis": "RBI",
            "player_total_bases": "TB",
            "player_threes_made": "3PM",
            "player_shots_on_goal": "SOT",
            "player_anytime_td": "TD",
        }
        
        stat_key = stat_key_map.get(market)
        if not stat_key:
            return None
        
        avg = rows.get(stat_key)
        if avg is None:
            return None
        
        # Simple model: P(over) = P(X > point) assuming normal distribution
        # Would need std dev from gamelog or last5
        # Placeholder: use simple threshold
        if side == "over":
            return 0.55 if avg > point else 0.45
        else:
            return 0.55 if avg < point else 0.45
    
    def _passes_filters(self, prop: Dict) -> bool:
        """Check if prop passes all filters."""
        if prop.get("edge", 0) < self.config.min_edge:
            return False
        if prop.get("model_prob", 0) < self.config.min_model_prob:
            return False
        if prop.get("model_prob", 1) > self.config.max_model_prob:
            return False
        if prop.get("book_count", 0) < self.config.min_books:
            return False
        if prop.get("vig_pct", 1) > self.config.max_vig_pct:
            return False
        return True
    
    def _calc_liquidity(self, prop: Dict) -> float:
        """Calculate liquidity score (0-1)."""
        book_count = prop.get("book_count", 0)
        vig = prop.get("vig_pct", 1.0)
        
        # Score based on book count and low vig
        book_score = min(1.0, book_count / 7.0)  # 7 books = max
        vig_score = max(0.0, 1.0 - vig * 20)  # 5% vig = 0 score
        
        return (book_score + vig_score) / 2.0


async def scan_props_for_events(
    events: List[Dict],
    config: Optional[PropScanConfig] = None,
) -> List[Dict]:
    """Main entry point to scan props for a list of events."""
    scanner = PropScanner(config=config)
    return await scanner.scan_all(events)


def american_to_implied(price: float) -> float:
    """Convert American odds to implied probability."""
    if price > 0:
        return 100 / (price + 100)
    elif price < 0:
        return abs(price) / (abs(price) + 100)
    return 0.5


def american_to_decimal(price: float) -> float:
    if price > 0:
        return 1 + price / 100
    if price == 0:
        return 2.0
    return 1 + 100 / abs(price)