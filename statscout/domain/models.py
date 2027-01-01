"""
Domain models - Pure data structures for StatScout business logic.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal
from datetime import datetime
from enum import Enum


class BetType(str, Enum):
    """Types of bets."""
    SPREAD = "spread"
    TOTAL = "total"
    MONEYLINE = "moneyline"
    PLAYER_PROP = "player_prop"
    PARLAY = "parlay"


class MarketType(str, Enum):
    """Market types."""
    H2H = "h2h"
    SPREADS = "spreads"
    TOTALS = "totals"
    PLAYER_POINTS = "player_points"
    PLAYER_REBOUNDS = "player_rebounds"
    PLAYER_ASSISTS = "player_assists"
    PLAYER_PASS_YDS = "player_pass_yds"
    PLAYER_RUSH_YDS = "player_rush_yds"
    PLAYER_RECEPTIONS = "player_receptions"


@dataclass
class Team:
    """Team domain model."""
    abbr: str
    name: str
    sport: str
    division: Optional[str] = None
    conference: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


@dataclass
class Game:
    """Game domain model."""
    id: str
    sport: str
    home_team: Team
    away_team: Team
    game_date: datetime
    is_live: bool = False
    status: str = "scheduled"
    scores: Dict[str, int] = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)


@dataclass
class Market:
    """Market domain model."""
    key: str
    type: MarketType
    sport: str
    line: Optional[float] = None
    outcomes: List[Dict] = field(default_factory=list)
    bookmaker: str = ""
    last_update: Optional[datetime] = None


@dataclass
class Pick:
    """Pick domain model - a betting recommendation."""
    event_id: str
    sport: str
    market: Market
    side: str
    line: float
    price: int
    book: str
    edge: float
    confidence: float
    kelly_units: float
    bet_type: BetType
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "event_id": self.event_id,
            "sport": self.sport,
            "market": self.market.key,
            "side": self.side,
            "line": self.line,
            "price": self.price,
            "book": self.book,
            "edge": self.edge,
            "confidence": self.confidence,
            "kelly_units": self.kelly_units,
            "bet_type": self.bet_type.value,
            "metadata": self.metadata,
        }


@dataclass
class GateConfig:
    """Gate configuration for a market."""
    market: str
    min_edge: float = 0.03
    max_edge: float = 0.15
    min_model_prob: float = 0.55
    max_cv: float = 0.45
    min_price: int = -140
    max_price: int = 300
    max_raw_edge: float = 0.15


@dataclass
class ResearchFinding:
    """Finding from research agent."""
    finding_type: str
    description: str
    confidence: float
    data: Dict = field(default_factory=dict)
    sport: str = ""
    market: str = ""


@dataclass
class GateAdjustment:
    """Adjustment to gate parameters."""
    adjustment_type: str  # min_edge, max_edge, min_model_prob, max_cv
    market: str
    delta: float
    priority: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    finding: Optional[ResearchFinding] = None