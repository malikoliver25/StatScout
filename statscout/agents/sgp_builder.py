"""
SGP Builder - Same Game Parlay Builder with true correlation.
High-margin product books hate.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..domain.services import calculate_kelly, calculate_edge, implied_probability, decimal_to_american
from ..notify import send_agent_alert
from .. import db as dbmod
from ..signals.registry import CrossGameCorrelationSignal


class CorrelationMethod(str, Enum):
    """Method for calculating correlations."""
    HISTORICAL = "historical"           # Historical joint outcomes
    EMPIRICAL = "empirical"             # Empirical from PBP data
    COPULA = "copula"                   # Copula-based
    PARAMETRIC = "parametric"           # Parametric (normal/lognormal)


@dataclass
class SGPLeg:
    """Single leg in an SGP."""
    pick: 'Pick'
    units: float = 1.0
    correlation_group: str = ""  # For grouping correlated legs


@dataclass
class SGP:
    """Same Game Parlay."""
    event_id: str
    sport: str
    legs: List[SGPLeg] = field(default_factory=list)
    
    # True probability (accounting for correlation)
    true_probability: float = 0.0
    
    # Naive probability (independent assumption)
    naive_probability: float = 0.0
    
    # Book odds
    book_odds: int = 0  # American odds
    book_decimal: float = 0.0
    
    # Edge
    edge: float = 0.0
    kelly_units: float = 0.0
    
    # Correlation matrix
    correlation_matrix: List[List[float]] = field(default_factory=list)
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    correlation_method: CorrelationMethod = CorrelationMethod.HISTORICAL


@dataclass
class SGPConfig:
    """Configuration for SGP Builder."""
    # Minimum requirements
    min_legs: int = 2
    max_legs: int = 6
    min_true_prob: float = 0.10  # 10% minimum true probability
    min_edge: float = 0.03       # 3% minimum edge
    min_model_prob: float = 0.55
    
    # Correlation settings
    correlation_method: CorrelationMethod = CorrelationMethod.HISTORICAL
    min_correlation: float = -0.5
    max_correlation: float = 0.9
    
    # Sizing
    kelly_fraction: float = 0.25
    max_kelly: float = 0.25
    max_units_per_sgp: float = 2.0
    
    # Filtering
    max_correlated_legs: int = 3  # Max legs from same correlation group
    require_positive_correlation: bool = False
    
    # Sourcing
    use_pbp_for_correlation: bool = True
    min_joint_samples: int = 50  # Minimum samples for joint probability
    
    # Haircut calibration per sport/regime
    haircut_calibration: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        # sport: {regime: haircut_multiplier}
        "basketball_nba": {"normal": 0.85, "high_correlation": 0.75, "low_correlation": 0.92},
        "americanfootball_nfl": {"normal": 0.88, "high_correlation": 0.80, "low_correlation": 0.95},
        "baseball_mlb": {"normal": 0.90, "high_correlation": 0.85, "low_correlation": 0.97},
        "icehockey_nhl": {"normal": 0.87, "high_correlation": 0.78, "low_correlation": 0.93},
        "basketball_ncaab": {"normal": 0.83, "high_correlation": 0.72, "low_correlation": 0.90},
        "americanfootball_ncaaf": {"normal": 0.85, "high_correlation": 0.75, "low_correlation": 0.92},
        "soccer": {"normal": 0.85, "high_correlation": 0.75, "low_correlation": 0.92},
    })
    
    # Auto-calibration
    auto_calibrate_haircuts: bool = True
    haircut_calibration_lookback_days: int = 90
    haircut_min_samples: int = 30


class SGPBuilderAgent(BaseAgent):
    """
    SGP Builder Agent - Builds correlated Same Game Parlays.
    
    Books offer terrible SGP odds because they assume independence
    or use simple correlation models. We use true joint probabilities
    from PBP data to find edges.
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.sgp_config = SGPConfig(**config.config.get("sgp_builder", {}))
        self._db = None
        self._correlation_cache: Dict[str, List[List[float]]] = {}
        self._joint_prob_cache: Dict[str, float] = {}
    
    async def _on_start(self) -> None:
        """Initialize SGP Builder."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("picks.generated", self._on_picks_generated)
            self.event_bus.subscribe("sgp.build_requested", self._on_build_requested)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "SGP Builder started - building correlated parlays",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "SGP Builder stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic SGP building for upcoming games."""
        await self._build_sgps_for_upcoming_games()
    
    async def _on_picks_generated(self, event: Event) -> None:
        """Handle picks from Scout agent."""
        picks_data = event.data.get("picks", [])
        if not picks_data:
            return
        
        # Group picks by event
        picks_by_event = defaultdict(list)
        for pick_data in picks_data:
            event_id = pick_data.get("event_id")
            if event_id:
                picks_by_event[event_id].append(pick_data)
        
        # Build SGPs for each event with multiple picks
        for event_id, picks in picks_by_event.items():
            if len(picks) >= self.sgp_config.min_legs:
                sgps = await self.build_sgps_from_picks(picks)
                for sgp in sgps:
                    await self.event_bus.publish("sgp.built", {
                        "sgp": self._sgp_to_dict(sgp),
                    })
    
    async def _on_build_requested(self, event: Event) -> None:
        """Handle SGP build request."""
        request = event.data
        picks = request.get("picks", [])
        sgps = await self.build_sgps_from_picks(picks)
        
        await self.event_bus.publish("sgp.build_completed", {
            "request_id": event.correlation_id,
            "sgps": [self._sgp_to_dict(sgp) for sgp in sgps],
        })
    
    # ============================================================
    # Core SGP Building Logic
    # ============================================================
    
    async def build_sgps_from_picks(
        self,
        picks: List['Pick'],
        max_combinations: int = 50
    ) -> List[SGP]:
        """Build all valid SGPs from a list of picks."""
        if len(picks) < self.sgp_config.min_legs:
            return []
        
        # Group picks by event
        picks_by_event = defaultdict(list)
        for pick in picks:
            picks_by_event[pick.event_id].append(pick)
        
        all_sgps = []
        
        for event_id, event_picks in picks_by_event.items():
            if len(event_picks) < self.sgp_config.min_legs:
                continue
            
            # Generate combinations
            event_sgps = await self._generate_sgp_combinations(event_picks)
            all_sgps.extend(event_sgps)
        
        # Sort by true_probability first, then edge (win% then edge)
        all_sgps.sort(key=lambda s: (s.true_probability, s.edge), reverse=True)
        
        # Also build cross-game SGPs (multi-event parlays)
        cross_game_sgps = await self._generate_cross_game_sgps(picks)
        all_sgps.extend(cross_game_sgps)
        all_sgps.sort(key=lambda s: (s.true_probability, s.edge), reverse=True)
        
        return all_sgps[:max_combinations]
    
    async def _generate_cross_game_sgps(self, picks: List['Pick']) -> List[SGP]:
        """Generate cross-game SGP combinations (multi-event parlays)."""
        if len(picks) < self.sgp_config.min_legs:
            return []
        
        # Group picks by sport and day (for consecutive games)
        # We need to know game dates - assume picks have commence_time
        from datetime import datetime
        
        # Group by sport
        by_sport = defaultdict(list)
        for pick in picks:
            by_sport[pick.sport].append(pick)
        
        all_cross_sgps = []
        
        for sport, sport_picks in by_sport.items():
            # Group by date
            by_date = defaultdict(list)
            for pick in sport_picks:
                try:
                    dt = datetime.fromisoformat(pick.metadata.get("commence_time", "").replace("Z", "+00:00"))
                    date_key = dt.date()
                    by_date[date_key].append(pick)
                except Exception:
                    # If no date, put in default
                    by_date["unknown"].append(pick)
            
            # For each date, build cross-game combinations
            for date, date_picks in by_date.items():
                if len(date_picks) < self.sgp_config.min_legs:
                    continue
                
                # Generate combinations across events
                from itertools import combinations
                for n_legs in range(self.sgp_config.min_legs, min(self.sgp_config.max_legs, len(date_picks)) + 1):
                    for combo in combinations(date_picks, n_legs):
                        # Check that picks are from different events
                        event_ids = set(p.event_id for p in combo)
                        if len(event_ids) <= 1:
                            continue  # Same event - handled by regular SGP path
                        
                        # Check correlation group limits
                        if not self._valid_combination(combo):
                            continue
                        
                        # Build cross-game SGP
                        sgp = await self._build_cross_game_sgp(list(combo))
                        if sgp and self._validate_sgp(sgp):
                            all_cross_sgps.append(sgp)
        
        return all_cross_sgps
    
    async def _build_cross_game_sgp(self, picks: List['Pick']) -> Optional[SGP]:
        """Build a single cross-game SGP from picks."""
        if not picks:
            return None
        
        # Use first pick's event_id as reference, but note this is multi-event
        event_id = "cross_game_" + "_".join(sorted(set(p.event_id for p in picks)))
        sport = picks[0].sport
        
        # Create legs
        legs = [SGPLeg(pick=p) for p in picks]
        
        # Calculate correlation matrix with cross-game correlations
        correlation_matrix = await self._calculate_correlation_matrix(picks)
        
        # Calculate true joint probability
        true_prob = await self._calculate_joint_probability(picks, correlation_matrix)
        
        # Calculate naive (independent) probability
        naive_prob = 1.0
        for pick in picks:
            naive_prob *= pick.confidence
        
        # Get book odds (would come from bookmaker API)
        # For now, estimate from individual odds
        book_decimal = await self._estimate_book_decimal_odds(picks)
        book_odds = decimal_to_american(book_decimal)
        
        # Calculate edge
        edge = true_prob * book_decimal - 1
        
        # Apply haircut calibration for SGPs (same_game = True)
        if self.sgp_config.auto_calibrate_haircuts:
            haircut = self._get_haircut_multiplier(sport, correlation_matrix)
            # Apply haircut to true probability for edge calculation
            true_prob = true_prob * haircut
            edge = true_prob * book_decimal - 1
        
        # Kelly sizing
        kelly_units = 0
        if edge > 0:
            kelly_units = calculate_kelly(
                edge,
                book_odds,
                kelly_fraction=0.25,
                max_kelly=0.25
            )
        
        sgp = SGP(
            event_id=event_id,
            sport=sport,
            legs=[SGPLeg(pick=p) for p in picks],
            true_probability=true_prob,
            naive_probability=naive_prob,
            book_odds=book_odds,
            book_decimal=book_decimal,
            edge=edge,
            kelly_units=kelly_units,
            correlation_matrix=correlation_matrix,
        )
        
        return sgp
    
    def _get_haircut_multiplier(self, sport: str, correlation_matrix: List[List[float]]) -> float:
        """Get haircut multiplier based on sport and correlation regime."""
        if not self.sgp_config.auto_calibrate_haircuts:
            return 1.0
        
        sport_cal = self.sgp_config.haircut_calibration.get(sport, {})
        if not sport_cal:
            return 1.0
        
        # Determine correlation regime
        if not correlation_matrix or len(correlation_matrix) < 2:
            regime = "normal"
        else:
            # Average off-diagonal correlation
            n = len(correlation_matrix)
            off_diag = [correlation_matrix[i][j] for i in range(n) for j in range(i+1, n)]
            avg_corr = sum(off_diag) / len(off_diag) if off_diag else 0
            
            if avg_corr > 0.4:
                regime = "high_correlation"
            elif avg_corr < 0.1:
                regime = "low_correlation"
            else:
                regime = "normal"
        
        return sport_cal.get(regime, 1.0)
    
    async def _generate_sgp_combinations(self, picks: List['Pick']) -> List[SGP]:
        """Generate all valid SGP combinations from picks."""
        from itertools import combinations
        
        sgps = []
        
        # Try combinations of different sizes
        for n_legs in range(self.sgp_config.min_legs, min(self.sgp_config.max_legs, len(picks)) + 1):
            for combo in combinations(picks, n_legs):
                # Check correlation group limits
                if not self._valid_combination(combo):
                    continue
                
                # Build SGP
                sgp = await self._build_sgp(list(combo))
                if sgp and self._validate_sgp(sgp):
                    sgps.append(sgp)
        
        return sgps
    
    def _valid_combination(self, picks: Tuple['Pick', ...]) -> bool:
        """Check if combination respects correlation group limits."""
        groups = defaultdict(int)
        for pick in picks:
            group = pick.metadata.get("correlation_group", pick.market.key)
            groups[group] += 1
            if groups[group] > self.sgp_config.max_correlated_legs:
                return False
        return True
    
    async def _build_sgp(self, picks: List['Pick']) -> Optional[SGP]:
        """Build a single SGP from picks."""
        if not picks:
            return None
        
        event_id = picks[0].event_id
        sport = picks[0].sport
        
        # Create legs
        legs = [SGPLeg(pick=pick) for pick in picks]
        
        # Calculate correlation matrix
        correlation_matrix = await self._calculate_correlation_matrix(picks)
        
        # Calculate true joint probability
        true_prob = await self._calculate_joint_probability(picks, correlation_matrix)
        
        # Calculate naive (independent) probability
        naive_prob = 1.0
        for pick in picks:
            naive_prob *= pick.confidence
        
        # Get book odds (would come from bookmaker API)
        # For now, estimate from individual odds
        book_decimal = await self._estimate_book_decimal_odds(picks)
        book_odds = decimal_to_american(book_decimal)
        
        # Calculate edge
        edge = true_prob * book_decimal - 1
        
        # Apply haircut calibration for SGPs (same_game = True)
        if self.sgp_config.auto_calibrate_haircuts:
            haircut = self._get_haircut_multiplier(picks[0].sport, correlation_matrix)
            # Apply haircut to true probability for edge calculation
            true_prob = true_prob * haircut
            edge = true_prob * book_decimal - 1
        
        # Kelly sizing
        kelly_units = 0
        if edge > 0:
            kelly_units = calculate_kelly(
                edge,
                book_odds,
                kelly_fraction=0.25,
                max_kelly=0.25
            )
        
        sgp = SGP(
            event_id=event_id,
            sport=picks[0].sport,
            legs=[SGPLeg(pick=p) for p in picks],
            true_probability=true_prob,
            naive_probability=naive_prob,
            book_odds=book_odds,
            book_decimal=book_decimal,
            edge=edge,
            kelly_units=kelly_units,
            correlation_matrix=correlation_matrix,
        )
        
        return sgp
    
    async def _calculate_correlation_matrix(self, picks: List['Pick']) -> List[List[float]]:
        """Calculate correlation matrix for picks."""
        n = len(picks)
        matrix = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        
        # Try to get from cache
        cache_key = self._get_correlation_cache_key(picks)
        if cache_key in self._correlation_cache:
            return self._correlation_cache[cache_key]
        
        # Calculate pairwise correlations
        for i in range(n):
            for j in range(i + 1, n):
                corr = await self._calculate_pairwise_correlation(picks[i], picks[j])
                matrix[i][j] = corr
                matrix[j][i] = corr
        
        # Cache
        self._correlation_cache[cache_key] = matrix
        
        return matrix
    
    def _get_correlation_cache_key(self, picks: List['Pick']) -> str:
        """Generate cache key for correlation matrix."""
        keys = sorted([f"{p.market.key}:{p.side}" for p in picks])
        return f"{picks[0].event_id}:{':'.join(keys)}"
    
    async def _calculate_pairwise_correlation(self, pick_a: 'Pick', pick_b: 'Pick') -> float:
        """Calculate correlation between two picks."""
        # Check cache
        cache_key = f"{pick_a.event_id}:{pick_a.market.key}:{pick_a.side}:{pick_b.market.key}:{pick_b.side}"
        if cache_key in self._joint_prob_cache:
            # We can derive correlation from joint probability
            pass
        
        # Use PBP data if available
        if self.sgp_config.use_pbp_for_correlation:
            corr = await self._get_pbp_correlation(pick_a, pick_b)
            if corr is not None:
                return corr
        
        # Fallback: heuristic correlations
        return self._heuristic_correlation(pick_a, pick_b)
    
    async def _get_pbp_correlation(self, pick_a: 'Pick', pick_b: 'Pick') -> Optional[float]:
        """Get correlation from PBP data."""
        # Try empirical correlation from historical data first
        empirical_corr = await self._get_empirical_correlation(pick_a, pick_b)
        if empirical_corr is not None:
            return empirical_corr
        
        # In production: query PBP database for joint outcomes
        # For now: return None to use heuristic
        return None
    
    async def _get_empirical_correlation(self, pick_a: 'Pick', pick_b: 'Pick') -> Optional[float]:
        """Compute empirical correlation from historical graded picks/props using phi coefficient."""
        try:
            from .. import db as dbmod
            db = dbmod.connect()
            
            # Map picks to prop_picks or picks table
            table = "prop_picks" if pick_a.market.key.startswith("player_") else "picks"
            
            # Get event IDs for both picks
            event_a = pick_a.event_id
            event_b = pick_b.event_id
            
            # If same event (SGP), look for historical same-game outcomes
            if event_a == event_b:
                query = f"""
                    SELECT p1.result as r1, p2.result as r2
                    FROM {table} p1
                    JOIN {table} p2 ON p1.event_id = p2.event_id
                    WHERE p1.event_id = ?
                      AND p1.market = ? AND p1.outcome = ?
                      AND p2.market = ? AND p2.outcome = ?
                      AND p1.paper = 0 AND p2.paper = 0
                      AND p1.result IN ('win', 'loss')
                      AND p2.result IN ('win', 'loss')
                """
                rows = db.execute(query, (
                    event_a, 
                    pick_a.market.key, pick_a.outcome,
                    pick_b.market.key, pick_b.outcome
                )).fetchall()
            else:
                # Cross-game correlation (less reliable, smaller sample)
                query = f"""
                    SELECT p1.result as r1, p2.result as r2
                    FROM {table} p1
                    JOIN {table} p2 ON 1=1
                    WHERE p1.event_id = ? AND p1.market = ? AND p1.outcome = ?
                      AND p2.event_id = ? AND p2.market = ? AND p2.outcome = ?
                      AND p1.paper = 0 AND p2.paper = 0
                      AND p1.result IN ('win', 'loss')
                      AND p2.result IN ('win', 'loss')
                """
                rows = db.execute(query, (
                    event_a, pick_a.market.key, pick_a.outcome,
                    event_b, pick_b.market.key, pick_b.outcome
                )).fetchall()
            
            db.close()
            
            if not rows or len(rows) < 20:
                return None
            
            # Compute phi coefficient (binary correlation for 2x2 contingency table)
            # r1=win/loss, r2=win/loss
            n = len(rows)
            n11 = sum(1 for r in rows if r["r1"] == "win" and r["r2"] == "win")
            n10 = sum(1 for r in rows if r["r1"] == "win" and r["r2"] == "loss")
            n01 = sum(1 for r in rows if r["r1"] == "loss" and r["r2"] == "win")
            n00 = sum(1 for r in rows if r["r1"] == "loss" and r["r2"] == "loss")
            
            # Phi coefficient
            numerator = n11 * n00 - n10 * n01
            denom = ((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)) ** 0.5
            
            if denom == 0:
                return None
            
            phi = numerator / denom
            
            # Clamp to [-1, 1]
            phi = max(-1.0, min(1.0, phi))
            
            return phi
            
        except Exception:
            return None
    
    def _heuristic_correlation(self, pick_a: 'Pick', pick_b: 'Pick') -> float:
        """Heuristic correlation based on market types."""
        market_a = pick_a.market.key
        market_b = pick_b.market.key
        
        # Same market, different sides = negative correlation
        if market_a == market_b:
            if pick_a.side != pick_b.side:
                return -0.8
            return 1.0
        
        # Player props correlations (simplified)
        player_markets = [
            "player_points", "player_rebounds", "player_assists",
            "player_pass_yds", "player_rush_yds", "player_receptions",
            "player_points_rebounds_assists"
        ]
        
        if market_a in player_markets and market_b in player_markets:
            # Same player?
            player_a = pick_a.metadata.get("player", "")
            player_b = pick_b.metadata.get("player", "")
            if player_a and player_a == player_b:
                # Same player, different stats - positive correlation
                return 0.3
            # Different players, same team
            team_a = pick_a.metadata.get("team", "")
            team_b = pick_b.metadata.get("team", "")
            if team_a and team_a == team_b:
                return 0.15
        
        # Game total + player props
        if "total" in market_a.lower() and market_b in player_markets:
            return 0.25
        if "total" in market_b.lower() and market_a in player_markets:
            return 0.25
        
        # Spread + moneyline
        if "spread" in market_a.lower() and "h2h" in market_b.lower():
            return 0.6
        if "h2h" in market_a.lower() and "spread" in market_b.lower():
            return 0.6
        
        # Default small positive
        return 0.05
    
    async def _simulate_joint_probability(self, picks: List['Pick'], n_sims: int = 10000) -> float:
        """Calculate joint probability using Monte Carlo simulation with player gamelog.
        
        Uses player gamelog data to simulate correlated outcomes instead of 
        assuming a fixed correlation matrix.
        """
        if len(picks) < 2:
            return picks[0].confidence if picks else 0.5
        
        try:
            import numpy as np
            from ..fetch.espn import player_gamelog
            from .. import db as dbmod
            
            # Get sport from first pick
            sport = picks[0].sport if picks else "basketball_nba"
            
            # Map sport to league key
            league_map = {
                "basketball_nba": "basketball_nba",
                "americanfootball_nfl": "americanfootball_nfl",
                "baseball_mlb": "baseball_mlb",
            }
            league_key = league_map.get(sport, sport)
            
            # Fetch player gamelog data
            gamelog_data = player_gamelog(league_key, n=20)
            
            # For each pick, extract player's historical performance distribution
            player_dists = []
            player_samples = {}  # Store actual samples for correlation
            
            for pick in picks:
                player = pick.metadata.get("player", "")
                market = pick.market.key
                line = pick.metadata.get("line", None)  # The over/under line
                
                if not player or not market:
                    # No player data, use confidence as mean with fixed variance
                    player_dists.append(("fixed", pick.confidence, 0.1))
                    continue
                
                # Normalize player name for lookup
                player_key = player.lower().strip()
                
                # Try to find player in gamelog data
                player_games = gamelog_data.get(player_key, [])
                
                # Also try with player_id if it's NFL (stored by ID)
                if not player_games and sport == "americanfootball_nfl":
                    # Try matching by ID if available
                    player_id = pick.metadata.get("player_id", "")
                    if player_id:
                        player_games = gamelog_data.get(str(player_id), [])
                
                if not player_games:
                    # No gamelog data, fall back to confidence with variance
                    variance = self._get_market_variance(market)
                    player_dists.append(("fixed", pick.confidence, variance))
                    player_samples[player_key] = None
                    continue
                
                # Extract relevant stat based on market
                stat_values = self._extract_stat_from_gamelog(player_games, market)
                
                if not stat_values or len(stat_values) < 3:
                    # Not enough data, use confidence
                    variance = self._get_market_variance(market)
                    player_dists.append(("fixed", pick.confidence, variance))
                    player_samples[player_key] = None
                    continue
                
                # Compute empirical distribution from gamelog
                stat_array = np.array(stat_values)
                mean_val = float(np.mean(stat_array))
                std_val = float(np.std(stat_array))
                
                # If line is available, convert to probability
                if line is not None:
                    # Probability of going over the line
                    if std_val > 0:
                        from scipy import stats
                        prob = 1 - stats.norm.cdf(line, loc=mean_val, scale=std_val)
                        prob = np.clip(prob, 0.01, 0.99)
                    else:
                        prob = 1.0 if mean_val > line else 0.0
                    
                    # Store samples for correlated simulation
                    player_samples[player_key] = stat_array
                    player_dists.append(("empirical", prob, (mean_val, std_val), stat_array))
                else:
                    # No line, use confidence
                    variance = self._get_market_variance(market)
                    player_dists.append(("fixed", pick.confidence, variance))
                    player_samples[player_key] = None
            
            # Monte Carlo simulation using empirical distributions
            n_sims = min(n_sims, 5000)  # Cap for performance
            joint_success = 0
            
            for _ in range(n_sims):
                all_success = True
                for dist_type, *params in player_dists:
                    if dist_type == "fixed":
                        mean_val, var = params
                        prob = mean_val
                        # Bernoulli trial
                        if np.random.random() > prob:
                            all_success = False
                            break
                    elif dist_type == "empirical":
                        prob, (mean_val, std_val), samples = params
                        # Use empirical samples with replacement
                        if samples is not None and len(samples) > 0:
                            # For over/under, check if sampled value exceeds line
                            line = pick.metadata.get("line")
                            if line is not None:
                                sampled = np.random.choice(samples)
                                if sampled <= line:  # Under
                                    all_success = False
                                    break
                            else:
                                # No line, use probability
                                if np.random.random() > prob:
                                    all_success = False
                                    break
                        else:
                            # Fallback to probability
                            if np.random.random() > prob:
                                all_success = False
                                break
                
                if all_success:
                    joint_success += 1
            
            return joint_success / n_sims
        except Exception as e:
            # Log and fallback to correlation matrix method
            self.logger.warning(f"Monte Carlo simulation failed: {e}, falling back to correlation matrix")
            return None
    
    def _extract_stat_from_gamelog(self, games: List[Dict], market: str) -> List[float]:
        """Extract relevant stat values from gamelog based on market type."""
        market_lower = market.lower()
        
        # NBA stats
        if "points" in market_lower or "pts" in market_lower:
            return [g.get('pts', g.get('points', 0)) for g in games if g.get('pts', g.get('points')) is not None]
        elif "rebound" in market_lower or "reb" in market_lower:
            return [g.get('reb', g.get('rebounds', 0)) for g in games if g.get('reb', g.get('rebounds')) is not None]
        elif "assist" in market_lower or "ast" in market_lower:
            return [g.get('ast', g.get('assists', 0)) for g in games if g.get('ast', g.get('assists')) is not None]
        elif "three" in market_lower or "fg3" in market_lower:
            return [g.get('fg3m', g.get('three_pointers_made', 0)) for g in games if g.get('fg3m') is not None]
        elif "steal" in market_lower or "stl" in market_lower:
            return [g.get('stl', g.get('steals', 0)) for g in games if g.get('stl') is not None]
        elif "block" in market_lower or "blk" in market_lower:
            return [g.get('blk', g.get('blocks', 0)) for g in games if g.get('blk') is not None]
        elif "turnover" in market_lower or "tov" in market_lower:
            return [g.get('tov', g.get('turnovers', 0)) for g in games if g.get('tov') is not None]
        elif "minute" in market_lower or "min" in market_lower:
            return [g.get('min', g.get('minutes', 0)) for g in games if g.get('min') is not None]
        
        # NFL stats
        elif "pass" in market_lower and "yd" in market_lower:
            return [g.get('passing_yards', 0) for g in games if g.get('passing_yards') is not None]
        elif "rush" in market_lower and "yd" in market_lower:
            return [g.get('rushing_yards', 0) for g in games if g.get('rushing_yards') is not None]
        elif "receiv" in market_lower and "yd" in market_lower:
            return [g.get('receiving_yards', 0) for g in games if g.get('receiving_yards') is not None]
        elif "reception" in market_lower or "rec" == market_lower:
            return [g.get('receptions', 0) for g in games if g.get('receptions') is not None]
        elif "pass" in market_lower and "td" in market_lower:
            return [g.get('passing_tds', 0) for g in games if g.get('passing_tds') is not None]
        elif "rush" in market_lower and "td" in market_lower:
            return [g.get('rushing_tds', 0) for g in games if g.get('rushing_tds') is not None]
        elif "receiv" in market_lower and "td" in market_lower:
            return [g.get('receiving_tds', 0) for g in games if g.get('receiving_tds') is not None]
        elif "target" in market_lower:
            return [g.get('targets', 0) for g in games if g.get('targets') is not None]
        elif "carry" in market_lower:
            return [g.get('carries', 0) for g in games if g.get('carries') is not None]
        elif "td" in market_lower:
            return [g.get('tds', 0) for g in games if g.get('tds') is not None]
        
        # MLB stats (would need baseball savant integration)
        elif "hit" in market_lower:
            return [g.get('hits', 0) for g in games if g.get('hits') is not None]
        elif "hr" in market_lower or "home_run" in market_lower:
            return [g.get('home_runs', 0) for g in games if g.get('home_runs') is not None]
        elif "rbi" in market_lower:
            return [g.get('rbi', 0) for g in games if g.get('rbi') is not None]
        elif "strikeout" in market_lower or "k" == market_lower:
            return [g.get('strikeouts', 0) for g in games if g.get('strikeouts') is not None]
        
        # Default: try to find any numeric field
        if games and isinstance(games[0], dict):
            for key, val in games[0].items():
                if isinstance(val, (int, float)):
                    return [g.get(key, 0) for g in games if g.get(key) is not None]
        
        return []
    
    def _get_market_variance(self, market: str) -> float:
        """Get appropriate variance for a market type."""
        variances = {
            "player_points": 0.04,
            "player_rebounds": 0.03,
            "player_assists": 0.03,
            "player_pass_yds": 0.04,
            "player_rush_yds": 0.05,
            "player_pass_tds": 0.06,
            "player_rush_tds": 0.08,
            "player_receptions": 0.04,
        }
        # Try exact match first
        for key, var in variances.items():
            if key in market.lower():
                return var
        return 0.04  # Default
    
    async def _calculate_cross_game_correlation(self, picks: List['Pick']) -> float:
        """Calculate cross-game correlation for multi-game parlays."""
        if len(picks) < 2:
            return 0.0
        
        # Check if picks are from different events
        event_ids = set(p.event_id for p in picks)
        if len(event_ids) <= 1:
            return 0.0  # Same game - handled by PropCorrelationSignal
        
        # Use CrossGameCorrelationSignal for cross-game correlations
        try:
            sport = picks[0].sport
            total_corr = 0.0
            pairs = 0
            
            for i in range(len(picks)):
                for j in range(i + 1, len(picks)):
                    pick_a = picks[i]
                    pick_b = picks[j]
                    
                    same_player = (pick_a.metadata.get("player", "") and 
                                   pick_a.metadata.get("player") == pick_b.metadata.get("player"))
                    same_team = (pick_a.metadata.get("team", "") and 
                                 pick_a.metadata.get("team") == pick_b.metadata.get("team"))
                    
                    # For cross-game, check if consecutive games
                    # This would need game scheduling data to determine
                    consecutive = False  # Would need schedule data
                    
                    corr = CrossGameCorrelationSignal.get_cross_game_correlation(
                        sport, pick_a.market.key, pick_b.market.key,
                        same_player=same_player,
                        same_team=same_team,
                        consecutive_games=consecutive
                    )
                    total_corr += corr
                    pairs += 1
            
            return total_corr / max(pairs, 1)
        except Exception:
            return 0.0
    
    async def _calculate_joint_probability(
        self,
        picks: List['Pick'],
        correlation_matrix: List[List[float]]
    ) -> float:
        """Calculate true joint probability using Monte Carlo simulation with player gamelog,
        falling back to multivariate normal copula with cross-game correlations."""
        n = len(picks)
        if n == 1:
            return picks[0].confidence
        
        # Try Monte Carlo simulation first (more accurate for player props)
        sim_prob = await self._simulate_joint_probability(picks)
        if sim_prob is not None:
            return sim_prob
        
        # Fallback to correlation matrix method
        # Calculate cross-game correlation
        cross_game_corr = await self._calculate_cross_game_correlation(picks)
        
        # Use Gaussian copula approximation
        # Convert marginal probabilities to normal quantiles
        from scipy import stats
        import numpy as np
        
        probs = [p.confidence for p in picks]
        
        # Clip to avoid inf
        probs = [max(0.001, min(0.999, p)) for p in probs]
        z_scores = [stats.norm.ppf(p) for p in probs]
        
        # Enhance correlation matrix with cross-game correlations
        if cross_game_corr > 0:
            # Add cross-game correlation to off-diagonal elements
            for i in range(n):
                for j in range(i + 1, n):
                    # Only add if picks are from different events
                    if picks[i].event_id != picks[j].event_id:
                        correlation_matrix[i][j] = min(0.99, correlation_matrix[i][j] + cross_game_corr)
                        correlation_matrix[j][i] = correlation_matrix[i][j]
        
        # Apply correlation matrix
        corr_matrix = np.array(correlation_matrix)
        z_vec = np.array(z_scores)
        
        # For multivariate normal, P(all events) = MVN CDF
        # Approximation: use pairwise correlations
        if n == 2:
            # Exact bivariate normal CDF
            rho = correlation_matrix[0][1]
            z1, z2 = z_scores
            # Approximation using Drezner-Wesolowsky
            from scipy.stats import multivariate_normal
            mean = [0, 0]
            cov = [[1, rho], [rho, 1]]
            # Use MVN CDF approximation
            prob = self._bivariate_normal_cdf(z1, z2, rho)
            return prob
        else:
            # For n > 2, use Monte Carlo or approximation
            # Simple approximation: adjust naive by average correlation
            naive = 1.0
            for p in probs:
                naive *= p
            
            # Adjustment factor based on average correlation (including cross-game)
            off_diag = [correlation_matrix[i][j] for i in range(n) for j in range(i+1, n)]
            avg_corr = np.mean(off_diag) if off_diag else 0
            
            # Positive correlation increases joint probability for same-direction bets
            adjustment = 1 + avg_corr * 0.5
            return min(1.0, naive * adjustment)
    
    def _bivariate_normal_cdf(self, z1: float, z2: float, rho: float) -> float:
        """Approximate bivariate normal CDF."""
        # Drezner-Wesolowsky approximation
        if rho == 0:
            return stats.norm.cdf(z1) * stats.norm.cdf(z2)
        
        # Clamp rho
        rho = max(-0.99, min(0.99, rho))
        
        # Use scipy's multivariate_normal if available
        try:
            from scipy.stats import multivariate_normal
            mean = [0, 0]
            cov = [[1, rho], [rho, 1]]
            mvn = multivariate_normal(mean=mean, cov=cov)
            return mvn.cdf([z1, z2])
        except Exception:
            # Fallback approximation
            # Use Plackett formula
            if rho > 0:
                return min(stats.norm.cdf(z1), stats.norm.cdf(z2))
            else:
                return max(0, stats.norm.cdf(z1) + stats.norm.cdf(z2) - 1)
    
    async def _estimate_book_decimal_odds(self, picks: List['Pick']) -> float:
        """Estimate book decimal odds for SGP."""
        # Books typically multiply individual decimal odds and add hold
        decimal_odds = 1.0
        for pick in picks:
            if pick.price > 0:
                dec = 1 + pick.price / 100
            else:
                dec = 1 + 100 / abs(pick.price)
            decimal_odds *= dec
        
        # Add typical SGP hold (5-10%)
        return decimal_odds * 1.07
    
    def _validate_sgp(self, sgp: SGP) -> bool:
        """Validate SGP meets minimum criteria."""
        if sgp.true_probability < self.sgp_config.min_true_prob:
            return False
        if sgp.edge < self.sgp_config.min_edge:
            return False
        if len(sgp.legs) < self.sgp_config.min_legs:
            return False
        if len(sgp.legs) > self.sgp_config.max_legs:
            return False
        
        # Check correlation bounds
        for i in range(len(sgp.correlation_matrix)):
            for j in range(i + 1, len(sgp.correlation_matrix)):
                corr = sgp.correlation_matrix[i][j]
                if corr < self.sgp_config.min_correlation or corr > self.sgp_config.max_correlation:
                    return False
        
        return True
    
    async def _build_sgps_for_upcoming_games(self) -> None:
        """Build SGPs for upcoming games (called periodically)."""
        # In production: fetch upcoming games, get picks, build SGPs
        pass
    
    def _sgp_to_dict(self, sgp: SGP) -> Dict:
        return {
            "event_id": sgp.event_id,
            "sport": sgp.sport,
            "legs": [
                {
                    "pick": self._pick_to_dict(leg.pick),
                    "units": leg.units,
                    "correlation_group": leg.correlation_group,
                }
                for leg in sgp.legs
            ],
            "true_probability": sgp.true_probability,
            "naive_probability": sgp.naive_probability,
            "book_odds": sgp.book_odds,
            "book_decimal": sgp.book_decimal,
            "edge": sgp.edge,
            "kelly_units": sgp.kelly_units,
            "correlation_matrix": sgp.correlation_matrix,
            "correlation_method": sgp.correlation_method.value,
        }
    
    def _pick_to_dict(self, pick: 'Pick') -> Dict:
        return {
            "event_id": pick.event_id,
            "sport": pick.sport,
            "market": {
                "key": pick.market.key,
                "type": pick.market.type.value,
                "sport": pick.market.sport,
                "line": pick.market.line,
            },
            "side": pick.side,
            "line": pick.line,
            "price": pick.price,
            "book": pick.book,
            "edge": pick.edge,
            "confidence": pick.confidence,
            "kelly_units": pick.kelly_units,
            "bet_type": pick.bet_type.value,
            "metadata": pick.metadata,
        }
    
    def get_recent_sgps(self) -> List[Dict]:
        """Get recently built SGPs."""
        # In production: query from database
        return []


async def create_sgp_builder(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    sgp_config: Dict = None
) -> SGPBuilderAgent:
    """Create and start SGP Builder agent."""
    if config is None:
        config = AgentConfig(
            name="SGPBuilder",
            interval_seconds=300,
            config={"sgp_builder": sgp_config or {}}
        )
    
    agent = SGPBuilderAgent(config, event_bus)
    await agent.start()
    return agent