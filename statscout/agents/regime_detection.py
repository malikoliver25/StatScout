"""
Clustering/Regime Detection Agent - Market regime changes (playoffs vs regular).
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..notify import send_agent_alert
from .. import db as dbmod


class RegimeType(str, Enum):
    """Types of market regimes."""
    REGULAR_SEASON = "regular_season"
    PLAYOFFS = "playoffs"
    PRESEASON = "preseason"
    TOURNAMENT = "tournament"  # March Madness, etc.
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    HIGH_SCORING = "high_scoring"
    LOW_SCORING = "low_scoring"
    INJURY_CRISIS = "injury_crisis"
    WEATHER_IMPACTED = "weather_impacted"


@dataclass
class MarketRegime:
    """Detected market regime."""
    regime_type: RegimeType
    sport: str
    confidence: float  # 0-1
    start_date: date
    end_date: Optional[date] = None
    characteristics: Dict[str, Any] = field(default_factory=dict)
    affected_markets: List[str] = field(default_factory=list)
    parameter_adjustments: Dict[str, float] = field(default_factory=dict)  # Param -> multiplier


@dataclass
class RegimeDetectionConfig:
    """Configuration for Regime Detection."""
    # Lookback windows
    short_lookback_days: int = 14
    medium_lookback_days: int = 30
    long_lookback_days: int = 90
    
    # Detection thresholds
    volatility_threshold: float = 1.5  # x normal volatility
    scoring_threshold: float = 1.3  # x normal scoring
    injury_rate_threshold: float = 0.15  # 15% key players injured
    
    # Minimum samples
    min_games_for_regime: int = 10
    min_confidence: float = 0.7
    
    # Regime-specific parameter adjustments
    regime_adjustments: Dict[RegimeType, Dict[str, float]] = field(default_factory=lambda: {
        RegimeType.PLAYOFFS: {
            "min_edge": 0.8,        # Reduce edge requirement (sharper lines)
            "min_model_prob": 1.05, # Increase model prob requirement
            "max_edge": 1.2,
            "kelly_fraction": 0.8,  # More conservative
        },
        RegimeType.HIGH_VOLATILITY: {
            "min_edge": 1.3,        # Higher edge needed
            "max_cv": 0.8,          # Allow higher CV
            "kelly_fraction": 0.7,
        },
        RegimeType.LOW_VOLATILITY: {
            "min_edge": 0.8,
            "max_cv": 1.2,
            "kelly_fraction": 1.1,
        },
        RegimeType.HIGH_SCORING: {
            "totals_min_edge": 1.2,
            "totals_max_edge": 0.8,
        },
        RegimeType.LOW_SCORING: {
            "totals_min_edge": 0.8,
            "totals_max_edge": 1.2,
        },
        RegimeType.INJURY_CRISIS: {
            "min_model_prob": 1.1,
            "kelly_fraction": 0.7,
        },
        RegimeType.WEATHER_IMPACTED: {
            "totals_min_edge": 1.3,
            "kelly_fraction": 0.8,
        },
    })


class RegimeDetectionAgent(BaseAgent):
    """
    Clustering/Regime Detection Agent - Detects market regime changes.
    
    Detects:
    - Regular season vs playoffs
    - High/low volatility periods
    - High/low scoring environments
    - Injury crises
    - Weather-impacted periods
    - Tournament modes (March Madness, etc.)
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.rd_config = RegimeDetectionConfig(**config.config.get("regime_detection", {}))
        self._db = None
        self.current_regimes: Dict[str, MarketRegime] = {}  # sport -> regime
        self.regime_history: List[MarketRegime] = []
    
    async def _on_start(self) -> None:
        """Initialize regime detection."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("regime.query", self._on_regime_query)
            self.event_bus.subscribe("picks.generated", self._on_picks_for_regime_check)
        
        # Initial detection
        await self._detect_all_regimes()
        
        send_agent_alert(
            self.config.name, "started",
            "Regime Detection started - monitoring market regimes",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "Regime Detection stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic regime re-detection."""
        await self._detect_all_regimes()
    
    async def _on_regime_query(self, event: Event) -> None:
        """Handle regime query."""
        sport = event.data.get("sport")
        regime = self.current_regimes.get(sport)
        
        await self.event_bus.publish("regime.response", {
            "request_id": event.correlation_id,
            "sport": sport,
            "regime": self._regime_to_dict(regime) if regime else None,
        })
    
    async def _on_picks_for_regime_check(self, event: Event) -> None:
        """Check if current regime affects new picks."""
        picks_data = event.data.get("picks", [])
        if not picks_data:
            return
        
        # Group by sport
        picks_by_sport = defaultdict(list)
        for pick_data in picks_data:
            sport = pick_data.get("sport")
            if sport:
                picks_by_sport[sport].append(pick_data)
        
        for sport, sport_picks in picks_by_sport.items():
            regime = self.current_regimes.get(sport)
            if regime:
                # Apply regime adjustments
                for pick_data in sport_picks:
                    adjustments = regime.parameter_adjustments
                    for param, multiplier in adjustments.items():
                        if param in pick_data:
                            pick_data[param] *= multiplier
                
                await self.event_bus.publish("regime.adjusted_picks", {
                    "sport": sport,
                    "picks": sport_picks,
                    "regime": self._regime_to_dict(regime),
                })
    
    # ============================================================
    # Core Regime Detection Logic
    # ============================================================
    
    async def _detect_all_regimes(self) -> None:
        """Detect regimes for all configured sports."""
        sports = [
            "americanfootball_nfl", "americanfootball_ncaaf",
            "basketball_nba", "basketball_ncaab", "basketball_wnba",
            "icehockey_nhl", "baseball_mlb",
            "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
            "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
            "mma_mixed_martial_arts", "boxing_boxing"
        ]
        
        for sport in sports:
            regime = await self._detect_sport_regime(sport)
            if regime:
                old_regime = self.current_regimes.get(sport)
                if old_regime and old_regime.regime_type != regime.regime_type:
                    # Regime change!
                    send_agent_alert(
                        self.config.name, "alert",
                        f"REGIME CHANGE: {sport} - {old_regime.regime_type.value} → {regime.regime_type.value}",
                        priority=3,
                        details=self._regime_to_dict(regime)
                    )
                self.current_regimes[sport] = regime
    
    async def _detect_sport_regime(self, sport: str) -> Optional['MarketRegime']:
        """Detect current regime for a sport."""
        # Load recent games
        games = await self._load_recent_games(sport, self.rd_config.long_lookback_days)
        
        if len(games) < self.rd_config.min_games_for_regime:
            return None
        
        # Calculate metrics
        metrics = self._calculate_metrics(games)
        
        # Detect regimes
        detected_regimes = []
        
        # Check each regime type
        if self._is_playoffs(sport, games):
            detected_regimes.append((RegimeType.PLAYOFFS, 0.95))
        
        if self._is_high_volatility(metrics):
            detected_regimes.append((RegimeType.HIGH_VOLATILITY, metrics.get("volatility_ratio", 1.0)))
        
        if self._is_low_volatility(metrics):
            detected_regimes.append((RegimeType.LOW_VOLATILITY, 1.0 / metrics.get("volatility_ratio", 1.0)))
        
        if self._is_high_scoring(metrics):
            detected_regimes.append((RegimeType.HIGH_SCORING, metrics.get("scoring_ratio", 1.0)))
        
        if self._is_low_scoring(metrics):
            detected_regimes.append((RegimeType.LOW_SCORING, 1.0 / metrics.get("scoring_ratio", 1.0)))
        
        if self._is_injury_crisis(sport):
            detected_regimes.append((RegimeType.INJURY_CRISIS, 0.8))
        
        if self._is_weather_impacted(metrics):
            detected_regimes.append((RegimeType.WEATHER_IMPACTED, 0.8))
        
        # Pick highest confidence regime
        if not detected_regimes:
            return MarketRegime(
                regime_type=RegimeType.REGULAR_SEASON,
                sport=sport,
                confidence=0.5,
                start_date=date.today(),
                characteristics=metrics,
            )
        
        # Sort by confidence
        detected_regimes.sort(key=lambda x: x[1], reverse=True)
        primary_regime, confidence = detected_regimes[0]
        
        return MarketRegime(
            regime_type=primary_regime,
            sport=sport,
            confidence=min(confidence, 1.0),
            start_date=date.today(),
            characteristics=metrics,
            affected_markets=self._get_affected_markets(primary_regime),
            parameter_adjustments=self.rd_config.regime_adjustments.get(primary_regime, {}),
        )
    
    def _calculate_metrics(self, games: List[Dict]) -> Dict[str, float]:
        """Calculate market metrics from games."""
        if not games:
            return {}
        
        spreads = []
        totals = []
        scores = []
        
        for game in games:
            if "spread" in game:
                spreads.append(abs(game["spread"]))
            if "total" in game:
                totals.append(game["total"])
            if "home_score" in game and "away_score" in game:
                scores.append(game["home_score"] + game["away_score"])
        
        metrics = {}
        
        if spreads:
            metrics["avg_spread"] = sum(spreads) / len(spreads)
            metrics["spread_volatility"] = self._calc_volatility(spreads)
        
        if totals:
            metrics["avg_total"] = sum(totals) / len(totals)
            metrics["total_volatility"] = self._calc_volatility(totals)
        
        if scores:
            metrics["avg_scoring"] = sum(scores) / len(scores)
            metrics["scoring_volatility"] = self._calc_volatility(scores)
        
        # Volatility ratio (current vs long-term)
        # Would need historical baseline - simplified for now
        metrics["volatility_ratio"] = 1.0
        metrics["scoring_ratio"] = 1.0
        
        return metrics
    
    def _calc_volatility(self, values: List[float]) -> float:
        """Calculate coefficient of variation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        if mean == 0:
            return 0.0
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return (variance ** 0.5) / mean
    
    def _is_playoffs(self, sport: str, games: List[Dict]) -> bool:
        """Check if sport is in playoffs."""
        # Check for playoff keywords in game data
        for game in games:
            event_type = game.get("event_type", "").lower()
            if any(kw in event_type for kw in ["playoff", "championship", "finals", "tournament"]):
                return True
        
        # Seasonal check
        now = date.today()
        if sport == "americanfootball_nfl":
            return now.month >= 1  # Jan = playoffs
        elif sport in ["basketball_nba", "basketball_ncaab"]:
            return now.month >= 4  # Apr = playoffs
        elif sport == "icehockey_nhl":
            return now.month >= 4
        elif sport == "baseball_mlb":
            return now.month >= 10
        
        return False
    
    def _is_high_volatility(self, metrics: Dict) -> bool:
        return metrics.get("volatility_ratio", 1.0) >= self.rd_config.volatility_threshold
    
    def _is_low_volatility(self, metrics: Dict) -> bool:
        return metrics.get("volatility_ratio", 1.0) <= 1.0 / self.rd_config.volatility_threshold
    
    def _is_high_scoring(self, metrics: Dict) -> bool:
        return metrics.get("scoring_ratio", 1.0) >= self.rd_config.scoring_threshold
    
    def _is_low_scoring(self, metrics: Dict) -> bool:
        return metrics.get("scoring_ratio", 1.0) <= 1.0 / self.rd_config.scoring_threshold
    
    def _is_injury_crisis(self, sport: str) -> bool:
        # Would check injury database
        return False
    
    def _is_weather_impacted(self, metrics: Dict) -> bool:
        # Would check weather data
        return False
    
    def _get_affected_markets(self, regime: RegimeType) -> List[str]:
        """Get markets affected by regime."""
        affected = {
            RegimeType.PLAYOFFS: ["h2h", "spreads", "totals", "player_props"],
            RegimeType.HIGH_VOLATILITY: ["spreads", "totals", "player_props"],
            RegimeType.LOW_VOLATILITY: ["spreads", "totals"],
            RegimeType.HIGH_SCORING: ["totals", "player_points", "player_assists"],
            RegimeType.LOW_SCORING: ["totals", "unders"],
            RegimeType.INJURY_CRISIS: ["player_props", "spreads"],
            RegimeType.WEATHER_IMPACTED: ["totals", "player_pass_yds", "player_rush_yds"],
        }
        return affected.get(regime, [])
    
    async def _load_recent_games(self, sport: str, days: int) -> List[Dict]:
        """Load recent games from database."""
        try:
            cutoff = (date.today() - timedelta(days=days)).isoformat()
            cursor = self._db.execute("""
                SELECT * FROM graded_picks 
                WHERE sport = ? AND game_date >= ?
                ORDER BY game_date DESC
            """, (sport, cutoff))
            
            games = []
            for row in cursor.fetchall():
                games.append({
                    "spread": row.get("line"),
                    "total": row.get("market") == "totals" and row.get("line"),
                    "home_score": row.get("home_score"),
                    "away_score": row.get("away_score"),
                    "event_type": row.get("event_type", ""),
                })
            return games
        except Exception:
            return []
    
    def _regime_to_dict(self, regime: Optional['MarketRegime']) -> Optional[Dict]:
        if not regime:
            return None
        return {
            "regime_type": regime.regime_type.value,
            "sport": regime.sport,
            "confidence": regime.confidence,
            "start_date": regime.start_date.isoformat() if regime.start_date else None,
            "end_date": regime.end_date.isoformat() if regime.end_date else None,
            "characteristics": regime.characteristics,
            "affected_markets": regime.affected_markets,
            "parameter_adjustments": regime.parameter_adjustments,
        }
    
    def get_current_regime(self, sport: str) -> Optional[MarketRegime]:
        """Get current regime for a sport."""
        return self.current_regimes.get(sport)
    
    def get_all_regimes(self) -> Dict[str, Dict]:
        """Get all current regimes."""
        return {sport: self._regime_to_dict(regime) for sport, regime in self.current_regimes.items()}


async def create_regime_detection(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    rd_config: Dict = None
) -> 'RegimeDetectionAgent':
    """Create and start Regime Detection agent."""
    if config is None:
        config = AgentConfig(
            name="RegimeDetection",
            interval_seconds=3600,  # Hourly
            config={"regime_detection": rd_config or {}}
        )
    
    agent = RegimeDetectionAgent(config, event_bus)
    await agent.start()
    return agent