"""
Plugin signal system for decoupled, testable signal computation.
Each signal is an independent class that can be added/removed without touching core logic.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Type
from abc import abstractproperty
import logging

logger = logging.getLogger(__name__)


@dataclass
class SignalResult:
    """Result of a signal computation."""
    name: str
    value: float
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Signal(ABC):
    """Abstract base class for all signals."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique signal name."""
        pass
    
    @property
    @abstractmethod
    def sports(self) -> List[str]:
        """List of sport keys this signal applies to."""
        pass
    
    @property
    def markets(self) -> List[str]:
        """List of markets this signal applies to (empty = all)."""
        return []
    
    @property
    def required_data(self) -> List[str]:
        """Keys that must be present in game/context for this signal to run."""
        return []
    
    @property
    def weight(self) -> float:
        """Default weight in category scoring (0-1)."""
        return 1.0
    
    @abstractmethod
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        """
        Compute the signal value for a game.
        
        Args:
            game: Game/event dictionary
            ctx: Context dictionary with fetched data
            db: Database connection
            
        Returns:
            SignalResult with value and metadata, or None if not applicable
        """
        pass
    
    def applies(self, game: dict) -> bool:
        """Check if this signal applies to a game."""
        sport = game.get("sport", "")
        if sport and sport not in self.sports:
            return False
        
        # Check required data
        for key in self.required_data:
            if key not in game and key not in game.get("game", {}):
                return False
        
        return True
    
    def validate(self, result: SignalResult) -> bool:
        """Validate signal result."""
        if result is None:
            return False
        if result.value is None:
            return False
        return True


class SignalRegistry:
    """Registry for managing signal plugins."""
    
    def __init__(self):
        self._signals: Dict[str, Signal] = {}
        self._by_sport: Dict[str, List[Signal]] = {}
    
    def register(self, signal: Signal) -> None:
        """Register a signal."""
        if signal.name in self._signals:
            logger.warning(f"Signal {signal.name} already registered, overwriting")
        
        self._signals[signal.name] = signal
        
        for sport in signal.sports:
            if sport not in self._by_sport:
                self._by_sport[sport] = []
            self._by_sport[sport].append(signal)
        
        logger.info(f"Registered signal: {signal.name} for sports: {signal.sports}")
    
    def unregister(self, name: str) -> bool:
        """Unregister a signal by name."""
        if name not in self._signals:
            return False
        
        signal = self._signals.pop(name)
        for sport in signal.sports:
            if sport in self._by_sport:
                self._by_sport[sport] = [s for s in self._by_sport[sport] if s.name != name]
        
        return True
    
    def get(self, name: str) -> Optional[Signal]:
        """Get signal by name."""
        return self._signals.get(name)
    
    def get_for_game(self, game: dict) -> List[Signal]:
        """Get all signals applicable to a game."""
        sport = game.get("sport", "")
        signals = self._by_sport.get(sport, [])
        return [s for s in signals if s.applies({"sport": "", **game})]
    
    def get_all(self) -> List[Signal]:
        return list(self._signals.values())
    
    def compute_all(self, game: dict, ctx: dict, db) -> Dict[str, SignalResult]:
        """Compute all applicable signals for a game."""
        results = {}
        for signal in self.get_for_game(game):
            try:
                result = signal.compute(game, ctx, db)
                if result and signal.validate(result):
                    results[signal.name] = result
                elif result is not None:
                    logger.warning(f"Signal {signal.name} validation failed")
            except Exception as e:
                logger.error(f"Signal {signal.name} computation failed: {e}")
        
        return results


# Global registry instance
SIGNAL_REGISTRY = SignalRegistry()


# --- Concrete Signal Implementations ---

class NFLWeatherSignal:
    """NFL wind/temperature impact on totals."""
    
    name = "nfl_weather"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["totals", "team_totals"]
    required_data = ["weather"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        weather = game.get("weather", {})
        if not weather:
            return None
        
        wind_mph = weather.get("wind_mph", 0)
        market = game.get("market", "").lower()
        
        if "total" not in market:
            return None
        
        # Wind >= 15mph -> under lean
        if wind_mph >= 20:
            return SignalResult(
                name=self.name,
                value=-0.06,
                metadata={"wind_mph": wind_mph, "reason": "high_wind_under"}
            )
        elif wind_mph >= 15:
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"wind_mph": wind_mph, "reason": "moderate_wind_under"}
            )
        elif wind_mph >= 10:
            return SignalResult(
                name=self.name,
                value=-0.015,
                metadata={"wind_mph": wind_mph, "reason": "light_wind_under"}
            )
        
        # Dome/indoor = wind neutralized
        if game.get("venue_indoor"):
            return SignalResult(
                name=self.name,
                value=0.01,
                metadata={"reason": "indoor_neutralizes_wind"}
            )
        
        return None


class NBARefereeFTRSignal:
    """NBA referee crew free-throw rate impact on totals."""
    
    name = "nba_referee_ftr"
    sports = ["basketball_nba", "basketball_wnba", "basketball_ncaab"]
    markets = ["totals", "team_totals"]
    required_data = ["referee_crew"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[dict]:
        crew = game.get("referee_crew")
        if not crew or not crew.get("ftr"):
            return None
        
        ftr = crew.get("ftr", 0)
        league_avg = 0.22  # league average FT rate
        
        if ftr > league_avg * 1.15:
            return {
                "name": "nba_referee_ftr",
                "value": 0.02,
                "metadata": {"ftr": ftr, "reason": "high_ftr_over"}
            )
        elif ftr < league_avg * 0.85:
            return {
                "name": "nba_referee_ftr",
                "value": -0.02,
                "metadata": {"ftr": ftr, "reason": "low_ftr_under"}
            }
        
        return None


class NHLGoalieSignal:
    """NHL confirmed goalie impact."""
    
    name = "nhl_goalie"
    sports = ["icehockey_nhl"]
    markets = ["h2h", "spreads", "totals", "team_totals"]
    required_data = ["goalie_home_team", "goalie_away_team"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[dict]:
        home_goalie = game.get("goalie_home_team", {})
        away_goalie = game.get("goalie_away_team", {})
        
        home_confirmed = home_goalie.get("goalie_confirmed", False)
        away_confirmed = away_goalie.get("goalie_confirmed", False)
        
        if not (home_confirmed or away_confirmed):
            return None
        
        value = 0.0
        metadata = {"reason": "goalie_confirmed"}
        
        # Backup goalie = fade
        if home_goalie.get("backup_spot"):
            value -= 0.04
            metadata["reason"] = "home_backup"
        if away_goalie.get("backup_spot"):
            value += 0.04
            metadata["reason"] = "away_backup"
        
        # GSAx adjustment
        home_gsax = home_goalie.get("gsax", 0)
        away_gsax = away_goalie.get("gsax", 0)
        
        if home_gsax or away_gsax:
            gsax_diff = (away_gsax - home_gsax) * 0.5  # GSAx per game impact
            value += gsax_diff * 0.1
            metadata["gsax_diff"] = gsax_diff
        
        if abs(value) > 0.005:
            return {
                "name": "nhl_goalie",
                "value": value,
                "metadata": metadata
            }
        
        return None


class NFLWeatherSignal:
    """NFL wind/temperature impact on totals."""
    
    name = "nfl_weather"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["totals", "team_totals"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[dict]:
        weather = game.get("weather", {})
        if not weather:
            return None
        
        wind_mph = weather.get("wind_mph", 0)
        market = game.get("market", "").lower()
        
        if "total" not in market:
            return None
        
        if game.get("venue_indoor"):
            return {
                "name": "nfl_weather",
                "value": 0.01,
                "metadata": {"reason": "indoor_neutralizes_wind"}
            }
        
        if wind_mph >= 20:
            return {"name": "nfl_weather", "value": -0.06, "metadata": {"wind_mph": wind_mph}}
        elif wind_mph >= 15:
            return {"name": "nfl_weather", "value": -0.03, "metadata": {"wind_mph": wind_mph}}
        elif wind_mph >= 10:
            return {"name": "nfl_weather", "value": -0.015, "metadata": {"wind_mph": wind_mph}}
        
        return None


class NBARefereeFTRSignal:
    """NBA referee crew free-throw rate impact on totals."""
    
    name = "nba_referee_ftr"
    sports = ["basketball_nba", "basketball_wnba", "basketball_ncaab"]
    markets = ["totals", "team_totals"]
    required_data = ["referee_crew"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[dict]:
        crew = game.get("referee_crew")
        if not crew or not crew.get("ftr"):
            return None
        
        ftr = crew.get("ftr", 0)
        league_avg = 0.22
        
        if ftr > league_avg * 1.15:
            return {"name": "nba_referee_ftr", "value": 0.02, "metadata": {"ftr": ftr}}
        elif ftr < league_avg * 0.85:
            return {"name": "nba_referee_ftr", "value": -0.02, "metadata": {"ftr": ftr}}
        
        return None


class NHLGoalieSignal:
    """NHL confirmed goalie impact."""
    
    name = "nhl_goalie"
    sports = ["icehockey_nhl"]
    markets = ["h2h", "spreads", "totals", "team_totals"]
    required_data = ["goalie_home_team", "goalie_away_team"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[dict]:
        home_goalie = game.get("goalie_home_team", {})
        away_goalie = game.get("goalie_away_team", {})
        
        home_confirmed = home_goalie.get("goalie_confirmed", False)
        away_confirmed = away_goalie.get("goalie_confirmed", False)
        
        if not (home_confirmed or away_confirmed):
            return None
        
        value = 0.0
        metadata = {"reason": "goalie_confirmed"}
        
        if home_goalie.get("backup_spot"):
            value -= 0.04
            metadata["reason"] = "home_backup"
        if away_goalie.get("backup_spot"):
            value += 0.04
            metadata["reason"] = "away_backup"
        
        home_gsax = home_goalie.get("gsax", 0)
        away_gsax = away_goalie.get("gsax", 0)
        
        if home_gsax or away_gsax:
            gsax_diff = (away_gsax - home_gsax) * 0.5
            value += gsax_diff * 0.1
            metadata["gsax_diff"] = gsax_diff
        
        if abs(value) > 0.005:
            return {"name": "nhl_goalie", "value": value, "metadata": metadata}
        
        return None


# Signal Registry
class SignalRegistry:
    def __init__(self):
        self._signals: Dict[str, Any] = {}
        self._by_sport: Dict[str, List] = {}
    
    def register(self, signal):
        name = getattr(signal, 'name', signal.__class__.__name__)
        self._signals[name] = signal
        for sport in getattr(signal, 'sports', []):
            if sport not in self._by_sport:
                self._by_sport[sport] = []
            self._by_sport[sport].append(signal)
    
    def get_for_game(self, game: dict) -> List:
        sport = game.get("sport", "")
        signals = self._by_sport.get(sport, [])
        return [s for s in signals if getattr(s, 'applies', lambda g: True)(game)]
    
    def compute_all(self, game: dict, ctx: dict, db) -> Dict:
        results = {}
        for signal in self.get_for_game(game):
            try:
                result = signal.compute(game, ctx, db)
                if result:
                    name = getattr(signal, 'name', signal.__class__.__name__)
                    return {name: result}
            except Exception as e:
                pass
        return {}


# Global registry
SIGNAL_REGISTRY = SignalRegistry()


# Register built-in signals
def register_builtin_signals():
    SIGNAL_REGISTRY.register(NFLWeatherSignal())
    SIGNAL_REGISTRY.register(NBARefereeFTRSignal())
    SIGNAL_REGISTRY.register(NHLGoalieSignal())
    # Add more signals here as they're implemented


# Auto-register on import
register_builtin_signals()