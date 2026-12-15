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

class NFLWeatherSignal(Signal):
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


class NBARefereeFTRSignal(Signal):
    """NBA referee crew free-throw rate impact on totals."""
    
    name = "nba_referee_ftr"
    sports = ["basketball_nba", "basketball_wnba", "basketball_ncaab"]
    markets = ["totals", "team_totals"]
    required_data = ["referee_crew"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        crew = game.get("referee_crew")
        if not crew or not crew.get("ftr"):
            return None
        
        ftr = crew.get("ftr", 0)
        league_avg = 0.22  # league average FT rate
        
        if ftr > league_avg * 1.15:
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"ftr": ftr, "reason": "high_ftr_over"}
            )
        elif ftr < league_avg * 0.85:
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"ftr": ftr, "reason": "low_ftr_under"}
            )
        
        return None


class NHLGoalieSignal(Signal):
    """NHL confirmed goalie impact."""
    
    name = "nhl_goalie"
    sports = ["icehockey_nhl"]
    markets = ["h2h", "spreads", "totals", "team_totals"]
    required_data = ["goalie_home_team", "goalie_away_team"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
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
            return SignalResult(
                name=self.name,
                value=value,
                metadata=metadata
            )
        
        return None


# =============================================================================
# NEW MICRO-TAG SIGNALS (registered via whitelist-verified side_game keys)
# =============================================================================

class TravelAsymmetrySignal(Signal):
    """Travel distance asymmetry: long road trip vs rested opponent."""
    
    name = "travel_asymmetry"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["travel_miles", "opp_travel_miles"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        tm = game.get("travel_miles")
        otm = game.get("opp_travel_miles")
        if tm is None or otm is None:
            return None
        
        # Long road trip (>2000mi) vs opponent short trip (<500mi)
        if tm > 2000 and otm < 500:
            return SignalResult(
                name=self.name,
                value=-0.04,  # fade the road team
                metadata={"travel_miles": tm, "opp_travel_miles": otm, "reason": "long_road_trip_fade"}
            )
        # Opponent long trip
        elif otm > 2000 and tm < 500:
            return SignalResult(
                name=self.name,
                value=0.04,  # fade the home team (rare)
                metadata={"travel_miles": tm, "opp_travel_miles": otm, "reason": "opp_long_road_trip_fade"}
            )
        return None


class TimezoneShiftSignal(Signal):
    """3+ hour timezone shift impact."""
    
    name = "timezone_shift"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["tz_shift"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        tz = game.get("tz_shift", 0)
        if tz >= 3:
            return SignalResult(
                name=self.name,
                value=-0.03,  # fade the team with shift
                metadata={"tz_shift": tz, "reason": "3hr_timezone_shift"}
            )
        return None


class RestAdvantageSignal(Signal):
    """Rest days differential (>=2 days advantage)."""
    
    name = "rest_advantage"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["rest_days", "opp_rest_days"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rd = game.get("rest_days", 1)
        ord_ = game.get("opp_rest_days", 1)
        diff = rd - ord_
        if diff >= 2:
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"rest_days": rd, "opp_rest_days": ord_, "reason": "rest_advantage"}
            )
        elif diff <= -2:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"rest_days": rd, "opp_rest_days": ord_, "reason": "rest_disadvantage"}
            )
        return None


class ScheduleDensitySignal(Signal):
    """3in4/4in5/5in7 schedule congestion."""
    
    name = "schedule_density"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["density", "opp_density"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        d = game.get("density", "")
        od = game.get("opp_density", "")
        dense = d in ("3in4", "4in5", "5in7")
        opp_dense = od in ("3in4", "4in5", "5in7")
        
        if dense and not opp_dense:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"density": d, "opp_density": od, "reason": "schedule_congestion_fade"}
            )
        elif opp_dense and not dense:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"density": d, "opp_density": od, "reason": "opp_schedule_congestion_fade"}
            )
        return None


class LetdownSignal(Signal):
    """Emotional letdown after big win."""
    
    name = "letdown"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["letdown"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("letdown"):
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"reason": "letdown_after_big_win"}
            )
        return None


class SandwichSignal(Signal):
    """Sandwich game between two big games."""
    
    name = "sandwich"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["sandwich"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("sandwich"):
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"reason": "sandwich_game_fade"}
            )
        return None


class LookaheadSignal(Signal):
    """Looking ahead to big game in 1-2 days."""
    
    name = "lookahead"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["next_opp", "days_until_next"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("next_opp") and game.get("days_until_next", 7) <= 2:
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"next_opp": game.get("next_opp"), "days_until_next": game.get("days_until_next"), "reason": "lookahead_fade"}
            )
        return None


class BlowoutHangoverSignal(Signal):
    """Blowout margin hangover (prev game margin >=20)."""
    
    name = "blowout_hangover"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab", "icehockey_nhl"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["prev_margin"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pm = abs(game.get("prev_margin", 0))
        if pm >= 20:
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"prev_margin": pm, "reason": "blowout_hangover"}
            )
        return None


class AltitudeSignal(Signal):
    """High altitude (>5000ft) advantage."""
    
    name = "altitude"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab", "icehockey_nhl", "baseball_mlb", "soccer_epl", "soccer_mls"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["altitude_ft"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        alt = game.get("altitude_ft", 0)
        if alt >= 5000:
            return SignalResult(
                name=self.name,
                value=0.04,  # home team advantage at altitude
                metadata={"altitude_ft": alt, "reason": "high_altitude_home_advantage"}
            )
        return None


class SurfaceSignal(Signal):
    """Artificial turf vs grass."""
    
    name = "surface"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "soccer_epl", "soccer_mls"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["surface_grass"]
    weight = 0.05
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        grass = game.get("surface_grass", True)
        if not grass:
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"reason": "artificial_turf_adjustment"}
            )
        return None


class NeutralSiteSignal(Signal):
    """Neutral site removes home advantage."""
    
    name = "neutral_site"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba", "baseball_mlb", "soccer_epl"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["neutral_site"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("neutral_site"):
            return SignalResult(
                name=self.name,
                value=-0.08,  # remove home advantage from matchup
                metadata={"reason": "neutral_site_no_home_advantage"}
            )
        return None


class PrimetimeSignal(Signal):
    """Primetime/marquee game - sharper lines."""
    
    name = "primetime"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["primetime", "marquee_game"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("primetime") or game.get("marquee_game"):
            return SignalResult(
                name=self.name,
                value=0.03,  # tighter lines favor market_clv
                metadata={"primetime": game.get("primetime"), "marquee": game.get("marquee_game"), "reason": "primetime_sharper_lines"}
            )
        return None


class ShortWeekSignal(Signal):
    """Short prep week (NFL Thursday, CFB Tuesday/Wednesday)."""
    
    name = "short_week"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["short_week"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("short_week"):
            return SignalResult(
                name=self.name,
                value=0.03,  # more variance, context matters more
                metadata={"reason": "short_week_variance"}
            )
        return None


class EarlyWindowSignal(Signal):
    """Early start body clock mismatch."""
    
    name = "early_window"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["early_window"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("early_window"):
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"reason": "early_start_body_clock"}
            )
        return None


class HolidaySignal(Signal):
    """Holiday game - tighter defenses, starters sat late."""
    
    name = "holiday"
    sports = ["basketball_nba", "americanfootball_nfl", "baseball_mlb"]
    markets = ["totals", "team_totals", "spreads"]
    required_data = ["holiday"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("holiday"):
            return SignalResult(
                name=self.name,
                value=-0.03,  # tighter defenses
                metadata={"reason": "holiday_tighter_defense"}
            )
        return None


class NBA_CupSignal(Signal):
    """NBA Cup knockout - point-differential chasing."""
    
    name = "nba_cup"
    sports = ["basketball_nba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["nba_cup_knockout"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("nba_cup_knockout"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"reason": "nba_cup_point_differential_chase"}
            )
        return None


class SoccerRefereeSignal(Signal):
    """Soccer referee card rate (>1.15 strict, <0.85 lenient)."""
    
    name = "soccer_referee"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league", "soccer_la_liga", "soccer_bundesliga", "soccer_serie_a", "soccer_ligue_1"]
    markets = ["totals", "team_totals", "h2h"]
    required_data = ["ref_card_rate"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rcr = game.get("ref_card_rate")
        if rcr is None:
            return None
        if rcr > 1.15:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"ref_card_rate": rcr, "reason": "strict_ref_more_cards"}
            )
        elif rcr < 0.85:
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"ref_card_rate": rcr, "reason": "lenient_ref_fewer_cards"}
            )
        return None


class MLBWeatherSignal(Signal):
    """MLB wind impact on totals (outdoor parks)."""
    
    name = "mlb_weather"
    sports = ["baseball_mlb"]
    markets = ["totals", "team_totals"]
    required_data = ["weather", "venue_indoor"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("venue_indoor"):
            return None
        weather = game.get("weather", {})
        wind = weather.get("wind_mph", 0)
        if wind >= 15:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"wind_mph": wind, "reason": "mlb_high_wind_under"}
            )
        return None


class MLB_BullpenFatigueSignal(Signal):
    """MLB bullpen fatigue (>0.7)."""
    
    name = "mlb_bullpen_fatigue"
    sports = ["baseball_mlb"]
    markets = ["totals", "team_totals"]
    required_data = ["bullpen_fatigue"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        bf = game.get("bullpen_fatigue", 0)
        if bf > 0.7:
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"bullpen_fatigue": bf, "reason": "bullpen_fatigue_over"}
            )
        return None


class MLB_UmpireBiasSignal(Signal):
    """MLB umpire bias (strike zone tendency)."""
    
    name = "mlb_umpire_bias"
    sports = ["baseball_mlb"]
    markets = ["totals", "team_totals"]
    required_data = ["umpire_bias"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        ub = game.get("umpire_bias")
        if ub is not None:
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"umpire_bias": ub, "reason": "umpire_strike_zone_bias"}
            )
        return None


class InactivesSignal(Signal):
    """Significant inactives (>3)."""
    
    name = "inactives"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["inactives"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        inactives = game.get("inactives", [])
        if len(inactives) > 3:
            return SignalResult(
                name=self.name,
                value=-0.05,
                metadata={"inactives_count": len(inactives), "reason": "significant_inactives"}
            )
        return None


class CFBDConferenceSignal(Signal):
    """CFBD conference game."""
    
    name = "cfbd_conference"
    sports = ["americanfootball_ncaaf"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["cfbd_conference_game"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("cfbd_conference_game"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"reason": "conference_game_familiarity"}
            )
        return None


class MotivationSignal(Signal):
    """Nothing to play for / nonconference early."""
    
    name = "motivation"
    sports = ["americanfootball_ncaaf", "basketball_ncaab", "americanfootball_nfl"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["nothing_to_play_for", "nonconference_early"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("nothing_to_play_for"):
            return SignalResult(
                name=self.name,
                value=-0.05,
                metadata={"reason": "nothing_to_play_for_low_motivation"}
            )
        if game.get("nonconference_early"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"reason": "nonconference_early_uncertainty"}
            )
        return None


class CombatSportsSignal(Signal):
    """Combat sports (UFC/boxing) model-heavy markets."""
    
    name = "combat_sports"
    sports = ["mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["h2h", "totals"]
    required_data = ["ufc_meta", "fightcanon", "boxrec", "bfo_closing"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("ufc_meta") or game.get("fightcanon") or game.get("boxrec") or game.get("bfo_closing"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"ufc_meta": bool(game.get("ufc_meta")), "fightcanon": bool(game.get("fightcanon")), "reason": "combat_model_heavy"}
            )
        return None


class SoccerModelSignal(Signal):
    """Soccer xG/Understat/FotMob model-driven markets."""
    
    name = "soccer_model"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league", "soccer_la_liga", "soccer_bundesliga", "soccer_serie_a", "soccer_ligue_1"]
    markets = ["h2h", "totals"]
    required_data = ["understat", "fotmob_xg"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("understat") or game.get("fotmob_xg"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"understat": bool(game.get("understat")), "fotmob_xg": bool(game.get("fotmob_xg")), "reason": "soccer_xg_model"}
            )
        return None


class WatchlistSignal(Signal):
    """Watchlist flag - elevated market attention."""
    
    name = "watchlist"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb", "soccer_epl"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["watchlist"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("watchlist"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"reason": "watchlist_elevated_attention"}
            )
        return None


# Prop-specific signals
class PlayerFormSignal(Signal):
    """Recent form (player_last5)."""
    
    name = "player_form"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_goals"]
    required_data = ["player_last5"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("player_last5"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"reason": "recent_form_available"}
            )
        return None


class GamelogDepthSignal(Signal):
    """Gamelog depth (backup-to-starter, minutes trend)."""
    
    name = "gamelog_depth"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["player_gamelog"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        gl = game.get("player_gamelog", {})
        if gl:
            games = len(gl)
            if games < 10:
                return SignalResult(
                    name=self.name,
                    value=-0.03,
                    metadata={"games": games, "reason": "small_sample_pace_reliable"}
                )
            elif games > 50:
                return SignalResult(
                    name=self.name,
                    value=0.03,
                    metadata={"games": games, "reason": "established_role"}
                )
        return None


class AbsenceDeltaSignal(Signal):
    """Teammate absence delta (role change)."""
    
    name = "absence_delta"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["absence_delta"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("absence_delta"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"reason": "teammate_absence_role_change"}
            )
        return None


class PosDefSignal(Signal):
    """Positional defense vs position (pos_def)."""
    
    name = "pos_def"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["pos_def"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("pos_def"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"reason": "positional_defense_matchup"}
            )
        return None


class LiveStatsSignal(Signal):
    """Live stats (in-game pace)."""
    
    name = "live_stats"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["live_stats", "live"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live") and game.get("live_stats"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"reason": "live_pace_adjustment"}
            )
        return None


class RestDaysPropSignal(Signal):
    """Rest days (per-player)."""
    
    name = "rest_days_prop"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["rest_days", "opp_rest_days"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rd = game.get("rest_days", 1)
        ord_ = game.get("opp_rest_days", 1)
        if rd >= 2 and ord_ <= 1:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"rest_days": rd, "opp_rest_days": ord_, "reason": "player_rest_advantage"}
            )
        return None


class DensityPropSignal(Signal):
    """Schedule density for props."""
    
    name = "density_prop"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["density"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        d = game.get("density", "")
        if d in ("3in4", "4in5", "5in7"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"density": d, "reason": "schedule_density_fatigue"}
            )
        return None


class GameTotalSignal(Signal):
    """Game total (pace funnel for props)."""
    
    name = "game_total"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["game_total"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        gt = game.get("game_total", 0)
        if gt:
            if gt > 230:  # NBA high pace
                return SignalResult(
                    name=self.name,
                    value=0.03,
                    metadata={"game_total": gt, "reason": "high_pace_funnel"}
                )
            elif gt < 205:  # NBA low pace
                return SignalResult(
                    name=self.name,
                    value=-0.03,
                    metadata={"game_total": gt, "reason": "low_pace_funnel"}
                )
        return None


class WeatherPropSignal(Signal):
    """Weather (outdoor sports) for props."""
    
    name = "weather_prop"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb"]
    markets = ["player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_home_runs"]
    required_data = ["weather"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        weather = game.get("weather", {})
        wind = weather.get("wind_mph", 0)
        if wind >= 15:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"wind_mph": wind, "reason": "high_wind_kills_volume"}
            )
        return None


class PropSideSignal(Signal):
    """Prop side (Over/Under)."""
    
    name = "prop_side"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_home_runs"]
    required_data = ["prop_side"]
    weight = 0.05
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        ps = game.get("prop_side", "").lower()
        if ps == "over":
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"prop_side": ps, "reason": "public_over_bias"}
            )
        elif ps == "under":
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"prop_side": ps, "reason": "public_under_bias"}
            )
        return None


class InjuryFlagsPropSignal(Signal):
    """Injury flags for props (reads from ctx)."""
    
    name = "injury_flags_prop"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = []
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # injury_flags comes from ctx, not game
        if ctx.get("injury_flags"):
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"reason": "injury_uncertainty"}
            )
        return None


class LivePropSignal(Signal):
    """Live props."""
    
    name = "live_prop"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["live"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live"):
            return SignalResult(
                name=self.name,
                value=0.10,
                metadata={"reason": "live_line_movement_critical"}
            )
        return None


# Signal Registry


# Register built-in signals
class CoachFiringSignal(Signal):
    """Coach fired mid-season — interim coach bounce or dead-cat bounce."""
    
    name = "coach_firing"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["h2h", "spreads", "totals"]
    required_data = ["coach_firing"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        cf = game.get("coach_firing")
        if cf and cf.get("coach_firing"):
            days = cf.get("days_since", 7)
            if days <= 3:
                return SignalResult(
                    name=self.name,
                    value=0.05,  # interim bounce
                    metadata={"days_since": days, "reason": "interim_coach_bounce"}
                )
            elif days <= 7:
                return SignalResult(
                    name=self.name,
                    value=-0.03,  # dead-cat fade
                    metadata={"days_since": days, "reason": "dead_cat_fade"}
                )
        return None


class PlayersOnlyMeetingSignal(Signal):
    """Players-only meeting — 1-game defensive intensity spike."""
    
    name = "players_only_meeting"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["h2h", "spreads", "totals"]
    required_data = ["players_only_meeting"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pom = game.get("players_only_meeting")
        if pom and pom.get("players_only_meeting"):
            days = pom.get("days_since", 7)
            if days <= 2:
                return SignalResult(
                    name=self.name,
                    value=0.04,  # defensive intensity spike
                    metadata={"days_since": days, "reason": "players_meeting_bounce"}
                )
        return None


class MilestoneTunnelVisionSignal(Signal):
    """Player chasing milestone — forced usage, stalls offense."""
    
    name = "milestone_tunnel_vision"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["player_props", "player_points", "player_rebounds", "player_assists"]
    required_data = ["milestone_tunnel_vision"]
    weight = 0.07
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        mtv = game.get("milestone_tunnel_vision")
        if mtv and mtv.get("milestone_tunnel_vision"):
            return SignalResult(
                name=self.name,
                value=-0.03,  # negative for player props (forced usage -> turnovers)
                metadata={"player": mtv.get("player"), "milestone": mtv.get("milestone"), 
                         "reason": "forced_usage_stalls_offense"}
            )
        return None


class PostSuspensionReturnSignal(Signal):
    """Star returning from suspension — rusty but high volume."""
    
    name = "post_suspension_return"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["player_props", "h2h", "spreads"]
    required_data = ["post_suspension_return"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        psr = game.get("post_suspension_return")
        if psr and psr.get("post_suspension_return"):
            return SignalResult(
                name=self.name,
                value=0.02,  # mixed: rusty but high usage
                metadata={"player": psr.get("player"), "reason": "suspension_return_volume"}
            )
        return None


class EliminatedTodayDeflationSignal(Signal):
    """Team eliminated today — energy collapse in 2nd half."""
    
    name = "eliminated_today_deflation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["h2h", "spreads", "totals", "2h_spreads", "2h_totals"]
    required_data = ["eliminated_today_deflation"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        etd = game.get("eliminated_today_deflation")
        if etd and etd.get("eliminated_today_deflation"):
            return SignalResult(
                name=self.name,
                value=-0.06,  # strong fade
                metadata={"team": etd.get("team"), "reason": "eliminated_today_energy_collapse"}
            )
        return None


class ReverseLineMovementSignal(Signal):
    """RLM: line moves toward side despite 70%+ public on opponent."""
    
    name = "reverse_line_movement"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["h2h", "spreads", "totals"]
    required_data = ["reverse_line_movement"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rlm = game.get("reverse_line_movement")
        if rlm and rlm.get("reverse_line_movement"):
            return SignalResult(
                name=self.name,
                value=0.06,  # sharp side
                metadata={"side": rlm.get("sharp_side"), "reason": "rlm_sharp_steam"}
            )
        return None


class JuiceOnlyShadingSignal(Signal):
    """Juice-only shading: spread unchanged, vig increased on one side."""
    
    name = "juice_only_shading"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["h2h", "spreads", "totals"]
    required_data = ["juice_only_shading"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        jos = game.get("juice_only_shading")
        if jos and jos.get("juice_only_shading"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"side": jos.get("sharp_side"), "reason": "juice_only_sharp_consensus"}
            )
        return None


class SteamMoveSignal(Signal):
    """Steam move: sudden line move across multiple books within minutes."""
    
    name = "steam_move"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["h2h", "spreads", "totals"]
    required_data = ["steam_move"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        sm = game.get("steam_move")
        if sm and sm.get("steam_move"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"direction": sm.get("direction"), "reason": "steam_sharp_action"}
            )
        return None


class KeyNumberTeaserSignal(Signal):
    """Key number teaser zones: NFL -7.5 to -8.5 (Wong), +1.5 to +2.5."""
    
    name = "key_number_teaser"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["spreads"]
    required_data = ["key_number_teaser"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        knt = game.get("key_number_teaser")
        if knt and knt.get("key_number_teaser"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"spread": knt.get("spread"), "reason": "wong_teaser_zone"}
            )
        return None


class CorrelatedSGPGapSignal(Signal):
    """SGP correlation underpricing: books fail to apply full multipliers."""
    
    name = "correlated_sgp_gap"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["sgp", "same_game_parlay"]
    required_data = ["correlated_sgp_gap"]
    weight = 0.07
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        csgp = game.get("correlated_sgp_gap")
        if csgp and csgp.get("correlated_sgp_gap"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"legs": csgp.get("legs"), "reason": "sgp_correlation_underpriced"}
            )
        return None


class OvernightOpenerSoftnessSignal(Signal):
    """Overnight low-limit openers: books let sharps shape line for free."""
    
    name = "overnight_opener_softness"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["h2h", "spreads", "totals", "player_props"]
    required_data = ["overnight_opener_softness"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        oos = game.get("overnight_opener_softness")
        if oos and oos.get("overnight_opener_softness"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"hours_to_kickoff": oos.get("hours_to_kickoff"), "reason": "opener_sharp_shaped"}
            )
        return None


# ============================================================
# PROP DISTRIBUTION ARTIFACT SIGNALS
# ============================================================

class ZeroInflatedPropSignal(Signal):
    """Zero-inflated/hurdle props: 0.5 thresholds (SB, BLK, INT, anytime G)."""
    
    name = "zero_inflated_prop"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl", "soccer"]
    markets = ["player_stolen_bases", "player_blocks", "player_interceptions", 
               "player_goal_scorer_anytime", "player_first_goal_scorer"]
    required_data = ["zero_inflated"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        zi = game.get("zero_inflated")
        if zi and zi.get("zero_inflated"):
            return SignalResult(
                name=self.name,
                value=0.02,  # books misprice 0 vs 1+ tail
                metadata={"hurdle_threshold": zi.get("hurdle_threshold"), "reason": "zero_inflated_mispriced"}
            )
        return None


class BimodalPropSignal(Signal):
    """Bimodal players: boom/bust deep threats, foul-prone bigs."""
    
    name = "bimodal_prop"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["player_props", "player_points", "player_receiving_yards", "player_rushing_yards"]
    required_data = ["bimodal"]
    weight = 0.07
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        bm = game.get("bimodal")
        if bm and bm.get("bimodal"):
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"bimodal_stat": bm.get("bimodal_stat"), "reason": "bimodal_distribution_undervalued"}
            )
        return None


class TruncationPropSignal(Signal):
    """Garbage-time truncation: stars on heavy favorites capped by bench."""
    
    name = "truncation_prop"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["player_props", "player_points", "player_rebounds", "player_assists"]
    required_data = ["truncation"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        tr = game.get("truncation")
        if tr and tr.get("truncation"):
            return SignalResult(
                name=self.name,
                value=-0.04,  # under on prop
                metadata={"spread": tr.get("spread"), "reason": "garbage_time_truncation"}
            )
        return None


class MilestonePropSignal(Signal):
    """Milestone feed-the-star: teammates force passes for career mark."""
    
    name = "milestone_prop"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "icehockey_nhl"]
    markets = ["player_props", "player_points", "player_rebounds", "player_assists"]
    required_data = ["milestone_tunnel_vision"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        mtv = game.get("milestone_tunnel_vision")
        if mtv and mtv.get("milestone_tunnel_vision"):
            return SignalResult(
                name=self.name,
                value=-0.03,  # under on star prop (forced usage -> TOs)
                metadata={"player": mtv.get("player"), "reason": "milestone_tunnel_vision"}
            )
        return None


# ============================================================
# VENUE / ENVIRONMENTAL MICRO-FACTOR SIGNALS
# ============================================================

class ShadowLineGlareSignal(Signal):
    """Stadium shadow line glare — disrupts depth perception."""
    
    name = "shadow_line_glare"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "baseball_mlb", "soccer"]
    markets = ["h2h", "spreads", "totals", "player_props"]
    required_data = ["shadow_line_glare"]
    weight = 0.05
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        slg = game.get("shadow_line_glare")
        if slg and slg.get("shadow_line_glare"):
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"venue": slg.get("venue"), "reason": "shadow_glare_depth_perception"}
            )
        return None


class TurfInfillHeatSignal(Signal):
    """Turf infill heat — late-game cramping, faster ball skip."""
    
    name = "turf_infill_heat"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "soccer"]
    markets = ["h2h", "spreads", "totals", "4q_spreads", "4q_totals"]
    required_data = ["turf_infill_heat"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        tih = game.get("turf_infill_heat")
        if tih and tih.get("turf_infill_heat"):
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"venue": tih.get("venue"), "reason": "turf_heat_late_game_fade"}
            )
        return None


class CurtainDropSignal(Signal):
    """Curtain drop in football dome — kills 3PT depth perception."""
    
    name = "curtain_drop"
    sports = ["basketball_nba", "basketball_ncaab"]
    markets = ["h2h", "spreads", "totals", "player_3pm"]
    required_data = ["curtain_drop"]
    weight = 0.05
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        cd = game.get("curtain_drop")
        if cd and cd.get("curtain_drop"):
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"venue": cd.get("venue"), "reason": "curtain_drop_3pt_suppression"}
            )
        return None


class BatterEyeGlareSignal(Signal):
    """Batter's eye glare — specific parks, 3-5 PM starts."""
    
    name = "batter_eye_glare"
    sports = ["baseball_mlb"]
    markets = ["h2h", "spreads", "totals", "player_hits", "player_home_runs"]
    required_data = ["batter_eye_glare"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        beg = game.get("batter_eye_glare")
        if beg and beg.get("batter_eye_glare"):
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"venue": beg.get("venue"), "reason": "batter_eye_glare_hitting"}
            )
        return None


class SodPatchSignal(Signal):
    """Fresh sod patch — Q1 slips, conservative cutting."""
    
    name = "sod_patch"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "soccer"]
    markets = ["h2h", "spreads", "totals", "1q_spreads", "1q_totals"]
    required_data = ["sod_patch"]
    weight = 0.05
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        sp = game.get("sod_patch")
        if sp and sp.get("sod_patch"):
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"venue": sp.get("venue"), "reason": "sod_patch_slippage"}
            )
        return None



def register_builtin_signals():
    SIGNAL_REGISTRY.register(NFLWeatherSignal())
    SIGNAL_REGISTRY.register(NBARefereeFTRSignal())
    SIGNAL_REGISTRY.register(NHLGoalieSignal())
    
    # New micro-tag signals
    SIGNAL_REGISTRY.register(TravelAsymmetrySignal())
    SIGNAL_REGISTRY.register(TimezoneShiftSignal())
    SIGNAL_REGISTRY.register(RestAdvantageSignal())
    SIGNAL_REGISTRY.register(ScheduleDensitySignal())
    SIGNAL_REGISTRY.register(LetdownSignal())
    SIGNAL_REGISTRY.register(SandwichSignal())
    SIGNAL_REGISTRY.register(LookaheadSignal())
    SIGNAL_REGISTRY.register(BlowoutHangoverSignal())
    SIGNAL_REGISTRY.register(AltitudeSignal())
    SIGNAL_REGISTRY.register(SurfaceSignal())
    SIGNAL_REGISTRY.register(NeutralSiteSignal())
    SIGNAL_REGISTRY.register(PrimetimeSignal())
    SIGNAL_REGISTRY.register(ShortWeekSignal())
    SIGNAL_REGISTRY.register(EarlyWindowSignal())
    SIGNAL_REGISTRY.register(HolidaySignal())
    SIGNAL_REGISTRY.register(NBA_CupSignal())
    SIGNAL_REGISTRY.register(SoccerRefereeSignal())
    SIGNAL_REGISTRY.register(MLBWeatherSignal())
    SIGNAL_REGISTRY.register(MLB_BullpenFatigueSignal())
    SIGNAL_REGISTRY.register(MLB_UmpireBiasSignal())
    SIGNAL_REGISTRY.register(InactivesSignal())
    SIGNAL_REGISTRY.register(CFBDConferenceSignal())
    SIGNAL_REGISTRY.register(MotivationSignal())
    SIGNAL_REGISTRY.register(CombatSportsSignal())
    SIGNAL_REGISTRY.register(SoccerModelSignal())
    SIGNAL_REGISTRY.register(WatchlistSignal())
    SIGNAL_REGISTRY.register(PlayerFormSignal())
    SIGNAL_REGISTRY.register(GamelogDepthSignal())
    SIGNAL_REGISTRY.register(AbsenceDeltaSignal())
    SIGNAL_REGISTRY.register(PosDefSignal())
    SIGNAL_REGISTRY.register(LiveStatsSignal())
    SIGNAL_REGISTRY.register(RestDaysPropSignal())
    SIGNAL_REGISTRY.register(DensityPropSignal())
    SIGNAL_REGISTRY.register(GameTotalSignal())
    SIGNAL_REGISTRY.register(WeatherPropSignal())
    SIGNAL_REGISTRY.register(PropSideSignal())
    SIGNAL_REGISTRY.register(InjuryFlagsPropSignal())
    SIGNAL_REGISTRY.register(LivePropSignal())


    # News / Narrative signals
    SIGNAL_REGISTRY.register(CoachFiringSignal())
    SIGNAL_REGISTRY.register(PlayersOnlyMeetingSignal())
    SIGNAL_REGISTRY.register(MilestoneTunnelVisionSignal())
    SIGNAL_REGISTRY.register(PostSuspensionReturnSignal())
    SIGNAL_REGISTRY.register(EliminatedTodayDeflationSignal())

    # Market Microstructure signals
    SIGNAL_REGISTRY.register(ReverseLineMovementSignal())
    SIGNAL_REGISTRY.register(JuiceOnlyShadingSignal())
    SIGNAL_REGISTRY.register(SteamMoveSignal())
    SIGNAL_REGISTRY.register(KeyNumberTeaserSignal())
    SIGNAL_REGISTRY.register(CorrelatedSGPGapSignal())
    SIGNAL_REGISTRY.register(OvernightOpenerSoftnessSignal())

    # Prop Distribution Artifact signals
    SIGNAL_REGISTRY.register(ZeroInflatedPropSignal())
    SIGNAL_REGISTRY.register(BimodalPropSignal())
    SIGNAL_REGISTRY.register(TruncationPropSignal())
    SIGNAL_REGISTRY.register(MilestonePropSignal())

    # Venue / Environmental Micro-Factor signals
    SIGNAL_REGISTRY.register(ShadowLineGlareSignal())
    SIGNAL_REGISTRY.register(TurfInfillHeatSignal())
    SIGNAL_REGISTRY.register(CurtainDropSignal())
    SIGNAL_REGISTRY.register(BatterEyeGlareSignal())
    SIGNAL_REGISTRY.register(SodPatchSignal())
# Auto-register on import
register_builtin_signals()

# ============================================================
# NEWS / NARRATIVE SIGNALS
# ============================================================


# ============================================================
# MARKET MICROSTRUCTURE SIGNALS
# ============================================================

