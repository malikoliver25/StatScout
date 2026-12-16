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
from datetime import datetime, timedelta
from typing import Tuple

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
    
    @property
    def category(self) -> str:
        """Which scoring category this signal contributes to: matchup, context, roster_news, market_clv."""
        return "matchup"
    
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




# ============================================================
# ADVANCED SIGNALS
# ============================================================

# ============================================================
# 1. STEAM / RLM DETECTOR (Real-time)
# ============================================================

class SteamMoveSignal(Signal):
    """Detects synchronized line moves across 3+ books within 5 minutes."""
    
    name = "steam_move"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines"]
    weight = 0.25
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    # Thresholds
    MIN_BOOKS = 3
    TIME_WINDOW_MIN = 5
    MIN_LINE_MOVE = 0.5  # points
    
    def __init__(self):
        self._move_history = {}  # (sport, market, outcome) -> list of (timestamp, book, line)
        self._alerts = []
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # This signal is event-driven, not per-game
        return None
    
    def process_line_move(self, sport: str, market: str, outcome: str, book: str, 
                          old_line: float, new_line: float, timestamp: datetime):
        """Call this when a line move is detected."""
        key = (sport, market, outcome)
        move_size = abs(new_line - old_line)
        
        if move_size < self.MIN_LINE_MOVE:
            return None
        
        now = timestamp or datetime.now()
        
        if key not in self._move_history:
            self._move_history[key] = []
        
        self._move_history[key].append({
            "timestamp": now,
            "book": book,
            "old_line": old_line,
            "new_line": new_line,
            "direction": 1 if new_line > old_line else -1
        })
        
        # Clean old entries
        cutoff = now - timedelta(minutes=self.TIME_WINDOW_MIN)
        self._move_history[key] = [
            m for m in self._move_history[key] 
            if m["timestamp"] > cutoff
        ]
        
        # Check for steam
        moves = self._move_history[key]
        if len(moves) >= self.MIN_BOOKS:
            # Check if same direction
            directions = [m["direction"] for m in moves]
            if all(d == directions[0] for d in directions):
                books = [m["book"] for m in moves]
                return SignalResult(
                    name=self.name,
                    value=0.20,
                    metadata={
                        "type": "STEAM",
                        "books": books,
                        "direction": "up" if directions[0] > 0 else "down",
                        "magnitude": max(abs(m["new_line"] - m["old_line"]) for m in moves),
                        "books_count": len(moves),
                        "confidence": min(len(moves) / 5.0, 1.0)
                    }
                )
        return None


class RLMDetectorSignal(Signal):
    """Detects Reverse Line Movement."""
    
    name = "rlm_detector"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines"]
    weight = 0.20
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # Read from game (side_game) where we now put per-side data
        ticket_pct = game.get("ticket_pct", ctx.get("ticket_pct", 50))
        handle_pct = game.get("handle_pct", ctx.get("handle_pct", 50))
        line_change = game.get("line_change", ctx.get("line_change", 0))
        
        # RLM: >70% tickets on one side, line moves opposite
        if ticket_pct >= 70 and line_change < 0:
            return SignalResult(
                name=self.name,
                value=0.15,
                metadata={
                    "type": "RLM",
                    "ticket_pct": ticket_pct,
                    "line_change": line_change,
                    "confidence": min(ticket_pct / 100.0, 1.0),
                }
            )
        elif ticket_pct <= 30 and line_change > 0:
            return SignalResult(
                name=self.name,
                value=0.15,
                metadata={
                    "type": "RLM",
                    "ticket_pct": ticket_pct,
                    "line_change": line_change,
                    "confidence": min((100 - ticket_pct) / 100.0, 1.0)
                }
            )
        return None


# ============================================================
# 2. PROP CORRELATION ENGINE (SGP/Same-Game Parlay)
# ============================================================

class PropCorrelationSignal(Signal):
    """Computes correlation adjustments for Same-Game Parlays."""
    
    name = "prop_correlation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.15
    required_data = ["market", "player"]
    
    @property
    def category(self) -> str:
        return "matchup"
    
    # Correlation rules
    CORRELATION_RULES = {
        "americanfootball_nfl": {
            ("player_pass_yards", "player_pass_tds"): 0.75,
            ("player_pass_yards", "player_pass_completions"): 0.85,
            ("player_pass_yards", "player_pass_attempts"): 0.60,
            ("player_pass_tds", "player_pass_interceptions"): -0.30,
            ("player_rush_yards", "player_rush_attempts"): 0.85,
            ("player_rush_yards", "player_rush_tds"): 0.45,
            ("player_rush_yards", "player_receiving_yards"): -0.25,
            ("player_receiving_yards", "player_receptions"): 0.70,
            ("player_receiving_yards", "player_receiving_tds"): 0.50,
            ("player_receptions", "player_receiving_tds"): 0.55,
            ("player_pass_yards", "game_total"): 0.40,
            ("player_rush_yards", "game_total"): 0.20,
            ("player_pass_yards", "game_spread"): 0.30,
            ("player_rush_yards", "player_pass_yards"): -0.35,
            ("player_rush_attempts", "player_pass_attempts"): -0.50,
        },
        "basketball_nba": {
            ("player_points", "player_assists"): 0.35,
            ("player_points", "player_rebounds"): 0.15,
            ("player_assists", "player_rebounds"): 0.10,
            ("player_points", "player_threes"): 0.40,
            ("player_assists", "player_turnovers"): 0.30,
            ("team_points", "player_points"): 0.60,
            ("team_points", "player_assists"): 0.45,
            ("team_rebounds", "player_rebounds"): 0.55,
            ("player_points", "player_turnovers"): -0.15,
            ("player_minutes", "player_turnovers"): 0.25,
        },
        "icehockey_nhl": {
            ("player_goals", "player_shots_on_goal"): 0.55,
            ("player_assists", "player_points"): 0.80,
            ("player_goals", "player_points"): 0.85,
            ("goalie_saves", "opponent_shots_on_goal"): 0.70,
            ("player_goals", "player_shots"): 0.60,
            ("player_assists", "player_shots"): 0.30,
        },
    }
    
    @classmethod
    def get_correlation(cls, sport: str, market1: str, market2: str) -> float:
        sport_rules = cls.CORRELATION_RULES.get(sport, {})
        key1 = (market1, market2)
        key2 = (market2, market1)
        if key1 in sport_rules:
            return sport_rules[key1]
        if key2 in sport_rules:
            return sport_rules[key2]
        return 0.0
    
    @classmethod
    def get_all_correlations(cls, sport: str, markets: List[str]) -> Dict[Tuple[str, str], float]:
        result = {}
        for i, m1 in enumerate(markets):
            for m2 in markets[i+1:]:
                corr = cls.get_correlation(sport, m1, m2)
                if corr != 0.0:
                    result[(m1, m2)] = corr
        return result
    
    @classmethod
    def adjust_sgp_probability(cls, sport: str, legs: List[Dict]) -> float:
        if len(legs) < 2:
            return 1.0
        
        independent_prob = 1.0
        for leg in legs:
            independent_prob *= leg.get("prob", 0.5)
        
        markets = [leg["market"] for leg in legs]
        correlations = PropCorrelationSignal.get_all_correlations(sport, markets)
        
        corr_adjustment = 1.0
        for (m1, m2), corr in correlations.items():
            if corr > 0:
                corr_adjustment *= (1 - corr * 0.3)
            elif corr < 0:
                corr_adjustment *= (1 + abs(corr) * 0.2)
        
        return independent_prob * corr_adjustment
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        return None


# ============================================================
# 3. INJURY IMPACT QUANTIFICATION
# ============================================================

class InjuryImpactSignal(Signal):
    name = "injury_impact"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "player_props", "moneylines"]
    weight = 0.20
    required_data = ["injury_flags", "inactives"]
    weight = 0.20
    
    @property
    def category(self) -> str:
        return "roster_news"
    
    NFL_IMPACTS = {
        "QB": {
            "out": {"pass_yards": -0.35, "team_total": -0.25, "opponent_pass_def": +0.15,
                    "team_pass_yards": -0.30, "team_pass_tds": -0.35, "opponent_pass_yds": +0.20},
            "questionable": {"pass_yards": -0.15, "team_total": -0.10},
            "limited": {"pass_yards": -0.08},
        },
        "RB": {
            "out": {"rush_yards": -0.40, "team_rush_yards": -0.30, "team_total": -0.15,
                    "rb2_rush_yards": +0.35, "rb2_receiving": +0.20},
            "questionable": {"rush_yards": -0.20},
        },
        "WR": {
            "out": {"rec_yards": -0.40, "rec_tds": -0.35, "qb_pass_yards": -0.20,
                    "wr2_rec_yards": +0.30, "te_rec_yards": +0.15},
            "questionable": {"rec_yards": -0.15},
        },
        "TE": {
            "out": {"rec_yards": -0.30, "rec_tds": -0.25, "qb_pass_yards": -0.10},
        },
        "LT": {
            "out": {"qb_sacks": +0.40, "qb_pressures": +0.30, "rb_rush_yards": -0.20,
                    "team_sacks_allowed": +0.50, "qb_hits": +0.35},
        },
        "CB": {
            "out": {"opponent_rec_yards": +0.30, "opponent_pass_tds": +0.20,
                    "opponent_pass_yards": +0.20, "int_rate": -0.15},
        },
        "EDGE": {
            "out": {"qb_sacks": -0.35, "qb_pressures": -0.25, "opponent_rush_yards": +0.15},
        },
    }
    
    NBA_IMPACTS = {
        "PG": {
            "out": {"assists": -0.45, "team_assists": -0.30, "team_points": -0.20,
                    "teammate_points": +0.15, "teammate_assists": +0.10,
                    "turnovers": +0.20, "pace": -0.10},
        },
        "SG": {
            "out": {"points": -0.30, "threes": -0.35, "team_points": -0.15},
        },
        "SF": {
            "out": {"points": -0.20, "rebounds": -0.15, "threes": -0.20},
        },
        "PF": {
            "out": {"rebounds": -0.30, "points": -0.15, "defensive_rebounds": -0.25},
        },
        "C": {
            "out": {"rebounds": -0.40, "blocks": -0.30, "defensive_rebounds": -0.25,
                    "opponent_rebounds": +0.25, "opponent_points_in_paint": +0.15},
        },
    }
    
    NHL_IMPACTS = {
        "C": {
            "out": {"goals": -0.35, "assists": -0.30, "faceoff_pct": -0.05,
                    "line_mates_goals": -0.25, "pp_points": -0.30,
                    "opp_faceoff_pct": +0.05},
        },
        "G": {
            "out": {"gaa": +0.50, "save_pct": -0.02, "team_gaa": +0.30,
                    "team_shots_against": +5, "team_saves": -10},
        },
        "D": {
            "out": {"ice_time": -0.20, "blocked_shots": -0.30, "pp_time": -0.25,
                    "opp_shots": +0.15},
        },
    }
    
    MLB_IMPACTS = {
        "SP": {
            "out": {"ip": -2.5, "strikeouts": -0.40, "era": +0.50, "whip": +0.15,
                    "team_runs_allowed": +0.8, "bullpen_innings": +2.0},
        },
        "RP": {
            "out": {"holds": -0.30, "saves": -0.40, "era": +0.30},
        },
        "C": {
            "out": {"framing_runs": +0.15, "passed_balls": +0.05, "cs_pct": -0.05},
        },
    }
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        injury_flags = game.get("injury_flags", []) or ctx.get("injury_flags", [])
        inactives = game.get("inactives", []) or ctx.get("inactives", [])
        
        if not injury_flags and not inactives:
            return None
        
        all_injuries = injury_flags + inactives
        if all_injuries:
            return SignalResult(
                name=self.name,
                value=-0.05,
                metadata={"injuries_count": len(all_injuries)}
            )
        return None


# ============================================================
# 4. REFEREE / UMPIRE PROFILES
# ============================================================

class RefereeProfileSignal(Signal):
    name = "referee_profile"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    weight = 0.10
    required_data = ["referee_crew"]
    
    @property
    def category(self) -> str:
        return "context"
    
    NBA_REFS = {
        "Scott Foster": {"fouls_per_game": 42.5, "home_foul_bias": -0.5, "technicals_per_game": 0.45,
                         "home_fta_bias": -0.3, "pace_factor": 1.02},
        "Tony Brothers": {"fouls_per_game": 41.2, "home_foul_bias": -0.2, "technicals_per_game": 0.60,
                          "pace_factor": 1.01},
        "Ken Mauer": {"fouls_per_game": 39.8, "home_foul_bias": +0.3, "technicals_per_game": 0.30},
        "Zach Zarba": {"fouls_per_game": 40.1, "home_foul_bias": -0.1, "technicals_per_game": 0.35},
        "James Capers": {"fouls_per_game": 41.8, "home_foul_bias": -0.3, "technicals_per_game": 0.40},
    }
    
    NFL_REFS = {
        "Carl Cheffers": {"penalties_per_game": 16.8, "holding_rate": 1.8, "dpi_rate": 0.45,
                          "roughing_passer": 0.35, "home_penalty_bias": -0.5},
        "Craig Wrolstad": {"penalties_per_game": 15.2, "holding_rate": 1.5, "dpi_rate": 0.35},
        "Brad Allen": {"penalties_per_game": 14.8, "holding_rate": 1.3, "dpi_rate": 0.30},
        "Adrian Hill": {"penalties_per_game": 13.5, "holding_rate": 1.1, "dpi_rate": 0.25},
    }
    
    MLB_UMPIRES = {
        "Angel Hernandez": {"strike_zone_width": 1.15, "k_rate": 0.245, "bb_rate": 0.095,
                            "check_swing_strike": 0.55, "ejections_per_game": 0.15},
        "Joe West": {"strike_zone_width": 0.95, "k_rate": 0.225, "bb_rate": 0.075,
                     "ejections_per_game": 0.25},
        "Laz Diaz": {"strike_zone_width": 1.08, "k_rate": 0.235, "bb_rate": 0.085},
    }
    
    NHL_REFS = {
        "Wes McCauley": {"penalties_per_game": 5.8, "pp_time_per_game": 6.5, 
                         "home_penalty_bias": -0.3, "high_sticking_strict": True},
        "Kelly Sutherland": {"penalties_per_game": 5.2, "pp_time_per_game": 5.5},
    }
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        referee = game.get("referee_crew", "") or ctx.get("referee_crew", "")
        if not referee:
            return None
        
        sport = game.get("sport", "")
        
        if sport in ["basketball_nba", "basketball_ncaab", "basketball_wnba"]:
            ref_data = self.NBA_REFS.get(referee, {})
        elif sport in ["americanfootball_nfl", "americanfootball_ncaaf"]:
            ref_data = self.NFL_REFS.get(referee, {})
        elif sport == "baseball_mlb":
            ref_data = getattr(self, "MLB_UMPIRES", {}).get(referee, {})
        elif sport == "icehockey_nhl":
            ref_data = getattr(self, "NHL_REFS", {}).get(referee, {})
        else:
            return None
        
        if not ref_data:
            return None
        
        value = 0.0
        metadata = {}
        
        if "fouls_per_game" in ref_data:
            avg_fouls = 41.0
            diff = ref_data["fouls_per_game"] - 41.0
            value += diff * 0.002
            metadata["fouls_diff"] = diff
        
        if "home_foul_bias" in ref_data:
            value += ref_data["home_foul_bias"] * 0.01
            metadata["home_foul_bias"] = ref_data["home_foul_bias"]
        
        if "technicals_per_game" in ref_data:
            avg_tech = 0.35
            diff = ref_data["technicals_per_game"] - avg_tech
            value += diff * 0.01
            metadata["tech_diff"] = diff
        
        if "penalties_per_game" in ref_data:
            avg_pen = 14.0
            diff = ref_data["penalties_per_game"] - avg_pen
            value += diff * 0.005
            metadata["penalties_diff"] = diff
        
        if "home_penalty_bias" in ref_data:
            value += ref_data["home_penalty_bias"] * 0.01
            metadata["home_penalty_bias"] = ref_data["home_penalty_bias"]
        
        if "strike_zone_width" in ref_data:
            diff = ref_data["strike_zone_width"] - 1.0
            value += diff * 0.05
            metadata["strike_zone_diff"] = diff
        
        if "k_rate" in ref_data:
            avg_k = 0.23
            diff = ref_data["k_rate"] - avg_k
            value += diff * 0.5
            metadata["k_rate_diff"] = diff
        
        if value != 0:
            return SignalResult(
                name=self.name,
                value=value,
                metadata=metadata
            )
        return None


# ============================================================
# 5. WEATHER MICRO-MODEL
# ============================================================

class WeatherMicroSignal(Signal):
    name = "weather_micro"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb", 
              "basketball_nba", "icehockey_nhl"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.12
    required_data = ["weather"]
    
    @property
    def category(self) -> str:
        return "context"
    
    # Stadium factors keyed by venue city (from game["venue_city"] set in main.py)
    STADIUM_FACTORS = {
        "Green Bay": {"wind_mult": 1.4, "cold_mult": 1.3, "snow_mult": 1.2},      # Lambeau Field
        "Kansas City": {"wind_mult": 1.2, "crowd_noise_factor": 1.15},               # Arrowhead Stadium
        "Buffalo": {"wind_mult": 1.35, "cold_mult": 1.25, "snow_mult": 1.3},    # Highmark Stadium
        "Denver": {"wind_mult": 1.0, "cold_mult": 1.2, "pass_yards_mult": 1.05, "kick_dist_mult": 1.10},  # Empower Field / Coors Field / Ball Arena
        "Phoenix": {"retractable": True, "humidity_mult": 0.8},                 # Chase Field (ARI)
        "San Diego": {"hr_mult": 0.85, "marine_layer": True},                      # Petco Park (SD)
        "San Francisco": {"wind_mult": 1.2, "cold_mult": 1.1, "hr_suppression": 0.8},  # Oracle Park (SF)
        "Boston": {"wall_factor": 1.1, "wind_swirl": True},                    # Fenway Park (BOS)
        "Chicago": {"wind_mult": 1.5, "day_game_hr_boost": 1.2},                # Wrigley Field (CHC)
        "New York": {"short_porch_rf": True, "hr_mult_rhb": 1.3},                # Yankee Stadium (NYY)
        "Los Angeles": {"pitcher_park": True, "hr_mult": 0.85},                     # Dodger Stadium (LAD)
    }
    
    WEATHER_IMPACTS = {
        "americanfootball_nfl": {
            "wind": {"threshold": 10, "per_mph": {"pass_yards": -0.025, "comp_pct": -0.003, 
                                                 "fg_pct": -0.008, "kickoff_tb": -0.02}},
            "rain": {"threshold": 0.1, "comp_pct": -0.03, "rush_yds": 0.08, "fumble": 0.15},
            "snow": {"threshold": 0.1, "pass_yds": -0.15, "rush_yds": 0.20, "total": -0.12},
            "cold": {"threshold": 32, "per_deg": {"kick_fg": -0.005, "pass_yds": -0.01}},
            "altitude": {"denver": {"pass_yards_boost": 1.05, "kick_dist_boost": 1.10}},
        },
        "baseball_mlb": {
            "wind": {"out": {"hr_mult": 1.05}, "in": {"hr_mult": 0.95}, "cross": {"knuckle": 1.1}},
            "temp": {"per_deg": {"hr_mult": 0.004, "fly_ball_dist": 0.6}},
            "humidity": {"high": {"hr_mult": 0.95}, "low": {"hr_mult": 1.05}},
            "dome": {"adjustment": 1.0},
        },
        "nba": {
            "humidity": {"high": {"court_slip": 1.1, "turnover_rate": 0.02}},
            "altitude": {"denver": {"pace_boost": 1.05, "three_pct": 1.02}},
        },
        "nhl": {
            "ice_temp": {"warm": {"puck_bounce": 1.05, "speed_boost": 1.02}},
        },
    }
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        weather = game.get("weather", {}) or ctx.get("weather", {})
        
        if not weather:
            return None
        
        value = 0.0
        metadata = {}
        
        # Extract weather params from the weather dict (fields from main.py)
        wind_mph = weather.get("wind_mph", 0)
        temp_f = weather.get("temp", 70)  # main.py uses "temp", not "temp_f"
        precip = weather.get("precip", 0)  # main.py uses "precip" for precipitation probability
        condition = weather.get("condition", "")
        wind_gust = weather.get("wind_gust")
        wind_dir = weather.get("wind_dir")
        
        # Infer rain/snow from condition and precip
        rain = precip > 0 and "rain" in (condition or "").lower()
        snow = precip > 0 and ("snow" in (condition or "").lower() or "winter" in (condition or "").lower())
        
        # Use venue_city for stadium factors (set in main.py -> score.py side_game)
        venue_city = game.get("venue_city", "")
        stadium_factors = getattr(self, "STADIUM_FACTORS", {}).get(venue_city, {})
        for factor_name, mult in stadium_factors.items():
            if "mult" in factor_name and isinstance(mult, (int, float)):
                metadata[f"stadium_{factor_name}"] = mult
                value += (mult - 1.0) * 0.02
        
        # Weather impacts
        sport = game.get("sport", "")
        sport_key = sport
        if sport == "basketball_nba" or sport == "basketball_ncaab":
            sport_key = "nba"
        elif sport == "icehockey_nhl":
            sport_key = "nhl"
        elif sport == "baseball_mlb":
            sport_key = "baseball_mlb"
        elif "americanfootball" in sport:
            sport_key = "americanfootball_nfl"
        
        weather_impacts = getattr(self, "WEATHER_IMPACTS", {}).get(sport_key, {})
        
        for condition_key, params in weather_impacts.items():
            if condition_key == "wind":
                threshold = params.get("threshold", 10)
                if wind_mph >= threshold:
                    metadata["wind_mph"] = wind_mph
                    metadata["wind_threshold"] = threshold
                    excess = wind_mph - threshold
                    for stat, per_mph in params.get("per_mph", {}).items():
                        impact = excess * per_mph
                        value += impact
                        metadata[f"wind_impact_{stat}"] = impact
            elif condition_key == "rain":
                if rain:
                    metadata["rain"] = True
                    if "comp_pct" in params:
                        value += params["comp_pct"]
                    if "rush_yds" in params:
                        value += params["rush_yds"]
                    if "fumble" in params:
                        value += params["fumble"]
            elif condition_key == "snow":
                if snow:
                    metadata["snow"] = True
                    if "pass_yds" in params:
                        value += params["pass_yds"]
                    if "rush_yds" in params:
                        value += params["rush_yds"]
                    if "total" in params:
                        value += params["total"]
            elif condition_key == "cold":
                threshold = params.get("threshold", 32)
                if temp_f <= threshold:
                    metadata["temp_f"] = temp_f
                    diff = threshold - temp_f
                    for stat, per_deg in params.get("per_deg", {}).items():
                        impact = diff * per_deg
                        value += impact
                        metadata[f"cold_impact_{stat}"] = impact
            elif condition_key == "temp":
                metadata["temp_f"] = temp_f
                if "per_deg" in params:
                    for stat, per_deg in params["per_deg"].items():
                        impact = (temp_f - 70) * per_deg
                        value += impact
                        metadata[f"temp_impact_{stat}"] = impact
            elif condition_key == "humidity":
                # Not available from weather API - skip
                pass
            elif condition_key == "altitude":
                if "denver" in params and venue_city == "Denver":
                    metadata["altitude"] = True
                    for stat, mult in params["denver"].items():
                        if "mult" in stat or "boost" in stat:
                            value += (mult - 1.0) * 0.05
        
        # Clamp value to reasonable range
        value = max(min(value, 0.15), -0.15)
        
        if abs(value) > 0.001:
            return SignalResult(
                name=self.name,
                value=value,
                metadata=metadata
            )
        return None


# ============================================================
# 6. GAME SCRIPT / PACE MODELING
# ============================================================

class GameScriptSignal(Signal):
    name = "game_script"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    weight = 0.15
    required_data = ["spread", "total", "game_state"]
    
    @staticmethod
    def detect_game_script(spread: float, total: float, quarter: int = 1, 
                          score_diff: float = 0, time_remaining: int = 0) -> Dict:
        script = {
            "type": "neutral",
            "pace_adjustment": 1.0,
            "pass_rate_adjustment": 0.0,
            "run_rate_adjustment": 0.0,
            "starters_minutes_mult": 1.0,
        }
        
        if abs(spread) >= 14 and total < 45:
            return {
                "type": "expected_blowout",
                "pace_adjustment": 0.95,
                "pass_rate_adjustment": -0.05,
                "run_rate_adjustment": 0.05,
                "starters_minutes_mult": 0.85,
            }
        
        if abs(spread) <= 3 and total > 52:
            return {
                "type": "expected_shootout",
                "pace_adjustment": 1.05,
                "pass_rate_adjustment": 0.05,
                "run_rate_adjustment": -0.03,
            }
        
        if quarter >= 3:
            if score_diff >= 14:
                return {
                    "type": "blowout_garbage",
                    "pace_adjustment": 0.90,
                    "pass_rate_adjustment": 0.10,
                    "run_rate_adjustment": -0.10,
                    "starters_minutes_mult": 0.60,
                }
            elif score_diff <= -14:
                return {
                    "type": "trailing_garbage",
                    "pace_adjustment": 1.10,
                    "pass_rate_adjustment": 0.15,
                    "run_rate_adjustment": -0.15,
                }
            elif abs(score_diff) <= 3 and time_remaining < 300:
                return {
                    "type": "close_late",
                    "pace_adjustment": 1.05,
                    "pass_rate_adjustment": 0.05,
                }
        
        return {"type": "neutral", "pace_adjustment": 1.0}
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        spread = game.get("spread", 0) or game.get("game_spread", 0)
        total = game.get("total", 0) or game.get("game_total", 0)
        quarter = game.get("quarter", 1)
        score_diff = game.get("score_diff", 0)
        time_remaining = game.get("time_remaining", 0)
        
        script = self.detect_game_script(spread, total, quarter, score_diff, 0)
        
        value = 0.0
        metadata = {"script_type": script.get("type", "neutral")}
        
        if script.get("type") == "expected_blowout":
            value = -0.03
        elif script.get("type") == "expected_shootout":
            value = +0.03
        elif script.get("type") in ["blowout_garbage", "trailing_garbage"]:
            value = -0.02
        elif script.get("type") == "close_late":
            value = +0.01
        
        if value != 0:
            return SignalResult(
                name=self.name,
                value=value,
                metadata={"script_type": script.get("type", "neutral")}
            )
        return None


# ============================================================
# 7. BOOKMAKER BEHAVIOR
# ============================================================

# ============================================================
# ODDS OUTLIER SIGNAL
# ============================================================

class OddsOutlierSignal(Signal):
    """Detects when a single book's odds significantly deviate from market consensus.
    
    Compares each book's price vs median of 3+ other books using MAD (Median Absolute Deviation).
    Flags outliers where |price - median| > threshold * MAD.
    Weighted by book sharpness (sharp books more likely to be right).
    """
    name = "odds_outlier"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    # Book sharpness weights for outlier confidence
    BOOK_SHARPNESS = {
        "Pinnacle": 1.0, "Circa": 0.95, "Bookmaker": 0.9,
        "BetOnline": 0.8, "Heritage": 0.75, "LowVig": 0.7,
        "DraftKings": 0.3, "FanDuel": 0.25, "BetMGM": 0.3,
        "Bet365": 0.35, "BetRivers": 0.3, "Fanatics": 0.2,
    }
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        """Compute odds outlier signal by querying odds_snapshots directly."""
        # Get event_id and market info
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        side = game.get("side") or game.get("outcome") or game.get("name")
        
        if not event_id or not market or not side:
            return None
        
        if not db:
            return None
        
        # Query current prices from odds_snapshots for this event/market/outcome
        rows = db.execute("""
            SELECT book, price, point FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND outcome = ?
            ORDER BY ts DESC
        """, (event_id, market, side)).fetchall()
        
        if len(rows) < 3:
            return None
        
        # Get latest price per book
        prices = {}
        for row in rows:
            book = row["book"]
            if book not in prices:
                prices[book] = row["price"]
        
        if len(prices) < 3:
            return None
        
        # Calculate median and MAD
        import statistics
        all_prices = list(prices.values())
        median_price = statistics.median(all_prices)
        
        # MAD
        deviations = [abs(p - median_price) for p in all_prices]
        mad = statistics.median(deviations) if deviations else 0
        
        # If MAD is 0, fall back to std deviation
        if mad == 0:
            std_dev = statistics.stdev(all_prices) if len(all_prices) > 1 else 0
            if std_dev == 0:
                return None
            scale = std_dev
        else:
            scale = mad
        
        best_signal = None
        best_value = 0.0
        
        for book, price in prices.items():
            deviation = abs(price - median_price)
            z_score = deviation / scale if scale > 0 else 0
            
            # Threshold: 2.0 MADs/std devs (practical outlier detection)
            if z_score >= 2.0:
                sharpness = self.BOOK_SHARPNESS.get(book, 0.3)
                direction = "high" if price > median_price else "low"
                
                # Value weighted by sharpness and z-score
                value = min(0.15, 0.05 + sharpness * (z_score / 10.0))
                
                if value > best_value:
                    best_value = value
                    best_signal = SignalResult(
                        name=self.name,
                        value=value,
                        metadata={
                            "type": "ODDS_OUTLIER",
                            "book": book,
                            "market": market,
                            "outcome": side,
                            "price": price,
                            "median": median_price,
                            "mad": mad,
                            "std_dev": statistics.stdev(list(prices.values())) if len(prices) > 1 else 0,
                            "z_score": z_score,
                            "sharpness": sharpness,
                            "direction": direction,
                            "confidence": min(sharpness * (z_score / 5.0), 1.0),
                        }
                    )
        
        return best_signal


class BookmakerBehaviorSignal(Signal):
    name = "bookmaker_behavior"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    BOOK_PROFILES = {
        "Pinnacle": {"moves_first_pct": 0.85, "sharp": True, "limits": "high", "vg": 0.02},
        "Circa": {"moves_first_pct": 0.75, "sharp": True, "limits": "high", "vg": 0.02},
        "Bookmaker": {"moves_first_pct": 0.60, "sharp": True, "limits": "high", "vg": 0.025},
        "DraftKings": {"moves_first_pct": 0.15, "sharp": False, "recreational": True, "sgp_promo": True, "vg": 0.045},
        "FanDuel": {"moves_first_pct": 0.10, "sharp": False, "recreational": True, "sgp_promo": True, "vg": 0.045},
        "BetMGM": {"moves_first_pct": 0.20, "sharp": False, "recreational": True, "vg": 0.04},
        "Bet365": {"moves_first_pct": 0.25, "sharp": False, "vg": 0.035},
        "BetRivers": {"moves_first_pct": 0.20, "sharp": False, "vg": 0.035},
        "Fanatics": {"moves_first_pct": 0.05, "sharp": False, "vg": 0.05},
    }
    
    @classmethod
    def get_sharp_books(cls) -> List[str]:
        return [book for book, profile in cls.BOOK_PROFILES.items() if profile.get("sharp", False)]
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # Read from game (side_game) where we now put per-side data
        line_moves = game.get("line_moves", ctx.get("line_moves", []))
        ticket_pct = game.get("ticket_pct", ctx.get("ticket_pct", 50))
        handle_pct = game.get("handle_pct", ctx.get("handle_pct", 50))
        line_change = game.get("line_change", ctx.get("line_change", 0))
        
        # Check for steam
        sharp_books = ["Pinnacle", "Circa", "Bookmaker", "BetOnline", "Heritage"]
        sharp_moves = []
        
        for move in line_moves:
            if move.get("book") in ["Pinnacle", "Circa", "Bookmaker"]:
                sharp_moves.append(move)
        
        if len(sharp_moves) >= 2:
            directions = [m["new_line"] - m["old_line"] for m in line_moves if m["book"] in ["Pinnacle", "Circa", "Bookmaker"]]
            if all(d > 0 for d in directions) or all(d < 0 for d in directions):
                return SignalResult(
                    name=self.name,
                    value=0.10,
                    metadata={
                        "type": "STEAM",
                        "books": [m["book"] for m in line_moves if m["book"] in ["Pinnacle", "Circa", "Bookmaker"]],
                        "direction": "up" if all(m["new_line"] > m["old_line"] for m in line_moves if m["book"] in ["Pinnacle", "Circa", "Bookmaker"]) else "down",
                    }
                )
        
        # Check RLM
        if ticket_pct >= 70 and line_change < 0:
            return SignalResult(
                name=self.name,
                value=0.12,
                metadata={
                    "type": "RLM",
                    "ticket_pct": ticket_pct,
                    "line_change": line_change,
                    "confidence": min(ticket_pct / 100.0, 1.0),
                }
            )
        elif ticket_pct <= 30 and line_change > 0:
            return SignalResult(
                name=self.name,
                value=0.12,
                metadata={
                    "type": "RLM",
                    "ticket_pct": ticket_pct,
                    "line_change": line_change,
                    "confidence": min((100 - ticket_pct) / 100.0, 1.0),
                }
            )
        
        return None


# ============================================================
# 1. ADVERSE SELECTION (Glosten-Milgrom)
# ============================================================

class AdverseSelectionSignal(Signal):
    """Detects adverse selection via post-fill price drift (Glosten-Milgrom).
    
    Measures post-fill price drift: if a book's quote gets filled and the 
    price moves against the book, that's adverse selection (toxic flow).
    """
    name = "adverse_selection"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        side = game.get("side") or game.get("outcome") or game.get("name")
        
        if not event_id or not market or not side or not db:
            return None
        
        # Query odds snapshots for this event/market/outcome around fill time
        rows = db.execute("""
            SELECT book, price, point, ts FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND outcome = ?
            ORDER BY ts ASC
        """, (event_id, market, side)).fetchall()
        
        if len(rows) < 10:
            return None
        
        # Analyze post-fill price drift per book
        from collections import defaultdict
        book_prices = defaultdict(list)
        book_times = defaultdict(list)
        
        for row in rows:
            book = row["book"]
            price = row["price"]
            ts = row["ts"]
            book_prices[book].append(price)
            book_times[book].append(ts)
        
        best_signal = None
        best_value = 0.0
        
        for book, prices in book_prices.items():
            if len(prices) < 5:
                continue
            
            # Calculate post-fill drift (price movement after each fill)
            # Simplified: measure drift from first to last price
            drift = prices[-1] - prices[0]
            drift_pct = drift / prices[0] if prices[0] != 0 else 0
            
            # Adverse selection = price moves against the book after fills
            # For spreads: if book offers better price and price moves against it
            # We'll use absolute drift magnitude as proxy for adverse selection
            adverse_score = abs(drift_pct) * 10000  # basis points
            
            if adverse_score > 10:  # 10+ bps drift
                value = min(0.15, 0.03 + adverse_score / 10000)
                
                if value > 0.05:
                    return SignalResult(
                        name=self.name,
                        value=value,
                        metadata={
                            "type": "ADVERSE_SELECTION",
                            "book": book,
                            "market": market,
                            "outcome": side,
                            "drift_bps": adverse_score,
                            "drift_pct": drift_pct,
                            "confidence": min(adverse_score / 5000, 1.0),
                        }
                    )
        
        return None


# ============================================================
# 2. QUOTE STUFFING (High-Frequency Quote Spikes)
# ============================================================

class QuoteStuffingSignal(Signal):
    """Detects quote stuffing: rapid quote updates from a single book.
    
    Quote stuffing = rapid quote updates intended to slow down competitors
    or mask true intentions. Measured as quote rate spike from a single book.
    """
    name = "quote_stuffing"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        side = game.get("side") or game.get("outcome") or game.get("name")
        
        if not event_id or not market or not side or not db:
            return None
        
        # Query quote frequency in last 60 seconds
        import time
        now = time.time()
        sixty_seconds_ago = now - 60
        
        rows = db.execute("""
            SELECT book, COUNT(*) as quote_count FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND outcome = ? AND ts > ?
            GROUP BY book
            ORDER BY quote_count DESC
        """, (event_id, market, side, sixty_seconds_ago)).fetchall()
        
        if not rows:
            return None
        
        # Detect quote stuffing: single book with quote rate > 10/sec
        for row in rows:
            book = row["book"]
            quote_count = row["quote_count"]
            rate = quote_count / 60  # quotes per second
            
            if rate > 10:  # >10 quotes/second = quote stuffing
                value = min(0.12, 0.04 + rate / 1000)
                return SignalResult(
                    name=self.name,
                    value=value,
                    metadata={
                        "type": "QUOTE_STUFFING",
                        "book": book,
                        "market": market,
                        "outcome": side,
                        "quote_rate": rate,
                        "quote_count": row["quote_count"],
                        "confidence": min(rate / 50, 1.0),
                    }
                )
        
        return None


# ============================================================
# 3. SPREAD COMPRESSION (Spread Compression/Expansion)
# ============================================================

class SpreadCompressionSignal(Signal):
    """Detects spread compression/expansion around news events.
    
    Spread compression = narrowing spread around injury/news = sharp info
    Spread expansion = widening spread = uncertainty = public flow
    """
    name = "spread_compression"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        
        if not event_id or not market or not db:
            return None
        
        # Query spread/vig changes in last 5 minutes
        import time
        now = time.time()
        five_min_ago = now - 300
        
        rows = db.execute("""
            SELECT book, price, point, ts FROM odds_snapshots
            WHERE event_id = ? AND market IN ('spreads', 'totals') AND ts > ?
            ORDER BY book, ts ASC
        """, (game.get("event_id"), five_min_ago)).fetchall()
        
        if len(rows) < 10:
            return None
        
        # Group by book
        from collections import defaultdict
        book_data = defaultdict(list)
        for row in rows:
            book = row["book"]
            book_data[book].append((row["ts"], row["price"], row["point"]))
        
        best_signal = None
        best_value = 0.0
        
        for book, data in book_data.items():
            if len(data) < 5:
                continue
            
            # Calculate spread/vig change
            first_price = data[0][1]
            last_price = data[-1][1]
            price_change = abs(last_price - first_price)
            pct_change = price_change / first_price if first_price != 0 else 0
            
            # Compression = price moving toward fair value (sharp)
            # Expansion = price moving away (uncertainty/public)
            if pct_change > 0.02:  # >2% change
                direction = "compression" if last_price < first_price else "expansion"
                value = min(0.12, 0.04 + pct_change * 2)
                
                if value > 0.05:
                    return SignalResult(
                        name=self.name,
                        value=value,
                        metadata={
                            "type": "SPREAD_COMPRESSION",
                            "book": book,
                            "market": market,
                            "direction": direction,
                            "pct_change": pct_change,
                            "confidence": min(pct_change * 20, 1.0),
                        }
                    )
        
        return None


# ============================================================
# 4. KYLE'S LAMBDA (Size-Weighted Price Impact)
# ============================================================

class KyleLambdaSignal(Signal):
    """Kyle's Lambda: size-weighted price impact measure.
    
    Lambda = price impact per unit of order flow. High lambda = illiquid
    = sharp money moving market. Low lambda = liquid = public flow.
    """
    name = "kyle_lambda"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        side = game.get("side") or game.get("outcome") or game.get("name")
        
        if not event_id or not market or not side or not db:
            return None
        
        # Query recent price/size data
        rows = db.execute("""
            SELECT book, price, size, ts FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND outcome = ? AND size IS NOT NULL
            ORDER BY ts ASC
        """, (game.get("event_id"), market, side)).fetchall()
        
        if len(rows) < 10:
            return None
        
        # Kyle's Lambda = Cov(price_change, order_flow) / Var(order_flow)
        # Simplified: use price change per unit size
        from collections import defaultdict
        book_data = defaultdict(list)
        
        for row in rows:
            book = row["book"]
            price = row["price"]
            size = row["size"] or 1
            book_data[book].append((price, size))
        
        best_signal = None
        best_value = 0.0
        
        for book, data in book_data.items():
            if len(data) < 5:
                continue
            
            prices = [d[0] for d in data]
            sizes = [d[1] for d in data]
            
            # Price changes
            price_changes = [prices[i] - prices[i-1] for i in range(1, len(prices))]
            size_changes = [sizes[i] for i in range(1, len(sizes))]
            
            if len(price_changes) < 3:
                continue
            
            # Simple lambda estimate: mean price change per unit size
            lambda_est = sum(abs(pc) for pc in price_changes) / sum(sizes[1:]) if sum(sizes[1:]) > 0 else 0
            
            if lambda_est > 0.1:  # High lambda = sharp money
                value = min(0.15, 0.05 + lambda_est * 50)
                
                if value > 0.05:
                    return SignalResult(
                        name=self.name,
                        value=value,
                        metadata={
                            "type": "KYLE_LAMBDA",
                            "book": book,
                            "market": game.get("market"),
                            "outcome": game.get("side"),
                            "lambda": lambda_est,
                            "confidence": min(lambda_est * 20, 1.0),
                        }
                    )
        
        return None


# ============================================================
# 5. LATENCY ARBITRAGE (Cross-Book Latency Gaps)
# ============================================================

class LatencyArbitrageSignal(Signal):
    """Detects latency arbitrage: cross-book latency gaps.
    
    One book updates before others = latency advantage = sharp info.
    """
    name = "latency_arbitrage"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("event_id")
        market = game.get("market") or game.get("market_key")
        side = game.get("side") or game.get("outcome") or game.get("name")
        
        if not event_id or not market or not side or not db:
            return None
        
        # Query recent price updates with timestamps
        import time
        now = time.time()
        sixty_seconds_ago = now - 60
        
        rows = db.execute("""
            SELECT book, price, point, ts FROM odds_snapshots
            WHERE event_id = ? AND market = ? AND outcome = ? AND ts > ?
            ORDER BY ts ASC
        """, (game.get("event_id"), market, side, sixty_seconds_ago)).fetchall()
        
        if len(rows) < 6:
            return None
        
        # Group by book, find first-mover
        from collections import defaultdict
        book_first_ts = {}
        
        for row in rows:
            book = row["book"]
            if book not in book_first_ts:
                book_first_ts[book] = row["ts"]
        
        if len(book_first_ts) < 3:
            return None
        
        # Find first mover (earliest timestamp)
        sorted_books = sorted(book_first_ts.items(), key=lambda x: x[1])
        first_book = sorted_books[0][0]
        first_ts = sorted_books[0][1]
        second_ts = sorted_books[1][1] if len(sorted_books) > 1 else first_ts
        
        latency_gap = second_ts - first_ts
        
        if latency_gap > 1.0:  # >1 second gap = latency arbitrage
            sharpness = {"Pinnacle": 1.0, "Circa": 0.95, "Bookmaker": 0.9}.get(first_book, 0.3)
            value = min(0.15, 0.05 + sharpness * (latency_gap / 10))
            
            return SignalResult(
                name=self.name,
                value=value,
                metadata={
                    "type": "LATENCY_ARBITRAGE",
                    "first_book": first_book,
                    "latency_gap_sec": latency_gap,
                    "sharpness": sharpness,
                    "confidence": min(latency_gap / 10, 1.0),
                }
            )
        
        return None


# ============================================================
# 6. PLAYER PROP MICRO-EFFICIENCY ENGINE
# ============================================================

class UsageRateVsLineSignal(Signal):
    """Usage rate vs line efficiency: high usage players have softer lines.
    
    High usage players (NBA/NFL) often have lines that don't fully account
    for their outsized role in the offense, creating softer lines.
    """
    name = "usage_rate_vs_line"
    sports = ["basketball_nba", "basketball_ncaab", "americanfootball_nfl", 
              "americanfootball_ncaaf"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "matchup"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        player_id = game.get("prop_player")
        market = game.get("market") or game.get("market_key")
        
        if not player_id or not market or not db:
            return None
        
        # Query player's usage rate from tracking data
        row = db.execute("""
            SELECT json_extract(metrics_json, '$.usage_rate') as usage_rate
            FROM player_tracking_profiles
            WHERE player_id = ?
        """, (player_id,)).fetchone()
        
        if not row or row["usage_rate"] is None:
            return None
        
        usage_rate = row["usage_rate"]
        
        # High usage = >30% NBA, >25% NFL
        threshold = 0.30 if "basketball" in (game.get("sport", "") or "") else 0.25
        
        if usage_rate > threshold:
            # High usage players often have softer lines
            value = min(0.10, 0.02 + (usage_rate - threshold) * 2)
            
            return SignalResult(
                name=self.name,
                value=value,
                metadata={
                    "type": "USAGE_RATE_VS_LINE",
                    "player_id": player_id,
                    "usage_rate": usage_rate,
                    "threshold": threshold,
                    "confidence": min((usage_rate - threshold) * 5, 1.0),
                }
            )
        
        return None


class FormVsLineMovementSignal(Signal):
    """Recent form vs line movement correlation.
    
    Players with strong recent form (last 3-5 games) often see lines
    that don't fully adjust, creating value.
    """
    name = "form_vs_line_movement"
    sports = ["basketball_nba", "basketball_ncaab", "americanfootball_nfl", 
              "americanfootball_ncaaf", "icehockey_nhl", "baseball_mlb"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "matchup"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        player_id = game.get("prop_player")
        market = game.get("market") or game.get("market_key")
        
        if not player_id or not market or not db:
            return None
        
        # Query recent form (last 5 games) from tracking data
        rows = db.execute("""
            SELECT json_extract(metrics_json, '$.recent_form_5g') as form
            FROM player_tracking_profiles
            WHERE player_id = ?
        """, (player_id,)).fetchone()
        
        if not row or row["form"] is None:
            return None
        
        form = row["form"]  # Expected: recency-weighted average
        
        # Get line movement for this player's prop
        line_moves = game.get("line_moves", [])
        player_moves = [m for m in line_moves if m.get("player") == player_id]
        
        if not player_moves:
            return None
        
        # Check if line moved against form (value)
        # If form is positive but line didn't move up, or vice versa
        form_trend = 1 if form > 0 else -1
        line_trend = 1 if player_moves[-1].get("new_line", 0) > player_moves[0].get("old_line", 0) else -1
        
        if form_trend != line_trend:
            # Line didn't fully adjust to form
            value = 0.08
            return SignalResult(
                name=self.name,
                value=value,
                metadata={
                    "type": "FORM_VS_LINE_MOVEMENT",
                    "player_id": player_id,
                    "form": form,
                    "form_trend": form_trend,
                    "line_trend": line_trend,
                    "confidence": 0.7,
                }
            )
        
        return None


class DefenseMicroMatchupSignal(Signal):
    """Per-game defense vs position micro-matchup.
    
    Granular defense vs position data (not just season average)
    for the specific opponent this game.
    """
    name = "defense_micro_matchup"
    sports = ["americanfootball_nfl", "basketball_nba", "baseball_mlb"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "matchup"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        player_id = game.get("prop_player")
        opponent = game.get("opponent")
        position = game.get("position")
        
        if not player_id or not opponent or not position or not db:
            return None
        
        # Query defense vs position for this specific opponent
        row = db.execute("""
            SELECT json_extract(metrics_json, '$.def_vs_pos_epa_allowed') as def_vs_pos
            FROM player_tracking_profiles
            WHERE team = ? AND position = ?
        """, (opponent, position)).fetchone()
        
        if not row or row["def_vs_pos"] is None:
            return None
        
        def_vs_pos = row["def_vs_pos"]
        
        # High EPA allowed = soft defense = value on offensive props
        if def_vs_pos > 0.1:  # Positive EPA allowed = soft
            value = min(0.12, 0.03 + def_vs_pos * 0.5)
            
            return SignalResult(
                name=self.name,
                value=value,
                metadata={
                    "type": "DEFENSE_MICRO_MATCHUP",
                    "opponent": opponent,
                    "position": position,
                    "def_vs_pos_epa": def_vs_pos,
                    "confidence": 0.75,
                }
            )
        
        return None


class WeatherPlayerInteractionSignal(Signal):
    """Weather × player interaction: weather affects players differently by team scheme.
    
    Wind affects pass-heavy teams' QBs more than run-heavy teams.
    Cold affects dome teams more than outdoor teams.
    """
    name = "weather_player_interaction"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        player_id = game.get("prop_player")
        market = game.get("market") or game.get("market_key")
        weather = game.get("weather")
        
        if not player_id or not market or not weather or not db:
            return None
        
        # Get player's team and position
        row = db.execute("""
            SELECT team, position FROM player_tracking_profiles
            WHERE player_id = ?
        """, (player_id,)).fetchone()
        
        if not row:
            return None
        
        team = row["team"]
        position = row["position"]
        
        wind_mph = weather.get("wind_mph", 0)
        temp = weather.get("temp", 70)
        precip = weather.get("precip", 0)
        
        if wind_mph < 10 and temp > 40 and precip == 0:
            return None  # No significant weather
        
        # Determine team scheme (pass-heavy vs run-heavy)
        scheme_row = db.execute("""
            SELECT json_extract(metrics_json, '$.pass_rate') as pass_rate
            FROM player_tracking_profiles
            WHERE team = ? AND position = 'QB'
        """, (team,)).fetchone()
        
        pass_rate = scheme_row["pass_rate"] if scheme_row else 0.5
        is_pass_heavy = pass_rate > 0.55
        
        value = 0.0
        metadata = {"type": "WEATHER_PLAYER_INTERACTION"}
        
        # Wind affects pass-heavy QBs more
        if "pass" in market.lower() and position == "QB":
            if is_pass_heavy and wind_mph > 15:
                value = min(0.10, 0.02 + wind_mph * 0.003)
                metadata["reason"] = "wind_affects_pass_heavy_qb"
        
        # Cold affects dome teams more
        if temp < 32 and precip > 0:
            dome_row = db.execute("""
                SELECT json_extract(metrics_json, '$.is_dome') as is_dome
                FROM player_tracking_profiles
                WHERE team = ?
            """, (team,)).fetchone()
            
            if dome_row and dome_row["is_dome"]:
                value = max(value, 0.06)
                metadata["reason"] = "cold_affects_dome_team"
        
        if value > 0.03:
            return SignalResult(
                name=self.name,
                value=value,
                metadata=metadata
            )
        
        return None


def register_builtin_signals():
    SIGNAL_REGISTRY.register(NFLWeatherSignal())
    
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

    # Market Microstructure signals
    SIGNAL_REGISTRY.register(SteamMoveSignal())
    SIGNAL_REGISTRY.register(RLMDetectorSignal())
    SIGNAL_REGISTRY.register(OddsOutlierSignal())
    SIGNAL_REGISTRY.register(BookmakerBehaviorSignal())
    SIGNAL_REGISTRY.register(AdverseSelectionSignal())
    SIGNAL_REGISTRY.register(QuoteStuffingSignal())
    SIGNAL_REGISTRY.register(SpreadCompressionSignal())
    SIGNAL_REGISTRY.register(KyleLambdaSignal())
    SIGNAL_REGISTRY.register(LatencyArbitrageSignal())
    SIGNAL_REGISTRY.register(UsageRateVsLineSignal())
    SIGNAL_REGISTRY.register(FormVsLineMovementSignal())
    SIGNAL_REGISTRY.register(DefenseMicroMatchupSignal())
    SIGNAL_REGISTRY.register(WeatherPlayerInteractionSignal())

    # Prop Distribution Artifact signals
    SIGNAL_REGISTRY.register(PropCorrelationSignal())

    # Venue / Environmental Micro-Factor signals
    SIGNAL_REGISTRY.register(InjuryImpactSignal())
    SIGNAL_REGISTRY.register(RefereeProfileSignal())
    SIGNAL_REGISTRY.register(WeatherMicroSignal())
    SIGNAL_REGISTRY.register(GameScriptSignal())
# Auto-register on import
register_builtin_signals()

# ============================================================
# NEWS / NARRATIVE SIGNALS
# ============================================================
# (Now registered above in Market Microstructure section)


# ============================================================
# MARKET MICROSTRUCTURE SIGNALS
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# PROP CORRELATION ENGINE
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# INJURY IMPACT QUANTIFICATION
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# REFEREE / UMPIRE PROFILES
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# WEATHER MICRO-MODEL
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# GAME SCRIPT / PACE MODELING
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# BOOKMAKER BEHAVIOR
# ============================================================
# (Registered in register_builtin_signals above)


# ============================================================
# MARKET MICROSTRUCTURE SIGNALS
# ============================================================

