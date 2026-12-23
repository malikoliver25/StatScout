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
import time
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
        tz = game.get("tz_shift")
        if isinstance(tz, (int, float)) and tz >= 3:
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
        rd = game.get("rest_days", 1) or 1
        ord_ = game.get("opp_rest_days", 1) or 1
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
        pm = game.get("prev_margin", 0) or 0
        pm = abs(pm)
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


# ============================================================
# ROSTER/NEWS SIGNALS (Missing from audit)
# ============================================================

class PracticeParticipationSignal(Signal):
    """Practice participation (DNP/Limited/Full) - granular injury status."""
    
    name = "practice_participation"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["practice_report"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        report = game.get("practice_report", {})
        if not report:
            return None
        
        # report format: {player_name: {"status": "DNP/Limited/Full", "body_part": "...", "days_missed": N}}
        dnp_players = [p for p, d in report.items() if d.get("status") == "DNP"]
        limited_players = [p for p, d in report.items() if d.get("status") == "Limited"]
        
        # Key player DNP = bigger impact
        key_dnp = any(self._is_key_player(p, game) for p in dnp_players)
        key_limited = any(self._is_key_player(p, game) for p in limited_players)
        
        impact = 0.0
        if key_dnp:
            impact -= 0.08
        if key_limited:
            impact -= 0.04
        if len(dnp_players) >= 3:
            impact -= 0.04
        if len(limited_players) >= 3:
            impact -= 0.02
            
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=impact,
                metadata={
                    "dnp_players": dnp_players,
                    "limited_players": limited_players,
                    "key_dnp": key_dnp,
                    "key_limited": key_limited,
                    "reason": "practice_participation_impact"
                }
            )
        return None
    
    def _is_key_player(self, player: str, game: dict) -> bool:
        """Check if player is a key contributor (simplified)."""
        # In production: check usage rate, EPA, etc.
        key_players = game.get("key_players", [])
        return player in key_players


class LateScratchSignal(Signal):
    """Late scratch timing - 90min vs 10min before tip = different market reaction."""
    
    name = "late_scratch"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["late_scratch"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        scratch = game.get("late_scratch", {})
        if not scratch:
            return None
        
        minutes_before = scratch.get("minutes_before_game", 90)
        player = scratch.get("player", "")
        is_key = self._is_key_player(player, game)
        
        # Impact scales with timing and player importance
        if minutes_before <= 10:
            impact = -0.10 if is_key else -0.05
        elif minutes_before <= 30:
            impact = -0.06 if is_key else -0.03
        elif minutes_before <= 60:
            impact = -0.04 if is_key else -0.02
        else:
            impact = -0.02 if is_key else -0.01
            
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=impact,
                metadata={
                    "player": player,
                    "minutes_before": minutes_before,
                    "is_key": is_key,
                    "reason": "late_scratch_timing"
                }
            )
        return None
    
    def _is_key_player(self, player: str, game: dict) -> bool:
        key_players = game.get("key_players", [])
        return player in key_players


class CoachCommentsSignal(Signal):
    """Coach comments interpretation - 'day-to-day' vs 'week-to-week' language."""
    
    name = "coach_comments"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["coach_comments"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        comments = game.get("coach_comments", {})
        if not comments:
            return None
        
        # comments format: {player: {"text": "...", "sentiment": "positive/negative/neutral", "severity": "day-to-day/week-to-week/months"}}
        impact = 0.0
        reasons = []
        
        for player, comment in comments.items():
            severity = comment.get("severity", "")
            sentiment = comment.get("sentiment", "neutral")
            
            if severity == "day-to-day" and sentiment == "positive":
                impact += 0.02
                reasons.append(f"{player}: day-to-day positive")
            elif severity == "week-to-week":
                impact -= 0.04
                reasons.append(f"{player}: week-to-week")
            elif severity == "month-to-month" or severity == "season-ending":
                impact -= 0.08
                reasons.append(f"{player}: long-term")
            elif sentiment == "negative" and "setback" in comment.get("text", "").lower():
                impact -= 0.05
                reasons.append(f"{player}: setback")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.10, min(0.05, impact)),  # clamp
                metadata={"reasons": reasons, "reason": "coach_comments_impact"}
            )
        return None


class LoadManagementSignal(Signal):
    """Load management patterns - Kawhi/LeBron rest games predictable."""
    
    name = "load_management"
    sports = ["basketball_nba", "basketball_ncaab"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["load_management"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        lm = game.get("load_management", {})
        if not lm:
            return None
        
        # lm format: {player: {"pattern": "every_3rd_game/back_to_back_only/scheduled", "games_rested_this_season": N, "next_expected_rest": date}}
        impact = 0.0
        reasons = []
        
        for player, pattern in lm.items():
            if pattern.get("games_rested_this_season", 0) >= 15:
                # High load management = more predictable rest
                next_rest = pattern.get("next_expected_rest")
                if next_rest and game.get("date") == next_rest:
                    impact -= 0.06
                    reasons.append(f"{player}: scheduled rest")
            elif pattern.get("pattern") == "back_to_back_only":
                if game.get("rest_days") == 0:
                    impact -= 0.04
                    reasons.append(f"{player}: B2B rest")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.10, impact),
                metadata={"reasons": reasons, "reason": "load_management_pattern"}
            )
        return None


class MinorInjuryAccumulationSignal(Signal):
    """Minor injury accumulation - nagging hamstring → reduced minutes before OUT."""
    
    name = "minor_injury_accumulation"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["injury_history"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        history = game.get("injury_history", {})
        if not history:
            return None
        
        # history format: {player: [{"body_part": "hamstring", "date": "...", "status": "minor/major", "games_missed": N}, ...]}
        impact = 0.0
        reasons = []
        
        for player, injuries in history.items():
            minor_count = sum(1 for i in injuries if i.get("status") == "minor")
            same_part = {}
            for inj in injuries:
                part = inj.get("body_part", "")
                same_part[part] = same_part.get(part, 0) + 1
            
            # Repeated same body part = accumulation risk
            for part, count in same_part.items():
                if count >= 3:
                    impact -= 0.05
                    reasons.append(f"{player}: {part} x{count}")
                elif count >= 2:
                    impact -= 0.02
                    reasons.append(f"{player}: {part} x{count}")
            
            if minor_count >= 5:
                impact -= 0.03
                reasons.append(f"{player}: {minor_count} minor injuries")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.10, impact),
                metadata={"reasons": reasons, "reason": "injury_accumulation"}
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


# ============================================================
# REFEREE / UMPIRE / OFFICIAL SIGNALS (Free Sources)
# ============================================================

class NBA_Referee_Crew_Tendencies_Signal(Signal):
    """NBA referee crew tendencies from free public data (DunkAPI, WhistleBets, RefMetrics)."""
    
    name = "nba_referee_crew_tendencies"
    sports = ["basketball_nba"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["nba_referee_crew_tendencies"]
    weight = 0.12
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("nba_referee_crew_tendencies", {})
        if not data:
            return None
        
        crew_id = game.get("referee_crew_id")
        if crew_id and crew_id in data:
            crew = data[crew_id]
            bias = crew.get("home_bias", 0)
            return SignalResult(
                name=self.name,
                value=bias * 0.5,  # Scale to probability impact
                metadata={"crew_id": crew_id, "home_bias": crew.get("home_bias"), "fouls_per_game": crew.get("fouls_per_game"), "reason": "referee_crew_tendency"}
            )
        return None


class NFL_Referee_Bias_Signal(Signal):
    """NFL referee bias from nflverse (free, CC BY 4.0)."""
    
    name = "nfl_referee_bias"
    sports = ["americanfootball_nfl"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["nfl_referee_bias"]
    weight = 0.15
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("nfl_referee_bias", {})
        if not data:
            return None
        
        ref = game.get("referee")
        if ref and ref in data:
            ref_data = data[ref]
            bias = ref_data.get("home_bias", 0)
            return SignalResult(
                name=self.name,
                value=bias * 0.4,
                metadata={"referee": ref, "home_bias": ref_data.get("home_bias"), "penalties_per_game": ref_data.get("penalties_per_game"), "reason": "nfl_referee_bias"}
            )
        return None


class MLB_Umpire_Bias_Detailed_Signal(Signal):
    """MLB umpire bias from Baseball Savant/Statcast."""
    
    name = "mlb_umpire_bias_detailed"
    sports = ["baseball_mlb"]
    markets = ["totals", "player_props", "h2h"]
    required_data = ["mlb_umpire_bias_detailed"]
    weight = 0.12
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("mlb_umpire_bias_detailed", {})
        if not data:
            return None
        
        umpire = game.get("umpire")
        if umpire and umpire in data:
            ump_data = data[umpire]
            bias = ump_data.get("strike_zone_bias", 0)
            return SignalResult(
                name=self.name,
                value=bias * 0.5,
                metadata={"umpire": umpire, "strike_zone_bias": ump_data.get("strike_zone_bias"), "k_rate": ump_data.get("k_rate"), "reason": "mlb_umpire_bias"}
            )
        return None


class Soccer_Referee_Card_Rate_Detailed_Signal(Signal):
    """Soccer referee card rate from Football-Data.co.uk (free CSV)."""
    
    name = "soccer_referee_card_rate_detailed"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league", 
              "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a",
              "soccer_france_ligue_one", "soccer_usa_mls"]
    markets = ["totals", "player_props", "h2h"]
    required_data = ["soccer_referee_card_rate_detailed"]
    weight = 0.12
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("soccer_referee_card_rate_detailed", {})
        if not data:
            return None
        
        ref = game.get("referee")
        if ref and ref in data:
            ref_data = data[ref]
            cards = ref_data.get("cards_per_game", 0)
            league_avg = 3.5  # typical league average
            bias = (cards - league_avg) / league_avg * 0.05
            return SignalResult(
                name=self.name,
                value=bias,
                metadata={"referee": ref, "cards_per_game": cards, "league_avg": league_avg, "home_bias": ref_data.get("home_bias"), "reason": "referee_card_tendency"}
            )
        return None


class NHL_Referee_Bias_Signal(Signal):
    """NHL referee/linesmen bias from NHL.com stats API."""
    
    name = "nhl_referee_bias"
    sports = ["icehockey_nhl"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["nhl_referee_bias"]
    weight = 0.12
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("nhl_referee_bias", {})
        if not data:
            return None
        
        ref = game.get("referee")
        if ref and ref in data:
            ref_data = data[ref]
            bias = ref_data.get("home_bias", 0)
            return SignalResult(
                name=self.name,
                value=bias * 0.4,
                metadata={"referee": ref, "home_bias": ref_data.get("home_bias"), "penalties_per_game": ref_data.get("penalties_per_game"), "reason": "nhl_referee_bias"}
            )
        return None


class CFBD_Referee_Bias_Signal(Signal):
    """College football referee bias from CFBD (free with API key)."""
    
    name = "cfbd_referee_bias"
    sports = ["americanfootball_ncaaf"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["cfbd_referee_bias"]
    weight = 0.12
    category = "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        data = ctx.get("cfbd_referee_bias", {})
        if not data:
            return None
        
        ref = game.get("referee")
        if ref and ref in data:
            ref_data = data[ref]
            bias = ref_data.get("home_bias", 0)
            return SignalResult(
                name=self.name,
                value=bias * 0.4,
                metadata={"referee": ref, "home_bias": ref_data.get("home_bias"), "penalties_per_game": ref_data.get("penalties_per_game"), "reason": "cfbd_referee_bias"}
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
        rd = game.get("rest_days", 1) or 1
        ord_ = game.get("opp_rest_days", 1) or 1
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
        try:
            gt_f = float(gt) if gt is not None else None
        except (TypeError, ValueError):
            gt_f = None
        if gt_f is not None:
            if gt_f > 230:  # NBA high pace
                return SignalResult(
                    name=self.name,
                    value=0.03,
                    metadata={"game_total": gt, "reason": "high_pace_funnel"}
                )
            elif gt_f < 205:  # NBA low pace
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
        ps = str(game.get("prop_side", "")).lower()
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


class LiveMomentumSignal(Signal):
    """Live momentum - team gaining/losing momentum in-game."""
    
    name = "live_momentum"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["live", "momentum"]
    weight = 0.18
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live") and game.get("momentum"):
            momentum = game.get("momentum", 0)
            if abs(momentum) >= 0.15:
                return SignalResult(
                    name=self.name,
                    value=0.06 * abs(momentum),
                    metadata={"momentum": momentum, "reason": "live_momentum_shift"}
                )
        return None


class LiveVolumeSignal(Signal):
    """Live volume spike - unusual betting volume during live game."""
    
    name = "live_volume"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["live", "volume_spike"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live") and game.get("volume_spike"):
            spike = game.get("volume_spike", 0)
            if spike >= 2.0:  # 2x normal volume
                return SignalResult(
                    name=self.name,
                    value=0.05,
                    metadata={"volume_spike": spike, "reason": "live_volume_anomaly"}
                )
        return None


class LiveArbitrageSignal(Signal):
    """Live arbitrage opportunity - cross-book price divergence during live."""
    
    name = "live_arbitrage"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["live", "arbitrage"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live") and game.get("arbitrage"):
            arb = game.get("arbitrage", {})
            edge = arb.get("edge", 0)
            if edge >= 0.02:  # 2% arb edge
                return SignalResult(
                    name=self.name,
                    value=0.08,
                    metadata={"edge": edge, "reason": "live_arbitrage_opportunity"}
                )
        return None


class LiveHedgeSignal(Signal):
    """Live hedge opportunity - optimal hedge point during live game."""
    
    name = "live_hedge"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["live", "hedge"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("live") and game.get("hedge"):
            hedge = game.get("hedge", {})
            edge = hedge.get("edge", 0)
            if edge >= 0.015:  # 1.5% hedge edge
                return SignalResult(
                    name=self.name,
                    value=0.04,
                    metadata={"edge": edge, "reason": "live_hedge_opportunity"}
                )
        return None


class SoccerPlayerPropSignal(Signal):
    """Soccer player props: shots, shots on target, fouls."""
    
    name = "soccer_player_props"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league", 
              "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a", 
              "soccer_france_ligue_one", "soccer_usa_mls"]
    markets = ["player_shots", "player_shots_on_target", "player_fouls", "player_saves"]
    required_data = ["player_stats"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # player_stats contains SHOTS, SOT, FOULS from ESPN (espn.py:409-414)
        if game.get("player_stats"):
            return SignalResult(
                name=self.name,
                value=0.04,
                metadata={"reason": "soccer_player_props_baseline"}
            )
        return None


class CombatSportsPropSignal(Signal):
    """MMA/Boxing player props: significant strikes, takedowns, knockdowns."""
    
    name = "combat_sports_props"
    sports = ["mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["player_significant_strikes", "player_takedowns", "player_knockdowns"]
    required_data = []
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("fightcanon") or game.get("ufc_meta") or game.get("boxrec") or game.get("bfo_closing"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"reason": "combat_sports_props_model_heavy"}
            )
        return None


class SoccerPenaltySetPieceSignal(Signal):
    """Soccer penalty taker / set-piece responsibility signal.
    
    Research-validated edge: penalty takers and set-piece specialists
    have predictable volume regardless of match flow. A player who takes
    penalties and set-piece crosses/shots has inflated shots/SOT props
    even on bad teams.
    """
    
    name = "soccer_penalty_setpiece"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league", 
              "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a", 
              "soccer_france_ligue_one", "soccer_usa_mls"]
    markets = ["player_shots", "player_shots_on_target", "player_fouls", "player_saves", 
               "player_anytime_goal", "player_first_goal_scorer"]
    required_data = ["player_stats"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        player_stats = game.get("player_stats") or {}
        
        takes_penalties = player_stats.get("takes_penalties") or game.get("takes_penalties", False)
        takes_setpieces = player_stats.get("takes_setpieces") or game.get("takes_setpieces", False)
        setpiece_crosses = player_stats.get("setpiece_crosses", 0)
        
        impact = 0.0
        reasons = []
        
        if takes_penalties:
            impact += 0.04
            reasons.append("penalty_taker")
        if takes_setpieces:
            impact += 0.03
            reasons.append("setpiece_taker")
        if isinstance(setpiece_crosses, (int, float)) and setpiece_crosses >= 3:
            impact += 0.02
            reasons.append("high_setpiece_volume")
        
        if impact > 0:
            return SignalResult(
                name=self.name,
                value=impact,
                metadata={"reasons": reasons, "reason": "penalty_setpiece_responsibility"}
            )
        return None


class NHLPowerPlayGoalieSignal(Signal):
    """NHL player props: power play deployment + opposing goalie GSAx.
    
    Research-validated: goalscorer props driven by power play deployment
    and opposing goalie quality (GSAx). Top PP unit players score much more
    on the man advantage; weak opposing goalies inflate anytime scorer odds.
    """
    
    name = "nhl_power_play_goalie"
    sports = ["icehockey_nhl"]
    markets = ["player_goals", "player_assists", "player_points", "player_shots_on_goal"]
    required_data = ["power_play_unit", "opposing_goalie_gsax"]
    weight = 0.14
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pp_unit = game.get("power_play_unit", 0)
        gsax = game.get("opposing_goalie_gsax", 0)
        position = game.get("position", "")
        
        impact = 0.0
        reasons = []
        
        if pp_unit == 1:
            impact += 0.04
            reasons.append("top_power_play_unit")
        elif pp_unit == 2:
            impact += 0.015
            reasons.append("second_power_play_unit")
        
        try:
            gsax_f = float(gsax) if gsax is not None else 0.0
        except (TypeError, ValueError):
            gsax_f = 0.0
        
        if gsax_f < -0.05:
            impact += 0.03
            reasons.append(f"weak_opposing_goalie: {gsax_f:+.2f}")
        elif gsax_f > 0.05:
            impact -= 0.02
            reasons.append(f"strong_opposing_goalie: {gsax_f:+.2f}")
        
        if position in ("C", "LW", "RW") and pp_unit == 1:
            impact += 0.02
            reasons.append("forward_top_pp")
        
        if impact > 0:
            return SignalResult(
                name=self.name,
                value=min(0.08, impact),
                metadata={"reasons": reasons, "reason": "power_play_goalie_matchup"}
            )
        return None


class SoccerXGMinutesSignal(Signal):
    """Soccer player props: expected goals (xG) per 90 + minutes played.
    
    Research-validated: xG/90 + minutes played predict anytime scorer and
    shots props better than raw averages. Poisson pricing on small
    probabilities leaves wide margins.
    """
    
    name = "soccer_xg_minutes"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league",
              "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a",
              "soccer_france_ligue_one", "soccer_usa_mls"]
    markets = ["player_shots", "player_shots_on_target", "player_anytime_goal",
               "player_first_goal_scorer", "player_fouls"]
    required_data = ["xg_per_90", "minutes_played"]
    weight = 0.14
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        xg_per_90 = game.get("xg_per_90", 0)
        minutes = game.get("minutes_played", 0)
        position = game.get("position", "")
        
        try:
            xg_f = float(xg_per_90) if xg_per_90 is not None else 0.0
        except (TypeError, ValueError):
            xg_f = 0.0
        
        try:
            min_f = float(minutes) if minutes is not None else 0.0
        except (TypeError, ValueError):
            min_f = 0.0
        
        impact = 0.0
        reasons = []
        
        if xg_f >= 0.30:
            impact += 0.04
            reasons.append(f"elite_xg_per_90: {xg_f:.2f}")
        elif xg_f >= 0.20:
            impact += 0.02
            reasons.append(f"strong_xg_per_90: {xg_f:.2f}")
        elif xg_f <= 0.05:
            impact -= 0.02
            reasons.append(f"minimal_xg_per_90: {xg_f:.2f}")
        
        if min_f >= 85:
            impact += 0.03
            reasons.append("full_90_minutes")
        elif min_f >= 60:
            impact += 0.015
            reasons.append("60_plus_minutes")
        elif min_f <= 45:
            impact -= 0.02
            reasons.append(f"limited_minutes: {min_f:.0f}")
        
        if position in ("FW", "ST", "CF") and xg_f >= 0.20:
            impact += 0.02
            reasons.append("forward_with_xg")
        elif position in ("MF", "AM", "CAM") and xg_f >= 0.25:
            impact += 0.015
            reasons.append("midfielder_high_xg")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.06, min(0.09, impact)),
                metadata={"reasons": reasons, "reason": "xg_minutes_projection"}
            )
        return None


# ============================================================
# PROP-SPECIFIC SIGNALS (Missing from audit)
# ============================================================

class PlayerFormTrajectorySignal(Signal):
    """Player form trajectory - last 5 games vs line, trend direction."""
    
    name = "player_form_trajectory"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_home_runs"]
    required_data = ["player_last5", "player_line"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        last5 = game.get("player_last5", [])
        line = game.get("player_line", 0)
        side = str(game.get("prop_side", "")).lower()
        
        if not last5 or not line:
            return None
        
        # Calculate trend: compare last 5 vs line
        overs = sum(1 for val in last5 if val > line)
        unders = len(last5) - overs
        
        # Recent trend: last 3 games vs first 2
        recent = last5[-3:] if len(last5) >= 3 else last5
        recent_overs = sum(1 for val in recent if val > line)
        
        impact = 0.0
        if overs >= 4:  # 4-1 or 5-0 over
            impact = 0.05
        elif unders >= 4:  # 4-1 or 5-0 under
            impact = -0.05
        elif recent_overs >= 2 and len(recent) >= 3:  # hot streak
            impact = 0.03
        elif recent_overs <= 1 and len(recent) >= 3:  # cold streak
            impact = -0.03
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=impact if side == "over" else -impact,
                metadata={"last5": last5, "line": line, "overs": overs, "recent_overs": recent_overs, "reason": "form_trajectory"}
            )
        return None


class UsageRateChangeSignal(Signal):
    """Usage rate change - star OUT → role player usage spike."""
    
    name = "usage_rate_change"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["usage_rate", "starter_out"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        starter_out = game.get("starter_out", False)
        if not starter_out:
            return None
        
        usage = game.get("usage_rate", 0)
        position = game.get("position", "")
        player = game.get("player", "")
        
        # Position-based usage bump expectations
        expected_bump = {
            "PG": 0.08, "SG": 0.05, "SF": 0.04, "PF": 0.04, "C": 0.03,
            "QB": 0.08, "RB": 0.06, "WR": 0.05, "TE": 0.04,
            "G": 0.06, "D": 0.04, "F": 0.05,
            "SP": 0.05, "RP": 0.04,
        }.get(game.get("position", ""), 0.03)
        
        # If player's current usage is low but they're getting opportunity
        if usage < 0.20 and game.get("starter_out"):
            return SignalResult(
                name=self.name,
                value=expected_bump * 0.8,  # 80% of expected bump
                metadata={"usage_rate": usage, "expected_bump": expected_bump, "reason": "usage_spike_opportunity"}
            )
        return None


class MatchupSplitsSignal(Signal):
    """Matchup-specific splits - home/away, vs position, vs team."""
    
    name = "matchup_splits"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_home_runs"]
    required_data = ["matchup_splits"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        splits = game.get("matchup_splits", {})
        if not splits:
            return None
        
        # splits format: {"home": val, "away": val, "vs_position": val, "vs_team": val, "vs_def_rank": val}
        impact = 0.0
        reasons = []
        
        if game.get("home_away") == "home" and "home" in splits:
            diff = splits["home"] - splits.get("overall", splits["home"])
            if abs(diff) > 0.1:
                impact += 0.03 if diff > 0 else -0.03
                reasons.append(f"home_split: {diff:+.1f}")
        
        if game.get("home_away") == "away" and "away" in splits:
            diff = splits["away"] - splits.get("overall", splits["away"])
            if abs(diff) > 0.1:
                impact += 0.03 if diff > 0 else -0.03
                reasons.append(f"away_split: {diff:+.1f}")
        
        if "vs_position" in splits:
            diff = splits["vs_position"] - splits.get("overall", splits["vs_position"])
            if abs(diff) > 0.15:
                impact += 0.04 if diff > 0 else -0.04
                reasons.append(f"vs_pos_split: {diff:+.1f}")
        
        if "vs_team" in splits:
            diff = splits["vs_team"] - splits.get("overall", splits["vs_team"])
            if abs(diff) > 0.15:
                impact += 0.04 if diff > 0 else -0.04
                reasons.append(f"vs_team_split: {diff:+.1f}")
        
        if "vs_def_rank" in splits:
            def_rank = splits["vs_def_rank"]
            if def_rank <= 5:
                impact += 0.03
                reasons.append(f"vs_elite_def: {def_rank}")
            elif def_rank >= 25:
                impact -= 0.03
                reasons.append(f"vs_poor_def: {def_rank}")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.08, min(0.08, impact)),
                metadata={"reasons": reasons, "reason": "matchup_splits"}
            )
        return None


class RestDaysPropImpactSignal(Signal):
    """Rest day impact on props - B2B → minutes drop → under on points/rebounds."""
    
    name = "rest_days_prop_impact"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds"]
    required_data = ["rest_days"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rd = game.get("rest_days", 1) or 1
        market = game.get("market", "")
        position = game.get("position", "")
        
        if rd == 0:  # B2B
            # B2B impact varies by market and position
            impact = 0.0
            if "points" in market:
                impact = -0.05  # scoring drops on B2B
            elif "rebounds" in market:
                impact = -0.04  # rebounding drops slightly
            elif "assists" in market:
                impact = -0.02  # assists stable
            elif "pass" in market or "rush" in market or "rec" in market:
                impact = -0.03  # NFL volume drops on short rest
            
            if impact != 0:
                return SignalResult(
                    name=self.name,
                    value=impact,
                    metadata={"rest_days": rd, "market": market, "reason": "b2b_fatigue_impact"}
                )
        
        # Extended rest bonus
        elif ((game.get("rest_days") or 0) >= 3):
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"rest_days": rd, "reason": "extended_rest_bonus"}
            )
        
        return None


class PaceAdjustedProjectionSignal(Signal):
    """Pace-adjusted projections - high pace + high usage = overs."""
    
    name = "pace_adjusted_projection"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_points", "player_rebounds", "player_assists", "player_pass_yds", "player_rush_yds", "player_rec_yds", "player_hits", "player_home_runs"]
    required_data = ["pace", "usage_rate", "player_line"]
    weight = 0.18
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pace = game.get("pace", 100)  # NBA ~100, NFL ~65, MLB ~variable
        usage = game.get("usage_rate", 0)
        line = game.get("player_line", 0)
        side = str(game.get("prop_side", "")).lower()
        
        if not pace or not usage or not line:
            return None
        
        sport = game.get("sport", "")
        
        # Sport-specific pace thresholds
        pace_thresholds = {
            "basketball_nba": {"high": 102, "low": 96},
            "americanfootball_nfl": {"high": 70, "low": 60},
            "americanfootball_ncaaf": {"high": 75, "low": 62},
            "icehockey_nhl": {"high": 65, "low": 58},
            "baseball_mlb": {"high": 9.5, "low": 8.0},
        }
        
        thresholds = pace_thresholds.get(sport, {"high": 100, "low": 90})
        
        impact = 0.0
        high_usage = usage > 0.25
        
        if pace >= thresholds["high"] and high_usage:
            # High pace + high usage = overs
            impact = 0.04
        elif pace <= thresholds["low"] and not high_usage:
            # Low pace + low usage = unders
            impact = -0.03
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=impact if side == "over" else -impact,
                metadata={"pace": pace, "usage": usage, "line": line, "reason": "pace_usage_interaction"}
            )
        return None


# ============================================================
# LIVE-ONLY SIGNALS (Missing from audit)
# ============================================================

class LiveFoulTroubleSignal(Signal):
    """Live foul trouble - star picks up 3rd foul in Q2."""
    
    name = "live_foul_trouble"
    sports = ["basketball_nba", "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["live", "foul_trouble"]
    weight = 0.25
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if not game.get("live"):
            return None
        
        foul_trouble = game.get("foul_trouble", {})
        if not foul_trouble:
            return None
        
        # foul_trouble format: {player: {"fouls": N, "quarter": Q, "is_key": bool}}
        impact = 0.0
        reasons = []
        
        for player, info in foul_trouble.items():
            fouls = info.get("fouls", 0)
            quarter = info.get("quarter", 1)
            is_key = info.get("is_key", False)
            
            if fouls >= 4:
                impact = -0.10 if info.get("is_key") else -0.05
                reasons.append(f"{player}: {fouls} fouls in Q{quarter}")
            elif fouls >= 3 and quarter <= 2:
                impact = -0.06 if info.get("is_key") else -0.03
                reasons.append(f"{player}: 3 fouls early")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=impact,
                metadata={"reasons": reasons, "reason": "live_foul_trouble"}
            )
        return None


class LivePaceAccelerationSignal(Signal):
    """Live pace acceleration - game speeding up → total overs."""
    
    name = "live_pace_acceleration"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["totals", "team_totals", "player_props"]
    required_data = ["live", "pace"]
    weight = 0.22
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if not game.get("live"):
            return None
        
        pace = game.get("pace", 0)
        expected_pace = game.get("expected_pace", 0)
        
        if not pace or not expected_pace:
            return None
        
        pace_ratio = pace / expected_pace
        
        if pace_ratio >= 1.15:  # 15% faster than expected
            impact = 0.06
        elif pace_ratio >= 1.10:
            impact = 0.04
        elif pace_ratio <= 0.85:
            impact = -0.05
        elif pace_ratio <= 0.90:
            impact = -0.03
        else:
            return None
        
        return SignalResult(
            name=self.name,
            value=impact,
            metadata={"pace": pace, "expected": expected_pace, "ratio": pace_ratio, "reason": "pace_acceleration"}
        )


class LiveTimeoutUsageSignal(Signal):
    """Live timeout usage - coach saving timeouts = close game expectation."""
    
    name = "live_timeout_usage"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["live", "timeouts_remaining", "quarter"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if not game.get("live"):
            return None
        
        timeouts = game.get("timeouts_remaining", {})
        quarter = game.get("quarter", 1)
        time_remaining = game.get("time_remaining_seconds", 0)
        
        if not timeouts or time_remaining <= 0:
            return None
        
        home_tos = timeouts.get("home", 0)
        away_tos = timeouts.get("away", 0)
        
        # Few timeouts late = coach expects close game
        if quarter >= 4 and time_remaining < 300:  # last 5 minutes
            if home_tos <= 1 and away_tos <= 1:
                return SignalResult(
                    name=self.name,
                    value=0.04,
                    metadata={"home_tos": home_tos, "away_tos": away_tos, "quarter": quarter, "reason": "coach_expects_close_game"}
                )
            elif home_tos == 0 or away_tos == 0:
                return SignalResult(
                    name=self.name,
                    value=0.03,
                    metadata={"home_tos": home_tos, "away_tos": away_tos, "reason": "no_timeouts_late"}
                )
        
        return None


# ============================================================
# CONTEXT SIGNALS (Missing from audit)
# ============================================================

class RefereeQuarterTendencySignal(Signal):
    """Referee tendencies by quarter - early whistle vs swallow whistle in Q4."""
    
    name = "referee_quarter_tendency"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["referee_quarter_stats"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        ref_stats = game.get("referee_quarter_stats", {})
        quarter = game.get("quarter", 1)
        
        if not ref_stats:
            return None
        
        q_key = f"Q{quarter}"
        if q_key not in ref_stats:
            return None
        
        q_stat = ref_stats[q_key]
        avg_pf = q_stat.get("avg_personal_fouls", 0)
        avg_tc = q_stat.get("avg_technical_fouls", 0)
        pace = q_stat.get("pace", 1.0)
        
        impact = 0.0
        reasons = []
        
        if quarter == 4:
            # Q4 tendencies matter most
            if avg_pf >= 6:  # whistle happy in 4th
                impact = -0.03
                reasons.append("Q4_whistle_happy")
            elif avg_pf <= 3:  # swallow whistle
                impact = 0.03
                reasons.append("Q4_swallow_whistle")
            
            if avg_tc >= 0.5:
                impact -= 0.02
                reasons.append("Q4_tech_prone")
        
        if pace >= 1.1:
            impact += 0.02
            reasons.append("fast_pace_ref")
        elif pace <= 0.9:
            impact -= 0.02
            reasons.append("slow_pace_ref")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.05, min(0.05, impact)),
                metadata={"quarter": quarter, "ref_stats": q_stat, "reasons": reasons, "reason": "referee_quarter_tendency"}
            )
        return None


class CrowdNoiseImpactSignal(Signal):
    """Crowd noise impact - decibel level → FT% / TOV."""
    
    name = "crowd_noise_impact"
    sports = ["basketball_nba", "basketball_ncaab", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["crowd_noise_db", "venue"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        db_level = game.get("crowd_noise_db", 0)
        venue = game.get("venue", "")
        home_away = game.get("home_away", "home")
        
        if db_level <= 80:
            return None
        
        impact = 0.0
        reasons = []
        
        if db_level >= 110:  # extremely loud
            # Away team FT% drops, TOV increases
            if home_away == "away":
                impact = -0.04
                reasons.append("extreme_crowd_away_penalty")
            else:
                impact = 0.02
                reasons.append("extreme_crowd_home_boost")
        elif db_level >= 100:  # very loud
            if home_away == "away":
                impact = -0.02
                reasons.append("loud_crowd_away_penalty")
            else:
                impact = 0.01
                reasons.append("loud_crowd_home_boost")
        
        # Known loud venues
        loud_venues = ["Arrowhead", "Lumen Field", "CenturyLink", "The Swamp", "Death Valley", "Cameron Indoor", "Allen Fieldhouse"]
        if any(v in venue for v in loud_venues):
            if home_away == "away":
                impact -= 0.02
                reasons.append("known_loud_venue_away")
            else:
                impact += 0.01
                reasons.append("known_loud_venue_home")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.05, min(0.05, impact)),
                metadata={"db_level": db_level, "venue": venue, "reasons": reasons, "reason": "crowd_noise"}
            )
        return None


class TravelFatigueGranularSignal(Signal):
    """Travel fatigue granularity - 1 TZ vs 3 TZ vs back-to-back vs 4-in-5."""
    
    name = "travel_fatigue_granular"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["travel_tz", "rest_days", "schedule_density"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        tz = abs(game.get("travel_tz", 0))
        rest = game.get("rest_days", 1)
        density = game.get("schedule_density", "")
        
        impact = 0.0
        reasons = []
        
        # Timezone component
        if tz >= 3:
            impact -= 0.06
            reasons.append(f"3+tz_travel")
        elif tz == 2:
            impact -= 0.04
            reasons.append("2tz_travel")
        elif tz == 1:
            impact -= 0.02
            reasons.append("1tz_travel")
        
        # Rest component
        if rest == 0:
            impact -= 0.05
            reasons.append("b2b")
        elif rest == 1:
            impact -= 0.02
            reasons.append("1_day_rest")
        
        # Density component
        if game.get("schedule_density") in ("4in5", "5in7", "6in9"):
            impact -= 0.03
            reasons.append(f"density_{density}")
        
        # Interaction: 3 TZ + B2B = extra penalty
        if tz >= 2 and rest == 0:
            impact -= 0.04
            reasons.append("tz_plus_b2b")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.12, impact),
                metadata={"tz": tz, "rest": rest, "density": density, "reasons": reasons, "reason": "travel_fatigue_granular"}
            )
        return None


class AltitudeAcclimationSignal(Signal):
    """Altitude acclimation - DEN visitors game 1 vs game 3 of trip."""
    
    name = "altitude_acclimation"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", "icehockey_nhl", "basketball_ncaab", "baseball_mlb", "soccer"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["altitude_ft", "games_at_altitude"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        alt = game.get("altitude_ft", 0)
        games_at_alt = game.get("games_at_altitude", 0)
        home_away = game.get("home_away", "away")
        
        if alt < 5000:
            return None
        
        if home_away == "home":
            # Home teams already acclimated
            return None
        
        impact = 0.0
        reasons = []
        
        if games_at_alt == 0:
            impact = -0.08
            reasons.append("first_game_at_altitude")
        elif games_at_alt == 1:
            impact = -0.05
            reasons.append("second_game_at_altitude")
        elif games_at_alt == 2:
            impact = -0.03
            reasons.append("third_game_at_altitude")
        elif games_at_alt >= 3:
            impact = -0.01
            reasons.append("acclimated")
        
        # High altitude specific (DEN, Mexico City)
        if game.get("venue") in ["Ball Arena", "Estadio Azteca", "Mile High"]:
            if games_at_alt == 0:
                impact = -0.10
                reasons.append("extreme_altitude_first_game")
        
        if impact != 0:
            return SignalResult(
                name=self.name,
                value=max(-0.12, impact),
                metadata={"altitude": alt, "games_at_alt": games_at_alt, "reasons": reasons, "reason": "altitude_acclimation"}
            )
        return None


# ============================================================
# MARKET/CLV SIGNALS (Atomic - Missing from audit)
# ============================================================

class SteamMoveAtomicSignal(Signal):
    """Atomic steam move detector - 3+ books move same direction within 5 min."""
    
    name = "steam_move_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.25
    category = "market_clv"
    
    MIN_BOOKS = 3
    TIME_WINDOW_MIN = 5
    MIN_LINE_MOVE = 0.5
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # This is event-driven; use steam_move_real_time instead
        steam = game.get("steam_move", {})
        if not steam:
            return None
        
        books = steam.get("books", 0)
        move = steam.get("move_pp", 0)
        time_window = steam.get("time_window_min", 10)
        
        if books >= self.MIN_BOOKS and move >= 0.5 and time_window <= 5:
            return SignalResult(
                name=self.name,
                value=0.08,
                metadata={"books": books, "move_pp": move, "time_window": time_window, "reason": "steam_move_detected"}
            )
        return None


class RLMDetectionAtomicSignal(Signal):
    """Atomic RLM detector - line moves opposite to public money."""
    
    name = "rlm_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.22
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rlm = game.get("rlm_detected", {})
        if not rlm:
            return None
        
        move = rlm.get("move_pp", 0)
        public_pct = rlm.get("public_pct", 0.5)
        books = rlm.get("books", 0)
        
        if move >= 0.3 and books >= 2 and (public_pct >= 0.6 or public_pct <= 0.4):
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"move_pp": move, "public_pct": public_pct, "books": books, "reason": "rlm_authenticated"}
            )
        return None


class SharpDivergenceAtomicSignal(Signal):
    """Sharp book divergence - Pinnacle/Circa diverge from public books."""
    
    name = "sharp_divergence_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.22
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        div = game.get("sharp_divergence", {})
        if not div:
            return None
        
        div_pp = div.get("divergence_pp", 0)
        books = div.get("sharp_books", 0)
        
        if div.get("divergence") >= 0.15 and books >= 2:
            return SignalResult(
                name=self.name,
                value=0.08,
                metadata={"divergence_pp": div.get("divergence_pp", 0), "sharp_books": books, "reason": "sharp_divergence"}
            )
        return None


class LineFreezeAtomicSignal(Signal):
    """Atomic line freeze - book holds line while market moves."""
    
    name = "line_freeze_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.20
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        freeze = game.get("line_freeze", {})
        if not freeze:
            return None
        
        freeze_books = freeze.get("books", [])
        market_move = freeze.get("market_move", 0)
        
        if len(freeze_books) >= 3 and abs(market_move) >= 0.5:
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"freeze_books": freeze_books, "market_move": market_move, "reason": "stale_line_opportunity"}
            )
        return None


class ConsensusFadeAtomicSignal(Signal):
    """Atomic consensus fade - public >80% on one side."""
    
    name = "consensus_fade_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["public_pct"]
    weight = 0.15
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pct = game.get("public_pct", 0.5)
        if pct >= 0.80 or pct <= 0.20:
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"public_pct": pct, "reason": "consensus_fade"}
            )
        return None


class MoneyTicketSplitAtomicSignal(Signal):
    """Atomic money vs ticket split - >=15pp divergence = sharp money."""
    
    name = "money_ticket_split_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = ["money_pct", "ticket_pct"]
    weight = 0.20
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        money = game.get("money_pct", 0.5)
        ticket = game.get("ticket_pct", 0.5)
        div = abs(money - ticket)
        
        if div >= 0.15:
            sharp_side = "money" if money > ticket else "ticket"
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"money_pct": money, "ticket_pct": ticket, "divergence": div, "sharp_side": sharp_side, "reason": "sharp_money_authenticated"}
            )
        return None


class OddsOutlierAtomicSignal(Signal):
    """Single book outlier - one book significantly off consensus."""
    
    name = "odds_outlier_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.18
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        outlier = game.get("odds_outlier", {})
        if not outlier:
            return None
        
        book = outlier.get("book", "")
        diff = outlier.get("diff_from_consensus", 0)
        
        if abs(diff) >= 0.8:  # 80 cents difference
            return SignalResult(
                name=self.name,
                value=0.06,
                metadata={"book": book, "diff": diff, "reason": "odds_outlier_exploit"}
            )
        return None


class StaleLineAtomicSignal(Signal):
    """Atomic stale line - book >5min behind consensus."""
    
    name = "stale_line_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.20
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        stale = game.get("stale_line", {})
        if not stale:
            return None
        
        book = stale.get("book", "")
        age = stale.get("age_min", 0)
        
        if age >= 5:
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"book": book, "age_min": age, "reason": "stale_line_exploit"}
            )
        return None


class KillerCrossAtomicSignal(Signal):
    """Atomic killer cross - divergence then snap-back pattern."""
    
    name = "killer_cross_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = []
    weight = 0.18
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        kc = game.get("killer_cross", {})
        if kc.get("detected"):
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"reason": "killer_cross_pattern"}
            )
        return None


# ============================================================
# DERIVATIVE / PROPS ATOMIC SIGNALS
# ============================================================

class PropVsGameLineAtomicSignal(Signal):
    """Correlation between player props and game lines."""
    
    name = "prop_vs_game_line_atomic"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_props"]
    required_data = ["game_total", "prop_line", "prop_side"]
    weight = 0.15
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        gtotal = game.get("game_total", 0)
        pline = game.get("prop_line", 0)
        side = str(game.get("prop_side", "")).lower()
        
        if gtotal and game.get("prop_line"):
            if "over" in side and gtotal >= 230:
                return SignalResult(
                    name=self.name,
                    value=0.04,
                    metadata={"game_total": gtotal, "prop_line": pline, "reason": "high_total_prop_over_correlation"}
                )
        return None


class AltLineArbAtomicSignal(Signal):
    """Key number alt line arbitrage (3, 7, 10 NFL; 1, 2, 3 NBA)."""
    
    name = "alt_line_arb_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab"]
    markets = ["alt_spreads", "alt_totals"]
    required_data = ["alt_lines", "key_numbers"]
    weight = 0.18
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        alt = game.get("alt_lines", {})
        keys = game.get("key_numbers", [])
        
        if alt and keys:
            for k in keys:
                if k in alt and abs(alt[k] - k) <= 0.5:
                    return SignalResult(
                        name=self.name,
                        value=0.06,
                        metadata={"key_number": k, "alt_line": alt[k], "reason": "key_number_alt_line_value"}
                    )
        return None


class FavoriteLongshotBiasAtomicSignal(Signal):
    """Favorite-longshot bias adjustment per market."""
    
    name = "fl_bias_adjustment_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb",
              "soccer_epl", "mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["h2h", "spreads", "totals", "player_props"]
    required_data = ["implied_prob", "market_type"]
    weight = 0.12
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        imp = game.get("implied_prob", 0.5)
        mkt = game.get("market_type", "")
        
        if imp <= 0.30:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"implied_prob": imp, "market": mkt, "reason": "longshot_overpriced"}
            )
        elif imp >= 0.75:
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"implied_prob": imp, "market": mkt, "reason": "favorite_underpriced"}
            )
        return None


class PropVsGameLineAtomicSignal(Signal):
    """Correlation between player props and game lines."""
    
    name = "prop_vs_game_line_atomic"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_props"]
    required_data = ["game_total", "prop_line", "prop_side"]
    weight = 0.15
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        gtotal = game.get("game_total", 0)
        pline = game.get("prop_line", 0)
        side = str(game.get("prop_side", "")).lower()
        
        if gtotal and game.get("prop_line"):
            if "over" in side and gtotal >= 230:
                return SignalResult(
                    name=self.name,
                    value=0.04,
                    metadata={"game_total": gtotal, "prop_line": pline, "reason": "high_total_prop_over_correlation"}
                )
        return None


class AltLineArbAtomicSignal(Signal):
    """Key number alt line arbitrage (3, 7, 10 NFL; 1, 2, 3 NBA)."""
    
    name = "alt_line_arb_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab"]
    markets = ["alt_spreads", "alt_totals"]
    required_data = ["alt_lines", "key_numbers"]
    weight = 0.18
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        alt = game.get("alt_lines", {})
        keys = game.get("key_numbers", [])
        
        if alt and keys:
            for k in keys:
                if k in alt and abs(alt[k] - k) <= 0.5:
                    return SignalResult(
                        name=self.name,
                        value=0.06,
                        metadata={"key_number": k, "alt_line": alt[k], "reason": "key_number_alt_line_value"}
                    )
        return None


class FavoriteLongshotBiasAtomicSignal(Signal):
    """Favorite-longshot bias adjustment per market."""
    
    name = "fl_bias_adjustment_atomic"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb",
              "soccer_epl", "mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["h2h", "spreads", "totals", "player_props"]
    required_data = ["implied_prob", "market_type"]
    weight = 0.12
    category = "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        imp = game.get("implied_prob", 0.5)
        mkt = game.get("market_type", "")
        
        if imp <= 0.30:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"implied_prob": imp, "market": mkt, "reason": "longshot_overpriced"}
            )
        elif imp >= 0.75:
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"implied_prob": imp, "market": mkt, "reason": "favorite_underpriced"}
            )
        return None

class RestAsymmetrySignal(Signal):
    """Rest day asymmetry - team has more rest than opponent."""
    
    name = "rest_asymmetry"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", 
              "icehockey_nhl", "basketball_ncaab", "basketball_wnba", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["rest_days", "opp_rest_days"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rd = game.get("rest_days", 1) or 1
        ord_ = game.get("opp_rest_days", 1) or 1
        diff = rd - ord_
        if diff >= 2:
            return SignalResult(
                name=self.name,
                value=0.04 * min(diff, 4),
                metadata={"rest_days": rd, "opp_rest_days": ord_, "diff": diff, "reason": "rest_advantage"}
            )
        elif diff <= -2:
            return SignalResult(
                name=self.name,
                value=-0.04 * min(abs(diff), 4),
                metadata={"rest_days": rd, "opp_rest_days": ord_, "diff": diff, "reason": "rest_disadvantage"}
            )
        return None


class TravelDistanceSignal(Signal):
    """Travel distance impact - cross-country trips with timezone changes."""
    
    name = "travel_distance"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["travel_distance_miles", "timezone_change"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        dist = game.get("travel_distance_miles", 0)
        tz_change = game.get("timezone_change", 0)
        if dist >= 2000 and tz_change >= 2:
            return SignalResult(
                name=self.name,
                value=-0.05,
                metadata={"distance": dist, "tz_change": tz_change, "reason": "cross_country_travel_fatigue"}
            )
        elif dist >= 1000 and tz_change >= 1:
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"distance": dist, "tz_change": tz_change, "reason": "long_travel_fatigue"}
            )
        return None


class BackToBackSignal(Signal):
    """Back-to-back games (0 days rest)."""
    
    name = "back_to_back"
    sports = ["basketball_nba", "americanfootball_nfl", "icehockey_nhl", 
              "basketball_ncaab", "basketball_wnba"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["rest_days"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        rd = game.get("rest_days", 1) or 1
        if rd == 0:
            ord_ = game.get("opp_rest_days", 1) or 1
            if ord_ > 0:
                return SignalResult(
                    name=self.name,
                    value=-0.08,
                    metadata={"rest_days": rd, "opp_rest_days": ord_, "reason": "b2b_vs_rested"}
                )
            else:
                return SignalResult(
                    name=self.name,
                    value=-0.04,
                    metadata={"rest_days": rd, "opp_rest_days": ord_, "reason": "b2b_both"}
                )
        return None


class ScheduleClusterSignal(Signal):
    """Dense schedule clusters (3-in-4, 4-in-5, 5-in-7)."""
    
    name = "schedule_cluster"
    sports = ["basketball_nba", "americanfootball_nfl", "icehockey_nhl", 
              "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals", "player_props"]
    required_data = ["schedule_density"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        density = game.get("schedule_density", "")
        penalties = {
            "3in4": -0.03,
            "4in5": -0.05,
            "5in7": -0.07,
            "6in9": -0.09,
            "7in10": -0.11,
        }
        if density in penalties:
            return SignalResult(
                name=self.name,
                value=penalties[density],
                metadata={"density": density, "reason": "schedule_fatigue"}
            )
        return None


class LongRoadTripSignal(Signal):
    """Extended road trips (5+ games away)."""
    
    name = "long_road_trip"
    sports = ["basketball_nba", "americanfootball_nfl", "icehockey_nhl", 
              "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["road_trip_length"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        length = game.get("road_trip_length", 0)
        if length >= 7:
            return SignalResult(
                name=self.name,
                value=-0.06,
                metadata={"road_trip_length": length, "reason": "extended_road_trip_fatigue"}
            )
        elif length >= 5:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"road_trip_length": length, "reason": "long_road_trip_fatigue"}
            )
        return None


class HomeStandSignal(Signal):
    """Extended home stands (5+ games home)."""
    
    name = "home_stand"
    sports = ["basketball_nba", "americanfootball_nfl", "icehockey_nhl", 
              "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "h2h", "totals"]
    required_data = ["home_stand_length"]
    weight = 0.06
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        length = game.get("home_stand_length", 0)
        if length >= 5:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"home_stand_length": length, "reason": "home_stand_advantage"}
            )
        return None


# ============================================================
# MARKET MICROSTRUCTURE SIGNALS
# ============================================================

class LineFreezeSignal(Signal):
    """Book holds line while market moves - stale line opportunity."""
    
    name = "line_freeze"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = []
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        freeze_books = game.get("line_freeze_books", [])
        market_move = game.get("market_move", 0)
        if len(freeze_books) >= 3 and abs(market_move) >= 0.5:
            return SignalResult(
                name=self.name,
                value=0.06,
                metadata={"freeze_books": freeze_books, "market_move": market_move, "reason": "stale_line_opportunity"}
            )
        return None


class StaleLineDetectorSignal(Signal):
    """Book >5min behind consensus - stale line."""
    
    name = "stale_line_detector"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h", "player_props"]
    required_data = []
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        stale_books = game.get("stale_books", [])
        odds_age = game.get("odds_age_min", 0)
        if len(stale_books) >= 1 and odds_age >= 5:
            return SignalResult(
                name=self.name,
                value=0.08,
                metadata={"stale_books": stale_books, "odds_age_min": odds_age, "reason": "stale_line_exploit"}
            )
        return None


class KillerCrossSignal(Signal):
    """Divergence then snap-back - killer cross pattern."""
    
    name = "killer_cross"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = []
    weight = 0.18
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("killer_cross_detected"):
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"reason": "killer_cross_pattern"}
            )
        return None


class SharpDivergenceSignal(Signal):
    """Sharp books (Pinnacle/Circa) diverge from public books."""
    
    name = "sharp_divergence"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = []
    weight = 0.22
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        div = game.get("sharp_divergence_pp", 0)
        if div >= 0.15:
            return SignalResult(
                name=self.name,
                value=0.08,
                metadata={"sharp_divergence_pp": div, "reason": "sharp_divergence_authenticated"}
            )
        elif div >= 0.10:
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"sharp_divergence_pp": div, "reason": "sharp_divergence_moderate"}
            )
        return None


class ConsensusFadeSignal(Signal):
    """Public consensus >80% on one side - fade."""
    
    name = "consensus_fade"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["public_pct"]
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pct = game.get("public_pct", 0.5)
        if pct >= 0.80 or pct <= 0.20:
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"public_pct": pct, "reason": "consensus_fade_triggered"}
            )
        return None


class MoneyVsTicketSplitSignal(Signal):
    """Money % vs Ticket % divergence >=15pp = sharp money."""
    
    name = "money_ticket_split"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "h2h"]
    required_data = ["money_pct", "ticket_pct"]
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        money = game.get("money_pct", 0.5)
        ticket = game.get("ticket_pct", 0.5)
        div = abs(money - ticket)
        if div >= 0.15:
            sharp_side = "money" if money > ticket else "ticket"
            return SignalResult(
                name=self.name,
                value=0.07,
                metadata={"money_pct": money, "ticket_pct": ticket, "divergence": div, "sharp_side": sharp_side, "reason": "sharp_money_authenticated"}
            )
        return None


# ============================================================
# INJURY / REPLACEMENT SIGNALS
# ============================================================

class NextManUpSignal(Signal):
    """Replacement player usage bump when starter out."""
    
    name = "next_man_up"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_props", "spreads", "totals"]
    required_data = []
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        if game.get("starter_out") and game.get("replacement_player"):
            pos = game.get("replacement_position", "")
            bump = {
                "QB": 0.08, "RB": 0.06, "WR": 0.05, "TE": 0.04,
                "PG": 0.07, "SG": 0.05, "SF": 0.04, "PF": 0.04, "C": 0.03,
                "G": 0.06, "D": 0.04, "F": 0.05,
                "SP": 0.05, "RP": 0.04,
            }.get(pos, 0.03)
            return SignalResult(
                name=self.name,
                value=bump,
                metadata={"position": pos, "reason": "next_man_up_usage_bump"}
            )
        return None


class InjuryClusterSignal(Signal):
    """Multiple injuries at same position - depth decimated."""
    
    name = "injury_cluster"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["spreads", "totals", "player_props"]
    required_data = []
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        pos = game.get("injury_cluster_position", "")
        count = game.get("injury_cluster_count", 0)
        if count >= 3:
            return SignalResult(
                name=self.name,
                value=-0.08,
                metadata={"position": pos, "count": count, "reason": "injury_cluster_depth_decimated"}
            )
        elif count >= 2:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"position": pos, "count": count, "reason": "injury_cluster_thin_depth"}
            )
        return None


class LineupConfirmationSignal(Signal):
    """NBA starters confirmed / NFL inactives - late-breaking edge."""
    
    name = "lineup_confirmation"
    sports = ["basketball_nba", "americanfootball_nfl"]
    markets = ["spreads", "totals", "player_props"]
    required_data = []
    weight = 0.20
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # NBA starters confirmed
        nba_starters = game.get("nba_starters") or ctx.get("nba_starters") or {}
        if nba_starters:
            # Check if key starters are confirmed (not ruled out)
            confirmed_starters = sum(1 for v in nba_starters.values() if v.get("confirmed", False))
            if confirmed_starters >= 5:
                return SignalResult(
                    name=self.name,
                    value=0.03,
                    metadata={"confirmed_starters": confirmed_starters, "reason": "nba_starters_confirmed"}
                )
        
        # NFL inactives
        nfl_inactives = game.get("nfl_inactives") or ctx.get("nfl_inactives") or {}
        if nfl_inactives:
            # Check for key player inactives (QB, WR1, DE, CB)
            key_inactive = False
            for team, players in nfl_inactives.items():
                for p in players:
                    pl = p.lower()
                    if any(kw in pl for kw in ["qb", "quarterback", "wr1", "de ", "cb ", "edge", "lt "]):
                        key_inactive = True
                        break
            if key_inactive:
                return SignalResult(
                    name=self.name,
                    value=-0.05,
                    metadata={"reason": "nfl_key_player_inactive"}
                )
            elif nfl_inactives:
                # Any inactives = roster clarity
                return SignalResult(
                    name=self.name,
                    value=0.02,
                    metadata={"reason": "nfl_inactives_released"}
                )
        return None


# ============================================================
# WEATHER MICRO SIGNALS
# ============================================================

class WindDirectionSignal(Signal):
    """Wind direction impact (in/out at baseball parks)."""
    
    name = "wind_direction"
    sports = ["baseball_mlb"]
    markets = ["totals", "player_props"]
    required_data = []
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        wind = game.get("wind_mph", 0)
        direction = game.get("wind_direction", "")
        park = game.get("park_id", "")
        if wind >= 10 and direction in ("out", "blowing_out"):
            return SignalResult(
                name=self.name,
                value=0.05,
                metadata={"wind_mph": wind, "direction": direction, "park": park, "reason": "wind_blowing_out_hr_boost"}
            )
        elif wind >= 15 and direction in ("in", "blowing_in"):
            return SignalResult(
                name=self.name,
                value=-0.05,
                metadata={"wind_mph": wind, "direction": direction, "park": park, "reason": "wind_blowing_in_hr_suppression"}
            )
        return None


class PrecipitationSignal(Signal):
    """Rain/snow impact on totals and passing."""
    
    name = "precipitation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb"]
    markets = ["totals", "player_props"]
    required_data = []
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        precip = game.get("precipitation_inches", 0)
        ptype = game.get("precipitation_type", "")
        if precip >= 0.1:
            penalty = 0.03
            if ptype == "snow":
                penalty += 0.02
            if precip >= 0.5:
                penalty += 0.04
            return SignalResult(
                name=self.name,
                value=-penalty,
                metadata={"precipitation_inches": precip, "type": ptype, "reason": "precipitation_under_boost"}
            )
        return None


# ============================================================
# REFEREE / UMPIRE SIGNALS
# ============================================================

class UmpireStrikeZoneSignal(Signal):
    """Umpire strike zone tendency (high/low K%)."""
    
    name = "umpire_strike_zone"
    sports = ["baseball_mlb"]
    markets = ["totals", "player_props"]
    required_data = ["umpire_k_rate", "league_avg_k_rate"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        ump_k = game.get("umpire_k_rate", 0)
        league_k = game.get("league_avg_k_rate", 0)
        if ump_k and league_k:
            diff = ump_k - league_k
            if abs(diff) >= 0.02:
                return SignalResult(
                    name=self.name,
                    value=0.03 if diff > 0 else -0.03,
                    metadata={"umpire_k_rate": ump_k, "league_avg": league_k, "diff": diff, "reason": "umpire_strike_zone_tendency"}
                )
        return None


class RefereeCardRateSignal(Signal):
    """Soccer referee card rate (strict/lenient)."""
    
    name = "referee_card_rate"
    sports = ["soccer_epl", "soccer_uefa_champs_league", "soccer_uefa_europa_league",
              "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a",
              "soccer_france_ligue_one", "soccer_usa_mls"]
    markets = ["totals", "player_props"]
    required_data = ["ref_card_rate", "league_avg_card_rate"]
    weight = 0.10
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        ref_rate = game.get("ref_card_rate", 1.0)
        league_avg = game.get("league_avg_card_rate", 1.0)
        if ref_rate > 1.15:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"ref_card_rate": ref_rate, "league_avg": league_avg, "reason": "strict_referee_more_cards"}
            )
        elif ref_rate < 0.85:
            return SignalResult(
                name=self.name,
                value=-0.02,
                metadata={"ref_card_rate": ref_rate, "league_avg": league_avg, "reason": "lenient_referee_fewer_cards"}
            )
        return None


class CrewTendencySignal(Signal):
    """Referee crew tendencies (home/away bias, pace)."""
    
    name = "crew_tendency"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "icehockey_nhl", "basketball_ncaab"]
    markets = ["spreads", "totals"]
    required_data = ["crew_id", "crew_home_bias", "crew_pace"]
    weight = 0.08
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        bias = game.get("crew_home_bias", 0)
        pace = game.get("crew_pace", 0)
        if abs(bias) >= 0.03:
            return SignalResult(
                name=self.name,
                value=bias * 0.5,
                metadata={"crew_home_bias": bias, "reason": "crew_home_bias"}
            )
        if pace >= 0.05:
            return SignalResult(
                name=self.name,
                value=0.03,
                metadata={"crew_pace": pace, "reason": "crew_fast_pace"}
            )
        elif pace <= -0.05:
            return SignalResult(
                name=self.name,
                value=-0.03,
                metadata={"crew_pace": pace, "reason": "crew_slow_pace"}
            )
        return None


# ============================================================
# DERIVATIVES / PROPS SIGNALS
# ============================================================

class PlayerPropVsGameLineSignal(Signal):
    """Correlation between player props and game lines."""
    
    name = "prop_vs_game_line"
    sports = ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf", 
              "icehockey_nhl", "basketball_ncaab", "baseball_mlb"]
    markets = ["player_props"]
    required_data = []
    weight = 0.15
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        gtotal = game.get("game_total", 0)
        pline = game.get("prop_line", 0)
        pmarket = game.get("prop_market", "")
        try:
            gtotal_f = float(gtotal) if gtotal is not None else None
        except (TypeError, ValueError):
            gtotal_f = None
        if gtotal_f is not None and pline:
            if "over" in str(game.get("prop_side", "")).lower():
                if gtotal_f >= 230 and "nba" in game.get("sport", ""):
                    return SignalResult(
                        name=self.name,
                        value=0.04,
                        metadata={"game_total": gtotal, "prop_line": pline, "reason": "high_total_prop_over_correlation"}
                    )
        return None


class AltLineArbitrageSignal(Signal):
    """Key number alt line arbitrage (3, 7, 10 NFL; 1, 2, 3 NBA)."""
    
    name = "alt_line_arb"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab"]
    markets = ["alt_spreads", "alt_totals"]
    required_data = []
    weight = 0.18
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        alt = game.get("alt_lines", {})
        keys = game.get("key_numbers", [])
        if alt and keys:
            for k in keys:
                if k in alt and abs(alt[k] - k) <= 0.5:
                    return SignalResult(
                        name=self.name,
                        value=0.06,
                        metadata={"key_number": k, "alt_line": alt[k], "reason": "key_number_alt_line_value"}
                    )
        return None


class FavoriteLongshotBiasSignal(Signal):
    """Favorite-longshot bias adjustment per market."""
    
    name = "fl_bias_adjustment"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb",
              "soccer_epl", "mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["h2h", "spreads", "totals", "player_props"]
    required_data = ["implied_prob", "market_type"]
    weight = 0.12
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        imp = game.get("implied_prob", 0.5)
        mkt = game.get("market_type", "")
        if imp <= 0.30:
            return SignalResult(
                name=self.name,
                value=-0.04,
                metadata={"implied_prob": imp, "market": mkt, "reason": "longshot_overpriced"}
            )
        elif imp >= 0.75:
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"implied_prob": imp, "market": mkt, "reason": "favorite_underpriced"}
            )
        return None


# ============================================================
# ADVANCED SIGNALS
# ============================================================

# ============================================================
# 1. STEAM / RLM DETECTOR (Real-time)
# ============================================================

class SteamMoveSignal(Signal):
    """Detects synchronized line moves across 3+ books within 5 minutes.
    
    Now supports player props in addition to traditional markets.
    Enhanced with acceleration and volume requirements.
    """
    name = "steam_move"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
    weight = 0.25
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    # Thresholds
    MIN_BOOKS = 3
    TIME_WINDOW_MIN = 5
    MIN_LINE_MOVE = 0.5  # points
    MIN_ACCELERATION = 0.1  # points/min^2 minimum acceleration
    MIN_VOLUME_BOOKS = 2    # minimum books showing volume
    
    def __init__(self):
        self._move_history = {}  # (sport, market, outcome) -> list of (timestamp, book, line)
        self._alerts = []
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # This signal is event-driven, not per-game
        return None
    
    def process_line_move(self, sport: str, market: str, outcome: str, book: str, 
                          old_line: float, new_line: float, timestamp: datetime, volume: float = None):
        """Call this when a line move is detected.
        
        Args:
            volume: Optional volume/bet count for this book's move
        """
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
            "direction": 1 if new_line > old_line else -1,
            "volume": volume
        })
        
        # Clean old entries
        cutoff = now - timedelta(minutes=self.TIME_WINDOW_MIN)
        self._move_history[key] = [
            m for m in self._move_history[key] 
            if m["timestamp"] > cutoff
        ]
        
        # Check for steam with acceleration and volume requirements
        moves = self._move_history[key]
        if len(moves) >= self.MIN_BOOKS:
            # Check if same direction
            directions = [m["direction"] for m in moves]
            if all(d == directions[0] for d in directions):
                # Calculate acceleration (rate of line movement change)
                acceleration = self._calculate_acceleration(moves)
                
                # Check volume - count books with significant volume
                volume_books = sum(1 for m in moves if m.get("volume", 0) > 0)
                
                if acceleration >= self.MIN_ACCELERATION and volume_books >= self.MIN_VOLUME_BOOKS:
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
                            "acceleration": acceleration,
                            "volume_books": volume_books,
                            "confidence": min(len(moves) / 5.0, 1.0)
                        }
                    )
        return None
    
    def _calculate_acceleration(self, moves: list) -> float:
        """Calculate line movement acceleration (points/min^2)."""
        if len(moves) < 3:
            return 0.0
        
        # Sort by timestamp
        sorted_moves = sorted(moves, key=lambda m: m["timestamp"])
        
        # Calculate velocity changes
        velocities = []
        for i in range(1, len(sorted_moves)):
            dt = (sorted_moves[i]["timestamp"] - sorted_moves[i-1]["timestamp"]).total_seconds() / 60.0
            if dt > 0:
                dv = sorted_moves[i]["new_line"] - sorted_moves[i-1]["new_line"]
                velocities.append(dv / dt)
        
        if len(velocities) < 2:
            return 0.0
        
        # Acceleration = rate of velocity change
        accelerations = []
        for i in range(1, len(velocities)):
            accelerations.append(abs(velocities[i] - velocities[i-1]))
        
        return max(accelerations) if accelerations else 0.0


class RLMDetectorSignal(Signal):
    """Detects Reverse Line Movement.
    
    Now supports player props in addition to traditional markets.
    """
    name = "rlm_detector"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "moneylines", "player_props", "player_props_sgp"]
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
    """Computes correlation adjustments for Same-Game Parlays with regime-conditional matrices."""
    
    name = "prop_correlation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb",
              "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
              "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls", "soccer_uefa_champs_league",
              "mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.15
    required_data = ["market", "player"]
    
    @property
    def category(self) -> str:
        return "matchup"
    
    # Base correlation rules (used as default/low-vol regime)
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
        "americanfootball_ncaaf": {
            ("player_pass_yards", "player_pass_tds"): 0.70,
            ("player_pass_yards", "player_pass_completions"): 0.80,
            ("player_pass_yards", "player_pass_attempts"): 0.55,
            ("player_pass_tds", "player_pass_interceptions"): -0.25,
            ("player_rush_yards", "player_rush_attempts"): 0.80,
            ("player_rush_yards", "player_rush_tds"): 0.40,
            ("player_rush_yards", "player_receiving_yards"): -0.20,
            ("player_receiving_yards", "player_receptions"): 0.65,
            ("player_receiving_yards", "player_receiving_tds"): 0.45,
            ("player_receptions", "player_receiving_tds"): 0.50,
            ("player_pass_yards", "game_total"): 0.35,
            ("player_rush_yards", "game_total"): 0.15,
            ("player_pass_yards", "game_spread"): 0.25,
            ("player_rush_yards", "player_pass_yards"): -0.30,
            ("player_rush_attempts", "player_pass_attempts"): -0.45,
        },
        "basketball_ncaab": {
            ("player_points", "player_assists"): 0.30,
            ("player_points", "player_rebounds"): 0.12,
            ("player_assists", "player_rebounds"): 0.08,
            ("player_points", "player_threes"): 0.35,
            ("player_assists", "player_turnovers"): 0.25,
            ("team_points", "player_points"): 0.55,
            ("team_points", "player_assists"): 0.40,
            ("team_rebounds", "player_rebounds"): 0.50,
            ("player_points", "player_turnovers"): -0.12,
            ("player_minutes", "player_turnovers"): 0.20,
        },
        "soccer_epl": {
            ("player_shots", "player_goals"): 0.45,
            ("player_shots_on_target", "player_goals"): 0.65,
            ("player_assists", "player_goals"): 0.40,
            ("player_shots", "player_shots_on_target"): 0.70,
            ("player_fouls", "player_cards"): 0.50,
            ("player_shots", "player_assists"): 0.25,
            ("player_goals", "game_total"): 0.55,
            ("player_shots", "game_total"): 0.30,
        },
        "soccer_spain_la_liga": {
            ("player_shots", "player_goals"): 0.42,
            ("player_shots_on_target", "player_goals"): 0.62,
            ("player_assists", "player_goals"): 0.38,
            ("player_shots", "player_shots_on_target"): 0.68,
            ("player_fouls", "player_cards"): 0.48,
            ("player_shots", "player_assists"): 0.23,
            ("player_goals", "game_total"): 0.52,
            ("player_shots", "game_total"): 0.28,
        },
        "soccer_germany_bundesliga": {
            ("player_shots", "player_goals"): 0.48,
            ("player_shots_on_target", "player_goals"): 0.68,
            ("player_assists", "player_goals"): 0.42,
            ("player_shots", "player_shots_on_target"): 0.72,
            ("player_fouls", "player_cards"): 0.52,
            ("player_shots", "player_assists"): 0.27,
            ("player_goals", "game_total"): 0.58,
            ("player_shots", "game_total"): 0.32,
        },
        "soccer_italy_serie_a": {
            ("player_shots", "player_goals"): 0.40,
            ("player_shots_on_target", "player_goals"): 0.60,
            ("player_assists", "player_goals"): 0.35,
            ("player_shots", "player_shots_on_target"): 0.65,
            ("player_fouls", "player_cards"): 0.45,
            ("player_shots", "player_assists"): 0.20,
            ("player_goals", "game_total"): 0.50,
            ("player_shots", "game_total"): 0.25,
        },
        "soccer_france_ligue_one": {
            ("player_shots", "player_goals"): 0.43,
            ("player_shots_on_target", "player_goals"): 0.63,
            ("player_assists", "player_goals"): 0.38,
            ("player_shots", "player_shots_on_target"): 0.68,
            ("player_fouls", "player_cards"): 0.48,
            ("player_shots", "player_assists"): 0.23,
            ("player_goals", "game_total"): 0.53,
            ("player_shots", "game_total"): 0.28,
        },
        "soccer_usa_mls": {
            ("player_shots", "player_goals"): 0.45,
            ("player_shots_on_target", "player_goals"): 0.65,
            ("player_assists", "player_goals"): 0.40,
            ("player_shots", "player_shots_on_target"): 0.70,
            ("player_fouls", "player_cards"): 0.50,
            ("player_shots", "player_assists"): 0.25,
            ("player_goals", "game_total"): 0.55,
            ("player_shots", "game_total"): 0.30,
        },
        "soccer_uefa_champs_league": {
            ("player_shots", "player_goals"): 0.48,
            ("player_shots_on_target", "player_goals"): 0.68,
            ("player_assists", "player_goals"): 0.42,
            ("player_shots", "player_shots_on_target"): 0.72,
            ("player_fouls", "player_cards"): 0.52,
            ("player_shots", "player_assists"): 0.27,
            ("player_goals", "game_total"): 0.58,
            ("player_shots", "game_total"): 0.32,
        },
        "mma_mixed_martial_arts": {
            ("player_significant_strikes", "player_takedowns"): -0.15,
            ("player_significant_strikes", "player_knockdowns"): 0.25,
            ("player_takedowns", "player_knockdowns"): -0.10,
        },
        "boxing_boxing": {
            ("player_significant_strikes", "player_knockdowns"): 0.30,
            ("player_significant_strikes", "player_takedowns"): -0.10,
        },
    }
    
    # High-vol regime correlations (increased magnitudes)
    HIGH_VOL_CORRELATION_RULES = {
        "americanfootball_nfl": {
            ("player_pass_yards", "player_pass_tds"): 0.85,
            ("player_pass_yards", "player_pass_completions"): 0.90,
            ("player_pass_yards", "player_pass_attempts"): 0.70,
            ("player_pass_tds", "player_pass_interceptions"): -0.40,
            ("player_rush_yards", "player_rush_attempts"): 0.90,
            ("player_rush_yards", "player_rush_tds"): 0.55,
            ("player_rush_yards", "player_receiving_yards"): -0.35,
            ("player_receiving_yards", "player_receptions"): 0.80,
            ("player_receiving_yards", "player_receiving_tds"): 0.60,
            ("player_receptions", "player_receiving_tds"): 0.65,
            ("player_pass_yards", "game_total"): 0.50,
            ("player_rush_yards", "game_total"): 0.30,
            ("player_pass_yards", "game_spread"): 0.40,
            ("player_rush_yards", "player_pass_yards"): -0.45,
            ("player_rush_attempts", "player_pass_attempts"): -0.60,
        },
        "basketball_nba": {
            ("player_points", "player_assists"): 0.45,
            ("player_points", "player_rebounds"): 0.25,
            ("player_assists", "player_rebounds"): 0.20,
            ("player_points", "player_threes"): 0.50,
            ("player_assists", "player_turnovers"): 0.40,
            ("team_points", "player_points"): 0.70,
            ("team_points", "player_assists"): 0.55,
            ("team_rebounds", "player_rebounds"): 0.65,
            ("player_points", "player_turnovers"): -0.25,
            ("player_minutes", "player_turnovers"): 0.35,
        },
        "icehockey_nhl": {
            ("player_goals", "player_shots_on_goal"): 0.65,
            ("player_assists", "player_points"): 0.85,
            ("player_goals", "player_points"): 0.90,
            ("goalie_saves", "opponent_shots_on_goal"): 0.80,
            ("player_goals", "player_shots"): 0.70,
            ("player_assists", "player_shots"): 0.40,
        },
        "americanfootball_ncaaf": {
            ("player_pass_yards", "player_pass_tds"): 0.80,
            ("player_pass_yards", "player_pass_completions"): 0.90,
            ("player_pass_yards", "player_pass_attempts"): 0.65,
            ("player_pass_tds", "player_pass_interceptions"): -0.35,
            ("player_rush_yards", "player_rush_attempts"): 0.90,
            ("player_rush_yards", "player_rush_tds"): 0.50,
            ("player_rush_yards", "player_receiving_yards"): -0.30,
            ("player_receiving_yards", "player_receptions"): 0.75,
            ("player_receiving_yards", "player_receiving_tds"): 0.55,
            ("player_receptions", "player_receiving_tds"): 0.60,
            ("player_pass_yards", "game_total"): 0.45,
            ("player_rush_yards", "game_total"): 0.25,
            ("player_pass_yards", "game_spread"): 0.35,
            ("player_rush_yards", "player_pass_yards"): -0.40,
            ("player_rush_attempts", "player_pass_attempts"): -0.55,
        },
        "basketball_ncaab": {
            ("player_points", "player_assists"): 0.40,
            ("player_points", "player_rebounds"): 0.22,
            ("player_assists", "player_rebounds"): 0.18,
            ("player_points", "player_threes"): 0.45,
            ("player_assists", "player_turnovers"): 0.35,
            ("team_points", "player_points"): 0.65,
            ("team_points", "player_assists"): 0.50,
            ("team_rebounds", "player_rebounds"): 0.60,
            ("player_points", "player_turnovers"): -0.22,
            ("player_minutes", "player_turnovers"): 0.30,
        },
        "soccer_epl": {
            ("player_shots", "player_goals"): 0.55,
            ("player_shots_on_target", "player_goals"): 0.75,
            ("player_assists", "player_goals"): 0.50,
            ("player_shots", "player_shots_on_target"): 0.80,
            ("player_fouls", "player_cards"): 0.60,
            ("player_shots", "player_assists"): 0.35,
            ("player_goals", "game_total"): 0.65,
            ("player_shots", "game_total"): 0.40,
        },
        "soccer_spain_la_liga": {
            ("player_shots", "player_goals"): 0.52,
            ("player_shots_on_target", "player_goals"): 0.72,
            ("player_assists", "player_goals"): 0.48,
            ("player_shots", "player_shots_on_target"): 0.78,
            ("player_fouls", "player_cards"): 0.58,
            ("player_shots", "player_assists"): 0.33,
            ("player_goals", "game_total"): 0.62,
            ("player_shots", "game_total"): 0.38,
        },
        "soccer_germany_bundesliga": {
            ("player_shots", "player_goals"): 0.58,
            ("player_shots_on_target", "player_goals"): 0.78,
            ("player_assists", "player_goals"): 0.52,
            ("player_shots", "player_shots_on_target"): 0.82,
            ("player_fouls", "player_cards"): 0.62,
            ("player_shots", "player_assists"): 0.37,
            ("player_goals", "game_total"): 0.68,
            ("player_shots", "game_total"): 0.42,
        },
        "soccer_italy_serie_a": {
            ("player_shots", "player_goals"): 0.50,
            ("player_shots_on_target", "player_goals"): 0.70,
            ("player_assists", "player_goals"): 0.45,
            ("player_shots", "player_shots_on_target"): 0.75,
            ("player_fouls", "player_cards"): 0.55,
            ("player_shots", "player_assists"): 0.30,
            ("player_goals", "game_total"): 0.60,
            ("player_shots", "game_total"): 0.35,
        },
        "soccer_france_ligue_one": {
            ("player_shots", "player_goals"): 0.53,
            ("player_shots_on_target", "player_goals"): 0.73,
            ("player_assists", "player_goals"): 0.48,
            ("player_shots", "player_shots_on_target"): 0.78,
            ("player_fouls", "player_cards"): 0.58,
            ("player_shots", "player_assists"): 0.33,
            ("player_goals", "game_total"): 0.63,
            ("player_shots", "game_total"): 0.38,
        },
        "soccer_usa_mls": {
            ("player_shots", "player_goals"): 0.55,
            ("player_shots_on_target", "player_goals"): 0.75,
            ("player_assists", "player_goals"): 0.50,
            ("player_shots", "player_shots_on_target"): 0.80,
            ("player_fouls", "player_cards"): 0.60,
            ("player_shots", "player_assists"): 0.35,
            ("player_goals", "game_total"): 0.65,
            ("player_shots", "game_total"): 0.40,
        },
        "soccer_uefa_champs_league": {
            ("player_shots", "player_goals"): 0.58,
            ("player_shots_on_target", "player_goals"): 0.78,
            ("player_assists", "player_goals"): 0.52,
            ("player_shots", "player_shots_on_target"): 0.82,
            ("player_fouls", "player_cards"): 0.62,
            ("player_shots", "player_assists"): 0.37,
            ("player_goals", "game_total"): 0.68,
            ("player_shots", "game_total"): 0.42,
        },
        "mma_mixed_martial_arts": {
            ("player_significant_strikes", "player_takedowns"): -0.20,
            ("player_significant_strikes", "player_knockdowns"): 0.35,
            ("player_takedowns", "player_knockdowns"): -0.15,
        },
        "boxing_boxing": {
            ("player_significant_strikes", "player_knockdowns"): 0.40,
            ("player_significant_strikes", "player_takedowns"): -0.15,
        },
    }
    
    # Low-vol regime correlations (decreased magnitudes)
    LOW_VOL_CORRELATION_RULES = {
        "americanfootball_nfl": {
            ("player_pass_yards", "player_pass_tds"): 0.65,
            ("player_pass_yards", "player_pass_completions"): 0.80,
            ("player_pass_yards", "player_pass_attempts"): 0.50,
            ("player_pass_tds", "player_pass_interceptions"): -0.20,
            ("player_rush_yards", "player_rush_attempts"): 0.80,
            ("player_rush_yards", "player_rush_tds"): 0.35,
            ("player_rush_yards", "player_receiving_yards"): -0.15,
            ("player_receiving_yards", "player_receptions"): 0.60,
            ("player_receiving_yards", "player_receiving_tds"): 0.40,
            ("player_receptions", "player_receiving_tds"): 0.45,
            ("player_pass_yards", "game_total"): 0.30,
            ("player_rush_yards", "game_total"): 0.15,
            ("player_pass_yards", "game_spread"): 0.20,
            ("player_rush_yards", "player_pass_yards"): -0.25,
            ("player_rush_attempts", "player_pass_attempts"): -0.40,
        },
        "basketball_nba": {
            ("player_points", "player_assists"): 0.25,
            ("player_points", "player_rebounds"): 0.10,
            ("player_assists", "player_rebounds"): 0.05,
            ("player_points", "player_threes"): 0.30,
            ("player_assists", "player_turnovers"): 0.20,
            ("team_points", "player_points"): 0.50,
            ("team_points", "player_assists"): 0.35,
            ("team_rebounds", "player_rebounds"): 0.45,
            ("player_points", "player_turnovers"): -0.10,
            ("player_minutes", "player_turnovers"): 0.15,
        },
        "icehockey_nhl": {
            ("player_goals", "player_shots_on_goal"): 0.45,
            ("player_assists", "player_points"): 0.75,
            ("player_goals", "player_points"): 0.80,
            ("goalie_saves", "opponent_shots_on_goal"): 0.60,
            ("player_goals", "player_shots"): 0.50,
            ("player_assists", "player_shots"): 0.20,
        },
        "americanfootball_ncaaf": {
            ("player_pass_yards", "player_pass_tds"): 0.60,
            ("player_pass_yards", "player_pass_completions"): 0.70,
            ("player_pass_yards", "player_pass_attempts"): 0.45,
            ("player_pass_tds", "player_pass_interceptions"): -0.15,
            ("player_rush_yards", "player_rush_attempts"): 0.70,
            ("player_rush_yards", "player_rush_tds"): 0.30,
            ("player_rush_yards", "player_receiving_yards"): -0.10,
            ("player_receiving_yards", "player_receptions"): 0.55,
            ("player_receiving_yards", "player_receiving_tds"): 0.35,
            ("player_receptions", "player_receiving_tds"): 0.40,
            ("player_pass_yards", "game_total"): 0.25,
            ("player_rush_yards", "game_total"): 0.10,
            ("player_pass_yards", "game_spread"): 0.15,
            ("player_rush_yards", "player_pass_yards"): -0.20,
            ("player_rush_attempts", "player_pass_attempts"): -0.35,
        },
        "basketball_ncaab": {
            ("player_points", "player_assists"): 0.20,
            ("player_points", "player_rebounds"): 0.08,
            ("player_assists", "player_rebounds"): 0.05,
            ("player_points", "player_threes"): 0.25,
            ("player_assists", "player_turnovers"): 0.15,
            ("team_points", "player_points"): 0.45,
            ("team_points", "player_assists"): 0.30,
            ("team_rebounds", "player_rebounds"): 0.40,
            ("player_points", "player_turnovers"): -0.08,
            ("player_minutes", "player_turnovers"): 0.15,
        },
        "soccer_epl": {
            ("player_shots", "player_goals"): 0.35,
            ("player_shots_on_target", "player_goals"): 0.55,
            ("player_assists", "player_goals"): 0.30,
            ("player_shots", "player_shots_on_target"): 0.60,
            ("player_fouls", "player_cards"): 0.40,
            ("player_shots", "player_assists"): 0.15,
            ("player_goals", "game_total"): 0.45,
            ("player_shots", "game_total"): 0.20,
        },
        "soccer_spain_la_liga": {
            ("player_shots", "player_goals"): 0.32,
            ("player_shots_on_target", "player_goals"): 0.52,
            ("player_assists", "player_goals"): 0.28,
            ("player_shots", "player_shots_on_target"): 0.58,
            ("player_fouls", "player_cards"): 0.38,
            ("player_shots", "player_assists"): 0.13,
            ("player_goals", "game_total"): 0.42,
            ("player_shots", "game_total"): 0.18,
        },
        "soccer_germany_bundesliga": {
            ("player_shots", "player_goals"): 0.38,
            ("player_shots_on_target", "player_goals"): 0.58,
            ("player_assists", "player_goals"): 0.32,
            ("player_shots", "player_shots_on_target"): 0.62,
            ("player_fouls", "player_cards"): 0.42,
            ("player_shots", "player_assists"): 0.17,
            ("player_goals", "game_total"): 0.48,
            ("player_shots", "game_total"): 0.22,
        },
        "soccer_italy_serie_a": {
            ("player_shots", "player_goals"): 0.30,
            ("player_shots_on_target", "player_goals"): 0.50,
            ("player_assists", "player_goals"): 0.25,
            ("player_shots", "player_shots_on_target"): 0.55,
            ("player_fouls", "player_cards"): 0.35,
            ("player_shots", "player_assists"): 0.10,
            ("player_goals", "game_total"): 0.40,
            ("player_shots", "game_total"): 0.15,
        },
        "soccer_france_ligue_one": {
            ("player_shots", "player_goals"): 0.33,
            ("player_shots_on_target", "player_goals"): 0.53,
            ("player_assists", "player_goals"): 0.28,
            ("player_shots", "player_shots_on_target"): 0.58,
            ("player_fouls", "player_cards"): 0.38,
            ("player_shots", "player_assists"): 0.13,
            ("player_goals", "game_total"): 0.43,
            ("player_shots", "game_total"): 0.18,
        },
        "soccer_usa_mls": {
            ("player_shots", "player_goals"): 0.35,
            ("player_shots_on_target", "player_goals"): 0.55,
            ("player_assists", "player_goals"): 0.30,
            ("player_shots", "player_shots_on_target"): 0.60,
            ("player_fouls", "player_cards"): 0.40,
            ("player_shots", "player_assists"): 0.15,
            ("player_goals", "game_total"): 0.45,
            ("player_shots", "game_total"): 0.20,
        },
        "soccer_uefa_champs_league": {
            ("player_shots", "player_goals"): 0.38,
            ("player_shots_on_target", "player_goals"): 0.58,
            ("player_assists", "player_goals"): 0.32,
            ("player_shots", "player_shots_on_target"): 0.62,
            ("player_fouls", "player_cards"): 0.42,
            ("player_shots", "player_assists"): 0.17,
            ("player_goals", "game_total"): 0.48,
            ("player_shots", "game_total"): 0.22,
        },
        "mma_mixed_martial_arts": {
            ("player_significant_strikes", "player_takedowns"): -0.10,
            ("player_significant_strikes", "player_knockdowns"): 0.15,
            ("player_takedowns", "player_knockdowns"): -0.05,
        },
        "boxing_boxing": {
            ("player_significant_strikes", "player_knockdowns"): 0.20,
            ("player_significant_strikes", "player_takedowns"): -0.05,
        },
    }
    
    @classmethod
    def get_regime(cls, game: dict, ctx: dict, db) -> str:
        """Get current regime from HMM or context."""
        # Check for HMM regime in context
        regime = ctx.get("hmm_regime") or game.get("hmm_regime")
        if regime:
            return regime
        
        # Check adaptive weights regime
        from statscout.engine.adaptive_weights import _detect_regime
        _regime_game = {**game, "commence_time": game.get("commence_time") or game.get("_ev_commence_time")}
        return _detect_regime(_regime_game)
    
    @classmethod
    def get_correlation(cls, sport: str, market1: str, market2: str, regime: str = None) -> float:
        """Get correlation with regime-conditional rules."""
        if regime == "high_vol":
            sport_rules = cls.HIGH_VOL_CORRELATION_RULES.get(sport, {})
        elif regime == "low_vol":
            sport_rules = cls.LOW_VOL_CORRELATION_RULES.get(sport, {})
        else:
            sport_rules = cls.CORRELATION_RULES.get(sport, {})
        
        key1 = (market1, market2)
        key2 = (market2, market1)
        if key1 in sport_rules:
            return sport_rules[key1]
        if key2 in sport_rules:
            return sport_rules[key2]
        return 0.0
    
    @classmethod
    def get_all_correlations(cls, sport: str, markets: List[str], regime: str = None) -> Dict[Tuple[str, str], float]:
        result = {}
        for i, m1 in enumerate(markets):
            for m2 in markets[i+1:]:
                corr = cls.get_correlation(sport, m1, m2, regime)
                if corr != 0.0:
                    result[(m1, m2)] = corr
        return result
    
    @classmethod
    def adjust_sgp_probability(cls, sport: str, legs: List[Dict], regime: str = None) -> float:
        if len(legs) < 2:
            return 1.0
        
        independent_prob = 1.0
        for leg in legs:
            independent_prob *= leg.get("prob", 0.5)
        
        markets = [leg["market"] for leg in legs]
        correlations = cls.get_all_correlations(sport, markets, regime)
        
        corr_adjustment = 1.0
        for (m1, m2), corr in correlations.items():
            if corr > 0:
                corr_adjustment *= (1 - corr * 0.3)
            elif corr < 0:
                corr_adjustment *= (1 + abs(corr) * 0.2)
        
        return independent_prob * corr_adjustment
    
    @classmethod
    def get_player_level_correlation(cls, sport: str, player1: str, player2: str, 
                                      metric1: str, metric2: str, 
                                      tracking_profiles: Dict = None) -> float:
        """Get player-level correlation using tracking data.
        
        Uses target share, air yards share, RZ share from player_tracking_profiles
        to dynamically adjust correlations based on player usage patterns.
        """
        if not tracking_profiles:
            return cls.get_correlation(sport, metric1, metric2)
        
        p1 = tracking_profiles.get(player1, {})
        p2 = tracking_profiles.get(player2, {})
        
        if not p1 or not p2:
            return cls.get_correlation(sport, metric1, metric2)
        
        # Get usage metrics
        ts1 = p1.get("target_share", 0)
        ts2 = p2.get("target_share", 0)
        ays1 = p1.get("air_yards_share", 0)
        ays2 = p2.get("air_yards_share", 0)
        rz1 = p1.get("rz_target_share", 0)
        rz2 = p2.get("rz_target_share", 0)
        
        # Base correlation
        base_corr = cls.get_correlation(sport, metric1, metric2)
        
        # Adjust based on shared usage
        if metric1.startswith("player_rec") and metric2.startswith("player_rec"):
            # Both receiving metrics: correlation increases with shared air yards
            shared_ay = min(ays1, ays2) / max(ays1 + ays2, 0.01)
            return min(0.95, base_corr + shared_ay * 0.15)
        
        if metric1.startswith("player_rush") and metric2.startswith("player_rush"):
            # Both rushing: negative correlation if both high usage (competition)
            competition = max(rz1, rz2) if rz1 > 0.15 and rz2 > 0.15 else 0
            return max(-0.5, base_corr - competition * 0.2)
        
        return base_corr
    
    @classmethod
    def get_qb_wr_team_correlation(cls, sport: str, qb_player_id: str, wr_player_ids: List[str],
                                    regime: str = None, tracking_profiles: Dict = None) -> Dict[str, float]:
        """Get QB pass yds ↔ WR rec yds ↔ Team total correlations for SGP construction.
        
        Returns a dict with correlations for:
        - qb_pass_yds <-> wr_rec_yds (per WR)
        - qb_pass_yds <-> team_total
        - wr_rec_yds <-> team_total (per WR)
        - wr_rec_yds <-> other_wr_rec_yds (stacking)
        
        Uses regime-conditional base rules + tracking profile adjustments.
        """
        if sport != "americanfootball_nfl":
            return {}
        
        if not tracking_profiles:
            return {}
        
        qb_profile = tracking_profiles.get(qb_player_id, {})
        if not qb_profile:
            return {}
        
        qb_air_yds_share = qb_profile.get("air_yards_share", 0)
        qb_target_share = qb_profile.get("target_share", 0)
        qb_pass_rate = qb_profile.get("pass_rate", 0)
        
        correlations = {}
        
        for wr_id in wr_player_ids:
            wr_profile = tracking_profiles.get(wr_id, {})
            if not wr_profile:
                continue
            
            wr_target_share = wr_profile.get("target_share", 0)
            wr_air_yds_share = wr_profile.get("air_yards_share", 0)
            wr_rz_share = wr_profile.get("rz_target_share", 0)
            
            # Base correlations from regime rules
            base_qb_wr = cls.get_correlation(sport, "player_pass_yards", "player_rec_yards", regime)
            base_qb_team = cls.get_correlation(sport, "player_pass_yards", "game_total", regime)
            base_wr_team = cls.get_correlation(sport, "player_rec_yards", "game_total", regime)
            
            # Adjust based on actual usage connection
            # QB air yards share to this WR
            wr_share_of_qb_air = wr_air_yds_share / max(qb_air_yds_share, 0.01) if qb_air_yds_share > 0 else 0
            
            # QB-WR correlation: higher when WR gets more of QB's air yards
            qb_wr_corr = base_qb_wr + min(0.15, wr_share_of_qb_air * 0.2)
            
            # QB-Team correlation: higher when QB pass rate is high
            qb_team_corr = base_qb_team + min(0.10, qb_pass_rate * 0.15)
            
            # WR-Team correlation: higher when WR target share is high
            wr_team_corr = base_wr_team + min(0.10, wr_target_share * 0.15)
            
            correlations[f"qb_pass_yds <-> {wr_id}_rec_yards"] = min(0.95, max(0.0, qb_wr_corr))
            correlations[f"qb_pass_yds <-> team_total"] = min(0.95, max(0.0, qb_team_corr))
            correlations[f"{wr_id}_rec_yds <-> team_total"] = min(0.95, max(0.0, wr_team_corr))
        
        # WR-WR stacking correlations (negative due to target competition)
        if len(wr_player_ids) > 1:
            for i, wr1 in enumerate(wr_player_ids):
                for wr2 in wr_player_ids[i+1:]:
                    wr1_profile = tracking_profiles.get(wr1, {})
                    wr2_profile = tracking_profiles.get(wr2, {})
                    if wr1_profile and wr2_profile:
                        ts1 = wr1_profile.get("target_share", 0)
                        ts2 = wr2_profile.get("target_share", 0)
                        # Competition reduces positive correlation
                        comp = max(0.0, (ts1 + ts2 - 0.3) * 0.3) if ts1 + ts2 > 0.3 else 0
                        correlations[f"{wr1}_rec_yards <-> {wr2}_rec_yards"] = max(-0.4, -comp)
        
        return correlations
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # Get regime
        regime = self.get_regime(game, ctx, db)
        
        # Get tracking profiles for player-level correlations
        tracking_profiles = {}
        if db:
            try:
                rows = db.execute("""
                    SELECT player_id, metrics_json
                    FROM player_tracking_profiles
                    WHERE sport = ?
                """, (game.get("sport", ""),)).fetchall()
                for row in rows:
                    import json
                    try:
                        tracking_profiles[row["player_id"]] = json.loads(row["metrics_json"])
                    except json.JSONDecodeError:
                        pass
            except Exception:
                pass
        
        return SignalResult(
            name=self.name,
            value=0.0,  # This signal is primarily used via class methods
            metadata={
                "regime": regime,
                "correlation_rules": "high_vol" if regime == "high_vol" else "low_vol" if regime == "low_vol" else "base",
                "tracking_profiles_loaded": len(tracking_profiles)
            }
        )


class CrossGameCorrelationSignal(Signal):
    """Cross-game correlations for multi-game parlays (same player across games, same team back-to-back, weather clusters)."""
    
    name = "cross_game_correlation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb",
              "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
              "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls", "soccer_uefa_champs_league",
              "mma_mixed_martial_arts", "boxing_boxing"]
    markets = ["player_props", "player_props_sgp", "spreads", "totals"]
    required_data = []
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "matchup"
    
    # Cross-game correlation rules
    # Key format: (market1, market2) -> correlation
    CROSS_GAME_RULES = {
        # Same player across consecutive games
        "basketball_nba": {
            "same_player_consecutive": 0.25,  # Player points G1 vs G2
            "same_player_back_to_back": 0.15,  # B2B games
            "same_team_back_to_back": 0.20,  # Team total G1 vs G2
        },
        "basketball_ncaab": {
            "same_player_consecutive": 0.20,
            "same_player_back_to_back": 0.10,
            "same_team_back_to_back": 0.15,
        },
        "americanfootball_nfl": {
            "same_player_consecutive": 0.30,  # Player yards G1 vs G2
            "same_team_consecutive": 0.25,  # Team total G1 vs G2
            "same_player_short_week": 0.20,  # Thu-Sun rest
        },
        "americanfootball_ncaaf": {
            "same_player_consecutive": 0.25,
            "same_team_consecutive": 0.20,
        },
        "baseball_mlb": {
            "same_player_series": 0.35,  # Series games (high correlation)
            "same_team_series": 0.30,
            "pitcher_vs_batter": 0.40,  # SP vs batter matchup
        },
        "icehockey_nhl": {
            "same_player_consecutive": 0.20,
            "same_team_consecutive": 0.15,
            "goalie_series": 0.25,
        },
        "soccer_epl": {
            "same_player_consecutive": 0.15,
            "same_team_consecutive": 0.10,
        },
        "mma_mixed_martial_arts": {
            "same_fighter_event": 0.40,  # Multiple props same fighter
        },
        "boxing_boxing": {
            "same_fighter_event": 0.35,
        },
    }
    
    @classmethod
    def get_cross_game_correlation(cls, sport: str, leg1_market: str, leg2_market: str, 
                                     same_player: bool = False, same_team: bool = False,
                                     consecutive_games: bool = False) -> float:
        """Get cross-game correlation for multi-game parlay legs."""
        rules = cls.CROSS_GAME_RULES.get(sport, {})
        
        if same_player and consecutive_games:
            return rules.get("same_player_consecutive", 0.0)
        elif same_player and not consecutive_games:
            return rules.get("same_player_series", 0.0)
        elif same_team and consecutive_games:
            return rules.get("same_team_consecutive", 0.0)
        elif same_team and not consecutive_games:
            return rules.get("same_team_series", 0.0)
        return 0.0
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # This signal is primarily used via class methods for SGP builder
        # Return a baseline value when cross-game context exists
        if game.get("cross_game_context"):
            return SignalResult(
                name=self.name,
                value=0.02,
                metadata={"reason": "cross_game_context_available"}
            )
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
        try:
            spread = float(game.get("spread", 0) or game.get("game_spread", 0) or 0)
        except (TypeError, ValueError):
            spread = 0.0
        try:
            total = float(game.get("total", 0) or game.get("game_total", 0) or 0)
        except (TypeError, ValueError):
            total = 0.0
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


# ============================================================
# 7. CROSS-MARKET ARBITRAGE DETECTION
# ============================================================

class DerivativeConsistencySignal(Signal):
    """Checks derivative market consistency: h2h ⇔ Spread ⇔ Total parity.
    
    Flags when implied probabilities across derivative markets don't align,
    indicating potential mispricing or stale lines.
    Uses actual odds_snapshots schema: event_id, book, market, outcome, price, point, ts
    """
    name = "derivative_consistency"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab", "baseball_mlb"]
    markets = ["moneyline", "spread", "total"]
    weight = 0.15
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        # Get latest odds snapshots for all three markets (h2h = moneyline)
        rows = db.execute("""
            SELECT market, book, outcome, price, point, ts
            FROM odds_snapshots
            WHERE event_id = ?
            AND market IN ('h2h', 'spread', 'total')
            ORDER BY ts DESC
        """, (event_id,)).fetchall()
        
        if not rows:
            return None
        
        # Group by market and book, get latest per book
        by_market_book = {}
        for row in rows:
            key = (row["market"], row["book"])
            if key not in by_market_book:
                by_market_book[key] = row
        
        books = set(b for (_, b) in by_market_book.keys())
        
        # Check for stale odds (>5 min old) - count unique books with stale data
        stale_books = set()
        for (market, book), row in by_market_book.items():
            if row["ts"]:
                age_seconds = time.time() - row["ts"]
                if age_seconds > 300:
                    stale_books.add(book)
        
        # Derivative consistency: h2h implied prob should be consistent with spread+total
        # For each book with all 3 markets, check no-arb bound
        consistency_issues = 0
        for book in books:
            h2h_row = by_market_book.get(("h2h", book))
            spread_row = by_market_book.get(("spread", book))
            total_row = by_market_book.get(("total", book))
            
            if h2h_row and h2h_row["price"] and spread_row and spread_row["point"] is not None and total_row and total_row["point"] is not None:
                # Use odds_math helpers
                from statscout.engine.odds_math import american_to_implied
                
                # Get h2h implied prob (need both sides)
                h2h_prices = db.execute("""
                    SELECT price FROM odds_snapshots
                    WHERE event_id = ? AND market = 'h2h' AND book = ?
                """, (event_id, book)).fetchall()
                
                fav_implied = None
                if len(h2h_prices) >= 2:
                    implied_sum = sum(american_to_implied(r["price"]) for r in h2h_prices)
                    # Total implied prob should be ~1 + hold; spread+total shouldn't contradict
                    # Simple check: if implied prob of favorite + spread probability > 1
                    favorite_price = min(r["price"] for r in h2h_prices)
                    fav_implied = american_to_implied(favorite_price)
                    
                    # Spread implies win prob ~50% + spread/points_per_win
                    # Total implies scoring environment
                    # This is a rough check - flag if things are way off
                    if fav_implied > 0.75 and abs(float(spread_row["point"] or 0)) > 10:
                        consistency_issues += 1
        
        stale_count = len(stale_books)
        
        if stale_count > 0 or consistency_issues > 0:
            value = min(0.12, stale_count * 0.04 + consistency_issues * 0.03)
            return SignalResult(
                name=self.name,
                value=value,
                metadata={
                    "type": "DERIVATIVE_CONSISTENCY",
                    "stale_books": stale_count,
                    "total_books": len(books),
                    "consistency_issues": consistency_issues,
                    "markets_checked": ["h2h", "spread", "total"]
                }
            )
        
        return None


class SyntheticHoldSignal(Signal):
    """Calculates synthetic hold from cross-market pricing.
    
    Synthetic hold = total implied probability - 1 for a coherent outcome partition.
    Uses existing odds_math.synthetic_hold which handles American odds correctly.
    """
    name = "synthetic_hold"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_ncaab", "baseball_mlb", "hockey_nhl"]
    markets = ["h2h"]  # Only applies to coherent outcome partitions
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        # Get best prices per outcome for h2h (coherent partition)
        from statscout.engine.odds_math import synthetic_hold as sh_func, american_to_decimal
        
        rows = db.execute("""
            SELECT book, outcome, price
            FROM odds_snapshots
            WHERE event_id = ? AND market = 'h2h'
            AND price IS NOT NULL
            ORDER BY ts DESC
        """, (event_id,)).fetchall()
        
        if len(rows) < 2:
            return None
        
        # Get best price per outcome
        best_by_outcome = {}
        for row in rows:
            outcome = row["outcome"]
            price = row["price"]
            if outcome not in best_by_outcome or price > best_by_outcome[outcome]:
                best_by_outcome[outcome] = price
        
        if len(best_by_outcome) < 2:
            return None
        
        best_prices = list(best_by_outcome.values())
        
        # Use existing synthetic_hold function (handles American odds)
        hold = sh_func(best_prices)
        
        if hold > 0.05:  # Hold > 5% indicates inefficiency
            return SignalResult(
                name=self.name,
                value=min(0.15, hold * 0.5),
                metadata={
                    "type": "SYNTHETIC_HOLD",
                    "synthetic_hold": round(hold, 4),
                    "best_prices": best_prices,
                    "outcomes": list(best_by_outcome.keys())
                }
            )
        
        # Negative hold = arbitrage opportunity
        if hold < -0.01:
            return SignalResult(
                name=self.name,
                value=min(0.20, abs(hold) * 1.0),
                metadata={
                    "type": "SYNTHETIC_HOLD",
                    "synthetic_hold": round(hold, 4),
                    "arbitrage": True,
                    "best_prices": best_prices,
                    "outcomes": list(best_by_outcome.keys())
                }
            )
        
        return None


class DerivativeMispricingSignal(Signal):
    """Detects mispricing between derivative markets using no-arb bounds.
    
    Uses find_arbitrage and find_middles from odds_math to detect actual arbitrage
    and middle opportunities across books. More reliable than heuristic ratios.
    """
    name = "derivative_mispricing"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba"]
    markets = ["spread", "total", "h2h"]
    weight = 0.18
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        from statscout.engine.odds_math import find_arbitrage, find_middles
        
        max_signal = 0.0
        best_meta = {}
        
        # Check each market for arbitrage/middles across books
        for market in ['spread', 'total', 'h2h']:
            # Get all prices for this market
            rows = db.execute("""
                SELECT book, outcome, price, point
                FROM odds_snapshots
                WHERE event_id = ? AND market = ?
                AND price IS NOT NULL
                ORDER BY ts DESC
            """, (event_id, market)).fetchall()
            
            if len(rows) < 4:  # Need at least 2 books * 2 outcomes
                continue
            
            # Group by book, get best price per outcome
            by_book = {}
            for r in rows:
                book = r["book"]
                if book not in by_book:
                    by_book[book] = {}
                outcome = r["outcome"]
                price = r["price"]
                if outcome not in by_book[book] or price > by_book[book][outcome]:
                    by_book[book][outcome] = price
            
            # For h2h, check arbitrage on moneyline
            if market == 'h2h':
                # Need at least 2 books with both outcomes
                books_with_both = [b for b, o in by_book.items() if len(o) >= 2]
                if len(books_with_both) >= 2:
                    # Build lines for find_arbitrage: (book, outcome, price)
                    lines = []
                    for book in books_with_both:
                        for outcome, price in by_book[book].items():
                            lines.append((book, outcome, price))
                    
                    if len(lines) >= 4:
                        arb = find_arbitrage(lines)
                        if arb:
                            max_signal = max(max_signal, 0.20)
                            best_meta = {"type": "arbitrage", "market": market, "profit_pct": arb[0].get("profit_pct", 0) if arb else 0}
            
            else:
                # For spread/total, check middles
                books_with_both = [b for b, o in by_book.items() if len(o) >= 2]
                if len(books_with_both) >= 2:
                    # Build lines for find_middles: (book, outcome, price, point)
                    lines = []
                    for book in books_with_both:
                        for outcome, price in by_book[book].items():
                            if outcome in ('over', 'under', 'home', 'away'):
                                point = by_book[book].get("point", 0)
                                lines.append((book, outcome, price, point))
                    
                    if len(lines) >= 4:
                        middles = find_middles(lines)
                        if middles:
                            max_signal = max(max_signal, 0.15)
                            best_meta = {"type": "middle", "market": market, "count": len(middles)}
        
        if max_signal > 0:
            return SignalResult(
                name=self.name,
                value=max_signal,
                metadata={
                    "type": "DERIVATIVE_MISPRICING",
                    **best_meta
                }
            )
        
        return None


# ============================================================
# 8. LINE MOVE ATTRIBUTION ENGINE
# ============================================================

class TimeDecayAttributionSignal(Signal):
    """Attributes line moves to specific events using exponential time decay.
    
    Recent events (injuries, weather updates, sharp action) get higher weight
    in explaining line movement. Uses half-life decay function.
    Uses actual odds_snapshots + injuries/weather tables.
    """
    name = "time_decay_attribution"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "baseball_mlb"]
    markets = ["moneyline", "spread", "total"]
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        # Get line move history with timestamps from odds_snapshots
        moves = db.execute("""
            SELECT market, book, outcome, price, point, ts
            FROM odds_snapshots
            WHERE event_id = ?
            ORDER BY ts ASC
        """, (event_id,)).fetchall()
        
        if len(moves) < 3:
            return None
        
        # Get real events: injuries (from injuries table) and weather
        # Get teams for this event from context
        home_team = game.get("home_team") or ctx.get("home_team")
        away_team = game.get("away_team") or ctx.get("away_team")
        venue = game.get("venue") or ctx.get("venue")
        
        events = []
        
        # Injuries
        if home_team:
            inj_rows = db.execute("""
                SELECT player_name, team, status, injury_type, updated_at
                FROM injuries
                WHERE team = ? AND updated_at >= date('now', '-7 days')
            """, (home_team,)).fetchall()
            for r in inj_rows:
                events.append({
                    "type": "injury",
                    "description": f"{r['player_name']} {r['status']} ({r['injury_type'] or ''})",
                    "ts": datetime.fromisoformat(r["updated_at"].replace("Z", "+00:00")).timestamp() if r["updated_at"] else 0,
                    "severity": 1.0 if "out" in (r["status"] or "").lower() else 0.5
                })
        
        if away_team:
            inj_rows = db.execute("""
                SELECT player_name, team, status, injury_type, updated_at
                FROM injuries
                WHERE team = ? AND updated_at >= date('now', '-7 days')
            """, (away_team,)).fetchall()
            for r in inj_rows:
                events.append({
                    "type": "injury",
                    "description": f"{r['player_name']} {r['status']} ({r['injury_type'] or ''})",
                    "ts": datetime.fromisoformat(r["updated_at"].replace("Z", "+00:00")).timestamp() if r["updated_at"] else 0,
                    "severity": 1.0 if "out" in (r["status"] or "").lower() else 0.5
                })
        
        # Weather forecast
        if venue:
            w_rows = db.execute("""
                SELECT wind_mph, precipitation_prob, temperature_f, forecast_time
                FROM weather
                WHERE venue_id = ? AND forecast_time >= date('now', '-3 days')
            """, (venue,)).fetchall()
            for r in w_rows:
                events.append({
                    "type": "weather",
                    "description": f"wind {r['wind_mph']}mph, precip {r['precipitation_prob']:.0%}",
                    "ts": datetime.fromisoformat(r["forecast_time"].replace("Z", "+00:00")).timestamp() if r["forecast_time"] else 0,
                    "severity": min(1.0, (r["wind_mph"] or 0) / 30.0 + (r["precipitation_prob"] or 0))
                })
        
        # Calculate line move magnitude per market
        by_market = {}
        for m in moves:
            if m["market"] not in by_market:
                by_market[m["market"]] = []
            by_market[m["market"]].append(m)
        
        total_attribution = 0.0
        attribution_details = []
        
        half_life_hours = 12  # 12-hour half-life for event relevance
        
        for market, market_moves in by_market.items():
            if len(market_moves) < 2:
                continue
            
            # Calculate total line movement (price for h2h, point for spread/total)
            if market == "h2h":
                first = market_moves[0]["price"] or 0
                last = market_moves[-1]["price"] or 0
                total_move = abs(last - first) / first if first > 0 else 0
            else:
                first = market_moves[0]["point"] or 0
                last = market_moves[-1]["point"] or 0
                total_move = abs(last - first)
            
            if market == "h2h" and total_move < 0.02:
                continue
            elif market in ("spread", "total") and total_move < 0.5:
                continue
            
            # For each real event, calculate decayed weight
            for event in events:
                event_ts = event["ts"]
                if event_ts == 0:
                    continue
                
                # Find the move closest in time to this event
                for i in range(1, len(market_moves)):
                    curr = market_moves[i]
                    hours_diff = (curr["ts"] - event_ts) / 3600
                    if hours_diff < 0 or hours_diff > 72:  # Event must be before move, within 72h
                        continue
                    
                    decay_weight = 0.5 ** (hours_diff / half_life_hours)
                    event_weight = {"injury": 1.0, "weather": 0.7}.get(event["type"], 0.5)
                    weight = event_weight * decay_weight * event["severity"]
                    
                    # Calculate move attributable to this event
                    if market == "h2h":
                        prev_val = market_moves[i-1]["price"] or 0
                        curr_val = curr["price"] or 0
                        move_pct = abs(curr_val - prev_val) / prev_val if prev_val > 0 else 0
                    else:
                        prev_val = market_moves[i-1]["point"] or 0
                        curr_val = curr["point"] or 0
                        move_pct = abs(curr_val - prev_val)
                    
                    attribution = weight * move_pct * 0.1
                    
                    if attribution > 0.005:
                        attribution_details.append({
                            "event": event["description"],
                            "event_type": event["type"],
                            "hours_before_move": round(hours_diff, 1),
                            "decay_weight": round(decay_weight, 3),
                            "attribution": round(attribution, 4),
                            "market": market,
                            "book": curr["book"]
                        })
                        total_attribution += attribution
        
        if attribution_details and total_attribution > 0.01:
            return SignalResult(
                name=self.name,
                value=min(0.15, total_attribution * 0.5),
                metadata={
                    "type": "TIME_DECAY_ATTRIBUTION",
                    "total_move_attribution": round(total_attribution, 4),
                    "events_analyzed": len(attribution_details),
                    "details": attribution_details[:5]  # Top 5
                }
            )
        
        return None


# VolumeWeightedAttributionSignal REMOVED
# This signal duplicated SharpMoneyTracker._handle_odds_update (agents/sharp_money.py:190-234)
# and used snapshot count as a volume proxy which is a fetch-cadence artifact, not real handle.
# Sharp money attribution is owned by the SharpMoneyTracker agent.


class CounterfactualSimulationSignal(Signal):
    """Counterfactual simulation: what would line be without specific event?
    
    Uses historical event impact data to simulate counterfactual lines.
    Estimates how much a specific event (injury, weather) moved the line.
    Uses actual odds_snapshots + injuries/weather tables.
    """
    name = "counterfactual_simulation"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba"]
    markets = ["moneyline", "spread", "total"]
    weight = 0.15
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        # Get current line from odds_snapshots
        current_line = db.execute("""
            SELECT market, 
                   AVG(price) as avg_price,
                   AVG(point) as avg_point
            FROM odds_snapshots
            WHERE event_id = ? AND market IN ('spread', 'total', 'h2h')
            GROUP BY market
        """, (event_id,)).fetchall()
        
        if not current_line:
            return None
        
        # Get real events from injuries/weather tables
        home_team = game.get("home_team") or ctx.get("home_team")
        away_team = game.get("away_team") or ctx.get("away_team")
        venue = game.get("venue") or ctx.get("venue")
        
        events = []
        
        # Injuries
        for team in [home_team, away_team]:
            if not team:
                continue
            inj_rows = db.execute("""
                SELECT player_name, team, status, injury_type, expected_return, updated_at
                FROM injuries
                WHERE team = ? AND updated_at >= date('now', '-7 days')
            """, (team,)).fetchall()
            for r in inj_rows:
                events.append({
                    "type": "injury",
                    "player": r["player_name"],
                    "team": r["team"],
                    "status": r["status"],
                    "injury_type": r["injury_type"],
                    "description": f"{r['player_name']} {r['status']} ({r['injury_type'] or ''})",
                    "ts": datetime.fromisoformat(r["updated_at"].replace("Z", "+00:00")).timestamp() if r["updated_at"] else 0
                })
        
        # Weather
        if venue:
            w_rows = db.execute("""
                SELECT wind_mph, precipitation_prob, temperature_f, forecast_time
                FROM weather
                WHERE venue_id = ? AND forecast_time >= date('now', '-3 days')
            """, (venue,)).fetchall()
            for r in w_rows:
                events.append({
                    "type": "weather",
                    "description": f"wind {r['wind_mph']}mph, precip {r['precipitation_prob']:.0%}",
                    "wind_mph": r["wind_mph"],
                    "precipitation_prob": r["precipitation_prob"],
                    "ts": datetime.fromisoformat(r["forecast_time"].replace("Z", "+00:00")).timestamp() if r["forecast_time"] else 0
                })
        
        if not events:
            return None
        
        # Historical event impact database (based on literature)
        event_impacts = {
            "qb_injury": {"spread": 3.5, "total": -2.0, "h2h": 0.15},
            "rb_injury": {"spread": 1.0, "total": -0.5, "h2h": 0.04},
            "wr_injury": {"spread": 1.5, "total": -1.0, "h2h": 0.06},
            "te_injury": {"spread": 0.5, "total": -0.5, "h2h": 0.02},
            "weather_wind": {"spread": 0.5, "total": -3.0, "h2h": 0.02},
            "weather_rain": {"spread": 0.5, "total": -2.0, "h2h": 0.02},
            "weather_snow": {"spread": 1.0, "total": -4.0, "h2h": 0.03},
        }
        
        total_impact = 0.0
        details = []
        
        for event in events:
            event_type = event.get("type", "").lower()
            description = event.get("description", "").lower()
            player = event.get("player", "").lower()
            
            # Find matching impact pattern
            matched_impact = None
            for pattern, impact in event_impacts.items():
                if pattern in event_type or pattern.replace("_", " ") in description:
                    # For injuries, check position
                    if "injury" in pattern:
                        if "qb" in pattern and "qb" not in player and "quarterback" not in player:
                            continue
                        if "rb" in pattern and "rb" not in player and "running back" not in player:
                            continue
                        if "wr" in pattern and "wr" not in player and "wide receiver" not in player:
                            continue
                        if "te" in pattern and "te" not in player and "tight end" not in player:
                            continue
                    matched_impact = impact
                    break
            
            if matched_impact:
                for market_key, impact_val in matched_impact.items():
                    # Find current line for this market
                    curr = next((c for c in current_line if c["market"] == market_key), None)
                    if curr:
                        # Use point for spread/total, price for h2h
                        if market_key == "h2h":
                            current_val = curr["avg_price"] or 0
                            cf_val = current_val - impact_val
                            val_key = "price"
                        else:
                            current_val = curr["avg_point"] or 0
                            cf_val = current_val - impact_val
                            val_key = "point"
                        
                        total_impact += abs(impact_val)
                        details.append({
                            "event": event["description"],
                            "event_type": event["type"],
                            "market": market_key,
                            "current_" + val_key: round(current_val, 2),
                            "counterfactual_" + val_key: round(cf_val, 2),
                            "impact": round(impact_val, 2)
                        })
        
        if details and total_impact > 1.0:
            return SignalResult(
                name=self.name,
                value=min(0.18, total_impact * 0.03),
                metadata={
                    "type": "COUNTERFACTUAL_SIMULATION",
                    "total_impact": round(total_impact, 2),
                    "events_analyzed": len(details),
                    "details": details
                }
            )
        
        return None


# ============================================================
# MIDDLES DETECTION SIGNAL
# ============================================================

class MiddlesDetectionSignal(Signal):
    """Detects middling opportunities across books using odds_math.find_middles.
    
    A middle occurs when you can bet both sides of a line at different books
    and win both if the final score lands in the middle. This signal wraps
    the existing odds_math.find_middles function.
    """
    name = "middles_detection"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", 
              "basketball_ncaab", "icehockey_nhl", "baseball_mlb"]
    markets = ["spreads", "totals", "player_props", "alternate_lines"]
    weight = 0.18
    
    @property
    def category(self) -> str:
        return "market_clv"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        event_id = game.get("id") or game.get("event_id") or game.get("game_id")
        if not event_id or not db:
            return None
        
        from statscout.engine.odds_math import find_middles
        
        # Get sport from game context
        sport = game.get("sport") or ctx.get("sport")
        if not sport:
            return None
        
        # Get all lines for spread and total markets
        rows = db.execute("""
            SELECT book, market, outcome, price, point
            FROM odds_snapshots
            WHERE event_id = ? AND market IN ('spread', 'total')
            AND price IS NOT NULL AND point IS NOT NULL
            ORDER BY ts DESC
        """, (event_id,)).fetchall()
        
        if len(rows) < 4:
            return None
        
        # Group by market and process each separately
        by_market = {}
        for r in rows:
            mkt = r["market"]
            if mkt not in by_market:
                by_market[mkt] = []
            # find_middles expects 3-tuples: (book, point, price)
            by_market[mkt].append((r["book"], r["point"], r["price"]))
        
        all_middles = []
        best_ev = 0.0
        best_middle = None
        
        for market, lines in by_market.items():
            if len(lines) < 2:
                continue
            
            # find_middles expects: (book, point, price) tuples + sport, market
            middles = find_middles(lines, sport, market, min_gap=0.5)
            
            if not middles:
                continue
            
            # Filter for significant middles (EV > 2%)
            significant = [m for m in middles if m.get("ev", 0) > 0.02]
            
            if not significant:
                continue
            
            for m in significant:
                m["market"] = market
                m["sport"] = sport
                all_middles.append(m)
                if m.get("ev", 0) > best_ev:
                    best_ev = m.get("ev", 0)
                    best_middle = m
        
        if not all_middles:
            return None
        
        return SignalResult(
            name=self.name,
            value=min(0.20, best_ev * 2),
            metadata={
                "type": "MIDDLES_DETECTION",
                "count": len(all_middles),
                "best_ev": round(best_ev, 4),
                "best_middle": {
                    "market": best_middle.get("market"),
                    "point1": best_middle.get("point1"),
                    "point2": best_middle.get("point2"),
                    "book1": best_middle.get("book1"),
                    "book2": best_middle.get("book2"),
                    "price1": best_middle.get("price1"),
                    "price2": best_middle.get("price2"),
                    "ev": round(best_middle.get("ev", 0), 4),
                    "gap": best_middle.get("gap"),
                    "middle_hit_prob": best_middle.get("middle_hit_prob"),
                    "push_prob": best_middle.get("push_prob"),
                } if best_middle else {},
                "all_middles": [
                    {
                        "market": m.get("market"),
                        "point1": m.get("point1"),
                        "point2": m.get("point2"),
                        "book1": m.get("book1"),
                        "book2": m.get("book2"),
                        "price1": m.get("price1"),
                        "price2": m.get("price2"),
                        "ev": round(m.get("ev", 0), 4),
                        "gap": m.get("gap"),
                        "middle_hit_prob": m.get("middle_hit_prob"),
                    }
                    for m in all_middles[:5]
                ]
            }
        )


# ============================================================
# 9. WEATHER × SCHEME INTERACTION UPGRADE
# ============================================================

class PassHeavyTeamWindSignal(Signal):
    """Wind impact on pass-heavy offenses vs run-heavy offenses.
    
    Pass-heavy teams (pass rate > 55%) see QB passing props and team totals
    degraded significantly in high wind. Run-heavy teams less affected.
    Note: Uses game context for pass_rate; player_tracking_profiles table may not exist
    """
    name = "pass_heavy_team_wind"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["player_props", "player_props_sgp", "total", "team_total"]
    weight = 0.14
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        team = game.get("team") or game.get("prop_team")
        weather = game.get("weather")
        
        if not team or not weather:
            return None
        
        wind_mph = weather.get("wind_mph", 0)
        if wind_mph < 12:  # Threshold for significant wind impact
            return None
        
        # Get team pass rate from game context
        pass_rate = game.get("team_pass_rate") or ctx.get("team_pass_rate")
        if pass_rate is None:
            return None
        
        is_pass_heavy = pass_rate > 0.55
        
        if not is_pass_heavy:
            return None  # Only flag pass-heavy teams
        
        # Impact scales with wind speed
        wind_impact = min(0.20, (wind_mph - 10) * 0.012)
        
        metadata = {
            "type": "PASS_HEAVY_WIND",
            "team": team,
            "pass_rate": round(pass_rate, 3),
            "wind_mph": wind_mph,
            "impact": round(wind_impact, 3),
            "affected_markets": ["qb_pass_yds", "qb_pass_tds", "team_total", "game_total"]
        }
        
        return SignalResult(
            name=self.name,
            value=wind_impact,
            metadata=metadata
        )


class DomeTeamOutdoorSignal(Signal):
    """Dome/cold-weather team performance degradation in outdoor cold games.
    
    Teams that play in domes or warm climates historically underperform
    in outdoor games below 40°F. Affects totals and skill position props.
    Note: Uses game context for dome/weather info; player_tracking_profiles table may not exist
    """
    name = "dome_team_outdoor"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["player_props", "player_props_sgp", "total", "team_total", "spread"]
    weight = 0.12
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        team = game.get("team") or game.get("prop_team")
        weather = game.get("weather")
        is_home = game.get("home_team") == team
        
        if not team or not weather:
            return None
        
        temp = weather.get("temp", 70)
        precip = weather.get("precip", 0)
        is_dome_game = weather.get("is_dome", False)
        
        # Only applies to outdoor games in cold
        if is_dome_game or temp > 40:
            return None
        
        # Check if team is dome/warm-weather team from context
        is_dome_team = game.get("is_dome_team") or ctx.get("is_dome_team", False)
        avg_temp = game.get("team_avg_temp") or ctx.get("team_avg_temp", 70)
        is_dome_team = is_dome_team or avg_temp > 75
        
        if not is_dome_team:
            return None
        
        # Cold impact: worse for dome teams
        cold_impact = min(0.15, (40 - temp) * 0.008 + (precip * 0.02))
        
        # Away games worse than home
        if not is_home:
            cold_impact *= 1.3
        
        metadata = {
            "type": "DOME_TEAM_OUTDOOR",
            "team": team,
            "is_dome_team": is_dome_team,
            "temp": temp,
            "precip": precip,
            "is_home": is_home,
            "impact": round(cold_impact, 3),
            "affected_markets": ["skill_props", "team_total", "game_total", "spread"]
        }
        
        return SignalResult(
            name=self.name,
            value=cold_impact,
            metadata=metadata
        )


class KickerWindSignal(Signal):
    """Wind impact on kicker field goal accuracy and team strategy.
    
    Crosswinds >15mph significantly reduce FG% beyond 40 yards.
    Affects kicker props, team totals (more 4th down attempts), and game script.
    Note: Uses game context for kicker info; player_tracking_profiles table may not exist
    """
    name = "kicker_wind"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf"]
    markets = ["player_props", "player_props_sgp", "team_total", "total"]
    weight = 0.10
    
    @property
    def category(self) -> str:
        return "context"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        team = game.get("team") or game.get("prop_team")
        weather = game.get("weather")
        
        if not team or not weather:
            return None
        
        wind_mph = weather.get("wind_mph", 0)
        wind_dir = weather.get("wind_direction", "")
        
        if wind_mph < 10:
            return None
        
        # Check if crosswind (perpendicular to field)
        crosswind = wind_mph
        if wind_dir:
            # Simplified: assume field is N-S, E-W winds are crosswinds
            wind_dir_lower = wind_dir.lower()
            if any(d in wind_dir_lower for d in ["e", "w"]):
                crosswind = wind_mph
            else:
                crosswind = wind_mph * 0.5  # Headwind/tailwind less impact
        
        if crosswind < 12:
            return None
        
        # Get kicker info from game context
        fg_40_49 = game.get("kicker_fg_40_49") or ctx.get("kicker_fg_40_49", 0.75)
        fg_50_plus = game.get("kicker_fg_50_plus") or ctx.get("kicker_fg_50_plus", 0.55)
        
        # Wind impact on FG%
        fg_40_49_adj = max(0.40, fg_40_49 - (crosswind - 10) * 0.015)
        fg_50_plus_adj = max(0.25, fg_50_plus - (crosswind - 10) * 0.02)
        
        fg_drop_40_49 = fg_40_49 - fg_40_49_adj
        fg_drop_50_plus = fg_50_plus - fg_50_plus_adj
        
        total_impact = (fg_drop_40_49 + fg_drop_50_plus) * 0.5
        
        # Also affects team strategy: more 4th down attempts, fewer FG attempts
        strategy_impact = min(0.08, crosswind * 0.004)
        
        value = min(0.15, total_impact + strategy_impact)
        
        metadata = {
            "type": "KICKER_WIND",
            "team": team,
            "wind_mph": wind_mph,
            "crosswind_mph": round(crosswind, 1),
            "fg_40_49_baseline": round(fg_40_49, 3),
            "fg_40_49_adj": round(fg_40_49_adj, 3),
            "fg_50_plus_baseline": round(fg_50_plus, 3),
            "fg_50_plus_adj": round(fg_50_plus_adj, 3),
            "strategy_impact": round(strategy_impact, 3),
            "affected_markets": ["kicker_fg_made", "kicker_points", "team_total", "4th_down_rate"]
        }
        
        return SignalResult(
            name=self.name,
            value=value,
            metadata=metadata
        )


# ============================================================
# 10. COACHING / SCHEME CHANGE DETECTION
# ============================================================

# CoordinatorChangeDetectorSignal REMOVED
# No data source exists for coordinator changes - no coordinator_changes table in db.py
# and game["coordinator_change"] has no producer in the codebase


class UsageRateDeltaSignal(Signal):
    """Detects significant player usage rate changes (target share, snap %, red zone).
    
    Captures emerging role changes before lines fully adjust. Key for player props.
    Uses real data from game["player_stats"][name]["USAGE"] and game["player_last5"][name]["USAGE"]
    (populated in score.py:1297-1298).
    """
    name = "usage_rate_delta"
    sports = ["americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba"]
    markets = ["player_props", "player_props_sgp"]
    weight = 0.14
    
    @property
    def category(self) -> str:
        return "roster_news"
    
    def compute(self, game: dict, ctx: dict, db) -> Optional[SignalResult]:
        # Get player name from game context
        player_name = game.get("prop_player_name") or game.get("player_name")
        if not player_name:
            return None
        
        # Get usage from real data sources (score.py:1297-1298)
        player_stats = game.get("player_stats", {})
        player_last5 = game.get("player_last5", {})
        
        season_usage = player_stats.get(player_name, {}).get("USAGE", {})
        recent_usage = player_last5.get(player_name, {}).get("USAGE", {})
        
        if not season_usage or not recent_usage:
            return None
        
        # Calculate deltas
        deltas = {}
        for key in ["target_share", "snap_pct", "rz_share"]:
            if key in recent_usage and key in season_usage:
                deltas[key] = recent_usage[key] - season_usage[key]
        
        if not deltas:
            return None
        
        max_delta = max(abs(v) for v in deltas.values())
        
        if max_delta < 0.05:  # <5% change
            return None
        
        # Determine signal direction and affected markets
        position = game.get("prop_position")
        affected_markets = []
        
        if deltas.get("target_share", 0) > 0.05:
            affected_markets.extend(["rec_yds", "receptions", "rec_tds"])
        if deltas.get("snap_pct", 0) > 0.05:
            affected_markets.extend(["rush_yds", "rush_att", "pass_yds"])
        if deltas.get("rz_share", 0) > 0.05:
            affected_markets.extend(["rec_tds", "rush_tds", "anytime_td"])
        
        value = min(0.18, max_delta * 1.2)
        
        metadata = {
            "type": "USAGE_RATE_DELTA",
            "player_name": player_name,
            "team": game.get("prop_team"),
            "position": position,
            "deltas": {k: round(v, 3) for k, v in deltas.items()},
            "max_delta": round(max_delta, 3),
            "affected_markets": list(set(affected_markets))
        }
        
        return SignalResult(
            name=self.name,
            value=value,
            metadata=metadata
        )


# SchemeChangeSignal REMOVED
# No data source for team scheme metrics - game["current_scheme"]/["prev_scheme"] have no producer
# player_tracking_profiles is per-player, not team-level scheme data


# ============================================================
# 11. HIERARCHICAL KELLY SIGNALS
# ============================================================

# Hierarchical Kelly signals REMOVED
# Kelly sizing is owned by KellySizingAgent (agents/kelly_sizing.py)
# which already handles: hierarchical allocation (_apply_exposure_limit),
# correlation adjustment (_get_correlation_adjustment), regime multipliers (_get_regime_multiplier),
# and heat limits. Signals here would create a second divergent sizing engine.

# Model Drift Detection signals REMOVED
# Model drift is owned by ModelDriftAgent (agents/model_drift.py)
# which already handles: feature drift (KS/PSI), prediction drift, ECE/calibration,
# auto-retrain triggers, and performance degradation alerts.
# WalkForwardValidator (backtest/walkforward.py) also computes drift metrics.
# Signals here would duplicate existing agent logic.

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
    SIGNAL_REGISTRY.register(LiveMomentumSignal())
    SIGNAL_REGISTRY.register(LiveVolumeSignal())
    SIGNAL_REGISTRY.register(LiveArbitrageSignal())
    SIGNAL_REGISTRY.register(LiveHedgeSignal())
    SIGNAL_REGISTRY.register(SoccerPlayerPropSignal())
    SIGNAL_REGISTRY.register(CombatSportsPropSignal())
    SIGNAL_REGISTRY.register(SoccerPenaltySetPieceSignal())
    SIGNAL_REGISTRY.register(NHLPowerPlayGoalieSignal())
    SIGNAL_REGISTRY.register(SoccerXGMinutesSignal())

    # Fatigue / Load Management signals
    SIGNAL_REGISTRY.register(RestAsymmetrySignal())
    SIGNAL_REGISTRY.register(TravelDistanceSignal())
    SIGNAL_REGISTRY.register(BackToBackSignal())
    SIGNAL_REGISTRY.register(ScheduleClusterSignal())
    SIGNAL_REGISTRY.register(LongRoadTripSignal())
    SIGNAL_REGISTRY.register(HomeStandSignal())

    # Market Microstructure signals
    SIGNAL_REGISTRY.register(LineFreezeSignal())
    SIGNAL_REGISTRY.register(StaleLineDetectorSignal())
    SIGNAL_REGISTRY.register(KillerCrossSignal())
    SIGNAL_REGISTRY.register(SharpDivergenceSignal())
    SIGNAL_REGISTRY.register(ConsensusFadeSignal())
    SIGNAL_REGISTRY.register(MoneyVsTicketSplitSignal())

    # Injury / Replacement signals
    SIGNAL_REGISTRY.register(NextManUpSignal())
    SIGNAL_REGISTRY.register(InjuryClusterSignal())
    SIGNAL_REGISTRY.register(LineupConfirmationSignal())

    # Weather Micro signals
    SIGNAL_REGISTRY.register(WindDirectionSignal())
    SIGNAL_REGISTRY.register(DomeTeamOutdoorSignal())
    SIGNAL_REGISTRY.register(PrecipitationSignal())

    # Referee / Umpire signals
    SIGNAL_REGISTRY.register(UmpireStrikeZoneSignal())
    SIGNAL_REGISTRY.register(RefereeCardRateSignal())
    SIGNAL_REGISTRY.register(CrewTendencySignal())
    
    # NEW: Referee / Umpire / Official Signals (from free sources)
    SIGNAL_REGISTRY.register(NBA_Referee_Crew_Tendencies_Signal())
    SIGNAL_REGISTRY.register(NFL_Referee_Bias_Signal())
    SIGNAL_REGISTRY.register(MLB_Umpire_Bias_Detailed_Signal())
    SIGNAL_REGISTRY.register(Soccer_Referee_Card_Rate_Detailed_Signal())
    SIGNAL_REGISTRY.register(NHL_Referee_Bias_Signal())
    SIGNAL_REGISTRY.register(CFBD_Referee_Bias_Signal())

    # Derivatives / Props signals
    SIGNAL_REGISTRY.register(PlayerPropVsGameLineSignal())
    SIGNAL_REGISTRY.register(AltLineArbitrageSignal())
    SIGNAL_REGISTRY.register(FavoriteLongshotBiasSignal())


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

    # Cross-Market Arbitrage Detection signals
    SIGNAL_REGISTRY.register(DerivativeConsistencySignal())
    SIGNAL_REGISTRY.register(SyntheticHoldSignal())
    SIGNAL_REGISTRY.register(DerivativeMispricingSignal())

    # Line Move Attribution Engine signals
    SIGNAL_REGISTRY.register(TimeDecayAttributionSignal())
    SIGNAL_REGISTRY.register(CounterfactualSimulationSignal())
    # VolumeWeightedAttributionSignal REMOVED - duplicates SharpMoneyTracker

    # Middles Detection signals
    SIGNAL_REGISTRY.register(MiddlesDetectionSignal())

    # Weather × Scheme Interaction Upgrade signals
    SIGNAL_REGISTRY.register(PassHeavyTeamWindSignal())
    SIGNAL_REGISTRY.register(DomeTeamOutdoorSignal())
    SIGNAL_REGISTRY.register(KickerWindSignal())

    # Coaching / Scheme Change Detection signals
    SIGNAL_REGISTRY.register(UsageRateDeltaSignal())
    # CoordinatorChangeDetectorSignal REMOVED - no data source
    # SchemeChangeSignal REMOVED - no data source

    # Hierarchical Kelly signals REMOVED - owned by KellySizingAgent
    # Model Drift Detection signals REMOVED - owned by ModelDriftAgent

    # Prop Distribution Artifact signals
    SIGNAL_REGISTRY.register(PropCorrelationSignal())
    SIGNAL_REGISTRY.register(CrossGameCorrelationSignal())

    # Venue / Environmental Micro-Factor signals
    SIGNAL_REGISTRY.register(InjuryImpactSignal())
    SIGNAL_REGISTRY.register(RefereeProfileSignal())
    SIGNAL_REGISTRY.register(WeatherMicroSignal())
    SIGNAL_REGISTRY.register(GameScriptSignal())
    
    # ============================================================
    # NEW SIGNALS (Added per audit - all missing categories)
    # ============================================================
    
    # ROSTER/NEWS SIGNALS
    SIGNAL_REGISTRY.register(PracticeParticipationSignal())
    SIGNAL_REGISTRY.register(LateScratchSignal())
    SIGNAL_REGISTRY.register(CoachCommentsSignal())
    SIGNAL_REGISTRY.register(LoadManagementSignal())
    SIGNAL_REGISTRY.register(MinorInjuryAccumulationSignal())
    
    # PROP-SPECIFIC SIGNALS
    SIGNAL_REGISTRY.register(PlayerFormTrajectorySignal())
    SIGNAL_REGISTRY.register(UsageRateChangeSignal())
    SIGNAL_REGISTRY.register(MatchupSplitsSignal())
    SIGNAL_REGISTRY.register(RestDaysPropImpactSignal())
    SIGNAL_REGISTRY.register(PaceAdjustedProjectionSignal())
    
    # LIVE-ONLY SIGNALS
    SIGNAL_REGISTRY.register(LiveFoulTroubleSignal())
    SIGNAL_REGISTRY.register(LivePaceAccelerationSignal())
    SIGNAL_REGISTRY.register(LiveTimeoutUsageSignal())
    
    # CONTEXT SIGNALS
    SIGNAL_REGISTRY.register(RefereeQuarterTendencySignal())
    SIGNAL_REGISTRY.register(CrowdNoiseImpactSignal())
    SIGNAL_REGISTRY.register(TravelFatigueGranularSignal())
    SIGNAL_REGISTRY.register(AltitudeAcclimationSignal())
    
    # MARKET/CLV ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(SteamMoveAtomicSignal())
    SIGNAL_REGISTRY.register(RLMDetectionAtomicSignal())
    SIGNAL_REGISTRY.register(SharpDivergenceAtomicSignal())
    SIGNAL_REGISTRY.register(LineFreezeAtomicSignal())
    SIGNAL_REGISTRY.register(ConsensusFadeAtomicSignal())
    SIGNAL_REGISTRY.register(MoneyTicketSplitAtomicSignal())
    SIGNAL_REGISTRY.register(OddsOutlierAtomicSignal())
    SIGNAL_REGISTRY.register(StaleLineAtomicSignal())
    SIGNAL_REGISTRY.register(KillerCrossAtomicSignal())
    
    # DERIVATIVE/PROPS ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(PropVsGameLineAtomicSignal())
    SIGNAL_REGISTRY.register(AltLineArbAtomicSignal())
    SIGNAL_REGISTRY.register(FavoriteLongshotBiasAtomicSignal())
    SIGNAL_REGISTRY.register(PropVsGameLineAtomicSignal())
    SIGNAL_REGISTRY.register(AltLineArbAtomicSignal())
    SIGNAL_REGISTRY.register(FavoriteLongshotBiasAtomicSignal())
    
    # LIVE-ONLY SIGNALS
    SIGNAL_REGISTRY.register(LiveFoulTroubleSignal())
    SIGNAL_REGISTRY.register(LivePaceAccelerationSignal())
    SIGNAL_REGISTRY.register(LiveTimeoutUsageSignal())
    
    # CONTEXT SIGNALS
    SIGNAL_REGISTRY.register(RefereeQuarterTendencySignal())
    SIGNAL_REGISTRY.register(CrowdNoiseImpactSignal())
    SIGNAL_REGISTRY.register(TravelFatigueGranularSignal())
    SIGNAL_REGISTRY.register(AltitudeAcclimationSignal())
    
    # MARKET/CLV ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(SteamMoveAtomicSignal())
    SIGNAL_REGISTRY.register(RLMDetectionAtomicSignal())
    SIGNAL_REGISTRY.register(SharpDivergenceAtomicSignal())
    SIGNAL_REGISTRY.register(LineFreezeAtomicSignal())
    SIGNAL_REGISTRY.register(ConsensusFadeAtomicSignal())
    SIGNAL_REGISTRY.register(MoneyTicketSplitAtomicSignal())
    SIGNAL_REGISTRY.register(OddsOutlierAtomicSignal())
    SIGNAL_REGISTRY.register(StaleLineAtomicSignal())
    SIGNAL_REGISTRY.register(KillerCrossAtomicSignal())
    
    # DERIVATIVE/PROPS ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(PropVsGameLineAtomicSignal())
    SIGNAL_REGISTRY.register(AltLineArbAtomicSignal())
    SIGNAL_REGISTRY.register(FavoriteLongshotBiasAtomicSignal())
    
    # LIVE-ONLY SIGNALS
    SIGNAL_REGISTRY.register(LiveFoulTroubleSignal())
    SIGNAL_REGISTRY.register(LivePaceAccelerationSignal())
    SIGNAL_REGISTRY.register(LiveTimeoutUsageSignal())
    
    # CONTEXT SIGNALS
    SIGNAL_REGISTRY.register(RefereeQuarterTendencySignal())
    SIGNAL_REGISTRY.register(CrowdNoiseImpactSignal())
    SIGNAL_REGISTRY.register(TravelFatigueGranularSignal())
    SIGNAL_REGISTRY.register(AltitudeAcclimationSignal())
    
    # MARKET/CLV ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(SteamMoveAtomicSignal())
    SIGNAL_REGISTRY.register(RLMDetectionAtomicSignal())
    SIGNAL_REGISTRY.register(SharpDivergenceAtomicSignal())
    SIGNAL_REGISTRY.register(LineFreezeAtomicSignal())
    SIGNAL_REGISTRY.register(ConsensusFadeAtomicSignal())
    SIGNAL_REGISTRY.register(MoneyTicketSplitAtomicSignal())
    SIGNAL_REGISTRY.register(OddsOutlierAtomicSignal())
    SIGNAL_REGISTRY.register(StaleLineAtomicSignal())
    SIGNAL_REGISTRY.register(KillerCrossAtomicSignal())
    
    # DERIVATIVE/PROPS ATOMIC SIGNALS
    SIGNAL_REGISTRY.register(PropVsGameLineAtomicSignal())
    SIGNAL_REGISTRY.register(AltLineArbAtomicSignal())
    SIGNAL_REGISTRY.register(FavoriteLongshotBiasAtomicSignal())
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

