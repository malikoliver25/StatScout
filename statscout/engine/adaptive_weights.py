"""
Adaptive weights for model categories.
Computes dynamic category weights based on sport, market, game context, and data quality.
"""

from __future__ import annotations
from typing import Dict, Optional
import math


# Base weights (from config.yaml)
BASE_WEIGHTS = {
    "matchup": 0.35,
    "context": 0.23,
    "roster_news": 0.20,
    "market_clv": 0.20,
}

BASE_PROP_WEIGHTS = {
    "matchup": 0.50,
    "context": 0.10,
    "roster_news": 0.20,
    "market_clv": 0.20,
}

CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]


def _normalize_team(name: str) -> str:
    """Normalize team name for matching."""
    if not name:
        return ""
    return name.lower().replace(".", "").replace("'", "").strip()


def compute_adaptive_weights(
    sport: str,
    market: str,
    game: dict,
    ctx: dict,
    db=None,
    is_prop: bool = False,
) -> Dict[str, float]:
    """
    Compute adaptive weights for a specific game/market.
    
    Factors considered:
    - Sport/Market profile (spreads vs totals vs h2h, NBA vs NFL vs NHL)
    - Data quality (ratings availability, injury data, weather data)
    - Game profile (primetime, live, early season, playoffs)
    - Regime (early season vs playoffs)
    - Market type (spreads vs totals vs h2h)
    """
    if is_prop:
        return compute_prop_weights(game, ctx)
    
    # Start with base weights
    weights = dict(BASE_WEIGHTS)
    
    # 1. Sport/Market adjustments
    weights = _adjust_for_sport_market(weights, sport, market)
    
    # 2. Data quality adjustments
    weights = _adjust_for_data_quality(weights, game, ctx)
    
    # 3. Game profile adjustments
    weights = _adjust_for_game_profile(weights, game)
    
    # 4. Regime adjustments (early season / playoffs)
    weights = _adjust_for_regime(weights, game)
    
    # Normalize to sum = 1.0
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    
    # Clamp each weight to minimum 0.05 AFTER normalization to prevent small values
    weights = {k: max(0.07, v) for k, v in weights.items()}
    
    # Re-normalize after clamp
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    
    # Post-All-Star break rust
    if game.get("post_allstar_rust"):
        w["context"] -= 0.03
        w["market_clv"] -= 0.02
    
    # First game back from long layoff
    if game.get("first_game_back_long_layoff"):
        w["context"] -= 0.05
        w["market_clv"] -= 0.03
    
    return weights


def _adjust_for_sport_market(weights: Dict[str, float], sport: str, market: str) -> Dict[str, float]:
    """Adjust weights based on sport and market type."""
    w = dict(weights)
    sport = sport.lower()
    market = market.lower()
    
    if "basketball" in sport:
        if "spread" in market:
            # NBA spreads: ratings very predictive, but late game variance
            w["matchup"] += 0.05
            w["context"] += 0.05  # rest/density matters
            w["market_clv"] -= 0.10
        elif "total" in market:
            # NBA totals: pace/tempo critical, ratings less so
            w["context"] += 0.10  # pace, game total
            w["matchup"] -= 0.05
            w["market_clv"] -= 0.05
        elif "h2h" in market:
            # NBA moneyline: ratings strong, but heavy faves overpriced
            w["matchup"] += 0.03
            w["market_clv"] -= 0.03
    
    elif "football" in sport:
        if "spread" in market:
            # NFL spreads: ratings good, but injury/weather huge
            w["context"] += 0.10  # weather, injuries
            w["roster_news"] += 0.05
            w["matchup"] -= 0.15
        elif "total" in market:
            # NFL totals: weather + pace dominant
            w["context"] += 0.15
            w["roster_news"] += 0.05
            w["matchup"] -= 0.10
            w["market_clv"] -= 0.10
        elif "h2h" in market:
            w["matchup"] += 0.03
            w["context"] += 0.03
            w["market_clv"] -= 0.06
    
    elif "hockey" in sport or "icehockey" in sport:
        if "spread" in market:
            # NHL spreads: goalie matchup + home ice critical
            w["context"] += 0.05  # goalie, rest
            w["roster_news"] += 0.05  # goalie confirmations
            w["matchup"] -= 0.10
        elif "total" in market:
            # NHL totals: goalie + defensive structure
            w["context"] += 0.10
            w["roster_news"] += 0.05
            w["matchup"] -= 0.15
        elif "h2h" in market:
            w["matchup"] += 0.05
            w["context"] += 0.05
            w["market_clv"] -= 0.10
    
    elif "soccer" in sport:
        # Soccer: xG + market CLV dominant
        w["market_clv"] += 0.10
        w["matchup"] -= 0.05
        w["context"] -= 0.05
    
    return w


def _adjust_for_data_quality(weights: Dict[str, float], game: dict, ctx: dict) -> Dict[str, float]:
    """Adjust weights based on available data quality."""
    w = dict(weights)
    
    # Ratings quality
    ratings = game.get("ratings")
    if ratings:
        # High quality ratings -> more matchup weight
        rating_count = len([v for v in ratings.values() if v is not None])
        if rating_count >= 2:
            w["matchup"] += 0.03
            w["market_clv"] -= 0.03
        else:
            w["matchup"] -= 0.05
            w["market_clv"] += 0.05
    else:
        # No ratings -> market CLV + context become primary
        w["matchup"] -= 0.15
        w["market_clv"] += 0.10
        w["context"] += 0.05
    
    # Injury data quality
    injuries = ctx.get("injury_flags", [])
    if injuries:
        w["roster_news"] += 0.05
        w["market_clv"] -= 0.05
    else:
        # No injury data -> roster_news less reliable
        w["roster_news"] -= 0.05
        w["market_clv"] += 0.05
    
    # Weather data
    weather = game.get("weather", {})
    if weather:
        w["context"] += 0.03
        w["market_clv"] -= 0.03
    
    # Team history / advanced stats
    if game.get("team_history") or game.get("nba_team_advanced"):
        w["matchup"] += 0.02
    
    return w


def _adjust_for_game_profile(weights: Dict[str, float], game: dict) -> Dict[str, float]:
    """Adjust weights based on game profile (primetime, live, etc.)."""
    w = dict(weights)
    
    # Live game
    if game.get("live"):
        w["market_clv"] += 0.15  # line movement critical
        w["roster_news"] += 0.05  # injuries changing
        w["matchup"] -= 0.20  # pregame ratings less relevant
    
    # Primetime / national TV
    if game.get("primetime") or game.get("national_tv"):
        w["market_clv"] += 0.08  # tighter lines, more sharp action
        w["context"] += 0.03  # heightened focus
        w["roster_news"] += 0.02
    
    # Early games / matinees (12 PM - 1 PM local)
    if game.get("early_game") or game.get("matinee"):
        w["context"] += 0.05  # sluggish starts, body clock mismatch
        w["market_clv"] -= 0.03
    
    # Late games (10 PM+ ET / West Coast nightcaps)
    if game.get("late_game") or game.get("west_coast_nightcap"):
        w["context"] += 0.05  # body clock mismatch, fatigue
        w["roster_news"] += 0.03  # fatigue management
    
    # Holiday games (Christmas, Thanksgiving, New Year's, Opening Day)
    if game.get("holiday_game"):
        w["market_clv"] += 0.08  # heavy recreational volume
        w["context"] += 0.03
    
    # Both teams traveling (neutral site, no true home advantage)
    if game.get("both_teams_travel") or game.get("neutral_site"):
        w["matchup"] -= 0.10  # home court/field advantage removed
        w["context"] += 0.08  # travel, unfamiliar environment
        w["market_clv"] += 0.05  # sharper lines
    
    # Travel and geography factors
    if game.get("both_teams_travel"):
        w["context"] += 0.05  # travel fatigue
    if game.get("timezone_shift", 0) >= 2:
        w["context"] += 0.05  # timezone shift
        w["matchup"] -= 0.03
    if game.get("high_altitude"):
        w["context"] += 0.05  # altitude adjustment
        w["matchup"] -= 0.03
    if game.get("international_series"):
        w["context"] += 0.05  # travel, unfamiliar environment
        w["matchup"] -= 0.03
    
    # Tournament / cup games
    if game.get("tournament_game") or game.get("cup_game"):
        w["market_clv"] += 0.08  # tighter lines
        w["context"] += 0.05  # single elimination pressure
        w["roster_news"] += 0.03
    
    # Conference tournament week
    if game.get("conference_tournament"):
        w["market_clv"] += 0.10
        w["context"] += 0.05
        w["roster_news"] += 0.05
    
    # Look-ahead spots (before major rival/primetime)
    if game.get("lookahead_spot"):
        w["matchup"] -= 0.05
        w["context"] += 0.03
    
    # Letdown spots (after emotional win/OT)
    if game.get("letdown_spot"):
        w["matchup"] -= 0.05
        w["context"] += 0.03
    
    # Revenge games
    if game.get("revenge_game"):
        w["context"] += 0.03
        w["market_clv"] += 0.02
    
    # Sandwich spots (weak opponent between two contenders)
    if game.get("sandwich_spot"):
        w["matchup"] -= 0.05
        w["context"] += 0.03
    
    # Schedule density
    if game.get("schedule_density") in ("3in4", "4in5", "5in7"):
        w["context"] += 0.08  # fatigue
        w["matchup"] -= 0.05
    
    # Rest advantage/disadvantage
    rest_diff = game.get("rest_advantage", 0)
    if rest_diff >= 2:
        w["context"] += 0.05  # rest advantage
    elif rest_diff <= -2:
        w["context"] -= 0.05  # rest disadvantage
    
    if game.get("getaway_day"):
        w["context"] -= 0.03
        w["market_clv"] -= 0.02
    
    # Senior night / final home game
    if game.get("senior_night"):
        w["context"] += 0.03
    
    # Return from concussion/minutes cap
    if game.get("minutes_cap"):
        w["context"] -= 0.05
        w["matchup"] -= 0.03
    
    # Blowout risk / garbage time
    if game.get("blowout_risk"):
        w["matchup"] -= 0.05
    
    # End-of-month/quarter rest patterns
    if game.get("end_of_month_rest"):
        w["context"] += 0.03
    
    # Coaching / tactical quirks
    if game.get("aggressive_4th_down"):
        w["context"] += 0.05
    if game.get("early_pull_goalie"):
        w["context"] += 0.05
    if game.get("hack_a_player"):
        w["context"] -= 0.03
    if game.get("aggressive_empty_net"):
        w["context"] += 0.05
    
    # Overtime / multi-OT hangover
    if game.get("multi_ot_hangover"):
        w["context"] -= 0.05
        w["matchup"] -= 0.03
    
        w["context"] -= 0.03
        w["market_clv"] -= 0.02
    
    # Bye week prep (NFL)
    if game.get("bye_week_prep"):
        w["matchup"] += 0.03
    
    # Trade deadline walking dead
    if game.get("trade_deadline_walking_dead"):
        w["matchup"] -= 0.05
        w["context"] -= 0.02
    
    # Contract year showcase
    if game.get("contract_year_showcase"):
        w["matchup"] += 0.03
    
    # First game back vs ex-team
    if game.get("first_game_vs_ex_team"):
        w["context"] += 0.03
    
    # Bowl games (NCAAF)
    if game.get("bowl_game"):
        w["context"] += 0.10  # opt-outs, transfer portal, layoff
        w["matchup"] -= 0.10
        w["roster_news"] += 0.10
    
    
    # NBA Cup / in-season tournament
    if game.get("nba_cup_knockout"):
        w["context"] += 0.05  # point-differential chasing
        w["market_clv"] += 0.03

    # Referee / umpire profiles (ref_card_rate: >1 strict, <1 lenient)
    _rcr = game.get("ref_card_rate")
    if isinstance(_rcr, (int, float)) and _rcr > 1.15:
        w["context"] += 0.05  # strict crew
    elif isinstance(_rcr, (int, float)) and _rcr < 0.85:
        w["context"] -= 0.03  # lenient crew
    if game.get("high_wind"):
        w["context"] -= 0.05

    
    # Turf vs grass
    if game.get("artificial_turf"):
        w["matchup"] -= 0.02
        w["context"] += 0.02
    
    # Surface changes (tennis)
    if game.get("surface_switch"):
        w["matchup"] -= 0.05
    
    # Arena/stadium quirks
    if game.get("dome_team_outdoor_cold"):
        w["matchup"] -= 0.05
    
    
    # Extended situational factors (verified side_game keys)
    
    # Travel & timezone asymmetry
    has_travel = "travel_miles" in game
    has_opp_travel = "opp_travel_miles" in game
    travel_miles = game.get("travel_miles", 0)
    opp_travel_miles = game.get("opp_travel_miles", 0)
    if has_travel and travel_miles > 2000 and (not has_opp_travel or opp_travel_miles < 500):
        w["context"] += 0.05  # long road trip vs rested home
        w["matchup"] -= 0.03
    elif has_opp_travel and opp_travel_miles > 2000 and (not has_travel or travel_miles < 500):
        w["context"] -= 0.03  # home team traveled more (rare)
        w["matchup"] -= 0.03
    
    # Rest & schedule density (per-side)
    rest_days = game.get("rest_days", 1)
    opp_rest_days = game.get("opp_rest_days", 1)
    rest_diff = rest_days - opp_rest_days
    if rest_diff >= 2:
        w["context"] += 0.05  # significant rest advantage
    elif rest_diff <= -2:
        w["context"] -= 0.05  # significant rest disadvantage
    
    density = game.get("density", "")
    opp_density = game.get("opp_density", "")
    if density in ("3in4", "4in5", "5in7"):
        w["context"] += 0.05  # schedule congestion
        w["matchup"] -= 0.03
    if opp_density in ("3in4", "4in5", "5in7") and density not in ("3in4", "4in5", "5in7"):
        w["context"] -= 0.03  # opponent congested, we are not
    
    # Letdown / sandwich / lookahead spots
    if game.get("letdown"):
        w["matchup"] -= 0.05  # emotional letdown after big win
        w["context"] += 0.03
    if game.get("sandwich"):
        w["matchup"] -= 0.05  # sandwich game between two big games
        w["context"] += 0.03
    next_opp = game.get("next_opp", "")
    if next_opp and game.get("days_until_next", 7) <= 2:
        w["matchup"] -= 0.03  # looking ahead to big game in 2 days
    
    # Previous margin (blowout hangover / bounce-back)
    prev_margin = abs(game.get("prev_margin", 0))
    if prev_margin >= 20:
        w["context"] -= 0.03  # blowout hangover
    
    # Altitude & surface
    if game.get("altitude_ft", 0) >= 5000:
        w["context"] += 0.05  # high altitude
        w["matchup"] -= 0.03
    if not game.get("surface_grass", True):
        w["matchup"] -= 0.02  # artificial turf
        w["context"] += 0.02
    
    # Game state
    if game.get("postseason"):
        w["market_clv"] += 0.05  # tighter lines in playoffs
    if game.get("neutral_site"):
        w["matchup"] -= 0.10  # no home advantage
        w["context"] += 0.08
        w["market_clv"] += 0.05
    if game.get("early_window"):
        w["context"] += 0.03  # early start body clock
    if game.get("primetime") or game.get("marquee_game"):
        w["market_clv"] += 0.05  # sharper lines
        w["context"] += 0.03
    if game.get("short_week"):
        w["context"] += 0.05  # short prep
    
    # Soccer xG / understat
    if game.get("understat") or game.get("fotmob_xg"):
        w["market_clv"] += 0.03  # model-driven markets
    
    # Fourth down aggression
    if game.get("fourth_down_home_team") or game.get("fourth_down_away_team"):
        w["context"] += 0.03
    
    # Goalkeeper confirmation (NHL)
    if game.get("goalie_confirmed_home") is False or game.get("goalie_confirmed_away") is False:
        w["roster_news"] += 0.05  # goalie uncertainty
    
    # Team strength differential
    ts_home = game.get("team_strength_home_team", 0)
    ts_away = game.get("team_strength_away_team", 0)
    if abs(ts_home - ts_away) > 0.3:
        w["matchup"] += 0.05  # clear strength gap
    
    # Umpire bias (MLB)
    if game.get("umpire_bias") is not None:
        w["market_clv"] += 0.02
    
    # Bullpen fatigue (MLB)
    if game.get("bullpen_fatigue", 0) > 0.7:
        w["context"] += 0.05
    
    # Starter expectation (MLB)
    if game.get("starter_expected") and game.get("starter_expected_opp"):
        w["roster_news"] += 0.03
    
    # Inactives / injuries
    inactives = game.get("inactives", [])
    if len(inactives) > 3:
        w["roster_news"] += 0.05  # significant injuries
    
    # CFBD conference game
    if game.get("cfbd_conference_game"):
        w["context"] += 0.03
    
    # Holiday game
    if game.get("holiday"):
        w["market_clv"] += 0.05
        w["context"] += 0.03
    
    # Nothing to play for / nonconference early
    if game.get("nothing_to_play_for"):
        w["context"] -= 0.05  # low motivation
    if game.get("nonconference_early"):
        w["context"] += 0.03  # early season uncertainty
    
    # Watchlist / UFC meta
    if game.get("watchlist"):
        w["market_clv"] += 0.03
    if game.get("ufc_meta") or game.get("fightcanon") or game.get("boxrec") or game.get("bfo_closing"):
        w["market_clv"] += 0.05  # combat sports model-heavy
    
    return w
def _detect_regime(game: dict) -> dict:
    """Detect seasonal regime and return regime info dict.
    
    Now combines calendar-based detection with HMM-based regime detection
    from the RegimeDetectionAgent for more accurate regime identification.
    """
    sport = game.get("sport", "").lower()
    commence_time = game.get("commence_time")
    
    if commence_time:
        try:
            from datetime import datetime, timezone
            dt = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00"))
            month = dt.month
            day_of_year = dt.timetuple().tm_yday
        except Exception:
            month = None
            day_of_year = None
    else:
        month = None
        day_of_year = None
    
    is_early = False
    is_late = False
    is_postseason = game.get("postseason", False)
    
    if month is not None:
        # Early season (first ~6 weeks of season)
        # NBA: Oct-Nov (months 10, 11)
        # NFL: Sep-Oct (months 9, 10)
        # NHL: Oct-Nov (months 10, 11)
        # NCAAF: Aug-Sep (months 8, 9)
        # NCAAB: Nov-Dec (months 11, 12)
        # WNBA: May-Jun (months 5, 6)
        # MLB: Apr-May (months 4, 5)
        # Soccer: Aug-Sep (months 8, 9) for most leagues
        if "basketball_nba" in sport:
            is_early = month in (10, 11)  # Oct-Nov
            is_late = month in (3, 4)     # Mar-Apr (playoff push)
        elif "americanfootball_nfl" in sport:
            is_early = month in (9, 10)   # Sep-Oct
            is_late = month in (12, 1)    # Dec-Jan (playoffs)
        elif "icehockey_nhl" in sport:
            is_early = month in (10, 11)  # Oct-Nov
            is_late = month in (3, 4)     # Mar-Apr (playoff push)
        elif "americanfootball_ncaaf" in sport:
            is_early = month in (8, 9)    # Aug-Sep
            is_late = month in (11, 12)   # Nov-Dec (bowl season)
        elif "basketball_ncaab" in sport:
            is_early = month in (11, 12)  # Nov-Dec
            is_late = month in (3, 4)     # Mar-Apr (March Madness)
        elif "basketball_wnba" in sport:
            is_early = month in (5, 6)    # May-Jun
            is_late = month in (8, 9)     # Aug-Sep (playoffs)
        elif "baseball_mlb" in sport:
            is_early = month in (4, 5)    # Apr-May
            is_late = month in (8, 9)     # Aug-Sep (playoff push)
        elif "soccer" in sport:
            is_early = month in (8, 9)    # Aug-Sep (most leagues start)
            is_late = month in (4, 5)     # Apr-May (season end)
        elif "mma" in sport or "boxing" in sport:
            is_early = False
            is_late = False
        elif "tennis" in sport or "golf" in sport:
            is_early = False
            is_late = False
    
    # Try to get HMM regime from agent if available
    hmm_regime = game.get("_hmm_regime", {})
    hmm_regime_name = hmm_regime.get("regime", "")
    hmm_confidence = hmm_regime.get("confidence", 0.0)
    
    return {
        "is_early": is_early,
        "is_late": is_late,
        "is_postseason": is_postseason,
        "sport": sport,
        "month": month,
        "hmm_regime": hmm_regime_name,
        "hmm_confidence": hmm_confidence,
    }


def _adjust_for_regime(weights: Dict[str, float], game: dict) -> Dict[str, float]:
    """Adjust weights based on seasonal regime (early/late season, playoffs) and HMM regime."""
    w = dict(weights)
    regime = _detect_regime(game)
    
    if regime["is_early"]:
        # Early season: rosters unsettled, ratings unreliable
        # Market CLV and context more reliable than matchup
        w["market_clv"] += 0.10
        w["context"] += 0.05
        w["matchup"] -= 0.15
        w["roster_news"] += 0.05  # injury reports critical
    elif regime["is_late"]:
        # Late season / playoff push: ratings more predictive
        # Teams playing for playoff positioning
        w["matchup"] += 0.08
        w["context"] += 0.03
        w["market_clv"] -= 0.10
        w["roster_news"] += 0.03  # load management reports
    
    # Playoffs
    if regime["is_postseason"]:
        w["matchup"] += 0.08  # ratings more predictive in playoffs
        w["market_clv"] -= 0.08
        w["context"] += 0.02
    
    # HMM regime adjustments (high confidence only)
    hmm_regime = regime.get("hmm_regime", "")
    hmm_conf = regime.get("hmm_confidence", 0.0)
    
    if hmm_conf > 0.6:  # High confidence HMM regime
        if hmm_regime == "crisis":
            w["market_clv"] -= 0.15
            w["context"] += 0.10
            w["roster_news"] += 0.10
        elif hmm_regime == "high_vol":
            w["market_clv"] += 0.10
            w["context"] += 0.05
            w["roster_news"] += 0.05
        elif hmm_regime == "low_vol":
            w["matchup"] += 0.05
            w["market_clv"] -= 0.05
        elif hmm_regime == "trending":
            w["matchup"] += 0.08
            w["context"] += 0.03
        elif hmm_regime == "mean_reverting":
            w["market_clv"] += 0.05
            w["roster_news"] -= 0.02
    
    # Store regime info on game for downstream use
    game["_regime"] = regime
    
    return w


def get_active_features(regime: dict) -> dict:
    """Return feature activation flags based on regime.
    
    Different features matter in different regimes:
    - Early season: injuries, news, market moves > ratings
    - Late season: ratings, form, matchup > injuries
    - Postseason: ratings, form, matchup > everything
    """
    active = {
        # Core always active
        "matchup": True,
        "context": True,
        "roster_news": True,
        "market_clv": True,
        
        # Early season emphasis
        "injury_reports": regime.get("is_early", False),
        "depth_chart_changes": regime.get("is_early", False),
        "preseason_ratings": regime.get("is_early", False),
        "market_moves": regime.get("is_early", False),
        "coaching_changes": regime.get("is_early", False),
        
        # Late season emphasis
        "team_form": regime.get("is_late", False),
        "rest_management": regime.get("is_late", False),
        "playoff_positioning": regime.get("is_late", False),
        "schedule_strength": regime.get("is_late", False),
        
        # Postseason emphasis
        "playoff_experience": regime.get("is_postseason", False),
        "clutch_performance": regime.get("is_postseason", False),
        "home_court_advantage": regime.get("is_postseason", False),
        
        # Sport-specific
        "load_management": regime.get("is_late", False) and "basketball" in regime.get("sport", ""),
        "pitcher_rest": regime.get("is_late", False) and "baseball" in regime.get("sport", ""),
        "bowl_opt_outs": regime.get("is_late", False) and "americanfootball_ncaaf" in regime.get("sport", ""),
    }
    
    # HMM regime specific features
    hmm_regime = regime.get("hmm_regime", "")
    hmm_conf = regime.get("hmm_confidence", 0.0)
    
    if hmm_conf > 0.6:
        if hmm_regime == "crisis":
            active.update({
                "crisis_mode": True,
                "extreme_volatility": True,
                "reduce_exposure": True,
            })
        elif hmm_regime == "high_vol":
            active.update({
                "high_volatility": True,
                "increase_market_weight": True,
            })
        elif hmm_regime == "low_vol":
            active.update({
                "low_volatility": True,
                "trust_ratings": True,
            })
        elif hmm_regime == "trending":
            active.update({
                "trending": True,
                "momentum_signals": True,
            })
        elif hmm_regime == "mean_reverting":
            active.update({
                "mean_reverting": True,
                "fade_momentum": True,
            })
    
    return active


def compute_prop_weights(game: dict, ctx: dict) -> Dict[str, float]:
    """
    Compute adaptive weights for player props.
    
    Props are different:
    - Matchup (player vs line) is primary but varies by stat type
    - Context (rest, game total) matters more for counting stats
    - Roster news (injuries, minutes caps) critical
    - Market CLV (line movement) signals sharp action
    """
    w = dict(BASE_PROP_WEIGHTS)
    
    stat_key = ""
    market = game.get("market", "").lower()
    if "points" in market:
        stat_key = "PTS"
    elif "rebound" in market:
        stat_key = "REB"
    elif "assist" in market:
        stat_key = "AST"
    elif "pass" in market:
        stat_key = "PASS_YDS"
    elif "rush" in market:
        stat_key = "RUSH_YDS"
    elif "receiv" in market:
        stat_key = "REC_YDS"
    
    # Stat type adjustments
    if stat_key in ("PTS", "PASS_YDS", "RUSH_YDS", "REC_YDS"):
        # Counting stats: context (pace, game total) more important
        w["context"] += 0.08
        w["matchup"] -= 0.05
    elif stat_key in ("REB", "AST", "REC"):
        # Per-game stats: matchup + context balanced
        w["context"] += 0.03
    elif stat_key in ("SHOTS", "GOALS", "SAVES"):
        # Hockey: goalie matchup critical
        w["roster_news"] += 0.05  # goalie confirmation
        w["matchup"] -= 0.03
    
    # Data quality adjustments
    pstats = game.get("player_stats", {})
    if pstats:
        w["matchup"] += 0.02  # good player data available
    else:
        w["matchup"] -= 0.05
    
    # Injury/roster news critical for props
    injuries = ctx.get("injury_flags", [])
    if injuries:
        w["roster_news"] += 0.05
        w["market_clv"] -= 0.05
    
    # Weather
    weather = game.get("weather", {})
    wind = weather.get("wind_mph")
    if wind and wind >= 15:
        w["context"] += 0.05
        w["market_clv"] -= 0.05
    
    # Live props
    if game.get("live"):
        w["market_clv"] += 0.10
        w["roster_news"] += 0.03
        w["matchup"] -= 0.13
    
    # Regime awareness for props
    sport = game.get("sport", "").lower()
    commence_time = game.get("commence_time")
    
    if commence_time:
        try:
            from datetime import datetime, timezone
            dt = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00"))
            month = dt.month
        except Exception:
            month = None
    else:
        month = None
    
    if month is not None:
        is_early = False
        is_late = False
        
        if "basketball_nba" in sport:
            is_early = month in (10, 11)
            is_late = month in (3, 4)
        elif "americanfootball_nfl" in sport:
            is_early = month in (9, 10)
            is_late = month in (12, 1)
        elif "icehockey_nhl" in sport:
            is_early = month in (10, 11)
            is_late = month in (3, 4)
        elif "americanfootball_ncaaf" in sport:
            is_early = month in (8, 9)
            is_late = month in (11, 12)
        elif "basketball_ncaab" in sport:
            is_early = month in (11, 12)
            is_late = month in (3, 4)
        elif "basketball_wnba" in sport:
            is_early = month in (5, 6)
            is_late = month in (8, 9)
        elif "baseball_mlb" in sport:
            is_early = month in (4, 5)
            is_late = month in (8, 9)
        elif "soccer" in sport:
            is_early = month in (8, 9)
            is_late = month in (4, 5)
        elif "mma" in sport or "boxing" in sport:
            is_early = False
            is_late = False
        elif "tennis" in sport or "golf" in sport:
            is_early = False
            is_late = False
        
        if is_early:
            # Early season: player roles unsettled, minutes volatile
            w["context"] += 0.05  # game total, pace matter more
            w["market_clv"] += 0.08  # line movement signals role changes
            w["matchup"] -= 0.12
            w["roster_news"] += 0.05  # injury/minutes reports
        elif is_late:
            # Late season: roles established, load management
            w["matchup"] += 0.05
            w["context"] += 0.03
            w["market_clv"] -= 0.08
            w["roster_news"] += 0.05  # load management reports
    
    if game.get("postseason"):
        w["matchup"] += 0.08
        w["market_clv"] -= 0.08
        w["context"] += 0.02
    
    
    # Extended prop situational factors (verified side_game keys)
    
    # Player form & recent performance
    player_last5 = game.get("player_last5", {})
    if player_last5:
        w["matchup"] += 0.05  # recent form data available
    
    # Gamelog depth (backup-to-starter, minutes trend)
    player_gamelog = game.get("player_gamelog", {})
    if player_gamelog:
        games_played = len(player_gamelog)
        if games_played < 10:
            w["context"] += 0.05  # small sample, pace/game total more reliable
            w["matchup"] -= 0.03
        elif games_played > 50:
            w["matchup"] += 0.03  # established role
    
    # Absence delta (teammate injury redistribution)
    absence_delta = game.get("absence_delta", {})
    if absence_delta:
        w["matchup"] += 0.05  # role change signal
        w["roster_news"] += 0.03
    
    # Positional defense vs position (pos_def)
    pos_def = game.get("pos_def", {})
    if pos_def:
        w["matchup"] += 0.05  # positional matchup data
    
    # Live stats (in-game pace)
    live_stats = game.get("live_stats", {})
    if game.get("live") and live_stats:
        w["market_clv"] += 0.05  # in-game line movement
        w["context"] += 0.03  # live pace
    
    # Rest days (per-player)
    rest_days = game.get("rest_days", 1)
    opp_rest_days = game.get("opp_rest_days", 1)
    if rest_days >= 2 and opp_rest_days <= 1:
        w["context"] += 0.03  # player rest advantage
    
    # Schedule density
    density = game.get("density", "")
    if density in ("3in4", "4in5", "5in7"):
        w["context"] += 0.05  # fatigue for props
        w["roster_news"] += 0.03
    
    # Game total (pace funnel for props)
    game_total = game.get("game_total", 0)
    if game_total:
        w["context"] += 0.03  # pace context
        if game_total > 230:  # NBA high pace
            w["context"] += 0.02
            w["matchup"] -= 0.02
        elif game_total < 205:  # NBA low pace
            w["matchup"] += 0.02
            w["context"] -= 0.02
    
    # Weather (outdoor sports)
    weather = game.get("weather", {})
    wind = weather.get("wind_mph", 0)
    if wind >= 15:
        w["context"] += 0.05
        w["market_clv"] -= 0.05
    
    # Prop side (Over/Under)
    prop_side = game.get("prop_side", "").lower()
    if prop_side == "over":
        w["market_clv"] += 0.02  # public over bias
    elif prop_side == "under":
        w["market_clv"] -= 0.02
    
    # Injury flags
    injury_flags = ctx.get("injury_flags", [])
    if injury_flags:
        w["roster_news"] += 0.05
        w["market_clv"] -= 0.03
    
    # Live props
    if game.get("live"):
        w["market_clv"] += 0.10
        w["roster_news"] += 0.03
        w["matchup"] -= 0.13
    
    # Normalize
    total = sum(w.values())
    if total > 0:
        w = {k: v / total for k, v in w.items()}
    
    # Clamp each weight to minimum 0.05 AFTER normalization to prevent small values
    w = {k: max(0.05, v) for k, v in w.items()}
    
    # Re-normalize after clamp
    total = sum(w.values())
    if total > 0:
        w = {k: v / total for k, v in w.items()}
    
    return w


def blend_weights(
    adaptive: Dict[str, float],
    tuned: Dict[str, float],
    alpha: float = 0.3,
) -> Dict[str, float]:
    """
    Blend adaptive weights with CLV-tuned weights.
    
    alpha = weight on adaptive (0 = pure tuned, 1 = pure adaptive)
    Default 0.3: mostly tuned, adaptive provides situational adjustment
    """
    out = {}
    for k in CATEGORIES:
        a = adaptive.get(k, 0)
        t = tuned.get(k, 0)
        out[k] = (1 - alpha) * t + alpha * a
    
    # Renormalize
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    
    return out


# Default export
def get_weights(
    sport: str,
    market: str,
    game: dict,
    ctx: dict,
    tuned_weights: Optional[Dict[str, float]] = None,
    is_prop: bool = False,
) -> Dict[str, float]:
    """Main entry point: returns final blended weights."""
    if is_prop:
        adaptive = compute_prop_weights(game, ctx)
    else:
        adaptive = compute_adaptive_weights(sport, market, game, ctx)
    
    if tuned_weights:
        return blend_weights(adaptive, tuned_weights)
    return adaptive