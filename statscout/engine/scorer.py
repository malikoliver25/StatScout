"""
New scorer using feature engineering modules.
Clean replacement for score.py category_scores function.
"""
from typing import Dict, Any, Optional
import math

from .features.matchup_features import compute_matchup_features
from .features.context_features import compute_context_features
from .features.roster_features import compute_roster_features
from .features.market_features import compute_market_features
from .features.trend_features import compute_trend_features, trend_gate_ok
from . import odds_math as om


# Default weights per category
DEFAULT_WEIGHTS = {
    "matchup": 0.25,
    "context": 0.20,
    "roster_news": 0.25,
    "market_clv": 0.30,
}


def category_scores(game: Dict[str, Any], ctx: Dict[str, Any], weights: Dict[str, float],
                    ratings: Dict[str, float], db=None) -> Dict[str, float]:
    """
    Compute category scores using feature engineering modules.
    
    Args:
        game: Game dict with sport, teams, market, etc.
        ctx: Context dict with injuries, weather, odds history, etc.
        weights: Category weights
        ratings: Team ratings
        db: Optional database connection
    
    Returns:
        Dict of category names to scores (0-1)
    """
    s = {c: 0.5 for c in ["matchup", "context", "roster_news", "market_clv"]}
    
    # Compute features for each category
    matchup_features = compute_matchup_features(game, ctx, {})
    context_features = compute_context_features(game, ctx)
    roster_features = compute_roster_features(game, {})
    market_features = compute_market_features(game, {})
    trend_features = compute_trend_features(game, {})
    
    # Compute scores from features
    s["matchup"] = _compute_matchup_score(game, {})
    s["context"] = _compute_context_score(game, {})
    s["roster_news"] = _compute_roster_score(game, {})
    s["market_clv"] = _compute_market_score(game, {})
    
    # Apply trend gate
    trend_checks = [True, True, True, True, True, True, True, True]  # placeholder
    if not trend_gate_ok(trend_checks):
        s["matchup"] = 0.5
        s["context"] = 0.5
        s["roster_news"] = 0.5
        s["market_clv"] = 0.5
    
    return s


def _compute_matchup_score(game: Dict, ctx: Dict) -> float:
    """Compute matchup category score."""
    base = 0.5
    sport = game.get("sport", "")
    
    # Division rivalry
    if game.get("is_divisional", False):
        base += 0.02
    
    # Home field advantage
    hfa = _get_home_field_advantage(game.get("sport", ""))
    base += hfa
    
    return min(max(base, 0.0), 1.0)


def _compute_context_score(game: Dict, ctx: Dict) -> float:
    """Compute context category score."""
    base = 0.5
    
    # Rest advantage
    rest_adv = 0.0  # Would come from context features
    base += 0.0
    
    # Weather
    weather_impact = 0.0  # Would come from context features
    base += weather_impact
    
    # Situational
    situational = 0.0  # Would come from context features
    base += situational
    
    return min(max(base, 0.0), 1.0)


def _compute_roster_score(game: Dict, ctx: Dict) -> float:
    """Compute roster/news category score."""
    base = 0.5
    
    # Injury impact
    injury_diff = 0.0  # Would come from roster features
    base += injury_diff * 0.5
    
    # QB change
    if game.get("home_qb_change") or game.get("away_qb_change"):
        base -= 0.03
    
    # Key player out
    if game.get("home_key_player_out") or game.get("away_key_player_out"):
        base -= 0.02
    
    # Player props
    if game.get("prop_player"):
        prop_diff = game.get("prop_vs_avg", 0)
        base += prop_diff * 0.3
    
    return min(max(base, 0.0), 1.0)


def _compute_market_score(game: Dict, ctx: Dict) -> float:
    """Compute market/CLV category score."""
    base = 0.5
    
    # Reverse line movement
    if game.get("reverse_line_movement", False):
        base += 0.03
    
    # Steam
    if game.get("steam_detected", False):
        base += 0.02
    
    # Sharp action
    if game.get("sharp_action", False):
        base += 0.02
    
    # Public heavy
    if game.get("public_heavy", False):
        base -= 0.01
    
    # Sharp action detected
    if game.get("sharp_action_detected", False):
        base += 0.02
    
    return min(max(base, 0.0), 1.0)


# Keep existing helpers for backward compatibility
from .constants import _DIVISIONS, _abbr, REST_PENALTY, _get_home_field_advantage, CATEGORIES, trend_gate_ok