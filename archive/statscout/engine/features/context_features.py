"""
Context feature computation (injuries, weather, rest, situational).
Pure functions with clear input/output contracts.
"""
from typing import Dict, Any, Optional, List
from ..constants import REST_PENALTY


def compute_context_features(game: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute context category features.
    
    Args:
        game: Game dict with sport, home_team, away_team, etc.
        ctx: Context dict with injuries, weather, rest, etc.
    
    Returns:
        Dict of feature names to values
    """
    features = {}
    
    # Rest days penalty
    home_rest = game.get("home_rest_days", 7)
    away_rest = game.get("away_rest_days", 7)
    rest_diff = home_rest - away_rest
    
    if rest_diff <= -2:
        features["rest_advantage"] = REST_PENALTY.get(abs(rest_diff), 0.0)
    elif rest_diff >= 2:
        features["rest_advantage"] = -REST_PENALTY.get(rest_diff, 0.0)
    else:
        features["rest_advantage"] = 0.0
    
    # Travel distance (if available)
    travel_diff = _get_travel_distance_diff(ctx)
    features["travel_advantage"] = travel_diff
    
    # Situational factors
    features["is_primetime"] = 1.0 if game.get("is_primetime", False) else 0.0
    features["is_divisional"] = 1.0 if game.get("is_divisional", False) else 0.0
    features["revenge_game"] = 1.0 if game.get("revenge_game", False) else 0.0
    features["lookahead_game"] = 1.0 if game.get("lookahead_game", False) else 0.0
    features["letdown_game"] = 1.0 if game.get("letdown_game", False) else 0.0
    
    # Weather impact
    weather = ctx.get("weather", {})
    features["weather_impact"] = _compute_weather_impact(weather)
    
    # Altitude (for NFL/NCAAF)
    if "altitude" in ctx:
        features["altitude_advantage"] = _compute_altitude_advantage(ctx["altitude"])
    
    return features


def _get_travel_distance_diff(ctx: Dict[str, Any]) -> float:
    """Calculate travel distance advantage."""
    home_travel = ctx.get("home_travel_miles", 0)
    away_travel = ctx.get("away_travel_miles", 0)
    # Away team traveling far is disadvantaged
    if away_travel > home_travel + 500:
        return -0.02
    elif home_travel > away_travel + 500:
        return 0.02
    return 0.0


def _compute_weather_impact(weather: Dict[str, Any]) -> float:
    """Compute weather impact on scoring."""
    impact = 0.0
    
    wind = weather.get("wind_speed")
    if wind and wind > 15:
        impact -= 0.02
    
    precip = weather.get("precipitation")
    if precip and precip > 0.1:
        impact -= 0.015
    
    temp = weather.get("temperature")
    if temp and temp < 20:
        impact -= 0.01
    
    if weather.get("dome", False):
        impact = 0.0  # No weather impact in dome
    
    return max(impact, -0.05)  # Cap at -5%


def _compute_altitude_advantage(altitude: float) -> float:
    """Compute altitude advantage (e.g., Denver)."""
    if altitude > 5000:
        return 0.03  # Significant altitude advantage
    elif altitude > 3000:
        return 0.015
    return 0.0