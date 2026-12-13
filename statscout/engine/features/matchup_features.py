"""
Matchup feature computation.
Pure functions with clear input/output contracts.
"""
from typing import Dict, Any, Optional
from ..constants import _DIVISIONS, _abbr, _get_home_field_advantage


def compute_matchup_features(game: Dict[str, Any], ctx: Dict[str, Any], ratings: Dict[str, float]) -> Dict[str, float]:
    """
    Compute matchup category features.
    
    Args:
        game: Game dict with sport, home_team, away_team, etc.
        ctx: Context dict with team ratings, injuries, etc.
        ratings: Team ratings dict {abbr: rating}
    
    Returns:
        Dict of feature names to values
    """
    sport = game.get("sport", "")
    home_team = game.get("home_team", "")
    away_team = game.get("away_team", "")
    
    features = {}
    
    # Team rating difference
    home_abbr = _abbr(home_team)
    away_abbr = _abbr(away_team)
    home_rating = ratings.get(home_abbr, 0.0)
    away_rating = ratings.get(away_abbr, 0.0)
    features["rating_diff"] = home_rating - away_rating
    
    # Division rivalry
    divisions = _DIVISIONS.get(game.get("sport", ""), {})
    home_div = divisions.get(_abbr(game.get("home_team", "")), "")
    away_div = divisions.get(_abbr(game.get("away_team", "")), "")
    features["is_divisional"] = 1.0 if home_div and home_div == away_div else 0.0
    
    # Home field advantage (league-specific)
    sport = game.get("sport", "")
    hfa = _get_home_field_advantage(sport)
    features["home_field_advantage"] = hfa
    
    return features