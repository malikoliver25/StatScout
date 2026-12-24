"""
Roster/player feature computation (injuries, news, depth charts).
Pure functions with clear input/output contracts.
"""
from typing import Dict, Any, List, Optional
from ..constants import _abbr


def compute_roster_features(game: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute roster/news category features.
    
    Args:
        game: Game dict with sport, home_team, away_team, etc.
        ctx: Context dict with injuries, news, depth charts, etc.
    
    Returns:
        Dict of feature names to values
    """
    features = {}
    
    # Injury impact
    home_injuries = ctx.get("home_injuries", [])
    away_injuries = ctx.get("away_injuries", [])
    
    features["home_injury_impact"] = _compute_injury_impact(home_injuries)
    features["away_injury_impact"] = _compute_injury_impact(away_injuries)
    features["injury_impact_diff"] = features["home_injury_impact"] - features["away_injury_impact"]
    
    # Key player status
    features["home_key_player_out"] = _has_key_player_out(home_injuries)
    features["away_key_player_out"] = _has_key_player_out(away_injuries)
    
    # QB change (NFL)
    features["home_qb_change"] = 1.0 if game.get("home_qb_change", False) else 0.0
    features["away_qb_change"] = 1.0 if game.get("away_qb_change", False) else 0.0
    
    # Depth chart strength
    features["home_depth_strength"] = _get_depth_strength(game.get("home_team", ""), "home", game)
    features["away_depth_strength"] = _get_depth_strength(game.get("away_team", ""), "away", game)
    
    # Player props: season average vs line
    if "prop_player" in game:
        features.update(_compute_prop_features(game))
    
    return features


def _compute_injury_impact(injuries: List[Dict]) -> float:
    """Compute total injury impact from list of injuries."""
    position_weights = {
        "QB": 1.0, "RB": 0.7, "WR": 0.6, "TE": 0.5,
        "LT": 0.6, "RT": 0.5, "C": 0.4, "G": 0.3,
        "DE": 0.5, "DT": 0.4, "LB": 0.5, "CB": 0.5, "S": 0.4,
        "K": 0.2, "P": 0.1,
    }
    
    status_weights = {
        "out": 1.0,
        "doubtful": 0.8,
        "questionable": 0.5,
        "probable": 0.2,
    }
    
    total = 0.0
    for inj in injuries:
        pos = inj.get("position", "").upper()
        status = inj.get("status", "").lower()
        pos_weight = position_weights.get(pos, 0.3)
        status_weight = status_weights.get(status, 0.3)
        total += pos_weight * status_weight
    
    return min(total, 1.0)


def _has_key_player_out(injuries: List[Dict]) -> float:
    """Check if key player (QB, RB1, WR1) is out."""
    key_positions = {"QB", "RB", "WR", "TE", "LT", "RT", "C", "DE", "DT", "LB", "CB", "S"}
    for inj in injuries:
        if inj.get("status", "").lower() == "out":
            pos = inj.get("position", "").upper()
            if pos in key_positions:
                return 1.0
    return 0.0


def _get_depth_strength(team: str, side: str, game: Dict) -> float:
    """Get depth chart strength for a team."""
    # Simplified - would integrate with depth charts
    return 0.5


def _compute_prop_features(game: Dict) -> Dict[str, float]:
    """Compute features for player props."""
    features = {}
    player = game.get("prop_player", "")
    market = game.get("market", "")
    line = game.get("point", 0)
    
    # Player's season average
    pstats = game.get("player_stats", {}).get(player.lower(), {})
    season_avg = pstats.get("avg", 0)
    
    if season_avg > 0 and line > 0:
        features["prop_vs_avg"] = (season_avg - line) / line
        features["prop_season_avg"] = season_avg
        features["prop_line"] = line
    
    # Usage rate
    usage = pstats.get("usage", 0)
    if usage > 0:
        features["prop_usage"] = usage
    
    # Recent trend
    recent = pstats.get("recent_avg", 0)
    if recent > 0 and season_avg > 0:
        features["prop_recent_trend"] = (recent - season_avg) / season_avg
    
    return features