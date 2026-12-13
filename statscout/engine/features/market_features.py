"""
Market/CLV feature computation (line movement, public betting, sharp action).
Pure functions with clear input/output contracts.
"""
from typing import Dict, Any, Optional


def compute_market_features(game: Dict[str, Any], ctx: Dict[str, Any], db=None) -> Dict[str, float]:
    """
    Compute market/CLV category features.
    
    Args:
        game: Game dict with sport, market, odds, etc.
        ctx: Context dict with odds history, public betting, etc.
        db: Optional database connection for opening line queries
    
    Returns:
        Dict of feature names to values
    """
    features = {}
    
    # Line movement
    opening_spread = game.get("opening_spread")
    current_spread = game.get("current_spread")
    opening_total = game.get("opening_total")
    current_total = game.get("current_total")
    
    if opening_spread is not None and current_spread is not None:
        features["spread_movement"] = current_spread - opening_spread
        features["spread_movement_abs"] = abs(features["spread_movement"])
    
    if opening_total is not None and current_total is not None:
        features["total_movement"] = current_total - opening_total
        features["total_movement_abs"] = abs(features["total_movement"])
    
    # Reverse line movement
    features["reverse_line_movement"] = 1.0 if ctx.get("reverse_line_movement", False) else 0.0
    features["steam_detected"] = 1.0 if ctx.get("steam_detected", False) else 0.0
    features["sharp_action"] = 1.0 if ctx.get("sharp_action_detected", False) else 0.0
    
    # Public vs sharp money
    public_pct = ctx.get("public_betting_pct", 0.5)
    features["public_pct"] = public_pct
    features["public_heavy"] = 1.0 if public_pct > 0.65 else 0.0
    
    sharp_side = ctx.get("sharp_side")
    if sharp_side:
        features["sharp_side_home"] = 1.0 if sharp_side == "home" else 0.0
        features["sharp_side_away"] = 1.0 if sharp_side == "away" else 0.0
    
    money_vs_tickets = ctx.get("money_vs_tickets", 0.0)
    features["money_vs_tickets"] = money_vs_tickets
    features["sharp_money_vs_public"] = 1.0 if money_vs_tickets > 0.15 else 0.0
    
    # Consensus
    consensus = ctx.get("consensus_pick")
    features["consensus_home"] = 1.0 if consensus == "home" else 0.0
    features["consensus_away"] = 1.0 if consensus == "away" else 0.0
    
    # Opening line value (devigged)
    if db and "event_id" in game:
        features.update(_get_opening_line_features(game))
    
    return features


def _get_opening_line_features(game: Dict) -> Dict[str, float]:
    """Get opening line features from database."""
    # Placeholder - would query opening snapshots
    return {
        "opening_edge": 0.0,
        "opening_line_value": 0.0,
    }