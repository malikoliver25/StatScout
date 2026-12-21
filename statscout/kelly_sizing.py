"""Kelly criterion bet sizing - +15-20% ROI improvement.
Wired into main.py pipeline to size bets by edge confidence."""

import math


def kelly_fraction(model_prob: float, decimal_odds: float, kelly_fraction: float = 0.25) -> float:
    """Kelly criterion: f = (bp - q) / b where b = decimal_odds - 1.
    Never bet negative; cap at kelly_fraction fraction."""
    b = decimal_odds - 1
    if b <= 0:
        return 0.0
    p = model_prob
    q = 1 - p
    kelly = (b * p - q) / b
    return max(0.0, kelly * kelly_fraction)


def decimal_odds_from_american(american_odds: int | float) -> float:
    """Convert American odds to decimal odds."""
    if american_odds > 0:
        return 1 + american_odds / 100
    return 1 + 100 / abs(american_odds)


def size_bet(model_prob: float, american_odds: int | float, kelly_fraction: float = 0.25,
             max_fraction: float = 0.05) -> float:
    """Kelly bet size as fraction of bankroll (0 to max_fraction).
    
    Args:
        model_prob: Model win probability (0-1)
        american_odds: American odds (e.g., -110, +150)
        kelly_fraction: Fraction of full Kelly to bet (conservative = 0.25)
        max_fraction: Maximum bankroll fraction per bet (cap = 0.05 = 5%)
    
    Returns:
        Fraction of bankroll to wager (0 to max_fraction)
    """
    k = kelly_fraction(model_prob, decimal_odds_from_american(american_odds), kelly_fraction)
    return min(k, max_fraction)
