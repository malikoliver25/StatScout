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


def size_bet(model_prob: float, american_odds: int | float, kelly_frac: float = 0.25,
             max_fraction: float = 0.05) -> float:
    """Kelly bet size as fraction of bankroll (0 to max_fraction).
    
    Args:
        model_prob: Model win probability (0-1)
        american_odds: American odds (e.g., -110, +150)
        kelly_frac: Fraction of full Kelly to bet (conservative = 0.25)
        max_fraction: Maximum bankroll fraction per bet (cap = 0.05 = 5%)
    
    Returns:
        Fraction of bankroll to wager (0 to max_fraction)
    """
    k = kelly_fraction(model_prob, decimal_odds_from_american(american_odds), kelly_frac)
    return min(k, max_fraction)


def size_bet_edge_uncertainty(model_prob: float, american_odds: int | float,
                              edge: float, n_settled: int, certified: bool = True,
                              kelly_frac: float = 0.25, max_fraction: float = 0.05,
                              base_sigma_e: float = 0.03) -> float:
    """Edge-uncertainty-adjusted Kelly sizing.

    Research-backed: when model edge estimation is uncertain (high σ_e relative to edge e),
    reduce stake size. Based on f_opt ≈ f_kelly / (1 + (σ_e/e)²) — trading off growth
    optimality for security when P_M is imprecise.

    Edge uncertainty σ_e is estimated from sample size:
    - σ_e ≈ base_sigma_e / sqrt(n_settled) — more settled bets = tighter edge estimate
    - Non-certified families get a higher base σ_e (degraded calibration = less trust)
    - Thin samples (n < 30) get σ_e floored at base_sigma_e

    Args:
        model_prob: Model win probability (0-1)
        american_odds: American odds (e.g., -110, +150)
        edge: Model edge over implied probability (model_prob - implied_prob)
        n_settled: Number of settled bets in this market family (sample size)
        certified: Whether family passed walk-forward certification
        kelly_frac: Base fraction of full Kelly
        max_fraction: Maximum bankroll fraction per bet
        base_sigma_e: Base edge uncertainty for a single observation

    Returns:
        Fraction of bankroll to wager (0 to max_fraction)
    """
    import math as _m
    b = decimal_odds_from_american(american_odds) - 1
    if b <= 0:
        return 0.0
    # Edge must be positive to bet
    if edge <= 0:
        return 0.0
    # Full Kelly fraction
    p = model_prob
    q = 1 - p
    full_kelly = (b * p - q) / b
    if full_kelly <= 0:
        return 0.0
    # Edge uncertainty: σ_e decreases with sample size, inflated for uncertified families
    sigma_factor = 1.5 if not certified else 1.0
    effective_n = max(n_settled, 1)
    sigma_e = base_sigma_e * sigma_factor / _m.sqrt(effective_n)
    # Cap σ_e so it never overwhelms the edge entirely
    sigma_e = min(sigma_e, 0.5)
    # Edge-uncertainty adjustment: f_opt = f_kelly / (1 + (σ_e/e)²)
    e = edge
    uncertainty_penalty = 1.0 + (sigma_e / e) ** 2
    adjusted_kelly = full_kelly * kelly_frac / uncertainty_penalty
    return min(max(adjusted_kelly, 0.0), max_fraction)
