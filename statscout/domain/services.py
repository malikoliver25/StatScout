"""
Domain services - Pure business logic for betting calculations.
No I/O, no external dependencies.
"""
from typing import List, Dict, Optional, Literal
from math import log, exp
from .models import Pick, GateConfig, BetType, Market


def calculate_kelly(edge: float, price: int, kelly_fraction: float = 0.25, 
                    max_kelly: float = 0.5) -> float:
    """
    Calculate Kelly bet size.
    
    Args:
        edge: Expected edge (decimal, e.g., 0.05 = 5%)
        price: American odds (e.g., -110, +150)
        kelly_fraction: Fraction of full Kelly to use
        max_kelly: Maximum Kelly fraction
    
    Returns:
        Recommended bet size as fraction of bankroll
    """
    if edge <= 0:
        return 0.0
    
    # Convert American odds to decimal odds
    if price > 0:
        decimal_odds = 1 + price / 100
    else:
        decimal_odds = 1 + 100 / abs(price)
    
    # Kelly formula: f = (bp - q) / b
    # where b = decimal_odds - 1, p = win_prob, q = 1 - p
    # edge = p * decimal_odds - 1
    # p = (edge + 1) / decimal_odds
    
    win_prob = (edge + 1) / decimal_odds
    b = decimal_odds - 1
    p = win_prob
    q = 1 - p
    
    kelly = (b * p - q) / b if b > 0 else 0
    kelly = max(0, kelly) * kelly_fraction
    
    return min(kelly, max_kelly)


def calculate_edge(win_prob: float, price: int) -> float:
    """
    Calculate edge from win probability and price.
    
    Args:
        win_prob: Model win probability (0-1)
        price: American odds
    
    Returns:
        Edge as decimal (e.g., 0.05 = 5%)
    """
    if price > 0:
        decimal_odds = 1 + price / 100
    else:
        decimal_odds = 1 + 100 / abs(price)
    
    return win_prob * decimal_odds - 1


def implied_probability(price: int) -> float:
    """Convert American odds to implied probability."""
    if price > 0:
        return 100 / (price + 100)
    else:
        return abs(price) / (abs(price) + 100)


def evaluate_pick(pick: Pick, gate: GateConfig) -> Dict:
    """
    Evaluate a pick against gate criteria.
    
    Returns:
        Dict with 'passes' bool and 'reasons' list
    """
    reasons = []
    
    if pick.edge < gate.min_edge:
        reasons.append(f"edge {pick.edge:.3f} < min_edge {gate.min_edge:.3f}")
    
    if pick.edge > gate.max_edge:
        reasons.append(f"edge {pick.edge:.3f} > max_edge {gate.max_edge:.3f}")
    
    if pick.confidence < gate.min_model_prob:
        reasons.append(f"confidence {pick.confidence:.3f} < min_model_prob {gate.min_model_prob:.3f}")
    
    # Check price limits
    if pick.price < gate.min_price:
        reasons.append(f"price {pick.price} < min_price {gate.min_price}")
    
    if pick.price > gate.max_price:
        reasons.append(f"price {pick.price} > max_price {gate.max_price}")
    
    return {
        "passes": len(reasons) == 0,
        "reasons": reasons,
    }


def filter_picks_by_gates(picks: List[Pick], gates: Dict[str, GateConfig]) -> List[Pick]:
    """Filter picks that pass their respective gates."""
    passing = []
    for pick in picks:
        gate = gates.get(pick.market.key)
        if not gate:
            continue
        result = evaluate_pick(pick, gate)
        if result["passes"]:
            passing.append(pick)
    return passing


def compute_position_size(pick: Pick, bankroll_units: int = 100, 
                          kelly_fraction: float = 0.25, 
                          cap_pct: float = 0.03,
                          max_kelly: float = 0.5) -> float:
    """
    Compute position size in units.
    
    Args:
        pick: The pick to size
        bankroll_units: Total bankroll in units
        kelly_fraction: Fraction of Kelly to use
        cap_pct: Maximum % of bankroll per bet
        max_kelly: Maximum Kelly fraction
    
    Returns:
        Position size in units
    """
    kelly_units = calculate_kelly(pick.edge, pick.price, kelly_fraction, max_kelly)
    max_units = bankroll_units * cap_pct
    return min(kelly_units, max_units)


def american_to_decimal(price: int) -> float:
    """Convert American odds to decimal odds."""
    if price > 0:
        return 1 + price / 100
    else:
        return 1 + 100 / abs(price)


def decimal_to_american(decimal: float) -> int:
    """Convert decimal odds to American odds."""
    if decimal >= 2:
        return int(round((decimal - 1) * 100))
    else:
        return int(round(-100 / (decimal - 1)))


def calculate_vig(price1: int, price2: int) -> float:
    """Calculate vig from two complementary prices."""
    imp1 = implied_probability(price1)
    imp2 = implied_probability(price2)
    return imp1 + imp2 - 1


def remove_vig(price1: int, price2: int) -> tuple:
    """Remove vig from two prices, return fair prices."""
    imp1 = implied_probability(price1)
    imp2 = implied_probability(price2)
    total = imp1 + imp2
    fair1 = imp1 / total
    fair2 = imp2 / total
    return decimal_to_american(1/fair1), decimal_to_american(1/fair2)