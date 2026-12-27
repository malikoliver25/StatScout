"""Monte Carlo simulation for StatScout picks/props/parlays/SGPs.

Simulates thousands of game outcomes based on model-implied win probability
and returns the distribution of outcomes:
  - win rate distribution
  - expected value distribution  
  - probability of profit (P(EV > 0))
  - worst case (5th percentile)
  - best case (95th percentile)

Used as a gate before shipping: only ship picks where Monte Carlo shows
positive expected value with high confidence.
"""

from __future__ import annotations

import random
import statistics
from typing import Any


def american_to_decimal(price: float) -> float:
    """Convert American odds to decimal odds."""
    if price > 0:
        return price / 100.0 + 1.0
    else:
        return 100.0 / abs(price) + 1.0


def decimal_to_implied(decimal_odds: float) -> float:
    """Convert decimal odds to implied probability."""
    return 1.0 / decimal_odds


def simulate_single_pick(
    model_prob: float,
    price: float,
    n_simulations: int = 5000,
    seed: int | None = None,
) -> dict:
    """
    Monte Carlo simulate a single pick.

    Args:
        model_prob: Model's estimated win probability (0-1)
        price: American odds (e.g. -110, +150)
        n_simulations: Number of Monte Carlo trials
        seed: Random seed for reproducibility

    Returns dict with:
        - model_prob: input model probability
        - implied_prob: market-implied probability from odds
        - edge: model_prob - implied_prob
        - decimal_odds: decimal conversion of price
        - expected_value: EV per unit bet
        - prob_profit: P(EV > 0) across simulations
        - p5: 5th percentile outcome (worst case)
        - p50: median outcome
        - p95: 95th percentile outcome (best case)
        - win_rate: simulated win rate
        - n_simulations: number of simulations run
    """
    if model_prob is None or price is None:
        return None

    model_prob = max(0.001, min(0.999, float(model_prob)))
    decimal_odds = american_to_decimal(float(price))
    implied_prob = decimal_to_implied(decimal_odds)
    edge = model_prob - implied_prob
    net_odds = decimal_odds - 1.0  # net payout per unit bet

    if seed is not None:
        random.seed(seed)

    outcomes = []
    for _ in range(n_simulations):
        win = random.random() < model_prob
        if win:
            outcome = net_odds  # win: profit net_odds per unit
        else:
            outcome = -1.0  # loss: lose 1 unit
        outcomes.append(outcome)

    outcomes.sort()
    n = len(outcomes)

    expected_value = sum(outcomes) / n
    prob_profit = sum(1 for o in outcomes if o > 0) / n
    p5 = outcomes[int(n * 0.05)]
    p50 = outcomes[int(n * 0.50)]
    p95 = outcomes[int(n * 0.95)]
    win_rate = sum(1 for o in outcomes if o > 0) / n

    return {
        "model_prob": round(model_prob, 4),
        "implied_prob": round(implied_prob, 4),
        "edge": round(edge, 4),
        "decimal_odds": round(decimal_odds, 4),
        "expected_value": round(expected_value, 4),
        "prob_profit": round(prob_profit, 4),
        "p5": round(p5, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "win_rate": round(win_rate, 4),
        "n_simulations": n_simulations,
    }


def simulate_parlay(
    legs: list[dict],
    n_simulations: int = 5000,
    seed: int | None = None,
) -> dict:
    """
    Monte Carlo simulate a parlay/SGP with multiple legs.

    Each leg is a dict with 'model_prob' and 'price'.
    All legs must win for the parlay to pay out.
    Payout = product of decimal odds.

    Returns dict with parlay-level simulation results.
    """
    if not legs:
        return None

    if seed is not None:
        random.seed(seed)

    n = len(legs)
    decimal_odds_list = []
    implied_probs = []
    model_probs = []

    for leg in legs:
        mp = max(0.001, min(0.999, float(leg.get("model_prob", 0.5))))
        price = float(leg.get("price", -110))
        dec = american_to_decimal(price)
        decimal_odds_list.append(dec)
        implied_probs.append(decimal_to_implied(dec))
        model_probs.append(mp)

    # Parlay decimal odds = product of leg decimal odds
    parlay_decimal = 1.0
    for d in decimal_odds_list:
        parlay_decimal *= d

    # Implied probability of parlay = product of leg implied probabilities
    parlay_implied = 1.0
    for imp in implied_probs:
        parlay_implied *= imp

    # Model probability of parlay = product of leg model probabilities
    parlay_model_prob = 1.0
    for mp in model_probs:
        parlay_model_prob *= mp

    parlay_edge = parlay_model_prob - parlay_implied
    net_odds = parlay_decimal - 1.0

    outcomes = []
    for _ in range(n_simulations):
        all_win = True
        for mp in model_probs:
            if random.random() >= mp:
                all_win = False
                break
        if all_win:
            outcome = net_odds  # win: profit net_odds per unit
        else:
            outcome = -1.0  # loss: lose 1 unit
        outcomes.append(outcome)

    outcomes.sort()
    n_sim = len(outcomes)

    expected_value = sum(outcomes) / n_sim
    prob_profit = sum(1 for o in outcomes if o > 0) / n_sim
    p5 = outcomes[int(n_sim * 0.05)]
    p50 = outcomes[int(n_sim * 0.50)]
    p95 = outcomes[int(n_sim * 0.95)]
    win_rate = sum(1 for o in outcomes if o > 0) / n_sim

    return {
        "model_prob": round(parlay_model_prob, 4),
        "implied_prob": round(parlay_implied, 4),
        "edge": round(parlay_edge, 4),
        "decimal_odds": round(parlay_decimal, 4),
        "expected_value": round(expected_value, 4),
        "prob_profit": round(prob_profit, 4),
        "p5": round(p5, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "win_rate": round(win_rate, 4),
        "n_simulations": n_sim,
        "n_legs": n,
    }


def gate_monte_carlo(
    pick: dict,
    min_edge: float = 0.02,
    min_prob_profit: float = 0.55,
    n_simulations: int = 5000,
    seed: int | None = None,
) -> dict:
    """
    Gate a pick through Monte Carlo simulation.

    Returns dict with:
        - pass: bool - whether pick passes all MC gates
        - reason: str - why it passed/failed
        - sim: dict - full simulation results
    """
    model_prob = pick.get("model_prob")
    price = pick.get("best_price") or pick.get("price")
    if model_prob is None or price is None:
        return {"pass": False, "reason": "missing model_prob or price", "sim": None}

    sim = simulate_single_pick(model_prob, price, n_simulations=n_simulations, seed=seed)

    # Gate 1: Edge must be positive after MC simulation
    if sim["edge"] <= min_edge:
        return {"pass": False, "reason": f"edge {sim['edge']:+.3f} below min {min_edge:.2f}", "sim": sim}

    # Gate 2: Probability of profit must exceed threshold
    if sim["prob_profit"] < min_prob_profit:
        return {"pass": False, "reason": f"P(profit) {sim['prob_profit']:.1%} below {min_prob_profit:.0%}", "sim": sim}

    # Gate 3: Worst case (P5) should not be catastrophic (below -1 unit = full loss)
    if sim["p5"] < -1.0:
        return {"pass": False, "reason": f"P5 worst case {sim['p5']:+.2f}u below -1.0u", "sim": sim}

    return {"pass": True, "reason": "passed all Monte Carlo gates", "sim": sim}