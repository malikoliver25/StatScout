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

Enhancements:
  - Correlation matrix for same-game parlay legs (QB+WR positive correlation)
  - Higher default simulation count (50,000 vs 5,000)
  - Live odds sensitivity check vs price at model fire time
  - Variance-adjusted Kelly sizing from Monte Carlo outcomes
"""

from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------
# Correlation matrix for same-game parlay legs
# ---------------------------------------------------------------------------
# Same-game parlay legs are correlated: QB+WR both having big games move
# together. Using independent coin flips overestimates SGP win probability.
# These are per-pair correlation adjustments applied to leg win probabilities
# when simulating SGPs.
# ---------------------------------------------------------------------------

CORRELATION_MATRIX: dict[tuple[str, str], float] = {
    # QB + primary WR: strong positive correlation
    ("QB", "WR1"): 0.25,
    ("WR1", "QB"): 0.25,
    # QB + RB: moderate positive (game script)
    ("QB", "RB1"): 0.10,
    ("RB1", "QB"): 0.10,
    # QB + defense: negative (if QB lights up, defense likely struggled)
    ("QB", "DEF"): -0.15,
    ("DEF", "QB"): -0.15,
    # Two WRs on same team: moderate positive (targets compete but volume rises)
    ("WR1", "WR2"): 0.08,
    ("WR2", "WR1"): 0.08,
    # Teammates on same side of ball: slight positive (team performance)
    ("same_team_offense"): 0.05,
    # Opponents: slight negative (zero-sum)
    ("opponent"): -0.05,
}


def apply_correlation(
    legs: list[dict],
) -> list[dict]:
    """
    Adjust leg win probabilities for same-game correlation.

    For each pair of legs on the same team/event, adjust one leg's probability
    based on the other's outcome direction. This prevents overestimating SGP
    win probability when legs are positively correlated (both win or both lose
    together based on game script).

    Args:
        legs: List of leg dicts with 'model_prob', 'player', 'market', 'team'

    Returns:
        List of leg dicts with adjusted 'model_prob' values
    """
    import copy

    adjusted = copy.deepcopy(legs)

    for i, leg_i in enumerate(adjusted):
        for j, leg_j in enumerate(adjusted):
            if i >= j:
                continue

            # Determine correlation type
            corr = 0.0
            same_team = (
                leg_i.get("team") and leg_j.get("team")
                and leg_i["team"] == leg_j["team"]
            )
            same_player = leg_i.get("player") == leg_j.get("player")

            if same_player:
                continue  # Don't correlate a player with themselves

            if same_team:
                # Same team, different players: slight positive correlation
                corr = CORRELATION_MATRIX.get("same_team_offense", 0.05)
                # QB + WR1 gets stronger correlation
                if _is_qb_wr_pair(leg_i, leg_j):
                    corr = CORRELATION_MATRIX.get(("QB", "WR1"), 0.25)
            else:
                # Opponents: slight negative correlation
                corr = CORRELATION_MATRIX.get("opponent", -0.05)

            if corr != 0:
                # Adjust leg_j's probability based on leg_i's model_prob
                # Higher correlation means leg_j's outcome is more tied to leg_i
                adjustment = corr * (leg_i["model_prob"] - 0.5) * 2.0
                leg_j["model_prob"] = max(
                    0.001, min(0.999, leg_j["model_prob"] + adjustment)
                )

    return adjusted


def _is_qb_wr_pair(leg_a: dict, leg_b: dict) -> bool:
    """Check if two legs form a QB+WR1 pair."""
    pos_a = leg_a.get("position", "").upper()
    pos_b = leg_b.get("position", "").upper()
    return (pos_a == "QB" and pos_b == "WR") or (pos_b == "QB" and pos_a == "WR")


# ---------------------------------------------------------------------------
# Core simulation functions
# ---------------------------------------------------------------------------


def simulate_single_pick(
    model_prob: float,
    price: float,
    n_simulations: int = 50000,
    seed: int | None = None,
) -> dict | None:
    """
    Monte Carlo simulate a single pick.

    Args:
        model_prob: Model's estimated win probability (0-1)
        price: American odds (e.g. -110, +150)
        n_simulations: Number of Monte Carlo trials (default 50,000)
        seed: Random seed for reproducibility

    Returns dict with model_prob, implied_prob, edge, decimal_odds,
    expected_value, prob_profit, p5, p50, p95, win_rate, n_simulations.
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

    # Variance of outcomes (for Kelly sizing)
    variance = sum((o - expected_value) ** 2 for o in outcomes) / n
    std_dev = math.sqrt(variance)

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
        "std_dev": round(std_dev, 4),
        "variance": round(variance, 4),
    }


def simulate_parlay(
    legs: list[dict],
    n_simulations: int = 50000,
    seed: int | None = None,
    apply_corr: bool = True,
) -> dict | None:
    """
    Monte Carlo simulate a parlay/SGP with multiple legs.

    Each leg is a dict with 'model_prob' and 'price'.
    All legs must win for the parlay to pay out.
    Payout = product of decimal odds.

    If apply_corr is True, same-game correlations are applied first.
    """
    if not legs:
        return None

    # Apply correlation adjustments for SGPs
    if apply_corr and len(legs) > 1:
        legs = apply_correlation(legs)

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

    # Variance of outcomes (for Kelly sizing)
    variance = sum((o - expected_value) ** 2 for o in outcomes) / n_sim
    std_dev = math.sqrt(variance)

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
        "std_dev": round(std_dev, 4),
        "variance": round(variance, 4),
    }


# ---------------------------------------------------------------------------
# Kelly sizing from Monte Carlo variance
# ---------------------------------------------------------------------------


def kelly_from_mc(
    sim: dict,
    price: float,
    kelly_fraction: float = 0.25,
    max_kelly: float = 0.10,
) -> dict:
    """
    Compute Kelly fraction using Monte Carlo variance instead of point estimate.

    Uses the variance of simulated outcomes to size bets more conservatively
    when uncertainty is high. A bet with wide outcome spread gets smaller
    Kelly than one with tight outcomes, even at the same edge.

    Args:
        sim: Monte Carlo simulation result dict
        price: American odds
        kelly_fraction: Fraction of full Kelly to use (default 0.25 = quarter Kelly)
        max_kelly: Maximum Kelly fraction to ever bet (default 0.10 = 10% of bankroll)

    Returns dict with kelly_fraction, kelly_units, rationale
    """
    edge = sim["edge"]
    std_dev = sim["std_dev"]
    net_odds = american_to_decimal(price) - 1.0

    if edge <= 0 or std_dev <= 0:
        return {
            "kelly_fraction": 0.0,
            "kelly_units": 0.0,
            "rationale": "no edge or no variance",
        }

    # Full Kelly = edge / net_odds (for even-money-ish bets)
    # More precisely: edge / (net_odds^2) for non-even-money
    full_kelly = edge / (net_odds * net_odds)

    # Variance penalty: higher std_dev = smaller Kelly
    # If std_dev > edge, reduce Kelly substantially
    variance_penalty = min(1.0, edge / max(std_dev, 0.001))

    adjusted_kelly = full_kelly * variance_penalty * kelly_fraction
    adjusted_kelly = min(adjusted_kelly, max_kelly)
    adjusted_kelly = max(0.0, adjusted_kelly)

    return {
        "kelly_fraction": round(adjusted_kelly, 4),
        "kelly_units": round(adjusted_kelly, 4),
        "full_kelly": round(full_kelly, 4),
        "variance_penalty": round(variance_penalty, 4),
        "rationale": f"edge={edge:+.3f}, std_dev={std_dev:.3f}, variance_penalty={variance_penalty:.2f}",
    }


# ---------------------------------------------------------------------------
# Live odds sensitivity check
# ---------------------------------------------------------------------------


def price_moved_against(
    model_price: float,
    current_price: float,
    max_move_cents: int = 10,
) -> dict | None:
    """
    Check if the line has moved against the model since it fired.

    Args:
        model_price: Price when model generated the pick
        current_price: Current market price
        max_move_cents: Maximum acceptable move in cents (default 10 = $0.10)

    Returns dict with moved_against bool, move_cents, and reason.
    Returns None if prices can't be compared.
    """
    if model_price is None or current_price is None:
        return None

    model_dec = american_to_decimal(float(model_price))
    current_dec = american_to_decimal(float(current_price))

    # Convert to implied probability and compare
    model_imp = decimal_to_implied(model_dec)
    current_imp = decimal_to_implied(current_dec)

    # Move in cents = difference in implied probability * 100
    move_cents = (current_imp - model_imp) * 100

    # Positive move_cents = market-implied prob went up = line moved against us
    # (we need a higher win rate to break even)
    moved_against = move_cents > max_move_cents

    return {
        "moved_against": moved_against,
        "move_cents": round(move_cents, 1),
        "model_price": model_price,
        "current_price": current_price,
        "model_implied": round(model_imp, 4),
        "current_implied": round(current_imp, 4),
        "reason": (
            f"line moved {move_cents:+.1f}c against model"
            if moved_against
            else f"line move {move_cents:+.1f}c acceptable"
        ),
    }


# ---------------------------------------------------------------------------
# Gating function
# ---------------------------------------------------------------------------


def gate_monte_carlo(
    pick: dict,
    min_edge: float = 0.02,
    min_prob_profit: float = 0.55,
    n_simulations: int = 50000,
    seed: int | None = None,
    check_live_odds: bool = False,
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

    # Optional: check if live odds moved against us
    if check_live_odds and pick.get("model_price") is not None:
        live_check = price_moved_against(
            pick["model_price"], price, max_move_cents=10
        )
        if live_check and live_check["moved_against"]:
            return {
                "pass": False,
                "reason": f"live odds moved {live_check['move_cents']:+.1f}c against model",
                "sim": None,
                "live_check": live_check,
            }

    sim = simulate_single_pick(
        model_prob, price, n_simulations=n_simulations, seed=seed
    )

    # Gate 1: Edge must be positive after MC simulation
    if sim["edge"] <= min_edge:
        return {
            "pass": False,
            "reason": f"edge {sim['edge']:+.3f} below min {min_edge:.2f}",
            "sim": sim,
        }

    # Gate 2: Probability of profit must exceed threshold
    if sim["prob_profit"] < min_prob_profit:
        return {
            "pass": False,
            "reason": f"P(profit) {sim['prob_profit']:.1%} below {min_prob_profit:.0%}",
            "sim": sim,
        }

    # Gate 3: Worst case (P5) should not be catastrophic (below -1 unit = full loss)
    if sim["p5"] < -1.0:
        return {
            "pass": False,
            "reason": f"P5 worst case {sim['p5']:+.2f}u below -1.0u",
            "sim": sim,
        }

    return {"pass": True, "reason": "passed all Monte Carlo gates", "sim": sim}


def gate_parlay_monte_carlo(
    legs: list[dict],
    min_edge: float = 0.05,
    min_prob_profit: float = 0.60,
    n_simulations: int = 50000,
    seed: int | None = None,
) -> dict:
    """
    Gate a parlay/SGP through Monte Carlo simulation.

    Parlays need higher edge than singles because vig compounds.
    Default min_edge=0.05 (5%), min_prob_profit=0.60 (60%).
    """
    if not legs:
        return {"pass": False, "reason": "no legs", "sim": None}

    sim = simulate_parlay(
        legs, n_simulations=n_simulations, seed=seed, apply_corr=True
    )

    if sim is None:
        return {"pass": False, "reason": "simulation failed", "sim": None}

    # Gate 1: Edge must be positive after MC simulation
    if sim["edge"] <= min_edge:
        return {
            "pass": False,
            "reason": f"edge {sim['edge']:+.3f} below min {min_edge:.2f}",
            "sim": sim,
        }

    # Gate 2: Probability of profit must exceed threshold
    if sim["prob_profit"] < min_prob_profit:
        return {
            "pass": False,
            "reason": f"P(profit) {sim['prob_profit']:.1%} below {min_prob_profit:.0%}",
            "sim": sim,
        }

    # Gate 3: Worst case (P5) should not be catastrophic
    if sim["p5"] < -1.0:
        return {
            "pass": False,
            "reason": f"P5 worst case {sim['p5']:+.2f}u below -1.0u",
            "sim": sim,
        }

    return {"pass": True, "reason": "passed all Monte Carlo gates", "sim": sim}
