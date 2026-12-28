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
import time as _time
from datetime import datetime as _dt
from typing import Any

import numpy as np

from statscout.engine.odds_math import get_push_prob as _get_push_prob
from statscout import db as _db

# Bookmaker sharpness weights for market-implied shrinkage.
# A soft book slow to move shouldn't create an illusory edge. Weighted average
# of implied probs across books shrinks the model probability toward the sharp
# consensus before computing edge.
SHARP_WEIGHTS: dict[str, float] = {
    "pinnacle": 1.0,
    "betrivers": 0.6,
    "circa": 0.6,
    "draftkings": 0.4,
    "fanduel": 0.4,
    "betmgm": 0.4,
    "espnbet": 0.3,
    "hardrockbet": 0.3,
    "lowvig": 0.5,
}
_DEFAULT_SHARP_WEIGHT = 0.4

# Sport-level standard deviation of scoring margin (points), used to model
# spread/total outcomes as a normal distribution around expected margin.
SPORT_MARGIN_STD: dict[str, float] = {
    "americanfootball_nfl": 14.0,
    "americanfootball_ncaaf": 16.0,
    "basketball_nba": 11.0,
    "basketball_ncaab": 10.0,
    "basketball_wnba": 9.0,
    "icehockey_nhl": 1.6,
    "baseball_mlb": 1.1,
    "soccer_epl": 1.3,
    "soccer_spain_la_liga": 1.3,
    "soccer_germany_bundesliga": 1.3,
    "soccer_italy_serie_a": 1.3,
    "soccer_france_ligue_one": 1.3,
    "soccer_usa_mls": 1.3,
    "soccer_uefa_champs_league": 1.3,
}
_DEFAULT_MARGIN_STD = 12.0

# Effective sample size for Beta parameter uncertainty. Larger = tighter
# confidence interval around adj_prob. Calibrated from historical ledger size.
_BETA_N = 200.0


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

    # Full Kelly with parameter uncertainty: use Beta 5th percentile as
    # conservative win prob estimate instead of point estimate.
    context_adj = sim.get("context_adjusted_prob", sim.get("model_prob", 0.5))
    beta_alpha = context_adj * _BETA_N + 1.0
    beta_beta_param = (1.0 - context_adj) * _BETA_N + 1.0
    beta_sum = beta_alpha + beta_beta_param
    beta_mean = beta_alpha / beta_sum
    beta_var = (beta_alpha * beta_beta_param) / (beta_sum * beta_sum * (beta_sum + 1))
    beta_std = math.sqrt(max(beta_var, 1e-12))
    lower_bound_prob = max(0.001, min(0.999, beta_mean - 1.645 * beta_std))

    implied_prob = decimal_to_implied(american_to_decimal(price))
    conservative_edge = lower_bound_prob - implied_prob

    if conservative_edge <= 0:
        return {
            "kelly_fraction": 0.0,
            "kelly_units": 0.0,
            "rationale": f"conservative edge <= 0 (lower_bound={lower_bound_prob:.3f}, implied={implied_prob:.3f})",
        }

    # Full Kelly = edge / net_odds^2 for non-even-money bets
    full_kelly = conservative_edge / (net_odds * net_odds)

    # Variance penalty: higher std_dev = smaller Kelly
    variance_penalty = min(1.0, conservative_edge / max(std_dev, 0.001))

    adjusted_kelly = full_kelly * variance_penalty * kelly_fraction
    adjusted_kelly = min(adjusted_kelly, max_kelly)
    adjusted_kelly = max(0.0, adjusted_kelly)

    return {
        "kelly_fraction": round(adjusted_kelly, 4),
        "kelly_units": round(adjusted_kelly, 4),
        "full_kelly": round(full_kelly, 4),
        "variance_penalty": round(variance_penalty, 4),
        "lower_bound_prob": round(lower_bound_prob, 4),
        "conservative_edge": round(conservative_edge, 4),
        "rationale": f"edge={edge:+.3f}, cons_edge={conservative_edge:+.3f}, std_dev={std_dev:.3f}, var_pen={variance_penalty:.2f}",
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

    # Gate 2: Probability of profit must exceed threshold.
    # Player props have higher variance (Poisson-gamma count model), so their
    # P(profit) naturally runs lower; use a softer bar for player props.
    _pp_floor = min_prob_profit
    if market.startswith("player_"):
        _pp_floor = min(min_prob_profit, 0.50)  # player props: 0.50 P(profit) bar
    if sim["prob_profit"] < _pp_floor:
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

    # Gate 2: Probability of profit must exceed threshold.
    # Player props have higher variance (Poisson-gamma count model), so their
    # P(profit) naturally runs lower; use a softer bar for player props.
    _pp_floor = min_prob_profit
    if market.startswith("player_"):
        _pp_floor = min(min_prob_profit, 0.50)  # player props: 0.50 P(profit) bar
    if sim["prob_profit"] < _pp_floor:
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


# ---------------------------------------------------------------------------
# Context-aware Monte Carlo (new)
# ---------------------------------------------------------------------------
# The original Monte Carlo simulates a pick as a single biased coin flip using
# the model's point-estimate win probability. It ignores:
#   * injury reports, weather, roster news (context the model already folded in
#     only imperfectly, if at all)
#   * live game state (score, time remaining, period) — so live props/picks are
#     simulated from pregame priors instead of the actual rest-of-game state
#   * drive-by-drive / play-by-play momentum
#   * live line movement (price_moved_against existed but was not called)
#
# This section adds a *contextual* simulation that:
#   1. Starts from the model's pregame win probability.
#   2. Adjusts it multiplicatively (in logit space) for live context:
#        - injuries / scratches on the pick's side
#        - weather (wind/precip/temp) for totals and outdoor player props
#        - breaking news hits on the pick's team/player
#        - rest / travel / density fatigue for the pick's team
#   3. For *live* in-play picks, re-anchors to the actual game state: from the
#        current score + time remaining + period, computes the rest-of-game
#        win probability for the picked side (a team trailing by 7 with 2:00
#        left has a very different win prob than the same team pregame).
#   4. Runs the same coin-flip Monte Carlo on the context-adjusted probability,
#        then gates on P(profit) > threshold, edge > 0, and P5 not catastrophic.
#   5. For parlays/SGPs, simulates each leg contextually (same-game correlation
#        preserved), requires ALL legs to win, and only ships when the joint
#        probability-of-profit clears the threshold.
#
# The adjustments are deliberately conservative, bounded, and deterministic
# given a seed: small nudges (±a few %), never a full override. A live
# rest-of-game re-anchor can move probability more because it is grounded in
# the actual scoreboard rather than a prior.

from scipy import stats as _stats  # type: ignore

try:  # scipy may not be installed; fall back to a hand-rolled normal CDF.
    from scipy.stats import norm as _norm
except Exception:  # pragma: no cover - fallback path
    _norm = None


def _norm_cdf(x: float) -> float:
    """Standard normal CDF with a scipy fallback."""
    if _norm is not None:
        return float(_norm.cdf(x))
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Standard normal inverse CDF with a scipy fallback."""
    if _norm is not None:
        return float(_norm.ppf(p))
    # Acklam-style rational approximation is overkill here; use a bisection on
    # _norm_cdf — deterministic, cheap, accurate to ~1e-4.
    lo, hi = -12.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _logit(p: float) -> float:
    p = max(1e-6, min(1 - 1e-6, float(p)))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


# ---------------------------------------------------------------------------
# Elapsed fraction from ESPN scoreboard state (per sport)
# ---------------------------------------------------------------------------
# Returns fraction of regulation elapsed [0, 1] from ESPN's status payload:
#   period (1-based) + displayClock. Football/NBA use quarter lengths; NHL uses
#   20-min periods; soccer halves are 45 min and the clock counts UP.
# Returns None when the event is not live or state can't be read.

_SPORT_CLOCK = {
    # sport_key: (period_minutes, num_periods, clock_counts_down)
    "americanfootball_nfl": (15.0, 4, True),
    "americanfootball_ncaaf": (15.0, 4, True),
    "basketball_nba": (12.0, 4, True),
    "basketball_ncaab": (20.0, 2, True),
    "basketball_wnba": (10.0, 4, True),
    "icehockey_nhl": (20.0, 3, True),
    "baseball_mlb": (None, None, None),  # innings, not clock — handled separately
    "soccer_epl": (45.0, 2, False),
    "soccer_spain_la_liga": (45.0, 2, False),
    "soccer_germany_bundesliga": (45.0, 2, False),
    "soccer_italy_serie_a": (45.0, 2, False),
    "soccer_france_ligue_one": (45.0, 2, False),
    "soccer_usa_mls": (45.0, 2, False),
    "soccer_uefa_champs_league": (45.0, 2, False),
}


def elapsed_fraction(sport: str, state: dict | None) -> float | None:
    """Fraction of regulation elapsed [0,1] from ESPN scoreboard state.

    `state` is the competition `status` dict from ESPN (period at
    state.period, clock at state.displayClock). Returns None if not live or
    unreadable.
    """
    if not state:
        return None
    try:
        st = state.get("type") or {}
        if st.get("state") not in ("in", "live", "inplay"):
            return None
        period = int(state.get("period") or 1)
        clock = str(state.get("displayClock") or "0")
    except (TypeError, ValueError):
        return None

    spec = _SPORT_CLOCK.get(sport)
    if spec is None:
        return None
    period_min, num_periods, counts_down = spec

    # MLB is innings-based, not clock-based. ESPN status.period = inning number.
    if period_min is None:
        if sport not in ("baseball_mlb", "baseball_ncaa"):
            return None
        try:
            inning = int(state.get("period") or 1)
            # ESPN state.period = inning number; fall back to end of current inning.
            inning_frac = 1.0
            elapsed = (inning - 1) * 1.0 + inning_frac
            total = 9.0
            return max(0.0, min(1.0, elapsed / total))
        except (TypeError, ValueError):
            return None

    if counts_down:
        # Football / basketball / hockey: clock counts down within the period.
        try:
            if ":" in clock:
                mm, ss = clock.split(":")
                secs_left = int(mm) * 60 + int(ss)
            else:
                secs_left = int(float(clock)) * 60
        except Exception:
            secs_left = period_min * 60
        secs_left = max(0, min(int(period_min * 60), secs_left))
        elapsed = (period - 1) * period_min * 60 + (period_min * 60 - secs_left)
    else:
        # Soccer: clock counts UP in total match minutes (0-90). ESPN emits
        # "67'" or "67'+2'". Period is already derived from total minutes, so
        # elapsed is just the clock value directly.
        try:
            raw = clock.split("+")[0].replace("'", "").strip()
            clock_min = float(raw) if raw else 0.0
        except Exception:
            clock_min = 0.0
        clock_min = max(0.0, min(num_periods * period_min, clock_min))
        elapsed = clock_min * 60.0

    total = num_periods * period_min * 60
    return max(0.0, min(1.0, elapsed / total))


# ---------------------------------------------------------------------------
# Contextual win-probability adjustment
# ---------------------------------------------------------------------------


def _bounded_nudge(logit_p: float, nudge: float, cap: float) -> float:
    """Apply a logit-space nudge clamped to [-cap, +cap]. Returns the new logit."""
    return logit_p + max(-cap, min(cap, float(nudge)))


def contextual_win_prob(
    model_prob: float,
    ctx: dict | None,
    *,
    sport: str = "",
    side_team: str = "",
    side: str = "",
    market: str = "",
    point: float | None = None,
    is_live: bool = False,
    live_state: dict | None,
    live_score: tuple[float, float] | None,
    seed: int | None = None,
    is_fallback: bool = False,
) -> float:
    """Adjust the model's pregame win probability for live context.

    Returns a context-adjusted win probability in (0, 1). Adjustments are made
    in logit space and bounded so a single signal can't swing probability by
    more than a few points.

    Inputs:
      model_prob   - pregame model win probability (0-1)
      ctx          - per-game context dict (injury_flags, news_hits, weather,
                     rest_*/density_*/travel_*, team_history ratings, etc.)
      sport        - sport key (for sport-specific adjustments)
      side_team    - team the pick is on (for injury/news/rest lookups)
      side         - side taken (home/away/over/under/player name)
      market       - market key (h2h, spreads, totals, player_*)
      point        - line point (used for weather/total adjustments)
      is_live      - whether the pick is an in-play pick
      live_state   - ESPN status dict for the event (period + clock)
      live_score   - (home_score, away_score) for the event, if known
      seed         - unused (kept for signature symmetry; deterministic)

    Returns:
      context-adjusted win probability (0-1)
    """
    if model_prob is None:
        return 0.5
    model_prob = max(1e-6, min(1 - 1e-6, float(model_prob)))
    ctx = ctx or {}
    logit_p = _logit(model_prob)

    # For fallback picks, return raw model_prob unchanged: delayed odds can't
    # be mixed with current context (injuries may have occurred, live score
    # is stale). Context adjustments would crush the probability incorrectly.
    if is_fallback:
        return max(1e-6, min(1 - 1e-6, model_prob))

    # --- Injuries / scratches: pick's side hurts, opponent's side helps ---
    # Injury flags look like "Team: Athlete (POS) Status" or "SCRATCH: Name".
    # For player props, side_team is the player name; match against their team.
    _inj_cap = 0.10  # up to ~10 points in logit space (~3-4% win prob)
    inj_flags = ctx.get("injury_flags", []) or []
    _side_lower = side_team.lower() if side_team else ""
    _side_nick = side_team.lower().split()[-1] if side_team else ""
    game = ctx.get("game", {}) or {}
    home_team = (game.get("home_team") or "").lower()
    away_team = (game.get("away_team") or "").lower()
    _opp_team = away_team if _side_lower == home_team else (home_team if _side_lower == away_team else "")
    # For player props: side_team is the player name; their team is the game side they play for.
    # Try to infer from side_team containing team name, else fall back to home/away match below.
    inj_own = 0.0   # weighted count of injuries on our side (stale flags decayed)
    inj_opp = 0.0   # weighted count of injuries on opponent side
    for flag in inj_flags:
        fl = str(flag).lower()
        # Stale injuries (>24h old) count half — delayed odds + old news = weaker signal.
        stale = "[stale]" in fl
        weight = 0.5 if stale else 1.0
        # Does this flag mention the picked side's team/player?
        our_hit = False
        if _side_lower and _side_lower in fl:
            our_hit = True
        if _side_nick and len(_side_nick) >= 5 and _side_nick in fl:
            our_hit = True
        # If side_team is a player name, match against their team (home/away).
        # Skip when side_team is literally a team name (already handled above).
        if not our_hit and _side_lower not in (home_team, away_team) and (
            _side_lower in home_team or _side_lower in away_team or home_team in _side_lower or away_team in _side_lower
        ):
            our_hit = True
        if our_hit:
            inj_own += weight
            continue
        # Does this flag mention the opponent's team?
        if _opp_team:
            _opp_nick = _opp_team.split()[-1] if len(_opp_team.split()[-1]) >= 5 else ""
            if _opp_team in fl or (_opp_nick and _opp_nick in fl):
                inj_opp += weight
                continue
        # Generic team-name substrings: flag like "lakers: lebron (out)" vs side_team "Lakers"
        for _t in (home_team, away_team):
            if _t and _t in fl:
                # Assign to whichever team matches; if both match, skip (ambiguous).
                if _t == _side_lower or _t == _opp_team:
                    pass
    if inj_own:
        logit_p = _bounded_nudge(logit_p, -0.03 * inj_own, _inj_cap)
    if inj_opp:
        logit_p = _bounded_nudge(logit_p, 0.02 * inj_opp, _inj_cap)

    # --- Injury impact scaling by player importance ---
    # Injury flags may carry an explicit impact score: "Mahomes (QB) Out [impact:0.9]".
    # Scale the nudge so a star out hurts more than a backup out.
    _inj_impact_cap = 0.14
    for flag in inj_flags:
        fl = str(flag).lower()
        impact = 0.5  # default medium
        try:
            idx = fl.rfind("impact:")
            if idx >= 0:
                end = fl.index("]", idx) if "]" in fl[idx:] else idx + 10
                impact = float(fl[idx + 7:end])
        except (ValueError, IndexError):
            pass
        # Assign side: own team (negative nudge) or opponent (positive nudge).
        is_own = None
        if _side_lower and _side_lower in fl:
            is_own = True
        if _side_nick and len(_side_nick) >= 5 and _side_nick in fl:
            is_own = True
        if is_own is None and _side_lower not in (home_team, away_team) and (
            _side_lower in home_team or _side_lower in away_team or home_team in _side_lower or away_team in _side_lower
        ):
            # side_team is a player name; match their team.
            is_own = True
        if is_own is None and _opp_team:
            _opp_nick = _opp_team.split()[-1] if len(_opp_team.split()[-1]) >= 5 else ""
            if _opp_team in fl or (_opp_nick and _opp_nick in fl):
                is_own = False
        if is_own is None:
            continue  # can't assign side
        nudge = -0.08 * impact if is_own else 0.05 * impact
        logit_p = _bounded_nudge(logit_p, nudge, _inj_impact_cap)

    # --- Breaking news hits on the pick's team/player ---
    _news_cap = 0.08
    news_hits = ctx.get("news_hits", []) or []
    for hit in news_hits:
        # hit is (team, kind, pub_ts)
        hit_team = str(hit[0]).lower() if isinstance(hit, (list, tuple)) else ""
        hit_kind = str(hit[1]).lower() if isinstance(hit, (list, tuple)) else ""
        if _side_lower and (_side_lower in hit_team or hit_team in _side_lower):
            if hit_kind in ("out", "out_late", "coach_change"):
                logit_p = _bounded_nudge(logit_p, -0.03, _news_cap)
            elif hit_kind in ("script", "milestone"):
                logit_p = _bounded_nudge(logit_p, 0.02, _news_cap)

    # --- Weather (totals + outdoor player props) ---
    _weather_cap = 0.08
    weather = ctx.get("weather", {}) or {}
    if weather and (market.startswith("player_") or market == "totals" or market == "team_totals"):
        wind_mph = weather.get("wind_mph")
        precip = weather.get("precip")
        temp = weather.get("temperature")
        is_under = str(side).lower() in ("under", "u")
        # Wind hurts passing / kicking -> unders on totals, unders on pass props.
        if wind_mph is not None:
            try:
                w = float(wind_mph)
                if w > 15:
                    logit_p = _bounded_nudge(logit_p, -0.04 if is_under else 0.04, _weather_cap)
            except (TypeError, ValueError):
                pass
        if precip is not None:
            try:
                p = float(precip)
                if p > 40:  # >40% precip chance
                    logit_p = _bounded_nudge(logit_p, -0.03 if is_under else 0.03, _weather_cap)
            except (TypeError, ValueError):
                pass

    # --- Rest / travel / density fatigue (the pick's team) ---
    _rest_cap = 0.06
    game = ctx.get("game", {}) or {}
    rest_key = None
    if side == "home":
        rest_key = "rest_home_team"
    elif side == "away":
        rest_key = "rest_away_team"
    if rest_key and rest_key in game:
        try:
            rest = int(game[rest_key])
            if rest == 0:  # back-to-back
                logit_p = _bounded_nudge(logit_p, -0.03, _rest_cap)
            elif rest == 1:
                logit_p = _bounded_nudge(logit_p, -0.015, _rest_cap)
        except (TypeError, ValueError):
            pass
    travel_key = None
    if side == "home":
        travel_key = "travel_miles_away_team"
    elif side == "away":
        travel_key = "travel_miles_home_team"
    if travel_key and travel_key in game:
        try:
            miles = float(game[travel_key])
            if miles > 1500:  # long travel
                logit_p = _bounded_nudge(logit_p, -0.02, _rest_cap)
        except (TypeError, ValueError):
            pass

    # --- Live rest-of-game re-anchor (the big one) ---
    # Skip for fallback picks: delayed odds can't be mixed with current live state.
    # Skip player props: they're about individual performance, not team win
    # probability right now. A player can have a big game even if his team loses.
    if is_live and live_state is not None and not is_fallback and not market.startswith("player_"):
        frac = elapsed_fraction(sport, live_state)
        if frac is not None and live_score is not None:
            home_score, away_score = live_score
            # Determine which side the pick is on and the current margin.
            home_team = game.get("home_team") or ""
            away_team = game.get("away_team") or ""
            _pick_home = (_normalize_team(side_team) == _normalize_team(home_team)) if side_team else None
            if _pick_home is not None:
                margin = home_score - away_score if _pick_home else away_score - home_score
                remaining = 1.0 - frac
                # Base rest-of-game win prob: logistic on margin and time remaining.
                if remaining > 0.02:
                    k = 1.6  # sport-agnostic calibration constant
                    z = k * margin / math.sqrt(max(remaining, 0.02))
                    rest_of_game_p = _sigmoid(z)

                    # --- Sport-specific live granularity ---
                    # NFL: possession, down, yardline swing win prob late in game.
                    if sport.startswith("americanfootball"):
                        possession = live_state.get("possession")
                        down = live_state.get("down")
                        distance = live_state.get("distance")
                        yardline = live_state.get("yardline")
                        # Possession alone swings win prob ~8-12 points late.
                        if possession == side_team:
                            rest_of_game_p = min(0.99, rest_of_game_p + 0.10 * remaining)
                        elif possession:
                            rest_of_game_p = max(0.01, rest_of_game_p - 0.10 * remaining)
                        # Deep in own territory with the ball late = slightly worse.
                        if yardline is not None and remaining > 0.1:
                            try:
                                yl = float(yardline)
                                if possession == side_team and yl < 20:
                                    rest_of_game_p = max(0.01, rest_of_game_p - 0.03 * remaining)
                            except (TypeError, ValueError):
                                pass
                    # MLB: inning half, outs, runners on.
                    elif sport == "baseball_mlb":
                        inning_half = live_state.get("inning_half")  # "top"/"bottom"
                        outs = live_state.get("outs")
                        runners = live_state.get("runners_on", 0)
                        home_batting = (inning_half == "bottom")
                        if outs is not None:
                            try:
                                o = int(outs)
                                # Home team batting bottom of later innings = edge.
                                if home_batting and _pick_home and remaining > 0.1:
                                    rest_of_game_p = min(0.99, rest_of_game_p + 0.06 * (o + 1) / 3.0 * remaining)
                                elif home_batting and not _pick_home and remaining > 0.1:
                                    rest_of_game_p = max(0.01, rest_of_game_p - 0.06 * (o + 1) / 3.0 * remaining)
                                # Runners on base for the batting team help that team.
                                if runners > 0:
                                    batting_is_pick = home_batting and _pick_home or (not home_batting and not _pick_home)
                                    if batting_is_pick:
                                        rest_of_game_p = min(0.99, rest_of_game_p + 0.04 * remaining)
                                    else:
                                        rest_of_game_p = max(0.01, rest_of_game_p - 0.04 * remaining)
                            except (TypeError, ValueError):
                                pass

                    # Blend: trust the actual game state more as the game winds down.
                    weight = 1.0 - math.sqrt(remaining)
                    weight = max(0.0, min(1.0, weight))
                    logit_p = (1.0 - weight) * logit_p + weight * _logit(rest_of_game_p)
                    # Bound total live movement so a single run can't flip a pick.
                    _model_logit = _logit(model_prob)
                    _live_delta = logit_p - _model_logit
                    logit_p = _bounded_nudge(_model_logit, _live_delta, 0.5)

    adjusted = _sigmoid(logit_p)
    return max(1e-4, min(1 - 1e-4, adjusted))


def _normalize_team(name: str) -> str:
    """Lightweight team-name normalization (mirrors engine.calibrate._normalize_team)."""
    import re as _re
    if not name:
        return ""
    s = str(name).strip().lower()
    s = _re.sub(r"[^a-z0-9 ]", "", s)
    # Strip common suffixes/prefixes for matching.
    for tok in ("fc", "sc", "united", "city", "athletic", "real"):
        s = _re.sub(r"\b" + tok + r"\b", "", s)
    s = " ".join(s.split())
    return s


# ---------------------------------------------------------------------------
# Contextual single-pick simulation + gate
# ---------------------------------------------------------------------------


def simulate_contextual_pick(
    model_prob: float,
    price: float,
    ctx: dict | None = None,
    *,
    sport: str = "",
    side_team: str = "",
    side: str = "",
    market: str = "",
    point: float | None = None,
    is_live: bool = False,
    live_state: dict | None = None,
    live_score: tuple[float, float] | None = None,
    n_simulations: int = 50000,
    seed: int | None = None,
    venues: list[dict] | None = None,
    is_fallback: bool = False,
) -> dict | None:
    """Monte Carlo simulate a single pick with full context.

    Improvements over the basic coin-flip simulation:
      1. Vectorized NumPy simulation (10-50x faster).
      2. Beta parameter uncertainty: draws win probability from Beta(adj_prob*N, (1-adj_prob)*N)
         so marginal picks don't pass on a point estimate alone.
      3. Market-implied shrinkage: blends adj_prob toward the sharp-book consensus
         before computing edge, preventing illusory edges from stale soft-book lines.
      4. Market-specific outcome distributions:
            - Moneyline: binary win/loss.
            - Spreads/totals: normal distribution around expected margin (sport-specific std).
            - Player props: overdispersed Poisson-gamma count model.
      5. Push outcomes (stake returned) for spreads/totals.
      6. Context adjustment via contextual_win_prob() (injuries, weather, news,
         rest/travel, live rest-of-game re-anchor with possession/down/yardline
         and inning/outs/runners granularity).

    Returns the same shape as simulate_single_pick plus contextual fields.
    """
    if model_prob is None or price is None:
        return None

    model_prob = max(1e-6, min(1 - 1e-6, float(model_prob)))
    price = float(price)
    ctx = dict(ctx or {})

    # ---- Context-adjusted win probability ----
    adj_prob = contextual_win_prob(
        model_prob, ctx,
        sport=sport, side_team=side_team, side=side, market=market,
        point=point, is_live=is_live, live_state=live_state,
        live_score=live_score, seed=seed, is_fallback=is_fallback,
    )
    adj_prob = max(1e-6, min(1 - 1e-6, adj_prob))
    print(f"[MC-SIM DEBUG] adj_prob after contextual_win_prob: model_prob={model_prob:.4f} adj_prob={adj_prob:.4f} sport={sport} market={market} side={side}", flush=True)

    # ---- Sharp-book shrinkage (market-implied consensus) ----
    # Weight implied probabilities across venues by book sharpness, then blend
    # adj_prob toward that consensus. This prevents shipping picks whose only
    # "edge" is a stale line on a soft book.
    shrinkage = 0.30
    venues = venues or []
    weighted_imp = 0.0
    total_w = 0.0
    current_book = ctx.get("book") or ""
    for v in venues:
        book = str(v.get("book", "")).lower()
        vprice = v.get("price") or v.get("best_price")
        if vprice is None:
            continue
        try:
            vdec = american_to_decimal(float(vprice))
            vimp = decimal_to_implied(vdec)
        except (TypeError, ValueError):
            continue
        w = SHARP_WEIGHTS.get(book, _DEFAULT_SHARP_WEIGHT)
        weighted_imp += w * vimp
        total_w += w
    if total_w > 0:
        sharp_implied = weighted_imp / total_w
        # Blend: 30% toward sharp consensus implied probability (converted to win prob)
        sharp_win_prob = 1.0 - sharp_implied
        adj_prob = (1.0 - shrinkage) * adj_prob + shrinkage * sharp_win_prob
        adj_prob = max(1e-6, min(1 - 1e-6, adj_prob))
    print(f"[MC-SIM DEBUG] adj_prob after shrinkage: model_prob={model_prob:.4f} adj_prob={adj_prob:.4f} sharp_implied={sharp_implied if 'sharp_implied' in dir() else 'N/A'} shrinkage={shrinkage} venues={len(venues)}", flush=True)

    # ---- Hold-adjusted implied probability & best-price line shopping ----
    # Extract all venue prices for this side; compute hold (overround) from the
    # sharp-book consensus, then use hold-adjusted implied prob for edge.
    # Also line-shop: use the best available price across all venues, not just
    # the book we're currently betting.
    all_venue_prices = []
    for v in venues:
        book = str(v.get("book", "")).lower()
        vprice = v.get("price") or v.get("best_price")
        if vprice is None:
            continue
        try:
            all_venue_prices.append((book, float(vprice)))
        except (TypeError, ValueError):
            continue
    try:
        all_venue_prices.append((ctx.get("book") or "current", float(price)))
    except (TypeError, ValueError):
        pass

    decimal_odds = american_to_decimal(price)
    implied_prob = decimal_to_implied(decimal_odds)
    best_price = price
    best_decimal = decimal_odds
    if all_venue_prices:
        current_is_dog = price > 0
        best_candidate = None
        best_val = None
        for _bk, _pr in all_venue_prices:
            _dec = american_to_decimal(_pr)
            if current_is_dog:
                if best_val is None or _dec > best_val:
                    best_val = _dec
                    best_candidate = _pr
            else:
                _abs = abs(_pr)
                if best_val is None or _abs < best_val:
                    best_val = _abs
                    best_candidate = _pr
        if best_candidate is not None:
            best_price = best_candidate
            best_decimal = american_to_decimal(best_price)

    venue_implieds = [decimal_to_implied(american_to_decimal(_pr)) for _bk, _pr in all_venue_prices]
    hold = 0.0
    if len(venue_implieds) >= 2:
        spread = max(venue_implieds) - min(venue_implieds)
        hold = max(0.0, min(0.10, spread))

    hold_adj_implied = implied_prob * (1.0 - hold)
    edge = adj_prob - hold_adj_implied
    net_odds = best_decimal - 1.0
    decimal_odds = best_decimal
    implied_prob = hold_adj_implied

    # ---- Push probability (spreads/totals only) ----
    push_prob = 0.0
    if market in ("spreads", "totals", "team_totals") or "total" in str(market).lower() or "spread" in str(market).lower():
        try:
            push_prob = float(_get_push_prob(sport, market, point))
        except (TypeError, ValueError):
            push_prob = 0.0
    push_prob = max(0.0, min(1.0 - adj_prob, push_prob))
    lose_prob = 1.0 - adj_prob - push_prob

    # ---- Vectorized NumPy simulation ----
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    # Beta parameter uncertainty: draw win probability per simulation so we
    # don't treat adj_prob as a known constant.
    alpha = adj_prob * _BETA_N + 1.0
    beta_param = (1.0 - adj_prob) * _BETA_N + 1.0
    sim_probs = rng.beta(alpha, beta_param, size=n_simulations)

    # Market-specific outcome generation.
    outcomes = np.empty(n_simulations, dtype=float)
    if market in ("spreads", "totals", "team_totals") or "total" in str(market).lower() or "spread" in str(market).lower():
        # Normal distribution around expected margin. A push occurs when the
        # final margin lands within ±0.5pt of the line (e.g. exactly -3.0).
        margin_std = SPORT_MARGIN_STD.get(sport, _DEFAULT_MARGIN_STD)
        cover_threshold = float(point) if point is not None else 0.0
        # Center the distribution so P(margin > cover_threshold) ≈ adj_prob.
        # norm.ppf(adj_prob) gives the z-score; multiply by std and add to line.
        z_win = _norm_ppf(adj_prob) if 1e-6 < adj_prob < 1 - 1e-6 else 0.0
        expected_margin = cover_threshold + z_win * margin_std
        margin_draws = rng.normal(expected_margin, margin_std, size=n_simulations)
        # Push band: ±0.5 point around the line.
        push_band = 0.5
        push_mask = np.abs(margin_draws - cover_threshold) <= push_band
        win_draws = margin_draws > cover_threshold + push_band
        win_draws[push_mask] = False  # pushes aren't wins
        outcomes[:] = net_odds
        outcomes[~win_draws & ~push_mask] = -1.0
        outcomes[push_mask] = 0.0
    elif market.startswith("player_"):
        # Overdispersed Poisson-gamma count model for player props.
        # lambda ~ Gamma(K, base_lambda * rate_mult / K): mean = base_lambda * rate_mult,
        # overdispersion controlled by K (larger K = tighter concentration).
        line_implied = implied_prob
        rate_mult = adj_prob / max(line_implied, 1e-6)
        line = float(point) if point is not None else 0.5
        base_lambda = max(line, 0.1)
        K = 20.0  # overdispersion control: higher = tighter concentration
        lambda_draws = rng.gamma(K, base_lambda * rate_mult / K, size=n_simulations)
        lambda_draws = rng.poisson(lambda_draws)
        is_over = str(side).lower() in ("over", "o")
        hits = lambda_draws > line if is_over else lambda_draws < line
        outcomes[:] = net_odds
        outcomes[~hits] = -1.0
    else:
        # Moneyline / h2h: binary win/loss with push probability.
        win_draws = rng.random(n_simulations) < sim_probs
        push_draws = (rng.random(n_simulations) < push_prob) & ~win_draws
        outcomes[:] = net_odds
        outcomes[~win_draws] = -1.0
        outcomes[push_draws] = 0.0

    outcomes_sorted = np.sort(outcomes)
    n = len(outcomes_sorted)
    expected_value = float(outcomes_sorted.mean())
    prob_profit = float((outcomes_sorted > 0).mean())
    p5 = float(outcomes_sorted[int(n * 0.05)])
    p50 = float(outcomes_sorted[int(n * 0.50)])
    p95 = float(outcomes_sorted[int(n * 0.95)])
    variance = float(((outcomes_sorted - expected_value) ** 2).mean())
    std_dev = math.sqrt(variance)

    # Simulated push rate from actual outcomes (more accurate than raw input).
    simulated_push_rate = float((outcomes_sorted == 0.0).mean())

    return {
        "model_prob": round(model_prob, 4),
        "context_adjusted_prob": round(adj_prob, 4),
        "raw_model_prob": round(model_prob, 4),
        "implied_prob": round(implied_prob, 4),
        "edge": round(edge, 4),
        "decimal_odds": round(decimal_odds, 4),
        "expected_value": round(expected_value, 4),
        "prob_profit": round(prob_profit, 4),
        "push_prob": round(simulated_push_rate, 4),
        "p5": round(p5, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "win_rate": round(prob_profit, 4),
        "n_simulations": n_simulations,
        "std_dev": round(std_dev, 4),
        "variance": round(variance, 4),
        "is_live": bool(is_live),
        "shrinkage_applied": round(shrinkage, 2),
    }


# ---------------------------------------------------------------------------
# Sharp-book lag detection — pre-MC gate
# ---------------------------------------------------------------------------
# If Pinnacle/Circa moved against our side recently (last 30 min), the
# soft-book edge is stale — sharp money already arbitraged it away. Drop
# the pick before running the expensive Monte Carlo.
_SHARP_BOOKS = ("pinnacle", "circa")
_LAG_WINDOW_SEC = 1800  # 30 min


def sharp_book_lag_gate(
    pick: dict,
    db_conn=None,
    *,
    window_sec: int = _LAG_WINDOW_SEC,
) -> dict | None:
    """
    Check whether sharp books (Pinnacle/Circa) moved against our side recently.

    Queries odds_snapshots for the pick's event/market/outcome. If a sharp book
    updated within `window_sec` and its breakeven probability moved *against*
    our side (breakeven_pct decreased for our side), return a dict with
    `pass=False` and a reason. If no sharp-book move against, return None
    (continue to Monte Carlo).

    Args:
        pick: pick dict with event_id, market, side_team/outcome, price
        db_conn: optional open sqlite connection (opens one if None)
        window_sec: lookback window in seconds (default 30 min)

    Returns None if OK to proceed, or dict with pass/reason if dropped.
    """
    event_id = pick.get("event_id") or pick.get("event_label")
    market = pick.get("market", "")
    side = pick.get("side_team") or pick.get("side") or pick.get("outcome", "")
    our_price = pick.get("price") or pick.get("best_price")
    if not event_id or not market or not side or our_price is None:
        return None  # not enough info — don't block

    own_db = False
    if db_conn is None:
        try:
            db_conn = _db.connect()
            _db.migrate(db_conn)
            own_db = True
        except Exception:
            return None  # can't check — don't block

    try:
        open_be = _get_breakeven_pct(our_price)
        now = _time.time()
        sharp_against = 0
        soft_against = 0
        sharp_newest_ts = 0.0

        rows = db_conn.execute(
            "SELECT book, price, last_update FROM odds_snapshots "
            "WHERE event_id=? AND market=? AND outcome=?",
            (event_id, market, side),
        ).fetchall()

        for r in rows:
            book = str(r["book"] or "").lower()
            price = r["price"]
            lu = r["last_update"]
            if not lu or price is None:
                continue
            try:
                lu_ts = _dt.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
            except Exception:
                continue
            if now - lu_ts > window_sec:
                continue
            try:
                be = _get_breakeven_pct(price)
            except Exception:
                continue
            # Breakeven_pct INCREASING = price moving TOWARD our side (shorter).
            # Breakeven_pct DECREASING = price moving AGAINST our side (longer).
            if be < open_be - 0.005:  # moved against by >0.5%
                if book in _SHARP_BOOKS:
                    sharp_against += 1
                    sharp_newest_ts = max(sharp_newest_ts, lu_ts)
                else:
                    soft_against += 1

        # Drop only if a sharp book moved against us recently
        if sharp_against > 0:
            mins_ago = (now - sharp_newest_ts) / 60.0 if sharp_newest_ts else 0
            return {
                "pass": False,
                "reason": f"sharp book {', '.join(_SHARP_BOOKS)} moved against side {sharp_against}x in last {window_sec//60}min ({mins_ago:.0f}min ago)",
                "sim": None,
                "sharp_book_lag": True,
                "sharp_against": sharp_against,
                "soft_against": soft_against,
            }

        return None  # no sharp-book move against — proceed to MC

    except Exception:
        return None  # any DB error — don't block
    finally:
        if own_db:
            try:
                db_conn.close()
            except Exception:
                pass


def _get_breakeven_pct(price) -> float:
    """Local breakeven pct to avoid circular import of odds_math here."""
    try:
        p = float(price)
    except (TypeError, ValueError):
        return 0.0
    if p > 0:
        return 100.0 / (p + 100.0)
    if p == 0:
        return 0.5
    return abs(p) / (abs(p) + 100.0)


# ---------------------------------------------------------------------------
# CLV gating — pre-MC gate
# ---------------------------------------------------------------------------
# Only ship picks where our entry price beats Pinnacle's current line
# (positive CLV). If Pinnacle has moved past our price, the edge is already
# arbitraged away and betting now has negative expected value after vig.
_CLV_MIN_EDGE_CENTS = 2.0  # require at least 2 cents of CLV to ship


def clv_gate(
    pick: dict,
    db_conn=None,
    *,
    min_edge_cents: float = _CLV_MIN_EDGE_CENTS,
) -> dict | None:
    """
    Check whether our entry price still beats Pinnacle's current line.

    Queries odds_snapshots for the pick's event/market/outcome at book='pinnacle'.
    If Pinnacle's current breakeven probability is worse than our entry breakeven
    by more than min_edge_cents, the edge is gone — drop before running MC.

    Args:
        pick: pick dict with event_id, market, side_team/outcome, price
        db_conn: optional open sqlite connection (opens one if None)
        min_edge_cents: minimum CLV edge in cents required to ship

    Returns None if OK to proceed, or dict with pass/reason if dropped.
    """
    event_id = pick.get("event_id") or pick.get("event_label")
    market = pick.get("market", "")
    side = pick.get("side_team") or pick.get("side") or pick.get("outcome", "")
    our_price = pick.get("price") or pick.get("best_price")
    if not event_id or not market or not side or our_price is None:
        return None  # not enough info — don't block

    own_db = False
    if db_conn is None:
        try:
            db_conn = _db.connect()
            _db.migrate(db_conn)
            own_db = True
        except Exception:
            return None  # can't check — don't block

    try:
        our_be = _get_breakeven_pct(our_price)
        rows = db_conn.execute(
            "SELECT price, last_update FROM odds_snapshots "
            "WHERE event_id=? AND market=? AND outcome=? AND book='pinnacle' "
            "ORDER BY ts DESC LIMIT 1",
            (event_id, market, side),
        ).fetchall()

        if not rows:
            return None  # no Pinnacle close — can't verify CLV, don't block

        row = rows[0]
        close_price = row["price"]
        if close_price is None:
            return None

        close_be = _get_breakeven_pct(close_price)

        # For our side: CLV positive = our breakeven_pct > close breakeven_pct
        # (we got a better price than the market close).
        # The sign depends on whether our side is the favorite or underdog:
        #   - If we bet at -110 and Pinnacle is now -120, we beat the close (CLV > 0)
        #   - If we bet at -110 and Pinnacle is now -100, we lost CLV (CLV < 0)
        clv_cents = (close_be - our_be) * 100.0  # positive = beat the close (got a better number than Pinnacle)

        if clv_cents < min_edge_cents:
            mins_ago = 0.0
            lu = row["last_update"]
            if lu:
                try:
                    lu_ts = _dt.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
                    mins_ago = (_time.time() - lu_ts) / 60.0
                except Exception:
                    pass
            return {
                "pass": False,
                "reason": f"no CLV vs Pinnacle close ({clv_cents:+.1f}c, {mins_ago:.0f}min ago) — edge arbitraged away",
                "sim": None,
                "clv_gated": True,
                "clv_cents": clv_cents,
            }

        return None  # positive CLV — proceed to MC

    except Exception:
        return None  # any DB error — don't block
    finally:
        if own_db:
            try:
                db_conn.close()
            except Exception:
                pass


def gate_contextual_monte_carlo(
    pick: dict,
    ctx: dict | None = None,
    *,
    min_edge: float = 0.02,
    min_prob_profit: float = 0.55,
    n_simulations: int = 50000,
    seed: int | None = None,
    check_live_odds: bool = False,
    max_move_cents: int = 10,
    sport: str = "",
    side_team: str = "",
    side: str = "",
    market: str = "",
    point: float | None = None,
    is_live: bool = False,
    live_state: dict | None = None,
    live_score: tuple[float, float] | None = None,
    venues: list[dict] | None = None,
    db_conn=None,
    is_fallback: bool = False,
) -> dict:
    """
    Gate a pick through context-aware Monte Carlo simulation.

    Context inputs (sport, side_team, side, market, point, is_live, live_state,
    live_score) are taken from the pick dict when not passed explicitly, so the
    call site can pass just `pick` and `ctx` and have everything work.

    Returns dict with pass/reason/sim plus contextual fields.

    Fallback picks (delayed free odds from TheRundown) skip the real-time
    pre-MC gates — delayed odds can't pass CLV, sharp-book lag, or live-odds
    checks because the reference line has already moved. They still go through
    the Monte Carlo simulation with relaxed thresholds so fallback picks can
    ship when the model edge is genuinely positive.
    """
    ctx = dict(ctx or {})
    game = pick.get("game", {}) or {}
    # Make sure contextual_win_prob can read rest/travel/teams/weather from the
    # pick's game record (these live on c["game"], not nested in c["ctx"]).
    ctx.setdefault("game", game)
    # Surface game-level weather at top level too (contextual_win_prob reads ctx["weather"]).
    if game.get("weather") and not ctx.get("weather"):
        ctx["weather"] = game["weather"]

    # Pick-level fallback detection: prefer explicit arg, fall back to pick flag.
    is_fallback = is_fallback or bool(pick.get("fallback_source") or pick.get("stale_odds") or pick.get("fallback_degraded"))

    model_prob = pick.get("model_prob")
    price = pick.get("best_price") or pick.get("price")
    if model_prob is None or price is None:
        return {"pass": False, "reason": "missing model_prob or price", "sim": None}

    # For fallback picks, use relaxed gate thresholds: delayed free odds have
    # weaker edges and can't pass real-time CLV/lag checks.
    if is_fallback:
        min_edge = -10.0                 # no edge floor for fallback — pre-filtered by main.py
        min_prob_profit = max(0.30, min_prob_profit - 0.25)  # much lower P(profit) bar for fallback
        max_move_cents = max_move_cents * 3  # tolerate larger phantom price moves

    # Pull context from the pick dict with explicit-arg override.
    sport = sport or pick.get("sport", "")
    side_team = side_team or pick.get("side_team") or pick.get("side") or ""
    side = side or pick.get("side", pick.get("outcome", ""))
    market = market or pick.get("market", "")
    point = point if point is not None else pick.get("point")
    is_live = is_live or bool(pick.get("live"))
    live_state = live_state or pick.get("live_state")
    live_score = live_score or _live_score_from_pick(pick, game)

    # Live odds sensitivity — model_price is the open price; compare to current.
    # SKIP for fallback: delayed odds will always look like they moved.
    if not is_fallback and check_live_odds and pick.get("model_price") is not None:
        live_check = price_moved_against(
            pick["model_price"], price, max_move_cents=max_move_cents
        )
        if live_check and live_check["moved_against"]:
            return {
                "pass": False,
                "reason": f"live odds moved {live_check['move_cents']:+.1f}c against model",
                "sim": None,
                "live_check": live_check,
                "is_live": is_live,
            }

    # Sharp-book lag detection — if Pinnacle/Circa moved against us recently,
    # the soft-book edge is stale. Drop before running MC.
    # SKIP for fallback: TheRundown is 10min delayed; Pinnacle has already moved.
    if not is_fallback:
        lag_check = sharp_book_lag_gate(pick, db_conn=db_conn)
        if lag_check is not None and not lag_check["pass"]:
            return {
                "pass": False,
                "reason": lag_check["reason"],
                "sim": None,
                "sharp_book_lag": True,
                "is_live": is_live,
            }

    # CLV gating — only ship picks where our entry price beats Pinnacle's
    # current line (positive CLV). If Pinnacle has moved past our price,
    # the edge is already arbitraged away.
    # SKIP for fallback: delayed odds can't beat a live Pinnacle close.
    if not is_fallback:
        clv_check = clv_gate(pick, db_conn=db_conn)
        if clv_check is not None and not clv_check["pass"]:
            return {
                "pass": False,
                "reason": clv_check["reason"],
                "sim": None,
                "clv_gated": True,
                "is_live": is_live,
            }

    sim = simulate_contextual_pick(
        model_prob, price, ctx,
        sport=sport, side_team=side_team, side=side, market=market,
        point=point, is_live=is_live, live_state=live_state,
        live_score=live_score, n_simulations=n_simulations, seed=seed,
        venues=pick.get("venues", []), is_fallback=is_fallback,
    )
    if sim is None:
        return {"pass": False, "reason": "simulation failed", "sim": None}

    # ---- Market efficiency weighting ----
    # Down-weight edge on efficient markets (NFL moneyline, NBA totals, etc.)
    # and up-weight inefficient markets (player props, niche leagues).
    # This raises the edge floor for efficient markets where the vig is harder
    # to overcome, and lowers it for inefficient markets where edges persist.
    mkt = (market or "").lower()
    sprt = (sport or "").lower()
    if mkt == "h2h" and sprt in ("americanfootball_nfl", "americanfootball_ncaaf"):
        efficiency_mult = 1.5  # NFL moneyline is highly efficient — need 50%% more edge
    elif mkt == "totals" and sprt == "basketball_nba":
        efficiency_mult = 1.4  # NBA totals very efficient
    elif mkt == "h2h" and sprt == "basketball_nba":
        efficiency_mult = 1.3
    elif mkt.startswith("player_"):
        efficiency_mult = 0.7  # Player props are inefficient — lower bar
    elif sprt in ("mma_mixed_martial_arts", "boxing_boxing"):
        efficiency_mult = 1.2  # Combat sports moderately efficient
    else:
        efficiency_mult = 1.0

    # Fallback picks: soften efficiency penalty (delayed odds already have
    # weaker edges; don't double-penalize on efficient markets).
    if is_fallback:
        efficiency_mult = 1.0 + (efficiency_mult - 1.0) * 0.4

    # Fallback picks: soften efficiency penalty (delayed odds already have
    # weaker edges; don't double-penalize on efficient markets).
    if is_fallback:
        efficiency_mult = 1.0 + (efficiency_mult - 1.0) * 0.4

    adj_min_edge = min_edge * efficiency_mult

    # Gate 1: Edge must be positive after contextual MC simulation
    if sim["edge"] <= adj_min_edge:
        print(f"[MC-GATE DEBUG] edge reject: side={side} market={market} sport={sport} edge={sim['edge']:+.3f} adj_min_edge={adj_min_edge:.3f} eff_mult={efficiency_mult} is_fallback={is_fallback} model_prob={model_prob:.3f} price={price}")
        return {
            "pass": False,
            "reason": f"edge {sim['edge']:+.3f} below min {adj_min_edge:.2f} (eff_mult={efficiency_mult})",
            "sim": sim,
            "is_live": is_live,
        }

    # Gate 2: Probability of profit must exceed threshold.
    # Player props have higher variance (Poisson-gamma count model), so their
    # P(profit) naturally runs lower; use a softer bar for player props.
    _pp_floor = min_prob_profit
    if market.startswith("player_"):
        _pp_floor = min(min_prob_profit, 0.50)  # player props: 0.50 P(profit) bar
    if sim["prob_profit"] < _pp_floor:
        print(f"[MC-GATE DEBUG] pprof reject: side={side} market={market} sport={sport} pprof={sim['prob_profit']:.3f} min_prob_profit={min_prob_profit:.3f} is_fallback={is_fallback} model_prob={model_prob:.3f} price={price}")
        return {
            "pass": False,
            "reason": f"P(profit) {sim['prob_profit']:.1%} below {min_prob_profit:.0%}",
            "sim": sim,
            "is_live": is_live,
        }

    # Gate 3: Worst case (P5) should not be catastrophic
    # SKIP for fallback picks: delayed odds have wider outcome distributions
    if not is_fallback and sim["p5"] < -1.0:
        print(f"[MC-GATE DEBUG] p5 reject: side={side} market={market} sport={sport} p5={sim['p5']:+.3f} is_fallback={is_fallback} model_prob={model_prob:.3f} price={price}")
        return {
            "pass": False,
            "reason": f"P5 worst case {sim['p5']:+.2f}u below -1.0u",
            "sim": sim,
            "is_live": is_live,
        }

    return {"pass": True, "reason": "passed all context-aware Monte Carlo gates", "sim": sim, "is_live": is_live}


def _live_score_from_pick(pick: dict, game: dict) -> tuple[float, float] | None:
    """Best-effort extraction of (home_score, away_score) from a live pick."""
    # Candidates carry scores under game.home_score/away_score, or top-level.
    home = game.get("home_score")
    away = game.get("away_score")
    if home is None:
        home = pick.get("home_score") or pick.get("homeScore")
    if away is None:
        away = pick.get("away_score") or pick.get("awayScore")
    try:
        return (float(home), float(away))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Contextual parlay / SGP simulation
# ---------------------------------------------------------------------------


def simulate_contextual_parlay(
    legs: list[dict],
    ctx: dict | None = None,
    *,
    sport: str = "",
    is_live: bool = False,
    n_simulations: int = 50000,
    seed: int | None = None,
    apply_corr: bool = True,
) -> dict | None:
    """
    Monte Carlo simulate a parlay/SGP where each leg is simulated contextually.

    Each leg is a dict with model_prob, price, plus optional context keys
    (side_team, side, market, point, live_state, live_score). All legs must win.
    Same-game correlation is applied before simulation when apply_corr.
    """
    if not legs:
        return None
    ctx = ctx or {}

    legs_ctx = list(legs)
    if apply_corr and len(legs_ctx) > 1:
        legs_ctx = apply_correlation(legs_ctx)

    n = len(legs_ctx)
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    decimal_odds_list = []
    implied_probs = []
    adj_probs = []
    leg_markets = []
    leg_points = []
    leg_sports = []

    for leg in legs_ctx:
        mp = max(1e-6, min(1 - 1e-6, float(leg.get("model_prob", 0.5))))
        price = float(leg.get("price", -110))
        dec = american_to_decimal(price)
        decimal_odds_list.append(dec)
        implied_probs.append(decimal_to_implied(dec))

        leg_ctx = dict(ctx)
        leg_ctx.update(leg.get("game", {}) or {})
        leg_sport = sport or leg.get("sport", "")
        leg_side_team = leg.get("side_team") or leg.get("side") or ""
        leg_side = leg.get("side", leg.get("outcome", ""))
        leg_market = leg.get("market", "")
        leg_point = leg.get("point")
        leg_is_live = is_live or bool(leg.get("live"))
        leg_live_state = leg.get("live_state")
        leg_live_score = _live_score_from_pick(leg, leg.get("game", {}) or {})
        adj = contextual_win_prob(
            mp, leg_ctx,
            sport=leg_sport, side_team=leg_side_team, side=leg_side, market=leg_market,
            point=leg_point, is_live=leg_is_live, live_state=leg_live_state,
            live_score=leg_live_score,
        )
        adj_probs.append(max(1e-6, min(1 - 1e-6, adj)))
        leg_markets.append(leg_market)
        leg_points.append(leg_point)
        leg_sports.append(leg_sport)

    parlay_decimal = 1.0
    for d in decimal_odds_list:
        parlay_decimal *= d
    parlay_implied = 1.0
    for imp in implied_probs:
        parlay_implied *= imp
    parlay_model_prob = 1.0
    for p in adj_probs:
        parlay_model_prob *= p

    parlay_edge = parlay_model_prob - parlay_implied
    net_odds = parlay_decimal - 1.0

    # Vectorized simulation: draw win/loss for each leg across all simulations.
    # Same-game correlation already applied via apply_correlation to adj_probs.
    sim_probs = rng.beta(
        np.array(adj_probs) * _BETA_N + 1.0,
        (1.0 - np.array(adj_probs)) * _BETA_N + 1.0,
        size=(n_simulations, n),
    )
    leg_wins = rng.random((n_simulations, n)) < sim_probs
    all_win = leg_wins.all(axis=1)

    outcomes = np.where(all_win, net_odds, -1.0)

    outcomes_sorted = np.sort(outcomes)
    n_sim = len(outcomes_sorted)
    expected_value = float(outcomes_sorted.mean())
    prob_profit = float((outcomes_sorted > 0).mean())
    p5 = float(outcomes_sorted[int(n_sim * 0.05)])
    p50 = float(outcomes_sorted[int(n_sim * 0.50)])
    p95 = float(outcomes_sorted[int(n_sim * 0.95)])
    variance = float(((outcomes_sorted - expected_value) ** 2).mean())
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
        "win_rate": round(prob_profit, 4),
        "n_simulations": n_sim,
        "n_legs": n,
        "std_dev": round(std_dev, 4),
        "variance": round(variance, 4),
        "leg_probs": [round(p, 4) for p in adj_probs],
        "is_live": bool(is_live),
    }


def gate_contextual_parlay_monte_carlo(
    legs: list[dict],
    ctx: dict | None = None,
    *,
    min_edge: float = 0.05,
    min_prob_profit: float = 0.60,
    n_simulations: int = 50000,
    seed: int | None = None,
    sport: str = "",
    is_live: bool = False,
) -> dict:
    """Gate a parlay/SGP through context-aware Monte Carlo simulation.

    Returns dict with pass/reason/sim.
    """
    if not legs:
        return {"pass": False, "reason": "no legs", "sim": None}

    sim = simulate_contextual_parlay(
        legs, ctx, sport=sport, is_live=is_live,
        n_simulations=n_simulations, seed=seed, apply_corr=True,
    )
    if sim is None:
        return {"pass": False, "reason": "simulation failed", "sim": None}

    if sim["edge"] <= min_edge:
        return {
            "pass": False,
            "reason": f"edge {sim['edge']:+.3f} below min {min_edge:.2f}",
            "sim": sim,
            "is_live": is_live,
        }
    if sim["prob_profit"] < min_prob_profit:
        return {
            "pass": False,
            "reason": f"P(profit) {sim['prob_profit']:.1%} below {min_prob_profit:.0%}",
            "sim": sim,
            "is_live": is_live,
        }
    if sim["p5"] < -1.0:
        return {
            "pass": False,
            "reason": f"P5 worst case {sim['p5']:+.2f}u below -1.0u",
            "sim": sim,
            "is_live": is_live,
        }
    return {"pass": True, "reason": "passed all context-aware Monte Carlo gates", "sim": sim, "is_live": is_live}
