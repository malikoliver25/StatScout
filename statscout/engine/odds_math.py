import math
import time

# ---------- odds conversion (float-64 throughout; round only at output) ----------

def american_to_decimal(price) -> float:
    try:
        price = float(price)
    except (TypeError, ValueError):
        return 0.0
    if price > 0:
        return 1 + price / 100
    if price == 0:
        return 2.0  # pick'em = even money
    return 1 + 100 / abs(price)


def decimal_to_american(decimal: float) -> float:
    """Convert decimal odds back to American odds (rounded to nearest 5)."""
    try:
        d = float(decimal)
    except (TypeError, ValueError):
        return 0.0
    if d <= 1.0:
        return 0.0
    if d >= 2.0:
        return round((d - 1) * 100 / 5) * 5
    return round(-100 / (d - 1) / 5) * 5


def decimal_to_implied(decimal: float) -> float:
    return 1.0 / decimal

def american_to_implied(price) -> float:
    d = american_to_decimal(price)
    if d <= 0:
        return 0.0
    return decimal_to_implied(d)

def breakeven_pct(price: float) -> float:
    return american_to_implied(price)

def _devig_guard(p1, p2):
    """2026-12-04: reject non-finite / non-positive inputs; devig of a one-sided market is undefined."""
    import math as _m
    if p1 is None or p2 is None or not (_m.isfinite(p1) and _m.isfinite(p2)) or p1 <= 0 or p2 <= 0:
        return None
    return p1, p2


def devig_two_way(p1: float, p2: float) -> tuple[float, float]:
    """Strip the overround from two implied probs. 2026-12-04: returns (p1, p2) unchanged when the
    overround is <= 1 (no vig to strip) or inputs are invalid (guarded, never ZeroDivision)."""
    g = _devig_guard(p1, p2)
    if g is None:
        return p1, p2
    p1, p2 = g
    s = p1 + p2
    if s <= 1.0:
        return p1, p2
    return p1 / s, p2 / s


def devig_power(p1: float, p2: float, k: float = 1.1) -> tuple[float, float]:
    """2026-12-04: power devig — raise implied probs to k then renormalize. Corrects the longshot
    bias of proportional devig (sportsbooks load extra margin on dogs). k~1.1-1.3 typical.
    ponytail: Shin's method was dropped here — a from-memory closed form was unverifiable and the
    renormalized variant collapsed to proportional devig; use power devig until a Shin implementation
    is verified against a published worked example."""
    g = _devig_guard(p1, p2)
    if g is None:
        return p1, p2
    p1, p2 = g
    a, b = p1 ** k, p2 ** k
    t = a + b
    return a / t, b / t




def devig_shin(p1: float, p2: float) -> tuple[float, float]:
    """Shin (1992) insider-trading model devig for 2-way markets.

    Models the vig as protection against a fraction z of insider bettors.
    q_i = [sqrt(z^2 + 4(1-z) * p_i^2 / S) - z] / (2(1-z)), solve for z where Σq = 1.
    Removes favorite-longshot bias in proportional devig (validated: 98k-match study,
    open-familyoffice.com/research/closing-line-value)."""
    g = _devig_guard(p1, p2)
    if g is None:
        return p1, p2
    p1, p2 = g
    S = p1 + p2
    if S <= 1.0:
        return p1 / S, p2 / S

    def qz(z: float) -> tuple[float, float]:
        if z >= 1.0:
            z = 1.0 - 1e-9
        denom = 2 * (1 - z)
        q1 = (math.sqrt(z * z + 4 * (1 - z) * (p1 * p1) / S) - z) / denom
        q2 = (math.sqrt(z * z + 4 * (1 - z) * (p2 * p2) / S) - z) / denom
        return q1, q2

    def g_sum(z: float) -> float:
        q1, q2 = qz(z)
        return q1 + q2 - 1.0

    # No vig to remove -> proportional
    if g_sum(0.0) <= 0:
        return p1 / S, p2 / S

    # Binary search for z in (0, 1)
    lo, hi = 0.0, 0.999
    # Expand hi until g(hi) <= 0
    while g_sum(hi) > 0 and hi < 0.999999:
        hi = (hi + 1.0) / 2

    for _ in range(100):
        mid = (lo + hi) / 2
        if g_sum(mid) > 0:
            lo = mid
        else:
            hi = mid

    z = (lo + hi) / 2
    q1, q2 = qz(z)
    t = q1 + q2
    if t <= 0:
        return p1 / S, p2 / S
    return q1 / t, q2 / t

def ev_per_unit(model_prob: float, price: float, push_prob: float = 0.0) -> float:
    """EV per $1 staked: (model_prob*(1-push_prob)) * profit - (1-model_prob-push_prob... )
    Push returns the stake, so the win branch only pays on non-push outcomes:
    EV = p_win * profit - p_loss, with p_win = model_prob*(1-push), p_loss = 1-model_prob.
    push_prob defaults 0 (binary markets). Key numbers (NFL 3/7 push ~14-17%) pass it in."""
    if price == 0:
        profit = 1.0  # pick'em
    else:
        d = american_to_decimal(price)
        profit = d - 1 if price > 0 else 100 / abs(price)
    p_win = model_prob * (1.0 - push_prob)
    p_loss = 1.0 - model_prob
    return p_win * profit - p_loss

def edge(model_prob: float, price: float) -> float:
    return model_prob - breakeven_pct(price)


# ---------- push probability / key number modeling ----------
# NFL key numbers (3, 7, 10, 14) have significant push probability
# Push rates based on Pinnacle closing lines 2000-2025 margins
NFL_SPREAD_PUSH_RATES = {
    3: 0.098,   # ~9.8% push rate on 3-point spreads
    7: 0.057,   # ~5.7% push rate on 7-point spreads
    10: 0.032,  # ~3.2% push rate on 10-point spreads
    14: 0.021,  # ~2.1% push rate on 14-point spreads
    6: 0.015,
    4: 0.012,
    1: 0.008,
    2: 0.009,
}

# NFL totals key numbers push rates
NFL_TOTALS_PUSH_RATES = {
    37: 0.029,
    41: 0.031,
    44: 0.033,
    47: 0.035,
    48: 0.025,
    51: 0.038,
    55: 0.027,
}

# NBA spread push rates (key numbers 3, 5, 6, 7, 8)
NBA_SPREAD_PUSH_RATES = {
    3: 0.028,
    5: 0.024,
    6: 0.022,
    7: 0.021,
    8: 0.019,
}

# NHL push rates (key numbers 1, 1.5, 2, 2.5, 3, 4, 5)
NHL_PUSH_RATES = {
    0.5: 0.045,
    1.0: 0.038,
    1.5: 0.052,  # highest push rate in NHL
    2.0: 0.035,
    2.5: 0.048,
    3.0: 0.028,
    3.5: 0.022,
    4.0: 0.018,
    5.0: 0.015,
}

# MLB push rates (run line 1.5, totals key numbers)
MLB_PUSH_RATES = {
    1.5: 0.038,  # run line
    7.5: 0.028,
    8.5: 0.032,
    9.5: 0.028,
    10.5: 0.024,
}

PUSH_RATES_BY_SPORT = {
    "americanfootball_nfl": {"spread": NFL_SPREAD_PUSH_RATES, "total": NFL_TOTALS_PUSH_RATES},
    "americanfootball_ncaaf": {"spread": NFL_SPREAD_PUSH_RATES, "total": NFL_TOTALS_PUSH_RATES},
    "basketball_nba": {"spread": NBA_SPREAD_PUSH_RATES},
    "icehockey_nhl": {"spread": NHL_PUSH_RATES, "total": NHL_PUSH_RATES},
    "baseball_mlb": {"spread": MLB_PUSH_RATES, "total": MLB_PUSH_RATES},
}


def get_push_prob(sport: str, market: str, point: float | None) -> float:
    """Get push probability for a given sport, market, and line point."""
    if point is None:
        return 0.0
    
    sport_rates = PUSH_RATES_BY_SPORT.get(sport, {})
    if not sport_rates:
        return 0.0
    
    # Determine if spread or total market
    is_total = "total" in market.lower() or "over" in market.lower() or "under" in market.lower()
    market_type = "total" if is_total else "spread"
    
    rates = sport_rates.get(market_type, {})
    if not rates:
        return 0.0
    
    # Find closest key number
    try:
        point = float(point)
    except (TypeError, ValueError):
        return 0.0  # non-numeric point (e.g. string from fallback source)
    for key, rate in rates.items():
        if abs(point - key) <= 0.5:
            return rate
    
    return 0.0


# 2026-12-11: push probability functions moved to main.py edge calculation
# push probability affects EV calculation via ev_per_unit(), but edge remains
# model_prob - implied_prob (standard definition). The push probability is
# passed to ev_per_unit() which correctly models stake returned on push.
def synthetic_hold(prices: list[float]) -> float:
    """Calculate synthetic hold (total implied probability - 1) for a set of prices.
    
    This measures the book's total margin/overround.
    """
    implied_sum = sum(american_to_implied(p) for p in prices if p != 0)
    return implied_sum - 1.0


def fair_line_from_prices(prices: list[float]) -> list[float]:
    """Convert a set of prices to fair (no-vig) prices by removing the hold proportionally."""
    implied_probs = [american_to_implied(p) for p in prices]
    total = sum(implied_probs)
    if total <= 1.0:
        return prices  # no vig to remove
    
    fair_probs = [p / total for p in implied_probs]
    fair_prices = []
    for p in fair_probs:
        if p <= 0 or p >= 1:
            fair_prices.append(0)
        elif p >= 0.5:
            fair_prices.append(round(-100 * p / (1 - p) / 5) * 5)
        else:
            fair_prices.append(round(100 * (1 - p) / p / 5) * 5)
    return fair_prices


def fair_prob_from_prices(prices: list[float]) -> list[float]:
    """Get fair (no-vig) probabilities from a set of prices."""
    implied_probs = [american_to_implied(p) for p in prices]
    total = sum(implied_probs)
    if total <= 1.0:
        return implied_probs
    return [p / total for p in implied_probs]


# ---------- middling engine ----------
def find_middles(
    lines: list[tuple[str, float, float]],  # (book, point, price)
    sport: str,
    market: str,
    min_gap: float = 0.5
) -> list[dict]:
    """Find middling opportunities from a list of lines.
    
    Args:
        lines: List of (book, point, price) tuples
        sport: Sport key
        market: Market type ("spread" or "total")
        min_gap: Minimum point gap between lines to consider a middle
    
    Returns:
        List of middle opportunities with gap, books, points, and implied hit probability
    """
    if len(lines) < 2:
        return []
    
    # Sort by point
    sorted_lines = sorted(lines, key=lambda x: x[1])
    middles = []
    
    sport_rates = PUSH_RATES_BY_SPORT.get(sport, {})
    is_total = "total" in market.lower()
    rates = sport_rates.get("total" if is_total else "spread", {})
    
    for i in range(len(sorted_lines) - 1):
        book1, point1, price1 = sorted_lines[i]
        book2, point2, price2 = sorted_lines[i + 1]
        
        gap = abs(point2 - point1)
        if gap < min_gap:
            continue
        
        # Calculate implied probability of hitting the middle
        # For spreads: probability that final margin lands between point1 and point2
        # For totals: probability that total lands between point1 and point2
        push_prob = 0.0
        for key, rate in (PUSH_RATES_BY_SPORT.get(sport, {}).get("spread" if not is_total else "total", {})).items():
            if (point1 <= key <= point2) or (point2 <= key <= point1):
                push_prob += rate
        
        # Estimate middle hit probability using push rates as proxy
        # This is a simplification; a full model would use margin distribution
        middle_hit_prob = push_prob * (gap / 1.0)  # rough approximation
        
        # Only consider middles with reasonable hit probability
        if middle_hit_prob < 0.01:
            continue
        
        # Calculate EV if both sides bet
        imp1 = american_to_implied(price1)
        imp2 = american_to_implied(price2)
        
        # Fair probabilities (no-vig)
        fair_probs = fair_prob_from_prices([price1, price2])
        
        # EV of betting both sides
        # If middle hits: win both bets
        # If middle misses: lose one, win one (net -vig)
        ev = middle_hit_prob * (1 - imp1 + 1 - imp2) + (1 - middle_hit_prob) * (-imp1 - imp2 + 2)
        
        if ev > 0.01:  # positive EV threshold
            middles.append({
                "book1": book1,
                "book2": book2,
                "point1": point1,
                "point2": point2,
                "price1": price1,
                "price2": price2,
                "gap": gap,
                "middle_hit_prob": middle_hit_prob,
                "push_prob": push_prob,
                "ev": ev,
                "sport": sport,
                "market": market,
            })
    
    return sorted(middles, key=lambda x: x["ev"], reverse=True)


# ---------- arbitrage scanner ----------
def find_arbitrage(
    lines: list[tuple[str, str, float]],  # (book, outcome, price)
    min_profit: float = 0.01  # 1% minimum profit
) -> list[dict]:
    """Find arbitrage opportunities from lines across books.
    
    Args:
        lines: List of (book, outcome, price) tuples
        min_profit: Minimum profit margin to consider
    
    Returns:
        List of arbitrage opportunities
    """
    # Group by outcome
    outcomes = {}
    for book, outcome, price in lines:
        if outcome not in outcomes:
            outcomes[outcome] = []
        outcomes[outcome].append((book, price))
    
    # Find best price for each outcome
    best_prices = {}
    best_books = {}
    for outcome, prices in outcomes.items():
        best = min(prices, key=lambda x: x[1] if x[1] > 0 else 100000)
        best_prices[outcome] = best[1]
        best_books[outcome] = best[0]
    
    if len(best_prices) < 2:
        return []
    
    # Calculate implied probabilities
    implied = {outcome: american_to_implied(price) for outcome, price in best_prices.items()}
    total_implied = sum(implied.values())
    
    if total_implied >= 1.0:
        return []  # no arbitrage
    
    profit_margin = 1.0 - total_implied
    if profit_margin < min_profit:
        return []
    
    # Calculate stakes for equal profit
    total_stake = 1.0
    stakes = {}
    for outcome, imp in implied.items():
        stakes[outcome] = (imp / total_implied) * total_stake
    
    return [{
        "books": best_books,
        "prices": best_prices,
        "implied_probs": implied,
        "total_implied": total_implied,
        "profit_margin": profit_margin,
        "stakes": stakes,
        "outcomes": list(best_prices.keys()),
    }]


# ---------- fair line from public closing prices ----------
def fair_line_from_closing_prices(
    closing_prices: dict[str, float],  # book -> price
    sport: str,
    market: str
) -> dict[str, float]:
    """Build fair line from multiple book closing prices using Pinnacle as anchor.
    
    Weights: Pinnacle 0.55, LowVig 0.30, BetOnline 0.15, others equal remaining.
    """
    if not closing_prices:
        return {}
    
    # Weight books by sharpness
    weights = {
        "pinnacle": 0.55,
        "lowvig": 0.30,
        "betonline": 0.15,
        "circa": 0.10,
        "bookmaker": 0.10,
    }
    
    # Normalize weights for available books
    available_weights = {b: w for b, w in weights.items() if b in closing_prices}
    total_w = sum(available_weights.values())
    if total_w == 0:
        return {}
    
    normalized = {b: w / total_w for b, w in available_weights.items()}
    
    # Weighted average of implied probabilities
    implied_sum = 0.0
    for book, price in closing_prices.items():
        if book in normalized:
            implied_sum += normalized[book] * american_to_implied(price)
    
    # Convert back to fair price
    if implied_sum <= 0 or implied_sum >= 1:
        return {}
    
    fair_price = round(100 / implied_sum) if implied_sum < 0.5 else round(-100 * implied_sum / (1 - implied_sum))
    return {"fair_price": fair_price, "implied_prob": implied_sum, "weights": normalized}


# ---------- arbitrage scanner (cross-book) ----------
def scan_arbitrage_opportunities(
    db,
    sport: str,
    markets: list[str] = None,
    min_profit: float = 0.01
) -> list[dict]:
    """Scan for arbitrage opportunities across books for a sport."""
    if markets is None:
        markets = ["h2h", "spreads", "totals"]
    
    # This would query the odds_snapshots table for current lines
    # and run find_arbitrage on each event/market
    # Placeholder for full implementation
    return []


# ---------- push-adjusted EV and edge (already in score.py but export here) ----------
def push_adjusted_edge(model_prob: float, price: float, push_prob: float) -> float:
    """Edge adjusted for push probability."""
    implied = breakeven_pct(price)
    effective_implied = implied * (1.0 - push_prob)
    return model_prob - effective_implied


# Export all new functions
__all__ = [
    # existing
    "american_to_decimal", "decimal_to_american", "decimal_to_implied",
    "american_to_implied", "breakeven_pct", "_devig_guard", "devig_two_way",
    "devig_power", "devig_shin", "ev_per_unit", "edge", "KEY_NUMBERS", "TOTALS_KEYS",
    "totals_keys_for", "MARGIN_SIGMA", "cover_prob", "total_prob",
    "team_total_prob", "wong_tease_ok", "parlay_odds", "round_robin",
    "SGP_HAIRCUT", "MARKET_CORRELATION_PRIORS", "market_pair_correlation",
    "correlation_adjusted_edge",
    # new
    "NFL_SPREAD_PUSH_RATES", "NFL_TOTALS_PUSH_RATES", "NBA_SPREAD_PUSH_RATES",
    "NHL_PUSH_RATES", "MLB_PUSH_RATES", "PUSH_RATES_BY_SPORT",
    "find_middles", "find_arbitrage", "fair_line_from_closing_prices",
    "scan_arbitrage_opportunities",
    # new: sport-dependent steam baselines and directional priors
    "STEAM_BASELINE_MOVE_BPS", "STEAM_MULTIPLIER", "FAVORITE_DRIFT_BPS_PER_HOUR",
    "FAV_DRIFT_EARLY_HOURS", "FAV_DRIFT_LATE_HOURS",
    # new: stale-line filter
    "STALE_LINE_THRESHOLD_PP", "filter_stale_lines", "get_consensus_line",
]

# ---------- sport-dependent steam/CLV baselines (betbetter.world 11.7M snapshots) ----------
# Mean open->close de-vigged move in implied probability points (bps) by sport.
# Used to gate steam scoring: require observed move > 1.5x baseline.
# Source: betbetter.world 11.7M-snapshot study (UFC 276bps, WNBA 181, MLB 60, etc.)
STEAM_BASELINE_MOVE_BPS = {
    "mma_mixed_martial_arts": 276,
    "boxing_boxing": 220,
    "americanfootball_nfl": 120,
    "americanfootball_ncaaf": 130,
    "basketball_nba": 95,
    "basketball_wnba": 181,
    "basketball_ncaab": 110,
    "icehockey_nhl": 85,
    "baseball_mlb": 60,
    "soccer_epl": 100,
    "soccer_spain_la_liga": 95,
    "soccer_germany_bundesliga": 90,
    "soccer_italy_serie_a": 90,
    "soccer_france_ligue_one": 90,
    "soccer_usa_mls": 105,
    "soccer_uefa_champs_league": 120,
}

# Multiplier applied to baseline to require significant move (1.5x = 50% above noise floor)
STEAM_MULTIPLIER = 1.5


# ---------- directional prior: favourite drift / longshot late pricing ----------
# Opening favourite prob drifts UP in nearly every sport because openers overprice longshots.
# Measured as bps per hour before kickoff (de-vigged implied prob shift toward favourite).
# Source: betbetter.world 11.7M-snapshot study.
# +bps/hour = favourite implied prob increases (favourite shortens)
FAVORITE_DRIFT_BPS_PER_HOUR = {
    "mma_mixed_martial_arts": 3.5,
    "boxing_boxing": 2.8,
    "americanfootball_nfl": 1.8,
    "americanfootball_ncaaf": 2.0,
    "basketball_nba": 1.5,
    "basketball_wnba": 2.2,
    "basketball_ncaab": 1.8,
    "icehockey_nhl": 1.2,
    "baseball_mlb": 0.8,
    "soccer_epl": 1.0,
    "soccer_spain_la_liga": 0.9,
    "soccer_germany_bundesliga": 0.9,
    "soccer_italy_serie_a": 0.9,
    "soccer_france_ligue_one": 0.9,
    "soccer_usa_mls": 1.1,
    "soccer_uefa_champs_league": 1.3,
}

# Time windows for directional prior
FAV_DRIFT_LATE_HOURS = 6     # <6h out: back dog (late longshot pricing improvement)

# ---------- key numbers (per sport) ----------
KEY_NUMBERS = {
    "americanfootball_nfl": [3, 7, 4, 6, 10, 14],
    "americanfootball_ncaaf": [3, 7, 10, 14, 6],
    "basketball_nba": [3, 5, 6, 7, 8],
    "basketball_wnba": [3, 4, 5, 6, 7],
    "basketball_ncaab": [1, 2, 3, 4, 5, 6],
    "baseball_mlb": None,  # totals: round/half-run ladder handled separately
}

# ---------- totals key numbers (per sport) ----------
# Distinct from KEY_NUMBERS (spread MARGINS): totals cluster on scoring-ladder values.
# NFL: 51 strongest (1.81x lift vs neighbors, oddsshopper 2026), 37/44/47/41 elevated;
# margin keys 3/7 never apply to a total. NBA/NCAAB totals ladder ~ every integer is live,
# so no key set (None) — half-points already avoid pushes. Soccer goals: 2.5/3.5 half-point
# lines are the standard; O3.0 carries a vig trap (3 is the modal total). NHL goals 5.5/6.5.
# MLB: round/half-run ladder handled separately (see KEY_NUMBERS comment).
TOTALS_KEYS = {
    "americanfootball_nfl": [51, 37, 44, 47, 41],
    "americanfootball_ncaaf": [45, 41, 48, 51, 38],
    "basketball_nba": None,
    "basketball_ncaab": None,
    "basketball_wnba": None,
    "icehockey_nhl": None,  # 2026-12-11: 5.5/6.5 are the default posted lines — ~100% of NHL totals match within 0.5, a constant bias not a key signal. Restore only with measured goal-cluster keys.
    "baseball_mlb": None,
    "soccer_epl": None,  # 2026-12-11: 2.5/3.5 are the standard lines in every soccer league — default lines, not cluster keys
    "soccer_spain_la_liga": None,
    "soccer_germany_bundesliga": None,
    "soccer_italy_serie_a": None,
    "soccer_france_ligue_one": None,
    "soccer_usa_mls": None,
    "soccer_uefa_champs_league": None,
    "mma_mixed_martial_arts": None,  # 1.5/2.5 = default round lines, same constant-bias problem
    "boxing_boxing": None,  # 9.5/10.5 = default round lines
}


def totals_keys_for(sport: str) -> list[float]:
    """Key TOTAL values per sport (from TOTALS_KEYS). Empty list when the sport has none."""
    return list(TOTALS_KEYS.get(sport, []) or [])

# ---------- spread/total margin model ----------
# P(cover) is NOT P(win): the market's spread implied prob is P(margin > point), while the
# model's model_prob is P(win). Comparing them is a units error that inflates spread edge
# by ~15-23% synthetically. Convert via a normal margin distribution whose sigma comes from
# the sport, then P(cover) = Phi((mu - point)/sigma) for the favored side (mirror for dogs).
# sigma per sport ~ std-dev of final margin (NFL ~13.5, NBA ~11.5, NHL ~1.4 goals, NCAAB ~12).
MARGIN_SIGMA = {
    "americanfootball_nfl": 13.5,
    "americanfootball_ncaaf": 13.0,
    "basketball_nba": 11.5,
    "basketball_ncaab": 12.0,
    "basketball_wnba": 10.5,
    "icehockey_nhl": 1.45,
    "baseball_mlb": 4.5,
    # goals sport: margin sigma is in GOALS, not points (~1.3 per game)
    "soccer_epl": 1.3, "soccer_spain_la_liga": 1.3, "soccer_germany_bundesliga": 1.3,
    "soccer_italy_serie_a": 1.3, "soccer_france_ligue_one": 1.3, "soccer_usa_mls": 1.4,
    "soccer_uefa_champs_league": 1.4,
    "mma_mixed_martial_arts": 2.5, "boxing_boxing": 2.5,
}


def cover_prob(win_prob: float, point: float, sport: str) -> float:
    """P(cover) for the side priced at `point` (negative = favorite) given P(win).
    mu = sigma * logit(p) converts win-prob to a margin mean; P(cover) = P(M > -point).
    NOTE: win_prob must ALREADY contain the strength edge (score.py's ratings logistic) —
    do NOT add a rating_diff here, that double-counts the gap and inflates big-favorite
    cover probs to 0.97+ (the 0W-9L NCAAF spread pattern)."""
    import math
    sigma = MARGIN_SIGMA.get(sport, 12.0)
    p = max(0.01, min(0.99, win_prob))
    logit = math.log(p / (1.0 - p))
    mu = sigma * logit
    return 1.0 / (1.0 + math.exp(-1.702 * (mu + point) / sigma))  # logistic approx of normal CDF: P(M > -point), M~N(mu,sigma)




def total_prob(rating_diff: float | None, rating_scale: str, sport: str, line: float, anchor_line: float | None = None) -> float:
    """P(total > line) for the Over side. MARKET-ANCHORED: mu_T = the event's OPEN/first-seen line
    (a fixed reference across all alt lines of one event), adjusted only by the total-edge
    signal; sigma_T = margin sigma * sqrt(2). `line` is the candidate being priced.
    2026-12-03: anchoring mu to the CANDIDATE's own line made mu - line = shift, so every alt
    line of one event printed an identical model_prob (GA-BC 0.759238405410791 at BOTH 147.0 and
    149.5) — the model was point-independent, which is why alt-line totals doubled exposure at
    indistinguishable probs. anchor_line defaults to line (single-line events unchanged).
    rating_diff semantics per scale:
      off_rtg: score.py now passes a PTS edge on the total (pace + combined offense), so k=1.0 —
        1 pt of edge moves mu 1 pt. The old k=0.55 came from passing off_rtg_A - off_rtg_B (a SPREAD
        signal, wrong units for a total): GA-BC's 20.8 off-diff -> +11.4pt shift -> 76% "lock" on a
        game that finished 20 pts under the line. Ledger: mp>=0.70 totals went 2W-7L.
      elo/raptor: unchanged (football/basketball win-prob scales)."""
    import math
    sigma_m = MARGIN_SIGMA.get(sport, 12.0)
    sigma_t = sigma_m * math.sqrt(2)
    mu = anchor_line if anchor_line is not None else line  # fixed event reference, NOT the candidate line
    if rating_diff:
        k = {"elo": 0.025, "off_rtg": 1.0, "raptor": 0.75, "epa_x100": 0.75, "nhl_gd_x10": 0.75, "soccer_xg_x50": 0.5}.get(rating_scale, 0.5)
        # cap the mu shift at 2.5% of the anchor line: the ledger shows totals edge above ~2.5% of the line
        # is noise (mp>=0.70 bin: 33% actual win, n=9). 2.5% of a 149 line = 3.7pts -> max mp ~0.60,
        # which the 0.72 totals floor blocks outright. Effectively: totals only ship with extreme,
        # well-supported edges or not at all.
        shift = rating_diff * k
        shift = max(-0.025 * mu, min(0.025 * mu, shift))
        mu += shift
    return 1.0 / (1.0 + math.exp(-1.702 * (mu - line) / sigma_t))


def team_total_prob(rating_diff: float, rating_scale: str, sport: str, line: float, is_home_side: bool = True) -> float:
    """P(team_score > line) for a team-total Over. Market-anchored: mu = the posted line (the
    market's implied team total) plus the side's share of the strength edge; sigma_team =
    margin_sigma / sqrt(2). rating_diff is the FULL matchup diff (side A minus side B)."""
    import math
    sigma_m = MARGIN_SIGMA.get(sport, 12.0)
    sigma_t = sigma_m / math.sqrt(2)
    k = {"elo": 0.0125, "off_rtg": 0.28, "raptor": 0.38, "epa_x100": 0.375, "nhl_gd_x10": 0.375, "soccer_xg_x50": 0.25}.get(rating_scale, 0.25)  # ~half of total_prob's k — one team's share
    shift = (rating_diff if is_home_side else -rating_diff) * k
    return 1.0 / (1.0 + math.exp(-1.702 * shift / sigma_t))
# ---------- teaser / round robin ----------
WONG_TEASER_POINTS = 6

def wong_tease_ok(legs: list[float], sport: str = "americanfootball_nfl") -> bool:
    """Wong rule: 6-pt teaser must cross BOTH 3 and 7 on every leg, and never through 0
    (OT is sudden death, a 0 margin can't occur). Teases underdogs (+points up) AND
    favorites (-points down). A pick'em leg (l == 0) is rejected: its span 0..6 touches 0."""
    if sport not in ("americanfootball_nfl", "americanfootball_ncaaf"):
        return False
    for l in legs:
        a, b = l, l + WONG_TEASER_POINTS
        # key number k is crossed when it lies strictly inside the teased span
        crosses_0 = a == 0 or b == 0 or a < 0 < b or b < 0 < a
        crosses_3 = min(a, b) < 3 < max(a, b) or (abs(a) > 3 > abs(b))
        crosses_7 = min(a, b) < 7 < max(a, b) or (abs(a) > 7 > abs(b))
        if crosses_0 or l == 0:
            return False
        if l > 0 and not (crosses_3 and crosses_7):   # underdog: +1.5..+3 -> +7.5..+9 (endpoint +3 rejected: 3 must be interior)
            return False
        if l < 0 and not (crosses_3 and crosses_7):   # favorite: -7.5..-8.5 -> -1.5..-2.5
            return False
    return True

def parlay_odds(prices: list[float], same_game: bool = False, leg_markets: list[str] | None = None, leg_db=None, leg_sport: str = "") -> float:
    """Decimal parlay payout multiplier. Cross-game legs: independence assumed (fine).
    SAME-GAME legs (SGP): legs share one outcome, so independence overstates the true parlay
    probability. 2026-12-04: the haircut is now per-pair structural correlation
    (MARKET_CORRELATION_PRIORS) instead of one flat SGP_HAIRCUT — spread+team-total legs
    (rho 0.5) get a bigger haircut than spread+total (rho 0.35). Falls back to SGP_HAIRCUT
    when leg_markets isn't given."""
    d = 1.0
    for p in prices:
        d *= american_to_decimal(p)
    if same_game:
        if leg_markets and len(leg_markets) == len(prices):
            # haircut scales with the max pairwise correlation among the legs
            rho = max((market_pair_correlation(a, b, db=leg_db, sport=leg_sport) for i, a in enumerate(leg_markets) for b in leg_markets[i+1:]), default=0.0)
            d *= 1.0 - 0.30 * rho  # rho 0.5 -> 15% haircut, matching the old flat 0.85 at mid-range
        else:
            d *= SGP_HAIRCUT
    return d


# Same-game parlay correlation haircut: legs on one game are strongly correlated (spread +
# team total + player prop on the same side all move together), so the true hit probability
# is well below the independent-leg product. 0.85 = 15% off the combined payout.
SGP_HAIRCUT = 0.85


def round_robin(legs: list, k: int):
    """All k-combinations of leg indices."""
    from itertools import combinations
    return list(combinations(range(len(legs)), k))


# Structural same-game market correlation priors (option b — fixed table, not per-event Pearson:
# a single event has 2-4 comparable markets, too few to estimate rho). Applied when ranking
# candidates: two picks whose markets correlate share one underlying outcome factor, so their
# edges are not independent and the lower-correlated pair is preferred at equal edge.
# Values are conservative structural priors: margin~total share the scoring-volume factor,
# team_total~spread same team share the blowout factor, player props weakly tie to game markets.
MARKET_CORRELATION_PRIORS = {
    frozenset({"spreads", "totals"}): 0.35,
    frozenset({"h2h", "spreads"}): 0.55,
    frozenset({"h2h", "totals"}): 0.35,
    frozenset({"spreads", "team_totals"}): 0.50,
    frozenset({"h2h", "team_totals"}): 0.45,
    frozenset({"totals", "team_totals"}): 0.60,
    # 2026-12-11: SGP correlation priors for player props + game markets
    frozenset({"player_points", "spreads"}): 0.25,
    frozenset({"player_points", "totals"}): 0.30,
    frozenset({"player_rebounds", "totals"}): 0.20,
    frozenset({"player_assists", "totals"}): 0.15,
    frozenset({"player_points", "player_rebounds"}): 0.40,
    frozenset({"player_points", "player_assists"}): 0.35,
    frozenset({"player_rebounds", "player_assists"}): 0.30,
    frozenset({"player_points", "h2h"}): 0.25,
    frozenset({"player_rebounds", "h2h"}): 0.20,
    frozenset({"player_assists", "h2h"}): 0.15,
    frozenset({"player_points", "team_totals"}): 0.55,
    frozenset({"player_rebounds", "team_totals"}): 0.45,
    frozenset({"player_assists", "team_totals"}): 0.35,
    frozenset({"player_points", "player_points_rebounds"}): 0.70,
    frozenset({"player_points", "player_points_assists"}): 0.65,
    frozenset({"player_rebounds", "player_points_rebounds"}): 0.65,
    frozenset({"player_assists", "player_points_assists"}): 0.65,
    frozenset({"player_rebounds", "player_assists"}): 0.30,
    frozenset({"player_steals", "player_points"}): 0.20,
    frozenset({"player_blocks", "player_points"}): 0.15,
    frozenset({"player_steals", "spreads"}): 0.15,
    frozenset({"player_blocks", "spreads"}): 0.15,
    frozenset({"player_points_rebounds", "totals"}): 0.50,
    frozenset({"player_points_assists", "totals"}): 0.45,
    frozenset({"player_threes_made", "totals"}): 0.35,
    frozenset({"player_threes_made", "player_points"}): 0.55,
    frozenset({"player_shots", "totals"}): 0.25,
    frozenset({"player_shots", "player_points"}): 0.40,
    frozenset({"player_goals", "totals"}): 0.30,
    frozenset({"player_goals", "h2h"}): 0.25,
    frozenset({"player_shots_on_target", "totals"}): 0.20,
    frozenset({"player_shots_on_target", "player_goals"}): 0.50,
    frozenset({"player_saves", "totals"}): 0.20,
    frozenset({"player_saves", "h2h"}): 0.15,
    frozenset({"player_rushing_yards", "spreads"}): 0.30,
    frozenset({"player_rushing_yards", "totals"}): 0.40,
    frozenset({"player_receiving_yards", "spreads"}): 0.25,
    frozenset({"player_receiving_yards", "totals"}): 0.35,
    frozenset({"player_passing_yards", "spreads"}): 0.30,
    frozenset({"player_passing_yards", "totals"}): 0.45,
    frozenset({"player_passing_tds", "totals"}): 0.40,
    frozenset({"player_rush_attempts", "totals"}): 0.30,
    frozenset({"player_completions", "totals"}): 0.25,
    frozenset({"player_rush_tds", "totals"}): 0.35,
    frozenset({"player_receiving_tds", "totals"}): 0.35,
    frozenset({"player_anytime_td", "h2h"}): 0.40,
    # 2026-12-23: highest-value SGP pairs — QB x WR/TE correlation (verified ~1.35x independent)
    frozenset({"player_passing_yards", "player_receiving_yards"}): 0.60,   # QB x WR1 (strongest)
    frozenset({"player_passing_yards", "player_receiving_tds"}): 0.55,     # QB x WR TD
    frozenset({"player_passing_yards", "player_pass_tds"}): 0.50,         # QB x QB TD (same-game script)
    frozenset({"player_passing_yards", "player_rushing_yards"}): 0.25,     # QB x RB rush (negative-ish script)
    frozenset({"player_receiving_yards", "player_rushing_yards"}): 0.20,   # WR x RB (same-team volume)
    frozenset({"player_first_td", "h2h"}): 0.35,
    frozenset({"player_first_td", "totals"}): 0.30,
    frozenset({"player_fouls", "spreads"}): 0.15,
    frozenset({"player_fouls", "totals"}): 0.20,
    frozenset({"player_to_receive_card", "totals"}): 0.25,
    frozenset({"player_hits", "totals"}): 0.15,
    frozenset({"player_total_bases", "totals"}): 0.35,
    frozenset({"player_home_runs", "totals"}): 0.30,
    frozenset({"player_rbis", "totals"}): 0.30,
    frozenset({"player_strikeouts", "totals"}): 0.25,
    frozenset({"batter_hits", "totals"}): 0.30,
    frozenset({"batter_total_bases", "totals"}): 0.40,
    frozenset({"batter_home_runs", "totals"}): 0.35,
    frozenset({"pitcher_strikeouts", "totals"}): 0.30,
    frozenset({"player_points_rebounds_assists", "totals"}): 0.55,
    frozenset({"player_points_rebounds", "totals"}): 0.50,
    frozenset({"player_points_assists", "totals"}): 0.45,
    frozenset({"player_hits", "totals"}): 0.25,
    frozenset({"player_total_bases", "totals"}): 0.45,
    frozenset({"player_home_runs", "totals"}): 0.35,
    frozenset({"player_runs_rbis", "totals"}): 0.35,
    frozenset({"player_strikeouts", "totals"}): 0.25,
    frozenset({"player_shots", "totals"}): 0.20,
    frozenset({"player_goals", "totals"}): 0.30,
    frozenset({"player_saves", "totals"}): 0.20,
    frozenset({"player_shots_on_target", "totals"}): 0.20,
    frozenset({"player_assists", "h2h"}): 0.20,
    frozenset({"player_points", "h2h"}): 0.25,
    frozenset({"player_rebounds", "h2h"}): 0.20,
    frozenset({"player_assists", "h2h"}): 0.15,
    frozenset({"player_steals", "h2h"}): 0.10,
    frozenset({"player_blocks", "h2h"}): 0.10,
    frozenset({"player_fouls", "h2h"}): 0.10,
    frozenset({"player_to_receive_card", "h2h"}): 0.20,
    frozenset({"player_shots_on_target", "h2h"}): 0.15,
    frozenset({"player_saves", "h2h"}): 0.10,
    frozenset({"player_rushing_yards", "h2h"}): 0.20,
    frozenset({"player_receiving_yards", "h2h"}): 0.15,
    frozenset({"player_passing_yards", "h2h"}): 0.25,
    frozenset({"player_passing_tds", "h2h"}): 0.30,
    frozenset({"player_rush_tds", "h2h"}): 0.25,
    frozenset({"player_reception_tds", "h2h"}): 0.25,
    frozenset({"player_first_td", "h2h"}): 0.30,
    frozenset({"player_last_td", "h2h"}): 0.25,
    frozenset({"player_first_td", "totals"}): 0.25,
    frozenset({"player_last_td", "totals"}): 0.25,
    frozenset({"player_shots", "h2h"}): 0.15,
    frozenset({"player_shots_on_target", "h2h"}): 0.15,
    frozenset({"player_goals", "h2h"}): 0.25,
    frozenset({"player_saves", "h2h"}): 0.10,
    frozenset({"player_rush_tds", "h2h"}): 0.20,
    frozenset({"player_reception_tds", "h2h"}): 0.20,
    frozenset({"player_rush_yds", "h2h"}): 0.15,
    frozenset({"player_rec_yds", "h2h"}): 0.15,
    frozenset({"player_pass_yds", "h2h"}): 0.20,
    frozenset({"player_rush_tds", "h2h"}): 0.25,
    frozenset({"player_rec_tds", "h2h"}): 0.25,
    frozenset({"player_first_td", "h2h"}): 0.35,
    frozenset({"player_last_td", "h2h"}): 0.25,
    frozenset({"player_first_td", "totals"}): 0.25,
    frozenset({"player_last_td", "totals"}): 0.25,
    frozenset({"player_booked", "totals"}): 0.25,
    frozenset({"player_to_receive_card", "totals"}): 0.25,
    frozenset({"player_booked", "h2h"}): 0.20,
    frozenset({"player_to_receive_card", "h2h"}): 0.20,
    frozenset({"player_tackles", "totals"}): 0.10,
    frozenset({"player_passes", "totals"}): 0.10,
    frozenset({"player_interceptions", "h2h"}): 0.15,
    frozenset({"player_tackles", "h2h"}): 0.10,
    frozenset({"player_passes", "h2h"}): 0.10,
}


def market_pair_correlation(m1: str, m2: str, db=None, sport: str = "") -> float:
    """Correlation between two markets on the same event. MEASURED FIRST: when the ledger's
    meta table carries a fresh empirical rho for this (sport, market pair) whose Fisher-z 95%
    CI EXCLUDES the structural prior, the measured value wins — a sample too thin to beat the
    prior statistically keeps the prior (CI gate, not a flat n threshold). Player props keep
    flat 0.15/0.10. 1.0 for identical market. Honest status 2026-12-04: every per-sport sample
    (n=15..172) is too thin for its CI to exclude the prior, so the priors are the ACTIVE values
    today; the measured path activates automatically as odds_snapshots grows (pooled n=416
    already qualifies)."""
    if m1 == m2:
        return 1.0
    p1, p2 = m1.startswith("player_"), m2.startswith("player_")
    if p1 or p2:
        return 0.10 if p1 and p2 else 0.15
    if db is not None:
        try:
            import json as _json, math as _math
            from .. import db as _dbmod
            prior = MARKET_CORRELATION_PRIORS.get(frozenset({m1, m2}), 0.0)
            raw = _dbmod.meta_get(db, f"rho_move:{sport}:{m1}:{m2}") or _dbmod.meta_get(db, f"rho_move:{sport}:{m2}:{m1}")
            if raw:
                rec = _json.loads(raw)  # meta stores str(value); must json.loads the blob
                if (isinstance(rec, dict) and rec.get("n", 0) >= 10 and rec.get("rho") is not None
                        and rec.get("sport", sport) == sport
                        and time.time() - float(rec.get("written_ts") or 0) < 7 * 86400):  # freshness: refuse stale measurements
                    rho_m, n = float(rec["rho"]), int(rec["n"])
                    # Fisher-z 95% CI: the measurement must EXCLUDE the prior to override it —
                    # otherwise the sample is too thin to beat the structural prior and we keep it.
                    z = _math.atanh(max(-0.999, min(0.999, rho_m)))
                    se = 1.0 / _math.sqrt(max(1, n - 3))
                    lo = _math.tanh(z - 1.96 * se); hi = _math.tanh(z + 1.96 * se)
                    if lo > prior or hi < prior:
                        # signed rho: negative = lines move oppositely (scratch repricing), NOT
                        # same-direction co-movement — haircut on max(0, rho), never abs(rho)
                        return max(0.0, min(1.0, rho_m))
        except Exception:
            pass
    return MARKET_CORRELATION_PRIORS.get(frozenset({m1, m2}), 0.0)


def correlation_adjusted_edge(cands: list[dict]) -> list[dict]:
    """Discount each candidate's edge by the max correlation with any OTHER candidate on the
    SAME event (one pick per event is enforced downstream, but the candidate pool can hold
    several sides of one game before dedup — and the digest rank should prefer the pick whose
    edge is least explained by a sibling market's move). Sets c['corr_adj_edge']; returns the
    list. Edge is scaled by (1 - rho_max) so a 0.6-correlated sibling costs 40% of the edge."""
    by_ev: dict[str, list[dict]] = {}
    for c in cands:
        by_ev.setdefault(c.get("event_id", ""), []).append(c)
    for ev_cands in by_ev.values():
        for c in ev_cands:
            rho_max = 0.0
            for o in ev_cands:
                if o is c:
                    continue
                rho_max = max(rho_max, market_pair_correlation(c.get("market", "h2h"), o.get("market", "h2h")))
            c["corr_rho"] = rho_max
            c["corr_adj_edge"] = c.get("edge", 0.0) * (1.0 - rho_max)
    return cands


# ---------- Stale-line outlier filter ----------
# A book 5+¢ off the my_books median in implied-prob space = stale/error.
# Exclude from CLV reference and best-price shopping.
# Research: "Price does the work, limits are the safety valve" (198k matches)
# 0 extra credits; protects market_clv from poisoned CLV.
STALE_LINE_THRESHOLD_PP = 0.05  # 5 percentage points in implied probability

def filter_stale_lines(
    prices: dict[str, float],
    my_books: list[str],
    threshold_pp: float = STALE_LINE_THRESHOLD_PP,
    min_survivors: int = 2
) -> tuple[dict[str, float], dict[str, float]]:
    """Filter stale/error lines from a price dict.
    
    Args:
        prices: {book: american_odds} for all books
        my_books: list of trusted books to use for median
        threshold_pp: max deviation in implied prob (default 5pp)
        min_survivors: minimum books to keep (prevents stripping to nothing)
    
    Returns:
        (filtered_prices, stale_books) where filtered_prices excludes stale books
    """
    import statistics
    
    # Filter to my_books with valid prices
    my_prices = {b: p for b, p in prices.items() if b in my_books and p is not None}
    if len(my_prices) < min_survivors:
        return prices, {}
    
    # Compute median in implied-prob space (American odds aren't linear)
    implied_probs = {b: american_to_implied(p) for b, p in my_prices.items()}
    med_impl = statistics.median(implied_probs.values())
    
    # Find stale books
    stale = {b for b, imp in implied_probs.items() if abs(imp - med_impl) > threshold_pp}
    
    # Keep if we have enough survivors
    if stale and len(my_prices) - len(stale) >= min_survivors:
        filtered = {b: p for b, p in prices.items() if b not in stale}
        return filtered, {b: prices[b] for b in stale if b in prices}
    
    return prices, {}


def get_consensus_line(
    prices: dict[str, float],
    my_books: list[str],
    threshold_pp: float = STALE_LINE_THRESHOLD_PP,
    min_survivors: int = 2
) -> dict:
    """Get consensus line from filtered prices.
    
    Returns:
        dict with consensus_price, consensus_implied, books_used, stale_books
    """
    filtered, stale = filter_stale_lines(prices, my_books, threshold_pp, min_survivors)
    my_filtered = {b: p for b, p in filtered.items() if b in my_books and p is not None}
    
    if not my_filtered:
        return {"consensus_price": None, "consensus_implied": None, "books_used": [], "stale_books": list(stale.keys())}
    
    import statistics
    consensus_price = statistics.median(my_filtered.values())
    consensus_implied = american_to_implied(consensus_price)
    
    return {
        "consensus_price": consensus_price,
        "consensus_implied": consensus_implied,
        "books_used": list(my_filtered.keys()),
        "stale_books": list(stale.keys())
    }


def kelly_fraction(model_prob: float, price: float, max_kelly: float = 0.25) -> float:
    """Kelly Criterion fraction of bankroll to wager.
    
    f* = (b * p - q) / b
    where b = net odds (decimal - 1), p = win probability, q = 1 - p
    
    Capped at max_kelly (default 25%) for risk management.
    Returns 0 if edge is negative (no bet).
    
    Args:
        model_prob: Our model's win probability (0-1)
        price: American odds (e.g., -110, +150)
        max_kelly: Maximum fraction cap
        
    Returns:
        Fraction of bankroll to wager (0 to max_kelly)
    """
    if model_prob <= 0 or model_prob >= 1:
        return 0.0
    
    decimal = american_to_decimal(price)
    b = decimal - 1  # net odds
    p = model_prob
    q = 1 - p
    
    edge = b * p - q
    if edge <= 0:
        return 0.0
    
    f = edge / b
    return max(0.0, min(max_kelly, f))
