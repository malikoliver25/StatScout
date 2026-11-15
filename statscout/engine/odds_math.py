import math

# ---------- odds conversion (float-64 throughout; round only at output) ----------

def american_to_decimal(price: float) -> float:
    if price > 0:
        return 1 + price / 100
    return 1 + 100 / abs(price)

def decimal_to_implied(decimal: float) -> float:
    return 1.0 / decimal

def american_to_implied(price: float) -> float:
    return decimal_to_implied(american_to_decimal(price))

def breakeven_pct(price: float) -> float:
    return american_to_implied(price)

def devig_two_way(p1: float, p2: float) -> tuple[float, float]:
    """Strip the overround from two implied probs."""
    s = p1 + p2
    return p1 / s, p2 / s

def ev_per_unit(model_prob: float, price: float) -> float:
    """EV per $1 staked: model_prob * profit - (1-model_prob)*1."""
    d = american_to_decimal(price)
    profit = d - 1 if price > 0 else 100 / abs(price)
    return model_prob * profit - (1 - model_prob)

def edge(model_prob: float, price: float) -> float:
    return model_prob - breakeven_pct(price)

# ---------- key numbers (per sport) ----------
KEY_NUMBERS = {
    "americanfootball_nfl": [3, 7, 4, 6, 10, 14],
    "americanfootball_ncaaf": [3, 7, 10, 14, 6],
    "basketball_nba": [3, 5, 6, 7, 8],
    "basketball_wnba": [3, 4, 5, 6, 7],
    "basketball_ncaab": [1, 2, 3, 4, 5, 6],
    "baseball_mlb": None,  # totals: round/half-run ladder handled separately
}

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
        # key number is crossed if the original line is on the far side of it and the
        # teased line is on the near side (works for both favorite and underdog legs)
        crosses_0 = min(a, b) <= 0 <= max(a, b) and a != 0 and b != 0
        # underdog (+l teased to l+6): key crossed when l < k < l+6
        # favorite (-l teased to l+6, still negative): key crossed when |l| > k > |l+6|
        crosses_3 = (a < 3 < b) or (b < 3 < a) or (abs(a) > 3 > abs(b))
        crosses_7 = (a < 7 < b) or (b < 7 < a) or (abs(a) > 7 > abs(b))
        crosses_0 = (a < 0 < b) or (b < 0 < a) or a == 0 or b == 0
        if crosses_0 or l == 0:
            return False
        if l > 0 and not (crosses_3 and crosses_7):   # underdog: +1.5..+3 -> +7.5..+9 (endpoint +3 rejected: 3 must be interior)
            return False
        if l < 0 and not (crosses_3 and crosses_7):   # favorite: -7.5..-8.5 -> -1.5..-2.5
            return False
    return True

def parlay_odds(prices: list[float]) -> float:
    """Decimal parlay payout multiplier (independence assumed for cross-game only)."""
    d = 1.0
    for p in prices:
        d *= american_to_decimal(p)
    return d


def round_robin(legs: list, k: int):
    """All k-combinations of leg indices."""
    from itertools import combinations
    return list(combinations(range(len(legs)), k))
