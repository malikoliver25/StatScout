"""
Bin calibration logic.
"""
import math

BIN_EDGES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
MIN_SAMPLES = 5
MIN_LEDGER = 30


def _bin_index(prob: float) -> int:
    prob = max(0.50, min(0.99, prob))
    for i in range(len(BIN_EDGES) - 1):
        if BIN_EDGES[i] <= prob < BIN_EDGES[i + 1]:
            return i
    return len(BIN_EDGES) - 2


def _market_family(market: str) -> str:
    """Coarse market family for per-family calibration bins."""
    m = (market or "").lower()
    if mkt_is_h2h_family(m):
        return "h2h"
    if mkt_is_spread_family(m):
        return "spreads"
    if mkt_is_total_family(m):
        return "totals"
    if m == "parlay":
        return "parlay"
    if m.startswith("player_"):
        return "props"
    return ""