"""
Bin calibration logic.
"""
import math
from ..calibrate import MARKET_BIN_EDGES, BIN_EDGES as GLOBAL_BIN_EDGES, MIN_SAMPLES, MIN_LEDGER, _market_family as _mf

# Re-export for backwards compatibility
BIN_EDGES = GLOBAL_BIN_EDGES
_min_samples = MIN_SAMPLES
_min_ledger = MIN_LEDGER


def _bin_index(prob: float, family: str = "") -> int:
    """Get bin index using per-market calibration bins if family specified, else global BIN_EDGES."""
    prob = max(0.50, min(0.99, prob))
    edges = MARKET_BIN_EDGES.get(family, GLOBAL_BIN_EDGES) if family else GLOBAL_BIN_EDGES
    for i in range(len(edges) - 1):
        if edges[i] <= prob < edges[i + 1]:
            return i
    return len(edges) - 2


def _market_family(market: str) -> str:
    """Coarse market family for per-family calibration bins."""
    return _mf(market)