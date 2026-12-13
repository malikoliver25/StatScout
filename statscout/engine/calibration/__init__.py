"""
Calibration modules for StatScout.
Split from calibrate.py into focused modules.
"""
from .bins import _bin_index, BIN_EDGES, MIN_SAMPLES, MIN_LEDGER, _market_family
from .platt import _platt_fit, _PLATT_CACHE

__all__ = [
    # bins
    "_bin_index", "BIN_EDGES", "MIN_SAMPLES", "MIN_LEDGER", "_market_family",
    # platt
    "_platt_fit", "_PLATT_CACHE",
]