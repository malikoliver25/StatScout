"""Platt scaling calibration for model_prob.

Loads coefficients from statscout/calibration_platt.json (produced by
fix_calibration.py on graded paper props). Applies per-market-family
calibration: calibrated = sigmoid(a * logit(p) + b).

Fully free — local JSON file, no external calls. If the JSON is missing or a
market family has no coefficients, falls back to identity (raw model_prob).
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional

_COEFFS: Optional[dict] = None
_JSON_PATH = os.path.join(os.path.dirname(__file__), "..", "calibration_platt.json")


def _load() -> dict:
    global _COEFFS
    if _COEFFS is not None:
        return _COEFFS
    _COEFFS = {}
    path = os.path.abspath(_JSON_PATH)
    try:
        with open(path) as f:
            _COEFFS = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        _COEFFS = {}
    return _COEFFS


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1.0 - p))


def calibrate(model_prob: float, market: str) -> float:
    """Return Platt-calibrated probability for a model_prob in a market family."""
    if model_prob is None:
        return model_prob
    p = min(max(float(model_prob), 1e-6), 1 - 1e-6)
    coeffs = _load()
    entry = coeffs.get(market)
    if not entry or "platt_a" not in entry or "platt_b" not in entry:
        return p
    a = float(entry["platt_a"])
    b = float(entry["platt_b"])
    return max(0.01, min(0.99, 1.0 / (1.0 + math.exp(-(a * _logit(p) + b)))))
