"""
Feature engineering modules for StatScout.
Pure functions with clear input/output contracts.
"""
from .matchup_features import compute_matchup_features
from .context_features import compute_context_features
from .roster_features import compute_roster_features
from .market_features import compute_market_features
from .trend_features import compute_trend_features

__all__ = [
    "compute_matchup_features",
    "compute_context_features",
    "compute_roster_features",
    "compute_market_features",
    "compute_trend_features",
]