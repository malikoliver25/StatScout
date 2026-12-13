"""
Domain Layer - Pure business logic for StatScout.
No external dependencies, no I/O, no framework code.
"""
from .models import Game, Pick, Market, Team, BetType
from .services import (
    calculate_kelly,
    calculate_edge,
    evaluate_pick,
    filter_picks_by_gates,
    compute_position_size,
)

__all__ = [
    # Models
    "Game",
    "Pick", 
    "Market",
    "Team",
    "BetType",
    # Services
    "calculate_kelly",
    "calculate_edge",
    "evaluate_pick",
    "filter_picks_by_gates",
    "compute_position_size",
]