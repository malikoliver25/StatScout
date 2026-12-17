"""
Key numbers and pick utilities.
"""
from typing import List, Optional


KEY_NUMBERS_NFL = [3, 7, 10, 14, 17, 20, 24, 27, 28, 31]
KEY_NUMBERS_NBA = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
KEY_NUMBERS_MLB = [1]  # Run line
KEY_NUMBERS_NHL = [1]  # Puck line
KEY_NUMBERS_NCAAF = [3, 7, 10, 14, 17, 21, 24, 28, 31, 35]
KEY_NUMBERS_NCAAB = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def key_numbers_for(sport: str) -> List[int]:
    """Get key numbers for a sport."""
    mapping = {
        "americanfootball_nfl": KEY_NUMBERS_NFL,
        "americanfootball_ncaaf": KEY_NUMBERS_NCAAF,
        "basketball_nba": KEY_NUMBERS_NBA,
        "basketball_ncaab": KEY_NUMBERS_NCAAB,
        "baseball_mlb": KEY_NUMBERS_MLB,
        "icehockey_nhl": KEY_NUMBERS_NHL,
    }
    return mapping.get(sport, [])


def is_key_number(sport: str, point: Optional[float]) -> bool:
    """Check if a point spread is on a key number."""
    if point is None:
        return False
    keys = key_numbers_for(sport)
    if not keys:
        return False
    return min(abs(abs(point) - k) for k in keys) <= 0.5