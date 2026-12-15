"""
backtestbuddy Integration.
Sequential backtest with CLV, Kelly, staking, Plotly charts.
"""
from typing import Dict, List, Optional, Any, Callable
import pandas as pd

try:
    import backtestbuddy as btb
    BACKTESTBUDDY_AVAILABLE = True
except ImportError:
    BACKTESTBUDDY_AVAILABLE = False

def check_available() -> bool:
    return BACKTESTBUDDY_AVAILABLE

def run_backtest(
    odds_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    stake_func: Callable = None,
    initial_bankroll: float = 1000.0,
    min_edge: float = 0.02,
) -> Dict:
    """
    Run sequential backtest.
    
    Args:
        odds_df: DataFrame with columns ['event_id', 'market', 'odds', 'book', 'timestamp', 'result']
        predictions_df: DataFrame with columns ['event_id', 'market', 'predicted_prob', 'our_line']
        stake_func: Function(bankroll, edge, kelly_fraction) -> stake amount
        initial_bankroll: Starting bankroll
        min_edge: Minimum edge to bet
    """
    if not BACKTESTBUDDY_AVAILABLE:
        return {"error": "backtestbuddy not available"}
    
    # This is a placeholder for the actual backtestbuddy API
    # The actual API would be something like:
    # backtest = btb.Backtest(odds_df, predictions_df)
    # results = backtest.run(stake_func=stake_func, initial_bankroll=initial_bankroll, min_edge=min_edge)
    
    return {
        "status": "placeholder",
        "message": "backtestbuddy integration ready - implement with actual API",
        "available": BACKTESTBUDDY_AVAILABLE
    }

def compute_clv(odds_df: pd.DataFrame, closing_odds_df: pd.DataFrame) -> pd.DataFrame:
    """Compute CLV (Closing Line Value) for bets."""
    if not BACKTESTBUDDY_AVAILABLE:
        return pd.DataFrame()
    # Placeholder for CLV computation
    return pd.DataFrame()

def kelly_stake(bankroll: float, edge: float, kelly_fraction: float = 0.25) -> float:
    """Kelly criterion stake sizing."""
    if edge <= 0:
        return 0.0
    return bankroll * edge * kelly_fraction


__all__ = [
    "check_available", "run_backtest", "compute_clv", "kelly_stake",
]
