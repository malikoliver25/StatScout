"""
Sharp-book primary architecture: Pinnacle + sharp books as truth anchor.
Model serves as fallback only; sharp-book devig is the primary probability source.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
from . import odds_math as om
from . import calibrate


# Sharp books in priority order (Pinnacle first, then other sharp/low-vig books)
SHARP_BOOKS = ["pinnacle", "lowvig", "betonline", "circa", "bookmaker"]

# Minimum number of sharp books required for a valid devig
MIN_SHARP_BOOKS = 2

# Maximum gap between model and sharp before model veto (50pp = 0.50)
MODEL_VETO_GAP = 0.50


def _get_sharp_prices(
    odds_snapshots: List[Dict], event_id: str, market: str, outcome: str
) -> Dict[str, Tuple[float, float]]:
    """Extract latest prices from sharp books for a given event/market/outcome.
    
    Returns: {book: (price, point)}
    """
    sharp_prices = {}
    for snap in odds_snapshots:
        if (
            snap.get("event_id") == event_id
            and snap.get("market") == market
            and snap.get("outcome") == outcome
            and snap.get("book", "").lower() in SHARP_BOOKS
        ):
            book = snap["book"].lower()
            price = snap.get("price")
            point = snap.get("point")
            if price is not None:
                sharp_prices[book] = (price, point)
    return sharp_prices


def sharp_devig(
    sharp_prices: Dict[str, Tuple[float, float]],
    market: str = "h2h"
) -> Optional[float]:
    """
    Compute sharp-book devigged probability for the given outcome.
    
    Uses power devig (k=1.1) on sharp book prices only.
    Returns the devigged probability for the first outcome, or None if insufficient data.
    """
    if len(sharp_prices) < MIN_SHARP_BOOKS:
        return None
    
    # Get implied probabilities from sharp books
    implied_probs = []
    for book, (price, point) in sharp_prices.items():
        imp = om.american_to_implied(price)
        if 0 < imp < 1:
            implied_probs.append(imp)
    
    if len(implied_probs) < MIN_SHARP_BOOKS:
        return None
    
    # Shin devig (1992) - insider-trading model, removes favorite-longshot bias more effectively
    # (98k-match study: proportional devig biases CLV vs favorites/longshots; Shin removes most bias)
    avg_imp = sum(implied_probs) / len(implied_probs)
    complement_imp = 1.0 - avg_imp
    p1, p2 = om.devig_shin(avg_imp, complement_imp)
    return p1


def sharp_book_blend(
    sharp_prices: Dict[str, Tuple[float, float]],
    weights: Optional[Dict[str, float]] = None,
    movement_speed: Optional[Dict[str, float]] = None
) -> Optional[float]:
    """
    Weighted blend of sharp book probabilities.
    
    Default static weights: Pinnacle 0.55, LowVig 0.30, BetOnline 0.15.
    When movement_speed is provided (per-book movement count per hour), weights are
    blended 50/50 static vs movement-speed so books that move first (sharp leaders)
    get higher weight — research: Pinnacle/Circa lead line moves, followers lag.
    """
    if not sharp_prices:
        return None
    
    default_weights = {"pinnacle": 0.55, "lowvig": 0.30, "betonline": 0.15}
    w = weights or default_weights
    
    probs = []
    total_w = 0.0
    for book, (price, point) in sharp_prices.items():
        book_lower = book.lower()
        weight = w.get(book_lower, 0.0)
        if weight > 0:
            # Blend with movement-speed weight: books that move faster get more weight
            if movement_speed:
                mv = movement_speed.get(book_lower, 0.0)
                # normalize movement speed to [0, 1] range via simple sigmoid-ish cap
                mv_w = min(2.0, 1.0 + mv * 0.5)  # up to 2x for fastest movers
                weight = weight * 0.5 + mv_w * 0.5
            if weight <= 0:
                continue
            imp = om.american_to_implied(price)
            if 0 < imp < 1:
                probs.append((imp, weight))
                total_w += weight
    
    if not probs or total_w == 0:
        return None
    
    # Weighted average
    blended = sum(p * w for p, w in probs) / total_w
    return blended


def get_sharp_prob(
    db, 
    event_id: str, 
    market: str, 
    outcome: str
) -> Optional[float]:
    """
    Get sharp-book devigged probability from database snapshots.
    Returns the sharp-anchor probability, or None if unavailable.
    """
    try:
        # Get latest snapshot per sharp book
        rows = db.execute(
            """SELECT book, price, point FROM odds_snapshots o 
               WHERE event_id=? AND market=? AND outcome=? 
               AND ts IN (SELECT MAX(ts) FROM odds_snapshots i 
                          WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome 
                          GROUP BY i.book)""",
            (event_id, market, outcome),
        ).fetchall()
        
        sharp_prices = {}
        for row in rows:
            book = row["book"].lower()
            if book in SHARP_BOOKS:
                price = row["price"]
                point = row["point"]
                if price is not None:
                    sharp_prices[book] = (price, row["point"])
        
        if len(sharp_prices) < MIN_SHARP_BOOKS:
            return None
        
        # Use power devig on sharp books
        return sharp_devig(sharp_prices, market)
    except Exception:
        return None


def model_veto_check(
    model_prob: float, 
    sharp_prob: Optional[float], 
    veto_gap: float = MODEL_VETO_GAP
) -> Tuple[float, bool, Optional[float]]:
    """
    Check if model should be vetoed due to sharp disagreement.
    
    Returns: (final_prob, vetoed, gap)
    - If sharp_prob available and |model - sharp| > veto_gap: use sharp, vetoed=True
    - Else: use model, vetoed=False
    """
    if sharp_prob is None:
        return model_prob, False, None
    
    gap = abs(model_prob - sharp_prob)
    if gap > veto_gap:
        # Model is anti-calibrated here — veto it
        return sharp_prob, True, gap
    return model_prob, False, gap


def dynamic_ev_threshold(
    prob_std: float, 
    floor: float = 0.005, 
    cap: float = 0.08, 
    multiplier: float = 1.5
) -> float:
    """
    Dynamic EV threshold based on probability uncertainty.
    From mlb-kalshi-bot: clamp(0.005 + 1.5 * prob_std, 0.005, 0.08)
    """
    return max(floor, min(cap, floor + multiplier * prob_std))


def league_volatility_threshold(
    base_threshold: float,
    league: str,
    league_volatility: Dict[str, float]
) -> float:
    """
    Per-league volatility-adjusted threshold.
    steam-bot style: base * (1 + league_volatility_factor)
    """
    vol = league_volatility.get(league, 0.0)
    return base_threshold * (1.0 + vol)


# Calibration metrics tracking
def compute_brier_score(predictions: List[float], outcomes: List[int]) -> float:
    """Brier score: mean((p - o)^2)"""
    if len(predictions) != len(outcomes) or not predictions:
        return 0.0
    return sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / len(predictions)


def compute_ece(predictions: List[float], outcomes: List[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)"""
    if len(predictions) != len(outcomes) or not predictions:
        return 0.0
    
    bin_edges = [i / n_bins for i in range(n_bins + 1)]
    ece = 0.0
    total = len(predictions)
    
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        bin_preds = [(p, o) for p, o in zip(predictions, outcomes) if low <= p < high]
        if not bin_preds:
            continue
        avg_pred = sum(p for p, _ in bin_preds) / len(bin_preds)
        avg_outcome = sum(o for _, o in bin_preds) / len(bin_preds)
        ece += (len(bin_preds) / total) * abs(avg_pred - avg_outcome)
    
    return ece


def compute_calibration_metrics(
    predictions: List[float], 
    outcomes: List[int], 
    n_bins: int = 10
) -> Dict[str, float]:
    """Compute full calibration metrics suite."""
    if len(predictions) != len(outcomes) or not predictions:
        return {"brier": 0.0, "ece": 0.0, "n": 0}
    
    brier = compute_brier_score(predictions, outcomes)
    ece = compute_ece(predictions, outcomes, n_bins)
    
    # Log-loss
    eps = 1e-15
    log_loss = -sum(
        o * math.log(max(p, eps)) + (1 - o) * math.log(max(1 - p, eps))
        for p, o in zip(predictions, outcomes)
    ) / len(predictions)
    
    return {
        "brier": brier,
        "ece": ece,
        "log_loss": log_loss,
        "n": len(predictions)
    }


# Circuit breaker / pause rules (steam-bot style)
class CircuitBreaker:
    """4-trigger pause engine for risk management."""
    
    def __init__(
        self,
        daily_loss_limit: float = -5.0,
        consecutive_loss_limit: int = 5,
        clv_negative_streak: int = 10,
        calibration_drift_limit: float = 0.05
    ):
        self.daily_loss_limit = daily_loss_limit
        self.consecutive_loss_limit = consecutive_loss_limit
        self.clv_negative_streak = clv_negative_streak
        self.calibration_drift_limit = calibration_drift_limit
        
        self.daily_loss = 0.0
        self.consecutive_losses = 0
        self.clv_negative_count = 0
        self.last_calibration_brier = None
        self.paused = False
        self.pause_reason = ""
    
    def update(self, result: str, units: float, clv_delta: Optional[float], brier: Optional[float]):
        """Update circuit breaker state with new result."""
        if result == "loss":
            self.daily_loss += units
            self.consecutive_losses += 1
        elif result == "win":
            self.consecutive_losses = 0
        
        if clv_delta is not None and clv_delta < 0:
            self.clv_negative_count += 1
        else:
            self.clv_negative_count = 0
        
        if brier is not None and self.last_calibration_brier is not None:
            drift = abs(brier - self.last_calibration_brier)
            if drift > self.calibration_drift_limit:
                self._trigger_pause("calibration_drift", drift)
        
        if self.daily_loss <= self.daily_loss_limit:
            self._trigger_pause("daily_loss_limit", self.daily_loss)
        
        if self.consecutive_losses >= self.consecutive_loss_limit:
            self._trigger_pause("consecutive_losses", self.consecutive_losses)
        
        if self.clv_negative_count >= self.clv_negative_streak:
            self._trigger_pause("clv_negative_streak", self.clv_negative_count)
        
        if brier is not None:
            self.last_calibration_brier = brier
    
    def _trigger_pause(self, reason: str, value):
        self.paused = True
        self.pause_reason = f"{reason}: {value}"
    
    def is_paused(self) -> bool:
        return self.paused
    
    def reset_daily(self):
        self.daily_loss = 0.0
        self.paused = False
        self.pause_reason = ""


# ECE proxy for quick monitoring (used in steam-bot)
def compute_ece_proxy(predictions: List[float], outcomes: List[int]) -> float:
    """Quick ECE proxy: |mean_pred - win_rate|"""
    if not predictions:
        return 0.0
    mean_pred = sum(predictions) / len(predictions)
    win_rate = sum(outcomes) / len(outcomes)
    return abs(mean_pred - win_rate)