"""
Same-Game Parlay (SGP) Engine.
Builds correlated parlays using correlation priors and joint probability modeling.
"""

from __future__ import annotations
import itertools
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Set
from collections import defaultdict

from .. import db as dbmod
from ..engine import odds_math as om

logger = logging.getLogger(__name__)


@dataclass
class SGPLeg:
    """A single leg in an SGP."""
    market: str
    side: str
    price: int
    point: Optional[float]
    model_prob: float
    implied_prob: float
    edge: float
    ev: float
    player: str = ""
    market_key: str = ""


@dataclass
class SGP:
    """A Same-Game Parlay."""
    legs: List[SGPLeg]
    event_id: str
    sport: str
    joint_prob: float
    fair_price: int
    best_price: int
    edge: float
    ev: float
    stake: float
    correlation_adjusted: bool = True
    
    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "sport": self.sport if hasattr(self, 'sport') else "",
            "legs": [l.__dict__ for l in self.legs],
            "joint_prob": self.joint_prob,
            "fair_price": self.fair_price,
            "best_price": self.best_price,
            "edge": self.edge,
            "ev": self.ev,
            "stake": self.stake,
        }


class SGPEngine:
    """
    Same-Game Parlay Engine.
    Builds correlated parlays using correlation priors and joint probability modeling.
    """
    
    def __init__(self, db=None, min_legs: int = 2, max_legs: int = 4):
        self.db = db
        self.min_legs = min_legs
        self.max_legs = max_legs
        self.min_joint_edge = 0.02  # 2% minimum joint edge
        self.max_correlation = 0.8  # Cap correlation to avoid overconfidence
        self.min_leg_edge = 0.01   # Minimum edge per leg
        self.max_total_correlation = 0.6  # Max avg correlation in parlay
        
    def build_sgps_for_event(
        self,
        event_id: str,
        sport: str,
        candidate_legs: List[Dict],
        max_sgps: int = 10,
    ) -> List[Dict]:
        """
        Build all valid SGPs for a single event.
        
        Args:
            event_id: Event identifier
            sport: Sport key
            candidate_legs: List of candidate legs with model_prob, implied_prob, edge, etc.
            max_sgps: Maximum SGPs to return per event
            
        Returns:
            List of SGP dicts with joint probability, fair price, edge, EV
        """
        # Filter eligible legs
        eligible_legs = self._filter_eligible_legs(candidate_legs)
        
        if len(candidate_legs) < self.min_legs:
            return []
        
        # Generate combinations
        sgps = []
        
        for n_legs in range(self.min_legs, min(self.max_legs, len(eligible_legs)) + 1):
            for combo in itertools.combinations(eligible_legs, n_legs):
                sgp = self._build_sgp(list(combo))
                if sgp and sgp.edge >= self.min_joint_edge:
                    sgps.append(sgp)
        
        # Sort by EV descending
        sgps.sort(key=lambda x: x.ev, reverse=True)
        
        return [sgp.to_dict() for sgp in sgps[:max_sgps]]
    
    def _filter_eligible_legs(self, candidates: List[Dict]) -> List[Dict]:
        """Filter legs that meet minimum requirements for SGP inclusion."""
        eligible = []
        
        for c in candidates:
            # Must have positive edge
            if c.get("edge", 0) < 0.01:
                continue
            
            # Must have reasonable model probability
            mp = c.get("model_prob", 0)
            if mp < 0.52 or mp > 0.95:
                continue
            
            # Must have valid price
            price = c.get("price", 0)
            if price == 0:
                continue
            
            # Must have correlation data available
            market = c.get("market", "")
            if not market or market.startswith("player_"):
                # Player props need special handling
                if not c.get("player"):
                    continue
            
            eligible.append(c)
        
        return eligible
    
    def _build_sgp(self, legs: List[Dict]) -> Optional[Dict]:
        """Build an SGP from a list of legs."""
        if len(legs) < 2:
            return None
        
        # Check correlation constraints
        avg_corr = self._compute_avg_correlation(legs)
        if avg_corr > self.max_total_correlation:
            return None
        
        # Compute joint probability using correlation-adjusted model
        joint_prob = self._compute_joint_probability(legs)
        
        if joint_prob <= 0:
            return None
        
        # Get best available prices
        prices = [leg.get("price", 0) for leg in legs]
        fair_price = self._joint_prob_to_price(joint_prob)
        best_price = min(p for p in prices if p != 0)
        
        # Calculate edge and EV
        implied = 1.0 / (best_price / 100 + 1) if best_price > 0 else 1.0 / (1 - best_price / 100)
        edge = joint_prob - implied
        
        if edge < 0.02:  # 2% minimum joint edge
            return None
        
        # Calculate EV
        ev = ev_per_unit(joint_prob, min(prices), 0.0)  # push_prob=0 for SGP
        
        # Kelly stake
        kelly_fraction = max(0.0, min(0.25, edge / (odds_to_decimal(min(prices)) - 1)))
        stake = kelly_fraction * 0.5  # Conservative sizing for SGP
        
        return {
            "legs": legs,
            "joint_prob": joint_prob,
            "fair_price": fair_price,
            "best_price": best_price,
            "edge": edge,
            "ev": ev,
            "stake": stake,
            "avg_correlation": avg_corr,
        }
    
    def _compute_avg_correlation(self, legs: List[Dict]) -> float:
        """Compute average pairwise correlation among legs."""
        if len(legs) < 2:
            return 0.0
        
        correlations = []
        for i, leg1 in enumerate(legs):
            for leg2 in legs[i+1:]:
                corr = self._get_correlation(leg1, leg2)
                correlations.append(corr)
        
        return sum(correlations) / len(correlations) if correlations else 0.0
    
    def _get_correlation(self, leg1: Dict, leg2: Dict) -> float:
        """Get correlation between two legs."""
        from ..engine.odds_math import market_pair_correlation
        
        m1 = leg1.get("market", "")
        m2 = leg2.get("market", "")
        
        # Use market pair correlation
        corr = market_pair_correlation(m1, m2, sport=None)
        
        # Cap at max_correlation
        return min(corr, self.max_correlation)
    
    def _compute_joint_probability(self, legs: List[Dict]) -> float:
        """
        Compute joint probability using Gaussian copula approximation.
        For positively correlated legs, joint prob > product of marginals.
        """
        probs = [leg.get("model_prob", 0.5) for leg in legs]
        
        if len(legs) == 2:
            p1, p2 = probs
            corr = self._get_correlation(legs[0], legs[1])
            
            # Gaussian copula: Φ₂(Φ⁻¹(p1), Φ⁻¹(p2); ρ)
            z1 = norm_ppf(p1)
            z2 = norm_ppf(p2)
            
            # Bivariate normal CDF approximation
            # Using Owen's T function approximation
            rho = max(0.0, min(1.0, self._get_correlation(legs[0], legs[1])))
            
            # Simple approximation: p1 * p2 + corr * sqrt(p1(1-p1)p2(1-p2))
            joint = p1 * p2 + rho * math.sqrt(p1 * (1-p1) * p2 * (1-p2))
            return max(0.0, min(1.0, joint))
        
        elif len(legs) == 3:
            # Three-way: use pairwise correlations
            p1, p2, p3 = probs
            c12 = self._get_correlation(legs[0], legs[1])
            c13 = self._get_correlation(legs[0], legs[2])
            c23 = self._get_correlation(legs[1], legs[2])
            
            # Use multivariate normal approximation
            # Simplified: p1*p2*p3 + sum of pairwise corrections
            base = p1 * p2 * p3
            pairwise = (c12 * math.sqrt(p1*(1-p1)*p2*(1-p2)) * p3 +
                       c13 * math.sqrt(p1*(1-p1)*p3*(1-p3)) * p2 +
                       c23 * math.sqrt(p2*(1-p2)*p3*(1-p3)) * p1)
            return max(0.0, min(1.0, base + pairwise))
        
        else:
            # 4+ legs: use product with average correlation adjustment
            base = 1.0
            for p in probs:
                base *= p
            
            # Add correlation boost
            avg_corr = self._compute_avg_correlation(legs)
            if avg_corr > 0:
                # Approximate: correlation increases joint prob
                boost = 1.0 + avg_corr * (len(legs) - 1) * 0.5
                return min(1.0, base * boost)
            
            return base
    
    def _joint_prob_to_price(self, joint_prob: float) -> int:
        """Convert joint probability to American odds."""
        if joint_prob <= 0 or joint_prob >= 1:
            return 0
        decimal = 1.0 / joint_prob
        if decimal >= 2.0:
            return round((decimal - 1) * 100 / 5) * 5
        else:
            return round(-100 / (decimal - 1) / 5) * 5


def ev_per_unit(model_prob: float, price: float, push_prob: float = 0.0) -> float:
    """EV per unit staked."""
    if price == 0:
        profit = 1.0
    else:
        d = american_to_decimal(price)
        profit = d - 1 if price > 0 else 100 / abs(price)
    
    p_win = model_prob * (1.0 - 0.0)  # No push in SGP
    p_loss = 1.0 - model_prob
    return p_win * profit - p_loss


def american_to_decimal(price: float) -> float:
    if price > 0:
        return 1 + price / 100
    if price == 0:
        return 2.0
    return 1 + 100 / abs(price)


def odds_to_decimal(price: float) -> float:
    """Alias for american_to_decimal."""
    return american_to_decimal(price)


# Normal CDF inverse approximation
def norm_ppf(p: float) -> float:
    """Inverse normal CDF (percent point function)."""
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    
    # Peter John Acklam's approximation
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    elif p > 0.97575:
        q = math.sqrt(-2 * math.log(1-p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    else:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)


# Bivariate normal CDF approximation
def bivariate_normal_cdf(z1: float, z2: float, rho: float) -> float:
    """Approximate bivariate normal CDF."""
    # Drezner and Wesolowski (1990) approximation
    if rho == 0:
        return norm_cdf(z1) * norm_cdf(z2)
    
    if abs(rho) >= 1:
        return norm_cdf(min(z1, z2))
    
    # Use Genz's algorithm (simplified)
    # For production, use scipy.stats.multivariate_normal.cdf
    # This is a simplified approximation
    if rho > 0:
        return norm_cdf(min(z1, z2)) * (1 - rho) + norm_cdf((z1 + z2) / math.sqrt(2*(1+rho))) * rho
    else:
        return max(0, norm_cdf(z1) + norm_cdf(z2) - 1 + norm_cdf(min(z1, -z2)) * abs(rho))


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# --- Main SGP Generator Class ---

class SGPEngine:
    """
    Main SGP Engine class.
    Generates same-game parlays from candidate legs.
    """
    
    def __init__(
        self,
        db=None,
        min_legs: int = 2,
        max_legs: int = 4,
        min_edge_per_leg: float = 0.01,
        min_joint_edge: float = 0.02,
        max_correlation: float = 0.8,
    ):
        self.db = db
        self.min_legs = min_legs
        self.max_legs = max_legs
        self.min_edge_per_leg = min_edge_per_leg
        self.min_joint_edge = min_joint_edge
        self.max_correlation = max_correlation
    
    def generate_sgps_for_event(
        self,
        event_id: str,
        sport: str,
        candidate_legs: List[Dict],
        max_sgps: int = 10,
    ) -> List[Dict]:
        """Generate SGPs for a single event."""
        # Filter eligible legs
        eligible = self._filter_eligible_legs(candidate_legs)
        
        if len(eligible) < self.min_legs:
            return []
        
        sgps = []
        
        for n_legs in range(self.min_legs, min(self.max_legs, len(eligible)) + 1):
            for combo in itertools.combinations(eligible, n_legs):
                sgp = self._build_sgp(list(combo))
                if sgp and sgp.get("edge", 0) >= self.min_joint_edge:
                    sgp["event_id"] = event_id
                    sgp["sport"] = sport
                    sgps.append(sgp)
        
        # Sort by EV
        sgps.sort(key=lambda x: x.get("ev", 0), reverse=True)
        return sgps[:max_sgps]
    
    def _filter_eligible_legs(self, candidates: List[Dict]) -> List[Dict]:
        """Filter legs eligible for SGP inclusion."""
        eligible = []
        for c in candidates:
            if c.get("edge", 0) < self.min_edge_per_leg:
                continue
            if c.get("model_prob", 0) < 0.52 or c.get("model_prob", 0) > 0.95:
                continue
            if c.get("price", 0) == 0:
                continue
            eligible.append(c)
        return eligible
    
    def _build_sgp(self, legs: List[Dict]) -> Optional[Dict]:
        """Build an SGP from a list of legs."""
        if len(legs) < 2:
            return None
        
        # Check correlation
        avg_corr = self._compute_avg_correlation(legs)
        if avg_corr > 0.6:  # Max avg correlation
            return None
        
        # Compute joint probability
        joint_prob = self._compute_joint_probability(legs)
        if joint_prob <= 0:
            return None
        
        # Get prices
        prices = [leg.get("price", 0) for leg in legs if leg.get("price", 0) != 0]
        if not prices:
            return None
        
        fair_price = self._joint_prob_to_price(joint_prob)
        best_price = min(prices)
        
        implied = 1.0 / (best_price / 100 + 1) if best_price > 0 else 1.0 / (1 - best_price / 100)
        edge = joint_prob - implied
        
        if edge < 0.02:
            return None
        
        # EV
        ev = ev_per_unit(joint_prob, min(prices), 0.0)
        
        # Kelly stake
        kelly = max(0.0, min(0.25, edge / (odds_to_decimal(min(prices)) - 1)))
        stake = kelly * 0.5
        
        return {
            "legs": legs,
            "joint_prob": joint_prob,
            "fair_price": self._joint_prob_to_price(joint_prob),
            "best_price": best_price,
            "edge": edge,
            "ev": ev,
            "stake": stake,
            "avg_correlation": self._compute_avg_correlation(legs),
        }
    
    def _compute_avg_correlation(self, legs: List[Dict]) -> float:
        if len(legs) < 2:
            return 0.0
        correlations = []
        for i, l1 in enumerate(legs):
            for l2 in legs[i+1:]:
                correlations.append(self._get_correlation(l1, l2))
        return sum(correlations) / len(correlations) if correlations else 0.0
    
    def _get_correlation(self, leg1: Dict, leg2: Dict) -> float:
        from ..engine.odds_math import market_pair_correlation
        m1 = leg1.get("market", "")
        m2 = leg2.get("market", "")
        corr = market_pair_correlation(m1, m2, sport=None)
        return max(0.0, min(0.8, corr))  # Cap at 0.8
    
    def _compute_joint_probability(self, legs: List[Dict]) -> float:
        probs = [leg.get("model_prob", 0.5) for leg in legs]
        
        if len(legs) == 2:
            p1, p2 = probs
            corr = self._get_correlation(legs[0], legs[1])
            rho = max(0.0, min(0.8, corr))
            joint = p1 * p2 + rho * math.sqrt(p1 * (1-p1) * p2 * (1-p2))
            return max(0.0, min(1.0, joint))
        elif len(legs) == 3:
            p1, p2, p3 = probs
            c12 = self._get_correlation(legs[0], legs[1])
            c13 = self._get_correlation(legs[0], legs[2])
            c23 = self._get_correlation(legs[1], legs[2])
            base = p1 * p2 * p3
            pairwise = (c12 * math.sqrt(p1*(1-p1)*p2*(1-p2)) * p3 +
                       c13 * math.sqrt(p1*(1-p1)*p3*(1-p3)) * p2 +
                       c23 * math.sqrt(p2*(1-p2)*p3*(1-p3)) * p1)
            return max(0.0, min(1.0, base + pairwise))
        else:
            base = 1.0
            for p in probs:
                base *= p
            avg_corr = self._compute_avg_correlation(legs)
            if avg_corr > 0:
                boost = 1.0 + avg_corr * (len(legs) - 1) * 0.5
                return min(1.0, base * boost)
            return base
    
    def _joint_prob_to_price(self, joint_prob: float) -> int:
        if joint_prob <= 0 or joint_prob >= 1:
            return 0
        decimal = 1.0 / joint_prob
        if decimal >= 2.0:
            return round((decimal - 1) * 100 / 5) * 5
        else:
            return round(-100 / (decimal - 1) / 5) * 5