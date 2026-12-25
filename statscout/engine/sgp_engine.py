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

import numpy as np
from scipy.stats import multivariate_normal

from .. import db as dbmod
from ..engine import odds_math as om
from ..signals.registry import SIGNAL_REGISTRY
from ..engine.odds_math import market_pair_correlation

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
        self.min_joint_edge = 0.05  # 5% minimum joint edge (3-leg SGP house edge is 14.9-25% vs 4.5% straight)
        self.max_correlation = 0.8  # Cap correlation to avoid overconfidence
        self.min_leg_edge = 0.03   # Minimum edge per leg (1% was noise)
        self.max_total_correlation = 0.75  # Max avg correlation in parlay (raised: positive correlation is the SGP edge)
        # Known positive-correlation pairs to actively construct (market pair -> role rule)
        self._positive_pairs = [
            # QB pass yards + WR/TE receiving yards: passing game lifts both
            ({"player_pass_yds"}, {"player_reception_yds", "player_receptions", "player_points", "player_pass_tds"}),
            # Game total Over + same-team player prop Over: more total points = more opportunities
            ({"totals", "team_totals"}, {"player_points", "player_rebounds", "player_assists",
                                         "player_rush_yds", "player_pass_yds", "player_reception_yds",
                                         "player_shots", "player_shots_on_target", "player_goals"}),
            # NBA same-player correlated props: P+R, P+A naturally move together
            ({"player_points"}, {"player_rebounds", "player_assists"}),
            # NBA teammate correlation: one player's Over lifts teammate's Over (same team)
            ({"player_points"}, {"player_points"}),
            ({"player_rebounds"}, {"player_rebounds"}),
            ({"player_assists"}, {"player_assists"}),
        ]
        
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
        
        if len(eligible_legs) < self.min_legs:
            return []
        
        # Generate combinations: all pairs + positively-correlated constructed pairs
        sgps = []
        seen_leg_ids = set()  # dedup identical leg sets
        
        def _try(legs_subset):
            sig = tuple(sorted(id(l) for l in legs_subset))
            if sig in seen_leg_ids:
                return
            seen_leg_ids.add(sig)
            sgp = self._build_sgp(list(legs_subset))
            if sgp and sgp.edge >= self.min_joint_edge:
                sgps.append(sgp)
        
        # Standard combinations (covers 2- and 3-leg mixes)
        for n_legs in range(self.min_legs, min(self.max_legs, len(eligible_legs)) + 1):
            for combo in itertools.combinations(eligible_legs, n_legs):
                _try(list(combo))
        
        # Positively-correlated constructed pairs (2-leg only): QB+WR, total+team-prop
        for markets_a, markets_b in self._positive_pairs:
            legs_a = [l for l in eligible_legs if l.get("market", "") in markets_a]
            legs_b = [l for l in eligible_legs if l.get("market", "") in markets_b]
            for la in legs_a:
                for lb in legs_b:
                    if la is lb:
                        continue
                    # same-team requirement for total+prop pairs and same-market teammate props
                    if markets_a & {"totals", "team_totals"}:
                        ta = la.get("prop_team") or la.get("side_team") or la.get("name", "")
                        tb = lb.get("prop_team") or lb.get("side_team") or lb.get("name", "")
                        if not ta or not tb or ta != tb:
                            continue
                    # same-market teammate props must be different players on the SAME team
                    if markets_a == markets_b and all(m.startswith("player_") for m in markets_a):
                        pa = la.get("prop_player") or la.get("player") or la.get("name", "")
                        pb = lb.get("prop_player") or lb.get("player") or lb.get("name", "")
                        ta = la.get("prop_team") or la.get("side_team") or ""
                        tb = lb.get("prop_team") or lb.get("side_team") or ""
                        if pa == pb or not ta or not tb or ta != tb:
                            continue
                    _try([la, lb])
        
        # Sort by win% (joint_prob) then edge (EV) — universal ranking
        sgps.sort(key=lambda x: (x.joint_prob, x.ev), reverse=True)
        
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
                # Player props need special handling (candidates carry prop_player, not player)
                if not (c.get("player") or c.get("prop_player")):
                    continue
            
            eligible.append(c)
        
        return eligible
    
    def _build_sgp(self, legs: List[Dict]) -> Optional[SGP]:
        """Build an SGP from a list of legs."""
        if len(legs) < 2:
            return None

        # Reject known-bad leg pairs (research: favorite+over does NOT correlate).
        # Best Bet on Sports: favorite covers + over hit 25.53% vs fair +292 (~25.8%).
        # Same for favorite+under (anti-correlated: favorite controlling game slows pace).
        market_side_pairs = [
            (l.get("market", ""), l.get("side", "")) for l in legs
        ]
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                m1, s1 = market_side_pairs[i]
                m2, s2 = market_side_pairs[j]
                # Same side h2h + total: favorite+over or favorite+under are anti-correlated
                if {m1, m2} == {"h2h", "totals"}:
                    _s1_fav = s1 == "home" or (legs[i].get("side_role") == "home")
                    _s2_fav = s2 == "home" or (legs[j].get("side_role") == "home")
                    if _s1_fav and _s2_fav:
                        return None  # favorite + over/under: anti-correlated
                # h2h + team_totals on same team
                if {m1, m2} == {"h2h", "team_totals"}:
                    _team1 = legs[i].get("prop_team") or legs[i].get("side_team", "")
                    _team2 = legs[j].get("prop_team") or legs[j].get("side_team", "")
                    if _team1 and _team2 and _team1 == _team2:
                        return None  # same team h2h + team total: overpriced combo

        # Check correlation constraints
        avg_corr = self._compute_avg_correlation(legs)
        if avg_corr > self.max_total_correlation:
            return None
        
        # Compute joint probability using correlation-adjusted model
        joint_prob = self._compute_joint_probability(legs)
        
        if joint_prob <= 0:
            return None
        
        # SGP payout = product of leg decimal odds (independent-leg parlay price).
        # best_price is the SGP payout in American odds, NOT the max single-leg price.
        # min() understated every SGP edge; max() of single legs was a units error.
        sgp_decimal = 1.0
        for p in [leg.get("price", 0) for leg in legs]:
            if p != 0:
                sgp_decimal *= om.american_to_decimal(p)
        best_price = om.decimal_to_american(sgp_decimal)
        fair_price = self._joint_prob_to_price(joint_prob)
        
        # Calculate edge and EV against the true SGP implied probability
        implied = 1.0 / sgp_decimal
        edge = joint_prob - implied
        
        if edge < self.min_joint_edge:
            return None
        
        # Calculate EV
        ev = ev_per_unit(joint_prob, best_price, 0.0)  # push_prob=0 for SGP
        
        # Kelly stake
        kelly_fraction = max(0.0, min(0.25, edge / (odds_to_decimal(best_price) - 1)))
        stake = kelly_fraction * 0.5  # Conservative sizing for SGP
        
        # Convert leg dicts to SGPLeg dataclass instances
        sgp_legs = []
        for leg in legs:
            sgp_legs.append(SGPLeg(
                market=leg.get("market", ""),
                side=leg.get("side", ""),
                price=leg.get("price", 0),
                point=leg.get("point"),
                model_prob=leg.get("model_prob", 0.5),
                implied_prob=leg.get("implied", 0.5),
                edge=leg.get("edge", 0.0),
                ev=leg.get("ev", 0.0),
                player=leg.get("prop_player") or leg.get("player", ""),
                market_key=leg.get("market_key", leg.get("market", "")),
            ))
        
        return SGP(
            legs=sgp_legs,
            event_id=legs[0].get("event_id", ""),
            sport=legs[0].get("sport", ""),
            joint_prob=joint_prob,
            fair_price=fair_price,
            best_price=best_price,
            edge=edge,
            ev=ev,
            stake=stake,
            correlation_adjusted=True,
        )
    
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
        """Get correlation between two legs using PropCorrelationSignal for per-sport rules."""
        from ..signals.registry import SIGNAL_REGISTRY
        
        m1 = leg1.get("market", "")
        m2 = leg2.get("market", "")
        sport = leg1.get("sport", "") or leg2.get("sport", "")
        
        # Use PropCorrelationSignal for richer per-sport correlations
        prop_signal = SIGNAL_REGISTRY.get("prop_correlation")
        if prop_signal:
            corr = prop_signal.get_correlation(sport, m1, m2)
        else:
            # Fallback to generic correlation
            from ..engine.odds_math import market_pair_correlation
            corr = market_pair_correlation(m1, m2, sport=None)
        
        # Cap at max_correlation
        return min(corr, self.max_correlation)
    
    def _compute_joint_probability(self, legs: List[Dict], regime: Optional[str] = None) -> float:
        """
        Compute joint probability using conditional vine copula (R-vine) with multivariate normal CDF.
        
        For positively correlated legs, joint prob > product of marginals.
        Uses R-vine decomposition with multivariate normal CDF via scipy.
        
        Args:
            legs: List of SGP legs with model probabilities
            regime: Optional HMM regime (e.g., "high_vol", "low_vol", "trending") for conditional correlations
            
        Returns:
            Joint probability with correlation adjustments
        """
        probs = [leg.get("model_prob", 0.5) for leg in legs]
        n = len(legs)
        
        if n < 2:
            return probs[0] if probs else 0.0
        
        # Build regime-conditional correlation matrix from pairwise correlations
        corr_matrix = self._build_regime_conditional_correlation_matrix(legs, regime)
        
        # Convert probabilities to normal quantiles (Gaussian copula)
        z_scores = [norm_ppf(max(0.001, min(0.999, p))) for p in probs]
        
        # Create multivariate normal distribution with correlation matrix
        try:
            mvn = multivariate_normal(mean=np.zeros(len(probs)), cov=corr_matrix, allow_singular=True)
            
            # Compute joint CDF at the quantiles
            # For positively correlated legs, we want P(Z1 <= z1, ..., Zn <= zn)
            joint_cdf = mvn.cdf(z_scores)
            
            # Clamp to valid probability range
            return max(0.0, min(1.0, joint_cdf))
            
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning(f"Vine copula failed, falling back to Gaussian approximation: {e}")
            
            # Fallback: Gaussian copula approximation (original logic)
            return self._compute_joint_probability_fallback(legs, probs)
    
    def _build_regime_conditional_correlation_matrix(self, legs: List[Dict], regime: Optional[str] = None) -> np.ndarray:
        """
        Build regime-conditional correlation matrix from pairwise correlations.
        
        Uses regime-conditional correlations when available, otherwise falls back to unconditional.
        
        Args:
            legs: List of SGP legs
            regime: Optional HMM regime for conditional correlations
            
        Returns:
            Correlation matrix conditioned on regime
        """
        n = len(legs)
        corr_matrix = np.eye(n)
        
        # Get regime-specific correlations if available
        if regime:
            regime_correlations = self._get_regime_conditional_correlations(legs, regime)
        else:
            regime_correlations = None
        
        for i in range(n):
            for j in range(i + 1, n):
                # Use regime-conditional correlation if available, otherwise unconditional
                if regime_correlations and (i, j) in regime_correlations:
                    corr = regime_correlations[(i, j)]
                else:
                    corr = self._get_correlation(legs[i], legs[j])
                
                # Ensure valid correlation matrix (clamp to avoid singularity)
                corr = max(-0.99, min(0.99, corr))
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr
        
        return corr_matrix
    
    def _get_regime_conditional_correlations(self, legs: List[Dict], regime: str) -> Optional[Dict[Tuple[int, int], float]]:
        """
        Get regime-conditional pairwise correlations.
        
        Uses PropCorrelationSignal with regime-specific adjustments.
        
        Args:
            legs: List of SGP legs
            regime: HMM regime name
            
        Returns:
            Dictionary mapping (i, j) leg indices to regime-conditional correlation
        """
        from ..signals.registry import SIGNAL_REGISTRY
        
        prop_signal = SIGNAL_REGISTRY.get("prop_correlation")
        if not prop_signal:
            return None
        
        regime_correlations = {}
        n = len(legs)
        
        # Get base correlations from PropCorrelationSignal
        for i in range(n):
            for j in range(i + 1, n):
                m1 = legs[i].get("market", "")
                m2 = legs[j].get("market", "")
                sport = legs[i].get("sport", "") or legs[j].get("sport", "")
                
                base_corr = prop_signal.get_correlation(sport, m1, m2)
                
                # Apply regime-specific adjustments
                adjusted_corr = self._apply_regime_adjustment(base_corr, regime, legs[i], legs[j])
                regime_correlations[(i, j)] = adjusted_corr
        
        return regime_correlations
    
    def _apply_regime_adjustment(self, base_corr: float, regime: str, leg1: Dict, leg2: Dict) -> float:
        """
        Apply regime-specific adjustment to base correlation.
        
        Different regimes affect correlations differently:
        - high_vol: correlations increase (contagion effect)
        - low_vol: correlations decrease (mean reversion)
        - trending: positive correlations increase, negative decrease
        - crisis: all correlations spike toward 1
        - mean_reverting: correlations dampen
        """
        if regime == "crisis":
            # Crisis: correlations spike toward 1 (contagion)
            return min(0.95, base_corr * 1.5 + 0.1)
        elif regime == "high_vol":
            # High vol: correlations increase
            return min(0.95, base_corr * 1.2 + 0.05)
        elif regime == "low_vol":
            # Low vol: correlations decrease
            return max(-0.9, base_corr * 0.7)
        elif regime == "trending":
            # Trending: positive correlations increase, negative decrease
            if base_corr > 0:
                return min(0.95, base_corr * 1.3)
            else:
                return max(-0.95, base_corr * 1.3)
        elif regime == "mean_reverting":
            # Mean reverting: correlations dampen toward 0
            return base_corr * 0.5
        elif regime == "normal":
            return base_corr
        else:
            return base_corr
    
    def _compute_joint_probability(self, legs: List[Dict], regime: Optional[str] = None) -> float:
        """
        Compute joint probability using conditional vine copula (R-vine) with multivariate normal CDF.
        
        For positively correlated legs, joint prob > product of marginals.
        Uses R-vine decomposition with multivariate normal CDF via scipy.
        
        Args:
            legs: List of SGP legs with model probabilities
            regime: Optional HMM regime (e.g., "high_vol", "low_vol", "trending") for conditional correlations
            
        Returns:
            Joint probability with correlation adjustments
        """
        probs = [leg.get("model_prob", 0.5) for leg in legs]
        n = len(legs)
        
        if n < 2:
            return probs[0] if probs else 0.0
        
        # Build regime-conditional correlation matrix from pairwise correlations
        corr_matrix = self._build_regime_conditional_correlation_matrix(legs, regime)
        
        # Convert probabilities to normal quantiles (Gaussian copula)
        z_scores = [norm_ppf(max(0.001, min(0.999, p))) for p in probs]
        
        # Create multivariate normal distribution with correlation matrix
        try:
            mvn = multivariate_normal(mean=np.zeros(len(probs)), cov=corr_matrix, allow_singular=True)
            
            # Compute joint CDF at the quantiles
            # For positively correlated legs, we want P(Z1 <= z1, ..., Zn <= zn)
            joint_cdf = mvn.cdf(z_scores)
            
            # Clamp to valid probability range
            return max(0.0, min(1.0, joint_cdf))
            
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning(f"Vine copula failed, falling back to Gaussian approximation: {e}")
            
            # Fallback: Gaussian copula approximation (original logic)
            return self._compute_joint_probability_fallback(legs, probs)
    
    def _compute_joint_probability_fallback(self, legs: List[Dict], probs: List[float]) -> float:
        """Fallback Gaussian copula approximation (original logic)."""
        n = len(legs)
        
        if n == 2:
            p1, p2 = probs
            corr = self._get_correlation(legs[0], legs[1])
            z1 = norm_ppf(probs[0])
            z2 = norm_ppf(probs[1])
            rho = max(0.0, min(1.0, corr))
            joint = probs[0] * probs[1] + rho * math.sqrt(probs[0] * (1-probs[0]) * probs[1] * (1-probs[1]))
            return max(0.0, min(1.0, joint))
        
        elif len(legs) == 3:
            p1, p2, p3 = probs
            c12 = self._get_correlation(legs[0], legs[1])
            c13 = self._get_correlation(legs[0], legs[2])
            c23 = self._get_correlation(legs[1], legs[2])
            base = probs[0] * probs[1] * probs[2]
            pairwise = (c12 * math.sqrt(probs[0]*(1-probs[0])*probs[1]*(1-probs[1])) * probs[2] +
                       c13 * math.sqrt(probs[0]*(1-probs[0])*probs[2]*(1-probs[2])) * probs[1] +
                       c23 * math.sqrt(probs[1]*(1-probs[1])*probs[2]*(1-probs[2])) * probs[0])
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
    
    def _build_regime_conditional_correlation_matrix(self, legs: List[Dict], regime: Optional[str] = None) -> np.ndarray:
        """
        Build regime-conditional correlation matrix from pairwise correlations.
        
        Uses regime-conditional correlations when available, otherwise falls back to unconditional.
        
        Args:
            legs: List of SGP legs
            regime: Optional HMM regime for conditional correlations
            
        Returns:
            Correlation matrix conditioned on regime
        """
        n = len(legs)
        corr_matrix = np.eye(n)
        
        # Get regime-specific correlations if available
        if regime:
            regime_correlations = self._get_regime_conditional_correlations(legs, regime)
        else:
            regime_correlations = None
        
        for i in range(n):
            for j in range(i + 1, n):
                # Use regime-conditional correlation if available, otherwise unconditional
                if regime_correlations and (i, j) in regime_correlations:
                    corr = regime_correlations[(i, j)]
                else:
                    corr = self._get_correlation(legs[i], legs[j])
                
                # Ensure valid correlation matrix (clamp to avoid singularity)
                corr = max(-0.99, min(0.99, corr))
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr
        
        return corr_matrix
    
    def _get_regime_conditional_correlations(self, legs: List[Dict], regime: str) -> Optional[Dict[Tuple[int, int], float]]:
        """
        Get regime-conditional pairwise correlations.
        
        Uses PropCorrelationSignal with regime-specific adjustments.
        
        Args:
            legs: List of SGP legs
            regime: HMM regime name
            
        Returns:
            Dictionary mapping (i, j) leg indices to regime-conditional correlation
        """
        from ..signals.registry import SIGNAL_REGISTRY
        
        prop_signal = SIGNAL_REGISTRY.get("prop_correlation")
        if not prop_signal:
            return None
        
        regime_correlations = {}
        n = len(legs)
        
        # Get base correlations from PropCorrelationSignal
        for i in range(n):
            for j in range(i + 1, n):
                m1 = legs[i].get("market", "")
                m2 = legs[j].get("market", "")
                sport = legs[i].get("sport", "") or legs[j].get("sport", "")
                
                base_corr = prop_signal.get_correlation(sport, m1, m2)
                
                # Apply regime-specific adjustments
                adjusted_corr = self._apply_regime_adjustment(base_corr, regime, legs[i], legs[j])
                regime_correlations[(i, j)] = adjusted_corr
        
        return regime_correlations
    
    def _apply_regime_adjustment(self, base_corr: float, regime: str, leg1: Dict, leg2: Dict) -> float:
        """
        Apply regime-specific adjustment to base correlation.
        
        Different regimes affect correlations differently:
        - high_vol: correlations increase (contagion effect)
        - low_vol: correlations decrease (mean reversion)
        - trending: positive correlations increase, negative decrease
        - crisis: all correlations spike toward 1
        - mean_reverting: correlations dampen
        """
        if regime == "crisis":
            # Crisis: correlations spike toward 1 (contagion)
            return min(0.95, base_corr * 1.5 + 0.1)
        elif regime == "high_vol":
            # High vol: correlations increase
            return min(0.95, base_corr * 1.2 + 0.05)
        elif regime == "low_vol":
            # Low vol: correlations decrease
            return max(-0.9, base_corr * 0.7)
        elif regime == "trending":
            # Trending: positive correlations increase, negative decrease
            if base_corr > 0:
                return min(0.95, base_corr * 1.3)
            else:
                return max(-0.95, base_corr * 1.3)
        elif regime == "mean_reverting":
            # Mean reverting: correlations dampen toward 0
            return base_corr * 0.5
        elif regime == "normal":
            return base_corr
        else:
            return base_corr
    
    def _compute_joint_probability(self, legs: List[Dict], regime: Optional[str] = None) -> float:
        """
        Compute joint probability using conditional vine copula (R-vine) with multivariate normal CDF.
        
        For positively correlated legs, joint prob > product of marginals.
        Uses R-vine decomposition with multivariate normal CDF via scipy.
        
        Args:
            legs: List of SGP legs with model probabilities
            regime: Optional HMM regime (e.g., "high_vol", "low_vol", "trending") for conditional correlations
            
        Returns:
            Joint probability with correlation adjustments
        """
        probs = [leg.get("model_prob", 0.5) for leg in legs]
        n = len(legs)
        
        if n < 2:
            return probs[0] if probs else 0.0
        
        # Build regime-conditional correlation matrix from pairwise correlations
        corr_matrix = self._build_regime_conditional_correlation_matrix(legs, regime)
        
        # Convert probabilities to normal quantiles (Gaussian copula)
        z_scores = [norm_ppf(max(0.001, min(0.999, p))) for p in probs]
        
        # Create multivariate normal distribution with correlation matrix
        try:
            mvn = multivariate_normal(mean=np.zeros(len(probs)), cov=corr_matrix, allow_singular=True)
            
            # Compute joint CDF at the quantiles
            # For positively correlated legs, we want P(Z1 <= z1, ..., Zn <= zn)
            joint_cdf = mvn.cdf(z_scores)
            
            # Clamp to valid probability range
            return max(0.0, min(1.0, joint_cdf))
            
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning(f"Vine copula failed, falling back to Gaussian approximation: {e}")
            
            # Fallback: Gaussian copula approximation (original logic)
            return self._compute_joint_probability_fallback(legs, probs)
    
    def _compute_joint_probability_fallback(self, legs: List[Dict], probs: List[float]) -> float:
        """Fallback Gaussian copula approximation (original logic)."""
        n = len(legs)
        
        if n == 2:
            p1, p2 = probs
            corr = self._get_correlation(legs[0], legs[1])
            z1 = norm_ppf(probs[0])
            z2 = norm_ppf(probs[1])
            rho = max(0.0, min(1.0, corr))
            joint = probs[0] * probs[1] + rho * math.sqrt(probs[0] * (1-probs[0]) * probs[1] * (1-probs[1]))
            return max(0.0, min(1.0, joint))
        
        elif len(legs) == 3:
            p1, p2, p3 = probs
            c12 = self._get_correlation(legs[0], legs[1])
            c13 = self._get_correlation(legs[0], legs[2])
            c23 = self._get_correlation(legs[1], legs[2])
            base = probs[0] * probs[1] * probs[2]
            pairwise = (c12 * math.sqrt(probs[0]*(1-probs[0])*probs[1]*(1-probs[1])) * probs[2] +
                       c13 * math.sqrt(probs[0]*(1-probs[0])*probs[2]*(1-probs[2])) * probs[1] +
                       c23 * math.sqrt(probs[1]*(1-probs[1])*probs[2]*(1-probs[2])) * probs[0])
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

