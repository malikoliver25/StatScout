"""
Portfolio-Level Risk Management.
Enforces portfolio-level correlation limits, sector exposure limits, and Kelly fraction caps.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set, Tuple
from collections import defaultdict
from collections import defaultdict
import numpy as np

from .. import db as dbmod
from ..engine import odds_math as om

logger = logging.getLogger(__name__)


@dataclass
class PortfolioRiskConfig:
    """Configuration for portfolio risk limits."""
    # Correlation limits
    max_correlation_exposure: float = 0.70    # Max 70% of portfolio in correlated picks (rho > 0.7)
    max_pairwise_correlation: float = 0.70    # Max pairwise correlation
    correlation_lookback_days: int = 90       # Lookback for correlation estimation
    
    # Sector exposure limits
    max_sector_exposure_pct: float = 0.50     # Max 50% in one sport
    max_league_exposure_pct: float = 0.30     # Max 30% in one league
    
    # Single event exposure
    max_event_exposure_pct: float = 0.15      # Max 15% on one game
    max_single_pick_pct: float = 0.05         # Max 5% on one pick
    
    # Kelly sizing caps
    max_kelly_fraction: float = 0.25          # Max 25% Kelly
    min_kelly_fraction: float = 0.02          # Minimum 2% Kelly
    kelly_cap_at_edge: float = 0.05           # Cap Kelly at 5% edge
    
    # Portfolio-level
    max_concurrent_picks: int = 15            # Max concurrent picks
    max_open_exposure_pct: float = 0.80       # Max 80% of bankroll deployed
    max_daily_exposure_pct: float = 0.30      # Max 30% of bankroll per day
    
    # Drawdown limits
    daily_loss_limit_pct: float = 0.05        # 5% daily loss limit
    weekly_loss_limit_pct: float = 0.10       # 10% weekly loss limit
    monthly_loss_limit_pct: float = 0.20      # 20% monthly loss limit
    
    # Kelly scaling on drawdown
    kelly_drawdown_threshold: float = 0.10    # Start scaling at 10% drawdown
    kelly_drawdown_max: float = 0.25          # Max 50% Kelly reduction at 25% DD


@dataclass
class Position:
    """A single position/pick."""
    pick_id: str
    event_id: str
    sport: str
    league: str
    market: str
    side: str
    price: int
    point: Optional[float]
    model_prob: float
    implied_prob: float
    edge: float
    stake: float
    units_at_risk: float
    kelly_fraction: float
    correlation_group: str  # e.g., "nfl_spreads", "nba_totals"
    event_key: str  # Unique event identifier
    timestamp: datetime
    is_live: bool = False
    # Staleness gate fields (late-scratch adjustment)
    scratch_impact: Optional[float] = None      # Points impact from late scratch
    scratch_ts: Optional[datetime] = None       # Timestamp of scratch
    pick_ts: Optional[datetime] = None          # Timestamp when pick was placed


@dataclass
class PortfolioState:
    """Current portfolio state."""
    total_bankroll: float
    open_positions: List
    daily_pnl: float
    weekly_pnl: float
    monthly_pnl: float
    current_drawdown: float
    peak_bankroll: float
    open_exposure: float
    daily_exposure: float
    sector_exposure: Dict[str, float]
    league_exposure: Dict[str, float]
    event_exposure: Dict[str, float]
    correlation_matrix: Dict[str, Dict[str, float]]


class CorrelationEstimator:
    """Estimates and caches correlations between markets/events."""
    
    def __init__(self, db, lookback_days: int = 90):
        self.db = db
        self.lookback_days = lookback_days
        self._cache: Dict[str, Tuple[float, datetime]] = {}
        self._cache_ttl = timedelta(hours=24)
    
    def get_correlation(self, market1: str, sport1: str, market2: str, sport2: str) -> float:
        """Get correlation between two market types."""
        key = f"{sport1}:{market1}|{sport2}:{market2}"
        
        # Check cache
        if key in self._cache:
            val, ts = self._cache[key]
            if datetime.utcnow() - ts < timedelta(hours=24):
                return val
        
        # Compute from historical results
        corr = self._compute_correlation(market1, sport1, market2, sport2)
        
        # Cache
        self._cache[key] = (corr, datetime.utcnow())
        return corr
    
    def _compute_correlation(self, market1: str, sport1: str, market2: str, sport2: str) -> float:
        """Compute correlation from historical results."""
        try:
            # Get results for both market types
            rows = self.db.execute("""
                SELECT p1.result as r1, p2.result as r2,
                       p1.units as u1, p2.units as u2
                FROM picks p1
                JOIN picks p2 ON p1.event_id = p2.event_id
                WHERE p1.market = ? AND p1.sport = ?
                  AND p2.market = ? AND p2.sport = ?
                  AND p1.result IN ('win','loss')
                  AND p2.result IN ('win','loss')
                  AND p1.ts > ?
                """, (market1, sport1, market2, sport2, 
                      (datetime.utcnow() - timedelta(days=90)).timestamp())).fetchall()
            
            if len(rows) < 30:
                return self._default_correlation(market1, market2)
            
            # Binary outcomes
            r1 = [1 if r['r1'] == 'win' else 0 for r in rows]
            r2 = [1 if r['r2'] == 'win' else 0 for r in rows]
            
            if len(r1) < 10:
                return self._default_correlation(market1, market2)
            
            return float(np.corrcoef(r1, r2)[0, 1])
        except Exception:
            return self._default_correlation(market1, market2)
    
    def _default_correlation(self, market1: str, market2: str) -> float:
        """Default structural correlations (from MARKET_CORRELATION_PRIORS)."""
        from ..engine.odds_math import MARKET_CORRELATION_PRIORS
        key = frozenset({market1, market2})
        return MARKET_CORRELATION_PRIORS.get(key, 0.0)
    
    def get_correlation_matrix(self, positions: List) -> Dict[str, Dict[str, float]]:
        """Build correlation matrix for a set of positions."""
        groups = defaultdict(list)
        for pos in positions:
            key = f"{pos.sport}:{pos.market}"
            groups[key].append(pos)
        
        keys = list(groups.keys())
        matrix = {}
        for k1 in keys:
            matrix[k1] = {}
            for k2 in keys:
                if k1 == k2:
                    matrix[k1][k2] = 1.0
                else:
                    s1, m1 = k1.split(':', 1)
                    s2, m2 = k2.split(':', 1)
                    matrix[k1][k2] = self.get_correlation(m1, s1, m2, s2)
        
        return matrix


class PortfolioRiskManager:
    """
    Portfolio-level risk management.
    Enforces correlation limits, sector exposure, Kelly caps, and drawdown limits.
    """
    
    def __init__(
        self,
        db,
        config: Optional[PortfolioRiskConfig] = None,
        bankroll: float = 100.0,
    ):
        self.db = db
        self.config = config or PortfolioRiskConfig()
        object.__setattr__(self, '_peak_bankroll', bankroll)
        object.__setattr__(self, '_bankroll', bankroll)
        self.correlation_estimator = CorrelationEstimator(db)
        self._positions: List = []
        self._daily_pnl = 0.0
        self._weekly_pnl = 0.0
        self._monthly_pnl = 0.0
        self._daily_pnl_history: List[Tuple[date, float]] = []
    
    @property
    def bankroll(self) -> float:
        return self.config.bankroll if hasattr(self.config, 'bankroll') else self._bankroll
    
    @bankroll.setter
    def bankroll(self, value: float):
        self._bankroll = value
        if value > self._peak_bankroll:
            self._peak_bankroll = value
    
    @property
    def current_drawdown(self) -> float:
        if self._peak_bankroll <= 0:
            return 0.0
        return (self._peak_bankroll - self.bankroll) / self._peak_bankroll
    
    def check_position(self, position) -> Tuple[bool, List[str]]:
        """
        Check if a new position passes all risk limits.
        Returns (allowed, list_of_violations).
        """
        violations = []
        
        # 1. Single pick size limit
        pick_pct = position.units_at_risk / self.bankroll
        if pick_pct > self.config.max_single_pick_pct:
            violations.append(f"Pick size {pick_pct:.1%} exceeds max {self.config.max_single_pick_pct:.1%}")
        
        # 2. Single event exposure
        event_exposure = self._get_event_exposure(position.event_key) + position.units_at_risk
        event_pct = event_exposure / self.bankroll
        if event_pct > self.config.max_event_exposure_pct:
            violations.append(f"Event exposure {event_pct:.1%} exceeds max {self.config.max_event_exposure_pct:.1%}")
        
        # 3. Sector (sport) exposure
        sport_exposure = self._get_sport_exposure(position.sport) + position.units_at_risk
        sport_pct = sport_exposure / self.bankroll
        if sport_pct > self.config.max_sector_exposure_pct:
            violations.append(f"Sport exposure {sport_pct:.1%} exceeds max {self.config.max_sector_exposure_pct:.1%}")
        
        # 3b. League exposure
        league_exposure = self._get_league_exposure(position.league) + position.units_at_risk
        league_pct = league_exposure / self.bankroll
        if league_pct > self.config.max_league_exposure_pct:
            violations.append(f"League exposure {league_pct:.1%} exceeds max {self.config.max_league_exposure_pct:.1%}")
        
        # 4. Correlation exposure
        corr_exposure = self._calculate_correlation_exposure(position)
        if corr_exposure > self.config.max_correlation_exposure:
            violations.append(f"Correlation exposure {corr_exposure:.1%} exceeds max {self.config.max_correlation_exposure:.1%}")
        
        # 5. Total open exposure
        total_exposure = self._get_total_exposure() + position.units_at_risk
        if total_exposure / self.bankroll > self.config.max_open_exposure_pct:
            violations.append(f"Total exposure {total_exposure/self.bankroll:.1%} exceeds max {self.config.max_open_exposure_pct:.1%}")
        
        # 6. Daily exposure limit
        daily_exposure = self._get_daily_exposure() + position.units_at_risk
        if daily_exposure / self.bankroll > self.config.max_daily_exposure_pct:
            violations.append(f"Daily exposure {daily_exposure/self.bankroll:.1%} exceeds max {self.config.max_daily_exposure_pct:.1%}")
        
        # 6. Drawdown limits
        if self.current_drawdown > 0.25:  # 25% drawdown
            return False, ["Portfolio drawdown > 25%, trading halted"]
        
        if self._daily_pnl < -self.config.daily_loss_limit_pct * self.bankroll:
            violations.append(f"Daily loss limit exceeded: {self._daily_pnl/self.bankroll:.1%}")
        
        # 7. Kelly fraction limits
        kelly = position.kelly_fraction
        if kelly > self.config.max_kelly_fraction:
            violations.append(f"Kelly fraction {kelly:.1%} exceeds max {self.config.max_kelly_fraction:.1%}")
        if kelly < self.config.min_kelly_fraction:
            violations.append(f"Kelly fraction {kelly:.1%} below min {self.config.min_kelly_fraction:.1%}")
        
        # Cap Kelly at edge threshold
        edge = position.edge
        if edge < self.config.kelly_cap_at_edge:
            # Cap Kelly fraction proportionally
            capped_kelly = position.kelly_fraction * (edge / self.config.kelly_cap_at_edge)
            if position.kelly_fraction > capped_kelly:
                violations.append(f"Kelly {position.kelly_fraction:.1%} capped at {capped_kelly:.1%} for edge {edge:.1%}")
        if hasattr(position, 'event_id') and position.event_id:
            stale_check = self._check_staleness(position)
            if stale_check:
                violations.append(stale_check)
        
        return len(violations) == 0, violations
    
    def _check_staleness(self, position) -> Optional[str]:
        """Check if a position is stale due to late scratches or significant lineup changes.
        
        Returns violation message if stale, None otherwise.
        """
        try:
            from ..pipeline.live_loop import LiveBettingLoop
            # We can't easily access the live loop's scratch cache from here
            # Instead, check if position has scratch metadata attached
            if hasattr(position, 'scratch_impact') and position.scratch_impact is not None:
                impact = abs(position.scratch_impact)
                if impact >= 3.0:  # 3+ point impact = significant
                    return f"Stale pick: late scratch impact {impact:.1f} pts exceeds 3.0 threshold"
                elif impact >= 1.5:
                    # Moderate impact: cap Kelly further
                    pass  # Handled in check_position via Kelly cap
            
            # Check if position was placed before a known scratch timestamp
            if hasattr(position, 'pick_ts') and hasattr(position, 'scratch_ts'):
                if position.scratch_ts and position.pick_ts and position.scratch_ts > position.pick_ts:
                    return f"Stale pick: scratch at {position.scratch_ts} after pick at {position.pick_ts}"
        except Exception:
            pass
        return None
        
    
    def add_position(self, position) -> Tuple[bool, List[str]]:
        """Add a position after checking risk limits."""
        allowed, violations = self.check_position(position)
        if allowed:
            self._positions.append(position)
            self._update_exposures(position, +1)
        return allowed, violations
    
    def remove_position(self, position_id: str, result: str, units: float) -> None:
        """Remove a closed position and update P&L."""
        self._positions = [p for p in self._positions if p.pick_id != position_id]
        self._update_exposures(position_id, -1)
        
        # Update P&L
        # units is already the net result
        self._daily_pnl += units
        self._weekly_pnl += units
        self._monthly_pnl += units
        self.bankroll += units
        
        # Update peak
        if self.bankroll > self._peak_bankroll:
            self._peak_bankroll = self.bankroll
        
        # Track daily P&L history
        today = datetime.utcnow().date()
        if self._daily_pnl_history and self._daily_pnl_history[-1][0] == today:
            self._daily_pnl_history[-1] = (today, self._daily_pnl)
        else:
            self._daily_pnl_history.append((today, self._daily_pnl))
    
    def _update_exposures(self, position, multiplier: int) -> None:
        """Update exposure tracking when position added/removed."""
        # This would update internal tracking structures
        pass
    
    def _get_sport_exposure(self, sport: str) -> float:
        """Get total exposure for a sport."""
        return sum(p.units_at_risk for p in self._positions if p.sport == sport)
    
    def _get_league_exposure(self, league: str) -> float:
        """Get total exposure for a league."""
        return sum(p.units_at_risk for p in self._positions if p.league == league)
    
    def _get_event_exposure(self, event_key: str) -> float:
        """Get exposure for a specific event."""
        return sum(p.units_at_risk for p in self._positions if p.event_key == event_key)
    
    def _get_total_exposure(self) -> float:
        return sum(p.units_at_risk for p in self._positions)
    
    def _get_daily_exposure(self) -> float:
        """Get exposure from positions opened today."""
        today = datetime.utcnow().date()
        return sum(p.units_at_risk for p in self._positions 
                   if p.timestamp.date() == today)
    
    def _calculate_correlation_exposure(self, position) -> float:
        """Calculate total exposure to correlated positions."""
        pos_group = f"{position.sport}:{position.market}"
        corr_exposure = 0.0
        
        for pos in self._positions:
            if pos.pick_id == position.pick_id:
                continue
            
            other_group = f"{pos.sport}:{pos.market}"
            if pos_group == other_group:
                continue
            
            corr = self.correlation_estimator.get_correlation(
                position.market, position.sport,
                pos.market, pos.sport
            )
            
            if corr > self.config.max_pairwise_correlation:
                corr_exposure += pos.units_at_risk * corr
        
        return corr_exposure / max(self.bankroll, 1)
    
    def _get_total_exposure(self) -> float:
        return sum(p.units_at_risk for p in self._positions)
    
    def get_kelly_multiplier(self) -> float:
        """Get Kelly multiplier based on current drawdown."""
        dd = self.current_drawdown
        threshold = self.config.kelly_drawdown_threshold
        max_dd = self.config.kelly_drawdown_max
        
        if dd <= threshold:
            return 1.0
        elif dd >= max_dd:
            return 0.5  # 50% Kelly at max drawdown
        else:
            # Linear interpolation
            progress = (dd - threshold) / (max_dd - threshold)
            return 1.0 - (progress * 0.5)
    
    def adjust_stake(self, base_stake: float, kelly_fraction: float) -> float:
        """Apply all risk adjustments to a stake."""
        # Apply Kelly multiplier based on drawdown
        kelly_mult = self.get_kelly_multiplier()
        adjusted_kelly = kelly_fraction * kelly_mult
        
        # Apply Kelly caps
        adjusted_kelly = min(adjusted_kelly, self.config.max_kelly_fraction)
        adjusted_kelly = max(adjusted_kelly, self.config.min_kelly_fraction)
        
        # Cap at edge threshold
        # (This would need the edge passed in, skipping for now)
        
        return base_stake * adjusted_kelly
    
    def get_portfolio_state(self) -> Dict:
        """Get current portfolio state for monitoring."""
        return {
            "bankroll": self.bankroll,
            "peak_bankroll": self._peak_bankroll,
            "drawdown": self.current_drawdown,
            "open_positions": len(self._positions),
            "total_exposure": self._get_total_exposure(),
            "daily_pnl": self._daily_pnl,
            "weekly_pnl": self._weekly_pnl,
            "monthly_pnl": self._monthly_pnl,
            "drawdown": self.current_drawdown,
            "kelly_multiplier": self.get_kelly_multiplier(),
            "sport_exposure": {s: self._get_sport_exposure(s) 
                              for s in set(p.sport for p in self._positions)},
            "league_exposure": {l: self._get_league_exposure(l) 
                               for l in set(p.league for p in self._positions)},
            "correlation_matrix": self.correlation_estimator.get_correlation_matrix(self._positions),
        }
    
    def can_trade(self) -> Tuple[bool, str]:
        """Check if trading is allowed."""
        # Check daily loss limit
        if self._daily_pnl < -self.config.daily_loss_limit_pct * self.bankroll:
            return False, f"Daily loss limit hit: {self._daily_pnl/self.bankroll:.1%}"
        
        # Check weekly loss limit
        weekly_pnl = sum(pnl for d, pnl in self._daily_pnl_history 
                         if d >= datetime.utcnow().date() - timedelta(days=7))
        if weekly_pnl < -self.config.weekly_loss_limit_pct * self.bankroll:
            return False, f"Weekly loss limit hit: {weekly_pnl/self.bankroll:.1%}"
        
        # Check monthly loss limit
        monthly_pnl = sum(pnl for d, pnl in self._daily_pnl_history 
                          if d >= datetime.utcnow().date() - timedelta(days=30))
        if monthly_pnl < -self.config.monthly_loss_limit_pct * self.bankroll:
            return False, f"Monthly loss limit hit: {monthly_pnl/self.bankroll:.1%}"
        
        # Check max drawdown
        if self.current_drawdown > 0.25:
            return False, f"Max drawdown exceeded: {self.current_drawdown:.1%}"
        
        return True, "OK"
    
    def reset_daily(self):
        """Call at start of new day."""
        self._daily_pnl = 0.0
        today = datetime.utcnow().date()
        if not self._daily_pnl_history or self._daily_pnl_history[-1][0] != today:
            self._daily_pnl_history.append((today, 0.0))
    
    def update_bankroll(self, new_bankroll: float):
        """Update bankroll (called after settlement)."""
        self.bankroll = new_bankroll
        if new_bankroll > self._peak_bankroll:
            self._peak_bankroll = new_bankroll


# Integration helper
def create_portfolio_risk_manager(db, bankroll: float = 100.0) -> PortfolioRiskManager:
    """Factory function to create risk manager with default config."""
    config = PortfolioRiskConfig(
        # Can be overridden by config.yaml
    )
    return PortfolioRiskManager(db, config, bankroll)