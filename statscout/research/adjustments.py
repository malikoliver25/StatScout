"""Adjustment Engine - Translates research findings into structured model adjustments."""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
from datetime import datetime
import json


class AdjustmentType(Enum):
    """Types of adjustments that can be applied to the model."""
    GATE_ADJUSTMENT = "gate_adjustment"           # Modify gate thresholds
    FEATURE_WEIGHT = "feature_weight"             # Adjust feature weights
    NEW_FEATURE = "new_feature"                   # Add new feature
    MODEL_PROB_BIAS = "model_prob_bias"           # Bias model probability
    EDGE_ADJUSTMENT = "edge_adjustment"           # Adjust edge calculation
    MARKET_REMOVAL = "market_removal"             # Remove market from active


class AdjustmentPriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class ModelAdjustment:
    """Represents a single adjustment to the model."""
    adjustment_type: AdjustmentType
    target: str  # What to adjust (e.g., 'min_edge', 'player_assists', 'min_model_prob')
    sport: str
    market: Optional[str] = None
    value: Optional[float] = None
    delta: Optional[float] = None  # Relative change
    priority: AdjustmentPriority = AdjustmentPriority.MEDIUM
    reasoning: str = ""
    evidence: str = ""
    confidence: float = 0.0  # 0-1
    expires_at: Optional[datetime] = None
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            'type': self.adjustment_type.value,
            'target': self.target,
            'sport': self.sport,
            'market': self.market,
            'value': self.value,
            'delta': self.delta,
            'priority': self.priority.value,
            'reasoning': self.reasoning,
            'evidence': self.evidence,
            'confidence': self.confidence,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'metadata': self.metadata,
        }


@dataclass
class ResearchFinding:
    """A research finding that may lead to adjustments."""
    finding_id: str
    sport: str
    market: Optional[str] = None
    game_id: Optional[str] = None
    finding_type: str = ""  # e.g., 'qb_change', 'injury_impact', 'weather_impact'
    description: str = ""
    evidence: str = ""
    confidence: float = 0.0
    impact_estimate: float = 0.0  # Expected impact on model accuracy
    suggested_adjustments: list = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)


class AdjustmentEngine:
    """
    Translates research findings into structured model adjustments.
    
    This is the integration point between the Research Agent and the
    Adaptive Gates system. It takes research findings and converts them
    into structured adjustments that can be applied to the model/gates.
    """
    
    def __init__(self):
        self.adjustment_history = []
        self.active_adjustments = {}
        
    def process_finding(self, finding: ResearchFinding) -> list:
        """
        Process a research finding and generate structured adjustments.
        
        Args:
            finding: ResearchFinding object with details
            
        Returns:
            List of ModelAdjustment objects
        """
        adjustments = []
        
        if finding.finding_type == 'qb_change':
            adjustments.extend(self._process_qb_change(finding))
        elif finding.finding_type == 'injury_impact':
            adjustments.extend(self._process_injury_impact(finding))
        elif finding.finding_type == 'weather_impact':
            adjustments.extend(self._process_weather_impact(finding))
        elif finding.finding_type == 'model_bias':
            adjustments.extend(self._process_model_bias(finding))
        elif finding.finding_type == 'market_inefficiency':
            adjustments.extend(self._process_market_inefficiency(finding))
        
        # Store in history
        for adj in adjustments:
            self.adjustment_history.append({
                'finding_id': finding.finding_id,
                'adjustment': adj.to_dict(),
                'timestamp': datetime.now().isoformat(),
            })
            
            # Track active adjustments
            key = f"{adj.sport}:{adj.target}:{adj.market or 'all'}"
            self.active_adjustments[key] = adj
        
        return adjustments
    
    def _process_qb_change(self, finding: ResearchFinding) -> list:
        """Process a QB change finding into adjustments."""
        adjustments = []
        
        # QB change affects passing offense primarily
        # Suggest gate adjustments for passing props and spreads
        metadata = finding.metadata
        old_qb = metadata.get('old_qb', '')
        new_qb = metadata.get('new_qb', '')
        reason = metadata.get('reason', 'unknown')
        
        # Determine impact direction
        if reason == 'injury':
            # Backup QB typically worse - lower passing offense
            impact = -0.15  # Negative impact on passing
        elif reason == 'bench':
            # Could be positive or negative depending on context
            impact = 0.0  # Neutral, need more info
        elif reason == 'rookie_takeover':
            # Rookie typically worse initially
            impact = -0.10
        else:
            impact = -0.05
        
        sport = finding.sport
        
        # Adjust passing props gates
        passing_markets = ['player_pass_yds', 'player_pass_tds', 'player_pass_completions', 
                          'player_pass_attempts', 'player_pass_interceptions']
        
        for market in passing_markets:
            adj = ModelAdjustment(
                adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                target='min_edge',
                sport=sport,
                market=market,
                delta=abs(impact) * 0.02,  # Increase edge requirement
                priority=AdjustmentPriority.HIGH,
                reasoning=f"QB change ({finding.metadata.get('old_qb', '?')} -> {finding.metadata.get('new_qb', '?')}) likely reduces passing efficiency",
                evidence=finding.description,
                confidence=0.7,
                metadata={
                    'old_qb': finding.metadata.get('old_qb', ''),
                    'new_qb': finding.metadata.get('new_qb', ''),
                    'reason': finding.metadata.get('reason', 'unknown'),
                }
            )
            adjustments.append(adj)
        
        # Adjust spread/total gates for this team
        adj = ModelAdjustment(
            adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
            target='min_model_prob',
            sport=finding.sport,
            market='spreads',
            delta=abs(impact) * 0.03,
            priority=AdjustmentPriority.MEDIUM,
            reasoning=f"QB change affects offensive efficiency, adjust spread probability floor",
            evidence=finding.description,
            confidence=0.65,
        )
        adjustments.append(adj)
        
        # If QB change is severe, consider removing some markets temporarily
        if impact < -0.1:
            adj = ModelAdjustment(
                adjustment_type=AdjustmentType.MARKET_REMOVAL,
                target='player_pass_tds',
                sport=finding.sport,
                market='player_pass_tds',
                priority=AdjustmentPriority.MEDIUM,
                reasoning="Significant QB downgrade makes passing TDs highly unpredictable",
                evidence=finding.description,
                confidence=0.6,
                expires_at=datetime.now().replace(hour=23, minute=59, second=59),
            )
            adjustments.append(adj)
        
        return adjustments
    
    def _process_injury_impact(self, finding: ResearchFinding) -> list:
        """Process injury impact findings into adjustments."""
        adjustments = []
        
        impacts = finding.metadata.get('impacts', [])
        if not impacts:
            return adjustments
        
        sport = finding.sport
        total_impact = finding.metadata.get('total_impact_score', 0)
        
        # For each significant injury, create adjustments
        for impact in finding.metadata.get('impacts', []):
            player = impact.get('player', '')
            position = impact.get('position', '')
            status = impact.get('status', '')
            impact_score = impact.get('impact_score', 0)
            
            if impact_score < 0.2:
                continue
            
            # Position-specific adjustments
            if position == 'QB':
                # QB injury affects passing markets most
                for market in ['player_pass_yds', 'player_pass_tds', 'player_pass_completions']:
                    adj = ModelAdjustment(
                        adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                        target='min_edge',
                        sport=finding.sport,
                        market=market,
                        delta=impact_score * 0.03,
                        priority=AdjustmentPriority.HIGH,
                        reasoning=f"QB {player} {status} significantly impacts passing offense",
                        evidence=finding.description,
                        confidence=0.8,
                        metadata={'player': player, 'position': position, 'status': status},
                    )
                    adjustments.append(adj)
                
                # Also affect team totals and spreads
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_model_prob',
                    sport=finding.sport,
                    market='totals',
                    delta=impact_score * 0.02,
                    priority=AdjustmentPriority.MEDIUM,
                    reasoning=f"QB injury reduces scoring expectation",
                    evidence=finding.description,
                    confidence=0.7,
                )
                adjustments.append(adj)
                
            elif position in ['RB', 'WR', 'TE']:
                # Skill position injuries affect receiving/rushing props
                if position == 'RB':
                    markets = ['player_rush_yds', 'player_rush_tds', 'player_receptions']
                elif position == 'WR':
                    markets = ['player_receptions', 'player_reception_yds', 'player_reception_tds']
                else:  # TE
                    markets = ['player_receptions', 'player_reception_yds', 'player_reception_tds']
                
                for market in markets:
                    adj = ModelAdjustment(
                        adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                        target='min_edge',
                        sport=finding.sport,
                        market=market,
                        delta=impact_score * 0.02,
                        priority=AdjustmentPriority.MEDIUM,
                        reasoning=f"{position} {player} {status} impacts {market}",
                        evidence=finding.description,
                        confidence=0.65,
                        metadata={'player': player, 'position': position, 'status': status},
                    )
                    adjustments.append(adj)
                    
            elif position in ['LT', 'RT', 'C', 'G']:
                # O-line injuries affect rushing and pass protection
                for market in ['player_rush_yds', 'player_pass_yds']:
                    adj = ModelAdjustment(
                        adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                        target='min_edge',
                        sport=finding.sport,
                        market=market,
                        delta=impact_score * 0.015,
                        priority=AdjustmentPriority.MEDIUM,
                        reasoning=f"O-line injury ({player}) affects {market}",
                        evidence=finding.description,
                        confidence=0.55,
                        metadata={'player': player, 'position': position, 'status': status},
                    )
                    adjustments.append(adj)
                    
            elif position in ['CB', 'S', 'LB', 'DE', 'DT']:
                # Defensive injuries affect opposing offense props
                # This is harder to quantify, but we can note it
                pass
        
        # Overall team impact adjustments
        if total_impact > 0.5:
            # Significant team impact - adjust all markets for this team
            adj = ModelAdjustment(
                adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                target='min_model_prob',
                sport=finding.sport,
                market='spreads',
                delta=total_impact * 0.02,
                priority=AdjustmentPriority.HIGH,
                reasoning=f"Cumulative injury impact ({total_impact:.2f}) significantly weakens team",
                evidence=finding.description,
                confidence=0.75,
            )
            adjustments.append(adj)
        
        return adjustments
    
    def _process_weather_impact(self, finding: ResearchFinding) -> list:
        """Process weather impact findings into adjustments."""
        adjustments = []
        
        weather = finding.metadata
        temp = weather.get('temperature')
        wind = weather.get('wind_speed')
        precip = weather.get('precipitation')
        dome = weather.get('dome', False)
        
        if dome:
            return adjustments  # No weather impact in dome
        
        sport = finding.sport
        
        # Wind impact - affects passing and kicking
        if wind and wind > 15:
            for market in ['player_pass_yds', 'player_pass_tds', 'player_pass_completions',
                          'player_kicking_points', 'player_field_goals']:
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_edge',
                    sport=finding.sport,
                    market=market,
                    delta=0.02,
                    priority=AdjustmentPriority.MEDIUM,
                    reasoning=f"High wind ({wind} mph) impacts {market}",
                    evidence=f"Wind speed {wind} mph reduces passing/kicking accuracy",
                    confidence=0.7,
                    metadata={'wind_speed': wind},
                )
                adjustments.append(adj)
            
            # Wind reduces totals
            adj = ModelAdjustment(
                adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                target='min_model_prob',
                sport=finding.sport,
                market='totals',
                delta=0.015,
                priority=AdjustmentPriority.MEDIUM,
                reasoning="High wind reduces scoring",
                evidence=f"Wind speed {wind} mph",
                confidence=0.65,
            )
            adjustments.append(adj)
        
        # Precipitation impact
        if precip and precip > 0.1:
            for market in ['totals', 'player_pass_yds', 'player_rush_yds']:
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_edge',
                    sport=finding.sport,
                    market=market,
                    delta=0.015,
                    priority=AdjustmentPriority.MEDIUM,
                    reasoning=f"Precipitation impacts {market}",
                    evidence=f"Precipitation {precip} inches",
                    confidence=0.6,
                )
                adjustments.append(adj)
        
        # Extreme cold
        if temp and temp < 20:
            for market in ['totals', 'player_pass_yds', 'player_kicking_points']:
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_edge',
                    sport=finding.sport,
                    market=market,
                    delta=0.01,
                    priority=AdjustmentPriority.LOW,
                    reasoning=f"Extreme cold ({temp}F) impacts {market}",
                    evidence=f"Temperature {temp}F",
                    confidence=0.5,
                )
                adjustments.append(adj)
        
        return adjustments
    
    def _process_model_bias(self, finding: ResearchFinding) -> list:
        """Process model bias findings."""
        adjustments = []
        
        # Model bias means systematic over/under prediction for a market
        bias = finding.metadata.get('bias', 0)  # Positive = overpredicts
        market = finding.market
        sport = finding.sport
        
        if abs(bias) > 0.05:  # Significant bias
            if bias > 0:
                # Model overpredicts - increase edge requirement
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_edge',
                    sport=sport,
                    market=market,
                    delta=abs(bias) * 0.5,
                    priority=AdjustmentPriority.HIGH,
                    reasoning=f"Model overpredicts {market} by {bias:.2f}, increasing edge requirement",
                    evidence=finding.description,
                    confidence=0.8,
                )
                adjustments.append(adj)
            else:
                # Model underpredicts - could lower edge but be careful
                adj = ModelAdjustment(
                    adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                    target='min_edge',
                    sport=sport,
                    market=market,
                    delta=-abs(bias) * 0.3,  # Slight reduction
                    priority=AdjustmentPriority.MEDIUM,
                    reasoning=f"Model underpredicts {market} by {abs(bias):.2f}, slightly reducing edge requirement",
                    evidence=finding.description,
                    confidence=0.6,
                )
                adjustments.append(adj)
        
        return adjustments
    
    def _process_market_inefficiency(self, finding: ResearchFinding) -> list:
        """Process market inefficiency findings."""
        adjustments = []
        
        # Market inefficiency = consistent edge in a specific direction
        edge = finding.metadata.get('edge', 0)
        market = finding.market
        sport = finding.sport
        sample_size = finding.metadata.get('sample_size', 0)
        
        if abs(edge) > 0.03 and sample_size >= 20:
            # Consistent edge found - this is actually good, we want to KEEP it
            # But we might want to protect it by not over-adjusting gates
            adj = ModelAdjustment(
                adjustment_type=AdjustmentType.GATE_ADJUSTMENT,
                target='min_edge',
                sport=sport,
                market=market,
                delta=-0.01,  # Slightly lower edge requirement to capture more
                priority=AdjustmentPriority.LOW,
                reasoning=f"Confirmed edge ({edge:.2f}) in {market} with n={sample_size}, slightly lowering gate to capture more",
                evidence=finding.description,
                confidence=0.7,
            )
            adjustments.append(adj)
        
        return adjustments
    
    def apply_adjustments_to_gates(self, adjustments: list, current_gates: dict) -> dict:
        """
        Apply a list of adjustments to current gate configuration.
        
        Args:
            adjustments: List of ModelAdjustment objects
            current_gates: Current gate configuration
            
        Returns:
            Updated gates dictionary
        """
        updated = current_gates.copy()
        
        for adj in adjustments:
            if adj.adjustment_type == AdjustmentType.GATE_ADJUSTMENT:
                key = f"{adj.sport}:{adj.target}"
                if adj.market:
                    key += f":{adj.market}"
                
                if key not in updated:
                    updated[key] = adj.value if adj.value is not None else 0.0
                
                if adj.delta is not None:
                    updated[key] += adj.delta
                
                if adj.value is not None:
                    updated[key] = adj.value
                    
        return updated
    
    def get_active_adjustments(self) -> dict:
        """Get currently active adjustments."""
        return {k: v.to_dict() for k, v in self.active_adjustments.items()}
    
    def expire_adjustments(self):
        """Remove expired adjustments."""
        now = datetime.now()
        expired_keys = [
            k for k, v in self.active_adjustments.items()
            if v.expires_at and v.expires_at < now
        ]
        for k in expired_keys:
            del self.active_adjustments[k]
    
    def get_history(self, limit: int = 100) -> list:
        """Get adjustment history."""
        return self.adjustment_history[-limit:]