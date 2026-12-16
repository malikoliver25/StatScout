"""
GateCouncil - Multi-Agent Gate System (Debate → Select → Gate)
Replaces single GateAgent with specialist agents that vote on candidates.

Architecture per survey best practices:
- DEBATE: Each specialist votes YES/NO + confidence
- SELECTION: Retain candidates with ≥3/6 YES votes  
- GATING: Hard rules block unsafe actions
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Awaitable
from enum import Enum
from datetime import datetime
from collections import defaultdict

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Gate Council Data Structures
# ============================================================

class Vote(Enum):
    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


@dataclass
class SpecialistVote:
    agent_name: str
    vote: Vote
    confidence: float  # 0.0 - 1.0
    reason: str
    suggested_adjustments: Dict[str, float] = field(default_factory=dict)


@dataclass
class GateDecision:
    candidate_id: str
    candidate: Dict[str, Any] = field(default_factory=dict)  # Full candidate dict with category_scores, model_prob, entry_price, etc.
    votes: List[SpecialistVote] = field(default_factory=list)
    yes_count: int = 0
    no_count: int = 0
    abstain_count: int = 0
    passed_selection: bool = False  # ≥3 YES votes
    final_decision: bool = False  # passed_selection AND no hard gate blocks
    hard_gate_blocks: List[str] = field(default_factory=list)
    composite_adjustments: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class SpecialistGateAgent(BaseAgent):
    """Base class for specialist gate agents."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus, name: str, specialty: str):
        super().__init__(config, event_bus)
        self.name = name
        self.specialty = specialty
        self._vote_threshold = config.params.get("vote_threshold", 0.6)
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        """Override in subclass to implement specialist logic."""
        raise NotImplementedError


# ============================================================
# Specialist Agents
# ============================================================

class EdgeGateAgent(SpecialistGateAgent):
    """Specializes in edge thresholds, edge decay, edge quality."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "EdgeGateAgent", "edge_quality")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        edge = candidate.get("edge", 0)
        model_prob = candidate.get("model_prob", 0)
        market = candidate.get("market", "")
        sport = candidate.get("sport", "")
        
        # Base thresholds from config
        min_edge = self.config.params.get("min_edge_to_pick", 0.05)
        max_edge = self.config.params.get("max_edge_to_pick", 0.15)
        
        # Edge quality checks
        reasons = []
        confidence = 0.0
        adjustments = {}
        
        if edge < min_edge:
            reasons.append(f"Edge {edge:.3f} below minimum {min_edge:.3f}")
            confidence = 0.9
            vote = Vote.NO
        elif edge > max_edge:
            reasons.append(f"Edge {edge:.3f} exceeds maximum {max_edge:.3f} - potential model error")
            confidence = 0.8
            vote = Vote.NO
        elif edge > max_edge * 0.8:
            # High edge - needs extra scrutiny
            reasons.append(f"High edge {edge:.3f} - flagged for extra review")
            confidence = 0.5
            vote = Vote.YES
        else:
            reasons.append(f"Edge {edge:.3f} in acceptable range [{min_edge:.3f}, {max_edge:.3f}]")
            confidence = 0.7
            vote = Vote.YES
        
        # Edge decay check (if we have entry vs current)
        entry_edge = candidate.get("entry_edge")
        if entry_edge is not None and entry_edge > 0:
            decay = (entry_edge - edge) / entry_edge
            if decay > 0.3:
                reasons.append(f"Edge decayed {decay:.1%} from entry")
                confidence = max(confidence, 0.6)
                vote = Vote.NO
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons),
            suggested_adjustments=adjustments
        )


class ProbabilityGateAgent(SpecialistGateAgent):
    """Specializes in model probability floors/ceilings, calibration."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "ProbabilityGateAgent", "probability_calibration")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        model_prob = candidate.get("model_prob", 0)
        edge = candidate.get("edge", 0)
        
        min_mp = self.config.params.get("min_model_prob", 0.55)
        max_mp = self.config.params.get("max_model_prob", 0.90)
        
        reasons = []
        confidence = 0.0
        adjustments = {}
        
        if model_prob < min_mp:
            reasons.append(f"Model prob {model_prob:.3f} below minimum {min_mp:.3f} - coin flip risk")
            confidence = 0.85
            vote = Vote.NO
        elif model_prob > max_mp:
            reasons.append(f"Model prob {model_prob:.3f} exceeds maximum {max_mp:.3f} - overconfident (0W-9L pattern)")
            confidence = 0.9
            vote = Vote.NO
        elif model_prob > max_mp * 0.95:
            reasons.append(f"Model prob {model_prob:.3f} near overconfident zone")
            confidence = 0.5
            vote = Vote.YES
        else:
            reasons.append(f"Model prob {model_prob:.3f} in calibrated range [{min_mp:.3f}, {max_mp:.3f}]")
            confidence = 0.7
            vote = Vote.YES
        
        # Calibration check (if we have historical Brier scores)
        sport = candidate.get("sport", "")
        market = candidate.get("market", "")
        calibration_key = f"{sport}:{market}"
        
        # Could check historical calibration for this sport/market
        # For now, use global params
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons),
            suggested_adjustments=adjustments
        )


class MarketStructureAgent(SpecialistGateAgent):
    """Specializes in consensus, line movement, sharp action, steam/RLM."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "MarketStructureAgent", "market_structure")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        consensus = candidate.get("consensus", 0)
        line_movement = candidate.get("line_movement", {})
        sharp_action = candidate.get("sharp_action", {})
        stale_seconds = candidate.get("stale_seconds", 0)
        
        min_consensus = self.config.params.get("min_consensus", 0.4)
        max_stale = self.config.params.get("max_stale_seconds", 300)
        
        reasons = []
        confidence = 0.0
        adjustments = {}
        
        # Consensus check
        if consensus < min_consensus:
            reasons.append(f"Consensus {consensus:.1%} below minimum {min_consensus:.1%} - ghost line risk")
            confidence = 0.8
            vote = Vote.NO
        else:
            reasons.append(f"Consensus {consensus:.1%} meets threshold")
            confidence = 0.6
            vote = Vote.YES
        
        # Sharp action alignment
        sharp_side = sharp_action.get("side")
        candidate_side = candidate.get("side")
        if sharp_side and candidate_side and sharp_side != candidate_side:
            reasons.append(f"Sharp money on {sharp_side}, we're on {candidate_side} - fade alignment")
            confidence = max(confidence, 0.7)
            vote = Vote.NO
        
        # Line movement direction
        movement = line_movement.get("direction", 0)  # positive = toward our side
        if movement < -0.02:
            reasons.append(f"Line moved against us ({movement:.3f})")
            confidence = max(confidence, 0.5)
            vote = Vote.NO
        
        # Staleness
        if stale_seconds > max_stale:
            reasons.append(f"Line stale {stale_seconds}s > {max_stale}s")
            confidence = 0.7
            vote = Vote.NO
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons),
            suggested_adjustments=adjustments
        )


class RiskGateAgent(SpecialistGateAgent):
    """Specializes in CLV leaks, exposure limits, circuit breakers."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "RiskGateAgent", "risk_management")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        clv_leak = candidate.get("clv_leak", 0)
        sport = candidate.get("sport", "")
        market = candidate.get("market", "")
        
        # Get portfolio context
        portfolio = context.get("portfolio", {})
        total_exposure = portfolio.get("total_exposure", 0)
        sport_exposure = portfolio.get("sport_exposure", {}).get(sport, 0)
        
        max_total_exposure = self.config.params.get("max_total_exposure", 15.0)
        max_sport_exposure = self.config.params.get("max_sport_exposure", 5.0)
        max_clv_leak = self.config.params.get("max_clv_leak", 0.05)
        
        reasons = []
        confidence = 0.0
        adjustments = {}
        
        # CLV leak check
        if abs(clv_leak) > max_clv_leak:
            reasons.append(f"CLV leak {clv_leak:.3f} exceeds {max_clv_leak:.3f} - model vs market disagreement")
            confidence = 0.7
            vote = Vote.NO
        else:
            reasons.append(f"CLV leak {clv_leak:.3f} acceptable")
            confidence = 0.5
            vote = Vote.YES
        
        # Exposure limits
        proposed_stake = candidate.get("stake", 0)
        
        if total_exposure + proposed_stake > max_total_exposure:
            reasons.append(f"Would exceed total exposure limit ({total_exposure + proposed_stake:.1f} > {max_total_exposure:.1f})")
            confidence = 0.9
            vote = Vote.NO
        
        if sport_exposure + proposed_stake > max_sport_exposure:
            reasons.append(f"Would exceed {sport} exposure limit ({sport_exposure + proposed_stake:.1f} > {max_sport_exposure:.1f})")
            confidence = 0.8
            vote = Vote.NO
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons),
            suggested_adjustments=adjustments
        )


class WeatherGateAgent(SpecialistGateAgent):
    """Specializes in weather adjustments per sport."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "WeatherGateAgent", "weather_impact")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        weather = candidate.get("weather", {})
        sport = candidate.get("sport", "")
        
        wind_mph = weather.get("wind_mph", 0)
        precipitation = weather.get("precipitation", False)
        temp_f = weather.get("temp_f", 70)
        
        reasons = []
        confidence = 0.0
        adjustments = {}
        vote = Vote.YES  # Default - weather rarely blocks outright
        
        if sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
            # Wind impact on passing/kicking
            if wind_mph > 20:
                reasons.append(f"High wind {wind_mph}mph - significant passing/kicking impact")
                confidence = 0.7
                # Don't block, but adjust
                adjustments["wind_penalty"] = min((wind_mph - 15) * 0.01, 0.08)
            elif wind_mph > 12:
                reasons.append(f"Moderate wind {wind_mph}mph - minor passing impact")
                adjustments["wind_penalty"] = (wind_mph - 10) * 0.005
        
        elif sport in ("baseball_mlb",):
            # Wind impact on totals
            if wind_mph > 15:
                reasons.append(f"High wind {wind_mph}mph - MLB totals impact")
                adjustments["wind_totals_factor"] = 0.02 if weather.get("wind_out", True) else -0.02
        
        if precipitation:
            reasons.append("Precipitation expected - pacing/slippage risk")
            adjustments["precip_penalty"] = 0.015
            confidence = max(confidence, 0.4)
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons) if reasons else "Weather conditions normal",
            suggested_adjustments=adjustments
        )


class InjuryGateAgent(SpecialistGateAgent):
    """Specializes in key player injury impact, snap share projections."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus, "InjuryGateAgent", "injury_impact")
    
    async def vote(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> SpecialistVote:
        injuries = candidate.get("injuries", {})
        sport = candidate.get("sport", "")
        is_prop = candidate.get("is_prop", False)
        player = candidate.get("player", "")
        
        reasons = []
        confidence = 0.0
        adjustments = {}
        vote = Vote.YES
        
        # Key injuries on our side
        our_injuries = injuries.get("our_side", [])
        opp_injuries = injuries.get("opponent_side", [])
        
        key_our_out = [i for i in our_injuries if i.get("status") == "Out"]
        key_our_questionable = [i for i in our_injuries if i.get("status") == "Questionable"]
        key_opp_out = [i for i in opp_injuries if i.get("status") == "Out"]
        
        # Prop-specific: player injury
        if is_prop and player:
            player_injury = next((i for i in our_injuries if i.get("name", "").lower() == player.lower()), None)
            if player_injury:
                if player_injury.get("status") == "Out":
                    reasons.append(f"Prop player {player} ruled OUT")
                    confidence = 0.95
                    vote = Vote.NO
                elif player_injury.get("status") == "Questionable":
                    reasons.append(f"Prop player {player} QUESTIONABLE - snap share risk")
                    confidence = 0.7
                    adjustments["snap_share_penalty"] = 0.15
        
        # Team injuries
        if len(key_our_out) >= 2:
            reasons.append(f"Multiple key players OUT on our side: {[i.get('name') for i in key_our_out]}")
            confidence = 0.8
            vote = Vote.NO
        elif len(key_our_out) == 1:
            reasons.append(f"Key player OUT: {key_our_out[0].get('name')}")
            confidence = 0.6
            adjustments["injury_penalty"] = 0.03
        
        if len(key_our_questionable) >= 2:
            reasons.append(f"Multiple questionable players: {[i.get('name') for i in key_our_questionable]}")
            confidence = 0.5
            adjustments["questionable_penalty"] = 0.02
        
        if key_opp_out:
            reasons.append(f"Opponent missing key players: {[i.get('name') for i in key_opp_out]}")
            confidence = 0.5
            # This is positive for us, don't block
        
        return SpecialistVote(
            agent_name=self.name,
            vote=vote,
            confidence=confidence,
            reason="; ".join(reasons) if reasons else "No significant injury concerns",
            suggested_adjustments=adjustments
        )


# ============================================================
# Gate Council - Main Coordinator
# ============================================================

class GateCouncil(BaseAgent):
    """
    Multi-Agent Gate Council implementing Debate → Select → Gate pattern.
    
    Flow:
    1. DEBATE: All 6 specialists vote on each candidate
    2. SELECTION: Retain candidates with ≥3 YES votes (simple majority)
    3. GATING: Hard gates block unsafe actions (risk, regulatory)
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        # Create specialist agents
        self.specialists = {
            "edge": EdgeGateAgent(config, event_bus),
            "probability": ProbabilityGateAgent(config, event_bus),
            "market": MarketStructureAgent(config, event_bus),
            "risk": RiskGateAgent(config, event_bus),
            "weather": WeatherGateAgent(config, event_bus),
            "injury": InjuryGateAgent(config, event_bus),
        }
        
        # Selection threshold
        self.selection_threshold = config.params.get("selection_threshold", 3)  # Need 3 YES votes
        
        # Hard gate rules (cannot be overridden by votes)
        self.hard_gates = {
            "max_model_prob": config.params.get("max_model_prob", 0.90),
            "min_model_prob": config.params.get("min_model_prob", 0.55),
            "max_total_exposure": config.params.get("max_total_exposure", 15.0),
            "max_sport_exposure": config.params.get("max_sport_exposure", 5.0),
            "max_pick_price": config.params.get("max_pick_price", -300),
            "min_pick_price": config.params.get("min_pick_price", 250),
        }
        
        # Subscribe to gate evaluation events
        self.event_bus.subscribe("gates.evaluate", self._on_evaluate_candidates)
        self.event_bus.subscribe("gates.evaluate_single", self._on_evaluate_single)
        
        # Subscribe to config changes from ConfigManager
        self.event_bus.subscribe("config.changed", self._on_config_changed)
    
    async def _on_start(self) -> None:
        print("[GateCouncil] Multi-agent gate council started with 6 specialists")
        
        # Request initial config
        await self.event_bus.publish("config.get_current", {
            "request_id": f"gate_council_init_{int(time.time())}"
        })
        self.event_bus.subscribe("config.current_result", self._on_config_loaded)
    
    async def _on_config_loaded(self, event: Event) -> None:
        """Load initial config from ConfigManager."""
        config = event.data.get("config", {})
        if config:
            self._update_hard_gates(config)
    
    async def _on_config_changed(self, event: Event) -> None:
        """Update hard gates when ConfigManager applies a change."""
        path = event.data.get("path", [])
        new_value = event.data.get("new_value")
        
        # Check if this affects our hard gates
        if len(path) >= 2 and path[0] == "regime":
            # Regime-specific config - will be applied on next evaluation via context
            pass
        elif path[-1] in ["max_model_prob", "min_model_prob", "max_total_exposure", 
                          "max_sport_exposure", "max_pick_price", "min_pick_price"]:
            # Direct hard gate update
            self.hard_gates[path[-1]] = new_value
            print(f"[GateCouncil] Updated hard gate {path[-1]} = {new_value}")
    
    def _update_hard_gates(self, config: Dict[str, Any]) -> None:
        """Update hard gates from full config."""
        if "gates" in config:
            gates_config = config["gates"]
            for key in ["max_model_prob", "min_model_prob", "max_total_exposure",
                       "max_sport_exposure", "max_pick_price", "min_pick_price"]:
                if key in gates_config:
                    self.hard_gates[key] = gates_config[key]
        
        # Also check regime-specific configs
        if "regime" in config:
            current_regime = config.get("current_regime", "normal")
            if current_regime in config["regime"]:
                regime_config = config["regime"][current_regime]
                for key in ["max_model_prob", "min_model_prob", "max_total_exposure",
                           "max_sport_exposure", "max_pick_price", "min_pick_price"]:
                    if key in regime_config:
                        self.hard_gates[key] = regime_config[key]
        
        print(f"[GateCouncil] Hard gates updated: {self.hard_gates}")
    
    async def _on_evaluate_candidates(self, event: Event) -> None:
        """Evaluate multiple candidates through the council."""
        candidates = event.data.get("candidates", [])
        context = event.data.get("context", {})
        
        decisions = []
        for candidate in candidates:
            decision = await self._evaluate_candidate(candidate, context)
            decisions.append(decision)
        
        # Filter passed candidates
        passed = [d for d in decisions if d.final_decision]
        rejected = [d for d in decisions if not d.final_decision]
        
        # Publish results
        await self.event_bus.publish("gates.results", {
            "run_id": event.data.get("run_id"),
            "passed": [self._decision_to_dict(d) for d in passed],
            "rejected": [self._decision_to_dict(d) for d in rejected],
            "summary": {
                "total": len(candidates),
                "passed": len(passed),
                "rejected": len(rejected),
                "vote_breakdown": self._vote_summary(decisions)
            }
        })
    
    async def _on_evaluate_single(self, event: Event) -> None:
        """Evaluate a single candidate (for live/parlay legs)."""
        candidate = event.data.get("candidate", {})
        context = event.data.get("context", {})
        
        decision = await self._evaluate_candidate(candidate, context)
        
        await self.event_bus.publish("gates.single_result", {
            "candidate_id": event.data.get("candidate_id"),
            "decision": self._decision_to_dict(decision)
        })
    
    async def _evaluate_candidate(self, candidate: Dict[str, Any], context: Dict[str, Any]) -> GateDecision:
        """Run full Debate → Select → Gate process for one candidate."""
        candidate_id = candidate.get("event_id", "") + "_" + candidate.get("market", "") + "_" + candidate.get("side", "")
        
        # DEBATE: All specialists vote
        votes = []
        for name, specialist in self.specialists.items():
            try:
                vote = await specialist.vote(candidate, context)
                votes.append(vote)
            except Exception as e:
                # Specialist failure = abstain
                votes.append(SpecialistVote(
                    agent_name=name,
                    vote=Vote.ABSTAIN,
                    confidence=0.0,
                    reason=f"Specialist error: {e}"
                ))
        
        # Count votes
        yes_count = sum(1 for v in votes if v.vote == Vote.YES)
        no_count = sum(1 for v in votes if v.vote == Vote.NO)
        abstain_count = sum(1 for v in votes if v.vote == Vote.ABSTAIN)
        
        # SELECTION: Simple majority
        passed_selection = yes_count >= self.selection_threshold
        
        # GATING: Hard gates (cannot be overridden)
        hard_gate_blocks = []
        
        # Model probability hard gates
        mp = candidate.get("model_prob", 0)
        if mp > self.hard_gates["max_model_prob"]:
            hard_gate_blocks.append(f"model_prob {mp:.3f} > {self.hard_gates['max_model_prob']}")
        if mp < self.hard_gates["min_model_prob"]:
            hard_gate_blocks.append(f"model_prob {mp:.3f} < {self.hard_gates['min_model_prob']}")
        
        # Price hard gates
        price = candidate.get("entry_price", 0)
        if price < self.hard_gates["max_pick_price"]:  # More negative = bigger favorite
            hard_gate_blocks.append(f"price {price} < {self.hard_gates['max_pick_price']} (too heavy favorite)")
        if price > self.hard_gates["min_pick_price"]:  # Positive = underdog
            hard_gate_blocks.append(f"price {price} > {self.hard_gates['min_pick_price']} (too big underdog)")
        
        # Exposure hard gates
        portfolio = context.get("portfolio", {})
        total_exp = portfolio.get("total_exposure", 0)
        sport_exp = portfolio.get("sport_exposure", {}).get(candidate.get("sport", ""), 0)
        stake = candidate.get("stake", 0)
        
        if total_exp + stake > self.hard_gates["max_total_exposure"]:
            hard_gate_blocks.append(f"total exposure would exceed {self.hard_gates['max_total_exposure']}")
        if sport_exp + stake > self.hard_gates["max_sport_exposure"]:
            hard_gate_blocks.append(f"{candidate.get('sport')} exposure would exceed {self.hard_gates['max_sport_exposure']}")
        
        # Final decision
        final_decision = passed_selection and len(hard_gate_blocks) == 0
        
        # Composite adjustments from all specialists
        composite_adjustments = {}
        for vote in votes:
            for key, value in vote.suggested_adjustments.items():
                if key in composite_adjustments:
                    composite_adjustments[key] = max(composite_adjustments[key], value)
                else:
                    composite_adjustments[key] = value
        
        return GateDecision(
            candidate_id=candidate_id,
            candidate=candidate,
            votes=votes,
            yes_count=yes_count,
            no_count=no_count,
            abstain_count=abstain_count,
            passed_selection=passed_selection,
            final_decision=final_decision,
            hard_gate_blocks=hard_gate_blocks,
            composite_adjustments=composite_adjustments,
            timestamp=time.time()
        )
    
    def _decision_to_dict(self, decision: GateDecision) -> Dict[str, Any]:
        return {
            "candidate_id": decision.candidate_id,
            "candidate": decision.candidate,
            "yes_votes": decision.yes_count,
            "no_votes": decision.no_count,
            "abstain_votes": decision.abstain_count,
            "passed_selection": decision.passed_selection,
            "final_decision": decision.final_decision,
            "hard_gate_blocks": decision.hard_gate_blocks,
            "composite_adjustments": decision.composite_adjustments,
            "votes": [
                {
                    "agent": v.agent_name,
                    "vote": v.vote.value,
                    "confidence": v.confidence,
                    "reason": v.reason,
                    "adjustments": v.suggested_adjustments
                }
                for v in decision.votes
            ]
        }
    
    def _vote_summary(self, decisions: List[GateDecision]) -> Dict[str, Any]:
        total_votes = defaultdict(int)
        for d in decisions:
            for v in d.votes:
                total_votes[f"{v.agent_name}:{v.vote.value}"] += 1
        return dict(total_votes)


# ============================================================
# Factory Function
# ============================================================

def create_gate_council(config: AgentConfig, event_bus: EventBus) -> GateCouncil:
    """Factory function for GateCouncil."""
    return GateCouncil(config, event_bus)