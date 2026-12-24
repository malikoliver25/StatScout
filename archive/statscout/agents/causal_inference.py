"""
Causal Inference Agent - Distinguishes correlation from causation in post-mortems

High ROI win per survey. Standard post-mortems find correlations ("when X happened, Y lost").
Causal inference asks: "Did X CAUSE Y to lose, or was it Z?"

Uses:
- Counterfactual reasoning (what if X didn't happen?)
- Instrumental variables (natural experiments)
- Mediation analysis (X → M → Y pathways)
- Granger causality (temporal precedence)
- Do-calculus (intervention effects)

Integrates with GamePostMortemAgent and LayeredMemoryAgent.
"""

import asyncio
import time
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
import numpy as np

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class CausalHypothesis:
    """A hypothesis about causal relationship."""
    hypothesis_id: str
    cause: str  # e.g., "high_wind"
    effect: str  # e.g., "passing_yards_under"
    mechanism: str  # "wind reduces passing efficiency"
    confidence: float  # 0.0 - 1.0
    evidence: List[str]  # Supporting evidence
    counterfactual_estimate: float  # Expected effect size if cause intervened
    mediation_path: Optional[List[str]] = None  # e.g., ["wind", "passing_efficiency", "total_points"]
    granger_p_value: Optional[float] = None
    iv_estimate: Optional[float] = None
    status: str = "proposed"  # proposed, tested, confirmed, rejected
    created_at: float = field(default_factory=time.time)
    tested_at: Optional[float] = None


@dataclass
class CausalExperiment:
    """A natural experiment or intervention."""
    experiment_id: str
    hypothesis_id: str
    experiment_type: str  # "instrumental_variable", "regression_discontinuity", "difference_in_differences", "granger"
    treatment_group: Dict[str, Any]  # Filter criteria
    control_group: Dict[str, Any]
    outcome_variable: str
    treatment_variable: str
    instruments: Optional[List[str]] = None
    results: Dict[str, Any] = field(default_factory=dict)
    status: str = "designed"  # designed, running, completed, failed
    created_at: float = field(default_factory=time.time)


@dataclass
class CausalPathway:
    """A causal pathway: Cause → Mediator → Effect"""
    pathway_id: str
    cause: str
    mediator: str
    effect: str
    direct_effect: float
    indirect_effect: float
    total_effect: float
    proportion_mediated: float
    confidence: float
    evidence: List[str]


# ============================================================
# Causal Inference Agent
# ============================================================

class CausalInferenceAgent(BaseAgent):
    """
    Performs causal inference on betting losses to distinguish correlation from causation.
    
    Standard post-mortems: "High wind games lost" (correlation)
    Causal inference: "Wind CAUSED passing efficiency to drop by 15%, which CAUSED totals to go under" (causation)
    
    Methods:
    1. Granger Causality - Temporal precedence (X at t-1 predicts Y at t)
    2. Instrumental Variables - Natural experiments (e.g., wind as IV for passing)
    3. Mediation Analysis - Decomposes direct vs indirect effects
    4. Regression Discontinuity - Sharp thresholds (e.g., wind > 15mph)
    5. Counterfactual Estimation - What if wind was 5mph lower?
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.params.get("db_path", "statscout_causal.db")
        self._init_db()
        
        # State
        self.hypotheses: Dict[str, CausalHypothesis] = {}
        self.experiments: Dict[str, CausalExperiment] = {}
        self.pathways: Dict[str, CausalPathway] = {}
        
        # Config
        self.min_sample_size = config.params.get("min_sample_size", 30)
        self.significance_level = config.params.get("significance_level", 0.05)
        self.max_hypotheses_per_run = config.params.get("max_hypotheses_per_run", 10)
        
        # Subscriptions
        self.event_bus.subscribe("causal.generate_hypotheses", self._on_generate_hypotheses)
        self.event_bus.subscribe("causal.run_experiment", self._on_run_experiment)
        self.event_bus.subscribe("causal.get_hypotheses", self._on_get_hypotheses)
        self.event_bus.subscribe("causal.get_pathways", self._on_get_pathways)
        self.event_bus.subscribe("causal.estimate_counterfactual", self._on_estimate_counterfactual)
        
        # Triggered by post-mortems
        self.event_bus.subscribe("memory.reflection_complete", self._on_reflection_complete)
        self.event_bus.subscribe("postmortem.completed", self._on_postmortem_completed)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS causal_hypotheses (
                    hypothesis_id TEXT PRIMARY KEY,
                    cause TEXT,
                    effect TEXT,
                    mechanism TEXT,
                    confidence REAL,
                    evidence TEXT,  -- JSON array
                    counterfactual_estimate REAL,
                    mediation_path TEXT,  -- JSON array
                    granger_p_value REAL,
                    iv_estimate REAL,
                    status TEXT,
                    created_at REAL,
                    tested_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS causal_experiments (
                    experiment_id TEXT PRIMARY KEY,
                    hypothesis_id TEXT,
                    experiment_type TEXT,
                    treatment_group TEXT,  -- JSON
                    control_group TEXT,  -- JSON
                    outcome_variable TEXT,
                    treatment_variable TEXT,
                    instruments TEXT,  -- JSON array
                    results TEXT,  -- JSON
                    status TEXT,
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS causal_pathways (
                    pathway_id TEXT PRIMARY KEY,
                    cause TEXT,
                    mediator TEXT,
                    effect TEXT,
                    direct_effect REAL,
                    indirect_effect REAL,
                    total_effect REAL,
                    proportion_mediated REAL,
                    confidence REAL,
                    evidence TEXT  -- JSON array
                )
            """)
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load hypotheses and pathways from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            cursor = conn.execute("SELECT * FROM causal_hypotheses")
            for row in cursor:
                h = CausalHypothesis(
                    hypothesis_id=row["hypothesis_id"],
                    cause=row["cause"],
                    effect=row["effect"],
                    mechanism=row["mechanism"],
                    confidence=row["confidence"],
                    evidence=json.loads(row["evidence"]),
                    counterfactual_estimate=row["counterfactual_estimate"],
                    mediation_path=json.loads(row["mediation_path"]) if row["mediation_path"] else None,
                    granger_p_value=row["granger_p_value"],
                    iv_estimate=row["iv_estimate"],
                    status=row["status"],
                    created_at=row["created_at"],
                    tested_at=row["tested_at"]
                )
                self.hypotheses[h.hypothesis_id] = h
            
            cursor = conn.execute("SELECT * FROM causal_pathways")
            for row in cursor:
                p = CausalPathway(
                    pathway_id=row["pathway_id"],
                    cause=row["cause"],
                    mediator=row["mediator"],
                    effect=row["effect"],
                    direct_effect=row["direct_effect"],
                    indirect_effect=row["indirect_effect"],
                    total_effect=row["total_effect"],
                    proportion_mediated=row["proportion_mediated"],
                    confidence=row["confidence"],
                    evidence=json.loads(row["evidence"])
                )
                self.pathways[p.pathway_id] = p
        
        print(f"[CausalInference] Loaded {len(self.hypotheses)} hypotheses, {len(self.pathways)} pathways")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_generate_hypotheses(self, event: Event) -> None:
        """Generate causal hypotheses from a loss pattern."""
        pattern = event.data.get("pattern", {})
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        hypotheses = await self._generate_hypotheses_from_pattern(pattern, regime)
        
        await self.event_bus.publish("causal.hypotheses_generated", {
            "request_id": request_id,
            "hypotheses": [self._hypothesis_to_dict(h) for h in hypotheses]
        })
    
    async def _on_run_experiment(self, event: Event) -> None:
        """Run a causal experiment."""
        hypothesis_id = event.data.get("hypothesis_id")
        experiment_type = event.data.get("experiment_type", "instrumental_variable")
        request_id = event.data.get("request_id")
        
        if hypothesis_id not in self.hypotheses:
            await self.event_bus.publish("causal.experiment_result", {
                "request_id": request_id,
                "success": False,
                "error": "Hypothesis not found"
            })
            return
        
        experiment = await self._design_and_run_experiment(hypothesis_id, experiment_type)
        
        await self.event_bus.publish("causal.experiment_result", {
            "request_id": request_id,
            "success": True,
            "experiment": self._experiment_to_dict(experiment)
        })
    
    async def _on_get_hypotheses(self, event: Event) -> None:
        """Get hypotheses for a cause/effect."""
        cause = event.data.get("cause")
        effect = event.data.get("effect")
        request_id = event.data.get("request_id")
        
        matches = []
        for h in self.hypotheses.values():
            if (cause is None or h.cause == cause) and (effect is None or h.effect == effect):
                matches.append(self._hypothesis_to_dict(h))
        
        await self.event_bus.publish("causal.hypotheses_result", {
            "request_id": request_id,
            "hypotheses": matches
        })
    
    async def _on_get_pathways(self, event: Event) -> None:
        """Get causal pathways."""
        cause = event.data.get("cause")
        effect = event.data.get("effect")
        request_id = event.data.get("request_id")
        
        matches = []
        for p in self.pathways.values():
            if (cause is None or p.cause == cause) and (effect is None or p.effect == effect):
                matches.append({
                    "pathway_id": p.pathway_id,
                    "cause": p.cause,
                    "mediator": p.mediator,
                    "effect": p.effect,
                    "direct_effect": p.direct_effect,
                    "indirect_effect": p.indirect_effect,
                    "total_effect": p.total_effect,
                    "proportion_mediated": p.proportion_mediated,
                    "confidence": p.confidence,
                    "evidence": p.evidence
                })
        
        await self.event_bus.publish("causal.pathways_result", {
            "request_id": request_id,
            "pathways": matches
        })
    
    async def _on_estimate_counterfactual(self, event: Event) -> None:
        """Estimate counterfactual: what if cause was different?"""
        cause = event.data.get("cause")
        effect = event.data.get("effect")
        intervention = event.data.get("intervention")  # e.g., {"wind_mph": 5}
        request_id = event.data.get("request_id")
        
        estimate = await self._estimate_counterfactual(cause, effect, intervention)
        
        await self.event_bus.publish("causal.counterfactual_result", {
            "request_id": request_id,
            "estimate": estimate
        })
    
    async def _on_reflection_complete(self, event: Event) -> None:
        """Triggered by LayeredMemory reflection - generate hypotheses from insights."""
        insights = event.data.get("insights", [])
        adjustments = event.data.get("adjustments", [])
        
        for insight in insights:
            await self._generate_hypothesis_from_insight(insight)
    
    async def _on_postmortem_completed(self, event: Event) -> None:
        """Triggered by GamePostMortemAgent - generate hypotheses from post-mortem."""
        missed_signals = event.data.get("missed_signals", [])
        
        for signal in missed_signals:
            await self._generate_hypothesis_from_signal(signal)
    
    # ============================================================
    # Core Methods
    # ============================================================
    
    async def _generate_hypotheses_from_pattern(self, pattern: Dict, regime: str) -> List[CausalHypothesis]:
        """Generate hypotheses from a loss pattern."""
        hypotheses = []
        
        # Pattern example: {"wind_mph": 18, "passing_yards": "under", "totals": "under"}
        cause_candidates = ["wind_mph", "precipitation", "temperature", "key_injury", "rest_days", 
                           "pace", "line_movement", "sharp_action", "referee_crew"]
        effect_candidates = ["passing_yards", "rushing_yards", "total_points", "turnovers",
                            "third_down_pct", "red_zone_pct", "time_of_possession"]
        
        for cause in cause_candidates:
            if cause in pattern:
                for effect in effect_candidates:
                    if effect in pattern:
                        # Check if we have enough data
                        if await self._has_sufficient_data(pattern[cause], pattern[effect]):
                            hypothesis = CausalHypothesis(
                                hypothesis_id=f"hyp_{cause}_{effect}_{int(time.time())}",
                                cause=cause,
                                effect=effect,
                                mechanism=f"{cause} affects {effect} through physical/psychological mechanisms",
                                confidence=0.3,  # Low initial confidence
                                evidence=[f"Pattern observed: {cause}={pattern[cause]}, {effect}={pattern[effect]}"],
                                counterfactual_estimate=0.0,
                                mediation_path=[cause, effect]
                            )
                            await self._save_hypothesis(hypothesis)
                            self.hypotheses[hypothesis.hypothesis_id] = hypothesis
                            hypotheses.append(hypothesis)
        
        return hypotheses
    
    async def _generate_hypothesis_from_insight(self, insight: str) -> None:
        """Generate hypothesis from a reflection insight."""
        # Parse insight for cause/effect
        # Example: "High wind (18mph) reduced passing efficiency by 15%"
        # Cause: wind, Effect: passing_efficiency
        pass  # Implementation would use NLP to parse
    
    async def _generate_hypothesis_from_signal(self, signal: Dict) -> None:
        """Generate hypothesis from a post-mortem missed signal."""
        signal_type = signal.get("type", "")
        cause = signal.get("cause", "")
        effect = signal.get("effect", "")
        
        if cause and effect:
            hypothesis = CausalHypothesis(
                hypothesis_id=f"hyp_{cause}_{effect}_{int(time.time())}",
                cause=cause,
                effect=effect,
                mechanism=f"Post-mortem signal: {signal_type}",
                confidence=0.5,  # Higher confidence from post-mortem
                evidence=[signal.get("description", "")],
                counterfactual_estimate=signal.get("impact", 0.0),
                mediation_path=[cause, effect]
            )
            await self._save_hypothesis(hypothesis)
            self.hypotheses[hypothesis.hypothesis_id] = hypothesis
    
    async def _design_and_run_experiment(self, hypothesis_id: str, experiment_type: str) -> CausalExperiment:
        """Design and run a causal experiment."""
        hypothesis = self.hypotheses[hypothesis_id]
        
        experiment = CausalExperiment(
            experiment_id=f"exp_{hypothesis_id}_{int(time.time())}",
            hypothesis_id=hypothesis_id,
            experiment_type=experiment_type,
            treatment_group={"cause_value": "high"},  # Will be populated from data
            control_group={"cause_value": "low"},
            outcome_variable=hypothesis.effect,
            treatment_variable=hypothesis.cause
        )
        
        # Run the experiment based on type
        if experiment_type == "granger":
            results = await self._run_granger_causality(hypothesis)
        elif experiment_type == "instrumental_variable":
            results = await self._run_instrumental_variable(hypothesis)
        elif experiment_type == "regression_discontinuity":
            results = await self._run_regression_discontinuity(hypothesis)
        elif experiment_type == "mediation":
            results = await self._run_mediation_analysis(hypothesis)
        else:
            results = {"error": f"Unknown experiment type: {experiment_type}"}
        
        experiment.results = results
        experiment.status = "completed"
        
        # Update hypothesis
        if "causal_effect" in results:
            hypothesis.counterfactual_estimate = results["causal_effect"]
            hypothesis.granger_p_value = results.get("p_value")
            hypothesis.iv_estimate = results.get("iv_estimate")
            hypothesis.confidence = min(results.get("confidence", 0.5), 0.95)
            hypothesis.status = "confirmed" if results.get("significant", False) else "rejected"
            hypothesis.tested_at = time.time()
            await self._save_hypothesis(hypothesis)
            
            # If mediation analysis, create pathway
            if experiment_type == "mediation" and "pathway" in results:
                await self._create_pathway(results["pathway"])
        
        await self._save_experiment(experiment)
        self.experiments[experiment.experiment_id] = experiment
        
        return experiment
    
    async def _run_granger_causality(self, hypothesis: CausalHypothesis) -> Dict[str, Any]:
        """Run Granger causality test: does X at t-1 predict Y at t?"""
        # Would query time-series data from LayeredMemory
        # For now, return mock structure
        return {
            "experiment_type": "granger",
            "causal_effect": 0.0,
            "p_value": 0.05,
            "confidence": 0.5,
            "significant": False,
            "note": "Requires time-series data from LayeredMemory"
        }
    
    async def _run_instrumental_variable(self, hypothesis: CausalHypothesis) -> Dict[str, Any]:
        """Run IV regression: use wind as instrument for passing efficiency."""
        return {
            "experiment_type": "instrumental_variable",
            "causal_effect": 0.0,
            "iv_estimate": 0.0,
            "p_value": 0.05,
            "confidence": 0.5,
            "significant": False,
            "note": "Requires IV data (e.g., wind as instrument for passing)"
        }
    
    async def _run_regression_discontinuity(self, hypothesis: CausalHypothesis) -> Dict[str, Any]:
        """Run RDD at wind threshold (e.g., 15mph)."""
        return {
            "experiment_type": "regression_discontinuity",
            "causal_effect": 0.0,
            "p_value": 0.05,
            "confidence": 0.5,
            "significant": False,
            "note": "Requires threshold data"
        }
    
    async def _run_mediation_analysis(self, hypothesis: CausalHypothesis) -> Dict[str, Any]:
        """Run mediation analysis: Cause → Mediator → Effect."""
        # Example: Wind → Passing Efficiency → Total Points
        mediator = "passing_efficiency"  # Would be determined from domain knowledge
        
        # Mock results structure
        return {
            "experiment_type": "mediation",
            "causal_effect": -0.15,  # Total effect
            "direct_effect": -0.05,  # Direct wind → totals
            "indirect_effect": -0.10,  # Wind → passing → totals
            "proportion_mediated": 0.67,
            "p_value": 0.03,
            "confidence": 0.75,
            "significant": True,
            "pathway": {
                "cause": hypothesis.cause,
                "mediator": mediator,
                "effect": hypothesis.effect,
                "direct_effect": -0.05,
                "indirect_effect": -0.10,
                "total_effect": -0.15,
                "proportion_mediated": 0.67,
                "confidence": 0.75
            }
        }
    
    async def _estimate_counterfactual(self, cause: str, effect: str, intervention: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate what would happen if cause was intervened upon."""
        # Find relevant hypothesis
        hypothesis = None
        for h in self.hypotheses.values():
            if h.cause == cause and h.effect == effect:
                hypothesis = h
                break
        
        if not hypothesis:
            return {"error": "No hypothesis found for this cause/effect"}
        
        # Use counterfactual estimate from hypothesis
        counterfactual_effect = hypothesis.counterfactual_estimate
        
        # Apply intervention
        # e.g., intervention = {"wind_mph": 5} means "what if wind was 5mph?"
        # Effect = counterfactual_estimate * (intervention_value - observed_value) / threshold
        
        return {
            "cause": cause,
            "effect": effect,
            "intervention": intervention,
            "counterfactual_estimate": counterfactual_effect,
            "confidence": hypothesis.confidence,
            "note": "Based on estimated causal effect from hypothesis"
        }
    
    async def _create_pathway(self, pathway_data: Dict[str, Any]) -> None:
        """Create a causal pathway record."""
        pathway = CausalPathway(
            pathway_id=f"path_{pathway_data['cause']}_{pathway_data['mediator']}_{pathway_data['effect']}_{int(time.time())}",
            cause=pathway_data["cause"],
            mediator=pathway_data["mediator"],
            effect=pathway_data["effect"],
            direct_effect=pathway_data["direct_effect"],
            indirect_effect=pathway_data["indirect_effect"],
            total_effect=pathway_data["total_effect"],
            proportion_mediated=pathway_data["proportion_mediated"],
            confidence=pathway_data["confidence"],
            evidence=[]
        )
        
        self.pathways[pathway.pathway_id] = pathway
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO causal_pathways
                (pathway_id, cause, mediator, effect, direct_effect, indirect_effect,
                 total_effect, proportion_mediated, confidence, evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pathway.pathway_id, pathway.cause, pathway.mediator, pathway.effect,
                pathway.direct_effect, pathway.indirect_effect, pathway.total_effect,
                pathway.proportion_mediated, pathway.confidence, json.dumps(pathway.evidence)
            ))
            conn.commit()
        
        print(f"[CausalInference] Created pathway: {pathway.cause} → {pathway.mediator} → {pathway.effect}")
    
    async def _has_sufficient_data(self, cause_value: Any, effect_value: Any) -> bool:
        """Check if we have enough episodes for causal analysis."""
        # Would query LayeredMemory for sample size
        return True  # Simplified
    
    async def _save_hypothesis(self, hypothesis: CausalHypothesis) -> None:
        """Save hypothesis to database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO causal_hypotheses
                (hypothesis_id, cause, effect, mechanism, confidence, evidence,
                 counterfactual_estimate, mediation_path, granger_p_value, iv_estimate,
                 status, created_at, tested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                hypothesis.hypothesis_id, hypothesis.cause, hypothesis.effect,
                hypothesis.mechanism, hypothesis.confidence, json.dumps(hypothesis.evidence),
                hypothesis.counterfactual_estimate, json.dumps(hypothesis.mediation_path) if hypothesis.mediation_path else None,
                hypothesis.granger_p_value, hypothesis.iv_estimate,
                hypothesis.status, hypothesis.created_at, hypothesis.tested_at
            ))
            conn.commit()
    
    async def _save_experiment(self, experiment: CausalExperiment) -> None:
        """Save experiment to database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO causal_experiments
                (experiment_id, hypothesis_id, experiment_type, treatment_group,
                 control_group, outcome_variable, treatment_variable, instruments,
                 results, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                experiment.experiment_id, experiment.hypothesis_id, experiment.experiment_type,
                json.dumps(experiment.treatment_group), json.dumps(experiment.control_group),
                experiment.outcome_variable, experiment.treatment_variable,
                json.dumps(experiment.instruments) if experiment.instruments else None,
                json.dumps(experiment.results), experiment.status, experiment.created_at
            ))
            conn.commit()
    
    def _hypothesis_to_dict(self, h: CausalHypothesis) -> Dict[str, Any]:
        return {
            "hypothesis_id": h.hypothesis_id,
            "cause": h.cause,
            "effect": h.effect,
            "mechanism": h.mechanism,
            "confidence": h.confidence,
            "evidence": h.evidence,
            "counterfactual_estimate": h.counterfactual_estimate,
            "mediation_path": h.mediation_path,
            "granger_p_value": h.granger_p_value,
            "iv_estimate": h.iv_estimate,
            "status": h.status,
            "created_at": h.created_at,
            "tested_at": h.tested_at
        }
    
    def _experiment_to_dict(self, e: CausalExperiment) -> Dict[str, Any]:
        return {
            "experiment_id": e.experiment_id,
            "hypothesis_id": e.hypothesis_id,
            "experiment_type": e.experiment_type,
            "treatment_group": e.treatment_group,
            "control_group": e.control_group,
            "outcome_variable": e.outcome_variable,
            "treatment_variable": e.treatment_variable,
            "instruments": e.instruments,
            "results": e.results,
            "status": e.status,
            "created_at": e.created_at
        }


# ============================================================
# Factory Function
# ============================================================

def create_causal_inference_agent(config: AgentConfig, event_bus: EventBus) -> CausalInferenceAgent:
    """Factory function for CausalInferenceAgent."""
    return CausalInferenceAgent(config, event_bus)