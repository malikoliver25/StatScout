"""
Meta-Learning Agent - Learns which agents to trust per regime

Highest ROI remaining win per survey. Tracks each agent's accuracy per regime
and dynamically weights agent outputs. Adapts when regime shifts.

Features:
- Per-regime agent accuracy tracking
- Dynamic trust weight computation
- Thompson sampling for exploration/exploitation
- Integration with GateCouncil (weights specialist votes)
- Integration with LayeredMemory (stores trust history)
- Regime-aware adaptation
"""

import asyncio
import time
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
import random
import math

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class AgentPerformance:
    """Tracks an agent's performance in a specific regime."""
    agent_name: str
    regime: str
    total_decisions: int = 0
    correct_decisions: int = 0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    sharpe: float = 0.0
    last_updated: float = field(default_factory=time.time)
    confidence: float = 0.0  # Based on sample size


@dataclass
class TrustWeight:
    """Computed trust weight for an agent in a regime."""
    agent_name: str
    regime: str
    weight: float  # 0.0 - 1.0
    confidence: float  # Based on sample size
    exploration_bonus: float = 0.0
    last_updated: float = field(default_factory=time.time)


@dataclass
class AgentDecision:
    """Records an agent's decision for later accuracy evaluation."""
    decision_id: str
    agent_name: str
    regime: str
    decision_type: str  # "gate_vote", "kelly_stake", "portfolio_weight", "execution_action"
    vote: str  # "yes", "no", "abstain", "buy", "sell", "hold"
    confidence: float
    context: Dict[str, Any]
    outcome: Optional[Dict[str, Any]] = None  # Filled when result known
    timestamp: float = field(default_factory=time.time)


# ============================================================
# Meta-Learning Agent
# ============================================================

class MetaLearningAgent(BaseAgent):
    """
    Learns which agents to trust per regime using multi-armed bandit approach.
    
    For each regime, maintains per-agent performance metrics and computes
    dynamic trust weights using Thompson sampling (Bayesian bandit).
    
    Trust weights influence:
    - GateCouncil specialist vote weights
    - KellySizingAgent stake multipliers
    - PortfolioConstructionAgent asset allocation
    - ExecutionAgent routing preferences
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.params.get("db_path", "statscout_meta.db")
        self._init_db()
        
        # In-memory state
        self.performance: Dict[str, Dict[str, AgentPerformance]] = defaultdict(dict)  # regime -> agent -> perf
        self.trust_weights: Dict[str, Dict[str, TrustWeight]] = defaultdict(dict)  # regime -> agent -> weight
        self.pending_decisions: Dict[str, AgentDecision] = {}  # decision_id -> AgentDecision
        
        # Bandit parameters
        self.exploration_rate = config.params.get("exploration_rate", 0.1)
        self.min_confidence_threshold = config.params.get("min_confidence_threshold", 0.3)
        self.exploration_bonus = config.params.get("exploration_bonus", 0.05)
        
        # Agent list (will be discovered from events)
        self.known_agents = set()
        
        # Subscriptions
        self.event_bus.subscribe("meta.record_decision", self._on_record_decision)
        self.event_bus.subscribe("meta.record_outcome", self._on_record_outcome)
        self.event_bus.subscribe("meta.get_weights", self._on_get_weights)
        self.event_bus.subscribe("meta.get_performance", self._on_get_performance)
        self.event_bus.subscribe("meta.get_agent_rankings", self._on_get_agent_rankings)
        
        # Regime changes trigger weight recomputation
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("config.changed", self._on_config_changed)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_name TEXT,
                    regime TEXT,
                    total_decisions INTEGER,
                    correct_decisions INTEGER,
                    total_pnl REAL,
                    win_rate REAL,
                    sharpe REAL,
                    confidence REAL,
                    last_updated REAL,
                    UNIQUE(agent_name, regime)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_decisions (
                    decision_id TEXT PRIMARY KEY,
                    agent_name TEXT,
                    regime TEXT,
                    decision_type TEXT,
                    vote TEXT,
                    confidence REAL,
                    context TEXT,  -- JSON
                    outcome TEXT,  -- JSON
                    timestamp REAL,
                    outcome_timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trust_weights (
                    agent_name TEXT,
                    regime TEXT,
                    weight REAL,
                    confidence REAL,
                    exploration_bonus REAL,
                    last_updated REAL,
                    PRIMARY KEY (agent_name, regime)
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_decisions_agent ON agent_decisions(agent_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_decisions_regime ON agent_decisions(regime)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_decisions_timestamp ON agent_decisions(timestamp)")
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load performance and trust weights from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load performance
            cursor = conn.execute("SELECT * FROM agent_performance")
            for row in cursor:
                regime = row["regime"]
                agent = row["agent_name"]
                self.performance[regime][agent] = AgentPerformance(
                    agent_name=agent,
                    regime=regime,
                    total_decisions=row["total_decisions"],
                    correct_decisions=row["correct_decisions"],
                    total_pnl=row["total_pnl"],
                    win_rate=row["win_rate"],
                    sharpe=row["sharpe"],
                    last_updated=row["last_updated"],
                    confidence=row["confidence"]
                )
                self.known_agents.add(agent)
            
            # Load trust weights
            cursor = conn.execute("SELECT * FROM trust_weights")
            for row in cursor:
                regime = row["regime"]
                agent = row["agent_name"]
                self.trust_weights[regime][agent] = TrustWeight(
                    agent_name=agent,
                    regime=regime,
                    weight=row["weight"],
                    confidence=row["confidence"],
                    exploration_bonus=row["exploration_bonus"],
                    last_updated=row["last_updated"]
                )
        
        # Initialize weights for known agents if missing
        for regime in self.performance:
            await self._recompute_weights(regime)
        
        print(f"[MetaLearning] Loaded {len(self.known_agents)} agents across {len(self.performance)} regimes")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_record_decision(self, event: Event) -> None:
        """Record an agent's decision for later evaluation."""
        decision = AgentDecision(**event.data)
        
        self.pending_decisions[decision.decision_id] = decision
        self.known_agents.add(decision.agent_name)
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO agent_decisions
                (decision_id, agent_name, regime, decision_type, vote, confidence, context, outcome, timestamp, outcome_timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                decision.decision_id, decision.agent_name, decision.regime,
                decision.decision_type, decision.vote, decision.confidence,
                json.dumps(decision.context), json.dumps(decision.outcome) if decision.outcome else None,
                decision.timestamp, decision.outcome.get("timestamp") if decision.outcome else None
            ))
            conn.commit()
    
    async def _on_record_outcome(self, event: Event) -> None:
        """Record the outcome of a decision and update performance."""
        decision_id = event.data.get("decision_id")
        outcome = event.data.get("outcome", {})  # {"correct": bool, "pnl": float, "sharpe": float}
        
        if decision_id not in self.pending_decisions:
            # Try loading from DB
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("SELECT * FROM agent_decisions WHERE decision_id = ?", (decision_id,))
                row = cursor.fetchone()
                if row:
                    decision = AgentDecision(
                        decision_id=row["decision_id"],
                        agent_name=row["agent_name"],
                        regime=row["regime"],
                        decision_type=row["decision_type"],
                        vote=row["vote"],
                        confidence=row["confidence"],
                        context=json.loads(row["context"]),
                        outcome=json.loads(row["outcome"]) if row["outcome"] else None,
                        timestamp=row["timestamp"]
                    )
                else:
                    print(f"[MetaLearning] Decision {decision_id} not found")
                    return
        else:
            decision = self.pending_decisions[decision_id]
        
        decision.outcome = outcome
        
        # Update performance
        await self._update_performance(decision)
        
        # Update DB
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE agent_decisions SET outcome = ?, outcome_timestamp = ? WHERE decision_id = ?
            """, (json.dumps(outcome), time.time(), decision_id))
            conn.commit()
        
        # Remove from pending
        if decision_id in self.pending_decisions:
            del self.pending_decisions[decision_id]
        
        # Recompute weights for this regime
        await self._recompute_weights(decision.regime)
    
    async def _on_get_weights(self, event: Event) -> None:
        """Return current trust weights for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        weights = {}
        if regime in self.trust_weights:
            for agent, weight in self.trust_weights[regime].items():
                weights[agent] = {
                    "weight": weight.weight,
                    "confidence": weight.confidence,
                    "exploration_bonus": weight.exploration_bonus
                }
        
        await self.event_bus.publish("meta.weights_result", {
            "request_id": request_id,
            "regime": regime,
            "weights": weights
        })
    
    async def _on_get_performance(self, event: Event) -> None:
        """Return performance metrics for all agents in a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        performance = {}
        if regime in self.performance:
            for agent, perf in self.performance[regime].items():
                performance[agent] = {
                    "total_decisions": perf.total_decisions,
                    "correct_decisions": perf.correct_decisions,
                    "win_rate": perf.win_rate,
                    "total_pnl": perf.total_pnl,
                    "sharpe": perf.sharpe,
                    "confidence": perf.confidence
                }
        
        await self.event_bus.publish("meta.performance_result", {
            "request_id": request_id,
            "regime": regime,
            "performance": performance
        })
    
    async def _on_get_agent_rankings(self, event: Event) -> None:
        """Return agents ranked by trust weight for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        rankings = []
        if regime in self.trust_weights:
            sorted_agents = sorted(
                self.trust_weights[regime].items(),
                key=lambda x: x[1].weight,
                reverse=True
            )
            for agent, weight in sorted_agents:
                rankings.append({
                    "agent": agent,
                    "weight": weight.weight,
                    "confidence": weight.confidence,
                    "exploration_bonus": weight.exploration_bonus
                })
        
        await self.event_bus.publish("meta.rankings_result", {
            "request_id": request_id,
            "regime": regime,
            "rankings": rankings
        })
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime changed - ensure weights exist for new regime."""
        regime = event.data.get("regime", "normal")
        if regime not in self.trust_weights:
            await self._recompute_weights(regime)
    
    async def _on_config_changed(self, event: Event) -> None:
        """Config changed - may affect exploration parameters."""
        pass  # Could reload exploration parameters
    
    # ============================================================
    # Core Methods
    # ============================================================
    
    async def _update_performance(self, decision: AgentDecision) -> None:
        """Update agent performance based on decision outcome."""
        agent = decision.agent_name
        regime = decision.regime
        
        if regime not in self.performance:
            self.performance[regime] = {}
        if agent not in self.performance[regime]:
            self.performance[regime][agent] = AgentPerformance(
                agent_name=agent, regime=regime
            )
        
        perf = self.performance[regime][agent]
        perf.total_decisions += 1
        
        if decision.outcome and decision.outcome.get("correct", False):
            perf.correct_decisions += 1
        
        perf.win_rate = perf.correct_decisions / perf.total_decisions
        
        if decision.outcome and "pnl" in decision.outcome:
            perf.total_pnl += decision.outcome["pnl"]
        
        if decision.outcome and "sharpe" in decision.outcome:
            # Running average of Sharpe
            n = perf.total_decisions
            perf.sharpe = (perf.sharpe * (n - 1) + decision.outcome["sharpe"]) / n
        
        # Confidence based on sample size (Wilson score interval approximation)
        perf.confidence = min(perf.total_decisions / 100.0, 1.0)
        perf.last_updated = time.time()
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO agent_performance
                (agent_name, regime, total_decisions, correct_decisions, total_pnl,
                 win_rate, sharpe, confidence, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                agent, regime, perf.total_decisions, perf.correct_decisions,
                perf.total_pnl, perf.win_rate, perf.sharpe, perf.confidence,
                perf.last_updated
            ))
            conn.commit()
    
    async def _recompute_weights(self, regime: str) -> None:
        """Recompute trust weights for a regime using Thompson sampling."""
        if regime not in self.performance:
            return
        
        agents = list(self.performance[regime].keys())
        
        for agent in agents:
            perf = self.performance[regime][agent]
            
            # Thompson sampling: Beta(1 + correct, 1 + total - correct)
            alpha = 1 + perf.correct_decisions
            beta = 1 + (perf.total_decisions - perf.correct_decisions)
            
            # Sample from Beta distribution
            sample = random.betavariate(alpha, beta)
            
            # Exploration bonus for under-explored agents
            exploration_bonus = 0.0
            if perf.total_decisions < 20:
                exploration_bonus = self.exploration_bonus * (1.0 - perf.total_decisions / 20.0)
            
            # Weight = sample + exploration bonus, bounded
            weight = min(max(sample + exploration_bonus, 0.05), 1.0)
            confidence = perf.confidence
            
            self.trust_weights[regime][agent] = TrustWeight(
                agent_name=agent,
                regime=regime,
                weight=weight,
                confidence=confidence,
                exploration_bonus=exploration_bonus,
                last_updated=time.time()
            )
            
            # Persist
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO trust_weights
                    (agent_name, regime, weight, confidence, exploration_bonus, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (agent, regime, weight, confidence, exploration_bonus, time.time()))
                conn.commit()
        
        # Normalize weights to sum to 1.0 (for proportional allocation)
        total_weight = sum(w.weight for w in self.trust_weights[regime].values())
        if total_weight > 0:
            for agent in self.trust_weights[regime]:
                self.trust_weights[regime][agent].weight /= total_weight
        
        print(f"[MetaLearning] Recomputed weights for {regime}: {len(agents)} agents")
    
    def get_weight(self, agent: str, regime: str = "normal") -> float:
        """Get trust weight for an agent in a regime."""
        if regime in self.trust_weights and agent in self.trust_weights[regime]:
            return self.trust_weights[regime][agent].weight
        return 1.0  # Default equal weight
    
    def get_rankings(self, regime: str = "normal") -> List[Tuple[str, float]]:
        """Get agents ranked by trust weight."""
        if regime not in self.trust_weights:
            return []
        return sorted(
            [(a, w.weight) for a, w in self.trust_weights[regime].items()],
            key=lambda x: x[1],
            reverse=True
        )


# ============================================================
# Factory Function
# ============================================================

def create_meta_learning_agent(config: AgentConfig, event_bus: EventBus) -> MetaLearningAgent:
    """Factory function for MetaLearningAgent."""
    return MetaLearningAgent(config, event_bus)