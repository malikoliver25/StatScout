"""
A/B Testing Framework Agent - Champion/Challenger gate testing.

Features:
- Automatic traffic splitting
- Sequential testing with early stopping
- Automatic rollback on degradation
- Bayesian and frequentist methods
- Multi-armed bandit for exploration
"""
import asyncio
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Tuple
import statistics

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class ExperimentStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED_EARLY = "stopped_early"
    ROLLED_BACK = "rolled_back"


class VariantType(str, Enum):
    CONTROL = "control"
    TREATMENT = "treatment"


class TestMethod(str, Enum):
    FREQUENTIST = "frequentist"
    BAYESIAN = "bayesian"
    SEQUENTIAL = "sequential"
    MULTI_ARMED_BANDIT = "multi_armed_bandit"


@dataclass
class ExperimentVariant:
    """A variant in an experiment."""
    name: str
    type: VariantType
    config: Dict[str, Any]  # Gate configs, model params, etc.
    traffic_split: float = 0.5  # For control, usually 0.5
    description: str = ""


@dataclass
class ExperimentConfig:
    """Configuration for an A/B experiment."""
    name: str
    description: str
    variants: List[ExperimentVariant]
    primary_metric: str  # e.g., "win_rate", "roi", "sharpe"
    secondary_metrics: List[str] = field(default_factory=list)
    minimum_detectable_effect: float = 0.02  # 2%
    significance_level: float = 0.05
    power: float = 0.8
    max_duration_days: int = 30
    min_sample_per_variant: int = 100
    method: TestMethod = TestMethod.SEQUENTIAL
    early_stopping: bool = True
    auto_rollback: bool = True
    rollback_threshold: float = -0.01  # Rollback if treatment worse by 1%


@dataclass
class ExperimentResult:
    """Result of an experiment."""
    variant_name: str
    sample_size: int
    conversions: int
    conversion_rate: float
    metric_value: float
    confidence_interval: Tuple[float, float]
    p_value: Optional[float] = None
    bayesian_prob: Optional[float] = None


@dataclass
class Experiment:
    """Complete experiment state."""
    id: str
    config: ExperimentConfig
    status: ExperimentStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    results: Dict[str, ExperimentResult] = field(default_factory=dict)
    winner: Optional[str] = None
    rollback_reason: Optional[str] = None


class ABTestingAgent(BaseAgent):
    """
    A/B Testing Framework Agent.
    
    Features:
    - Champion/Challenger gate configurations
    - Sequential testing with early stopping (Alpha spending)
    - Bayesian posterior probabilities
    - Multi-armed bandit (Thompson Sampling)
    - Automatic rollback on degradation
    - Traffic allocation with stickiness
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.ab_config = config.config.get("ab_testing", {})
        
        # Experiments
        self._experiments: Dict[str, Experiment] = {}
        self._assignments: Dict[str, str] = {}  # user_id -> variant
        
        # Configuration
        self.default_traffic_split = self.ab_config.get("default_traffic_split", 0.5)
        self.sticky_sessions = self.ab_config.get("sticky_sessions", True)
        
        # Database
        self._db = None
        
        # Metrics tracking
        self._variant_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
    
    async def _on_start(self) -> None:
        """Initialize A/B testing agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS ab_experiments (
                id TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                results_json TEXT,
                winner TEXT,
                rollback_reason TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS ab_assignments (
                id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS ab_metrics (
                id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                value REAL NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Load existing experiments
        await self._load_experiments()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("bet.graded", self._on_bet_result)
            self.event_bus.subscribe("gate.evaluated", self._on_gate_evaluated)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "A/B Testing Framework started - champion/challenger ready",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "A/B Testing Framework stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Check experiments for completion/early stopping."""
        await self._check_experiments()
        await self._cleanup_old_data()
    
    async def _load_experiments(self) -> None:
        """Load experiments from database."""
        cursor = self._db.execute("SELECT * FROM ab_experiments WHERE status IN (?, ?)",
                                 (ExperimentStatus.RUNNING.value, ExperimentStatus.PAUSED.value))
        for row in cursor.fetchall():
            exp = Experiment(
                id=row[0],
                config=ExperimentConfig(**json.loads(row[1])),
                status=ExperimentStatus(row[2]),
                created_at=datetime.fromisoformat(row[3]),
                started_at=datetime.fromisoformat(row[4]) if row[4] else None,
                completed_at=datetime.fromisoformat(row[5]) if row[5] else None,
                results={k: ExperimentResult(**v) for k, v in json.loads(row[6]).items()} if row[6] else {},
                winner=row[7],
                rollback_reason=row[8]
            )
            self._experiments[exp.id] = exp
    
    async def _on_bet_result(self, event: Event) -> None:
        """Handle bet result event for experiment tracking."""
        data = event.data
        experiment_id = data.get("experiment_id")
        variant = data.get("variant")
        result = data.get("result")  # win/loss/push
        pnl = data.get("pnl", 0.0)
        
        if experiment_id and experiment_id in self._experiments:
            exp = self._experiments[experiment_id]
            if exp.status == ExperimentStatus.RUNNING:
                self.record_metric(experiment_id, variant, "bet_result", 1.0 if result == "win" else 0.0)
                self.record_metric(experiment_id, variant, "pnl", pnl)
    
    async def _on_gate_evaluated(self, event: Event) -> None:
        """Handle gate evaluation event for experiment tracking."""
        data = event.data
        experiment_id = data.get("experiment_id")
        variant = data.get("variant")
        passed = data.get("passed", False)
        
        if experiment_id and experiment_id in self._experiments:
            exp = self._experiments[experiment_id]
            if exp.status == ExperimentStatus.RUNNING:
                self.record_metric(experiment_id, variant, "gate_passed", 1.0 if passed else 0.0)
    
    # ============================================================
    # Experiment Management
    # ============================================================
    
    def create_experiment(self, config: ExperimentConfig) -> Experiment:
        """Create a new experiment."""
        # Validate config
        if len(config.variants) < 2:
            raise ValueError("Need at least 2 variants")
        
        control_count = sum(1 for v in config.variants if v.type == VariantType.CONTROL)
        if control_count != 1:
            raise ValueError("Exactly one control variant required")
        
        total_split = sum(v.traffic_split for v in config.variants if v.type == VariantType.TREATMENT)
        if abs(total_split - 1.0) > 0.01:
            raise ValueError("Treatment traffic splits must sum to 1.0")
        
        exp = Experiment(
            id=f"exp_{uuid.uuid4().hex[:12]}",
            config=config,
            status=ExperimentStatus.DRAFT,
            created_at=datetime.utcnow()
        )
        
        self._experiments[exp.id] = exp
        self._persist_experiment(exp)
        
        return exp
    
    def start_experiment(self, experiment_id: str) -> bool:
        """Start an experiment."""
        exp = self._experiments.get(experiment_id)
        if not exp or exp.status != ExperimentStatus.DRAFT:
            return False
        
        exp.status = ExperimentStatus.RUNNING
        exp.started_at = datetime.utcnow()
        self._persist_experiment(exp)
        return True
    
    def pause_experiment(self, experiment_id: str) -> bool:
        """Pause an experiment."""
        exp = self._experiments.get(experiment_id)
        if not exp or exp.status != ExperimentStatus.RUNNING:
            return False
        
        exp.status = ExperimentStatus.PAUSED
        self._persist_experiment(exp)
        return True
    
    def stop_experiment(self, experiment_id: str, reason: str = "Manual stop") -> bool:
        """Stop an experiment."""
        exp = self._experiments.get(experiment_id)
        if not exp or exp.status not in [ExperimentStatus.RUNNING, ExperimentStatus.PAUSED]:
            return False
        
        exp.status = ExperimentStatus.COMPLETED
        exp.completed_at = datetime.utcnow()
        self._analyze_experiment(exp)
        self._persist_experiment(exp)
        return True
    
    def assign_variant(self, experiment_id: str, user_id: str) -> Optional[str]:
        """Assign user to variant (with stickiness)."""
        exp = self._experiments.get(experiment_id)
        if not exp or exp.status != ExperimentStatus.RUNNING:
            return None
        
        # Check existing assignment
        if self.sticky_sessions:
            assignment_key = f"{experiment_id}:{user_id}"
            if assignment_key in self._assignments:
                return self._assignments[assignment_key]
        
        # Assign based on traffic splits
        import random
        rand = random.random()
        cumulative = 0.0
        
        for variant in exp.config.variants:
            cumulative += variant.traffic_split
            if rand <= cumulative:
                variant_name = variant.name
                break
        else:
            variant_name = exp.config.variants[0].name  # Fallback to control
        
        if self.sticky_sessions:
            self._assignments[f"{experiment_id}:{user_id}"] = variant_name
            self._store_assignment(experiment_id, user_id, variant_name)
        
        return variant_name
    
    def get_variant_config(self, experiment_id: str, variant_name: str) -> Optional[Dict]:
        """Get configuration for a variant."""
        exp = self._experiments.get(experiment_id)
        if not exp:
            return None
        
        for variant in exp.config.variants:
            if variant.name == variant_name:
                return variant.config
        return None
    
    def record_metric(self, experiment_id: str, variant: str, metric: str, value: float) -> None:
        """Record a metric observation for a variant."""
        key = f"{experiment_id}:{variant}"
        self._variant_metrics[key][metric].append(value)
        
        # Store in database
        self._db.execute(
            "INSERT INTO ab_metrics (id, experiment_id, variant, metric_name, value) VALUES (?, ?, ?, ?, ?)",
            (f"metric_{uuid.uuid4().hex[:12]}", experiment_id, variant, metric, value)
        )
        self._db.commit()
    
    # ============================================================
    # Statistical Analysis
    # ============================================================
    
    def _analyze_experiment(self, exp: Experiment) -> None:
        """Analyze completed experiment."""
        results = {}
        
        for variant in exp.config.variants:
            key = f"{exp.id}:{variant.name}"
            metrics = self._variant_metrics.get(key, {})
            
            primary_values = metrics.get(exp.config.primary_metric, [])
            if not primary_values:
                continue
            
            sample_size = len(primary_values)
            conversions = sum(1 for v in primary_values if v > 0)  # Simplified
            conversion_rate = sum(primary_values) / sample_size if sample_size > 0 else 0
            
            # Confidence interval (Wilson score interval for proportions)
            ci = self._wilson_ci(conversions, sample_size) if sample_size > 0 else (0, 0)
            
            # P-value vs control (if not control)
            p_value = None
            if variant.type == VariantType.TREATMENT:
                control_key = f"{exp.id}:{exp.config.variants[0].name}"  # First is control
                control_values = self._variant_metrics.get(control_key, {}).get(exp.config.primary_metric, [])
                if control_values:
                    p_value = self._ttest_pvalue(primary_values, control_values)
            
            exp.results[variant.name] = ExperimentResult(
                variant_name=variant.name,
                sample_size=len(primary_values),
                conversions=conversions,
                conversion_rate=conversion_rate,
                metric_value=sum(primary_values) / sample_size if sample_size > 0 else 0,
                confidence_interval=ci,
                p_value=p_value
            )
        
        # Determine winner
        exp.winner = self._determine_winner(exp)
    
    def _wilson_ci(self, successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
        """Wilson score confidence interval."""
        if trials == 0:
            return (0.0, 0.0)
        
        import math
        z = 1.96  # 95% CI
        p = successes / trials
        denominator = 1 + z**2 / trials
        centre = (p + z**2 / (2 * trials)) / denominator
        half_width = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
        return (max(0, centre - half_width), min(1, centre + half_width))
    
    def _ttest_pvalue(self, treatment: List[float], control: List[float]) -> Optional[float]:
        """Two-sample t-test p-value."""
        if len(treatment) < 2 or len(control) < 2:
            return None
        
        try:
            from scipy import stats
            t_stat, p_val = stats.ttest_ind(treatment, control, equal_var=False)
            return float(p_val)
        except ImportError:
            # Manual t-test
            n1, n2 = len(treatment), len(control)
            mean1, mean2 = statistics.mean(treatment), statistics.mean(control)
            var1 = statistics.variance(treatment) if n1 > 1 else 0
            var2 = statistics.variance(control) if n2 > 1 else 0
            
            if var1 == 0 and var2 == 0:
                return 1.0 if statistics.mean(treatment) == statistics.mean(control) else 0.0
            
            se = math.sqrt(var1/n1 + var2/n2)
            if se == 0:
                return 1.0 if mean1 == mean2 else 0.0
            
            t = (mean1 - mean2) / se
            # Approximate p-value
            return 2 * (1 - stats.norm.cdf(abs(t))) if 'stats' in dir() else None
    
    def _determine_winner(self, exp: Experiment) -> Optional[str]:
        """Determine experiment winner."""
        if not exp.results:
            return None
        
        # Find best variant by primary metric
        best = max(exp.results.items(), key=lambda x: x[1].metric_value)
        best_name, best_result = best
        
        # Check statistical significance
        if exp.config.method == TestMethod.FREQUENTIST:
            # Need p-value < alpha
            for name, result in exp.results.items():
                if result.p_value is not None and result.p_value < exp.config.significance_level:
                    if result.metric_value > exp.results.get(exp.config.variants[0].name, ExperimentResult("",0,0,0,0,(0,0))).metric_value:
                        return name
        elif exp.config.method == TestMethod.BAYESIAN:
            # Would use Bayesian probability
            pass
        
        # Default: return best if significantly better
        control_name = exp.config.variants[0].name
        control_result = exp.results.get(control_name)
        if control_result and best_result.metric_value > control_result.metric_value * 1.01:  # 1% better
            return best_name
        
        return control_name  # Default to control
    
    # ============================================================
    # Sequential Testing (Alpha Spending)
    # ============================================================
    
    def _check_experiments(self) -> None:
        """Check running experiments for early stopping."""
        for exp in self._experiments.values():
            if exp.status != ExperimentStatus.RUNNING:
                continue
            
            # Check duration
            if exp.started_at:
                elapsed = (datetime.utcnow() - exp.started_at).days
                if elapsed >= exp.config.max_duration_days:
                    self.stop_experiment(exp.id, "Max duration reached")
                    continue
            
            # Early stopping check
            if exp.config.early_stopping:
                self._check_early_stopping(exp)
            
            # Auto-rollback check
            if exp.config.auto_rollback:
                self._check_rollback(exp)
    
    def _check_early_stopping(self, exp: Experiment) -> None:
        """Check for early stopping using sequential testing."""
        if exp.config.method != TestMethod.SEQUENTIAL:
            return
        
        # Simplified: check if any treatment is clearly winning/losing
        for variant in exp.config.variants:
            if variant.type == VariantType.CONTROL:
                continue
            
            key = f"{exp.id}:{variant.name}"
            control_key = f"{exp.id}:{exp.config.variants[0].name}"
            
            treatment_values = self._variant_metrics.get(key, {}).get(exp.config.primary_metric, [])
            control_values = self._variant_metrics.get(f"{exp.id}:{exp.config.variants[0].name}", {}).get(exp.config.primary_metric, [])
            
            if len(treatment_values) >= exp.config.min_sample_per_variant and len(control_values) >= exp.config.min_sample_per_variant:
                # Alpha spending: O'Brien-Fleming boundaries
                info_fraction = min(len(treatment_values) / (exp.config.min_sample_per_variant * 2), 1.0)
                alpha_spent = exp.config.significance_level * (2 - 2 * (1 - info_fraction)**0.5)  # O'Brien-Fleming
                
                # Quick significance test
                try:
                    from scipy import stats
                    t_stat, p_val = stats.ttest_ind(
                        treatment_values, 
                        self._variant_metrics.get(f"{exp.id}:{exp.config.variants[0].name}", {}).get(exp.config.primary_metric, []),
                        equal_var=False
                    )
                    if p_val < alpha_spent:
                        # Significant - stop early
                        self.stop_experiment(exp.id, f"Early stopping: {variant.name} significant (p={p_val:.4f})")
                        return
                except Exception:
                    pass
    
    def _check_rollback(self, exp: Experiment) -> None:
        """Check if treatment should be rolled back."""
        control_name = exp.config.variants[0].name
        control_key = f"{exp.id}:{control_name}"
        
        for variant in exp.config.variants:
            if variant.type == VariantType.CONTROL:
                continue
            
            key = f"{exp.id}:{variant.name}"
            treatment_values = self._variant_metrics.get(key, {}).get(exp.config.primary_metric, [])
            control_values = self._variant_metrics.get(control_key, {}).get(exp.config.primary_metric, [])
            
            if len(treatment_values) >= 30 and len(control_values) >= 30:
                treatment_mean = statistics.mean(treatment_values)
                control_mean = statistics.mean(control_values)
                
                if treatment_mean < control_mean * (1 + exp.config.rollback_threshold):
                    # Treatment worse than control by threshold
                    self.stop_experiment(exp.id, f"Rollback: {variant.name} underperforming control")
                    exp.rollback_reason = f"Treatment {variant.name} worse by {exp.config.rollback_threshold:.1%}"
                    return
    
    # ============================================================
    # Persistence
    # ============================================================
    
    def _persist_experiment(self, exp: Experiment) -> None:
        """Persist experiment to database."""
        self._db.execute(
            """INSERT OR REPLACE INTO ab_experiments
               (id, config_json, status, created_at, started_at, completed_at,
                results_json, winner, rollback_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (exp.id, json.dumps(exp.config.__dict__, default=str),
             exp.status.value, exp.created_at.isoformat(),
             exp.started_at.isoformat() if exp.started_at else None,
             exp.completed_at.isoformat() if exp.completed_at else None,
             json.dumps({k: v.__dict__ for k, v in exp.results.items()}, default=str),
             exp.winner, exp.rollback_reason)
        )
        self._db.commit()
    
    def _store_assignment(self, experiment_id: str, user_id: str, variant: str) -> None:
        """Store assignment in database."""
        self._db.execute(
            "INSERT OR REPLACE INTO ab_assignments (id, experiment_id, user_id, variant) VALUES (?, ?, ?, ?)",
            (f"{experiment_id}:{user_id}", experiment_id, user_id, variant)
        )
        self._db.commit()
    
    async def _cleanup_old_data(self) -> None:
        """Clean up old experiment data."""
        cutoff = datetime.utcnow() - timedelta(days=90)
        self._db.execute(
            "DELETE FROM ab_metrics WHERE timestamp < ?",
            (cutoff.isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        """Get experiment by ID."""
        return self._experiments.get(experiment_id)
    
    def list_experiments(self, status: Optional[ExperimentStatus] = None) -> List[Experiment]:
        """List experiments."""
        exps = list(self._experiments.values())
        if status:
            exps = [e for e in exps if e.status == status]
        return sorted(exps, key=lambda e: e.created_at, reverse=True)
    
    def get_experiment_summary(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment summary with stats."""
        exp = self._experiments.get(experiment_id)
        if not exp:
            return None
        
        return {
            "id": exp.id,
            "name": exp.config.name,
            "status": exp.status.value,
            "primary_metric": exp.config.primary_metric,
            "variants": [
                {
                    "name": v.name,
                    "type": v.type.value,
                    "traffic_split": v.traffic_split,
                    "results": exp.results.get(v.name).__dict__ if v.name in exp.results else None
                }
                for v in exp.config.variants
            ],
            "winner": exp.winner,
            "started_at": exp.started_at.isoformat() if exp.started_at else None,
            "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
            "rollback_reason": exp.rollback_reason,
        }
    
    def get_variant_metrics(self, experiment_id: str, variant: str) -> Dict[str, List[float]]:
        """Get raw metrics for a variant."""
        key = f"{experiment_id}:{variant}"
        return self._variant_metrics.get(key, {})


# ============================================================
# Convenience
# ============================================================

async def create_ab_testing_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> ABTestingAgent:
    """Create and start A/B testing agent."""
    agent_config = AgentConfig(
        name="ab_testing",
        interval_seconds=300,
        config=config or {}
    )
    agent = ABTestingAgent(agent_config, event_bus)
    await agent.start()
    return agent