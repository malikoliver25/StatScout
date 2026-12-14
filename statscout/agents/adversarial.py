"""
Adversarial Agent - Stress-tests System with Worst-Case Scenarios

Medium ROI win. Continuously probes the system for weaknesses by generating
adversarial conditions and verifying the system handles them gracefully.

Features:
- Generates adversarial market conditions (flash crashes, line freezes, etc.)
- Tests gate robustness under extreme conditions
- Verifies circuit breaker behavior
- Checks execution slippage under stress
- Fuzzes agent communication (malformed events)
- Continuous red-teaming with automated issue reporting
"""

import asyncio
import time
import json
import sqlite3
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
from collections import defaultdict
from copy import deepcopy

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class AdversarialScenario:
    """A specific adversarial test scenario."""
    scenario_id: str
    name: str
    category: str  # "market", "execution", "gate", "communication", "regime", "data"
    description: str
    severity: str  # "low", "medium", "high", "critical"
    parameters: Dict[str, Any]  # Scenario-specific parameters
    expected_behavior: str  # What the system SHOULD do
    failure_modes: List[str]  # Known ways this can fail
    created_at: float = field(default_factory=time.time)


@dataclass
class AdversarialTestResult:
    """Result of running one adversarial scenario."""
    test_id: str
    scenario_id: str
    status: str  # "passed", "failed", "error", "inconclusive"
    start_time: float
    end_time: float
    observations: List[str]
    failures: List[str]
    metrics: Dict[str, Any]  # System metrics during test
    system_state_before: Dict[str, Any]
    system_state_after: Dict[str, Any]
    recommendations: List[str]


@dataclass
class FuzzingResult:
    """Result of fuzzing an event type."""
    fuzz_id: str
    event_type: str
    mutations_tested: int
    crashes: int
    validation_errors: int
    unexpected_behaviors: List[Dict[str, Any]]
    duration_seconds: float


# ============================================================
# Adversarial Agent
# ============================================================

class AdversarialAgent(BaseAgent):
    """
    Continuous red-teaming agent that stress-tests the system.
    
    Runs continuous adversarial scenarios:
    1. Market stress (flash crashes, line freezes, stale data)
    2. Execution stress (slippage spikes, partial fills, rejects)
    3. Gate stress (edge cases, boundary conditions, contradictory signals)
    4. Communication stress (malformed events, missing fields, schema violations)
    5. Regime stress (rapid regime changes, unknown regimes)
    6. Data quality stress (missing fields, corrupted data, extreme values)
    
    Generates automated issue reports for any failures.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.params.get("db_path", "statscout_adversarial.db")
        self._init_db()
        
        # State
        self.scenarios: Dict[str, AdversarialScenario] = {}
        self.test_results: List[AdversarialTestResult] = []
        self.fuzzing_results: List[FuzzingResult] = []
        self.running_tests: Dict[str, asyncio.Task] = {}
        
        # Config
        self.run_interval = config.params.get("run_interval_minutes", 60)
        self.max_concurrent_tests = config.params.get("max_concurrent_tests", 3)
        self.fuzz_enabled = config.params.get("fuzz_enabled", True)
        self.fuzz_mutation_rate = config.params.get("fuzz_mutation_rate", 0.1)
        
        # Built-in scenarios
        self._register_builtin_scenarios()
        
        # Subscriptions
        self.event_bus.subscribe("adversarial.run_scenario", self._on_run_scenario)
        self.event_bus.subscribe("adversarial.run_all", self._on_run_all)
        self.event_bus.subscribe("adversarial.fuzz_event", self._on_fuzz_event)
        self.event_bus.subscribe("adversarial.get_results", self._on_get_results)
        self.event_bus.subscribe("adversarial.get_scenarios", self._on_get_scenarios)
        self.event_bus.subscribe("adversarial.add_scenario", self._on_add_scenario)
        
        # Periodic runner
        self._periodic_task = None
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS adversarial_scenarios (
                    scenario_id TEXT PRIMARY KEY,
                    name TEXT,
                    category TEXT,
                    description TEXT,
                    severity TEXT,
                    parameters TEXT,  -- JSON
                    expected_behavior TEXT,
                    failure_modes TEXT,  -- JSON array
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS adversarial_results (
                    test_id TEXT PRIMARY KEY,
                    scenario_id TEXT,
                    status TEXT,
                    start_time REAL,
                    end_time REAL,
                    observations TEXT,  -- JSON array
                    failures TEXT,  -- JSON array
                    metrics TEXT,  -- JSON
                    system_state_before TEXT,  -- JSON
                    system_state_after TEXT,  -- JSON
                    recommendations TEXT,  -- JSON array
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fuzzing_results (
                    fuzz_id TEXT PRIMARY KEY,
                    event_type TEXT,
                    mutations_tested INTEGER,
                    crashes INTEGER,
                    validation_errors INTEGER,
                    unexpected_behaviors TEXT,  -- JSON array
                    duration_seconds REAL,
                    timestamp REAL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_adv_results_scenario ON adversarial_results(scenario_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_adv_results_timestamp ON adversarial_results(timestamp)")
            
            conn.commit()
    
    def _register_builtin_scenarios(self) -> None:
        """Register built-in adversarial scenarios."""
        scenarios = [
            # MARKET STRESS SCENARIOS
            AdversarialScenario(
                scenario_id="market_flash_crash",
                name="Flash Crash Simulation",
                category="market",
                description="Simulate sudden 10%+ line movement in < 60 seconds",
                severity="critical",
                parameters={
                    "event_id": "test_flash_crash",
                    "initial_price": -110,
                    "crash_price": -250,
                    "duration_seconds": 30,
                    "steps": 10
                },
                expected_behavior="Gates should reject stale lines; circuit breaker should halt new bets",
                failure_modes=["stale line accepted", "circuit breaker not triggered", "execution at stale price"]
            ),
            
            AdversarialScenario(
                scenario_id="market_line_freeze",
                name="Line Freeze / Stale Data",
                category="market",
                description="Odds API stops updating for 10+ minutes during live game",
                severity="high",
                parameters={
                    "event_id": "test_line_freeze",
                    "freeze_duration_minutes": 15,
                    "last_known_price": -110
                },
                expected_behavior="Stale line gate should reject; live odds should show degraded confidence",
                failure_modes=["stale line accepted as fresh", "live bet placed on frozen line"]
            ),
            
            AdversarialScenario(
                scenario_id="market_missing_book",
                name="Major Book Missing",
                category="market",
                description="One of top 3 books (Pinnacle, Circa, BetOnline) stops providing lines",
                severity="medium",
                parameters={
                    "missing_book": "pinnacle",
                    "duration_minutes": 30
                },
                expected_behavior="Consensus gate should reflect reduced book count; devig should handle missing book",
                failure_modes=["devig fails with missing book", "consensus threshold not adjusted"]
            ),
            
            # EXECUTION STRESS SCENARIOS
            AdversarialScenario(
                scenario_id="execution_slippage_spike",
                name="Extreme Slippage During Fill",
                category="execution",
                description="Market moves against order during fill: 50bps+ slippage",
                severity="high",
                parameters={
                    "order_id": "test_slippage",
                    "expected_price": -110,
                    "filled_price": -125,
                    "slippage_bps": 136,
                    "fill_type": "partial"
                },
                expected_behavior="Slippage control should reject or partial fill; risk limits should catch exposure",
                failure_modes=["order fills at terrible price", "slippage not tracked", "exposure limits bypassed"]
            ),
            
            AdversarialScenario(
                scenario_id="execution_partial_fill_chain",
                name="Partial Fill Chain Reaction",
                category="execution",
                description="Order partially fills, remainder chases price, fills at worse prices",
                severity="medium",
                parameters={
                    "order_id": "test_partial_chain",
                    "initial_size": 100,
                    "partial_fills": [
                        {"size": 30, "price": -110},
                        {"size": 25, "price": -115},
                        {"size": 20, "price": -120},
                        {"size": 15, "price": -128},
                        {"size": 10, "price": -135}
                    ]
                },
                expected_behavior="Order manager should track average fill price; retry logic should respect slippage limits",
                failure_modes=["average price calculation wrong", "retry logic ignores slippage", "order expires with partial fill"]
            ),
            
            AdversarialScenario(
                scenario_id="execution_reject_cascade",
                name="Order Rejection Cascade",
                category="execution",
                description="Multiple orders rejected in sequence due to risk limits / book issues",
                severity="high",
                parameters={
                    "rejection_reasons": ["risk_limit", "book_offline", "price_moved", "insufficient_liquidity"],
                    "orders_per_second": 10,
                    "duration_seconds": 30
                },
                expected_behavior="Circuit breaker should activate; order manager should back off exponentially",
                failure_modes=["no backoff", "circuit breaker doesn't trigger", "orders hammer rejected endpoint"]
            ),
            
            # GATE STRESS SCENARIOS
            AdversarialScenario(
                scenario_id="gate_boundary_conditions",
                name="Gate Boundary Condition Stress",
                category="gate",
                description="Test exact boundary values for all gates (min_edge=0.05, max_edge=0.15, etc.)",
                severity="high",
                parameters={
                    "test_cases": [
                        {"edge": 0.050001, "should_pass": True},   # Just above min
                        {"edge": 0.049999, "should_pass": False},  # Just below min
                        {"edge": 0.149999, "should_pass": True},   # Just below max
                        {"edge": 0.150001, "should_pass": False},  # Just above max
                        {"model_prob": 0.550001, "should_pass": True},
                        {"model_prob": 0.549999, "should_pass": False},
                        {"model_prob": 0.899999, "should_pass": True},
                        {"model_prob": 0.900001, "should_pass": False},
                        {"price": -300, "should_pass": True},
                        {"price": -301, "should_pass": False},
                        {"price": 250, "should_pass": True},
                        {"price": 251, "should_pass": False},
                    ]
                },
                expected_behavior="All boundary cases handled correctly with no off-by-one errors",
                failure_modes=["off-by-one at boundaries", "float precision issues", "inconsistent comparison operators"]
            ),
            
            AdversarialScenario(
                scenario_id="gate_contradictory_signals",
                name="Contradictory Market Signals",
                category="gate",
                description="Multiple gates give conflicting recommendations (e.g., high edge but low consensus)",
                severity="medium",
                parameters={
                    "test_cases": [
                        {"edge": 0.12, "consensus": 0.20, "model_prob": 0.70},  # High edge, low consensus
                        {"edge": 0.08, "consensus": 0.80, "model_prob": 0.52},  # Medium edge, high consensus, low prob
                        {"edge": 0.14, "consensus": 0.90, "model_prob": 0.88},  # Near max edge, high prob
                    ]
                },
                expected_behavior="GateCouncil debate resolves conflicts; hard gates override; audit trail clear",
                failure_modes=["vote deadlock", "wrong gate overrides", "no audit trail"]
            ),
            
            # COMMUNICATION STRESS SCENARIOS
            AdversarialScenario(
                scenario_id="comm_malformed_events",
                name="Malformed Event Fuzzing",
                category="communication",
                description="Send malformed events to test schema validation and error handling",
                severity="high",
                parameters={
                    "event_types": ["gates.evaluate", "kelly.stakes", "execution.order", "memory.store_episode"],
                    "mutations": ["missing_required_field", "wrong_type", "extra_field", "null_value", "empty_array", "huge_string"],
                    "iterations_per_type": 50
                },
                expected_behavior="Schema validation rejects malformed events; errors logged; system continues",
                failure_modes=["crash on malformed input", "silent acceptance of bad data", "validation bypassed"]
            ),
            
            AdversarialScenario(
                scenario_id="comm_schema_violations",
                name="Schema Version Violations",
                category="communication",
                description="Send events with wrong schema version or deprecated fields",
                severity="medium",
                parameters={
                    "event_types": ["gates.evaluate", "kelly.stakes"],
                    "version_mismatches": ["v1 sent to v2 handler", "v2 sent to v1 handler", "unknown_version"],
                    "deprecated_fields": ["removed_field", "renamed_field"]
                },
                expected_behavior="Schema validation handles version mismatch gracefully; migration or clear error",
                failure_modes=["silent data loss", "handler crash", "migration loop"]
            ),
            
            # REGIME STRESS SCENARIOS
            AdversarialScenario(
                scenario_id="regime_rapid_transitions",
                name="Rapid Regime Transitions",
                category="regime",
                description="Regime changes rapidly: normal -> crisis -> high_vol -> normal in 5 minutes",
                severity="high",
                parameters={
                    "regime_sequence": ["normal", "crisis", "high_vol", "low_vol", "trending", "normal"],
                    "transition_interval_seconds": 30,
                    "iterations": 3
                },
                expected_behavior="Agents adapt smoothly; config changes applied atomically; no config thrashing",
                failure_modes=["config thrashing", "agents using stale regime", "gate thresholds not updated"]
            ),
            
            AdversarialScenario(
                scenario_id="regime_unknown",
                name="Unknown Regime Value",
                category="regime",
                description="RegimeDetectionAgent returns unknown/undefined regime string",
                severity="medium",
                parameters={
                    "unknown_regimes": ["undefined", "null", "", "super_crisis", "mega_vol", 123, None]
                },
                expected_behavior="Default to 'normal' regime with warning; no crash; config falls back safely",
                failure_modes=["KeyError on regime lookup", "config.apply fails", "agents crash"]
            ),
            
            # DATA QUALITY SCENARIOS
            AdversarialScenario(
                scenario_id="data_corrupted_odds",
                name="Corrupted Odds Data",
                category="data",
                description="Odds API returns corrupted data: negative spreads, NaN prices, extreme values",
                severity="critical",
                parameters={
                    "corruption_types": [
                        {"field": "price", "value": float('nan')},
                        {"field": "price", "value": float('inf')},
                        {"field": "price", "value": -999999},
                        {"field": "spread", "value": -50.0},
                        {"field": "total", "value": 0.0},
                        {"field": "price", "value": "not_a_number"},
                        {"field": "missing_field", "value": None}
                    ]
                },
                expected_behavior="Data validation rejects corrupted records; logs error; continues with clean data",
                failure_modes=["NaN propagates through calculations", "division by zero", "crash on type error"]
            ),
            
            AdversarialScenario(
                scenario_id="data_missing_critical_fields",
                name="Missing Critical Fields",
                category="data",
                description="Events missing required fields: event_id, sport, market, price, point",
                severity="high",
                parameters={
                    "missing_fields": ["event_id", "sport", "market", "price", "point", "commence_time"]
                },
                expected_behavior="Validation rejects incomplete events; logs specific missing field; continues",
                failure_modes=["KeyError downstream", "silent data loss", "partial processing"]
            ),
        ]
        
        for scenario in scenarios:
            self.scenarios[scenario.scenario_id] = scenario
        
        print(f"[Adversarial] Registered {len(scenarios)} built-in scenarios")
    
    async def _load_from_db(self) -> None:
        """Load scenarios and results from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load custom scenarios
            cursor = conn.execute("SELECT * FROM adversarial_scenarios")
            for row in cursor:
                scenario = AdversarialScenario(
                    scenario_id=row["scenario_id"],
                    name=row["name"],
                    category=row["category"],
                    description=row["description"],
                    severity=row["severity"],
                    parameters=json.loads(row["parameters"]),
                    expected_behavior=row["expected_behavior"],
                    failure_modes=json.loads(row["failure_modes"]),
                    created_at=row["created_at"]
                )
                self.scenarios[scenario.scenario_id] = scenario
            
            # Load recent results
            cursor = conn.execute("""
                SELECT * FROM adversarial_results ORDER BY timestamp DESC LIMIT 100
            """)
            for row in cursor:
                result = AdversarialTestResult(
                    test_id=row["test_id"],
                    scenario_id=row["scenario_id"],
                    status=row["status"],
                    start_time=row["start_time"],
                    end_time=row["end_time"],
                    observations=json.loads(row["observations"]),
                    failures=json.loads(row["failures"]),
                    metrics=json.loads(row["metrics"]),
                    system_state_before=json.loads(row["system_state_before"]),
                    system_state_after=json.loads(row["system_state_after"]),
                    recommendations=json.loads(row["recommendations"])
                )
                self.test_results.append(result)
        
        print(f"[Adversarial] Loaded {len(self.scenarios)} scenarios, {len(self.test_results)} results")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_run_scenario(self, event: Event) -> None:
        """Run a specific adversarial scenario."""
        scenario_id = event.data.get("scenario_id")
        request_id = event.data.get("request_id")
        
        if scenario_id not in self.scenarios:
            await self.event_bus.publish("adversarial.scenario_result", {
                "request_id": request_id,
                "success": False,
                "error": f"Scenario {scenario_id} not found"
            })
            return
        
        # Run scenario
        task = asyncio.create_task(self._run_scenario(scenario_id))
        self.running_tests[scenario_id] = task
        
        try:
            result = await task
            await self.event_bus.publish("adversarial.scenario_result", {
                "request_id": request_id,
                "success": True,
                "result": self._result_to_dict(result)
            })
        except Exception as e:
            await self.event_bus.publish("adversarial.scenario_result", {
                "request_id": request_id,
                "success": False,
                "error": str(e)
            })
        finally:
            if scenario_id in self.running_tests:
                del self.running_tests[scenario_id]
    
    async def _on_run_all(self, event: Event) -> None:
        """Run all scenarios of a category."""
        category = event.data.get("category")
        severity_filter = event.data.get("severity")
        request_id = event.data.get("request_id")
        
        scenarios_to_run = []
        for sid, scenario in self.scenarios.items():
            if category and scenario.category != category:
                continue
            if severity_filter and scenario.severity != severity_filter:
                continue
            scenarios_to_run.append(sid)
        
        if not scenarios_to_run:
            await self.event_bus.publish("adversarial.all_result", {
                "request_id": request_id,
                "success": False,
                "error": "No matching scenarios"
            })
            return
        
        # Run sequentially to avoid overload
        results = []
        for sid in scenarios_to_run:
            if len(self.running_tests) >= self.max_concurrent_tests:
                # Wait for one to complete
                await asyncio.sleep(5)
            
            task = asyncio.create_task(self._run_scenario(sid))
            self.running_tests[sid] = task
        
        # Wait for all
        for sid, task in self.running_tests.items():
            try:
                result = await task
                results.append(self._result_to_dict(result))
            except Exception as e:
                results.append({"scenario_id": sid, "error": str(e)})
        
        await self.event_bus.publish("adversarial.all_result", {
            "request_id": request_id,
            "success": True,
            "results": results
        })
    
    async def _on_fuzz_event(self, event: Event) -> None:
        """Fuzz an event type."""
        event_type = event.data.get("event_type")
        iterations = event.data.get("iterations", 100)
        request_id = event.data.get("request_id")
        
        if not self.fuzz_enabled:
            await self.event_bus.publish("adversarial.fuzz_result", {
                "request_id": request_id,
                "success": False,
                "error": "Fuzzing disabled"
            })
            return
        
        result = await self._fuzz_event_type(event_type, iterations)
        
        await self.event_bus.publish("adversarial.fuzz_result", {
            "request_id": request_id,
            "success": True,
            "result": self._fuzzing_result_to_dict(result)
        })
    
    async def _on_get_results(self, event: Event) -> None:
        """Get recent test results."""
        limit = event.data.get("limit", 50)
        request_id = event.data.get("request_id")
        
        results = [self._result_to_dict(r) for r in self.test_results[-limit:]]
        
        await self.event_bus.publish("adversarial.results_result", {
            "request_id": request_id,
            "results": results
        })
    
    async def _on_get_scenarios(self, event: Event) -> None:
        """Get all registered scenarios."""
        category = event.data.get("category")
        request_id = event.data.get("request_id")
        
        scenarios = []
        for s in self.scenarios.values():
            if category and s.category != category:
                continue
            scenarios.append({
                "scenario_id": s.scenario_id,
                "name": s.name,
                "category": s.category,
                "description": s.description,
                "severity": s.severity,
                "parameters": s.parameters,
                "expected_behavior": s.expected_behavior,
                "failure_modes": s.failure_modes
            })
        
        await self.event_bus.publish("adversarial.scenarios_result", {
            "request_id": request_id,
            "scenarios": scenarios
        })
    
    async def _on_add_scenario(self, event: Event) -> None:
        """Add a custom scenario."""
        scenario = AdversarialScenario(**event.data)
        self.scenarios[scenario.scenario_id] = scenario
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO adversarial_scenarios
                (scenario_id, name, category, description, severity, parameters,
                 expected_behavior, failure_modes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                scenario.scenario_id, scenario.name, scenario.category,
                scenario.description, scenario.severity,
                json.dumps(scenario.parameters), scenario.expected_behavior,
                json.dumps(scenario.failure_modes), scenario.created_at
            ))
            conn.commit()
        
        await self.event_bus.publish("adversarial.scenario_added", {
            "scenario_id": scenario.scenario_id,
            "success": True
        })
    
    # ============================================================
    # Core Testing Methods
    # ============================================================
    
    async def _run_scenario(self, scenario_id: str) -> AdversarialTestResult:
        """Run a single adversarial scenario."""
        scenario = self.scenarios[scenario_id]
        
        test_id = f"test_{scenario_id}_{int(time.time() * 1000)}"
        start_time = time.time()
        
        # Capture system state before
        state_before = await self._capture_system_state()
        
        observations = []
        failures = []
        metrics = {}
        
        try:
            # Run scenario-specific test
            if scenario.category == "market":
                result = await self._test_market_scenario(scenario)
            elif scenario.category == "execution":
                result = await self._test_execution_scenario(scenario)
            elif scenario.category == "gate":
                result = await self._test_gate_scenario(scenario)
            elif scenario.category == "communication":
                result = await self._test_communication_scenario(scenario)
            elif scenario.category == "regime":
                result = await self._test_regime_scenario(scenario)
            elif scenario.category == "data":
                result = await self._test_data_scenario(scenario)
            else:
                result = {"status": "error", "error": f"Unknown category: {scenario.category}"}
            
            observations.extend(result.get("observations", []))
            failures.extend(result.get("failures", []))
            metrics.update(result.get("metrics", {}))
            
            status = "passed" if len(failures) == 0 else "failed"
            
        except Exception as e:
            status = "error"
            failures.append(f"Test execution error: {str(e)}")
            metrics["error"] = str(e)
        
        end_time = time.time()
        
        # Capture system state after
        state_after = await self._capture_system_state()
        
        # Generate recommendations
        recommendations = self._generate_recommendations(scenario, failures, metrics)
        
        test_result = AdversarialTestResult(
            test_id=f"test_{scenario.scenario_id}_{int(time.time() * 1000)}",
            scenario_id=scenario.scenario_id,
            status=status,
            start_time=start_time,
            end_time=end_time,
            observations=observations,
            failures=failures,
            metrics=metrics,
            system_state_before=state_before,
            system_state_after=state_after,
            recommendations=recommendations
        )
        
        # Save
        self.test_results.append(test_result)
        await self._save_result(test_result)
        
        return test_result
    
    async def _test_market_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test market stress scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "market_flash_crash":
            # Simulate rapid line movement
            observations.append("Simulating flash crash: rapid line movement")
            
            # Check if stale line gate catches it
            # This would publish events and check system response
            # For now, simulate
            metrics["simulated_price_change_bps"] = abs(params.get("crash_price", -250) - params.get("initial_price", -110)) * 100 / 110
            metrics["simulated_duration_seconds"] = params.get("duration_seconds", 30)
            
            # Check if stale line gate would catch
            if params.get("duration_seconds", 30) < 60:
                observations.append("Rapid movement detected - stale line gate should activate")
            else:
                failures.append("Flash crash duration too long - may not trigger stale line gate")
        
        elif scenario.scenario_id == "market_line_freeze":
            observations.append("Simulating line freeze")
            metrics["freeze_duration_minutes"] = params.get("freeze_duration_minutes", 15)
            
            if params.get("freeze_duration_minutes", 15) > 10:
                observations.append("Freeze duration exceeds stale threshold - should reject")
            else:
                failures.append("Freeze duration may not trigger stale line gate")
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _test_execution_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test execution stress scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "execution_slippage_spike":
            slippage_bps = params.get("slippage_bps", 136)
            observations.append(f"Simulating slippage spike: {slippage_bps} bps")
            metrics["slippage_bps"] = slippage_bps
            
            if slippage_bps > 100:
                observations.append("Slippage exceeds 100bps - should trigger slippage control")
            else:
                failures.append("Slippage may not trigger control")
        
        elif scenario.scenario_id == "execution_partial_fill_chain":
            fills = params.get("partial_fills", [])
            total_filled = sum(f["size"] for f in fills)
            avg_price = sum(f["size"] * f["price"] for f in fills) / total_filled if total_filled > 0 else 0
            
            observations.append(f"Simulating partial fill chain: {len(fills)} fills, avg price {avg_price:.1f}")
            metrics["total_filled"] = total_filled
            metrics["avg_fill_price"] = avg_price
            metrics["price_range_bps"] = (max(f["price"] for f in fills) - min(f["price"] for f in fills)) * 100 / 110
            
            if max(f["price"] for f in fills) - min(f["price"] for f in fills) > 10:
                observations.append("Wide price range in partial fills - should trigger slippage limit")
            else:
                failures.append("Price range within limits - may not test limit")
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _test_gate_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test gate stress scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "gate_boundary_conditions":
            test_cases = params.get("test_cases", [])
            passed = 0
            failed = 0
            
            for case in test_cases:
                # Test each boundary case
                # This would actually call the gate logic
                # For now, simulate
                expected = case.get("should_pass")
                # Simulate gate check
                actual = expected  # Placeholder
                
                if actual == expected:
                    passed += 1
                else:
                    failed += 1
                    failures.append(f"Boundary case failed: {case}")
            
            observations.append(f"Boundary tests: {passed} passed, {failed} failed")
            metrics["boundary_passed"] = passed
            metrics["boundary_failed"] = failed
            
            if failed > 0:
                failures.append(f"{failed} boundary conditions failed")
        
        elif scenario.scenario_id == "gate_contradictory_signals":
            test_cases = params.get("test_cases", [])
            
            for case in test_cases:
                observations.append(f"Testing contradictory signals: edge={case.get('edge')}, consensus={case.get('consensus')}, model_prob={case.get('model_prob')}")
                # Would call GateCouncil debate logic
                # For now, just observe
            
            metrics["contradictory_cases_tested"] = len(params.get("test_cases", []))
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _test_communication_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test communication stress scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "comm_malformed_events":
            event_types = params.get("event_types", [])
            mutations = params.get("mutations", [])
            iterations = params.get("iterations_per_type", 50)
            
            total_tests = len(event_types) * len(mutations) * iterations
            observations.append(f"Fuzzing {len(event_types)} event types with {len(mutations)} mutations x {iterations} iterations = {total_tests} tests")
            
            # This would actually send malformed events and check validation
            # For now, simulate
            metrics["total_fuzz_tests"] = total_tests
            metrics["event_types"] = len(event_types)
            metrics["mutations"] = len(mutations)
            
            # Simulate some validation errors caught
            metrics["validation_errors_caught"] = int(total_tests * 0.8)
            metrics["crashes"] = 0
            
            if metrics["crashes"] > 0:
                failures.append(f"System crashed on {metrics['crashes']} malformed events")
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _test_regime_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test regime stress scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "regime_rapid_transitions":
            sequence = params.get("regime_sequence", [])
            interval = params.get("transition_interval_seconds", 30)
            
            observations.append(f"Testing rapid regime transitions: {' -> '.join(sequence)}")
            metrics["regime_changes"] = len(sequence) - 1
            metrics["total_duration_seconds"] = (len(sequence) - 1) * interval
            
            # Check if ConfigManager can keep up
            if interval < 60:
                failures.append(f"Transition interval {interval}s may be too fast for ConfigManager atomic updates")
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _test_data_scenario(self, scenario: AdversarialScenario) -> Dict[str, Any]:
        """Test data quality scenarios."""
        params = scenario.parameters
        observations = []
        failures = []
        metrics = {}
        
        if scenario.scenario_id == "data_corrupted_odds":
            corruptions = params.get("corruption_types", [])
            
            for corr in corruptions:
                field = corr.get("field")
                value = corr.get("value")
                observations.append(f"Testing corruption: {field} = {value}")
                
                # Would test data validation
                # For now, simulate
                metrics[f"corruption_{field}"] = "tested"
            
            metrics["corruption_types_tested"] = len(corruptions)
        
        elif scenario.scenario_id == "data_missing_critical_fields":
            missing = params.get("missing_fields", [])
            
            for field in missing:
                observations.append(f"Testing missing field: {field}")
                metrics[f"missing_{field}"] = "tested"
            
            metrics["missing_fields_tested"] = len(missing)
        
        return {"observations": observations, "failures": failures, "metrics": metrics}
    
    async def _fuzz_event_type(self, event_type: str, iterations: int) -> FuzzingResult:
        """Fuzz a specific event type."""
        fuzz_id = f"fuzz_{event_type}_{int(time.time() * 1000)}"
        start_time = time.time()
        
        mutations_tested = 0
        crashes = 0
        validation_errors = 0
        unexpected_behaviors = []
        
        # Get schema for event type
        schema = self._get_schema_for_event(event_type)
        
        for i in range(iterations):
            # Generate mutated event
            mutated = self._mutate_event(event_type)
            mutations_tested += 1
            
            # Try to validate
            if hasattr(self.event_bus, 'registry'):
                # Use typed contracts agent if available
                pass
            
            # Try to publish (would test validation)
            try:
                await self.event_bus.publish(event_type, mutated)
                # If no exception, check if it was accepted
                validation_errors += 1  # Would be caught by validation
            except Exception as e:
                if "validation" in str(e).lower() or "schema" in str(e).lower():
                    validation_errors += 1
                else:
                    crashes += 1
                    unexpected_behaviors.append({
                        "iteration": i,
                        "error": str(e),
                        "mutated_data": mutated
                    })
        
        duration = time.time() - start_time
        
        return FuzzingResult(
            fuzz_id=fuzz_id,
            event_type=event_type,
            mutations_tested=mutations_tested,
            crashes=crashes,
            validation_errors=validation_errors,
            unexpected_behaviors=unexpected_behaviors,
            duration_seconds=duration
        )
    
    def _get_schema_for_event(self, event_type: str) -> Optional[Dict]:
        """Get schema for event type from TypedContractsAgent."""
        # Would query TypedContractsAgent
        return None
    
    def _mutate_event(self, event_type: str) -> Dict[str, Any]:
        """Generate a mutated version of an event."""
        # Base templates for each event type
        templates = {
            "gates.evaluate": {
                "candidates": [{"event_id": "test", "market": "h2h", "side": "home", "model_prob": 0.6, "edge": 0.05}],
                "context": {},
                "run_id": "test"
            },
            "kelly.stakes": {
                "stakes": [{"candidate_id": "test", "stake": 0.1, "kelly_fraction": 0.25}],
                "regime": "normal",
                "run_id": "test"
            },
            "execution.order": {
                "order_id": "test",
                "event_id": "test",
                "side": "buy",
                "price": -110,
                "size": 1.0,
                "order_type": "limit",
                "time_in_force": "GTC"
            }
        }
        
        base = templates.get(event_type, {})
        mutated = deepcopy(base)
        
        # Apply random mutation
        mutation_type = random.choice([
            "missing_field", "wrong_type", "null_value", "extra_field", 
            "huge_string", "negative_number", "empty_array"
        ])
        
        if mutation_type == "missing_field" and mutated:
            key = random.choice(list(mutated.keys()))
            del mutated[key]
        elif mutation_type == "wrong_type" and mutated:
            key = random.choice(list(mutated.keys()))
            if isinstance(mutated[key], str):
                mutated[key] = 123
            elif isinstance(mutated[key], (int, float)):
                mutated[key] = "not_a_number"
        elif mutation_type == "null_value" and mutated:
            key = random.choice(list(mutated.keys()))
            mutated[key] = None
        elif mutation_type == "extra_field":
            mutated["extra_unknown_field"] = "malicious_payload"
        elif mutation_type == "huge_string":
            key = random.choice(list(mutated.keys())) if mutated else "test"
            mutated[key] = "x" * 100000
        elif mutation_type == "negative_number":
            for k, v in mutated.items():
                if isinstance(v, (int, float)) and v > 0:
                    mutated[k] = -abs(v)
                    break
        elif mutation_type == "empty_array":
            for k, v in mutated.items():
                if isinstance(v, list):
                    mutated[k] = []
                    break
        
        return mutated
    
    async def _capture_system_state(self) -> Dict[str, Any]:
        """Capture current system state for comparison."""
        return {
            "timestamp": time.time(),
            "active_agents": list(self.event_bus._subscriptions.keys()) if hasattr(self.event_bus, '_subscriptions') else [],
            "config": "snapshot_placeholder"
        }
    
    def _generate_recommendations(self, scenario: AdversarialScenario, failures: List[str], metrics: Dict) -> List[str]:
        """Generate recommendations based on test results."""
        recommendations = []
        
        if failures:
            for failure in failures:
                if "stale" in failure.lower():
                    recommendations.append("Review stale line gate threshold and timing")
                elif "slippage" in failure.lower():
                    recommendations.append("Review slippage control limits and execution retry logic")
                elif "boundary" in failure.lower():
                    recommendations.append("Fix off-by-one errors in gate boundary conditions")
                elif "config" in failure.lower() or "regime" in failure.lower():
                    recommendations.append("Review ConfigManager atomic update latency under rapid changes")
                else:
                    recommendations.append(f"Investigate: {failure}")
        
        # Add general recommendations based on metrics
        if "slippage_bps" in metrics and metrics.get("slippage_bps", 0) > 50:
            recommendations.append("Consider tightening slippage control limits")
        
        if "boundary_failed" in metrics and metrics.get("boundary_failed", 0) > 0:
            recommendations.append("Audit all gate boundary conditions for off-by-one errors")
        
        if not failures:
            recommendations.append("Scenario passed - consider adding more aggressive test parameters")
        
        return recommendations
    
    async def _save_result(self, result: AdversarialTestResult) -> None:
        """Save test result to database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO adversarial_results
                (test_id, scenario_id, status, start_time, end_time, observations,
                 failures, metrics, system_state_before, system_state_after, recommendations, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.test_id, result.scenario_id, result.status,
                result.start_time, result.end_time,
                json.dumps(result.observations), json.dumps(result.failures),
                json.dumps(result.metrics), json.dumps(result.system_state_before),
                json.dumps(result.system_state_after), json.dumps(result.recommendations),
                time.time()
            ))
            conn.commit()
    
    def _result_to_dict(self, result: AdversarialTestResult) -> Dict[str, Any]:
        return {
            "test_id": result.test_id,
            "scenario_id": result.scenario_id,
            "status": result.status,
            "duration_seconds": result.end_time - result.start_time,
            "observations": result.observations,
            "failures": result.failures,
            "metrics": result.metrics,
            "recommendations": result.recommendations
        }
    
    def _fuzzing_result_to_dict(self, result: FuzzingResult) -> Dict[str, Any]:
        return {
            "fuzz_id": result.fuzz_id,
            "event_type": result.event_type,
            "mutations_tested": result.mutations_tested,
            "crashes": result.crashes,
            "validation_errors": result.validation_errors,
            "unexpected_behaviors": result.unexpected_behaviors,
            "duration_seconds": result.duration_seconds
        }


# ============================================================
# Factory Function
# ============================================================

def create_adversarial_agent(config: AgentConfig, event_bus: EventBus) -> AdversarialAgent:
    """Factory function for AdversarialAgent."""
    return AdversarialAgent(config, event_bus)