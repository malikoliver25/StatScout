"""
Observability Integration - Connects all agents to the observability platform.

Provides distributed tracing, metrics, SLO monitoring, structured logging,
and alerting for the entire agent ecosystem.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
from functools import wraps

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..observability import (
    get_tracer, get_metric_collector, get_logger, create_alert_manager,
    trace, increment_counter, observe_histogram,
    set_gauge, SLO, SLI, AlertRule, AlertManager,
    StructuredLogger, LogContext
)


class ObservabilityLevel(str, Enum):
    """Level of observability instrumentation."""
    NONE = "none"
    BASIC = "basic"           # Counters, gauges only
    STANDARD = "standard"     # + Histograms, tracing
    FULL = "full"             # + SLOs, alerts, profiling


@dataclass
class AgentMetrics:
    """Metrics for a single agent."""
    agent_name: str
    runs_total: int = 0
    runs_success: int = 0
    runs_failed: int = 0
    avg_duration_ms: float = 0.0
    last_run_ts: float = 0.0
    errors_by_type: Dict[str, int] = field(default_factory=dict)


class ObservabilityAgent(BaseAgent):
    """
    Observability Agent - Instruments all agents with tracing, metrics, logging.
    
    Features:
    - Distributed tracing across agent boundaries
    - Prometheus metrics per agent (runs, duration, errors)
    - SLO monitoring (availability, latency, error rate)
    - Structured logging with correlation IDs
    - Alerting on agent health anomalies
    - Automatic instrumentation via decorators
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.tracer = get_tracer("statscout.agents")
        self.metrics = get_metric_collector()
        self.logger = get_logger("statscout.agents.observability")
        self.alert_manager = None  # Initialized in _on_start
        self._agent_metrics: Dict[str, AgentMetrics] = {}
        self._instrumented_agents: Dict[str, BaseAgent] = {}
        self._slo_definitions: List[SLO] = []
    
    async def _on_start(self) -> None:
        """Initialize observability for all agents."""
        # Create alert manager
        self.alert_manager = await create_alert_manager()
        
        # Create metrics
        self._create_metrics()
        
        # Define SLOs
        self._define_slos()
        
        # Register alert rules
        self._register_alerts()
        
        # Instrument existing agents
        await self._instrument_all_agents()
        
        # Subscribe to events
        self.event_bus.subscribe("observability.get_metrics", self._on_get_metrics)
        self.event_bus.subscribe("observability.get_traces", self._on_get_traces)
        self.event_bus.subscribe("observability.get_slos", self._on_get_slos)
        
        print("[ObservabilityAgent] Initialized - all agents instrumented")
    
    def _create_metrics(self) -> None:
        """Create Prometheus metrics for agent observability."""
        # Counters
        self.metrics.create_counter(
            "agent_runs_total", "Total agent runs", ["agent", "status"]
        )
        self.metrics.create_counter(
            "agent_errors_total", "Total agent errors", ["agent", "error_type"]
        )
        self.metrics.create_counter(
            "agent_events_published", "Events published by agent", ["agent", "event_type"]
        )
        self.metrics.create_counter(
            "agent_events_received", "Events received by agent", ["agent", "event_type"]
        )
        
        # Histograms
        self.metrics.create_histogram(
            "agent_run_duration_ms", "Agent run duration in milliseconds", ["agent"],
            buckets=[10, 50, 100, 250, 500, 1000, 2500, 5000, 10000]
        )
        self.metrics.create_histogram(
            "agent_event_latency_ms", "Event processing latency", ["agent", "event_type"],
            buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000]
        )
        
        # Gauges
        self.metrics.create_gauge(
            "agent_healthy", "Agent health status (1=healthy, 0=unhealthy)", ["agent"]
        )
        self.metrics.create_gauge(
            "agent_last_run_timestamp", "Timestamp of last agent run", ["agent"]
        )
        self.metrics.create_gauge(
            "agent_queue_depth", "Agent event queue depth", ["agent"]
        )
    
    def _define_slos(self) -> None:
        """Define SLOs for agent ecosystem."""
        # Availability SLO: 99.9% of runs succeed
        availability_slo = SLO(
            name="agent_availability",
            description="Agent run success rate",
            target=0.999,
            window="30d",
            sli=SLI(
                name="successful_runs_ratio",
                query="sum(rate(agent_runs_total{status='success'}[5m])) / sum(rate(agent_runs_total[5m]))",
            ),
            alert_on_budget_exhaustion=True,
            alert_on_burn_rate=True,
            alert_channels=["agent_availability_burn"],
        )
        
        # Latency SLO: 95% of runs complete within 5 seconds
        latency_slo = SLO(
            name="agent_latency",
            description="Agent run latency p95",
            target=0.95,
            window="30d",
            sli=SLI(
                name="latency_p95",
                query="histogram_quantile(0.95, rate(agent_run_duration_ms_bucket[5m]))",
            ),
            alert_on_budget_exhaustion=True,
            alert_on_burn_rate=True,
            alert_channels=["agent_latency_burn"],
        )
        
        # Error rate SLO: <0.1% error rate
        error_rate_slo = SLO(
            name="agent_error_rate",
            description="Agent error rate",
            target=0.999,
            window="30d",
            sli=SLI(
                name="error_rate",
                query="sum(rate(agent_errors_total[5m])) / sum(rate(agent_runs_total[5m]))",
            ),
            alert_on_budget_exhaustion=True,
            alert_on_burn_rate=True,
            alert_channels=["agent_error_rate_burn"],
        )
        
        self._slo_definitions = [availability_slo, latency_slo, error_rate_slo]
        
        # Register SLOs with alert manager
        for slo in self._slo_definitions:
            self.alert_manager.add_slo(slo)
    
    def _register_alerts(self) -> None:
        """Register alert rules for agent health."""
        # Agent down alert
        from ..observability import AlertSeverity
        self.alert_manager.add_rule(AlertRule(
            name="agent_down",
            condition=lambda m: m.get("agent_healthy", 1) == 0,
            severity=AlertSeverity.CRITICAL,
            message="Agent is down",
            labels={"team": "platform"},
            annotations={"runbook": "https://wiki.statscout/agent-down"},
        ))
        
        # High error rate alert
        self.alert_manager.add_rule(AlertRule(
            name="agent_high_error_rate",
            condition=lambda m: m.get("agent_errors_rate", 0) > 0.1,
            severity=AlertSeverity.WARNING,
            message="Agent high error rate",
            labels={"team": "platform"},
        ))
        
        # High latency alert
        self.alert_manager.add_rule(AlertRule(
            name="agent_high_latency",
            condition=lambda m: m.get("agent_latency_p95", 0) > 10000,
            severity=AlertSeverity.WARNING,
            message="Agent p95 latency > 10s",
            labels={"team": "platform"},
        ))
        
        # Queue depth alert
        self.alert_manager.add_rule(AlertRule(
            name="agent_queue_backup",
            condition=lambda m: m.get("agent_queue_depth", 0) > 100,
            severity=AlertSeverity.WARNING,
            message="Agent queue depth > 100",
            labels={"team": "platform"},
        ))
    
    async def _instrument_all_agents(self) -> None:
        """Wrap all registered agents with observability."""
        from .registry import get_registry
        registry = get_registry()
        
        for name, agent in registry.agents.items():
            await self._instrument_agent(name, agent)
    
    async def _instrument_agent(self, name: str, agent: BaseAgent) -> None:
        """Wrap an agent with observability instrumentation."""
        if name in self._instrumented_agents:
            return
        
        # Initialize metrics for this agent
        self._agent_metrics[name] = AgentMetrics(agent_name=name)
        
        # Wrap _run_once with observability
        original_run_once = agent._run_once
        
        @wraps(original_run_once)
        async def instrumented_run_once():
            start_time = time.time()
            run_id = f"{name}_{time.time()}"
            
            # Start trace
            with self.tracer.start_span(f"agent.{name}.run") as span:
                span.set_attribute("agent.name", name)
                span.set_attribute("run.id", run_id)
                
                try:
                    # Record start
                    self.metrics.increment("agent_runs_total", 1, {"agent": name, "status": "started"})
                    self.logger.info(f"Agent {name} run started", extra={"agent": name, "run_id": run_id})
                    
                    # Execute original
                    result = await original_run_once()
                    
                    # Record success
                    duration_ms = (time.time() - start_time) * 1000
                    self.metrics.increment("agent_runs_total", 1, {"agent": name, "status": "success"})
                    self.metrics.observe("agent_run_duration_ms", duration_ms, {"agent": name})
                    self.metrics.set_gauge("agent_healthy", 1, {"agent": name})
                    self.metrics.set_gauge("agent_last_run_timestamp", time.time(), {"agent": name})
                    
                    # Update agent metrics
                    am = self._agent_metrics[name]
                    am.runs_total += 1
                    am.runs_success += 1
                    am.avg_duration_ms = (am.avg_duration_ms * (am.runs_total - 1) + duration_ms) / am.runs_total
                    am.last_run_ts = time.time()
                    
                    span.set_attribute("run.duration_ms", duration_ms)
                    span.set_status("OK")
                    
                    self.logger.info(f"Agent {name} run completed", extra={
                        "agent": name, "run_id": run_id, "duration_ms": duration_ms
                    })
                    
                    return result
                    
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    error_type = type(e).__name__
                    
                    # Record failure
                    self.metrics.increment("agent_runs_total", 1, {"agent": name, "status": "failed"})
                    self.metrics.increment("agent_errors_total", 1, {"agent": name, "error_type": error_type})
                    self.metrics.observe("agent_run_duration_ms", duration_ms, {"agent": name})
                    self.metrics.set_gauge("agent_healthy", 0, {"agent": name})
                    
                    # Update agent metrics
                    am = self._agent_metrics[name]
                    am.runs_total += 1
                    am.runs_failed += 1
                    am.errors_by_type[error_type] = am.errors_by_type.get(error_type, 0) + 1
                    
                    span.set_attribute("run.duration_ms", duration_ms)
                    span.set_attribute("error.type", error_type)
                    span.set_status("ERROR", str(e))
                    
                    self.logger.error(f"Agent {name} run failed", extra={
                        "agent": name, "run_id": run_id, "error": str(e), "error_type": error_type
                    })
                    
                    raise
        
        # Replace the method
        agent._run_once = instrumented_run_once
        self._instrumented_agents[name] = agent
        
        # Also wrap event handlers for tracing
        self._wrap_event_handlers(name, agent)
    
    def _wrap_event_handlers(self, name: str, agent: BaseAgent) -> None:
        """Wrap event handlers with tracing."""
        # Find all handler methods
        for attr_name in dir(agent):
            if attr_name.startswith("_on_") and callable(getattr(agent, attr_name)):
                original_handler = getattr(agent, attr_name)
                event_type = attr_name[4:]  # Remove "_on_"
                
                @wraps(original_handler)
                async def traced_handler(event, _name=name, _etype=event_type, _orig=original_handler):
                    with self.tracer.start_span(f"agent.{_name}.event.{_etype}") as span:
                        span.set_attribute("agent.name", _name)
                        span.set_attribute("event.type", _etype)
                        span.set_attribute("event.id", getattr(event, "id", "unknown"))
                        
                        start_time = time.time()
                        self.metrics.increment("agent_events_received", 1, {"agent": _name, "event_type": _etype})
                        
                        try:
                            result = await _orig(event)
                            latency_ms = (time.time() - start_time) * 1000
                            self.metrics.observe("agent_event_latency_ms", latency_ms, {"agent": _name, "event_type": _etype})
                            return result
                        except Exception as e:
                            self.metrics.increment("agent_errors_total", 1, {"agent": _name, "error_type": type(e).__name__})
                            raise
                
                setattr(agent, attr_name, traced_handler)
    
    def record_event_published(self, agent_name: str, event_type: str) -> None:
        """Record an event published by an agent."""
        self.metrics.increment("agent_events_published", 1, {"agent": agent_name, "event_type": event_type})
    
    def update_queue_depth(self, agent_name: str, depth: int) -> None:
        """Update agent queue depth gauge."""
        self.metrics.set_gauge("agent_queue_depth", depth, {"agent": agent_name})
    
    def get_agent_metrics(self, agent_name: str) -> Optional[AgentMetrics]:
        """Get metrics for a specific agent."""
        return self._agent_metrics.get(agent_name)
    
    def get_all_metrics(self) -> Dict[str, AgentMetrics]:
        """Get metrics for all agents."""
        return self._agent_metrics.copy()
    
    def get_slo_status(self) -> List[Dict]:
        """Get current SLO status."""
        statuses = []
        for slo in self._slo_definitions:
            # In production, query actual SLI values
            statuses.append({
                "name": slo.name,
                "target": slo.target,
                "window": slo.window,
                "status": "OK",  # Would be computed from actual metrics
            })
        return statuses
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_get_metrics(self, event: Event) -> None:
        """Return current metrics."""
        await self.event_bus.publish("observability.metrics_response", {
            "request_id": event.data.get("request_id"),
            "metrics": {
                name: {
                    "runs_total": m.runs_total,
                    "runs_success": m.runs_success,
                    "runs_failed": m.runs_failed,
                    "avg_duration_ms": m.avg_duration_ms,
                    "last_run_ts": m.last_run_ts,
                    "errors_by_type": m.errors_by_type,
                }
                for name, m in self._agent_metrics.items()
            },
        })
    
    async def _on_get_traces(self, event: Event) -> None:
        """Return recent traces (would query trace backend)."""
        await self.event_bus.publish("observability.traces_response", {
            "request_id": event.data.get("request_id"),
            "traces": [],  # Would query Jaeger/Zipkin
        })
    
    async def _on_get_slos(self, event: Event) -> None:
        """Return SLO status."""
        await self.event_bus.publish("observability.slos_response", {
            "request_id": event.data.get("request_id"),
            "slos": self.get_slo_status(),
        })


# Decorators for easy instrumentation

def trace_agent_method(operation_name: str = None):
    """Decorator to trace an agent method."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            tracer = get_tracer("statscout.agents")
            name = operation_name or f"{func.__module__}.{func.__qualname__}"
            
            with tracer.start_span(name) as span:
                span.set_attribute("function", func.__name__)
                span.set_attribute("module", func.__module__)
                
                try:
                    result = await func(*args, **kwargs)
                    span.set_status("OK")
                    return result
                except Exception as e:
                    span.set_status("ERROR", str(e))
                    span.set_attribute("error.type", type(e).__name__)
                    raise
        return wrapper
    return decorator


def measure_agent_latency(metric_name: str = None, labels: Dict = None):
    """Decorator to measure method latency."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            metrics = get_metric_collector()
            name = metric_name or f"agent.{func.__module__}.{func.__name__}.latency"
            
            start = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration_ms = (time.time() - start) * 1000
                metrics.observe(name, duration_ms, labels or {})
        return wrapper
    return decorator


# Global instance
_observability_agent: Optional[ObservabilityAgent] = None


async def get_observability_agent(event_bus: EventBus = None) -> ObservabilityAgent:
    """Get or create global observability agent."""
    global _observability_agent
    if _observability_agent is None:
        _observability_agent = ObservabilityAgent(
            AgentConfig(name="observability", interval_seconds=60)
        )
        await _observability_agent.start()
    return _observability_agent


async def create_observability_agent(config: AgentConfig = None, event_bus: EventBus = None) -> ObservabilityAgent:
    """Create and start ObservabilityAgent."""
    agent = ObservabilityAgent(config or AgentConfig(name="observability"), event_bus)
    await agent.start()
    return agent