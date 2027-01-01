"""
SLO/SLI Definitions and Alerting - Service Level Objectives and Indicators.
"""
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from abc import ABC, abstractmethod
import asyncio


class SLOType(str, Enum):
    """Type of SLO."""
    AVAILABILITY = "availability"
    LATENCY = "latency"
    ERROR_RATE = "error_rate"
    THROUGHPUT = "throughput"
    CUSTOM = "custom"


class SLIType(str, Enum):
    """Type of SLI."""
    RATIO = "ratio"          # good / total
    LATENCY = "latency"      # percentile threshold
    COUNT = "count"          # count threshold
    RATE = "rate"            # rate per time


class SLOStatus(str, Enum):
    """SLO status."""
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    EXHAUSTED = "exhausted"


class BurnRate(str, Enum):
    """Error budget burn rate."""
    NORMAL = "normal"
    FAST = "fast"
    CRITICAL = "critical"


@dataclass
class SLI:
    """Service Level Indicator definition."""
    name: str
    description: str
    sli_type: SLIType
    
    # For ratio SLI
    good_query: str = ""
    total_query: str = ""
    
    # For latency SLI
    latency_query: str = ""
    threshold_ms: float = 0.0
    
    # For count/rate SLI
    count_query: str = ""
    threshold: float = 0.0
    window_seconds: int = 300
    
    # Labels
    labels: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "sli_type": self.sli_type.value,
            "good_query": self.good_query,
            "total_query": self.total_query,
            "latency_query": self.latency_query,
            "threshold_ms": self.threshold_ms,
            "count_query": self.count_query,
            "threshold": self.threshold,
            "window_seconds": self.window_seconds,
            "labels": self.labels,
        }


@dataclass
class SLO:
    """Service Level Objective."""
    name: str
    description: str
    sli: SLI
    target: float  # 0.999 for 99.9%
    
    # Time window
    window: str = "30d"  # 30d, 7d, 1h, etc.
    
    # Alerting
    alert_on_budget_exhaustion: bool = True
    alert_on_burn_rate: bool = True
    alert_channels: List[str] = field(default_factory=list)
    
    # Error budget policy
    error_budget_policy: str = "alert_only"  # alert_only, page, auto_rollback
    
    # Metadata
    owner: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def error_budget(self) -> float:
        """Error budget as fraction (1 - target)."""
        return 1.0 - self.target
    
    @property
    def error_budget_percentage(self) -> float:
        """Error budget as percentage."""
        return (1.0 - self.target) * 100
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "sli": self.sli.to_dict(),
            "target": self.target,
            "window": self.window,
            "error_budget_percentage": self.error_budget_percentage,
            "owner": self.owner,
            "tags": self.tags,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class SLOBudget:
    """Error budget tracking."""
    slo_name: str
    total_budget: float  # Total error budget for window
    consumed_budget: float  # Consumed error budget
    remaining_budget: float
    consumption_rate: float  # Per hour
    projected_exhaustion: Optional[datetime] = None
    burn_rate: str = "normal"  # normal, fast, critical
    status: SLOStatus = SLOStatus.HEALTHY
    last_updated: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def remaining_percentage(self) -> float:
        if self.total_budget <= 0:
            return 100.0
        return (self.remaining_budget / self.total_budget) * 100
    
    def to_dict(self) -> Dict:
        return {
            "slo_name": self.slo_name,
            "total_budget": self.total_budget,
            "consumed_budget": self.consumed_budget,
            "remaining_budget": self.remaining_budget,
            "remaining_percentage": self.remaining_percentage,
            "consumption_rate": self.consumption_rate,
            "projected_exhaustion": self.projected_exhaustion.isoformat() if self.projected_exhaustion else None,
            "burn_rate": self.burn_rate,
            "status": self.status.value,
            "last_updated": self.last_updated.isoformat(),
        }


class SLIEvaluator:
    """Evaluates SLIs from metrics data."""
    
    def __init__(self, metrics_collector):
        self.metrics_collector = metrics_collector
    
    async def evaluate(self, sli: SLI, window_start: datetime, window_end: datetime) -> float:
        """Evaluate SLI value for time window."""
        if sli.sli_type == SLIType.RATIO:
            return await self._evaluate_ratio(sli, window_start, window_end)
        elif sli.sli_type == SLIType.LATENCY:
            return await self._evaluate_latency(sli, window_start, window_end)
        elif sli.sli_type == SLIType.COUNT:
            return await self._evaluate_count(sli, window_start, window_end)
        elif sli.sli_type == SLIType.RATE:
            return await self._evaluate_rate(sli, window_start, window_end)
        return 0.0
    
    async def _evaluate_ratio(self, sli: SLI, start: datetime, end: datetime) -> float:
        """Evaluate ratio SLI (good/total)."""
        # Would query metrics for good and total
        # Simplified implementation
        good = await self._query_metric(sli.good_query)
        total = await self._query_metric(sli.total_query)
        if total == 0:
            return 1.0
        return good / total
    
    async def _evaluate_latency(self, sli: SLI, start: datetime, end: datetime) -> float:
        """Evaluate latency SLI (percentile within threshold)."""
        # Would query histogram and calculate percentile
        return 0.99  # Placeholder
    
    async def _evaluate_count(self, sli: SLI, start: datetime, end: datetime) -> float:
        """Evaluate count SLI."""
        count = await self._query_metric(sli.count_query)
        return 1.0 if count <= sli.threshold else 0.0
    
    async def _evaluate_rate(self, sli: SLI, start: datetime, end: datetime) -> float:
        """Evaluate rate SLI."""
        count = await self._query_metric(sli.count_query)
        window_hours = (sli.window_seconds / 3600)
        rate = count / max(window_hours, 1)
        return 1.0 if rate <= sli.threshold else 0.0
    
    async def _query_metric(self, query: str) -> float:
        """Query metric from collector."""
        # Would query metrics collector
        return 100.0  # Placeholder


class SLOBudgetTracker:
    """Tracks error budget consumption for SLOs."""
    
    def __init__(self):
        self._budgets: Dict[str, SLOBudget] = {}
        self._slo_definitions: Dict[str, SLO] = {}
        self._last_evaluation: Dict[str, datetime] = {}
        self._running = False
    
    def register_slo(self, slo: SLO) -> None:
        """Register an SLO for tracking."""
        self._slo_definitions[slo.name] = slo
        self._budgets[slo.name] = SLOBudget(
            slo_name=slo.name,
            total_budget=self._calculate_total_budget(slo),
            consumed_budget=0.0,
            remaining_budget=self._calculate_total_budget(slo),
            consumption_rate=0.0,
        )
    
    def _calculate_total_budget(self, slo: SLO) -> float:
        """Calculate total error budget for SLO window."""
        # Convert window to seconds
        window_seconds = self._parse_window(slo.window)
        # Error budget = window_seconds * (1 - target)
        return window_seconds * (1.0 - slo.target)
    
    def _parse_window(self, window: str) -> int:
        """Parse window string to seconds."""
        window = window.lower()
        if window.endswith('s'):
            return int(window[:-1])
        elif window.endswith('m'):
            return int(window[:-1]) * 60
        elif window.endswith('h'):
            return int(window[:-1]) * 3600
        elif window.endswith('d'):
            return int(window[:-1]) * 86400
        elif window.endswith('w'):
            return int(window[:-1]) * 604800
        return 2592000  # 30 days default
    
    async def update_budget(self, slo_name: str, sli_value: float, timestamp: datetime = None) -> SLOBudget:
        """Update error budget based on SLI value."""
        if slo_name not in self._budgets:
            return None
        
        budget = self._budgets[slo_name]
        slo = self._slo_definitions.get(slo_name)
        if not slo:
            return budget
        
        # Calculate error rate for this evaluation
        error_rate = 1.0 - sli_value
        window_seconds = self._parse_window(self._slo_definitions[slo_name].window)
        
        # Consumption since last evaluation
        time_since_last = (datetime.utcnow() - self._last_evaluation.get(slo_name, datetime.utcnow())).total_seconds()
        if time_since_last <= 0:
            time_since_last = 3600  # Default 1 hour
        
        # Consumption = error_rate * time_elapsed
        consumption = (1.0 - sli_value) * time_since_last
        
        budget = self._budgets[slo_name]
        budget.consumed_budget += consumption
        budget.remaining_budget = max(0, budget.total_budget - budget.consumed_budget)
        budget.consumption_rate = budget.consumed_budget / max(1, (datetime.utcnow() - self._get_slo_start(slo_name)).total_seconds() / 3600)
        
        # Project exhaustion
        if budget.consumption_rate > 0:
            hours_remaining = budget.remaining_budget / budget.consumption_rate
            budget.projected_exhaustion = datetime.utcnow() + timedelta(hours=hours_remaining)
        
        # Determine burn rate
        target_rate = (1.0 - self._slo_definitions[slo_name].target) / (self._parse_window(self._slo_definitions[slo_name].window) / 3600)
        actual_rate = budget.consumption_rate
        if actual_rate > target_rate * 10:
            budget.burn_rate = "critical"
        elif actual_rate > target_rate * 2:
            budget.burn_rate = "fast"
        else:
            budget.burn_rate = "normal"
        
        # Update status
        if budget.remaining_percentage <= 0:
            budget.status = SLOStatus.EXHAUSTED
        elif budget.remaining_percentage <= 10:
            budget.status = SLOStatus.CRITICAL
        elif budget.remaining_percentage <= 25:
            budget.status = SLOStatus.WARNING
        else:
            budget.status = SLOStatus.HEALTHY
        
        budget.last_updated = datetime.utcnow()
        self._last_evaluation[slo_name] = datetime.utcnow()
        
        return self._budgets[slo_name]
    
    def _get_slo_start(self, slo_name: str) -> datetime:
        """Get SLO window start time."""
        slo = self._slo_definitions.get(slo_name)
        if not slo:
            return datetime.utcnow()
        window_seconds = self._parse_window(slo.window)
        return datetime.utcnow() - timedelta(seconds=window_seconds)
    
    def get_budget(self, slo_name: str) -> Optional[SLOBudget]:
        """Get current budget for SLO."""
        return self._budgets.get(slo_name)
    
    def get_all_budgets(self) -> Dict[str, SLOBudget]:
        return self._budgets.copy()
    
    def get_status_summary(self) -> Dict:
        """Get status summary for all SLOs."""
        summary = {
            "total_slos": len(self._slo_definitions),
            "healthy": 0,
            "warning": 0,
            "critical": 0,
            "exhausted": 0,
            "budgets": {},
        }
        
        for name, budget in self._budgets.items():
            summary[budget.status.value] += 1
            summary["budgets"][slo_name] = budget.to_dict()
        
        return summary


class AlertRule:
    """Alert rule for SLO violations."""
    
    def __init__(self, 
                 name: str,
                 condition: Callable[[SLOBudget], bool],
                 severity: str,
                 message: str,
                 channels: List[str] = None,
                 cooldown_minutes: int = 60):
        self.name = name
        self.condition = condition
        self.severity = severity
        self.message = message
        self.channels = channels or []
        self.cooldown_minutes = cooldown_minutes
        self.last_fired: Optional[datetime] = None
    
    def should_fire(self, budget: SLOBudget) -> bool:
        if not self.condition(self):
            return False
        
        # Check cooldown
        if self.last_fired and (datetime.utcnow() - self.last_fired).total_seconds() < self.cooldown_minutes * 60:
            return False
        
        return True
    
    def fire(self, budget: SLOBudget) -> dict:
        self.last_fired = datetime.utcnow()
        return {
            "rule": self.name,
            "severity": self.severity,
            "message": self.message.format(
                slo_name=self.slo_name,
                remaining_pct=budget.remaining_percentage,
                burn_rate=budget.burn_rate,
            ),
            "channels": self.channels,
        }


class SLOAlertManager:
    """Manages SLO alerts."""
    
    def __init__(self):
        self._rules: List = []
        self._active_alerts: Dict[str, List] = defaultdict(list)
        self._alert_history: List = []
        self._handlers: List[Callable] = []
    
    def add_rule(self, rule: AlertRule) -> None:
        self._rules.append(rule)
    
    def add_handler(self, handler: Callable) -> None:
        self._handlers.append(handler)
    
    async def evaluate(self, budget: SLOBudget) -> List[Dict]:
        """Evaluate alert rules for a budget."""
        fired_alerts = []
        
        for rule in self._rules:
            try:
                if rule.condition(budget):
                    alert = rule.fire(self)
                    fired_alerts.append(alert)
                    
                    # Call handlers
                    for handler in self._handlers:
                        try:
                            await handler(alert)
                        except Exception as e:
                            print(f"Alert handler error: {e}")
            except Exception as e:
                print(f"Error evaluating rule {rule.name}: {e}")
        
        return fired_alerts
    
    def add_handler(self, handler: Callable) -> None:
        self._handlers.append(handler)
    
    def get_active_alerts(self, slo_name: str = None) -> List[Dict]:
        if slo_name:
            return self._active_alerts.get(slo_name, [])
        return [alert for alerts in self._active_alerts.values() for alert in alerts]
    
    def add_rule(self, rule) -> None:
        self._rules.append(rule)


# Convenience functions for common SLOs
def create_availability_slo(name: str, target: float = 0.999, window: str = "30d", 
                           owner: str = "") -> SLO:
    """Create availability SLO."""
    sli = SLI(
        name=f"{name}_availability",
        description="Request success rate",
        sli_type=SLIType.RATIO,
        good_query="http_requests_total{status=~'2..'}",
        total_query="http_requests_total",
    )
    return SLO(
        name=name,
        description=f"Availability for {name}",
        sli=sli,
        target=target,
        window=window,
        owner=owner,
    )


def create_latency_slo(name: str, target: float = 0.95, threshold_ms: float = 200,
                      window: str = "30d", owner: str = "") -> SLO:
    """Create latency SLO."""
    sli = SLI(
        name=f"{name}_latency",
        description=f"Latency for {name}",
        sli_type=SLIType.LATENCY,
        latency_query="http_request_duration_seconds",
        threshold_ms=threshold_ms,
    )
    return SLO(
        name=name,
        description=f"Latency SLO for {name}",
        sli=sli,
        target=target,
        window=window,
        owner=owner,
    )


def create_error_rate_slo(name: str, target: float = 0.999, window: str = "30d",
                         owner: str = "") -> SLO:
    """Create error rate SLO (inverse of error rate)."""
    sli = SLI(
        name=f"{name}_error_rate",
        description=f"Error rate for {name}",
        sli_type=SLIType.RATIO,
        good_query="http_requests_total{status!~'5..'}",
        total_query="http_requests_total",
    )
    return SLO(
        name=name,
        description=f"Error rate SLO for {name}",
        sli=sli,
        target=target,
        window=window,
        owner=owner,
    )


# Convenience
async def create_slo_tracker() -> SLOBudgetTracker:
    """Create SLO budget tracker."""
    return SLOBudgetTracker()


async def create_sli_evaluator(metrics_collector) -> SLIEvaluator:
    """Create SLI evaluator."""
    return SLIEvaluator(metrics_collector)


async def create_alert_manager() -> SLOAlertManager:
    """Create alert manager."""
    return SLOAlertManager()