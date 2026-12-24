"""
Circuit Breaker Agent - Rate limits, auto-pause, failure isolation.

Features:
- Per-service circuit breakers (APIs, brokers, databases)
- Configurable failure thresholds and timeouts
- Automatic pause/resume
- Fallback mechanisms
- Distributed circuit breaker state
- Real-time monitoring and alerts
"""
import asyncio
import json
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class CircuitState(str, Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, rejecting calls
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerType(str, Enum):
    API_RATE_LIMIT = "api_rate_limit"
    API_ERROR_RATE = "api_error_rate"
    API_TIMEOUT = "api_timeout"
    BROKER_CONNECTION = "broker_connection"
    DATABASE_CONNECTION = "database_connection"
    EXTERNAL_SERVICE = "external_service"
    CUSTOM = "custom"


@dataclass
class CircuitBreakerConfig:
    """Configuration for a circuit breaker."""
    name: str
    breaker_type: CircuitBreakerType
    service_name: str
    
    # Failure thresholds
    failure_threshold: int = 5          # Failures before opening
    success_threshold: int = 3          # Successes in half-open before closing
    timeout_seconds: float = 30.0       # Time before half-open
    
    # Rate limiting
    max_requests_per_second: float = 100.0
    max_requests_per_minute: float = 1000.0
    max_requests_per_hour: float = 10000.0
    
    # Error rate
    error_rate_threshold: float = 0.5   # 50% error rate opens circuit
    min_requests_for_error_rate: int = 10
    
    # Timeout
    request_timeout_seconds: float = 30.0
    
    # Behavior
    fallback_enabled: bool = True
    auto_retry: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # Alerting
    alert_on_open: bool = True
    alert_on_half_open: bool = True
    alert_on_close: bool = True


class CircuitBreakerState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class CircuitBreaker:
    """Circuit breaker instance."""
    config: CircuitBreakerConfig
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    last_state_change: datetime = field(default_factory=datetime.utcnow)
    
    # Rate limiting
    request_timestamps: deque = field(default_factory=deque)
    
    # Error rate tracking
    recent_requests: deque = field(default_factory=lambda: deque(maxlen=1000))
    
    # Metrics
    total_requests: int = 0
    total_failures: int = 0
    total_successes: int = 0
    total_rejected: int = 0
    
    # State history
    state_history: List[Dict] = field(default_factory=list)


@dataclass
class CircuitBreakerEvent:
    """Event for circuit breaker state changes."""
    id: str
    circuit_name: str
    previous_state: CircuitState
    new_state: CircuitState
    reason: str
    timestamp: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)


class CircuitBreakerAgent(BaseAgent):
    """
    Circuit Breaker Agent - Rate limits, auto-pause, failure isolation.
    
    Features:
    - Per-service circuit breakers (APIs, brokers, databases, external services)
    - Multiple failure detection modes: error rate, timeout, rate limit, consecutive failures
    - Configurable thresholds and timeouts
    - Automatic state transitions: CLOSED -> OPEN -> HALF_OPEN -> CLOSED
    - Rate limiting with sliding windows
    - Fallback mechanisms
    - Distributed state (can be shared via Redis)
    - Real-time monitoring and alerts
    - Integration with agents for automatic pause/resume
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.cb_config = config.config.get("circuit_breaker", {})
        
        # Circuit breakers
        self._circuits: Dict[str, CircuitBreaker] = {}
        
        # Event history
        self._events: List[CircuitBreakerEvent] = []
        
        # Configuration
        self.global_rate_limit = self.cb_config.get("global_rate_limit", 1000)  # req/s
        self.enable_distributed = self.cb_config.get("enable_distributed", False)
        self.redis_url = self.cb_config.get("redis_url")
        
        # Default configs for known services
        self._default_configs: Dict[str, CircuitBreakerConfig] = {}
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "total_circuits": 0,
            "open_circuits": 0,
            "half_open_circuits": 0,
            "total_rejected": 0,
        }
    
    async def _on_start(self) -> None:
        """Initialize circuit breaker agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS circuit_breakers (
                name TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                state TEXT NOT NULL,
                failure_count INTEGER DEFAULT 0,
                success_count INTEGER DEFAULT 0,
                total_requests INTEGER DEFAULT 0,
                total_failures INTEGER DEFAULT 0,
                total_successes INTEGER DEFAULT 0,
                total_rejected INTEGER DEFAULT 0,
                last_failure_time TIMESTAMP,
                last_state_change TIMESTAMP,
                state_history_json TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS circuit_breaker_events (
                id TEXT PRIMARY KEY,
                circuit_name TEXT NOT NULL,
                previous_state TEXT NOT NULL,
                new_state TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                metadata_json TEXT
            )
        """)
        self._db.commit()
        
        # Load circuits
        await self._load_circuits()
        
        # Register default circuits
        await self._register_default_circuits()
        
        # Start monitoring
        asyncio.create_task(self._monitor_loop())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Circuit Breaker Agent started - {len(self._circuits)} circuits active",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Circuit Breaker Agent stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic circuit health checks."""
        await self._check_all_circuits()
        await self._update_metrics()
    
    async def _load_circuits(self) -> None:
        """Load circuit breakers from database."""
        cursor = self._db.execute("SELECT * FROM circuit_breakers")
        for row in cursor.fetchall():
            import json
            config = CircuitBreakerConfig(**json.loads(row[1]))
            circuit = CircuitBreaker(
                config=config,
                state=CircuitState(row[2]),
                failure_count=row[3],
                success_count=row[4],
                total_requests=row[5],
                total_failures=row[5] if len(row) > 5 else 0,
                total_successes=row[6] if len(row) > 6 else 0,
                total_rejected=row[7] if len(row) > 7 else 0,
                last_failure_time=datetime.fromisoformat(row[8]) if row[8] else None,
                last_state_change=datetime.fromisoformat(row[9]) if row[9] else datetime.utcnow(),
                state_history=json.loads(row[10]) if row[10] else []
            )
            self._circuits[config.name] = circuit
    
    async def _register_default_circuits(self) -> None:
        """Register default circuit breakers for known services."""
        defaults = {
            "odds_api": CircuitBreakerConfig(
                name="odds_api",
                breaker_type=CircuitBreakerType.API_RATE_LIMIT,
                service_name="The Odds API",
                failure_threshold=5,
                success_threshold=3,
                timeout_seconds=30.0,
                max_requests_per_second=10.0,
                max_requests_per_minute=500.0,
                error_rate_threshold=0.3,
                request_timeout_seconds=15.0,
            ),
            "espn_api": CircuitBreakerConfig(
                name="espn_api",
                breaker_type=CircuitBreakerType.API_ERROR_RATE,
                service_name="ESPN API",
                failure_threshold=10,
                success_threshold=5,
                timeout_seconds=60.0,
                max_requests_per_second=20.0,
                max_requests_per_minute=1000.0,
                error_rate_threshold=0.2,
                request_timeout_seconds=30.0,
            ),
            "nflverse_api": CircuitBreakerConfig(
                name="nflverse_api",
                breaker_type=CircuitBreakerType.API_TIMEOUT,
                service_name="nflverse GitHub API",
                failure_threshold=3,
                success_threshold=2,
                timeout_seconds=120.0,
                max_requests_per_second=1.0,
                max_requests_per_minute=30.0,
                error_rate_threshold=0.5,
                request_timeout_seconds=60.0,
            ),
            "pinnacle_broker": CircuitBreakerConfig(
                name="pinnacle_broker",
                breaker_type=CircuitBreakerType.BROKER_CONNECTION,
                service_name="Pinnacle Sportsbook",
                failure_threshold=3,
                success_threshold=2,
                timeout_seconds=60.0,
                max_requests_per_second=5.0,
                max_requests_per_minute=100.0,
                error_rate_threshold=0.2,
                request_timeout_seconds=30.0,
            ),
            "betfair_broker": CircuitBreakerConfig(
                name="betfair_broker",
                breaker_type=CircuitBreakerType.BROKER_CONNECTION,
                service_name="Betfair Exchange",
                failure_threshold=3,
                success_threshold=2,
                timeout_seconds=60.0,
                max_requests_per_second=5.0,
                max_requests_per_minute=100.0,
                error_rate_threshold=0.2,
                request_timeout_seconds=30.0,
            ),
            "database": CircuitBreakerConfig(
                name="database",
                breaker_type=CircuitBreakerType.DATABASE_CONNECTION,
                service_name="SQLite Database",
                failure_threshold=10,
                success_threshold=5,
                timeout_seconds=10.0,
                max_requests_per_second=100.0,
                max_requests_per_minute=5000.0,
                error_rate_threshold=0.1,
                request_timeout_seconds=5.0,
            ),
            "action_network": CircuitBreakerConfig(
                name="action_network",
                breaker_type=CircuitBreakerType.EXTERNAL_SERVICE,
                service_name="Action Network",
                failure_threshold=5,
                success_threshold=3,
                timeout_seconds=60.0,
                max_requests_per_second=2.0,
                max_requests_per_minute=60.0,
                error_rate_threshold=0.3,
                request_timeout_seconds=20.0,
            ),
        }
        
        for name, config in defaults.items():
            if name not in self._circuits:
                await self.register_circuit(config)
    
    async def register_circuit(self, config: CircuitBreakerConfig) -> CircuitBreaker:
        """Register a new circuit breaker."""
        if config.name in self._circuits:
            return self._circuits[config.name]
        
        circuit = CircuitBreaker(config=config)
        self._circuits[config.name] = circuit
        await self._persist_circuit(circuit)
        
        if self.event_bus:
            await self.event_bus.publish("circuit.registered", {
                "name": config.name,
                "service": config.service_name,
                "type": config.breaker_type.value
            })
        
        return circuit
    
    async def _persist_circuit(self, circuit: CircuitBreaker) -> None:
        """Persist circuit breaker to database."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO circuit_breakers
               (name, config_json, state, failure_count, success_count,
                total_requests, total_failures, total_successes, total_rejected,
                last_failure_time, last_state_change, state_history_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (circuit.config.name, json.dumps(circuit.config.__dict__),
             circuit.state.value, circuit.failure_count, circuit.success_count,
             circuit.total_requests, circuit.total_failures, circuit.total_successes,
             circuit.total_rejected,
             circuit.last_failure_time.isoformat() if circuit.last_failure_time else None,
             circuit.last_state_change.isoformat(),
             json.dumps(circuit.state_history, default=str))
        )
        self._db.commit()
    
    def call(self, circuit_name: str, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection."""
        circuit = self._circuits.get(circuit_name)
        if not circuit:
            # No circuit, execute directly
            return func(*args, **kwargs)
        
        # Check if we can proceed
        if not self._can_execute(circuit):
            circuit.total_rejected += 1
            self.metrics["total_rejected"] += 1
            raise CircuitBreakerOpenError(f"Circuit {circuit_name} is OPEN")
        
        # Check rate limits
        if not self._check_rate_limits(circuit):
            circuit.total_rejected += 1
            self.metrics["total_rejected"] += 1
            raise RateLimitExceededError(f"Rate limit exceeded for {circuit_name}")
        
        # Execute with timeout
        circuit.total_requests += 1
        circuit.recent_requests.append({
            "timestamp": datetime.utcnow(),
            "success": None  # Will be updated
        })
        
        start_time = time.time()
        try:
            # In production, would use asyncio.wait_for with timeout
            result = func(*args, **kwargs)
            
            # Success
            elapsed = time.time() - start_time
            if elapsed > circuit.config.request_timeout_seconds:
                self._record_failure(circuit, "timeout")
                raise TimeoutError(f"Request to {circuit.config.service_name} timed out")
            
            self._record_success(circuit)
            return result
            
        except Exception as e:
            self._record_failure(circuit, str(e))
            raise
    
    async def acall(self, circuit_name: str, func: Callable, *args, **kwargs) -> Any:
        """Execute async function with circuit breaker protection."""
        circuit = self._circuits.get(circuit_name)
        if not circuit:
            return await func(*args, **kwargs)
        
        if not self._can_execute(circuit):
            circuit.total_rejected += 1
            self.metrics["total_rejected"] += 1
            raise CircuitBreakerOpenError(f"Circuit {circuit_name} is OPEN")
        
        if not self._check_rate_limits(circuit):
            circuit.total_rejected += 1
            self.metrics["total_rejected"] += 1
            raise RateLimitExceededError(f"Rate limit exceeded for {circuit_name}")
        
        circuit.total_requests += 1
        circuit.recent_requests.append({
            "timestamp": datetime.utcnow(),
            "success": None
        })
        
        start_time = time.time()
        try:
            result = await asyncio.wait_for(
                func(*args, **kwargs),
                timeout=circuit.config.request_timeout_seconds
            )
            
            elapsed = time.time() - start_time
            if elapsed > circuit.config.request_timeout_seconds:
                self._record_failure(circuit, "timeout")
                raise TimeoutError(f"Request to {circuit.config.service_name} timed out")
            
            self._record_success(circuit)
            return result
            
        except asyncio.TimeoutError:
            self._record_failure(circuit, "timeout")
            raise TimeoutError(f"Request to {circuit.config.service_name} timed out")
        except Exception as e:
            self._record_failure(circuit, str(e))
            raise
    
    def _can_execute(self, circuit: CircuitBreaker) -> bool:
        """Check if circuit allows execution."""
        if circuit.state == CircuitState.CLOSED:
            return True
        
        if circuit.state == CircuitState.OPEN:
            # Check if timeout has passed to transition to half-open
            if circuit.last_failure_time:
                elapsed = (datetime.utcnow() - circuit.last_failure_time).total_seconds()
                if elapsed >= circuit.config.timeout_seconds:
                    self._transition_to_half_open(circuit)
                    return True
            return False
        
        if circuit.state == CircuitState.HALF_OPEN:
            return True
        
        return False
    
    def _check_rate_limits(self, circuit: CircuitBreaker) -> bool:
        """Check if request is within rate limits."""
        now = datetime.utcnow()
        config = circuit.config
        
        # Clean old timestamps
        cutoff = now - timedelta(seconds=3600)  # 1 hour window
        circuit.request_timestamps = deque(
            [ts for ts in circuit.request_timestamps if ts > cutoff],
            maxlen=10000
        )
        
        # Check per-second limit
        recent_second = sum(1 for ts in circuit.request_timestamps 
                           if (now - ts).total_seconds() < 1)
        if recent_second >= config.max_requests_per_second:
            return False
        
        # Check per-minute limit
        recent_minute = sum(1 for ts in circuit.request_timestamps 
                           if (now - ts).total_seconds() < 60)
        if recent_minute >= config.max_requests_per_minute:
            return False
        
        # Check per-hour limit
        recent_hour = len(circuit.request_timestamps)
        if recent_hour >= config.max_requests_per_hour:
            return False
        
        # Add current request
        circuit.request_timestamps.append(now)
        return True
    
    def _record_success(self, circuit: CircuitBreaker) -> None:
        """Record successful request."""
        circuit.total_successes += 1
        circuit.failure_count = 0  # Reset consecutive failures
        
        # Update recent requests
        if circuit.recent_requests:
            circuit.recent_requests[-1]["success"] = True
        
        # Handle half-open state
        if circuit.state == CircuitState.HALF_OPEN:
            circuit.success_count += 1
            if circuit.success_count >= circuit.config.success_threshold:
                self._transition_to_closed(circuit)
    
    def _record_failure(self, circuit: CircuitBreaker, error: str) -> None:
        """Record failed request."""
        circuit.total_failures += 1
        circuit.failure_count += 1
        circuit.last_failure_time = datetime.utcnow()
        
        # Update recent requests
        if circuit.recent_requests:
            circuit.recent_requests[-1]["success"] = False
            circuit.recent_requests[-1]["error"] = error
        
        # Check error rate
        self._check_error_rate(circuit)
        
        # Check consecutive failures
        if circuit.state == CircuitState.CLOSED:
            if circuit.failure_count >= circuit.config.failure_threshold:
                self._transition_to_open(circuit, f"Consecutive failures: {circuit.failure_count}")
        
        elif circuit.state == CircuitState.HALF_OPEN:
            # Any failure in half-open returns to open
            self._transition_to_open(circuit, f"Failure in half-open: {error}")
    
    def _check_error_rate(self, circuit: CircuitBreaker) -> None:
        """Check if error rate exceeds threshold."""
        if len(circuit.recent_requests) < circuit.config.min_requests_for_error_rate:
            return
        
        recent = list(circuit.recent_requests)[-circuit.config.min_requests_for_error_rate:]
        failures = sum(1 for r in recent if r.get("success") is False)
        error_rate = failures / len(recent)
        
        if error_rate >= circuit.config.error_rate_threshold:
            if circuit.state == CircuitState.CLOSED:
                self._transition_to_open(circuit, f"Error rate {error_rate:.1%} exceeds threshold")
    
    def _transition_to_open(self, circuit: CircuitBreaker, reason: str) -> None:
        """Transition circuit to OPEN state."""
        previous_state = circuit.state
        circuit.state = CircuitState.OPEN
        circuit.last_state_change = datetime.utcnow()
        circuit.state_history.append({
            "from": previous_state.value,
            "to": CircuitState.OPEN.value,
            "reason": reason,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self._record_event(circuit.config.name, previous_state, CircuitState.OPEN, reason)
        self._persist_circuit(circuit)
        
        if circuit.config.alert_on_open:
            send_agent_alert(
                self.config.name, "circuit_open",
                f"Circuit OPEN: {circuit.config.name} ({circuit.config.service_name}) - {reason}",
                priority=1
            )
        
        # Publish event
        if self.event_bus:
            asyncio.create_task(self.event_bus.publish("circuit.opened", {
                "name": circuit.config.name,
                "service": circuit.config.service_name,
                "reason": reason
            }))
    
    def _transition_to_half_open(self, circuit: CircuitBreaker) -> None:
        """Transition circuit to HALF_OPEN state."""
        previous_state = circuit.state
        circuit.state = CircuitState.HALF_OPEN
        circuit.success_count = 0
        circuit.last_state_change = datetime.utcnow()
        circuit.state_history.append({
            "from": previous_state.value,
            "to": CircuitState.HALF_OPEN.value,
            "reason": "Timeout elapsed, testing service",
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self._record_event(circuit.config.name, previous_state, CircuitState.HALF_OPEN, 
                          "Timeout elapsed, testing service")
        self._persist_circuit(circuit)
        
        if circuit.config.alert_on_half_open:
            send_agent_alert(
                self.config.name, "circuit_half_open",
                f"Circuit HALF_OPEN: {circuit.config.name} ({circuit.config.service_name}) - Testing recovery",
                priority=2
            )
    
    def _transition_to_closed(self, circuit: CircuitBreaker) -> None:
        """Transition circuit to CLOSED state."""
        previous_state = circuit.state
        circuit.state = CircuitState.CLOSED
        circuit.failure_count = 0
        circuit.success_count = 0
        circuit.last_state_change = datetime.utcnow()
        circuit.state_history.append({
            "from": previous_state.value,
            "to": CircuitState.CLOSED.value,
            "reason": "Service recovered",
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self._record_event(circuit.config.name, previous_state, CircuitState.CLOSED, 
                          "Service recovered")
        self._persist_circuit(circuit)
        
        if circuit.config.alert_on_close:
            send_agent_alert(
                self.config.name, "circuit_closed",
                f"Circuit CLOSED: {circuit.config.name} ({circuit.config.service_name}) - Service recovered",
                priority=2
            )
    
    def _record_event(self, circuit_name: str, previous_state: CircuitState, 
                     new_state: CircuitState, reason: str) -> None:
        """Record circuit breaker event."""
        event = CircuitBreakerEvent(
            id=f"cbe_{uuid.uuid4().hex[:12]}",
            circuit_name=circuit_name,
            previous_state=previous_state,
            new_state=new_state,
            reason=reason,
            timestamp=datetime.utcnow()
        )
        
        self._events.append(event)
        
        # Persist
        import json
        self._db.execute(
            """INSERT INTO circuit_breaker_events
               (id, circuit_name, previous_state, new_state, reason, timestamp, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event.id, event.circuit_name, event.previous_state.value,
             event.new_state.value, event.reason, event.timestamp.isoformat(),
             json.dumps(event.metadata))
        )
        self._db.commit()
    
    async def _monitor_loop(self) -> None:
        """Monitor all circuits periodically."""
        while self.state.value == "running":
            await asyncio.sleep(10)
            await self._check_all_circuits()
    
    async def _check_all_circuits(self) -> None:
        """Check all circuits for state transitions."""
        for circuit in self._circuits.values():
            # Check if open circuit should transition to half-open
            if circuit.state == CircuitState.OPEN and circuit.last_failure_time:
                elapsed = (datetime.utcnow() - circuit.last_failure_time).total_seconds()
                if elapsed >= circuit.config.timeout_seconds:
                    self._transition_to_half_open(circuit)
    
    async def _update_metrics(self) -> None:
        """Update metrics."""
        self.metrics["total_circuits"] = len(self._circuits)
        self.metrics["open_circuits"] = sum(1 for c in self._circuits.values() 
                                           if c.state == CircuitState.OPEN)
        self.metrics["half_open_circuits"] = sum(1 for c in self._circuits.values() 
                                                if c.state == CircuitState.HALF_OPEN)
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_circuit(self, name: str) -> Optional[CircuitBreaker]:
        """Get circuit breaker by name."""
        return self._circuits.get(name)
    
    def get_all_circuits(self) -> List[CircuitBreaker]:
        """Get all circuit breakers."""
        return list(self._circuits.values())
    
    def get_circuit_state(self, name: str) -> Optional[Dict]:
        """Get circuit state summary."""
        circuit = self._circuits.get(name)
        if not circuit:
            return None
        
        return {
            "name": circuit.config.name,
            "service": circuit.config.service_name,
            "type": circuit.config.breaker_type.value,
            "state": circuit.state.value,
            "failure_count": circuit.failure_count,
            "success_count": circuit.success_count,
            "total_requests": circuit.total_requests,
            "total_failures": circuit.total_failures,
            "total_successes": circuit.total_successes,
            "total_rejected": circuit.total_rejected,
            "error_rate": circuit.total_failures / max(circuit.total_requests, 1),
            "last_failure": circuit.last_failure_time.isoformat() if circuit.last_failure_time else None,
            "last_state_change": circuit.last_state_change.isoformat(),
        }
    
    def get_all_states(self) -> List[Dict]:
        """Get all circuit states."""
        return [self.get_circuit_state(name) for name in self._circuits.keys()]
    
    def get_open_circuits(self) -> List[CircuitBreaker]:
        """Get all open circuits."""
        return [c for c in self._circuits.values() if c.state == CircuitState.OPEN]
    
    def get_unhealthy_services(self) -> List[str]:
        """Get services with open or half-open circuits."""
        return [c.config.name for c in self._circuits.values() 
                if c.state in [CircuitState.OPEN, CircuitState.HALF_OPEN]]
    
    def force_open(self, name: str, reason: str = "Manual override") -> bool:
        """Force circuit open."""
        circuit = self._circuits.get(name)
        if circuit:
            self._transition_to_open(circuit, reason)
            return True
        return False
    
    def force_close(self, name: str, reason: str = "Manual override") -> bool:
        """Force circuit closed."""
        circuit = self._circuits.get(name)
        if circuit:
            self._transition_to_closed(circuit)
            return True
        return False
    
    def reset_circuit(self, name: str) -> bool:
        """Reset circuit to initial state."""
        circuit = self._circuits.get(name)
        if circuit:
            circuit.state = CircuitState.CLOSED
            circuit.failure_count = 0
            circuit.success_count = 0
            circuit.last_state_change = datetime.utcnow()
            circuit.last_failure_time = None
            circuit.failure_count = 0
            self._persist_circuit(circuit)
            return True
        return False
    
    def get_metrics(self) -> Dict[str, int]:
        """Get agent metrics."""
        return self.metrics.copy()


# ============================================================
# Exceptions
# ============================================================

class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open."""
    pass


class RateLimitExceededError(Exception):
    """Raised when rate limit is exceeded."""
    pass


# ============================================================
# Convenience
# ============================================================

async def create_circuit_breaker_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> CircuitBreakerAgent:
    """Create and start circuit breaker agent."""
    agent_config = AgentConfig(
        name="circuit_breaker",
        interval_seconds=10,
        config=config or {}
    )
    agent = CircuitBreakerAgent(agent_config, event_bus)
    await agent.start()
    return agent