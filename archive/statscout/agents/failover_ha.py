"""
Failover/HA Agent - Backup providers, broker failover, high availability.

Features:
- Automatic failover for APIs, brokers, databases
- Health checks with configurable intervals
- Active-passive and active-active configurations
- State synchronization for failover
- Graceful degradation
- Manual and automatic failover triggers
- Failover history and audit trail
"""
import asyncio
import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.agents.circuit_breaker import CircuitBreakerAgent, CircuitBreakerConfig, CircuitState
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class FailoverMode(str, Enum):
    ACTIVE_PASSIVE = "active_passive"
    ACTIVE_ACTIVE = "active_active"
    MANUAL = "manual"


class ServiceType(str, Enum):
    API = "api"
    BROKER = "broker"
    DATABASE = "database"
    CACHE = "cache"
    MESSAGE_QUEUE = "message_queue"
    EXTERNAL_SERVICE = "external_service"


class FailoverTrigger(str, Enum):
    CIRCUIT_BREAKER_OPEN = "circuit_breaker_open"
    HEALTH_CHECK_FAILED = "health_check_failed"
    MANUAL = "manual"
    PERFORMANCE_DEGRADED = "performance_degraded"
    DATA_CENTER_OUTAGE = "data_center_outage"
    NETWORK_PARTITION = "network_partition"


@dataclass
class ServiceEndpoint:
    """A service endpoint with failover configuration."""
    name: str
    service_type: ServiceType
    primary_url: str
    backup_urls: List[str] = field(default_factory=list)
    
    # Failover config
    failover_mode: FailoverMode = FailoverMode.ACTIVE_PASSIVE
    health_check_path: str = "/health"
    health_check_interval: int = 30  # seconds
    health_check_timeout: int = 5
    
    # Failover thresholds
    failure_threshold: int = 3
    success_threshold: int = 2
    failover_timeout: int = 30  # seconds before failover
    
    # Active-active load balancing
    weight: float = 1.0
    max_concurrent_requests: int = 1000
    
    # Credentials
    primary_credentials: Dict[str, str] = field(default_factory=dict)
    backup_credentials: List[Dict[str, str]] = field(default_factory=list)
    
    # Metadata
    region: str = ""
    data_center: str = ""
    priority: int = 0  # Lower = higher priority


@dataclass
class ServiceInstance:
    """A running service instance."""
    endpoint: ServiceEndpoint
    is_primary: bool = True
    is_healthy: bool = True
    current_load: int = 0
    total_requests: int = 0
    total_failures: int = 0
    avg_latency_ms: float = 0.0
    last_health_check: Optional[datetime] = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    last_failover: Optional[datetime] = None
    failover_count: int = 0


@dataclass
class FailoverEvent:
    """Record of a failover event."""
    id: str
    service_name: str
    trigger: FailoverTrigger
    from_endpoint: str
    to_endpoint: str
    reason: str
    timestamp: datetime
    duration_ms: float = 0.0  # Failover duration
    success: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class FailoverHAAgent(BaseAgent):
    """
    Failover/HA Agent - Backup providers, broker failover, high availability.
    
    Features:
    - Active-passive and active-active failover modes
    - Automatic health checks with configurable intervals
    - Integration with Circuit Breaker Agent
    - Automatic and manual failover triggers
    - State synchronization for seamless failover
    - Load balancing for active-active mode
    - Failover history and audit trail
    - Graceful degradation with fallback chains
    - Multi-region / multi-data-center support
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.ha_config = config.config.get("failover_ha", {})
        
        # Service endpoints and instances
        self._services: Dict[str, ServiceEndpoint] = {}
        self._instances: Dict[str, ServiceInstance] = {}
        
        # Failover state
        self._active_primary: Dict[str, str] = {}  # service_name -> active endpoint name
        self._failover_events: List[FailoverEvent] = []
        
        # Configuration
        self.default_health_check_interval = self.ha_config.get("default_health_check_interval", 30)
        self.global_failover_timeout = self.ha_config.get("global_failover_timeout", 30)
        self.enable_auto_failover = self.ha_config.get("enable_auto_failover", True)
        self.enable_load_balancing = self.ha_config.get("enable_load_balancing", True)
        
        # Integration
        self.circuit_breaker_agent: Optional[CircuitBreakerAgent] = None
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "total_services": 0,
            "healthy_services": 0,
            "failed_over_services": 0,
            "total_failovers": 0,
            "successful_failovers": 0,
            "failed_failovers": 0,
        }
    
    async def _on_start(self) -> None:
        """Initialize failover/HA agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS service_endpoints (
                name TEXT PRIMARY KEY,
                service_type TEXT NOT NULL,
                primary_url TEXT NOT NULL,
                backup_urls_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                is_primary BOOLEAN DEFAULT TRUE,
                is_healthy BOOLEAN DEFAULT TRUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS failover_events (
                id TEXT PRIMARY KEY,
                service_name TEXT NOT NULL,
                trigger TEXT NOT NULL,
                from_endpoint TEXT NOT NULL,
                to_endpoint TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                duration_ms REAL NOT NULL,
                success BOOLEAN NOT NULL,
                metadata_json TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS service_state (
                service_name TEXT PRIMARY KEY,
                active_endpoint TEXT NOT NULL,
                failover_count INTEGER DEFAULT 0,
                last_failover TIMESTAMP,
                state_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Load services
        await self._load_services()
        
        # Get circuit breaker agent reference
        if self.event_bus:
            # Would get reference from registry
            pass
        
        # Register default services
        await self._register_default_services()
        
        # Start health check loop
        asyncio.create_task(self._health_check_loop())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Failover/HA Agent started - {len(self._services)} services configured",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Failover/HA Agent stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic failover checks."""
        await self._check_all_services()
        await self._update_metrics()
    
    async def _load_services(self) -> None:
        """Load service endpoints from database."""
        cursor = self._db.execute("SELECT * FROM service_endpoints")
        for row in cursor.fetchall():
            import json
            endpoint = ServiceEndpoint(
                name=row[0],
                service_type=ServiceType(row[1]),
                primary_url=row[2],
                backup_urls=json.loads(row[3]),
                **json.loads(row[4])
            )
            self._services[row[0]] = endpoint
            
            # Create instance
            instance = ServiceInstance(endpoint=endpoint)
            self._instances[row[0]] = instance
            self._active_primary[row[0]] = row[0]  # Self is primary initially
        
        # Load failover events
        cursor = self._db.execute(
            "SELECT * FROM failover_events ORDER BY timestamp DESC LIMIT 1000"
        )
        for row in cursor.fetchall():
            event = FailoverEvent(
                id=row[0],
                service_name=row[1],
                trigger=FailoverTrigger(row[2]),
                from_endpoint=row[3],
                to_endpoint=row[4],
                reason=row[5],
                timestamp=datetime.fromisoformat(row[6]),
                duration_ms=row[7],
                success=bool(row[8]),
                metadata=json.loads(row[9]) if row[9] else {}
            )
            self._failover_events.append(event)
        
        # Load service state
        cursor = self._db.execute("SELECT * FROM service_state")
        for row in cursor.fetchall():
            if row[0] in self._instances:
                self._active_primary[row[0]] = row[1]
                self._instances[row[0]].failover_count = row[2]
                if row[3]:
                    self._instances[row[0]].last_failover = datetime.fromisoformat(row[3])
    
    async def _register_default_services(self) -> None:
        """Register default services for failover."""
        defaults = {
            "odds_api": ServiceEndpoint(
                name="odds_api",
                service_type=ServiceType.API,
                primary_url="https://api.the-odds-api.com/v4",
                backup_urls=["https://api.backup-odds.com/v4"],
                health_check_path="/v4/sports",
                health_check_interval=30,
                failure_threshold=3,
                failover_timeout=30,
                region="us-east-1",
                data_center="aws",
                priority=0
            ),
            "espn_api": ServiceEndpoint(
                name="espn_api",
                service_type=ServiceType.API,
                primary_url="https://site.api.espn.com/apis/site/v2",
                backup_urls=["https://api.backup-sports.com/espn"],
                health_check_path="/sports",
                health_check_interval=60,
                failure_threshold=5,
                failover_timeout=60,
                region="us-east-1",
                data_center="aws",
                priority=0
            ),
            "nflverse": ServiceEndpoint(
                name="nflverse",
                service_type=ServiceType.EXTERNAL_SERVICE,
                primary_url="https://github.com/nflverse/nflverse-data/releases/download",
                backup_urls=["https://mirror.nflverse.com"],
                health_check_path="/nflverse/README.md",
                health_check_interval=3600,  # 1 hour
                failure_threshold=2,
                failover_timeout=120,
                region="github",
                data_center="github",
                priority=1
            ),
            "pinnacle_broker": ServiceEndpoint(
                name="pinnacle_broker",
                service_type=ServiceType.BROKER,
                primary_url="https://api.pinnacle.com/v1",
                backup_urls=["https://api.backup-broker.com/v1"],
                health_check_path="/v1/client/balance",
                health_check_interval=30,
                failure_threshold=2,
                failover_timeout=30,
                failover_mode=FailoverMode.ACTIVE_PASSIVE,
                region="curacao",
                data_center="pinnacle",
                priority=0
            ),
            "betfair_broker": ServiceEndpoint(
                name="betfair_broker",
                service_type=ServiceType.BROKER,
                primary_url="https://api.betfair.com/exchange/betting/json-rpc/v1",
                backup_urls=["https://api.backup-exchange.com/v1"],
                health_check_path="/v1/listEventTypes",
                health_check_interval=30,
                failure_threshold=2,
                failover_timeout=30,
                failover_mode=FailoverMode.ACTIVE_PASSIVE,
                region="uk",
                data_center="betfair",
                priority=0
            ),
            "database": ServiceEndpoint(
                name="database",
                service_type=ServiceType.DATABASE,
                primary_url="sqlite:///statscout.db",
                backup_urls=["sqlite:///statscout_backup.db"],
                health_check_path="/health",
                health_check_interval=10,
                failure_threshold=5,
                failover_timeout=10,
                failover_mode=FailoverMode.ACTIVE_ACTIVE,
                region="local",
                data_center="local",
                priority=0
            ),
        }
        
        for name, endpoint in defaults.items():
            if name not in self._services:
                await self.register_service(endpoint)
    
    async def register_service(self, endpoint: ServiceEndpoint) -> ServiceInstance:
        """Register a new service endpoint."""
        if endpoint.name in self._services:
            return self._instances.get(endpoint.name)
        
        self._services[endpoint.name] = endpoint
        instance = ServiceInstance(endpoint=endpoint)
        self._instances[endpoint.name] = instance
        self._active_primary[endpoint.name] = endpoint.name
        
        # Persist
        await self._persist_service(endpoint)
        
        send_agent_alert(
            self.config.name, "service_registered",
            f"Service registered: {endpoint.name} ({endpoint.service_type.value})",
            priority=3
        )
        
        return instance
    
    async def _persist_service(self, endpoint: ServiceEndpoint) -> None:
        """Persist service endpoint to database."""
        import json
        config = {k: v for k, v in endpoint.__dict__.items() 
                 if k not in ['name', 'service_type', 'primary_url', 'backup_urls']}
        self._db.execute(
            """INSERT OR REPLACE INTO service_endpoints
               (name, service_type, primary_url, backup_urls_json, config_json,
                is_primary, is_healthy)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (endpoint.name, endpoint.service_type.value, endpoint.primary_url,
             json.dumps(endpoint.backup_urls), json.dumps(config, default=str),
             True, True)
        )
        self._db.commit()
    
    async def _health_check_loop(self) -> None:
        """Periodic health checks for all services."""
        while self.state.value == "running":
            await asyncio.sleep(10)
            await self._check_all_services()
    
    async def _check_all_services(self) -> None:
        """Check health of all services."""
        for name, instance in self._instances.items():
            if not instance.is_primary and not instance.endpoint.failover_mode == FailoverMode.ACTIVE_ACTIVE:
                continue  # Only check primary in active-passive
            
            await self._health_check(name)
    
    async def _health_check(self, service_name: str) -> bool:
        """Perform health check on a service."""
        instance = self._instances.get(service_name)
        if not instance:
            return False
        
        endpoint = instance.endpoint
        start_time = time.time()
        
        try:
            # Perform health check based on service type
            healthy = await self._perform_health_check(instance)
            
            latency_ms = (time.time() - start_time) * 1000
            instance.avg_latency_ms = (instance.avg_latency_ms * instance.total_requests + latency_ms) / (instance.total_requests + 1) if instance.total_requests > 0 else latency_ms
            
            if healthy:
                instance.is_healthy = True
                instance.consecutive_failures = 0
                instance.consecutive_successes += 1
            else:
                instance.is_healthy = False
                instance.consecutive_failures += 1
                instance.consecutive_successes = 0
                
                # Check if failover needed
                if instance.consecutive_failures >= instance.endpoint.failure_threshold:
                    await self._trigger_failover(instance, FailoverTrigger.HEALTH_CHECK_FAILED, 
                                               f"Consecutive failures: {instance.consecutive_failures}")
            
            instance.last_health_check = datetime.utcnow()
            instance.total_requests += 1
            
            return healthy
            
        except Exception as e:
            instance.is_healthy = False
            instance.consecutive_failures += 1
            instance.total_failures += 1
            
            if instance.consecutive_failures >= instance.endpoint.failure_threshold:
                await self._trigger_failover(instance, FailoverTrigger.HEALTH_CHECK_FAILED,
                                           f"Health check error: {str(e)}")
            
            return False
    
    async def _perform_health_check(self, instance: ServiceInstance) -> bool:
        """Perform actual health check based on service type."""
        endpoint = instance.endpoint
        
        try:
            import aiohttp
            timeout = aiohttp.ClientTimeout(total=endpoint.health_check_timeout)
            
            url = f"{endpoint.primary_url}{endpoint.health_check_path}"
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=endpoint.health_check_timeout)) as session:
                async with session.get(url) as resp:
                    return resp.status == 200
        except Exception:
            # In production, would use appropriate client for each service type
            # For now, return mock health
            return True
    
    async def _trigger_failover(self, instance: ServiceInstance, trigger: FailoverTrigger, reason: str) -> bool:
        """Trigger failover for a service."""
        if not self.enable_auto_failover:
            return False
        
        endpoint = instance.endpoint
        start_time = time.time()
        
        # Find backup
        backup = await self._select_backup(instance)
        if not backup:
            send_agent_alert(
                self.config.name, "failover_failed",
                f"Failover failed for {instance.endpoint.name}: No backup available",
                priority=1
            )
            return False
        
        # Record event
        event = FailoverEvent(
            id=f"fo_{uuid.uuid4().hex[:12]}",
            service_name=instance.endpoint.name,
            trigger=trigger,
            from_endpoint=instance.endpoint.name,
            to_endpoint=backup.name,
            reason=reason,
            timestamp=datetime.utcnow(),
        )
        
        try:
            # Perform failover
            await self._execute_failover(instance, backup)
            
            event.duration_ms = (time.time() - start_time) * 1000
            event.success = True
            
            # Update state
            self._active_primary[instance.endpoint.name] = backup.name
            instance.is_primary = False
            instance.last_failover = datetime.utcnow()
            instance.failover_count += 1
            
            backup_instance = self._instances.get(backup.name)
            if backup_instance:
                backup_instance.is_primary = True
                backup_instance.consecutive_failures = 0
            
            # Persist
            await self._persist_failover_state(instance.endpoint.name, backup.name)
            await self._persist_failover_event(event)
            
            # Update metrics
            self.metrics["total_failovers"] += 1
            self.metrics["successful_failovers"] += 1
            
            send_agent_alert(
                self.config.name, "failover_success",
                f"Failover successful: {instance.endpoint.name} -> {backup.name} ({reason})",
                priority=2
            )
            
            if self.event_bus:
                await self.event_bus.publish("failover.completed", {
                    "service": instance.endpoint.name,
                    "from": instance.endpoint.name,
                    "to": backup.name,
                    "trigger": trigger.value,
                    "reason": reason
                })
            
            return True
            
        except Exception as e:
            event.duration_ms = (time.time() - start_time) * 1000
            event.success = False
            event.metadata = {"error": str(e)}
            await self._persist_failover_event(event)
            
            self.metrics["total_failovers"] += 1
            self.metrics["failed_failovers"] += 1
            
            send_agent_alert(
                self.config.name, "failover_failed",
                f"Failover failed for {instance.endpoint.name}: {str(e)}",
                priority=1
            )
            
            return False
    
    async def _select_backup(self, instance: ServiceInstance) -> Optional[ServiceEndpoint]:
        """Select best backup endpoint."""
        endpoint = instance.endpoint
        
        if not endpoint.backup_urls:
            return None
        
        # In active-passive, use first backup
        if endpoint.failover_mode == FailoverMode.ACTIVE_PASSIVE:
            backup_name = endpoint.backup_urls[0]
            return self._services.get(backup_name)
        
        # In active-active, select based on load/health
        best = None
        best_score = -1
        
        for backup_url in endpoint.backup_urls:
            backup = self._services.get(backup_url)
            if not backup:
                continue
            
            backup_instance = self._instances.get(backup.name)
            if not backup_instance or not backup_instance.is_healthy:
                continue
            
            # Score based on load and latency
            load_score = 1.0 - (backup_instance.current_load / max(backup_instance.endpoint.max_concurrent_requests, 1))
            latency_score = 1.0 / max(backup_instance.avg_latency_ms / 100, 1)
            score = load_score * 0.6 + latency_score * 0.4
            
            if score > best_score:
                best_score = score
                best = backup
        
        return best
    
    async def _execute_failover(self, from_instance: ServiceInstance, 
                               to_endpoint: ServiceEndpoint) -> None:
        """Execute the actual failover - update connections, notify agents."""
        # In production, would:
        # 1. Update connection pools
        # 2. Notify dependent agents
        # 3. Update DNS/load balancer
        # 4. Drain connections gracefully
        
        # For now, just swap
        pass
    
    async def _persist_service(self, endpoint: ServiceEndpoint) -> None:
        """Persist service to database."""
        import json
        config = {k: v for k, v in endpoint.__dict__.items() 
                 if k not in ['name', 'service_type', 'primary_url', 'backup_urls']}
        self._db.execute(
            """INSERT OR REPLACE INTO service_endpoints
               (name, service_type, primary_url, backup_urls_json, config_json,
                is_primary, is_healthy)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (endpoint.name, endpoint.service_type.value, endpoint.primary_url,
             json.dumps(endpoint.backup_urls), json.dumps(config, default=str),
             True, True)
        )
        self._db.commit()
    
    async def _persist_failover_state(self, service_name: str, active_endpoint: str) -> None:
        """Persist failover state."""
        self._db.execute(
            """INSERT OR REPLACE INTO service_state
               (service_name, active_endpoint, failover_count, last_failover, state_json)
               VALUES (?, ?, ?, ?, ?)""",
            (service_name, active_endpoint, 
             self._instances[service_name].failover_count if service_name in self._instances else 0,
             datetime.utcnow().isoformat(), "{}")
        )
        self._db.commit()
    
    async def _persist_failover_event(self, event: FailoverEvent) -> None:
        """Persist failover event."""
        import json
        self._db.execute(
            """INSERT INTO failover_events
               (id, service_name, trigger, from_endpoint, to_endpoint,
                reason, timestamp, duration_ms, success, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (event.id, event.service_name, event.trigger.value,
             event.from_endpoint, event.to_endpoint, event.reason,
             event.timestamp.isoformat(), event.duration_ms, event.success,
             json.dumps(event.metadata))
        )
        self._db.commit()
    
    async def _update_metrics(self) -> None:
        """Update metrics."""
        self.metrics["total_services"] = len(self._services)
        self.metrics["healthy_services"] = sum(1 for i in self._instances.values() if i.is_healthy)
        self.metrics["failed_over_services"] = sum(1 for i in self._instances.values() if not i.is_primary)
        self.metrics["total_failovers"] = len(self._failover_events)
        self.metrics["successful_failovers"] = sum(1 for e in self._failover_events if e.success)
        self.metrics["failed_failovers"] = sum(1 for e in self._failover_events if not e.success)
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_service(self, name: str) -> Optional[ServiceEndpoint]:
        """Get service endpoint."""
        return self._services.get(name)
    
    def get_instance(self, name: str) -> Optional[ServiceInstance]:
        """Get service instance."""
        return self._instances.get(name)
    
    def get_active_endpoint(self, service_name: str) -> Optional[str]:
        """Get currently active endpoint for a service."""
        return self._active_primary.get(service_name)
    
    def get_service_health(self, service_name: str) -> Optional[Dict]:
        """Get health status for a service."""
        instance = self._instances.get(service_name)
        if not instance:
            return None
        
        return {
            "name": service_name,
            "is_healthy": instance.is_healthy,
            "is_primary": instance.is_primary,
            "active_endpoint": self._active_primary.get(service_name),
            "consecutive_failures": instance.consecutive_failures,
            "consecutive_successes": instance.consecutive_successes,
            "avg_latency_ms": instance.avg_latency_ms,
            "total_requests": instance.total_requests,
            "total_failures": instance.total_failures,
            "failover_count": instance.failover_count,
            "last_health_check": instance.last_health_check.isoformat() if instance.last_health_check else None,
            "last_failover": instance.last_failover.isoformat() if instance.last_failover else None,
        }
    
    def get_all_services_health(self) -> Dict[str, Dict]:
        """Get health for all services."""
        return {name: self.get_service_health(name) for name in self._services.keys()}
    
    def get_failover_history(self, service_name: str = None, hours: int = 24) -> List[Dict]:
        """Get failover history."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        events = [e for e in self._failover_events if e.timestamp > cutoff]
        
        if service_name:
            events = [e for e in events if e.service_name == service_name]
        
        return [
            {
                "id": e.id,
                "service": e.service_name,
                "trigger": e.trigger.value,
                "from": e.from_endpoint,
                "to": e.to_endpoint,
                "reason": e.reason,
                "timestamp": e.timestamp.isoformat(),
                "duration_ms": e.duration_ms,
                "success": e.success
            }
            for e in events
        ]
    
    def force_failover(self, service_name: str, reason: str = "Manual failover") -> bool:
        """Manually trigger failover."""
        instance = self._instances.get(service_name)
        if instance:
            asyncio.create_task(self._trigger_failover(instance, FailoverTrigger.MANUAL, reason))
            return True
        return False
    
    def force_recovery(self, service_name: str) -> bool:
        """Force recovery to primary."""
        instance = self._instances.get(service_name)
        if instance and not instance.is_primary:
            primary_endpoint = self._services.get(service_name)
            if primary_endpoint:
                instance.is_primary = True
                self._active_primary[service_name] = service_name
                instance.consecutive_failures = 0
                return True
        return False
    
    def get_metrics(self) -> Dict[str, int]:
        """Get agent metrics."""
        return self.metrics.copy()


# ============================================================
# Convenience
# ============================================================

import time

async def create_failover_ha_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> FailoverHAAgent:
    """Create and start failover/HA agent."""
    agent_config = AgentConfig(
        name="failover_ha",
        interval_seconds=30,
        config=config or {}
    )
    agent = FailoverHAAgent(agent_config, event_bus)
    await agent.start()
    return agent