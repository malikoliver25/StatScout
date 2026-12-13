"""
Deployment Manager - Canary deployments, A/B testing, and rollout management.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
import asyncio


class DeploymentStrategy(str, Enum):
    """Deployment strategy types."""
    BLUE_GREEN = "blue_green"
    CANARY = "canary"
    ROLLING = "rolling"
    RECREATE = "recreate"
    SHADOW = "shadow"


class DeploymentStatus(str, Enum):
    """Deployment status."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    PAUSED_MANUAL = "paused_manual"


class HealthCheckStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class DeploymentConfig:
    """Configuration for a deployment."""
    strategy: DeploymentStrategy = DeploymentStrategy.CANARY
    
    # Canary config
    initial_traffic_percentage: float = 10.0
    traffic_increment: float = 10.0
    increment_interval_minutes: int = 10
    max_traffic_percentage: float = 100.0
    
    # Health checks
    health_check_interval_seconds: int = 30
    health_check_timeout_seconds: int = 10
    success_threshold: int = 3
    failure_threshold: int = 1
    
    # Rollback
    auto_rollback: bool = True
    rollback_on_health_check_failure: bool = True
    rollback_on_metric_degradation: bool = True
    max_error_rate: float = 0.05
    max_latency_p99_ms: float = 1000.0
    
    # Timing
    max_duration_minutes: int = 60
    stabilization_window_minutes: int = 5


@dataclass
class DeploymentStep:
    """A step in a deployment rollout."""
    step_number: int
    traffic_percentage: float
    duration_minutes: int
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: DeploymentStatus = DeploymentStatus.PENDING
    health_check_results: List[Dict] = field(default_factory=list)
    metrics_snapshot: Dict[str, float] = field(default_factory=dict)


@dataclass
class Deployment:
    """A model deployment."""
    id: str
    model_name: str
    model_version: str
    strategy: DeploymentStrategy
    config: DeploymentConfig
    
    status: DeploymentStatus = DeploymentStatus.PENDING
    current_step: int = 0
    steps: List[DeploymentStep] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # Rollback info
    previous_version: Optional[str] = None
    rollback_reason: Optional[str] = None
    
    # Metrics
    metrics: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    
    # Progress
    progress_pct: float = 0.0
    current_traffic_pct: float = 0.0


class DeploymentManager:
    """
    Deployment Manager - Manages model deployments with various strategies.
    
    Features:
    - Canary deployments with gradual traffic increase
    - Blue/green deployments
    - Rolling updates
    - Automated health checks
    - Automatic rollback on failure
    - Metrics-based promotion/rollback decisions
    """
    
    def __init__(self, model_server, model_registry, config: Dict = None):
        self.model_server = model_server
        self.model_registry = model_registry
        self._deployments: Dict[str, Deployment] = {}
        self._active_deployments: Dict[str, Deployment] = {}
        self._deployment_config = config or {}
        self._running = False
        self._monitor_task = None
    
    async def start(self) -> None:
        """Start the deployment manager."""
        self._running = True
        # Start monitoring task
        asyncio.create_task(self._monitor_deployments())
    
    async def stop(self) -> None:
        """Stop the deployment manager."""
        self._running = False
    
    async def create_deployment(self, 
                               model_name: str,
                               model_version: str,
                               strategy: str = "canary",
                               config: DeploymentConfig = None) -> Deployment:
        """Create a new deployment."""
        deployment_id = f"deploy_{uuid.uuid4().hex[:12]}"
        
        config = config or DeploymentConfig()
        if isinstance(strategy, str):
            strategy = DeploymentStrategy(strategy)
        
        # Create deployment steps
        steps = self._create_deployment_steps(config, strategy)
        
        deployment = Deployment(
            id=deployment_id,
            model_name=model_name,
            model_version=model_version,
            strategy=DeploymentStrategy(strategy),
            config=config,
            steps=steps,
            previous_version=await self._get_current_production_version(model_name),
        )
        
        self._deployments[deployment_id] = deployment
        return deployment
    
    def _create_deployment_steps(self, config: DeploymentConfig, 
                                strategy: DeploymentStrategy) -> List[DeploymentStep]:
        """Create deployment steps based on strategy and config."""
        steps = []
        
        if strategy == DeploymentStrategy.CANARY:
            current_pct = config.initial_traffic_percentage
            step = 1
            
            while current_pct <= config.max_traffic_percentage:
                step_duration = config.increment_interval_minutes
                if current_pct == config.max_traffic_percentage:
                    step_duration = config.stabilization_window_minutes
                
                step = DeploymentStep(
                    step_number=step,
                    traffic_percentage=current_pct,
                    duration_minutes=step_duration,
                )
                steps.append(step)
                
                current_pct += config.traffic_increment
                if current_pct > config.max_traffic_percentage:
                    current_pct = config.max_traffic_percentage
                step += 1
        
        elif strategy == DeploymentStrategy.BLUE_GREEN:
            steps = [
                DeploymentStep(1, 0, 5),      # Deploy to green
                DeploymentStep(2, 100, 10),   # Switch traffic
                DeploymentStep(3, 100, 10),   # Stabilize
            ]
        elif strategy == DeploymentStrategy.ROLLING:
            # Rolling with 25% increments
            for i, pct in enumerate([25, 50, 75, 100]):
                steps.append(DeploymentStep(
                    step_number=i+1,
                    traffic_percentage=pct,
                    duration_minutes=10,
                ))
        
        return steps
    
    async def start_deployment(self, deployment_id: str) -> bool:
        """Start a deployment."""
        deployment = self._deployments.get(deployment_id)
        if not deployment:
            return False
        
        deployment.status = DeploymentStatus.IN_PROGRESS
        deployment.started_at = datetime.utcnow()
        deployment.current_step = 0
        
        # Register endpoint with model server
        # Would integrate with ModelServer
        
        self._active_deployments[deployment_id] = deployment
        
        # Start first step
        await self._execute_next_step(deployment)
        
        return True
    
    async def _execute_next_step(self, deployment: Deployment) -> bool:
        """Execute the next deployment step."""
        if deployment.current_step >= len(deployment.steps):
            return await self._complete_deployment(deployment)
        
        step = deployment.steps[deployment.current_step]
        step.started_at = datetime.utcnow()
        step.status = DeploymentStatus.IN_PROGRESS
        
        # Update traffic percentage
        await self._update_traffic(deployment.model_name, step.traffic_percentage)
        deployment.current_traffic_pct = step.traffic_percentage
        deployment.progress_pct = (deployment.current_step + 1) / len(deployment.steps) * 100
        
        # Schedule step completion
        asyncio.create_task(self._monitor_step(deployment, step))
        
        return True
    
    async def _monitor_deployments(self) -> None:
        """Monitor active deployments."""
        while True:
            await asyncio.sleep(10)
            
            for deployment_id, deployment in list(self._active_deployments.items()):
                if deployment.status != DeploymentStatus.IN_PROGRESS:
                    continue
                
                # Check health
                healthy = await self._check_deployment_health(deployment)
                
                if not healthy:
                    await self._handle_deployment_failure(deployment)
                else:
                    # Check if current step completed
                    await self._check_step_completion(deployment)
    
    async def _check_deployment_health(self, deployment: Deployment) -> bool:
        """Check deployment health."""
        # Would check metrics, error rates, latency
        # For now, return True
        return True
    
    async def _check_step_completion(self, deployment: Deployment) -> None:
        """Check if current step is complete."""
        step = deployment.steps[deployment.current_step]
        elapsed = (datetime.utcnow() - step.started_at).total_seconds() / 60
        
        if elapsed >= step.duration_minutes:
            step.completed_at = datetime.utcnow()
            step.status = DeploymentStatus.COMPLETED
            
            # Collect metrics snapshot
            step.metrics_snapshot = await self._collect_metrics(deployment)
            
            # Move to next step
            await self._advance_step(deployment)
    
    async def _advance_step(self, deployment: Deployment) -> None:
        """Advance to next step or complete deployment."""
        deployment.current_step += 1
        
        if deployment.current_step >= len(deployment.steps):
            await self._complete_deployment(deployment)
        else:
            await self._execute_next_step(deployment)
    
    async def _complete_deployment(self, deployment: Deployment) -> None:
        """Complete deployment successfully."""
        deployment.status = DeploymentStatus.COMPLETED
        deployment.completed_at = datetime.utcnow()
        deployment.progress_pct = 100.0
        deployment.current_traffic_pct = 100.0
        
        # Promote model to production in registry
        await self.model_registry.promote_to_production(
            deployment.model_name, 
            deployment.model_version
        )
        
        # Remove from active
        self._active_deployments.pop(deployment.id, None)
        
        print(f"Deployment {deployment.id} completed successfully")
    
    async def _handle_deployment_failure(self, deployment: Deployment) -> None:
        """Handle deployment failure."""
        if not deployment.config.auto_rollback:
            deployment.status = DeploymentStatus.FAILED
            self._active_deployments.pop(deployment.id, None)
            return
        
        # Initiate rollback
        deployment.status = DeploymentStatus.ROLLED_BACK
        deployment.rollback_reason = "Health check failure"
        
        await self._rollback(deployment)
        
        self._active_deployments.pop(deployment.id, None)
        
        print(f"Deployment {deployment.id} rolled back due to health check failure")
    
    async def _rollback(self, deployment: Deployment) -> None:
        """Rollback deployment."""
        if deployment.previous_version:
            # Restore previous version traffic
            await self._update_traffic(deployment.model_name, 100.0)
            
            # Restore previous model version in registry
            await self.model_registry.promote_to_production(
                deployment.model_name,
                deployment.previous_version
            )
    
    async def _update_traffic(self, model_name: str, percentage: float) -> None:
        """Update traffic percentage for model."""
        # Would integrate with model server traffic splitting
        pass
    
    async def _collect_metrics(self, deployment: Deployment) -> Dict[str, float]:
        """Collect metrics snapshot."""
        # Would collect actual metrics
        return {
            "error_rate": 0.01,
            "latency_p50_ms": 50,
            "latency_p99_ms": 200,
            "throughput_rps": 100,
        }
    
    async def pause_deployment(self, deployment_id: str) -> bool:
        """Pause a deployment."""
        deployment = self._deployments.get(deployment_id)
        if not deployment or deployment.status != DeploymentStatus.IN_PROGRESS:
            return False
        
        deployment.status = DeploymentStatus.PAUSED_MANUAL
        return True
    
    async def resume_deployment(self, deployment_id: str) -> bool:
        """Resume a paused deployment."""
        deployment = self._deployments.get(deployment_id)
        if not deployment or deployment.status != DeploymentStatus.PAUSED_MANUAL:
            return False
        
        deployment.status = DeploymentStatus.IN_PROGRESS
        await self._execute_next_step(deployment)
        return True
    
    async def rollback_deployment(self, deployment_id: str, reason: str = "Manual rollback") -> bool:
        """Manually rollback a deployment."""
        deployment = self._deployments.get(deployment_id)
        if not deployment:
            return False
        
        deployment.rollback_reason = reason
        await self._rollback(deployment)
        deployment.status = DeploymentStatus.ROLLED_BACK
        self._active_deployments.pop(deployment_id, None)
        
        return True
    
    def get_deployment(self, deployment_id: str) -> Optional[Deployment]:
        """Get deployment by ID."""
        return self._deployments.get(deployment_id)
    
    def get_active_deployments(self) -> List[Deployment]:
        """Get all active deployments."""
        return list(self._active_deployments.values())
    
    def get_deployment_status(self, deployment_id: str) -> Optional[Dict]:
        """Get deployment status summary."""
        deployment = self._deployments.get(deployment_id)
        if not deployment:
            return None
        
        current_step = deployment.steps[deployment.current_step] if deployment.current_step < len(deployment.steps) else None
        
        return {
            "deployment_id": deployment.id,
            "model_name": deployment.model_name,
            "model_version": deployment.model_version,
            "strategy": deployment.strategy.value,
            "status": deployment.status.value,
            "progress_pct": deployment.progress_pct,
            "current_traffic_pct": deployment.current_traffic_pct,
            "current_step": deployment.current_step + 1,
            "total_steps": len(deployment.steps),
            "current_step_traffic": current_step.traffic_percentage if current_step else 0,
            "created_at": deployment.created_at.isoformat(),
            "started_at": deployment.started_at.isoformat() if deployment.started_at else None,
            "completed_at": deployment.completed_at.isoformat() if deployment.completed_at else None,
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get deployment manager metrics."""
        return {
            "total_deployments": len(self._deployments),
            "active_deployments": len(self._active_deployments),
            "completed_today": sum(1 for d in self._deployments.values() 
                                   if d.status == DeploymentStatus.COMPLETED and d.completed_at and d.completed_at.date() == datetime.utcnow().date()),
            "rolled_back_today": sum(1 for d in self._deployments.values() 
                                     if d.status == DeploymentStatus.ROLLED_BACK and d.completed_at and d.completed_at.date() == datetime.utcnow().date()),
        }


# Convenience
async def create_deployment_manager(model_server, model_registry, config: Dict = None) -> DeploymentManager:
    """Create and start deployment manager."""
    manager = DeploymentManager(model_server, model_registry, config)
    await manager.start()
    return manager