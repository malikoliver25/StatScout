"""
Secret Rotation - Rotation policies, schedules, and automation.
"""
import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set
from collections import defaultdict

logger = logging.getLogger(__name__)


class RotationStrategy(str, Enum):
    """Rotation strategies."""
    TIME_BASED = "time_based"           # Rotate after fixed interval
    USAGE_BASED = "usage_based"         # Rotate after N uses
    EVENT_BASED = "event_based"         # Rotate on specific event
    MANUAL = "manual"                   # Manual rotation only
    COMPROMISE = "compromise"           # Immediate rotation on compromise


class RotationStatus(str, Enum):
    """Rotation job status."""
    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class RotationPolicy:
    """Rotation policy configuration."""
    name: str
    strategy: RotationStrategy
    interval: Optional[timedelta] = None
    max_uses: Optional[int] = None
    trigger_events: List[str] = field(default_factory=list)
    auto_rotate: bool = True
    notify_before: timedelta = timedelta(hours=24)
    notify_channels: List[str] = field(default_factory=list)
    max_versions: int = 10
    grace_period: timedelta = timedelta(hours=1)
    
    def should_rotate(self, secret_metadata, usage_count: int = 0) -> bool:
        """Check if secret should be rotated."""
        if self.strategy == RotationStrategy.MANUAL:
            return False
        
        now = datetime.utcnow()
        
        if self.strategy == RotationStrategy.TIME_BASED:
            if secret_metadata.next_rotation_at:
                return now >= secret_metadata.next_rotation_at
            if secret_metadata.last_rotated_at and self.interval:
                return now >= secret_metadata.last_rotated_at + self.interval
            if self.interval:
                return now >= secret_metadata.created_at + self.interval
        
        elif self.strategy == RotationStrategy.USAGE_BASED:
            if self.max_uses and usage_count >= self.max_uses:
                return True
        
        return False


@dataclass
class RotationJob:
    """A rotation job."""
    id: str
    secret_name: str
    policy_name: str
    status: RotationStatus = RotationStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: str = ""
    result: Dict[str, Any] = field(default_factory=dict)


class RotationExecutor(ABC):
    """Abstract rotation executor."""
    
    @abstractmethod
    async def execute(self, secret_name: str, policy: RotationPolicy) -> Dict[str, Any]:
        """Execute rotation for a secret."""
        pass


class DefaultRotationExecutor(RotationExecutor):
    """Default rotation executor using secrets manager."""
    
    def __init__(self, secrets_manager):
        self._secrets_manager = secrets_manager
    
    async def execute(self, secret_name: str, policy: RotationPolicy) -> Dict[str, Any]:
        """Execute rotation via secrets manager."""
        try:
            result = await self._secrets_manager.rotate_secret(secret_name, user="rotation_system")
            return {
                "success": True,
                "new_version": result.metadata.version,
                "rotated_at": datetime.utcnow().isoformat(),
            }
        except Exception as e:
            logger.error(f"Rotation failed for {secret_name}: {e}")
            return {
                "success": False,
                "error": str(e),
            }


class RotationScheduler:
    """Schedules and manages secret rotations."""
    
    def __init__(self, secrets_manager, executor: RotationExecutor = None):
        self._secrets_manager = secrets_manager
        self._executor = executor or DefaultRotationExecutor(secrets_manager)
        self._policies: Dict[str, RotationPolicy] = {}
        self._jobs: Dict[str, RotationJob] = {}
        self._scheduled: Dict[str, asyncio.Task] = {}
        self._running = False
        self._lock = asyncio.Lock()
    
    def add_policy(self, policy: RotationPolicy) -> None:
        """Add a rotation policy."""
        self._policies[policy.name] = policy
        logger.info(f"Added rotation policy: {policy.name}")
    
    def remove_policy(self, name: str) -> bool:
        """Remove a rotation policy."""
        if name in self._policies:
            del self._policies[name]
            # Cancel scheduled jobs for this policy
            to_cancel = [job_id for job_id, job in self._jobs.items() if job.policy_name == name]
            for job_id in to_cancel:
                self.cancel_job(job_id)
            return True
        return False
    
    def get_policy(self, name: str) -> Optional[RotationPolicy]:
        """Get a rotation policy."""
        return self._policies.get(name)
    
    def list_policies(self) -> List[RotationPolicy]:
        """List all rotation policies."""
        return list(self._policies.values())
    
    async def schedule_rotation(self, secret_name: str, policy_name: str, run_at: datetime = None) -> str:
        """Schedule a rotation job."""
        policy = self._policies.get(policy_name)
        if not policy:
            raise ValueError(f"Policy not found: {policy_name}")
        
        job_id = f"rot_{secret_name}_{policy_name}_{int(datetime.utcnow().timestamp())}"
        job = RotationJob(
            id=job_id,
            secret_name=secret_name,
            policy_name=policy_name,
            status=RotationStatus.SCHEDULED,
        )
        
        async with self._lock:
            self._jobs[job_id] = job
        
        if run_at:
            delay = (run_at - datetime.utcnow()).total_seconds()
            if delay > 0:
                task = asyncio.create_task(self._run_job_after_delay(job_id, delay))
                self._scheduled[job_id] = task
            else:
                task = asyncio.create_task(self._run_job(job_id))
                self._scheduled[job_id] = task
        else:
            task = asyncio.create_task(self._run_job(job_id))
            self._scheduled[job_id] = task
        
        logger.info(f"Scheduled rotation job {job_id} for {secret_name}")
        return job_id
    
    async def _run_job_after_delay(self, job_id: str, delay: float) -> None:
        """Run job after delay."""
        await asyncio.sleep(delay)
        await self._run_job(job_id)
    
    async def _run_job(self, job_id: str) -> None:
        """Execute a rotation job."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = RotationStatus.RUNNING
            job.started_at = datetime.utcnow()
        
        policy = self._policies.get(job.policy_name)
        if not policy:
            job.status = RotationStatus.FAILED
            job.error = "Policy not found"
            job.completed_at = datetime.utcnow()
            return
        
        try:
            result = await self._executor.execute(job.secret_name, policy)
            job.result = result
            job.status = RotationStatus.COMPLETED if result.get("success") else RotationStatus.FAILED
            job.error = result.get("error", "")
        except Exception as e:
            job.status = RotationStatus.FAILED
            job.error = str(e)
        finally:
            job.completed_at = datetime.utcnow()
            async with self._lock:
                if job_id in self._scheduled:
                    del self._scheduled[job_id]
    
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a scheduled job."""
        task = self._scheduled.pop(job_id, None)
        if task:
            task.cancel()
            async with self._lock:
                job = self._jobs.get(job_id)
                if job:
                    job.status = RotationStatus.CANCELLED
            return True
        return False
    
    def get_job(self, job_id: str) -> Optional[RotationJob]:
        """Get a rotation job."""
        return self._jobs.get(job_id)
    
    def list_jobs(self, secret_name: str = None, status: RotationStatus = None) -> List[RotationJob]:
        """List rotation jobs."""
        jobs = list(self._jobs.values())
        
        if secret_name:
            jobs = [j for j in jobs if j.secret_name == secret_name]
        if status:
            jobs = [j for j in jobs if j.status == status]
        
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)
    
    async def check_and_schedule(self) -> List[str]:
        """Check all secrets and schedule rotations as needed."""
        scheduled = []
        
        for policy in self._policies.values():
            if not policy.auto_rotate:
                continue
            
            if policy.strategy == RotationStrategy.TIME_BASED:
                # Check secrets with this policy
                secrets = await self._secrets_manager.list_secrets()
                for secret_meta in secrets:
                    if policy_name in secret_meta.access_policies:
                        if policy.should_rotate(secret_meta):
                            job_id = await self.schedule_rotation(secret_meta.name, policy.name)
                            scheduled.append(job_id)
        
        return scheduled
    
    async def start(self) -> None:
        """Start the scheduler."""
        self._running = True
        logger.info("RotationScheduler started")
    
    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        for task in self._scheduled.values():
            task.cancel()
        logger.info("RotationScheduler stopped")


# Pre-built rotation policies
def create_standard_rotation_policy(
    name: str,
    interval_days: int = 30,
    notify_hours: int = 24,
) -> RotationPolicy:
    """Create a standard time-based rotation policy."""
    return RotationPolicy(
        name=name,
        strategy=RotationStrategy.TIME_BASED,
        interval=timedelta(days=interval_days),
        auto_rotate=True,
        notify_before=timedelta(hours=notify_hours),
        max_versions=10,
    )


def create_usage_based_policy(
    name: str,
    max_uses: int,
    notify_at: int = None,
) -> RotationPolicy:
    """Create a usage-based rotation policy."""
    return RotationPolicy(
        name=name,
        strategy=RotationStrategy.USAGE_BASED,
        max_uses=max_uses,
        auto_rotate=True,
    )


def create_high_security_policy(
    name: str,
    interval_days: int = 7,
    max_versions: int = 5,
) -> RotationPolicy:
    """Create a high-security rotation policy (frequent rotation)."""
    return RotationPolicy(
        name=name,
        strategy=RotationStrategy.TIME_BASED,
        interval=timedelta(days=interval_days),
        auto_rotate=True,
        notify_before=timedelta(hours=12),
        max_versions=max_versions,
        grace_period=timedelta(minutes=30),
    )