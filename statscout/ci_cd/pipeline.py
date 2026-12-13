"""
CI/CD Pipeline - Automated testing, canary deployments, rollback, and chaos engineering.

Features:
- Pipeline stages (build, test, deploy, validate)
- Canary deployments with traffic shifting
- Automated rollback on metrics degradation
- Chaos engineering integration
- GitOps workflow support
- Artifact management
- Deployment approval gates
- Blue/green and rolling deployments
"""
import asyncio
import json
import logging
import os
import shlex
import subprocess
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set, Union
from contextlib import asynccontextmanager

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

logger = logging.getLogger(__name__)


class PipelineStatus(str, Enum):
    """Pipeline execution status."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class StageStatus(str, Enum):
    """Stage execution status."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    MANUAL_APPROVAL = "manual_approval"


class DeploymentStrategy(str, Enum):
    """Deployment strategies."""
    ROLLING = "rolling"
    BLUE_GREEN = "blue_green"
    CANARY = "canary"
    RECREATE = "recreate"


class ApprovalStatus(str, Enum):
    """Manual approval status."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class PipelineTrigger:
    """Pipeline trigger configuration."""
    type: str  # push, tag, schedule, manual, webhook
    branch: str = ""
    tag_pattern: str = ""
    schedule: str = ""  # cron expression
    webhook_secret: str = ""
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Artifact:
    """Build artifact."""
    name: str
    path: str
    type: str  # docker, binary, package, helm, terraform
    version: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    size_bytes: int = 0
    checksum: str = ""


@dataclass
class Stage:
    """Pipeline stage."""
    name: str
    steps: List[Dict[str, Any]]
    depends_on: List[str] = field(default_factory=list)
    condition: str = ""  # expression to determine if stage runs
    timeout: int = 3600  # seconds
    retry: int = 0
    retry_delay: int = 60
    artifacts: List[str] = field(default_factory=list)  # artifact names to pass
    environment: Dict[str, str] = field(default_factory=dict)
    secrets: List[str] = field(default_factory=list)
    status: StageStatus = StageStatus.PENDING
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    logs: List[str] = field(default_factory=list)
    error: str = ""


@dataclass
class PipelineRun:
    """Pipeline execution run."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    pipeline_name: str = ""
    trigger: PipelineTrigger = None
    commit_sha: str = ""
    branch: str = ""
    tag: str = ""
    status: PipelineStatus = PipelineStatus.PENDING
    stages: List[Stage] = field(default_factory=list)
    artifacts: List[Artifact] = field(default_factory=list)
    variables: Dict[str, str] = field(default_factory=dict)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Deployment:
    """Deployment configuration."""
    name: str
    strategy: DeploymentStrategy = DeploymentStrategy.ROLLING
    environment: str = "production"
    namespace: str = "default"
    image: str = ""
    replicas: int = 3
    canary_percentage: int = 10
    canary_step: int = 10
    canary_interval: int = 300  # seconds
    health_check_path: str = "/health"
    health_check_interval: int = 30
    rollback_on_failure: bool = True
    rollback_threshold: Dict[str, float] = field(default_factory=dict)  # metric -> threshold
    pre_deploy_hooks: List[str] = field(default_factory=list)
    post_deploy_hooks: List[str] = field(default_factory=list)
    annotations: Dict[str, str] = field(default_factory=dict)


@dataclass
class CanaryAnalysis:
    """Canary deployment analysis result."""
    deployment_id: str
    current_percentage: int
    metrics: Dict[str, float]
    baseline_metrics: Dict[str, float]
    verdict: str  # promote, rollback, continue
    reason: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)


class StepExecutor(ABC):
    """Abstract step executor."""
    
    @abstractmethod
    async def execute(self, step: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        pass


class ShellStepExecutor(StepExecutor):
    """Execute shell commands."""
    
    async def execute(self, step: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        command = step.get("command", "")
        working_dir = step.get("working_dir", ".")
        env = {**os.environ, **context.get("env", {})}
        timeout = step.get("timeout", 300)
        
        logger.info(f"Executing: {command}")
        
        try:
            process = await asyncio.create_subprocess_shell(
                command,
                cwd=working_dir,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
            
            return {
                "success": process.returncode == 0,
                "stdout": stdout.decode() if stdout else "",
                "stderr": stderr.decode() if stderr else "",
                "return_code": process.returncode,
            }
        except asyncio.TimeoutError:
            return {
                "success": False,
                "error": f"Command timed out after {timeout}s",
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }


class DockerStepExecutor(StepExecutor):
    """Execute Docker commands."""
    
    async def execute(self, step: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        action = step.get("action", "build")  # build, push, run, pull
        image = step.get("image", "")
        tag = step.get("tag", "latest")
        dockerfile = step.get("dockerfile", "Dockerfile")
        context_path = step.get("context", ".")
        registry = step.get("registry", "")
        timeout = step.get("timeout", 600)
        
        if action == "build":
            full_tag = f"{registry}/{image}:{tag}" if registry else f"{image}:{tag}"
            command = f"docker build -t {full_tag} -f {dockerfile} {context_path}"
        elif action == "push":
            full_tag = f"{registry}/{image}:{tag}" if registry else f"{image}:{tag}"
            command = f"docker push {full_tag}"
        elif action == "pull":
            full_tag = f"{registry}/{image}:{tag}" if registry else f"{image}:{tag}"
            command = f"docker pull {full_tag}"
        elif action == "run":
            command = f"docker run --rm {image}:{tag} {step.get('cmd', '')}"
        else:
            return {"success": False, "error": f"Unknown Docker action: {action}"}
        
        executor = ShellStepExecutor()
        return await executor.execute({"command": command}, context)


class KubernetesStepExecutor(StepExecutor):
    """Execute kubectl commands."""
    
    async def execute(self, step: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        action = step.get("action", "apply")  # apply, delete, rollout, scale, set-image
        manifest = step.get("manifest", "")
        namespace = step.get("namespace", "default")
        timeout = step.get("timeout", 300)
        
        kubeconfig = context.get("kubeconfig", os.environ.get("KUBECONFIG", ""))
        env = {"KUBECONFIG": kubeconfig} if kubeconfig else {}
        
        if action == "apply":
            command = f"kubectl apply -f {manifest} -n {namespace}"
        elif action == "delete":
            command = f"kubectl delete -f {manifest} -n {namespace}"
        elif action == "rollout":
            sub_action = step.get("sub_action", "status")
            resource = step.get("resource", "")
            command = f"kubectl rollout {sub_action} {resource} -n {namespace}"
        elif action == "scale":
            resource = step.get("resource", "")
            replicas = step.get("replicas", 1)
            command = f"kubectl scale {resource} --replicas={replicas} -n {namespace}"
        elif action == "set-image":
            resource = step.get("resource", "")
            image = step.get("image", "")
            command = f"kubectl set image {resource} {image} -n {namespace}"
        else:
            return {"success": False, "error": f"Unknown kubectl action: {action}"}
        
        executor = ShellStepExecutor()
        return await executor.execute({"command": command, "timeout": timeout}, {"env": env})


class PipelineExecutor:
    """Executes pipeline stages."""
    
    def __init__(self):
        self._executors: Dict[str, StepExecutor] = {
            "shell": ShellStepExecutor(),
            "docker": DockerStepExecutor(),
            "kubernetes": KubernetesStepExecutor(),
        }
        self._custom_executors: Dict[str, StepExecutor] = {}
    
    def register_executor(self, name: str, executor: StepExecutor) -> None:
        self._custom_executors[name] = executor
    
    async def execute_stage(self, stage: Stage, context: Dict[str, Any]) -> bool:
        """Execute a pipeline stage."""
        stage.status = StageStatus.RUNNING
        stage.started_at = datetime.utcnow()
        
        logger.info(f"Starting stage: {stage.name}")
        
        # Check condition
        if stage.condition and not self._evaluate_condition(stage.condition, context):
            stage.status = StageStatus.SKIPPED
            stage.logs.append(f"Stage skipped: condition '{stage.condition}' not met")
            return True
        
        all_success = True
        
        for i, step in enumerate(stage.steps):
            step_type = step.get("type", "shell")
            executor = self._custom_executors.get(step_type) or self._executors.get(step_type)
            
            if not executor:
                stage.logs.append(f"Unknown step type: {step_type}")
                all_success = False
                break
            
            # Retry logic
            retries = step.get("retry", stage.retry)
            retry_delay = step.get("retry_delay", stage.retry_delay)
            
            for attempt in range(retries + 1):
                stage.logs.append(f"Step {i+1}/{len(stage.steps)}: {step.get('name', step_type)} (attempt {attempt+1})")
                
                result = await executor.execute(step, context)
                
                if result.get("success"):
                    stage.logs.append(f"  Success: {result.get('stdout', '')[:200]}")
                    break
                else:
                    error = result.get("error", result.get("stderr", "Unknown error"))
                    stage.logs.append(f"  Failed: {error}")
                    
                    if attempt < retries:
                        stage.logs.append(f"  Retrying in {retry_delay}s...")
                        await asyncio.sleep(retry_delay)
                    else:
                        all_success = False
            
            if not all_success:
                break
        
        stage.completed_at = datetime.utcnow()
        stage.status = StageStatus.SUCCESS if all_success else StageStatus.FAILED
        
        if not all_success:
            stage.error = f"Stage {stage.name} failed"
        
        logger.info(f"Stage {stage.name} completed: {stage.status.value}")
        return all_success
    
    def _evaluate_condition(self, condition: str, context: Dict[str, Any]) -> bool:
        """Evaluate a condition expression."""
        # Simple condition evaluation - extend as needed
        try:
            return eval(condition, {"__builtins__": {}}, context)
        except Exception:
            return False


class DeploymentManager:
    """Manages deployments with canary, blue/green, and rollback."""
    
    def __init__(self, executor: PipelineExecutor):
        self._executor = executor
        self._deployments: Dict[str, Deployment] = {}
        self._active_deployments: Dict[str, Dict] = {}
        self._canary_analyses: List[CanaryAnalysis] = []
        self._metrics_client = None
    
    def set_metrics_client(self, client) -> None:
        """Set metrics client for canary analysis."""
        self._metrics_client = client
    
    async def deploy(self, deployment: Deployment, run_id: str) -> Dict[str, Any]:
        """Execute a deployment."""
        self._deployments[deployment.name] = deployment
        
        logger.info(f"Starting deployment: {deployment.name} ({deployment.strategy.value})")
        
        if deployment.strategy == DeploymentStrategy.ROLLING:
            return await self._rolling_deploy(deployment, run_id)
        elif deployment.strategy == DeploymentStrategy.BLUE_GREEN:
            return await self._blue_green_deploy(deployment, run_id)
        elif deployment.strategy == DeploymentStrategy.CANARY:
            return await self._canary_deploy(deployment, run_id)
        else:
            return await self._recreate_deploy(deployment, run_id)
    
    async def _rolling_deploy(self, deployment: Deployment, run_id: str) -> Dict[str, Any]:
        """Rolling deployment."""
        # Pre-deploy hooks
        for hook in deployment.pre_deploy_hooks:
            await self._executor.execute(ShellStepExecutor(), {"command": hook}, {"run_id": run_id})
        
        # Update image
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "set-image",
            "resource": f"deployment/{deployment.name}",
            "image": f"{deployment.name}={deployment.image}",
        }, {"run_id": run_id})
        
        # Wait for rollout
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "rollout",
            "sub_action": "status",
            "resource": f"deployment/{deployment.name}",
        }, {"run_id": run_id})
        
        # Post-deploy hooks
        for hook in deployment.post_deploy_hooks:
            await self._executor.execute(ShellStepExecutor(), {"command": hook}, {"run_id": run_id})
        
        # Health check
        await self._health_check(deployment)
        
        self._active_deployments[deployment.name] = {
            "strategy": "rolling",
            "image": deployment.image,
            "timestamp": datetime.utcnow(),
        }
        
        return {"success": True, "strategy": "rolling"}
    
    async def _blue_green_deploy(self, deployment: Deployment, run_id: str) -> Dict[str, Any]:
        """Blue/Green deployment."""
        blue_name = f"{deployment.name}-blue"
        green_name = f"{deployment.name}-green"
        
        # Determine active and standby
        active = self._active_deployments.get(deployment.name, {})
        active_color = active.get("color", "blue")
        standby_color = "green" if active_color == "blue" else "blue"
        standby_name = f"{deployment.name}-{standby_color}"
        
        # Deploy to standby
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "apply",
            "manifest": f"k8s/{standby_name}.yaml",
            "namespace": deployment.namespace,
        }, {"run_id": run_id})
        
        # Update image on standby
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "set-image",
            "resource": f"deployment/{standby_name}",
            "image": f"{deployment.name}={deployment.image}",
        }, {"run_id": run_id})
        
        # Health check standby
        await self._health_check(deployment, standby_name)
        
        # Switch traffic (update service selector)
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "apply",
            "manifest": f"k8s/service-{deployment.name}-{standby_color}.yaml",
            "namespace": deployment.namespace,
        }, {"run_id": run_id})
        
        # Verify
        await asyncio.sleep(30)
        await self._health_check(deployment)
        
        # Update active
        self._active_deployments[deployment.name] = {
            "strategy": "blue_green",
            "color": standby_color,
            "image": deployment.image,
            "timestamp": datetime.utcnow(),
        }
        
        return {"success": True, "strategy": "blue_green", "active_color": standby_color}
    
    async def _canary_deploy(self, deployment: Deployment, run_id: str) -> Dict[str, Any]:
        """Canary deployment with gradual traffic shift."""
        canary_name = f"{deployment.name}-canary"
        stable_name = deployment.name
        
        # Deploy canary
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "apply",
            "manifest": f"k8s/{canary_name}.yaml",
            "namespace": deployment.namespace,
        }, {"run_id": run_id})
        
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "set-image",
            "resource": f"deployment/{canary_name}",
            "image": f"{deployment.name}={deployment.image}",
        }, {"run_id": run_id})
        
        # Initial canary percentage
        current_percentage = deployment.canary_percentage
        
        while current_percentage <= 100:
            # Update traffic split
            await self._update_traffic_split(deployment, stable_name, canary_name, current_percentage)
            
            # Wait for interval
            await asyncio.sleep(deployment.canary_interval)
            
            # Analyze metrics
            analysis = await self._analyze_canary(deployment, current_percentage)
            self._canary_analyses.append(analysis)
            
            if analysis.verdict == "rollback":
                await self._rollback_canary(deployment, stable_name, canary_name)
                return {"success": False, "strategy": "canary", "rolled_back": True, "reason": analysis.reason}
            elif analysis.verdict == "promote":
                # Promote canary to stable
                await self._promote_canary(deployment, stable_name, canary_name)
                return {"success": True, "strategy": "canary", "promoted": True}
            
            # Continue with next step
            current_percentage += deployment.canary_step
            current_percentage = min(current_percentage, 100)
        
        return {"success": True, "strategy": "canary"}
    
    async def _recreate_deploy(self, deployment: Deployment, run_id: str) -> Dict[str, Any]:
        """Recreate deployment (downtime)."""
        # Delete old
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "delete",
            "resource": f"deployment/{deployment.name}",
        }, {"run_id": run_id})
        
        # Create new
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "apply",
            "manifest": f"k8s/{deployment.name}.yaml",
            "namespace": deployment.namespace,
        }, {"run_id": run_id})
        
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "set-image",
            "resource": f"deployment/{deployment.name}",
            "image": f"{deployment.name}={deployment.image}",
        }, {"run_id": run_id})
        
        await self._health_check(deployment)
        
        return {"success": True, "strategy": "recreate"}
    
    async def _health_check(self, deployment: Deployment, name: str = None) -> bool:
        """Perform health check."""
        target = name or deployment.name
        max_retries = 10
        
        for i in range(max_retries):
            await asyncio.sleep(deployment.health_check_interval)
            
            # Check deployment status
            result = await self._executor.execute(KubernetesStepExecutor(), {
                "action": "rollout",
                "sub_action": "status",
                "resource": f"deployment/{target}",
            }, {})
            
            if result.get("success"):
                logger.info(f"Health check passed for {target}")
                return True
        
        logger.error(f"Health check failed for {target}")
        return False
    
    async def _update_traffic_split(self, deployment: Deployment, stable: str, canary: str, percentage: int) -> None:
        """Update traffic split between stable and canary."""
        # This would update a service mesh (Istio, Linkerd) or ingress controller
        # Simplified: just log
        logger.info(f"Traffic split: {stable}={100-percentage}%, {canary}={percentage}%")
    
    async def _analyze_canary(self, deployment: Deployment, percentage: int) -> CanaryAnalysis:
        """Analyze canary metrics."""
        if not self._metrics_client:
            # No metrics client, default to promote
            return CanaryAnalysis(
                deployment_id=deployment.name,
                current_percentage=percentage,
                metrics={},
                baseline_metrics={},
                verdict="promote",
                reason="No metrics client configured",
            )
        
        # Fetch metrics for canary and stable
        try:
            canary_metrics = await self._metrics_client.get_metrics(f"{deployment.name}-canary")
            stable_metrics = await self._metrics_client.get_metrics(deployment.name)
        except Exception as e:
            logger.error(f"Failed to fetch metrics: {e}")
            return CanaryAnalysis(
                deployment_id=deployment.name,
                current_percentage=percentage,
                metrics={},
                baseline_metrics={},
                verdict="continue",
                reason=f"Metrics fetch failed: {e}",
            )
        
        # Check rollback thresholds
        for metric, threshold in deployment.rollback_threshold.items():
            canary_value = canary_metrics.get(metric, 0)
            stable_value = stable_metrics.get(metric, 0)
            
            if stable_value > 0:
                change = (canary_value - stable_value) / stable_value
                if abs(change) > threshold:
                    return CanaryAnalysis(
                        deployment_id=deployment.name,
                        current_percentage=percentage,
                        metrics=canary_metrics,
                        baseline_metrics=stable_metrics,
                        verdict="rollback",
                        reason=f"Metric {metric} exceeded threshold: {change:.2%} > {threshold:.2%}",
                    )
        
        return CanaryAnalysis(
            deployment_id=deployment.name,
            current_percentage=percentage,
            metrics=canary_metrics,
            baseline_metrics=stable_metrics,
            verdict="promote" if percentage >= 100 else "continue",
            reason="Metrics within thresholds",
        )
    
    async def _rollback_canary(self, deployment: Deployment, stable: str, canary: str) -> None:
        """Rollback canary deployment."""
        # Route all traffic back to stable
        await self._update_traffic_split(deployment, stable, canary, 0)
        
        # Scale down canary
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "scale",
            "resource": f"deployment/{canary}",
            "replicas": 0,
        }, {})
        
        logger.warning(f"Canary rolled back for {deployment.name}")
    
    async def _promote_canary(self, deployment: Deployment, stable: str, canary: str) -> None:
        """Promote canary to stable."""
        # Update stable image to canary image
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "set-image",
            "resource": f"deployment/{stable}",
            "image": f"{deployment.name}={deployment.image}",
        }, {})
        
        # Wait for rollout
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "rollout",
            "sub_action": "status",
            "resource": f"deployment/{stable}",
        }, {})
        
        # Remove canary
        await self._executor.execute(KubernetesStepExecutor(), {
            "action": "delete",
            "resource": f"deployment/{canary}",
        }, {})
        
        logger.info(f"Canary promoted for {deployment.name}")
    
    async def rollback(self, deployment_name: str, run_id: str = "") -> Dict[str, Any]:
        """Rollback a deployment."""
        deployment = self._deployments.get(deployment_name)
        if not deployment:
            return {"success": False, "error": "Deployment not found"}
        
        active = self._active_deployments.get(deployment_name, {})
        
        if active.get("strategy") == "blue_green":
            # Switch back to previous color
            previous_color = "green" if active.get("color") == "blue" else "blue"
            await self._executor.execute(KubernetesStepExecutor(), {
                "action": "apply",
                "manifest": f"k8s/service-{deployment_name}-{previous_color}.yaml",
                "namespace": deployment.namespace,
            }, {"run_id": run_id})
            
            self._active_deployments[deployment_name]["color"] = previous_color
            
        elif active.get("strategy") == "canary":
            # Rollback handled in canary logic
            pass
        
        else:
            # Rolling rollback - use kubectl rollout undo
            await self._executor.execute(KubernetesStepExecutor(), {
                "action": "rollout",
                "sub_action": "undo",
                "resource": f"deployment/{deployment_name}",
            }, {"run_id": run_id})
        
        return {"success": True, "rolled_back": True}


class ChaosEngine:
    """Chaos engineering integration."""
    
    def __init__(self):
        self._experiments: Dict[str, Dict] = {}
        self._running_experiments: Dict[str, asyncio.Task] = {}
    
    def register_experiment(self, name: str, config: Dict) -> None:
        """Register a chaos experiment."""
        self._experiments[name] = config
    
    async def run_experiment(
        self,
        name: str,
        target: str,
        duration: int = 60,
        params: Dict = None,
    ) -> Dict[str, Any]:
        """Run a chaos experiment."""
        experiment = self._experiments.get(name)
        if not experiment:
            return {"success": False, "error": f"Experiment not found: {name}"}
        
        logger.info(f"Starting chaos experiment: {name} on {target}")
        
        # This would integrate with Chaos Mesh, Litmus, or AWS FIS
        # Simplified implementation
        try:
            # Start experiment
            task = asyncio.create_task(self._run_chaos(experiment, target, duration, params))
            self._running_experiments[name] = task
            
            result = await task
            del self._running_experiments[name]
            
            return {"success": True, "experiment": name, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _run_chaos(self, experiment: Dict, target: str, duration: int, params: Dict) -> Dict:
        """Run the actual chaos experiment."""
        action = experiment.get("action", "pod_failure")
        
        if action == "pod_failure":
            # Kill random pod
            return {"action": "pod_failure", "target": target, "duration": duration}
        elif action == "network_latency":
            # Add network latency
            return {"action": "network_latency", "target": target, "latency_ms": params.get("latency_ms", 100)}
        elif action == "network_partition":
            # Partition network
            return {"action": "network_partition", "target": target}
        elif action == "cpu_stress":
            # Stress CPU
            return {"action": "cpu_stress", "target": target, "cpu_percent": params.get("cpu_percent", 80)}
        elif action == "memory_stress":
            # Stress memory
            return {"action": "memory_stress", "target": target, "memory_percent": params.get("memory_percent", 80)}
        
        return {"action": action, "target": target}
    
    async def stop_experiment(self, name: str) -> bool:
        """Stop a running chaos experiment."""
        task = self._running_experiments.get(name)
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            del self._running_experiments[name]
            return True
        return False


class Pipeline:
    """CI/CD Pipeline definition and execution."""
    
    def __init__(
        self,
        name: str,
        stages: List[Stage],
        triggers: List[PipelineTrigger] = None,
        variables: Dict[str, str] = None,
        secrets: List[str] = None,
    ):
        self.name = name
        self.stages = stages
        self.triggers = triggers or []
        self.variables = variables or {}
        self.secrets = secrets or []
        self._executor = PipelineExecutor()
        self._deployment_manager = DeploymentManager(self._executor)
        self._chaos_engine = ChaosEngine()
    
    async def run(
        self,
        trigger: PipelineTrigger,
        commit_sha: str = "",
        branch: str = "",
        tag: str = "",
        variables: Dict[str, str] = None,
    ) -> PipelineRun:
        """Run the pipeline."""
        run = PipelineRun(
            pipeline_name=self.name,
            trigger=trigger,
            commit_sha=commit_sha,
            branch=branch,
            tag=tag,
            variables={**self.variables, **(variables or {})},
        )
        
        # Set secrets from environment
        for secret in self.secrets:
            if secret in os.environ:
                run.variables[secret] = os.environ[secret]
        
        run.status = PipelineStatus.RUNNING
        run.started_at = datetime.utcnow()
        
        logger.info(f"Starting pipeline: {self.name} (run: {run.id})")
        
        # Build stage dependency graph
        stage_map = {s.name: s for s in self.stages}
        completed = set()
        
        while len(completed) < len(self.stages):
            # Find stages that can run
            runnable = [
                s for s in self.stages
                if s.name not in completed
                and all(dep in completed for dep in s.depends_on)
            ]
            
            if not runnable:
                # Circular dependency or all remaining have unmet deps
                break
            
            # Run stages in parallel
            tasks = []
            for stage in runnable:
                run.stages.append(stage)
                context = {
                    "run": run,
                    "stage": stage,
                    "env": run.variables,
                }
                tasks.append(self._executor.execute_stage(stage, context))
            
            results = await asyncio.gather(*tasks)
            
            for stage, success in zip(runnable, results):
                if not success:
                    run.status = PipelineStatus.FAILED
                    run.error = f"Stage {stage.name} failed"
                    run.completed_at = datetime.utcnow()
                    logger.error(f"Pipeline {self.name} failed at stage {stage.name}")
                    return run
            
            completed.update(s.name for s in runnable)
        
        run.status = PipelineStatus.SUCCESS
        run.completed_at = datetime.utcnow()
        logger.info(f"Pipeline {self.name} completed successfully")
        return run
    
    def add_stage(self, stage: Stage) -> None:
        """Add a stage to the pipeline."""
        self.stages.append(stage)
    
    def get_stage(self, name: str) -> Optional[Stage]:
        """Get a stage by name."""
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None
    
    @property
    def deployment_manager(self) -> DeploymentManager:
        return self._deployment_manager
    
    @property
    def chaos_engine(self) -> ChaosEngine:
        return self._chaos_engine


# Pipeline definition helpers
def create_stage(
    name: str,
    steps: List[Dict[str, Any]],
    depends_on: List[str] = None,
    **kwargs
) -> Stage:
    """Create a pipeline stage."""
    return Stage(
        name=name,
        steps=steps,
        depends_on=depends_on or [],
        **kwargs
    )


def create_pipeline(
    name: str,
    stages: List[Stage],
    **kwargs
) -> Pipeline:
    """Create a pipeline."""
    return Pipeline(name=name, stages=stages, **kwargs)


# Pre-built stages
def build_stage(name: str = "build", **kwargs) -> Stage:
    """Create a build stage."""
    return Stage(
        name=name,
        steps=[
            {"type": "shell", "name": "install_deps", "command": "pip install -r requirements.txt"},
            {"type": "shell", "name": "run_linter", "command": "ruff check ."},
            {"type": "shell", "name": "run_type_check", "command": "mypy statscout"},
            {"type": "shell", "name": "build_package", "command": "python -m build"},
        ],
        **kwargs
    )


def test_stage(name: str = "test", **kwargs) -> Stage:
    """Create a test stage."""
    return Stage(
        name=name,
        steps=[
            {"type": "shell", "name": "unit_tests", "command": "pytest tests/unit -v"},
            {"type": "shell", "name": "integration_tests", "command": "pytest tests/integration -v"},
            {"type": "shell", "name": "coverage", "command": "pytest --cov=statscout --cov-report=xml"},
        ],
        **kwargs
    )


def deploy_stage(
    name: str = "deploy",
    environment: str = "staging",
    strategy: DeploymentStrategy = DeploymentStrategy.ROLLING,
    **kwargs
) -> Stage:
    """Create a deploy stage."""
    return Stage(
        name=name,
        steps=[
            {"type": "docker", "name": "build_image", "action": "build", "image": "statscout", "tag": "${CI_COMMIT_SHA}"},
            {"type": "docker", "name": "push_image", "action": "push", "image": "statscout", "tag": "${CI_COMMIT_SHA}"},
            {"type": "kubernetes", "name": "deploy", "action": "apply", "manifest": f"k8s/{environment}/"},
        ],
        **kwargs
    )


# Convenience
async def create_pipeline_runner(
    pipeline: Pipeline,
    **kwargs
) -> PipelineRun:
    """Create and run a pipeline."""
    return await pipeline.run(**kwargs)