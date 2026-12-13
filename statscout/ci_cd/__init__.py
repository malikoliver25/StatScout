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
from .pipeline import (
    Pipeline,
    PipelineRun,
    Stage,
    PipelineTrigger,
    Artifact,
    Deployment,
    CanaryAnalysis,
    PipelineStatus,
    StageStatus,
    DeploymentStrategy,
    ApprovalStatus,
    StepExecutor,
    ShellStepExecutor,
    DockerStepExecutor,
    KubernetesStepExecutor,
    PipelineExecutor,
    DeploymentManager,
    ChaosEngine,
    create_stage,
    create_pipeline,
    build_stage,
    test_stage,
    deploy_stage,
    create_pipeline_runner,
)

__all__ = [
    "Pipeline",
    "PipelineRun",
    "Stage",
    "PipelineTrigger",
    "Artifact",
    "Deployment",
    "CanaryAnalysis",
    "PipelineStatus",
    "StageStatus",
    "DeploymentStrategy",
    "ApprovalStatus",
    "StepExecutor",
    "ShellStepExecutor",
    "DockerStepExecutor",
    "KubernetesStepExecutor",
    "PipelineExecutor",
    "DeploymentManager",
    "ChaosEngine",
    "create_stage",
    "create_pipeline",
    "build_stage",
    "test_stage",
    "deploy_stage",
    "create_pipeline_runner",
]

__version__ = "1.0.0"