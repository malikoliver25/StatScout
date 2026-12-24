"""
Model Selector - Uses Model Registry for champion model selection and A/B testing.

Integrates with AlphaCoordinator to provide the best model for each sport/market.
Supports canary deployments, shadow mode, and automatic rollback.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..model_registry.registry import ModelRegistry, ModelMetadata, ModelVersion, ModelStage
from ..model_registry.serving import ModelServer, ModelEndpoint, ServingConfig, create_model_server
from ..model_registry.deployment import DeploymentManager, DeploymentStrategy, DeploymentConfig, DeploymentStatus
from ..model_registry.monitoring import ModelMonitor, DriftDetector, PerformanceTracker, create_model_monitor


class ModelSelectionStrategy(str, Enum):
    """Strategy for model selection."""
    CHAMPION = "champion"           # Use production champion
    CANARY = "canary"               # Use canary (small traffic %)
    SHADOW = "shadow"               # Shadow mode (no traffic, just logging)
    A_B_TEST = "ab_test"            # A/B test variant
    LATEST = "latest"               # Latest registered version
    BEST_PERFORMING = "best_performing"  # Best by metric (win rate, ROI, etc.)


@dataclass
class ModelSelection:
    """Result of model selection."""
    model_name: str
    model_version: str
    strategy: ModelSelectionStrategy
    metadata: Dict = field(default_factory=dict)
    traffic_split: float = 1.0  # 1.0 = full traffic


@dataclass
class ModelPrediction:
    """Model prediction result."""
    model_name: str
    model_version: str
    probability: float
    edge: float
    confidence: float
    features_used: List[str]
    latency_ms: float


class ModelSelector:
    """
    Model Selector - Chooses best model from Model Registry for each prediction.
    
    Features:
    - Champion model selection per sport/market
    - Canary deployment traffic splitting
    - Shadow mode for risk-free validation
    - A/B testing support
    - Automatic rollback on performance degradation
    - Drift detection integration
    - Performance-based model promotion
    """
    
    def __init__(self, event_bus: EventBus = None):
        self.event_bus = event_bus or get_event_bus()
        self.model_registry: Optional[ModelRegistry] = None
        self.model_server: Optional[ModelServer] = None
        self.deployment_manager: Optional[DeploymentManager] = None
        self.model_monitor: Optional[ModelMonitor] = None
        self._selection_cache: Dict[str, ModelSelection] = {}
        self._selection_strategy = ModelSelectionStrategy.CHAMPION
    
    async def initialize(self) -> None:
        """Initialize Model Registry, Server, Deployment Manager, and Monitor."""
        self.model_registry = ModelRegistry()
        self.model_server = await create_model_server()
        await self.model_server.start()
        
        self.deployment_manager = DeploymentManager(
            model_server=self.model_server,
            model_registry=self.model_registry,
        )
        
        self.model_monitor = await create_model_monitor(
            model_server=self.model_server,
            drift_detector=None  # Will be created by create_model_monitor
        )
        
        # Subscribe to events
        self.event_bus.subscribe("model.select", self._on_model_select)
        self.event_bus.subscribe("model.predict", self._on_model_predict)
        self.event_bus.subscribe("model.deploy", self._on_deploy_model)
        self.event_bus.subscribe("model.rollback", self._on_rollback_model)
        
        print("[ModelSelector] Initialized with Model Registry, Server, Deployment, Monitor")
    
    async def get_best_model(self, sport: str, market: str) -> Optional[ModelSelection]:
        """Get the best model for a sport/market combination."""
        cache_key = f"{sport}:{market}"
        
        if cache_key in self._selection_cache:
            return self._selection_cache[cache_key]
        
        # Get champion model from registry
        champion = await self.model_registry.get_latest_version(f"{sport}_{market}_champion")
        
        if champion:
            selection = ModelSelection(
                model_name=f"{sport}_{market}_champion",
                model_version=champion,
                strategy=ModelSelectionStrategy.CHAMPION,
                metadata={"source": "registry_champion"},
            )
        else:
            # Fallback: try to find any production model for this sport/market
            models = await self.model_registry.list_models(stage=ModelStage.PRODUCTION)
            sport_models = [m for m in models if m.name.startswith(f"{sport}_{market}")]
            
            if sport_models:
                best = sport_models[0]
                version = await self.model_registry.get_latest_version(best.name)
                selection = ModelSelection(
                    model_name=best.name,
                    model_version=version,
                    strategy=ModelSelectionStrategy.CHAMPION,
                    metadata={"source": "registry_production"},
                )
            else:
                selection = None
        
        if selection:
            self._selection_cache[cache_key] = selection
        
        return selection
    
    async def predict(self, sport: str, market: str, features: Dict) -> Optional[ModelPrediction]:
        """Get prediction from best model for sport/market."""
        selection = await self.get_best_model(sport, market)
        
        if not selection:
            return None
        
        # Create endpoint key
        endpoint_key = f"{selection.model_name}:{selection.model_version}"
        
        # Check if model is loaded in server
        endpoint = self.model_server.get_endpoint(selection.model_name, selection.model_version)
        
        if not endpoint:
            # Load model
            model_loader = self._get_model_loader(selection.model_name)
            if model_loader:
                await self.model_server.load_model(ModelEndpoint(
                    model_name=selection.model_name,
                    version=selection.model_version,
                    stage=ModelStage.PRODUCTION,
                    traffic_split=1.0,
                ), model_loader)
        
        # Run inference
        try:
            start_time = asyncio.get_event_loop().time()
            result = await self.model_server.predict(endpoint_key, features)
            latency_ms = (asyncio.get_event_loop().time() - start_time) * 1000
            
            return ModelPrediction(
                model_name=selection.model_name,
                model_version=selection.model_version,
                probability=result.get("probability", 0.5),
                edge=result.get("edge", 0.0),
                confidence=result.get("confidence", 0.5),
                features_used=list(features.keys()),
                latency_ms=latency_ms,
            )
        except Exception as e:
            print(f"[ModelSelector] Prediction error: {e}")
            return None
    
    def _get_model_loader(self, model_name: str) -> Optional[Callable]:
        """Get model loader function for a model name."""
        # In production, this would load from MLflow/artifact store
        # For now, return a mock loader
        def mock_loader():
            class MockModel:
                def predict(self, features):
                    # Simple mock: return probability based on features
                    prob = 0.5
                    for k, v in features.items():
                        if isinstance(v, (int, float)):
                            prob += v * 0.01
                    prob = max(0.01, min(0.99, prob))
                    edge = prob - 0.5  # Simplified
                    return {"probability": prob, "edge": edge, "confidence": 0.7}
            return MockModel()
        
        return mock_loader
    
    async def deploy_canary(self, model_name: str, version: str, 
                           traffic_split: float = 0.1) -> bool:
        """Deploy a model version as canary."""
        try:
            deployment = await self.deployment_manager.create_deployment(
                DeploymentConfig(
                    model_name=model_name,
                    version=version,
                    strategy=DeploymentStrategy.CANARY,
                    traffic_split=traffic_split,
                    health_check_interval=60,
                    rollback_on_degradation=True,
                )
            )
            
            await self.deployment_manager.start_deployment(deployment.id)
            return True
        except Exception as e:
            print(f"[ModelSelector] Canary deploy error: {e}")
            return False
    
    async def promote_canary(self, deployment_id: str) -> bool:
        """Promote canary to full production."""
        try:
            await self.deployment_manager.promote(deployment_id)
            # Clear cache to force re-selection
            self._selection_cache.clear()
            return True
        except Exception as e:
            print(f"[ModelSelector] Promote error: {e}")
            return False
    
    async def rollback(self, model_name: str) -> bool:
        """Rollback model to previous version."""
        try:
            await self.deployment_manager.rollback(model_name)
            self._selection_cache.clear()
            return True
        except Exception as e:
            print(f"[ModelSelector] Rollback error: {e}")
            return False
    
    async def start_ab_test(self, model_a: str, version_a: str,
                           model_b: str, version_b: str,
                           traffic_split: float = 0.5) -> str:
        """Start A/B test between two model versions."""
        try:
            test_id = await self.model_server.create_ab_test(
                model_a, version_a, model_b, version_b, traffic_split
            )
            return test_id
        except Exception as e:
            print(f"[ModelSelector] A/B test error: {e}")
            return ""
    
    def get_model_metrics(self, model_name: str, version: str) -> Dict:
        """Get performance metrics for a model version."""
        endpoint_key = f"{model_name}:{version}"
        endpoint = self.model_server.get_endpoint(model_name, version)
        
        if not endpoint:
            return {}
        
        # Get metrics from monitor
        monitor_metrics = self.model_monitor.get_metrics(model_name, version)
        
        # Get server metrics
        server_metrics = self.model_server.get_metrics().get(endpoint_key, {})
        
        return {
            "model_name": model_name,
            "version": version,
            "monitor": monitor_metrics,
            "server": server_metrics,
        }
    
    async def auto_promote_best(self, sport: str, market: str) -> bool:
        """Automatically promote best performing model to champion."""
        try:
            models = await self.model_registry.list_models(stage=ModelStage.PRODUCTION)
            sport_models = [m for m in models if m.name.startswith(f"{sport}_{market}")]
            
            best_model = None
            best_score = -float('inf')
            
            for model in sport_models:
                metrics = self.get_model_metrics(model.name, 
                    await self.model_registry.get_latest_version(model.name))
                
                # Score by win rate * ROI (or custom metric)
                score = metrics.get("win_rate", 0) * metrics.get("roi", 0)
                if score > best_score:
                    best_score = score
                    best_model = model
            
            if best_model:
                # Promote to champion
                await self.model_registry.transition_stage(
                    best_model.name,
                    await self.model_registry.get_latest_version(best_model.name),
                    ModelStage.PRODUCTION
                )
                self._selection_cache.clear()
                return True
            
        except Exception as e:
            print(f"[ModelSelector] Auto-promote error: {e}")
        
        return False
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_model_select(self, event: Event) -> None:
        """Handle model selection request."""
        sport = event.data.get("sport")
        market = event.data.get("market")
        
        selection = await self.get_best_model(sport, market)
        
        await self.event_bus.publish("model.select_response", {
            "request_id": event.data.get("request_id"),
            "selection": selection.__dict__ if selection else None,
        })
    
    async def _on_model_predict(self, event: Event) -> None:
        """Handle prediction request."""
        sport = event.data.get("sport")
        market = event.data.get("market")
        features = event.data.get("features", {})
        
        prediction = await self.predict(sport, market, features)
        
        await self.event_bus.publish("model.predict_response", {
            "request_id": event.data.get("request_id"),
            "prediction": prediction.__dict__ if prediction else None,
        })
    
    async def _on_deploy_model(self, event: Event) -> None:
        """Handle model deployment request."""
        model_name = event.data.get("model_name")
        version = event.data.get("version")
        strategy = event.data.get("strategy", "canary")
        traffic_split = event.data.get("traffic_split", 0.1)
        
        success = False
        if strategy == "canary":
            success = await self.deploy_canary(model_name, version, traffic_split)
        elif strategy == "ab_test":
            success = bool(await self.start_ab_test(...))
        elif strategy == "promote":
            success = await self.promote_canary(event.data.get("deployment_id"))
        
        await self.event_bus.publish("model.deploy_response", {
            "request_id": event.data.get("request_id"),
            "success": success,
        })
    
    async def _on_rollback_model(self, event: Event) -> None:
        """Handle rollback request."""
        model_name = event.data.get("model_name")
        
        success = await self.rollback(model_name)
        
        await self.event_bus.publish("model.rollback_response", {
            "request_id": event.data.get("request_id"),
            "success": success,
        })


# Global instance
_model_selector: Optional[ModelSelector] = None


async def get_model_selector(event_bus: EventBus = None) -> ModelSelector:
    """Get or create global model selector."""
    global _model_selector
    if _model_selector is None:
        _model_selector = ModelSelector(event_bus)
        await _model_selector.initialize()
    return _model_selector


async def create_model_selector(event_bus: EventBus = None) -> ModelSelector:
    """Create and initialize ModelSelector."""
    selector = ModelSelector(event_bus)
    await selector.initialize()
    return selector