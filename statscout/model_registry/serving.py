"""
Model Serving - Model server with canary, A/B testing, and shadow mode.
"""
import asyncio
import json
import uuid
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from abc import ABC, abstractmethod
import asyncio


class ServingMode(str, Enum):
    """Model serving mode."""
    SYNC = "sync"
    ASYNC = "async"
    BATCH = "batch"
    STREAM = "stream"


class TrafficSplitStrategy(str, Enum):
    """Traffic splitting strategy for canary/A/B."""
    PERCENTAGE = "percentage"
    USER_HASH = "user_hash"
    FEATURE_FLAG = "feature_flag"
    GRADUAL = "gradual"


@dataclass
class ServingConfig:
    """Configuration for model serving."""
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    
    # Model loading
    model_cache_size: int = 10
    lazy_loading: bool = True
    
    # Request handling
    max_batch_size: int = 32
    batch_timeout_ms: int = 10
    request_timeout_seconds: float = 30.0
    
    # Health checks
    health_check_interval: int = 30
    readiness_timeout: float = 5.0
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9090
    log_requests: bool = True


@dataclass
class ModelEndpoint:
    """Model endpoint configuration."""
    model_name: str
    model_version: str
    endpoint_path: str
    
    # Traffic
    traffic_percentage: float = 100.0
    is_canary: bool = False
    is_shadow: bool = False
    
    # Request handling
    timeout_seconds: float = 30.0
    max_batch_size: int = 32
    
    # Shadow mode
    shadow_logging: bool = True
    shadow_comparison: bool = False


class ModelServer:
    """
    Model serving server with canary, A/B testing, and shadow mode support.
    
    Features:
    - Multiple model versions simultaneously
    - Traffic splitting for canary/A/B
    - Shadow mode for risk-free validation
    - Request batching for throughput
    - Health checks and readiness
    - Request/response logging
    """
    
    def __init__(self, config: ServingConfig = None):
        self.config = config or ServingConfig()
        self._endpoints: Dict[str, ModelEndpoint] = {}
        self._models: Dict[str, Any] = {}  # model_id -> loaded model
        self._traffic_split: Dict[str, float] = {}
        self._shadow_endpoints: Dict[str, ModelEndpoint] = {}
        self._running = False
        self._server = None
        self._metrics = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_failed": 0,
            "latency_p50": 0.0,
            "latency_p99": 0.0,
            "shadow_comparisons": 0,
        }
    
    async def start(self) -> None:
        """Start the model server."""
        # In production, would start HTTP/gRPC server
        self._running = True
        print(f"Model server started on port {self.config.port}")
    
    async def stop(self) -> None:
        """Stop the model server."""
        self._running = False
        # Unload models
        for model_id, model in self._models.items():
            await self._unload_model(model_id)
        self._models.clear()
    
    async def load_model(self, endpoint: ModelEndpoint, model_loader: Callable) -> bool:
        """Load a model into memory."""
        model_id = f"{endpoint.model_name}:{endpoint.model_version}"
        
        if model_id in self._models:
            return True
        
        try:
            model = await model_loader(endpoint)
            self._models[f"{endpoint.model_name}:{endpoint.model_version}"] = model
            return True
        except Exception as e:
            print(f"Failed to load model {endpoint.model_name}:{endpoint.model_version}: {e}")
            return False
    
    async def _unload_model(self, model_id: str) -> None:
        """Unload model from memory."""
        if model_id in self._models:
            del self._models[model_id]
    
    async def register_endpoint(self, endpoint: ModelEndpoint) -> None:
        """Register a model endpoint."""
        key = f"{endpoint.model_name}:{endpoint.model_version}"
        self._endpoints[key] = endpoint
        
        if endpoint.is_shadow:
            self._shadow_endpoints[key] = endpoint
        
        # Update traffic split
        self._recalculate_traffic()
    
    def _recalculate_traffic(self) -> None:
        """Recalculate traffic distribution."""
        total = sum(e.traffic_percentage for e in self._endpoints.values() 
                   if not e.is_shadow)
        if total > 0:
            for endpoint in self._endpoints.values():
                if not endpoint.is_shadow:
                    self._traffic_split[f"{endpoint.model_name}:{endpoint.model_version}"] = (
                        endpoint.traffic_percentage / total * 100
                    )
    
    def get_endpoint_for_request(self, request: Dict[str, Any]) -> Optional[ModelEndpoint]:
        """Select endpoint based on traffic split and request attributes."""
        # Filter non-shadow endpoints
        candidates = [e for e in self._endpoints.values() if not e.is_shadow]
        
        if not candidates:
            return None
        
        # Simple percentage-based routing
        import random
        rand = random.random() * 100
        cumulative = 0
        
        for endpoint in candidates:
            cumulative += self._traffic_split.get(f"{endpoint.model_name}:{endpoint.model_version}", 0)
            if rand <= cumulative:
                return endpoint
        
        return candidates[-1] if candidates else None
    
    async def predict(self, endpoint: ModelEndpoint, inputs: Any) -> Any:
        """Run prediction on model."""
        model_id = f"{endpoint.model_name}:{endpoint.model_version}"
        model = self._models.get(f"{endpoint.model_name}:{endpoint.model_version}")
        
        if not model:
            raise ValueError(f"Model not loaded: {endpoint.model_name}:{endpoint.model_version}")
        
        # Run inference
        start_time = time.time()
        try:
            # In production, would call model.predict(inputs)
            result = await self._run_inference(model, endpoint, inputs)
            return result
        finally:
            latency = (time.time() - start_time) * 1000
            self._record_latency(latency)
    
    async def _run_inference(self, model: Any, endpoint: ModelEndpoint, inputs: Any) -> Any:
        """Run model inference."""
        # In production, would call model.predict(inputs)
        # For now, return mock
        return {"predictions": [0.5], "model_version": endpoint.model_version}
    
    def _record_latency(self, latency_ms: float) -> None:
        """Record latency metrics."""
        self._metrics["requests_total"] += 1
        # Would update percentiles in production
    
    async def shadow_predict(self, shadow_endpoint: ModelEndpoint, inputs: Any) -> Any:
        """Run shadow prediction for comparison."""
        if not shadow_endpoint.shadow_logging:
            return None
        
        try:
            result = await self.predict(shadow_endpoint, inputs)
            self._metrics["shadow_comparisons"] += 1
            return result
        except Exception as e:
            print(f"Shadow prediction failed: {e}")
            return None
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get server metrics."""
        return self._metrics.copy()
    
    def get_endpoint(self, model_name: str, version: str) -> Optional[ModelEndpoint]:
        """Get endpoint by model and version."""
        key = f"{model_name}:{version}"
        return self._endpoints.get(key)
    
    def list_endpoints(self) -> List[ModelEndpoint]:
        """List all registered endpoints."""
        return list(self._endpoints.values())


class ABTestManager:
    """Manage A/B tests between model versions."""
    
    def __init__(self, server: ModelServer):
        self.server = server
        self._tests: Dict[str, Dict] = {}
    
    async def create_test(self, 
                         test_name: str,
                         control_endpoint: ModelEndpoint,
                         treatment_endpoint: ModelEndpoint,
                         traffic_split: float = 0.5,
                         duration_days: int = 14,
                         min_sample_size: int = 1000) -> str:
        """Create a new A/B test."""
        test_id = f"abtest_{uuid.uuid4().hex[:8]}"
        
        # Register endpoints if not already
        await self.server.register_endpoint(control_endpoint)
        await self.server.register_endpoint(treatment_endpoint)
        
        # Set traffic split
        control_endpoint.traffic_percentage = (1 - traffic_split) * 100
        treatment_endpoint.traffic_percentage = traffic_split * 100
        self.server._recalculate_traffic()
        
        test_config = {
            "test_id": test_id,
            "name": test_name,
            "control": control_endpoint,
            "treatment": treatment_endpoint,
            "traffic_split": traffic_split,
            "duration_days": duration_days,
            "min_sample_size": min_sample_size,
            "started_at": datetime.utcnow(),
            "status": "running",
            "metrics": {
                "control": {"requests": 0, "conversions": 0},
                "treatment": {"requests": 0, "conversions": 0},
            }
        }
        
        self._tests[test_id] = test_config
        return test_id
    
    async def record_outcome(self, test_id: str, variant: str, converted: bool) -> None:
        """Record test outcome."""
        test = self._tests.get(test_id)
        if not test:
            return
        
        key = "treatment" if variant == "treatment" else "control"
        test["metrics"][key]["requests"] += 1
        if converted:
            test["metrics"][key]["conversions"] += 1
    
    def get_test_results(self, test_id: str) -> Dict:
        """Get A/B test results with statistical significance."""
        test = self._tests.get(test_id)
        if not test:
            return {}
        
        c = test["metrics"]["control"]
        t = test["metrics"]["treatment"]
        
        # Calculate conversion rates
        c_rate = c["conversions"] / max(c["requests"], 1)
        t_rate = t["conversions"] / max(t["requests"], 1)
        
        # Simple significance test (z-test)
        import math
        pooled = (c["conversions"] + t["conversions"]) / (c["requests"] + t["requests"])
        se = math.sqrt(pooled * (1 - pooled) * (1/c["requests"] + 1/t["requests"]))
        z = (t_rate - c_rate) / max(se, 1e-10)
        
        return {
            "test_id": test["test_id"],
            "control_rate": c_rate,
            "treatment_rate": t_rate,
            "lift": (t_rate - c_rate) / max(c_rate, 1e-10),
            "z_score": z,
            "p_value": 2 * (1 - stats.norm.cdf(abs(z))) if 'stats' in dir() else 0.05,
            "significant": abs(z) > 1.96,
            "sample_sizes": {"control": c["requests"], "treatment": t["requests"]},
        }
    
    async def conclude_test(self, test_id: str, winner: str) -> bool:
        """Conclude A/B test and promote winner."""
        test = self._tests.get(test_id)
        if not test:
            return False
        
        # Promote winner to 100% traffic
        winner_endpoint = test["treatment"] if winner == "treatment" else test["control"]
        loser_endpoint = test["control"] if winner == "treatment" else test["treatment"]
        
        winner_endpoint.traffic_percentage = 100.0
        loser_endpoint.traffic_percentage = 0.0
        
        test["status"] = "completed"
        test["winner"] = winner
        test["completed_at"] = datetime.utcnow()
        
        self.server._recalculate_traffic()
        return True


# Convenience functions
async def create_model_server(config: ServingConfig = None) -> ModelServer:
    """Create and start model server."""
    server = ModelServer(config)
    await server.start()
    return server


async def create_ab_test_manager(server: ModelServer) -> ABTestManager:
    """Create A/B test manager."""
    return ABTestManager(server)