"""
Active Learning Agent
=====================

Queries the most informative samples for labeling to improve model performance
with minimal labeling effort.

Based on active learning literature: uncertainty sampling, query-by-committee,
expected model change, expected error reduction, Bayesian active learning.

Key features:
- Multiple query strategies: uncertainty, diversity, expected improvement
- Human-in-the-loop labeling interface
- Budget-aware querying
- Continuous learning loop
- Multi-sport/market support
"""

from __future__ import annotations

import asyncio
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Query Strategies
# ============================================================

class QueryStrategy:
    """Base class for active learning query strategies."""
    
    def __init__(self, name: str):
        self.name = name
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, 
              **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns: (indices, scores) of selected samples
        """
        raise NotImplementedError


class UncertaintySampling(QueryStrategy):
    """Query samples where model is most uncertain."""
    
    def __init__(self, uncertainty_measure: str = "entropy"):
        super().__init__("uncertainty_sampling")
        self.uncertainty_measure = uncertainty_measure
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # Get prediction probabilities
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X_unlabeled)
        else:
            # For regression, use prediction variance
            preds = model.predict(X_unlabeled)
            return np.argsort(np.abs(preds))[:n_queries], np.ones(n_queries)
        
        if self.uncertainty_measure == "entropy":
            # Entropy: -sum(p * log(p))
            uncertainties = -np.sum(probs * np.log(probs + 1e-10), axis=1)
        elif self.uncertainty_measure == "margin":
            # Margin: 1 - (p_max - p_2nd_max)
            sorted_probs = np.sort(probs, axis=1)[:, ::-1]
            uncertainties = 1 - (sorted_probs[:, 0] - sorted_probs[:, 1])
        elif self.uncertainty_measure == "least_confident":
            uncertainties = 1 - np.max(probs, axis=1)
        else:
            uncertainties = -np.sum(probs * np.log(probs + 1e-10), axis=1)
        
        indices = np.argsort(uncertainties)[::-1][:n_queries]
        scores = uncertainties[indices]
        return indices, scores


class QueryByCommittee(QueryStrategy):
    """Query samples with maximum disagreement among committee members."""
    
    def __init__(self, committee_models: List = None):
        super().__init__("query_by_committee")
        self.committee_models = committee_models or []
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        if not self.committee_models:
            return np.array([]), np.array([])
        
        # Get predictions from all committee members
        all_probs = []
        for committee_model in self.committee_models:
            if hasattr(committee_model, 'predict_proba'):
                probs = committee_model.predict_proba(X_unlabeled)
            else:
                preds = committee_model.predict(X_unlabeled)
                probs = np.column_stack([1 - preds, preds])
            all_probs.append(probs)
        
        all_probs = np.array(all_probs)  # (n_committee, n_samples, n_classes)
        
        # Vote entropy: entropy of average predictions
        mean_probs = np.mean(all_probs, axis=0)
        vote_entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-10), axis=1)
        
        # KL divergence from consensus
        kl_divs = np.mean([
            np.sum(p * np.log(p / (mean_probs + 1e-10) + 1e-10), axis=1)
            for p in all_probs
        ], axis=0)
        
        # Combined score
        scores = vote_entropy + kl_divs
        indices = np.argsort(scores)[::-1][:n_queries]
        return indices, scores[indices]


class ExpectedModelChange(QueryStrategy):
    """Query samples that would most change the model if labeled."""
    
    def __init__(self, gradient_model=None):
        super().__init__("expected_model_change")
        self.gradient_model = gradient_model
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # Approximate expected model change using gradient norm
        # For linear models: gradient = x * (pred - y)
        # For neural nets: use gradient of loss w.r.t parameters
        
        if hasattr(model, 'coef_'):
            # Linear model: expected gradient norm
            scores = np.linalg.norm(X_unlabeled, axis=1)
        else:
            # Default: use prediction variance as proxy
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X_unlabeled)
                scores = -np.sum(probs * np.log(probs + 1e-10), axis=1)
            else:
                preds = model.predict(X_unlabeled)
                scores = np.abs(preds - np.mean(preds))
        
        indices = np.argsort(scores)[::-1][:n_queries]
        return indices, scores[indices]


class DiversitySampling(QueryStrategy):
    """Query diverse samples to cover the input space."""
    
    def __init__(self, method: str = "kmeans"):
        super().__init__("diversity_sampling")
        self.method = method
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        if self.method == "kmeans":
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=n_queries, random_state=42)
            clusters = kmeans.fit_predict(X_unlabeled)
            
            # Pick one sample from each cluster (closest to centroid)
            indices = []
            for i in range(n_queries):
                cluster_mask = clusters == i
                if np.any(cluster_mask):
                    cluster_points = X_unlabeled[cluster_mask]
                    centroid = kmeans.cluster_centers_[i]
                    dists = np.linalg.norm(cluster_points - centroid, axis=1)
                    idx = np.where(cluster_mask)[0][np.argmin(dists)]
                    indices.append(idx)
            
            return np.array(indices), np.ones(len(indices))
        
        elif self.method == "furthest":
            # Greedy furthest point sampling
            selected = [0]
            for _ in range(n_queries - 1):
                dists = np.min(np.linalg.norm(X_unlabeled - X_unlabeled[selected][:, np.newaxis], axis=2), axis=0)
                next_idx = np.argmax(dists)
                selected.append(next_idx)
            
            return np.array(selected), np.ones(len(selected))
        
        return np.array([0]), np.array([1.0])


class ExpectedErrorReduction(QueryStrategy):
    """Query samples that maximally reduce expected generalization error."""
    
    def __init__(self):
        super().__init__("expected_error_reduction")
    
    def query(self, model, X_unlabeled: np.ndarray, n_queries: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # Approximation: use uncertainty + diversity
        uncertainty = UncertaintySampling("entropy")
        diversity = DiversitySampling("kmeans")
        
        unc_indices, unc_scores = uncertainty.query(model, X_unlabeled, n_queries * 2)
        div_indices, div_scores = diversity.query(model, X_unlabeled[unc_indices], n_queries)
        
        final_indices = unc_indices[div_indices]
        return final_indices, unc_scores[div_indices]


# ============================================================
# Active Learning Agent
# ============================================================

@dataclass
class LabelingTask:
    """A labeling task for human review."""
    task_id: str
    sample_indices: np.ndarray
    features: np.ndarray
    model_predictions: np.ndarray
    query_strategy: str
    created_at: datetime
    status: str = "pending"  # pending, completed, skipped
    labels: Optional[np.ndarray] = None
    completed_at: Optional[datetime] = None


class ActiveLearningAgent(Agent):
    """
    Active learning for sports betting models.
    
    Features:
    - Multiple query strategies (uncertainty, committee, diversity, etc.)
    - Human-in-the-loop labeling queue
    - Budget-aware querying
    - Continuous learning loop
    - Multi-sport/market support
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("active_learning", event_bus, config)
        
        self.config = config or {}
        self.max_budget_per_day = config.get("max_budget_per_day", 50)
        self.min_confidence_threshold = config.get("min_confidence_threshold", 0.6)
        self.retrain_threshold = config.get("retrain_threshold", 100)
        
        # Query strategies
        self.strategies = {
            "uncertainty": UncertaintySampling("entropy"),
            "margin": UncertaintySampling("margin"),
            "least_confident": UncertaintySampling("least_confident"),
            "diversity": DiversitySampling("kmeans"),
            "expected_error": ExpectedErrorReduction(),
        }
        
        # Active labeling tasks
        self.labeling_tasks: Dict[str, LabelingTask] = {}
        self.completed_tasks: List[LabelingTask] = []
        
        # Models being trained
        self.models: Dict[str, Any] = {}
        self.unlabeled_pools: Dict[str, np.ndarray] = {}
        
        # Query strategy per sport/market
        self.strategy_per_market: Dict[str, str] = {}
        
        # Metrics
        self.metrics = {
            "total_queries": 0,
            "labels_collected": 0,
            "models_retrained": 0,
            "budget_used": 0,
        }
    
    async def start(self) -> None:
        await super().start()
        
        # Subscribe to events
        self.event_bus.subscribe("model.unlabeled_pool", self._on_unlabeled_pool)
        self.event_bus.subscribe("active_learning.label", self._on_label)
        self.event_bus.subscribe("active_learning.query", self._on_query_request)
        self.event_bus.subscribe("model.trained", self._on_model_trained)
        self.event_bus.subscribe("daily.budget_reset", self._on_budget_reset)
        
        self.logger.info("Active Learning Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        await super().stop(timeout)
        self.logger.info("Active Learning Agent stopped")
    
    def _get_strategy(self, sport: str, market: str) -> QueryStrategy:
        """Get query strategy for sport/market."""
        key = f"{sport}:{market}"
        strategy_name = self.strategy_per_market.get(key, "uncertainty")
        return self.strategies.get(strategy_name, self.strategies["uncertainty"])
    
    async def _on_unlabeled_pool(self, event: Event) -> None:
        """Receive unlabeled pool for a sport/market."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        features = data.get("features")
        
        if not all([sport, market, features is not None]):
            return
        
        key = f"{sport}:{market}"
        self.unlabeled_pools[key] = np.array(features)
        
        # Auto-query if budget available
        await self._auto_query(key)
    
    async def _auto_query(self, key: str):
        """Automatically query most informative samples."""
        if key not in self.unlabeled_pools:
            return
        
        # Check daily budget
        if self.metrics["budget_used"] >= self.max_budget_per_day:
            return
        
        X_unlabeled = self.unlabeled_pools[key]
        if len(X_unlabeled) == 0:
            return
        
        # Get model for this market (from registry)
        sport, market = key.split(":")
        model_key = f"{sport}:{market}"
        
        # For now, use a simple model placeholder
        # In production, get from model registry
        model = self.models.get(model_key)
        if model is None:
            return
        
        # Select strategy
        sport, market = key.split(":")
        strategy = self._get_strategy(sport, market)
        
        # Query
        n_queries = min(10, len(self.unlabeled_pools[key]), self.max_budget_per_day - self.metrics["budget_used"])
        if n_queries <= 0:
            return
        
        indices, scores = strategy.query(model, X_unlabeled, n_queries)
        
        # Create labeling task
        task_id = f"task_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{key}"
        task = LabelingTask(
            task_id=task_id,
            sample_indices=indices,
            features=X_unlabeled[indices],
            model_predictions=model.predict(X_unlabeled[indices]) if hasattr(model, 'predict') else np.zeros(len(indices)),
            query_strategy=strategy.name,
            created_at=datetime.utcnow(),
        )
        
        self.labeling_tasks[task_id] = task
        self.metrics["budget_used"] += len(indices)
        self.metrics["total_queries"] += len(indices)
        
        # Publish labeling task
        await self.event_bus.publish("active_learning.task_created", {
            "task_id": task_id,
            "features": task.features.tolist(),
            "model_predictions": task.model_predictions.tolist(),
            "query_strategy": strategy.name,
            "created_at": task.created_at.isoformat(),
        })
        
        self.logger.info(f"Created labeling task {task_id} with {len(indices)} samples")
    
    async def _on_label(self, event: Event) -> None:
        """Receive labels for a task."""
        data = event.data
        task_id = data.get("task_id")
        labels = data.get("labels")
        
        if task_id not in self.labeling_tasks:
            return
        
        task = self.labeling_tasks[task_id]
        task.labels = np.array(labels)
        task.status = "completed"
        task.completed_at = datetime.utcnow()
        
        self.completed_tasks.append(task)
        del self.labeling_tasks[task_id]
        
        self.metrics["labels_collected"] += len(labels)
        
        # Add to training data
        sport, market = task.query_strategy.split(":") if ":" in task.query_strategy else ("unknown", "unknown")
        key = f"{sport}:{market}"
        
        await self.event_bus.publish("model.training_data", {
            "sport": sport,
            "market": market,
            "features": task.features.tolist(),
            "targets": labels,
            "source": "active_learning",
        })
        
        # Check if retrain needed
        if len(self.completed_tasks) % self.retrain_threshold == 0:
            await self._trigger_retrain(key)
    
    async def _on_model_trained(self, event: Event) -> None:
        """Update model reference."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        model = data.get("model")
        
        if sport and market and model:
            key = f"{sport}:{market}"
            self.models[key] = model
    
    async def _on_query_request(self, event: Event) -> None:
        """Manual query request."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        n_queries = data.get("n_queries", 10)
        
        key = f"{sport}:{market}"
        if key in self.unlabeled_pools:
            # Manual query with specific count
            pass
    
    async def _on_budget_reset(self, event: Event) -> None:
        """Reset daily budget."""
        self.metrics["budget_used"] = 0
        self.logger.info("Daily budget reset")
    
    async def _trigger_retrain(self, key: str):
        """Trigger model retrain."""
        await self.event_bus.publish("model.retrain_request", {
            "sport": key.split(":")[0],
            "market": key.split(":")[1],
            "source": "active_learning",
        })
        self.metrics["models_retrained"] += 1
    
    def get_metrics(self) -> Dict:
        return {
            **self.metrics,
            "pending_tasks": len(self.labeling_tasks),
            "unlabeled_pool_sizes": {k: len(v) for k, v in self.unlabeled_pools.items()},
        }


def create_active_learning_agent(event_bus: EventBus, config: Dict = None) -> ActiveLearningAgent:
    return ActiveLearningAgent(event_bus, config or {})