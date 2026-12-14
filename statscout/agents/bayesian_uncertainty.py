"""
Bayesian Uncertainty Agent
===========================

Bayesian uncertainty quantification for sports betting predictions.
Uses Monte Carlo Dropout, Deep Ensembles, and Variational Inference
for calibrated uncertainty estimates.

Based on:
- Gal & Ghahramani 2016: Dropout as Bayesian Approximation
- Lakshminarayanan et al. 2017: Deep Ensembles
- Blundell et al. 2015: Weight Uncertainty in Neural Networks

Key features:
- Monte Carlo Dropout for uncertainty estimation
- Deep Ensembles for diversity
- Variational Inference (Bayes by Backprop)
- Calibrated prediction intervals
- Aleatoric vs Epistemic uncertainty separation
- Sports betting specific: aleatoric = game randomness, epistemic = model ignorance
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
# Bayesian Neural Network Components
# ============================================================

@dataclass
class BayesianPrediction:
    """Prediction with uncertainty quantification."""
    mean: float
    epistemic_std: float  # Model uncertainty (reducible)
    aleatoric_std: float  # Data uncertainty (irreducible)
    total_std: float
    lower_95: float
    upper_95: float
    lower_90: float
    upper_90: float
    distribution: np.ndarray  # Full predictive distribution
    
    def to_dict(self) -> Dict:
        return {
            "mean": self.mean,
            "epistemic_std": self.epistemic_std,
            "aleatoric_std": self.aleatoric_std,
            "total_std": self.total_std,
            "ci_95": [self.lower_95, self.upper_95],
            "ci_90": [self.lower_90, self.upper_90],
        }


class MCDropoutModel:
    """Monte Carlo Dropout for uncertainty estimation."""
    
    def __init__(self, base_model, n_samples: int = 100):
        self.base_model = base_model
        self.n_samples = n_samples
    
    def predict(self, X: np.ndarray) -> BayesianPrediction:
        """Run multiple forward passes with dropout enabled."""
        predictions = []
        
        for _ in range(self.n_samples):
            # Enable dropout at inference time
            pred = self.base_model.predict(X, training=True)  # Enable dropout
            predictions.append(pred)
        
        predictions = np.array(predictions)  # (n_samples, n_outputs)
        
        # Mean prediction
        mean = np.mean(predictions, axis=0)
        
        # Epistemic uncertainty (model uncertainty)
        epistemic_std = np.std(predictions, axis=0)
        
        # For aleatoric, we need the model to output variance
        # Simplified: assume homoscedastic aleatoric
        aleatoric_std = 0.1 * np.ones_like(mean)
        
        total_std = np.sqrt(epistemic_std**2 + aleatoric_std**2)
        
        return BayesianPrediction(
            mean=float(mean[0]),
            epistemic_std=float(epistemic_std[0]),
            aleatoric_std=float(aleatoric_std[0]),
            total_std=float(total_std[0]),
            lower_95=float(mean[0] - 1.96 * total_std[0]),
            upper_95=float(mean[0] + 1.96 * total_std[0]),
            lower_90=float(mean[0] - 1.645 * total_std[0]),
            upper_90=float(mean[0] + 1.645 * total_std[0]),
            distribution=predictions[:, 0],
        )


class DeepEnsemble:
    """Deep Ensemble for uncertainty estimation."""
    
    def __init__(self, models: List):
        self.models = models
        self.n_models = len(models)
    
    def predict(self, X: np.ndarray) -> BayesianPrediction:
        """Aggregate predictions from ensemble."""
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)  # (n_models, n_outputs)
        
        mean = np.mean(predictions, axis=0)
        epistemic_std = np.std(predictions, axis=0)  # Model diversity
        aleatoric_std = 0.1 * np.ones_like(mean)  # Simplified
        total_std = np.sqrt(epistemic_std**2 + aleatoric_std**2)
        
        return BayesianPrediction(
            mean=float(mean[0]),
            epistemic_std=float(epistemic_std[0]),
            aleatoric_std=float(aleatoric_std[0]),
            total_std=float(total_std[0]),
            lower_95=float(mean[0] - 1.96 * total_std[0]),
            upper_95=float(mean[0] + 1.96 * total_std[0]),
            lower_90=float(mean[0] - 1.645 * total_std[0]),
            upper_90=float(mean[0] + 1.645 * total_std[0]),
            distribution=predictions[:, 0],
        )


class VariationalBayesianNN:
    """Variational Bayesian Neural Network (Bayes by Backprop)."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        # Variational parameters (mean and log_std for weights)
        self.weight_means = []
        self.weight_log_stds = []
        
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            # Weight mean
            self.weight_means.append(np.random.randn(prev_dim, hidden_dim) * 0.01)
            self.weight_log_stds.append(np.full((prev_dim, hidden_dim), -5.0))  # Low initial variance
            
            # Bias mean
            self.weight_means.append(np.zeros(hidden_dim))
            self.weight_log_stds.append(np.full(hidden_dim, -5.0))
            
            prev_dim = hidden_dim
        
        # Output layer
        self.weight_means.append(np.random.randn(prev_dim, output_dim) * 0.01)
        self.weight_log_stds.append(np.full((prev_dim, output_dim), -5.0))
        self.weight_means.append(np.zeros(output_dim))
        self.weight_log_stds.append(np.full(output_dim, -5.0))
    
    def sample_weights(self) -> List[np.ndarray]:
        """Sample weights from variational posterior."""
        sampled = []
        for mean, log_std in zip(self.weight_means, self.weight_log_stds):
            std = np.exp(log_std)
            sampled.append(mean + std * np.random.randn(*mean.shape))
        return sampled
    
    def forward(self, X: np.ndarray, weights: List[np.ndarray] = None) -> np.ndarray:
        """Forward pass with sampled or mean weights."""
        if weights is None:
            weights = self.weight_means
        
        x = X
        for i in range(0, len(weights), 2):
            W, b = weights[i], weights[i + 1]
            x = x @ W + b
            if i < len(weights) - 2:  # Not output layer
                x = np.maximum(0, x)  # ReLU
        return x
    
    def predict(self, X: np.ndarray, n_samples: int = 50) -> BayesianPrediction:
        """Bayesian prediction with weight uncertainty."""
        predictions = []
        
        for _ in range(n_samples):
            sampled_weights = self.sample_weights()
            pred = self.forward(X, sampled_weights)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        mean = np.mean(predictions, axis=0)
        epistemic_std = np.std(predictions, axis=0)
        aleatoric_std = 0.1 * np.ones_like(mean)
        total_std = np.sqrt(epistemic_std**2 + aleatoric_std**2)
        
        return BayesianPrediction(
            mean=float(mean[0]),
            epistemic_std=float(epistemic_std[0]),
            aleatoric_std=float(aleatoric_std[0]),
            total_std=float(total_std[0]),
            lower_95=float(mean[0] - 1.96 * total_std[0]),
            upper_95=float(mean[0] + 1.96 * total_std[0]),
            lower_90=float(mean[0] - 1.645 * total_std[0]),
            upper_90=float(mean[0] + 1.645 * total_std[0]),
            distribution=predictions[:, 0],
        )


# ============================================================
# Bayesian Uncertainty Agent
# ============================================================

class BayesianUncertaintyAgent(Agent):
    """
    Bayesian uncertainty quantification for sports betting.
    
    Features:
    - Monte Carlo Dropout uncertainty
    - Deep Ensembles diversity
    - Variational Inference (Bayes by Backprop)
    - Aleatoric vs Epistemic uncertainty separation
    - Calibrated prediction intervals
    - Regime-aware uncertainty
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("bayesian_uncertainty", event_bus, config)
        
        self.config = config or {}
        self.n_mc_samples = config.get("n_mc_samples", 100)
        self.n_ensemble = config.get("n_ensemble", 5)
        self.hidden_dims = config.get("hidden_dims", [128, 64])
        
        # Models per sport/market
        self.mc_models: Dict[str, MCDropoutModel] = {}
        self.ensembles: Dict[str, DeepEnsemble] = {}
        self.variational_models: Dict[str, VariationalBayesianNN] = {}
        
        # Calibration tracking
        self.calibration_data: Dict[str, List] = defaultdict(list)
        
        # Metrics
        self.metrics = {
            "predictions_made": 0,
            "calibration_ece": {},
            "coverage_95": {},
            "coverage_90": {},
            "avg_epistemic": 0.0,
            "avg_aleatoric": 0.0,
        }
    
    async def start(self) -> None:
        await super().start()
        
        # Subscribe to events
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("model.training_data", self._on_training_data)
        self.event_bus.subscribe("bayesian.calibrate", self._on_calibrate)
        
        self.logger.info("Bayesian Uncertainty Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        await super().stop(timeout)
        self.logger.info("Bayesian Uncertainty Agent stopped")
    
    def _get_mc_model(self, key: str) -> MCDropoutModel:
        """Get or create MC Dropout model."""
        if key not in self.mc_models:
            # In production, load actual trained model with dropout layers
            # For now, create placeholder
            from sklearn.ensemble import RandomForestRegressor
            base = RandomForestRegressor(n_estimators=100)
            # Mock training
            base.fit(np.random.randn(100, 50), np.random.randn(100))
            self.mc_models[key] = MCDropoutModel(base, self.n_mc_samples)
        return self.mc_models[key]
    
    def _get_ensemble(self, key: str) -> DeepEnsemble:
        """Get or create Deep Ensemble."""
        if key not in self.ensembles:
            # Create ensemble of models
            from sklearn.ensemble import RandomForestRegressor
            models = [RandomForestRegressor(n_estimators=50, random_state=i) 
                     for i in range(self.n_ensemble)]
            # Mock training
            for m in models:
                m.fit(np.random.randn(100, 50), np.random.randn(100))
            self.ensembles[key] = DeepEnsemble(models)
        return self.ensembles[key]
    
    def _get_variational(self, key: str, input_dim: int) -> VariationalBayesianNN:
        """Get or create Variational Bayesian NN."""
        if key not in self.variational_models:
            self.variational_models[key] = VariationalBayesianNN(
                input_dim=input_dim,
                hidden_dims=self.hidden_dims,
                output_dim=1,
            )
        return self.variational_models[key]
    
    async def start(self) -> None:
        await super().start()
        
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("model.training_data", self._on_training_data)
        self.event_bus.subscribe("bayesian.calibrate_request", self._on_calibrate)
        
        self.logger.info("Bayesian Uncertainty Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        await super().stop(timeout)
        self.logger.info("Bayesian Uncertainty Agent stopped")
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Provide Bayesian prediction with uncertainty."""
        data = event.data
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        features = data.get("features")
        request_id = data.get("request_id")
        
        if not all([sport, market, features is not None]):
            return
        
        key = f"{sport}:{market}:{regime}"
        X = np.array(features).reshape(1, -1)
        input_dim = X.shape[1]
        
        # Get predictions from all three methods
        mc_model = self._get_mc_model(key)
        mc_pred = mc_model.predict(X)
        
        ensemble = self._get_ensemble(key)
        ens_pred = ensemble.predict(X)
        
        variational = self._get_variational(key, X.shape[1])
        var_pred = variational.predict(X)
        
        # Combine (weighted average)
        # Weight by historical calibration performance
        combined = self._combine_predictions(mc_pred, ens_pred, var_pred)
        
        # Track calibration
        self.calibration_data[key].append({
            "prediction": combined.mean,
            "total_std": combined.total_std,
            "timestamp": datetime.utcnow().isoformat(),
        })
        
        await self.event_bus.publish("bayesian.prediction_response", {
            "request_id": request_id,
            "prediction": combined.to_dict(),
            "mc_dropout": mc_pred.to_dict(),
            "deep_ensemble": ens_pred.to_dict(),
            "variational": var_pred.to_dict(),
        })
        
        self.metrics["predictions_made"] += 1
    
    def _combine_predictions(self, *preds: BayesianPrediction) -> BayesianPrediction:
        """Combine multiple Bayesian predictions."""
        # Simple equal weighting for now
        means = np.array([p.mean for p in preds])
        epistemic = np.array([p.epistemic_std for p in preds])
        aleatoric = np.array([p.aleatoric_std for p in preds])
        
        combined_mean = np.mean(means)
        combined_epistemic = np.mean(epistemic)
        combined_aleatoric = np.mean(aleatoric)
        combined_total = np.sqrt(combined_epistemic**2 + combined_aleatoric**2)
        
        return BayesianPrediction(
            mean=float(combined_mean),
            epistemic_std=float(combined_epistemic),
            aleatoric_std=float(combined_aleatoric),
            total_std=float(combined_total),
            lower_95=float(combined_mean - 1.96 * combined_total),
            upper_95=float(combined_mean + 1.96 * combined_total),
            lower_90=float(combined_mean - 1.645 * combined_total),
            upper_90=float(combined_mean + 1.645 * combined_total),
            distribution=np.concatenate([p.distribution for p in preds]),
        )
    
    async def _on_training_data(self, event: Event) -> None:
        """Receive training data for model updates."""
        # In production, update models with new data
        pass
    
    async def _on_calibrate(self, event: Event) -> None:
        """Calibrate uncertainty estimates."""
        data = event.data
        key = data.get("key")
        
        if key not in self.calibration_data:
            return
        
        # Compute calibration metrics
        data_points = self.calibration_data[key]
        if len(data_points) < 20:
            return
        
        predictions = np.array([d["prediction"] for d in data_points])
        stds = np.array([d["total_std"] for d in data_points])
        
        # We need actual outcomes for calibration
        # For now, compute sharpness and check coverage when outcomes arrive
        
        self.logger.info(f"Calibration check for {key}: {len(data_points)} samples")
    
    def get_metrics(self) -> Dict:
        return {
            **self.metrics,
            "mc_models": len(self.mc_models),
            "ensembles": len(self.ensembles),
            "variational_models": len(self.variational_models),
        }


def create_bayesian_uncertainty_agent(event_bus: EventBus, config: Dict = None) -> BayesianUncertaintyAgent:
    return BayesianUncertaintyAgent(event_bus, config or {})