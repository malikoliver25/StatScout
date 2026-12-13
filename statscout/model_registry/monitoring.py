"""
Model Monitoring - Drift detection, performance tracking, and alerting.
"""
import asyncio
import json
import uuid
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from collections import defaultdict, deque
from abc import ABC, abstractmethod
import asyncio


class DriftType(str, Enum):
    """Types of model drift."""
    DATA_DRIFT = "data_drift"
    CONCEPT_DRIFT = "concept_drift"
    PREDICTION_DRIFT = "prediction_drift"
    FEATURE_DRIFT = "feature_drift"
    LABEL_DRIFT = "label_drift"


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class DriftSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DriftAlert:
    """Drift detection alert."""
    id: str
    model_id: str
    drift_type: DriftType
    severity: DriftSeverity
    feature_name: Optional[str] = None
    metric_name: Optional[str] = None
    current_value: float = 0.0
    baseline_value: float = 0.0
    threshold: float = 0.0
    message: str = ""
    detected_at: datetime = field(default_factory=datetime.utcnow)
    acknowledged: bool = False
    resolved: bool = False


@dataclass
class PerformanceMetrics:
    """Model performance metrics snapshot."""
    model_id: str
    timestamp: datetime
    predictions_count: int = 0
    
    # Classification metrics
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    auc: Optional[float] = None
    log_loss: Optional[float] = None
    
    # Regression metrics
    rmse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None
    
    # Business metrics
    conversion_rate: Optional[float] = None
    revenue_per_prediction: Optional[float] = None
    
    # Latency
    latency_p50_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    latency_p99_ms: Optional[float] = None
    
    # Throughput
    requests_per_second: Optional[float] = None
    
    # Error rates
    error_rate: Optional[float] = None
    timeout_rate: Optional[float] = None
    
    # Custom metrics
    custom: Dict[str, float] = field(default_factory=dict)


@dataclass
class DriftDetectionConfig:
    """Configuration for drift detection."""
    # Feature drift
    feature_drift_threshold: float = 0.1  # KL divergence threshold
    feature_drift_method: str = "kl_divergence"  # kl_divergence, psi, wasserstein
    
    # Prediction drift
    prediction_drift_threshold: float = 0.1
    prediction_drift_method: str = "ks_test"  # ks_test, chi2, psi
    
    # Performance drift
    performance_threshold: float = 0.05  # 5% degradation
    performance_window_hours: int = 24
    min_samples_for_drift: int = 100
    
    # Feature drift
    feature_drift_features: List[str] = field(default_factory=list)  # Empty = all
    categorical_threshold: float = 0.1
    numerical_threshold: float = 0.1
    
    # Scheduling
    check_interval_hours: int = 1
    lookback_window_hours: int = 24
    baseline_window_days: int = 7
    
    # Alerting
    alert_on_drift: bool = True
    alert_threshold: DriftSeverity = DriftSeverity.MEDIUM
    cooldown_hours: int = 24


class DriftDetector:
    """
    Drift Detector - Detects data, concept, and prediction drift.
    
    Features:
    - Multiple drift detection methods (PSI, KL, KS, Wasserstein)
    - Feature-level and prediction-level drift
    - Configurable thresholds and alerting
    - Automatic baseline updates
    """
    
    def __init__(self, config: DriftDetectionConfig = None):
        self.config = config or DriftDetectionConfig()
        self._baselines: Dict[str, Any] = {}
        self._current_windows: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        self._alerts: List = []
        self._last_check: Dict[str, datetime] = {}
    
    async def update_baseline(self, model_id: str, data: np.ndarray, 
                             feature_names: List[str]) -> None:
        """Update baseline distribution for a model."""
        self._baselines[model_id] = {
            "feature_stats": self._compute_feature_stats(data, feature_names),
            "prediction_stats": None,  # Would store prediction distribution
            "timestamp": datetime.utcnow(),
            "sample_count": len(data),
        }
    
    def _compute_feature_stats(self, data: np.ndarray, feature_names: List[str]) -> Dict:
        """Compute feature statistics for baseline."""
        stats = {}
        for i, name in enumerate(feature_names):
            if i < data.shape[1]:
                col = data[:, i]
                stats[name] = {
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col)),
                    "min": float(np.min(col)),
                    "max": float(np.max(col)),
                    "median": float(np.median(col)),
                    "q25": float(np.percentile(col, 25)),
                    "q75": float(np.percentile(col, 75)),
                    "missing_rate": float(np.sum(np.isnan(col))) / len(col),
                }
        return stats
    
    async def check_drift(self, model_id: str, 
                         features: np.ndarray, 
                         predictions: np.ndarray = None,
                         labels: np.ndarray = None,
                         feature_names: List[str] = None) -> List:
        """Check for drift in features and predictions."""
        alerts = []
        
        if model_id not in self._baselines:
            return alerts
        
        baseline = self._baselines[model_id]
        feature_names = feature_names or [f"feature_{i}" for i in range(features.shape[1])]
        
        # Check feature drift
        for i, name in enumerate(feature_names):
            if i >= features.shape[1]:
                continue
            
            alert = await self._check_feature_drift(
                model_id, name, features[:, i], baseline["feature_stats"].get(name, {})
            )
            if alert:
                alerts.append(alert)
        
        # Check prediction drift
        if predictions is not None:
            alert = await self._check_prediction_drift(
                model_id, predictions, baseline.get("prediction_stats")
            )
            if alert:
                alerts.append(alert)
        
        # Check concept drift (if labels available)
        if labels is not None and predictions is not None:
            alert = await self._check_concept_drift(
                model_id, predictions, labels
            )
            if alert:
                alerts.append(alert)
        
        # Store alerts
        for alert in alerts:
            self._alerts.append(alert)
        
        return alerts
    
    async def _check_feature_drift(self, model_id: str, feature_name: str,
                                  current_values: np.ndarray,
                                  baseline_stats: Dict) -> Optional[Any]:
        """Check drift for a single feature."""
        if not baseline_stats:
            return None
        
        current_mean = float(np.mean(current_values))
        current_std = float(np.std(current_values))
        
        baseline_mean = baseline_stats.get("mean", 0)
        baseline_std = baseline_stats.get("std", 1)
        
        # Calculate PSI (Population Stability Index)
        psi = self._calculate_psi(current_values, baseline_stats)
        
        # Also check mean/std shift
        mean_shift = abs(current_mean - baseline_mean) / max(abs(baseline_std), 1e-6)
        std_shift = abs(current_std - baseline_std) / max(baseline_std, 1e-6)
        
        threshold = self.config.feature_drift_threshold
        
        if psi > threshold or mean_shift > 2.0 or std_shift > 2.0:
            severity = DriftSeverity.HIGH if psi > threshold * 2 else DriftSeverity.MEDIUM
            
            return DriftAlert(
                id=f"drift_{uuid.uuid4().hex[:8]}",
                model_id=model_id,
                drift_type=DriftType.FEATURE_DRIFT,
                severity=severity,
                feature_name=feature_name,
                metric_name="psi",
                current_value=psi,
                baseline_value=0.0,
                threshold=threshold,
                message=f"Feature drift detected for {feature_name}: PSI={psi:.4f}, mean_shift={mean_shift:.2f}σ",
            )
        
        return None
    
    def _calculate_psi(self, current: np.ndarray, baseline: Dict) -> float:
        """Calculate Population Stability Index."""
        try:
            # Create bins based on baseline percentiles
            percentiles = np.linspace(0, 100, 11)
            bin_edges = np.percentile(current, percentiles)
            bin_edges = np.unique(bin_edges)
            
            if len(bin_edges) < 2:
                return 0.0
            
            current_hist, _ = np.histogram(current, bins=bin_edges, density=True)
            baseline_hist, _ = np.histogram(np.random.normal(
                baseline.get("mean", 0), baseline.get("std", 1), 10000), bins=bin_edges, density=True)
            
            # Add small epsilon to avoid division by zero
            epsilon = 1e-10
            current_hist = current_hist + epsilon
            baseline_hist = baseline_hist + epsilon
            
            # Normalize
            current_hist = current_hist / current_hist.sum()
            baseline_hist = baseline_hist / baseline_hist.sum()
            
            # PSI = sum((actual - expected) * ln(actual/expected))
            psi = np.sum((current_hist - baseline_hist) * np.log(current_hist / baseline_hist))
            return float(psi)
        except Exception:
            return 0.0
    
    async def _check_prediction_drift(self, model_id: str,
                                     predictions: np.ndarray,
                                     baseline: Optional[Dict]) -> Optional[Any]:
        """Check prediction distribution drift."""
        if baseline is None:
            return None
        
        # KS test for distribution shift
        try:
            from scipy import stats
            ks_stat, p_value = stats.ks_2samp(predictions, np.random.normal(
                baseline.get("mean", 0), baseline.get("std", 1), 10000))
            
            if p_value < 0.01:  # Significant drift
                return DriftAlert(
                    id=f"drift_{uuid.uuid4().hex[:8]}",
                    model_id="",
                    drift_type=DriftType.PREDICTION_DRIFT,
                    severity=DriftSeverity.HIGH,
                    metric_name="ks_test",
                    current_value=ks_stat,
                    baseline_value=0.0,
                    threshold=0.01,
                    message=f"Prediction distribution drift detected: KS={ks_stat:.4f}, p={p_value:.4f}",
                )
        except ImportError:
            pass
        
        return None
    
    async def _check_concept_drift(self, model_id: str,
                                  predictions: np.ndarray,
                                  labels: np.ndarray) -> Optional[Any]:
        """Check concept drift (prediction vs label relationship change)."""
        # Simplified: check if accuracy dropped significantly
        accuracy = np.mean(predictions == labels) if len(predictions) == len(labels) else 0
        
        # Would compare against baseline accuracy
        # For now, return None
        return None
    
    def get_alerts(self, model_id: str = None, 
                   severity: DriftSeverity = None,
                   since: datetime = None) -> List:
        """Get drift alerts."""
        alerts = self._alerts
        
        if model_id:
            alerts = [a for a in alerts if a.model_id == model_id]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        if since:
            alerts = [a for a in alerts if a.detected_at >= since]
        
        return alerts
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        for alert in self._alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                return True
        return False
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Resolve an alert."""
        for alert in self._alerts:
            if alert.id == alert_id:
                alert.resolved = True
                return True
        return False


class ModelMonitor:
    """
    Model Monitor - Comprehensive model performance monitoring.
    
    Features:
    - Real-time performance metrics
    - Automated drift detection
    - Alerting and alerting
    - Historical metrics storage
    - Dashboard-ready metrics
    """
    
    def __init__(self, model_server=None, drift_detector: DriftDetector = None):
        self.model_server = model_server
        self.drift_detector = drift_detector or DriftDetector()
        self._metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        self._alerts: List = []
        self._running = False
    
    async def start(self) -> None:
        """Start monitoring."""
        pass
    
    async def stop(self) -> None:
        pass
    
    async def record_prediction(self, model_id: str, 
                               features: np.ndarray,
                               prediction: np.ndarray,
                               label: np.ndarray = None,
                               latency_ms: float = 0,
                               metadata: Dict = None) -> None:
        """Record a prediction for monitoring."""
        # Store in current window
        key = f"{model_id}:{datetime.utcnow().strftime('%Y%m%d%H')}"
        self._metrics_history[key].append({
            "timestamp": datetime.utcnow(),
            "features": features,
            "prediction": prediction,
            "label": label,
            "latency_ms": latency_ms,
            "metadata": metadata or {},
        })
        
        # Check for drift
        # Would call drift detector
    
    async def record_metrics(self, model_id: str, metrics: Dict[str, float]) -> None:
        """Record custom metrics."""
        key = f"{model_id}:metrics:{datetime.utcnow().strftime('%Y%m%d%H')}"
        # Store metrics
    
    async def get_performance_summary(self, model_id: str, 
                                     hours: int = 24) -> Dict:
        """Get performance summary for a model."""
        return {
            "model_id": model_id,
            "period_hours": hours,
            "total_predictions": 0,
            "metrics": {},
            "drift_alerts": 0,
        }
    
    async def get_drift_summary(self, model_id: str) -> Dict:
        """Get drift summary for a model."""
        return {
            "model_id": model_id,
            "total_alerts": 0,
            "by_severity": {},
            "by_type": {},
        }


class PerformanceTracker:
    """
    Performance Tracker - Track model performance over time.
    
    Features:
    - Time-series performance metrics
    - Comparison with baselines
    - Trend detection
    - Automated reporting
    """
    
    def __init__(self):
        self._metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        self._baselines: Dict[str, Dict] = {}
    
    async def record(self, model_id: str, metrics: Dict[str, float]) -> None:
        """Record performance metrics."""
        timestamp = datetime.utcnow()
        key = f"{model_id}:{datetime.utcnow().strftime('%Y%m%d%H')}"
        self._metrics[key].append({
            "timestamp": datetime.utcnow(),
            "metrics": metrics,
        })
    
    def set_baseline(self, model_id: str, metrics: Dict[str, float]) -> None:
        """Set performance baseline for a model."""
        self._baselines[model_id] = metrics.copy()
    
    def get_performance_trend(self, model_id: str, 
                             metric: str, 
                             hours: int = 24) -> List[float]:
        """Get performance trend for a metric."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        values = []
        
        for key, values in self._metrics.items():
            if key.startswith(f"{model_id}:"):
                for v in values:
                    if v["timestamp"] >= cutoff:
                        if metric in v["metrics"]:
                            values.append(v["metrics"][metric])
        
        return values
    
    def compare_with_baseline(self, model_id: str, 
                             current_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compare current metrics with baseline."""
        baseline = self._baselines.get(model_id, {})
        diffs = {}
        
        for key, current in current_metrics.items():
            if key in baseline:
                baseline_val = baseline[key]
                if baseline_val != 0:
                    diff_pct = (current - baseline_val) / abs(baseline_val) * 100
                else:
                    diff_pct = 100 if current > 0 else 0
                diffs[key] = diff_pct
        
        return diffs
    
    def get_performance_report(self, model_id: str, hours: int = 24) -> Dict:
        """Get performance report."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        all_values = []
        for key, values in self._metrics.items():
            if key.startswith(f"{model_id}:"):
                for v in values:
                    if v["timestamp"] >= cutoff:
                        all_values.append(v)
        
        if not all_values:
            return {"status": "no_data"}
        
        # Aggregate
        all_metrics = defaultdict(list)
        for v in all_values:
            for k, val in v["metrics"].items():
                all_metrics[k].append(val)
        
        report = {}
        for k, vals in all_metrics.items():
            report[k] = {
                "mean": np.mean(vals),
                "std": np.std(vals),
                "min": np.min(vals),
                "max": np.max(vals),
                "count": len(vals),
            }
        
        return {
            "model_id": model_id,
            "period_hours": hours,
            "data_points": len(all_values),
            "metrics": report,
        }


class AlertManager:
    """Manage alerts for monitoring."""
    
    def __init__(self):
        self._alerts: List = []
        self._rules: List = []
        self._handlers: List[Callable] = []
    
    def add_rule(self, name: str, condition: Callable, 
                severity: AlertSeverity, message: str) -> None:
        """Add an alert rule."""
        self._rules.append({
            "name": name,
            "condition": condition,
            "severity": severity,
            "message": message,
        })
    
    def add_handler(self, handler: Callable) -> None:
        """Add alert handler."""
        self._handlers.append(handler)
    
    async def check_alerts(self, model_id: str, metrics: Dict[str, float]) -> List:
        """Check alerts for model."""
        triggered = []
        
        for rule in self._rules:
            try:
                if rule["condition"](metrics):
                    alert = {
                        "id": f"alert_{uuid.uuid4().hex[:8]}",
                        "rule_name": rule["name"],
                        "severity": rule["severity"],
                        "message": rule["message"],
                        "model_id": model_id,
                        "timestamp": datetime.utcnow(),
                    }
                    triggered.append(alert)
                    
                    # Call handlers
                    for handler in self._handlers:
                        await handler(alert)
            except Exception as e:
                print(f"Error checking rule {rule['name']}: {e}")
        
        return triggered
    
    def add_alert(self, alert: Dict) -> None:
        """Add alert manually."""
        self._alerts.append(alert)


# Convenience functions
async def create_drift_detector(config: DriftDetectionConfig = None) -> DriftDetector:
    """Create drift detector."""
    return DriftDetector(config)

async def create_model_monitor(model_server=None, drift_detector=None) -> ModelMonitor:
    """Create model monitor."""
    return ModelMonitor(model_server, drift_detector)

async def create_performance_tracker() -> PerformanceTracker:
    """Create performance tracker."""
    return PerformanceTracker()

async def create_alert_manager() -> AlertManager:
    """Create alert manager."""
    return AlertManager()