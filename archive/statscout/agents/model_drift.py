"""
Model Drift Detection Agent - Detects statistical drift in features and predictions.

Uses:
- Population Stability Index (PSI) for feature distributions
- KL Divergence for prediction distributions
- Chi-square for categorical features
- Wasserstein distance for continuous features
"""
import asyncio
import numpy as np
import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Tuple
import statistics

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class DriftType(str, Enum):
    FEATURE_DRIFT = "feature_drift"
    PREDICTION_DRIFT = "prediction_drift"
    CONCEPT_DRIFT = "concept_drift"
    DATA_QUALITY_DRIFT = "data_quality_drift"


class DriftSeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DriftMetric:
    """A drift detection metric."""
    name: str
    value: float
    threshold: float
    severity: DriftSeverity
    feature_name: str
    reference_stats: Dict[str, float]
    current_stats: Dict[str, float]
    timestamp: datetime


@dataclass
class DriftAlert:
    """Drift detection alert."""
    id: str
    drift_type: DriftType
    severity: DriftSeverity
    feature_name: str
    metric: DriftMetric
    message: str
    timestamp: datetime
    acknowledged: bool = False


@dataclass
class ModelDriftConfig:
    """Configuration for drift detection."""
    # PSI thresholds
    psi_low: float = 0.1
    psi_medium: float = 0.2
    psi_high: float = 0.5
    
    # KL divergence thresholds
    kl_low: float = 0.05
    kl_medium: float = 0.1
    kl_high: float = 0.2
    
    # Wasserstein distance thresholds
    wasserstein_low: float = 0.1
    wasserstein_medium: float = 0.2
    wasserstein_high: float = 0.5
    
    # Chi-square threshold (p-value)
    chi_square_alpha: float = 0.05
    
    # Minimum samples for reliable detection
    min_samples: int = 100
    
    # Reference window (days)
    reference_window_days: int = 30
    
    # Current window (days)
    current_window_days: int = 7
    
    # Check interval
    check_interval_hours: int = 6


class ModelDriftAgent(BaseAgent):
    """
    Model Drift Detection Agent.
    
    Monitors:
    - Feature distribution drift (PSI, KL, Wasserstein, Chi-square)
    - Prediction distribution drift
    - Concept drift (performance degradation)
    - Data quality drift
    
    Alerts when drift exceeds thresholds.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.drift_config = ModelDriftConfig(**config.config.get("model_drift", {}))
        
        # Reference distributions (loaded from historical data)
        self._reference_distributions: Dict[str, Dict] = {}
        self._current_buffers: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        
        # Drift history
        self._drift_history: List[DriftAlert] = []
        self._feature_stats: Dict[str, Dict] = {}
        
        # Database
        self._db = None
        
        # Model registry (which models to monitor)
        self._models: Dict[str, Dict] = {}
    
    async def _on_start(self) -> None:
        """Initialize drift detection agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS model_drift_alerts (
                id TEXT PRIMARY KEY,
                drift_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                threshold REAL NOT NULL,
                reference_stats_json TEXT,
                current_stats_json TEXT,
                message TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS model_drift_metrics (
                feature_name TEXT PRIMARY KEY,
                metric_name TEXT NOT NULL,
                value REAL NOT NULL,
                threshold REAL NOT NULL,
                severity TEXT NOT NULL,
                reference_stats_json TEXT,
                current_stats_json TEXT,
                timestamp TIMESTAMP NOT NULL
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS reference_distributions (
                feature_name TEXT PRIMARY KEY,
                distribution_json TEXT NOT NULL,
                stats_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Load reference distributions
        await self._load_reference_distributions()
        
        # Subscribe to feature events
        if self.event_bus:
            self.event_bus.subscribe("feature.set", self._on_feature_received)
            self.event_bus.subscribe("prediction.made", self._on_prediction_made)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Model Drift Detection started - monitoring feature & prediction distributions",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Model Drift Detection stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Run drift detection checks."""
        await self._check_all_drift()
        await self._cleanup_old_alerts()
    
    def register_model(self, model_name: str, features: List[str], target: str = "target") -> None:
        """Register a model to monitor."""
        self._models[model_name] = {
            "features": features,
            "target": target,
            "registered_at": datetime.utcnow()
        }
    
    async def _on_feature_received(self, event: Event) -> None:
        """Handle incoming feature values."""
        data = event.data
        feature_name = data.get("feature_name")
        value = data.get("value")
        entity_id = data.get("entity_id")
        
        if feature_name and value is not None:
            key = f"{feature_name}:{entity_id}"
            self._current_buffers[key].append({
                "value": value,
                "timestamp": datetime.utcnow(),
                "entity_id": entity_id
            })
    
    async def _on_prediction_made(self, event: Event) -> None:
        """Handle prediction events."""
        data = event.data
        model_name = data.get("model_name")
        prediction = data.get("prediction")
        features = data.get("features", {})
        
        if model_name and prediction is not None:
            # Store prediction for drift monitoring
            key = f"prediction:{model_name}"
            self._current_buffers[key].append({
                "value": prediction,
                "features": features,
                "timestamp": datetime.utcnow()
            })
    
    async def _load_reference_distributions(self) -> None:
        """Load reference distributions from database."""
        cursor = self._db.execute("SELECT * FROM reference_distributions")
        for row in cursor.fetchall():
            feature_name = row[0]
            self._reference_distributions[feature_name] = {
                "distribution": json.loads(row[1]),
                "stats": json.loads(row[2]),
                "sample_count": row[3]
            }
            self._feature_stats[feature_name] = json.loads(row[2])
    
    async def build_reference_distributions(self, feature_name: str, 
                                           values: List[float],
                                           categorical: bool = False) -> None:
        """Build reference distribution from historical data."""
        if len(values) < self.drift_config.min_samples:
            print(f"Insufficient samples for {feature_name}: {len(values)} < {self.drift_config.min_samples}")
            return
        
        if categorical:
            # For categorical, compute frequency distribution
            from collections import Counter
            counts = Counter(values)
            total = len(values)
            distribution = {k: v/total for k, v in counts.items()}
            stats = {
                "categories": list(distribution.keys()),
                "probabilities": list(distribution.values()),
                "entropy": self._entropy(list(distribution.values()))
            }
        else:
            # For continuous, compute histogram and stats
            hist, bins = np.histogram(values, bins=20, density=True)
            distribution = {
                "hist": hist.tolist(),
                "bins": bins.tolist()
            }
            stats = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "median": float(np.median(values)),
                "q25": float(np.percentile(values, 25)),
                "q75": float(np.percentile(values, 75)),
                "skew": float(self._skewness(values)),
                "kurtosis": float(self._kurtosis(values))
            }
        
        self._reference_distributions[feature_name] = {
            "distribution": distribution,
            "stats": stats,
            "sample_count": len(values),
            "categorical": categorical
        }
        self._feature_stats[feature_name] = stats
        
        # Store in database
        self._db.execute(
            """INSERT OR REPLACE INTO reference_distributions
               (feature_name, distribution_json, stats_json, sample_count)
               VALUES (?, ?, ?, ?)""",
            (feature_name, json.dumps(distribution), json.dumps(stats), len(values))
        )
        self._db.commit()
    
    def _entropy(self, probs: List[float]) -> float:
        """Calculate entropy."""
        return -sum(p * np.log(p) for p in probs if p > 0)
    
    def _skewness(self, values: List[float]) -> float:
        """Calculate skewness."""
        n = len(values)
        if n < 3:
            return 0.0
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            return 0.0
        return np.mean(((np.array(values) - mean) / std) ** 3)
    
    def _kurtosis(self, values: List[float]) -> float:
        """Calculate kurtosis."""
        n = len(values)
        if n < 4:
            return 0.0
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            return 0.0
        return np.mean(((np.array(values) - mean) / std) ** 4) - 3
    
    async def _check_all_drift(self) -> None:
        """Check drift for all monitored features."""
        for feature_name, ref_data in self._reference_distributions.items():
            key = f"{feature_name}:*"  # All entities
            
            # Collect current values
            current_values = []
            for buffer_key, buffer in self._current_buffers.items():
                if buffer_key.startswith(f"{feature_name}:"):
                    current_values.extend([item["value"] for item in buffer])
            
            if len(current_values) < self.drift_config.min_samples:
                continue
            
            # Run drift detection
            await self._check_feature_drift(feature_name, ref_data, current_values)
            await self._check_prediction_drift(feature_name, current_values)
    
    async def _check_feature_drift(self, feature_name: str, 
                                   ref_data: Dict, current_values: List[float]) -> None:
        """Check feature distribution drift."""
        categorical = ref_data.get("categorical", False)
        ref_dist = ref_data["distribution"]
        ref_stats = ref_data["stats"]
        
        if categorical:
            # Chi-square test for categorical
            await self._chi_square_test(feature_name, ref_dist, current_values)
        else:
            # PSI for continuous
            psi = self._calculate_psi(ref_dist, current_values)
            await self._evaluate_drift_metric(
                feature_name, "psi", psi, 
                self.drift_config.psi_low, self.drift_config.psi_medium, self.drift_config.psi_high,
                DriftType.FEATURE_DRIFT
            )
            
            # KL divergence
            kl = self._calculate_kl_divergence(ref_dist, current_values)
            await self._evaluate_drift_metric(
                feature_name, "kl_divergence", kl,
                self.drift_config.kl_low, self.drift_config.kl_medium, self.drift_config.kl_high,
                DriftType.FEATURE_DRIFT
            )
            
            # Wasserstein distance
            wd = self._calculate_wasserstein(ref_dist, current_values)
            await self._evaluate_drift_metric(
                feature_name, "wasserstein", wd,
                self.drift_config.wasserstein_low, self.drift_config.wasserstein_medium, self.drift_config.wasserstein_high,
                DriftType.FEATURE_DRIFT
            )
            
            # Mean/std drift
            current_mean = np.mean(current_values)
            current_std = np.std(current_values)
            ref_mean = ref_stats.get("mean", 0)
            ref_std = ref_stats.get("std", 1)
            
            mean_drift = abs(current_mean - ref_mean) / max(abs(ref_std), 1e-6)
            std_drift = abs(current_std - ref_std) / max(ref_std, 1e-6)
            
            await self._evaluate_drift_metric(
                feature_name, "mean_drift", mean_drift,
                0.5, 1.0, 2.0,  # Standard deviations
                DriftType.FEATURE_DRIFT
            )
    
    async def _check_prediction_drift(self, feature_name: str, current_values: List[float]) -> None:
        """Check prediction distribution drift."""
        # Similar to feature drift but for predictions
        pass
    
    def _calculate_psi(self, ref_dist: Dict, current_values: List[float]) -> float:
        """Calculate Population Stability Index."""
        if "hist" not in ref_dist:
            return 0.0
        
        ref_hist = np.array(ref_dist["hist"])
        ref_bins = np.array(ref_dist["bins"])
        
        # Compute current histogram with same bins
        current_hist, _ = np.histogram(current_values, bins=ref_bins, density=True)
        
        # PSI formula: sum((actual - expected) * log(actual/expected))
        psi = 0.0
        for i in range(len(ref_hist)):
            expected = ref_hist[i] if ref_hist[i] > 0 else 1e-6
            actual = current_hist[i] if current_hist[i] > 0 else 1e-6
            psi += (actual - expected) * np.log(actual / expected)
        
        return float(psi)
    
    def _calculate_kl_divergence(self, ref_dist: Dict, current_values: List[float]) -> float:
        """Calculate KL divergence."""
        if "hist" not in ref_dist:
            return 0.0
        
        ref_hist = np.array(ref_dist["hist"])
        ref_bins = np.array(ref_dist["bins"])
        
        current_hist, _ = np.histogram(current_values, bins=ref_bins, density=True)
        
        # KL(P||Q) = sum(P * log(P/Q))
        kl = 0.0
        for i in range(len(ref_hist)):
            p = ref_hist[i] if ref_hist[i] > 0 else 1e-6
            q = current_hist[i] if current_hist[i] > 0 else 1e-6
            kl += p * np.log(p / q)
        
        return float(kl)
    
    def _calculate_wasserstein(self, ref_dist: Dict, current_values: List[float]) -> float:
        """Calculate Wasserstein distance (Earth Mover's Distance)."""
        if "hist" not in ref_dist:
            return 0.0
        
        ref_hist = np.array(ref_dist["hist"])
        ref_bins = np.array(ref_dist["bins"])
        
        current_hist, _ = np.histogram(current_values, bins=ref_bins, density=True)
        
        # 1D Wasserstein distance
        cdf_ref = np.cumsum(ref_hist)
        cdf_cur = np.cumsum(current_hist)
        
        # Normalize
        cdf_ref = cdf_ref / cdf_ref[-1] if cdf_ref[-1] > 0 else cdf_ref
        cdf_cur = cdf_cur / cdf_cur[-1] if cdf_cur[-1] > 0 else cdf_cur
        
        # Wasserstein = integral of |CDF1 - CDF2|
        wd = np.trapz(np.abs(cdf_ref - cdf_cur), ref_bins[:-1])
        return float(wd)
    
    async def _chi_square_test(self, feature_name: str, ref_dist: Dict, 
                              current_values: List[float]) -> None:
        """Chi-square test for categorical features."""
        if "categories" not in ref_dist:
            return
        
        ref_cats = ref_dist["categories"]
        ref_probs = ref_dist["probabilities"]
        
        # Count current categories
        from collections import Counter
        current_counts = Counter(current_values)
        total = sum(current_counts.values())
        
        if total == 0:
            return
        
        # Chi-square statistic
        chi2 = 0.0
        for i, cat in enumerate(ref_cats):
            expected = ref_dist["probabilities"][i] * total
            observed = current_counts.get(cat, 0)
            if expected > 0:
                chi2 += (observed - expected) ** 2 / expected
        
        # Degrees of freedom
        df = len(ref_cats) - 1
        
        # P-value (approximate)
        try:
            from scipy import stats
            p_value = 1 - stats.chi2.cdf(chi2, df)
        except ImportError:
            # Approximate
            p_value = 0.05 if chi2 > df * 2 else 0.5
        
        severity = DriftSeverity.NONE
        if p_value < 0.001:
            severity = DriftSeverity.CRITICAL
        elif p_value < 0.01:
            severity = DriftSeverity.HIGH
        elif p_value < 0.05:
            severity = DriftSeverity.MEDIUM
        elif p_value < 0.1:
            severity = DriftSeverity.LOW
        
        if severity != DriftSeverity.NONE:
            await self._create_alert(
                feature_name, "chi_square", chi2, p_value,
                DriftType.FEATURE_DRIFT, severity,
                f"Chi-square test p-value: {p_value:.4f}"
            )
    
    async def _evaluate_drift_metric(self, feature_name: str, metric_name: str, 
                                    value: float, low: float, medium: float, high: float,
                                    drift_type: DriftType) -> None:
        """Evaluate a drift metric against thresholds."""
        severity = DriftSeverity.NONE
        if value >= high:
            severity = DriftSeverity.CRITICAL
        elif value >= medium:
            severity = DriftSeverity.HIGH
        elif value >= low:
            severity = DriftSeverity.MEDIUM
        elif value > low * 0.5:
            severity = DriftSeverity.LOW
        
        if severity != DriftSeverity.NONE:
            await self._create_alert(
                feature_name, metric_name, value, 
                {"low": low, "medium": medium, "high": high}[
                    "high" if severity == DriftSeverity.CRITICAL else
                    "medium" if severity == DriftSeverity.HIGH else
                    "low" if severity == DriftSeverity.MEDIUM else "low"
                ],
                drift_type, severity,
                f"{metric_name} = {value:.4f} (threshold: {low}-{medium}-{high})"
            )
            
            # Auto-retrain trigger: if CRITICAL drift detected on model features
            if severity == DriftSeverity.CRITICAL and drift_type in [DriftType.FEATURE_DRIFT, DriftType.PREDICTION_DRIFT]:
                await self.event_bus.publish("model.retrain_triggered", {
                    "trigger": "drift_critical",
                    "feature_name": feature_name,
                    "metric_name": metric_name,
                    "metric_value": value,
                    "drift_type": drift_type.value,
                    "severity": severity.value,
                    "timestamp": datetime.utcnow().isoformat()
                })
                
                # Also trigger for associated model if we can identify it
                model_name = self._find_model_for_feature(feature_name)
                if model_name:
                    await self.event_bus.publish("model.retrain_needed", {
                        "model_name": model_name,
                        "reason": f"Critical drift in {feature_name} ({metric_name}={value:.4f})",
                        "drift_details": {
                            "feature": feature_name,
                            "metric": metric_name,
                            "value": value,
                            "threshold": high
                        }
                    })
    
    def _find_model_for_feature(self, feature_name: str) -> Optional[str]:
        """Find model that uses this feature."""
        for model_name, model_info in self._models.items():
            if feature_name in model_info.get("features", []):
                return model_name
        return None
    
    async def _create_alert(self, feature_name: str, metric_name: str, 
                           value: float, threshold: float,
                           drift_type: DriftType, severity: DriftSeverity,
                           message: str) -> None:
        """Create drift alert."""
        alert = DriftAlert(
            id=f"drift_{uuid.uuid4().hex[:12]}",
            drift_type=drift_type,
            severity=severity,
            feature_name=feature_name,
            metric=DriftMetric(
                name=metric_name,
                value=value,
                threshold=threshold,
                severity=severity,
                feature_name=feature_name,
                reference_stats={},
                current_stats={},
                timestamp=datetime.utcnow()
            ),
            message=message,
            timestamp=datetime.utcnow()
        )
        
        self._drift_history.append(alert)
        await self._store_alert(alert)
        await self._send_alert(alert)
    
    async def _store_alert(self, alert: DriftAlert) -> None:
        """Store alert in database."""
        self._db.execute(
            """INSERT INTO model_drift_alerts
               (id, drift_type, severity, feature_name, metric_name, metric_value,
                threshold, reference_stats_json, current_stats_json, message, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (alert.id, alert.drift_type.value, alert.severity.value,
             alert.feature_name, alert.metric.name, alert.metric.value,
             alert.metric.threshold, "{}", "{}", alert.message, alert.timestamp.isoformat())
        )
        self._db.commit()
    
    async def _send_alert(self, alert: DriftAlert) -> None:
        """Send drift alert."""
        priority = 1 if alert.severity in [DriftSeverity.CRITICAL, DriftSeverity.HIGH] else 2
        send_agent_alert(
            self.config.name, f"drift_{alert.severity.value}",
            f"Model Drift: {alert.feature_name} - {alert.message}",
            priority=priority
        )
    
    async def _cleanup_old_alerts(self) -> None:
        """Remove old alerts from memory."""
        cutoff = datetime.utcnow() - timedelta(days=30)
        self._drift_history = [a for a in self._drift_history if a.timestamp > cutoff]
        
        self._db.execute(
            "DELETE FROM model_drift_alerts WHERE timestamp < ?",
            ((datetime.utcnow() - timedelta(days=90)).isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_drift_summary(self) -> Dict[str, Any]:
        """Get drift detection summary."""
        if not self._drift_history:
            return {"status": "no_drift", "alerts": 0}
        
        recent = [a for a in self._drift_history 
                 if a.timestamp > datetime.utcnow() - timedelta(hours=24)]
        
        by_severity = defaultdict(int)
        by_feature = defaultdict(int)
        for alert in recent:
            by_severity[alert.severity.value] += 1
            by_feature[alert.feature_name] += 1
        
        return {
            "status": "drift_detected" if recent else "no_drift",
            "total_alerts_24h": len(recent),
            "by_severity": dict(by_severity),
            "by_feature": dict(by_feature),
            "features_monitored": len(self._reference_distributions)
        }
    
    def get_feature_drift(self, feature_name: str) -> Optional[Dict]:
        """Get drift details for a specific feature."""
        alerts = [a for a in self._drift_history if a.feature_name == feature_name]
        if not alerts:
            return None
        
        latest = alerts[-1]
        return {
            "feature": feature_name,
            "last_alert": latest.to_dict() if hasattr(latest, 'to_dict') else latest.__dict__,
            "alert_count_24h": len([a for a in alerts if a.timestamp > datetime.utcnow() - timedelta(hours=24)]),
            "max_severity": max((a.severity.value for a in alerts), default="none")
        }


# ============================================================
# Convenience
# ============================================================

async def create_model_drift_agent(config: AgentConfig = None, event_bus: EventBus = None) -> ModelDriftAgent:
    """Create and start model drift agent."""
    if config is None:
        config = AgentConfig(
            name="model_drift",
            interval_seconds=21600,  # 6 hours
            config={}
        )
    agent = ModelDriftAgent(config, event_bus)
    await agent.start()
    return agent