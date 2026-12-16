"""
Online Calibration Agent - Continuous model probability calibration.

Research: Walsh/Joshi 2024 - Calibration-based model selection yields +34.69% ROI
vs -35.17% for accuracy-based. This agent continuously re-calibrates model
probabilities using isotonic regression / Platt scaling / beta calibration.
"""

import asyncio
import time
import json
import sqlite3
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class CalibrationDataPoint:
    """Single calibration data point: (raw_prob, outcome)"""
    raw_prob: float
    outcome: int  # 1 = win, 0 = loss
    sport: str
    market: str
    regime: str
    model_name: str
    timestamp: float


@dataclass
class CalibrationMetrics:
    """Calibration metrics for a model/sport/market/regime"""
    model_name: str
    sport: str
    market: str
    regime: str
    n_samples: int
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    brier_score: float
    log_loss: float
    reliability: List[Tuple[float, float]]  # (mean_pred, mean_outcome) per bin
    last_updated: float


@dataclass
class CalibratedPrediction:
    """Calibrated probability output"""
    raw_prob: float
    calibrated_prob: float
    model_name: str
    sport: str
    market: str
    regime: str
    calibrator_type: str  # isotonic, platt, beta
    confidence: float


# ============================================================
# Online Calibration Agent
# ============================================================

class OnlineCalibrationAgent(BaseAgent):
    """
    Continuously calibrates model probabilities using online learning.
    
    Research: Walsh/Joshi 2024 shows calibration-based model selection
    yields +34.69% ROI vs -35.17% for accuracy-based selection.
    
    Methods supported:
    - Isotonic Regression (non-parametric, flexible)
    - Platt Scaling (logistic regression on logits)
    - Beta Calibration (for probability outputs)
    
    Features:
    - Per sport/market/regime calibrators
    - Online updates via sliding window
    - ECE/Brier tracking for model selection
    - Auto-selects best calibrated model per context
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.config.get("db_path", "statscout_calibration.db")
        self._init_db()
        
        # Config
        self.window_size = config.config.get("window_size", 1000)  # sliding window
        self.min_samples_per_bin = config.config.get("min_samples_per_bin", 20)
        self.calibration_method = config.config.get("calibration_method", "isotonic")
        self.n_bins = config.config.get("n_bins", 10)
        self.auto_select = config.config.get("auto_select", True)
        
        # Calibration monitoring config
        self.ece_alert_threshold = config.config.get("ece_alert_threshold", 0.05)  # Alert if ECE > 5%
        self.brier_alert_threshold = config.config.get("brier_alert_threshold", 0.25)
        self.recalibrate_on_drift = config.config.get("recalibrate_on_drift", True)
        self.min_samples_for_recal = config.config.get("min_samples_for_recal", 200)
        
        # Kelly weight adjustment
        self.kelly_penalty_factor = config.config.get("kelly_penalty_factor", 0.5)  # Reduce Kelly weight by this factor on miscalibration
        
        # State
        self.calibrators: Dict[str, Any] = {}  # key = f"{model}:{sport}:{market}:{regime}"
        self.calibration_data: Dict[str, List[CalibrationDataPoint]] = defaultdict(list)
        self.metrics: Dict[str, CalibrationMetrics] = {}
        self.raw_predictions: Dict[str, List[Tuple[float, int]]] = defaultdict(list)  # for fitting
        
        # Per-regime aggregate metrics
        self.regime_metrics: Dict[str, Dict] = defaultdict(lambda: {
            "total_samples": 0,
            "avg_ece": 0.0,
            "avg_brier": 0.0,
            "models_tracked": 0,
            "models_miscalibrated": 0
        })
        
        # Miscalibration tracking
        self.miscalibrated_models: Dict[str, datetime] = {}  # key -> first detection time
        
        # Subscriptions
        self.event_bus.subscribe("calibration.raw_prediction", self._on_raw_prediction)
        self.event_bus.subscribe("calibration.outcome", self._on_outcome)
        self.event_bus.subscribe("calibration.get_calibrated", self._on_get_calibrated)
        self.event_bus.subscribe("calibration.get_metrics", self._on_get_metrics)
        self.event_bus.subscribe("calibration.get_best_model", self._on_get_best_model)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("kelly.get_calibration_penalty", self._on_get_calibration_penalty)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    async def _on_start(self) -> None:
        """Initialize agent (already done in __init__)."""
        print("[OnlineCalibrationAgent] Started")
    
    async def _on_stop(self) -> None:
        """Clean shutdown."""
        pass
    
    async def _run_once(self) -> None:
        """Periodic maintenance - recalibrate all models."""
        await self._recalibrate_all()
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calibration_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_prob REAL,
                    outcome INTEGER,
                    sport TEXT,
                    market TEXT,
                    regime TEXT,
                    model_name TEXT,
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calibration_metrics (
                    model_name TEXT,
                    sport TEXT,
                    market TEXT,
                    regime TEXT,
                    n_samples INTEGER,
                    ece REAL,
                    mce REAL,
                    brier_score REAL,
                    log_loss REAL,
                    reliability TEXT,  -- JSON
                    last_updated REAL,
                    PRIMARY KEY (model_name, sport, market, regime)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calibrator_models (
                    key TEXT PRIMARY KEY,
                    model_type TEXT,
                    model_data TEXT,  -- JSON serialized model
                    sport TEXT,
                    market TEXT,
                    regime TEXT,
                    model_name TEXT,
                    n_samples INTEGER,
                    last_updated REAL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cal_data_model ON calibration_data(model_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cal_data_sport ON calibration_data(sport)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cal_metrics_regime ON calibration_metrics(regime)")
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load calibrators and metrics from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load metrics
            cursor = conn.execute("SELECT * FROM calibration_metrics")
            for row in cursor:
                key = f"{row['model_name']}:{row['sport']}:{row['market']}:{row['regime']}"
                self.metrics[key] = CalibrationMetrics(
                    model_name=row["model_name"],
                    sport=row["sport"],
                    market=row["market"],
                    regime=row["regime"],
                    n_samples=row["n_samples"],
                    ece=row["ece"],
                    mce=row["mce"],
                    brier_score=row["brier_score"],
                    log_loss=row["log_loss"],
                    reliability=json.loads(row["reliability"]),
                    last_updated=row["last_updated"]
                )
            
            # Load calibrator models
            cursor = conn.execute("SELECT * FROM calibrator_models")
            for row in cursor:
                model_data = json.loads(row["model_data"])
                if row["model_type"] == "isotonic":
                    calibrator = IsotonicRegression(out_of_bounds="clip")
                    calibrator.fit(model_data["X"], model_data["y"])
                elif row["model_type"] == "platt":
                    calibrator = LogisticRegression()
                    calibrator.coef_ = np.array(model_data["coef"])
                    calibrator.intercept_ = np.array(model_data["intercept"])
                    calibrator.classes_ = np.array([0, 1])
                elif row["model_type"] == "beta":
                    # Beta calibration: y = sigmoid(a * logit(p) + b)
                    calibrator = {"a": model_data["a"], "b": model_data["b"]}
                else:
                    continue
                
                key = f"{row['model_name']}:{row['sport']}:{row['market']}:{row['regime']}"
                self.calibrators[key] = calibrator
        
        print(f"[OnlineCalibration] Loaded {len(self.calibrators)} calibrators, {len(self.metrics)} metric sets")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_raw_prediction(self, event: Event) -> None:
        """Receive raw model prediction for later calibration."""
        data = event.data
        model_name = data.get("model_name")
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        raw_prob = data.get("raw_prob")
        candidate_id = data.get("candidate_id")
        
        if raw_prob is None or model_name is None:
            return
        
        key = f"{model_name}:{sport}:{market}:{regime}"
        self.raw_predictions[key].append((raw_prob, candidate_id))
        
        # Keep window
        if len(self.raw_predictions[key]) > self.window_size:
            self.raw_predictions[key] = self.raw_predictions[key][-self.window_size:]
    
    async def _on_outcome(self, event: Event) -> None:
        """Receive outcome for a prediction - update calibrator."""
        data = event.data
        model_name = data.get("model_name")
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        raw_prob = data.get("raw_prob")
        outcome = data.get("outcome")  # 1 = win, 0 = loss
        
        if raw_prob is None or outcome is None or model_name is None:
            return
        
        key = f"{model_name}:{sport}:{market}:{regime}"
        
        # Add to calibration data
        point = CalibrationDataPoint(
            raw_prob=raw_prob,
            outcome=outcome,
            sport=sport,
            market=market,
            regime=regime,
            model_name=model_name,
            timestamp=time.time()
        )
        self.calibration_data[key].append(point)
        
        # Keep window
        if len(self.calibration_data[key]) > self.window_size:
            self.calibration_data[key] = self.calibration_data[key][-self.window_size:]
        
        # Re-fit calibrator if enough data
        if len(self.calibration_data[key]) >= self.min_samples_per_bin * 2:
            await self._fit_calibrator(key)
            await self._compute_metrics(key)
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO calibration_data
                (raw_prob, outcome, sport, market, regime, model_name, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (raw_prob, outcome, sport, market, regime, model_name, time.time()))
            conn.commit()
    
    async def _on_get_calibrated(self, event: Event) -> None:
        """Return calibrated probability for a raw prediction."""
        data = event.data
        model_name = data.get("model_name")
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        raw_prob = data.get("raw_prob")
        request_id = data.get("request_id")
        
        if raw_prob is None:
            await self.event_bus.publish("calibration.calibrated_result", {
                "request_id": request_id,
                "error": "raw_prob required"
            })
            return
        
        calibrated = await self._predict_calibrated(model_name, sport, market, regime, raw_prob)
        
        await self.event_bus.publish("calibration.calibrated_result", {
            "request_id": request_id,
            "raw_prob": raw_prob,
            "calibrated_prob": calibrated.calibrated_prob,
            "model_name": model_name,
            "sport": sport,
            "market": market,
            "regime": regime,
            "calibrator_type": calibrated.calibrator_type,
            "confidence": calibrated.confidence
        })
    
    async def _on_get_metrics(self, event: Event) -> None:
        """Return calibration metrics."""
        regime = event.data.get("regime")
        request_id = event.data.get("request_id")
        
        if regime:
            filtered = {k: v for k, v in self.metrics.items() if k.endswith(f":{regime}")}
        else:
            filtered = self.metrics
        
        await self.event_bus.publish("calibration.metrics_result", {
            "request_id": request_id,
            "metrics": {k: asdict(v) for k, v in filtered.items()}
        })
    
    async def _on_get_best_model(self, event: Event) -> None:
        """Return best calibrated model for a context."""
        sport = event.data.get("sport")
        market = event.data.get("market")
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        if not self.auto_select:
            await self.event_bus.publish("calibration.best_model_result", {
                "request_id": request_id,
                "error": "Auto-select disabled"
            })
            return
        
        best = await self._select_best_model(sport, market, regime)
        
        await self.event_bus.publish("calibration.best_model_result", {
            "request_id": request_id,
            "model_name": best,
            "sport": sport,
            "market": market,
            "regime": regime
        })
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime changed - ensure calibrators exist for new regime."""
        regime = event.data.get("regime", "normal")
        # Calibrators are created on demand when outcomes arrive
        # Update regime aggregate metrics
        self._update_regime_aggregates(regime)
        pass
    
    async def _on_get_calibration_penalty(self, event: Event) -> None:
        """Return Kelly penalty factor for a model based on calibration quality."""
        data = event.data
        model_name = data.get("model_name")
        sport = data.get("sport")
        market = data.get("market")
        regime = data.get("regime", "normal")
        request_id = data.get("request_id")
        
        if not model_name:
            await self.event_bus.publish("kelly.calibration_penalty_result", {
                "request_id": request_id,
                "penalty": 1.0,
                "error": "model_name required"
            })
            return
        
        key = f"{model_name}:{sport}:{market}:{regime}"
        
        if key in self.metrics:
            metrics = self.metrics[key]
            penalty = self._calculate_kelly_penalty(metrics)
        else:
            # No calibration data - default to slight penalty
            penalty = 0.9
        
        await self.event_bus.publish("kelly.calibration_penalty_result", {
            "request_id": request_id,
            "model_name": model_name,
            "sport": sport,
            "market": market,
            "regime": regime,
            "penalty": penalty,
            "ece": self.metrics.get(key, type('obj', (object,), {'ece': 0.0})).ece if key in self.metrics else 0.0
        })
    
    async def _run_once(self) -> None:
        """Periodic maintenance - recalibrate all models and check for miscalibration."""
        await self._recalibrate_all()
        await self._check_miscalibration_alerts()
        await self._update_all_regime_aggregates()
    
    def _update_regime_aggregates(self, regime: str) -> None:
        """Update aggregate metrics for a regime."""
        regime_data = self.regime_metrics[regime]
        models_in_regime = [k for k in self.metrics.keys() if k.endswith(f":{regime}")]
        
        if models_in_regime:
            ece_sum = sum(self.metrics[k].ece for k in models_in_regime)
            brier_sum = sum(self.metrics[k].brier_score for k in models_in_regime)
            regime_data["avg_ece"] = ece_sum / len(models_in_regime)
            regime_data["avg_brier"] = brier_sum / len(models_in_regime)
            regime_data["models_tracked"] = len(models_in_regime)
            regime_data["models_miscalibrated"] = sum(
                1 for k in models_in_regime 
                if self.metrics[k].ece > self.ece_alert_threshold
            )
    
    async def _update_all_regime_aggregates(self) -> None:
        """Update aggregate metrics for all regimes."""
        for regime in self.regime_metrics:
            self._update_regime_aggregates(regime)
        
        # Publish regime aggregate metrics
        if self.event_bus:
            await self.event_bus.publish("calibration.regime_aggregates", {
                "regime_metrics": {k: dict(v) for k, v in self.regime_metrics.items()},
                "timestamp": datetime.utcnow().isoformat()
            })
    
    def _calculate_kelly_penalty(self, metrics: CalibrationMetrics) -> float:
        """Calculate Kelly weight penalty based on calibration metrics."""
        # ECE-based penalty: higher ECE = more penalty
        ece_penalty = max(0.0, min(1.0, (metrics.ece - 0.02) * 10))  # 0 at 2% ECE, 1 at 12% ECE
        
        # Brier-based penalty
        brier_penalty = max(0.0, min(1.0, (metrics.brier_score - 0.15) * 5))
        
        # Combined penalty
        combined_penalty = max(ece_penalty, brier_penalty)
        
        # Apply penalty factor
        penalty = 1.0 - combined_penalty * self.kelly_penalty_factor
        
        return max(0.1, min(1.0, penalty))
    
    async def _check_miscalibration_alerts(self) -> None:
        """Check for miscalibrated models and alert."""
        for key, metrics in self.metrics.items():
            is_miscalibrated = metrics.ece > self.ece_alert_threshold
            
            if is_miscalibrated:
                if key not in self.miscalibrated_models:
                    self.miscalibrated_models[key] = datetime.utcnow()
                    
                    # Alert on first detection
                    if self.event_bus:
                        await self.event_bus.publish("calibration.miscalibration_alert", {
                            "model_name": metrics.model_name,
                            "sport": metrics.sport,
                            "market": metrics.market,
                            "regime": metrics.regime,
                            "ece": metrics.ece,
                            "threshold": self.ece_alert_threshold,
                            "brier_score": metrics.brier_score,
                            "n_samples": metrics.n_samples,
                            "recommended_action": "recalibrate" if metrics.n_samples >= self.min_samples_for_recal else "collect_more_data",
                            "timestamp": datetime.utcnow().isoformat()
                        })
                else:
                    # Check if auto-recalibration should trigger
                    time_since_detection = (datetime.utcnow() - self.miscalibrated_models[key]).total_seconds()
                    if time_since_detection > 3600 and self.recalibrate_on_drift:  # 1 hour
                        if metrics.n_samples >= self.min_samples_for_recal:
                            await self._fit_calibrator(key)
                            await self._compute_metrics(key)
                            # Check if recalibration helped
                            if self.metrics.get(key, metrics).ece <= self.ece_alert_threshold:
                                self.miscalibrated_models.pop(key, None)
                                if self.event_bus:
                                    await self.event_bus.publish("calibration.recalibrated", {
                                        "model_name": metrics.model_name,
                                        "sport": metrics.sport,
                                        "market": metrics.market,
                                        "regime": metrics.regime,
                                        "new_ece": self.metrics[key].ece,
                                        "timestamp": datetime.utcnow().isoformat()
                                    })
            else:
                # Not miscalibrated - clear if previously tracked
                if key in self.miscalibrated_models:
                    self.miscalibrated_models.pop(key)
    
    # ============================================================
    # Core Calibration Methods
    # ============================================================
    
    async def _fit_calibrator(self, key: str) -> None:
        """Fit calibrator on recent data."""
        data = self.calibration_data[key]
        if len(data) < self.min_samples_per_bin:
            return
        
        X = np.array([d.raw_prob for d in data]).reshape(-1, 1)
        y = np.array([d.outcome for d in data])
        
        if self.calibration_method == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(X.flatten(), y)
            model_type = "isotonic"
            model_data = {"X": X.flatten().tolist(), "y": y.tolist()}
        
        elif self.calibration_method == "platt":
            calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
            calibrator.fit(X, y)
            model_type = "platt"
            model_data = {"coef": calibrator.coef_.tolist(), "intercept": calibrator.intercept_.tolist()}
        
        elif self.calibration_method == "beta":
            # Beta calibration: p_cal = sigmoid(a * logit(p) + b)
            # Fit using MLE on logit space
            eps = 1e-7
            logit_p = np.log(np.clip(X.flatten(), 1e-7, 1-1e-7) / (1 - np.clip(X.flatten(), 1e-7, 1-1e-7)))
            lr = LogisticRegression(solver="lbfgs")
            lr.fit(logit_p.reshape(-1, 1), y)
            calibrator = {"a": lr.coef_[0][0], "b": lr.intercept_[0]}
            model_type = "beta"
            model_data = {"a": float(calibrator["a"]), "b": float(calibrator["b"])}
        
        else:
            # Default to isotonic
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(X.flatten(), y)
            model_type = "isotonic"
            model_data = {"X": X.flatten().tolist(), "y": y.tolist()}
        
        self.calibrators[key] = calibrator
        
        # Persist calibrator
        with sqlite3.connect(self.db_path) as conn:
            parts = key.split(":")
            conn.execute("""
                INSERT OR REPLACE INTO calibrator_models
                (key, model_type, model_data, sport, market, regime, model_name, n_samples, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (key, model_type, json.dumps(model_data), parts[1], parts[2], parts[3], parts[0], len(data), time.time()))
            conn.commit()
    
    async def _compute_metrics(self, key: str) -> None:
        """Compute ECE, Brier, LogLoss for a calibrator."""
        data = self.calibration_data[key]
        if len(data) < 10:
            return
        
        X = np.array([d.raw_prob for d in data])
        y = np.array([d.outcome for d in data])
        
        # Get calibrated predictions
        calibrated_probs = await self._predict_batch(key, X)
        
        # Brier score
        brier = np.mean((calibrated_probs - y) ** 2)
        
        # Log loss
        eps = 1e-15
        log_loss = -np.mean(y * np.log(np.clip(calibrated_probs, eps, 1-eps)) + 
                           (1-y) * np.log(np.clip(1-calibrated_probs, eps, 1-eps)))
        
        # ECE: bin by predicted probability
        n_bins = self.n_bins
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(calibrated_probs, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        reliability = []
        ece = 0.0
        mce = 0.0
        
        for b in range(n_bins):
            mask = bin_indices == b
            if mask.sum() > 0:
                bin_pred = calibrated_probs[mask].mean()
                bin_true = y[mask].mean()
                bin_count = mask.sum()
                bin_ece = abs(bin_pred - bin_true) * (bin_count / len(y))
                ece += bin_ece
                mce = max(mce, abs(bin_pred - bin_true))
                reliability.append((float(bin_pred), float(bin_true)))
        
        parts = key.split(":")
        metrics = CalibrationMetrics(
            model_name=parts[0],
            sport=parts[1],
            market=parts[2],
            regime=parts[3],
            n_samples=len(data),
            ece=ece,
            mce=mce,
            brier_score=float(brier),
            log_loss=float(log_loss),
            reliability=reliability,
            last_updated=time.time()
        )
        
        self.metrics[key] = metrics
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO calibration_metrics
                (model_name, sport, market, regime, n_samples, ece, mce, brier_score, log_loss, reliability, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (parts[0], parts[1], parts[2], parts[3], len(data), ece, mce, float(brier), float(log_loss), json.dumps(reliability), time.time()))
            conn.commit()
    
    async def _predict_calibrated(self, model_name: str, sport: str, market: str, regime: str, raw_prob: float) -> CalibratedPrediction:
        """Get calibrated probability for a single raw prediction."""
        key = f"{model_name}:{sport}:{market}:{regime}"
        
        if key not in self.calibrators:
            # No calibrator - return raw with low confidence
            return CalibratedPrediction(
                raw_prob=raw_prob,
                calibrated_prob=raw_prob,
                model_name=model_name,
                sport=sport,
                market=market,
                regime=regime,
                calibrator_type="none",
                confidence=0.0
            )
        
        calibrated = await self._predict_batch(key, np.array([raw_prob]))
        calibrated_prob = float(calibrated[0])
        
        # Confidence based on sample size
        data = self.calibration_data.get(key, [])
        confidence = min(len(data) / 1000.0, 1.0) if data else 0.0
        
        calibrator_type = self.calibration_method
        if key in self.calibrators:
            cal = self.calibrators[key]
            if isinstance(cal, dict):  # beta
                calibrator_type = "beta"
            elif hasattr(cal, 'coef_'):  # platt
                calibrator_type = "platt"
        
        return CalibratedPrediction(
            raw_prob=raw_prob,
            calibrated_prob=calibrated_prob,
            model_name=model_name,
            sport=sport,
            market=market,
            regime=regime,
            calibrator_type=calibrator_type,
            confidence=confidence
        )
    
    async def _predict_batch(self, key: str, X: np.ndarray) -> np.ndarray:
        """Apply calibrator to batch of probabilities."""
        if key not in self.calibrators:
            return X
        
        calibrator = self.calibrators[key]
        
        if isinstance(calibrator, dict):  # beta
            a, b = calibrator["a"], calibrator["b"]
            eps = 1e-7
            logit_p = np.log(np.clip(X, 1e-7, 1-1e-7) / (1 - np.clip(X, 1e-7, 1-1e-7)))
            calibrated = 1 / (1 + np.exp(-(a * logit_p + b)))
        elif hasattr(calibrator, 'coef_'):  # platt
            calibrated = calibrator.predict_proba(X.reshape(-1, 1))[:, 1]
        else:  # isotonic
            calibrated = calibrator.predict(X.flatten())
        
        return np.clip(calibrated, 1e-7, 1-1e-7)
    
    async def _select_best_model(self, sport: str, market: str, regime: str) -> Optional[str]:
        """Select best calibrated model for context."""
        best_model = None
        best_ece = float('inf')
        
        for key, metrics in self.metrics.items():
            if metrics.sport == sport and metrics.market == market and metrics.regime == regime:
                if metrics.ece < best_ece and metrics.n_samples >= 100:
                    best_ece = metrics.ece
                    best_model = metrics.model_name
        
        return best_model


# ============================================================
# Factory Function
# ============================================================

async def create_online_calibration_agent(config: AgentConfig = None, event_bus: EventBus = None) -> OnlineCalibrationAgent:
    """Create and start OnlineCalibrationAgent."""
    agent = OnlineCalibrationAgent(config or AgentConfig(
        name="OnlineCalibrationAgent",
        interval_seconds=3600,  # Run hourly
        config={}
    ), event_bus)
    await agent.start()
    return agent