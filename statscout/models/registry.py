"""
Model registry with versioning, A/B testing, and shadow deployment.
Enables safe model iteration and gradual rollout.
"""

from __future__ import annotations
import asyncio
import hashlib
import json
import pickle
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Dict, Any
from enum import Enum
from pathlib import Path
import sqlite3
import threading

logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    TRAINING = "training"
    STAGING = "staging"
    SHADOW = "shadow"
    CANARY = "canary"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    FAILED = "failed"


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    version: str
    name: str
    model_type: str  # 'xgboost', 'lightgbm', 'sklearn', 'pytorch', 'onnx', 'custom'
    framework: str
    framework_version: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    trained_at: Optional[datetime] = None
    training_data_hash: str = ""
    training_config: Dict[str, Any] = field(default_factory=dict)
    features: List[str] = field(default_factory=list)
    target: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)  # validation metrics
    status: ModelStatus = ModelStatus.TRAINING
    artifact_path: str = ""
    artifact_hash: str = ""
    size_bytes: int = 0
    tags: Dict[str, str] = field(default_factory=dict)
    promoted_at: Optional[datetime] = None
    promoted_by: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'version': self.version,
            'name': self.name,
            'model_type': self.model_type,
            'framework': self.framework,
            'framework_version': self.framework_version,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'trained_at': self.trained_at.isoformat() if self.trained_at else None,
            'training_data_hash': self.training_data_hash,
            'training_config': self.training_config,
            'features': self.features,
            'target': self.target,
            'metrics': self.metrics,
            'status': self.status.value,
            'artifact_path': self.artifact_path,
            'artifact_hash': self.artifact_hash,
            'size_bytes': self.size_bytes,
            'tags': self.tags,
            'promoted_at': self.promoted_at.isoformat() if self.promoted_at else None,
            'promoted_by': self.promoted_by,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetadata':
        meta = cls(
            version=data['version'],
            name=data['name'],
            model_type=data['model_type'],
            framework=data['framework'],
            framework_version=data['framework_version'],
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None,
            trained_at=datetime.fromisoformat(data['trained_at']) if data.get('trained_at') else None,
            training_data_hash=data.get('training_data_hash', ''),
            training_config=data.get('training_config', {}),
            features=data.get('features', []),
            target=data.get('target', ''),
            metrics=data.get('metrics', {}),
            status=ModelStatus(data.get('status', 'training')),
            artifact_path=data.get('artifact_path', ''),
            artifact_hash=data.get('artifact_hash', ''),
            size_bytes=data.get('size_bytes', 0),
            tags=data.get('tags', {}),
            promoted_at=datetime.fromisoformat(data['promoted_at']) if data.get('promoted_at') else None,
            promoted_by=data.get('promoted_by', ''),
        )
        return meta


class ABTestConfig:
    """Configuration for A/B test."""
    def __init__(
        self,
        name: str,
        control_version: str,
        treatment_version: str,
        traffic_split: float = 0.1,  # fraction to treatment
        min_samples: int = 1000,
        max_duration_days: int = 14,
        metrics: List[str] = None,
        significance_level: float = 0.05,
        min_effect_size: float = 0.01,
    ):
        self.name = name
        self.control_version = control_version
        self.treatment_version = treatment_version
        self.traffic_split = traffic_split
        self.min_samples = min_samples
        self.max_duration_days = max_duration_days
        self.metrics = metrics or ['edge', 'clv', 'win_rate', 'roi']
        self.significance_level = significance_level
        self.min_effect_size = min_effect_size
        self.created_at = datetime.utcnow()
        self.status = 'running'
        self.results: Dict[str, Any] = {}


@dataclass
class ABTestResult:
    """Results of an A/B test."""
    test_name: str
    control_version: str
    treatment_version: str
    control_metrics: Dict[str, float]
    treatment_metrics: Dict[str, float]
    p_values: Dict[str, float]
    significant: Dict[str, bool]
    recommendation: str  # 'promote_treatment', 'keep_control', 'extend_test'
    confidence: float
    samples_control: int
    samples_treatment: int
    duration_days: float
    concluded_at: datetime


class ModelRegistry:
    """
    Central model registry with versioning, A/B testing, and shadow deployment.
    """
    
    def __init__(
        self,
        db_path: str = "models/registry.db",
        artifact_dir: str = "models/artifacts",
    ):
        self.db_path = Path(db_path)
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        
        self._lock = threading.RLock()
        self._models: Dict[str, Any] = {}  # version -> loaded model
        self._metadata: Dict[str, ModelMetadata] = {}
        self._ab_tests: Dict[str, ABTestConfig] = {}
        self._ab_results: Dict[str, List[Dict]] = {}  # test_name -> list of observations
        self._shadow_models: Dict[str, str] = {}  # shadow_version -> production_version
        self._traffic_splits: Dict[str, float] = {}  # version -> traffic percentage
        
        self._init_db()
        self._load_metadata()
    
    def _init_db(self) -> None:
        """Initialize SQLite database for persistence."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    version TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    model_type TEXT NOT NULL,
                    framework TEXT NOT NULL,
                    framework_version TEXT,
                    created_at TEXT NOT NULL,
                    trained_at TEXT,
                    training_data_hash TEXT,
                    training_config TEXT,
                    features TEXT,
                    target TEXT,
                    metrics TEXT,
                    status TEXT NOT NULL,
                    artifact_path TEXT,
                    artifact_hash TEXT,
                    size_bytes INTEGER,
                    tags TEXT,
                    promoted_at TEXT,
                    promoted_by TEXT,
                    metadata TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ab_tests (
                    name TEXT PRIMARY KEY,
                    control_version TEXT NOT NULL,
                    treatment_version TEXT NOT NULL,
                    traffic_split REAL NOT NULL,
                    min_samples INTEGER,
                    max_duration_days INTEGER,
                    metrics TEXT,
                    significance_level REAL,
                    min_effect_size REAL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    concluded_at TEXT,
                    results TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ab_test_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    test_name TEXT NOT NULL,
                    variant TEXT NOT NULL,  -- 'control' or 'treatment'
                    metrics TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    trace_id TEXT
                )
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ab_observations_test 
                ON ab_test_observations(test_name)
            """)
            
            conn.commit()
    
    def _load_metadata(self) -> None:
        """Load model metadata from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM models").fetchall()
            for row in rows:
                meta = ModelMetadata(
                    version=row['version'],
                    name=row['name'],
                    model_type=row['model_type'],
                    framework=row['framework'],
                    framework_version=row['framework_version'] or '',
                    created_at=datetime.fromisoformat(row['created_at']),
                    trained_at=datetime.fromisoformat(row['trained_at']) if row['trained_at'] else None,
                    training_data_hash=row['training_data_hash'] or '',
                    training_config=json.loads(row['training_config']) if row['training_config'] else {},
                    features=json.loads(row['features']) if row['features'] else [],
                    target=row['target'] or '',
                    metrics=json.loads(row['metrics']) if row['metrics'] else {},
                    status=ModelStatus(row['status']),
                    artifact_path=row['artifact_path'] or '',
                    artifact_hash=row['artifact_hash'] or '',
                    size_bytes=row['size_bytes'] or 0,
                    tags=json.loads(row['tags']) if row['tags'] else {},
                    promoted_at=datetime.fromisoformat(row['promoted_at']) if row['promoted_at'] else None,
                    promoted_by=row['promoted_by'] or '',
                )
                self._metadata[row['version']] = meta
    
    def _save_metadata(self, meta: ModelMetadata) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO models 
                (version, name, model_type, framework, framework_version,
                 created_at, trained_at, training_data_hash, training_config,
                 features, target, metrics, status, artifact_path,
                 artifact_hash, size_bytes, tags, promoted_at, promoted_by, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                meta.version, meta.name, meta.model_type, meta.framework,
                meta.framework_version, meta.created_at.isoformat(),
                meta.trained_at.isoformat() if meta.trained_at else None,
                meta.training_data_hash, json.dumps(meta.training_config),
                json.dumps(meta.features), meta.target,
                json.dumps(meta.metrics), meta.status.value,
                meta.artifact_path, meta.artifact_hash, meta.size_bytes,
                json.dumps(meta.tags),
                meta.promoted_at.isoformat() if meta.promoted_at else None,
                meta.promoted_by,
                json.dumps(meta.tags)
            ))
            conn.commit()
    
    # --- Model Registration ---
    
    def register_model(
        self,
        model: Any,
        version: str,
        name: str,
        model_type: str,
        framework: str,
        framework_version: str,
        features: List[str],
        target: str,
        metrics: Dict[str, float],
        training_config: Dict[str, Any],
        training_data_hash: str,
        artifact_path: Optional[str] = None,
        tags: Dict[str, str] = None,
    ) -> ModelMetadata:
        """Register a new model version."""
        with self._lock:
            if version in self._metadata:
                raise ValueError(f"Model version {version} already exists")
            
            # Save artifact if provided
            artifact_path = ""
            artifact_hash = ""
            size_bytes = 0
            
            if artifact_path and Path(artifact_path).exists():
                dest = self.artifact_dir / f"{version}.pkl"
                import shutil
                shutil.copy2(artifact_path, dest)
                artifact_path = str(dest)
                
                with open(dest, 'rb') as f:
                    content = f.read()
                    artifact_hash = hashlib.sha256(content).hexdigest()
                size_bytes = Path(artifact_path).stat().st_size
            
            meta = ModelMetadata(
                version=version,
                name=name,
                model_type=model_type,
                framework=framework,
                framework_version=framework_version,
                training_data_hash=artifact_path,
                training_config=training_config,
                features=features,
                target=target,
                metrics=metrics,
                status=ModelStatus.STAGING,
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                size_bytes=size_bytes,
                tags=tags or {},
            )
            
            self._metadata[version] = meta
            self._save_metadata(meta)
            
            logger.info(f"Registered model {name} v{version} (status: STAGING)")
            return meta
    
    def load_model(self, version: str) -> Any:
        """Load a model from artifact storage."""
        with self._lock:
            if version in self._models:
                return self._models[version]
            
            meta = self._metadata.get(version)
            if not meta:
                raise ValueError(f"Model version {version} not found")
            
            if not meta.artifact_path or not Path(meta.artifact_path).exists():
                raise FileNotFoundError(f"Model artifact not found: {meta.artifact_path}")
            
            # Load based on framework
            if meta.framework == 'xgboost':
                import xgboost as xgb
                model = xgb.Booster()
                model.load_model(meta.artifact_path)
            elif meta.framework == 'lightgbm':
                import lightgbm as lgb
                model = lgb.Booster(model_file=meta.artifact_path)
            elif meta.framework == 'sklearn':
                import joblib
                model = joblib.load(meta.artifact_path)
            elif meta.framework == 'onnx':
                import onnxruntime as ort
                model = ort.InferenceSession(meta.artifact_path)
            elif meta.framework == 'pytorch':
                import torch
                model = torch.load(meta.artifact_path, map_location='cpu')
            else:
                import pickle
                with open(meta.artifact_path, 'rb') as f:
                    model = pickle.load(f)
            
            self._models[version] = model
            return model
    
    def unload_model(self, version: str) -> None:
        """Unload model from memory."""
        with self._lock:
            if version in self._models:
                del self._models[version]
    
    def get_metadata(self, version: str) -> Optional[ModelMetadata]:
        return self._metadata.get(version)
    
    def list_models(self, status: Optional[ModelStatus] = None) -> List[ModelMetadata]:
        with self._lock:
            models = list(self._metadata.values())
            if status:
                models = [m for m in models if m.status == status]
            return sorted(models, key=lambda m: m.created_at, reverse=True)
    
    def update_status(self, version: str, status: ModelStatus, promoted_by: str = "") -> None:
        with self._lock:
            if version not in self._metadata:
                raise ValueError(f"Model version {version} not found")
            
            meta = self._metadata[version]
            old_status = meta.status
            meta.status = status
            
            if status == ModelStatus.PRODUCTION:
                meta.promoted_at = datetime.utcnow()
                meta.promoted_by = promoted_by or "system"
            
            self._save_metadata(meta)
            logger.info(f"Model {version} status changed: {old_status.value} -> {status.value}")
    
    def promote(self, version: str, promoted_by: str = "") -> None:
        """Promote a model to production."""
        self.update_status(version, ModelStatus.PRODUCTION, promoted_by)
    
    def archive(self, version: str) -> None:
        """Archive a model version."""
        self.update_status(version, ModelStatus.ARCHIVED)
    
    # --- A/B Testing ---
    
    def start_ab_test(self, config: ABTestConfig) -> None:
        """Start an A/B test between two model versions."""
        with self._lock:
            if config.name in self._ab_tests:
                raise ValueError(f"A/B test {config.name} already exists")
            
            # Verify both versions exist
            for v in [config.control_version, config.treatment_version]:
                if v not in self._metadata:
                    raise ValueError(f"Model version {v} not found in registry")
            
            self._ab_tests[config.name] = config
            self._ab_results[config.name] = []
            
            # Set traffic split
            self._traffic_splits[config.treatment_version] = config.traffic_split
            self._traffic_splits[config.control_version] = 1.0 - config.traffic_split
            
            # Persist
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO ab_tests 
                    (name, control_version, treatment_version, traffic_split,
                     min_samples, max_duration_days, metrics, significance_level,
                     min_effect_size, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    config.name, config.control_version, config.treatment_version,
                    config.traffic_split, config.min_samples, config.max_duration_days,
                    json.dumps(config.metrics), config.significance_level,
                    config.min_effect_size, config.status,
                    config.created_at.isoformat()
                ))
                conn.commit()
            
            logger.info(f"Started A/B test: {config.name} ({config.control_version} vs {config.treatment_version})")
    
    def record_ab_observation(
        self,
        test_name: str,
        variant: str,  # 'control' or 'treatment'
        metrics: Dict[str, float],
        trace_id: str = ""
    ) -> None:
        """Record an observation for an A/B test."""
        with self._lock:
            if test_name not in self._ab_tests:
                return
            
            test = self._ab_tests[test_name]
            if test.status != 'running':
                return
            
            observation = {
                'test_name': test_name,
                'variant': variant,
                'metrics': metrics,
                'timestamp': datetime.utcnow().isoformat(),
                'trace_id': trace_id,
            }
            
            self._ab_results[test_name].append(observation)
            
            # Persist
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO ab_test_observations (test_name, variant, metrics, timestamp, trace_id)
                    VALUES (?, ?, ?, ?, ?)
                """, (test_name, variant, json.dumps(metrics), datetime.utcnow().isoformat(), trace_id))
                conn.commit()
    
    def get_ab_test_results(self, test_name: str) -> Optional[ABTestResult]:
        """Analyze A/B test results."""
        with self._lock:
            if test_name not in self._ab_tests:
                return None
            
            test = self._ab_tests[test_name]
            observations = self._ab_results.get(test_name, [])
            
            if not observations:
                return None
            
            # Separate control and treatment
            control_obs = [o for o in observations if o['variant'] == 'control']
            treatment_obs = [o for o in observations if o['variant'] == 'treatment']
            
            if len(control_obs) < 30 or len(treatment_obs) < 30:
                return ABTestResult(
                    test_name=test_name,
                    control_version=test.control_version,
                    treatment_version=test.treatment_version,
                    control_metrics={},
                    treatment_metrics={},
                    p_values={},
                    significant={},
                    recommendation='extend_test',
                    confidence=0.0,
                    samples_control=len(control_obs),
                    samples_treatment=len(treatment_obs),
                    duration_days=(datetime.utcnow() - datetime.fromisoformat(test.created_at)).days,
                    concluded_at=datetime.utcnow(),
                )
            
            # Calculate metrics
            control_metrics = {}
            treatment_metrics = {}
            p_values = {}
            significant = {}
            
            for metric in test.metrics:
                control_vals = [o['metrics'].get(metric, 0) for o in control_obs if metric in o['metrics']]
                treatment_vals = [o['metrics'].get(metric, 0) for o in treatment_obs if metric in o['metrics']]
                
                if control_vals and treatment_vals:
                    import scipy.stats as stats
                    control_mean = np.mean(control_vals)
                    treatment_mean = np.mean(treatment_vals)
                    
                    control_metrics[metric] = control_mean
                    treatment_metrics[metric] = treatment_mean
                    
                    # t-test
                    t_stat, p_val = stats.ttest_ind(treatment_vals, control_vals)
                    p_values[metric] = p_val
                    significant[metric] = p_val < test.significance_level
            
            # Determine recommendation
            sig_count = sum(significant.values())
            total_metrics = len(test.metrics)
            
            if sig_count == 0:
                recommendation = 'keep_control'
            elif sig_count == total_metrics:
                recommendation = 'promote_treatment'
            else:
                recommendation = 'extend_test'
            
            return ABTestResult(
                test_name=test_name,
                control_version=test.control_version,
                treatment_version=test.treatment_version,
                control_metrics=control_metrics,
                treatment_metrics=treatment_metrics,
                p_values=p_values,
                significant=significant,
                recommendation=recommendation,
                confidence=1.0 - min(p_values.values()) if p_values else 0.0,
                samples_control=len(control_obs),
                samples_treatment=len(treatment_obs),
                duration_days=(datetime.utcnow() - datetime.fromisoformat(test.created_at)).days,
                concluded_at=datetime.utcnow(),
            )
    
    def conclude_ab_test(self, test_name: str) -> Optional[ABTestResult]:
        """Conclude an A/B test."""
        result = self.get_ab_test_results(test_name)
        if result:
            with self._lock:
                if test_name in self._ab_tests:
                    self._ab_tests[test_name].status = 'completed'
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute("""
                            UPDATE ab_tests SET status=?, concluded_at=?, results=?
                            WHERE name=?
                        """, ('completed', datetime.utcnow().isoformat(), 
                              json.dumps({
                                  'recommendation': result.recommendation,
                                  'p_values': result.p_values,
                                  'significant': result.significant,
                              }), test_name)
                        conn.commit()
                
                # If promoting treatment, update model status
                if result.recommendation == 'promote_treatment':
                    self.promote(test.treatment_version, promoted_by=f"ab_test:{test_name}")
        
        return result
    
    def get_traffic_split(self, version: str) -> float:
        """Get traffic split for a model version."""
        return self._traffic_splits.get(version, 1.0 if self._is_production(version) else 0.0)
    
    def _is_production(self, version: str) -> bool:
        meta = self._metadata.get(version)
        return meta and meta.status == ModelStatus.PRODUCTION
    
    def select_model_for_request(self, trace_id: str = "") -> str:
        """Select model version for a request based on traffic splits."""
        with self._lock:
            # Get production model
            prod_versions = [v for v, m in self._metadata.items() 
                           if m.status == ModelStatus.PRODUCTION]
            
            if not prod_versions:
                # Fallback to latest staging
                staging = [v for v, m in self._metadata.items() 
                          if m.status == ModelStatus.STAGING]
                return staging[0] if staging else None
            
            if len(prod_versions) == 1:
                return prod_versions[0]
            
            # Multiple production models - use traffic split
            for version in prod_versions:
                split = self._traffic_splits.get(version, 0.0)
                if split > 0:
                    # Deterministic assignment based on trace_id
                    hash_val = int(hashlib.md5(f"{trace_id}:{version}".encode()).hexdigest(), 16)
                    if (hash_val % 10000) / 10000 < split:
                        return version
            
            return prod_versions[0]
    
    # --- Shadow Deployment ---
    
    def add_shadow_model(self, shadow_version: str, production_version: str) -> None:
        """Deploy a model in shadow mode alongside production."""
        with self._lock:
            if shadow_version not in self._metadata:
                raise ValueError(f"Shadow version {shadow_version} not found")
            if production_version not in self._metadata:
                raise ValueError(f"Production version {production_version} not found")
            
            self._metadata[shadow_version].status = ModelStatus.SHADOW
            self._save_metadata(self._metadata[shadow_version])
            self._shadow_models[shadow_version] = production_version
            
            logger.info(f"Deployed {shadow_version} as shadow to {production_version}")
    
    def remove_shadow_model(self, shadow_version: str) -> None:
        """Remove a model from shadow deployment."""
        with self._lock:
            if shadow_version in self._shadow_models:
                self._metadata[shadow_version].status = ModelStatus.STAGING
                self._save_metadata(self._metadata[shadow_version])
                del self._shadow_models[shadow_version]
    
    def get_shadow_predictions(self, production_version: str) -> List[str]:
        """Get shadow models for a production version."""
        return [v for v, p in self._shadow_models.items() if p == production_version]
    
    def record_shadow_prediction(
        self,
        production_version: str,
        shadow_version: str,
        input_data: Dict,
        prod_prediction: float,
        shadow_prediction: float,
        actual_outcome: Optional[float] = None,
    ) -> None:
        """Record shadow prediction for later comparison."""
        # Could store in database for later analysis
        pass
    
    def get_model(self, version: str) -> Any:
        """Get loaded model (loads if needed)."""
        return self.load_model(version)
    
    def predict(self, version: str, features: Dict[str, float]) -> float:
        """Make prediction using specified model version."""
        model = self.load_model(version)
        meta = self._metadata[version]
        
        # Prepare features in correct order
        feature_vector = [features.get(f, 0.0) for f in meta.features]
        
        if meta.framework == 'xgboost':
            import xgboost as xgb
            dmatrix = xgb.DMatrix([feature_vector])
            return float(model.predict(dmatrix)[0])
        elif meta.framework == 'lightgbm':
            return float(model.predict([feature_vector])[0])
        elif meta.framework == 'sklearn':
            return float(model.predict_proba([feature_vector])[0][1])
        elif meta.framework == 'onnx':
            input_name = model.get_inputs()[0].name
            return float(model.run(None, {input_name: np.array([feature_vector], dtype=np.float32)})[0][0])
        elif meta.framework == 'pytorch':
            import torch
            with torch.no_grad():
                tensor = torch.tensor([feature_vector], dtype=torch.float32)
                return float(model(tensor).item())
        else:
            import pickle
            return float(model.predict_proba([feature_vector])[0][1])


# Global registry instance
_model_registry: Optional[ModelRegistry] = None
_registry_lock = threading.Lock()


def get_model_registry(
    db_path: str = "models/registry.db",
    artifact_dir: str = "models/artifacts",
) -> ModelRegistry:
    """Get or create global model registry."""
    global _model_registry
    with _registry_lock:
        if _model_registry is None:
            _model_registry = ModelRegistry(db_path, artifact_dir)
        return _model_registry


def get_model_registry_sync() -> ModelRegistry:
    """Get model registry (must be initialized first)."""
    global _model_registry
    if _model_registry is None:
        raise RuntimeError("Model registry not initialized. Call get_model_registry() first.")
    return _model_registry