"""
Automated Model Retraining Pipeline.
Monitors production models for calibration drift and performance degradation,
automatically retrains and promotes via shadow -> canary -> production pipeline.
"""

from __future__ import annotations
import asyncio
import threading
import hashlib
import json
import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

import numpy as np

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    xgb = None

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    lgb = None

try:
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.isotonic import IsotonicRegression
    from sklearn.calibration import CalibratedClassifierCV
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    TimeSeriesSplit = None
    IsotonicRegression = None
    CalibratedClassifierCV = None
from .. import db as dbmod
from ..engine import calibrate
from ..engine import odds_math as om
from .registry import ModelRegistry, ModelStatus, ModelMetadata, get_model_registry

logger = logging.getLogger(__name__)



@dataclass
class RetrainConfig:
    """Configuration for automated retraining."""
    # Drift thresholds
    max_brier_drift_pct: float = 0.05      # 5% Brier score increase triggers retrain
    max_logloss_drift_pct: float = 0.05
    min_calibration_samples: int = 500     # Minimum samples for reliable drift detection
    
    # Performance thresholds
    min_edge_roi: float = 0.02             # Minimum 2% ROI to keep model
    max_clv_drift_bps: float = 50.0        # Max 50 bps CLV drift
    min_clv_pct: float = 0.50              # Minimum 50% CLV rate
    
    # Data requirements
    min_training_samples: int = 2000       # Minimum samples for retrain
    lookback_days: int = 90                # Training window
    retrain_cooldown_days: int = 7         # Don't retrain more than once per week
    
    # Shadow deployment
    shadow_duration_days: int = 3          # Days in shadow before canary
    canary_traffic_pct: float = 0.05       # 5% traffic to canary
    canary_duration_days: int = 2          # Days in canary before promotion
    canary_min_samples: int = 100          # Minimum samples for canary decision
    
    # Promotion criteria
    canary_min_edge_improvement: float = 0.005  # 0.5pp edge improvement
    canary_min_clv_improvement_bps: float = 10  # 10 bps CLV improvement


@dataclass
class RetrainResult:
    """Result of a retraining attempt."""
    success: bool
    model_version: str
    old_version: str
    metrics_before: Dict[str, float]
    metrics_after: Dict[str, float]
    promoted: bool
    error: Optional[str] = None


class ModelRetrainer:
    """
    Automated model retraining pipeline.
    Monitors production models, retrains on drift, promotes via shadow -> canary -> production.
    """
    
    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        config: Optional[RetrainConfig] = None,
    ):
        self.registry = registry or get_model_registry()
        self.config = config or RetrainConfig()
        self._running = False
        self._last_retrain: Dict[str, datetime] = {}
    
    async def check_and_retrain_all(self) -> List[RetrainResult]:
        """Check all production models for drift and retrain if needed."""
        results = []
        
        for version, meta in self.registry._metadata.items():
            if meta.status != ModelStatus.PRODUCTION:
                continue
            
            # Check cooldown
            last = self._last_retrain.get(meta.version)
            if last and (datetime.utcnow() - last).days < self.config.retrain_cooldown_days:
                continue
            
            try:
                result = await self._check_and_retrain(meta)
                if result.success:
                    self._last_retrain[meta.version] = datetime.utcnow()
                results.append(result)
            except Exception as e:
                logger.error(f"Retrain check failed for {meta.version}: {e}")
                results.append(RetrainResult(
                    success=False, model_version="", old_version=meta.version,
                    metrics_before={}, metrics_after={}, promoted=False, error=str(e)
                ))
        
        return results
    
    async def _check_and_retrain(self, meta: ModelMetadata) -> RetrainResult:
        """Check a single model for drift and retrain if needed."""
        # 1. Evaluate current performance
        metrics_before = await self._evaluate_model(meta)
        
        # 2. Check if retrain is needed
        if not self._needs_retrain(meta, metrics_before):
            return RetrainResult(
                success=True, model_version=meta.version, old_version=meta.version,
                metrics_before=metrics_before, metrics_after=metrics_before,
                promoted=False, error="No drift detected"
            )
        
        # 3. Retrain model
        logger.info(f"Retraining model {meta.version} due to drift")
        new_version = await self._retrain_model(meta)
        
        # 2. Evaluate new model
        metrics_after = await self._evaluate_model(self.registry._metadata[new_version])
        
        # 3. Deploy to shadow
        self.registry.add_shadow_model(new_version, meta.version)
        
        # 4. Wait for shadow evaluation
        await asyncio.sleep(self.config.shadow_duration_days * 86400)
        
        # 5. Evaluate shadow performance
        shadow_metrics = await self._evaluate_shadow(new_version, meta.version)
        
        if not self._should_promote_from_shadow(meta, shadow_metrics):
            self.registry.remove_shadow_model(new_version)
            self.registry.update_status(new_version, ModelStatus.ARCHIVED)
            return RetrainResult(
                success=False, model_version=new_version, old_version=meta.version,
                metrics_before=metrics_before, metrics_after=shadow_metrics,
                promoted=False, error="Shadow evaluation failed"
            )
        
        # 6. Deploy to canary
        await self._deploy_canary(new_version, meta.version)
        
        # 7. Wait for canary evaluation
        await asyncio.sleep(self.config.canary_duration_days * 86400)
        
        # 7. Evaluate canary
        canary_metrics = await self._evaluate_canary(new_version)
        
        if not self._should_promote_from_canary(meta, canary_metrics):
            self.registry.remove_shadow_model(new_version)
            self.registry.update_status(new_version, ModelStatus.ARCHIVED)
            return RetrainResult(
                success=False, model_version=new_version, old_version=meta.version,
                metrics_before=metrics_before, metrics_after=canary_metrics,
                promoted=False, error="Canary evaluation failed"
            )
        
        # 8. Promote to production
        self.registry.promote(new_version)
        self.registry.archive(meta.version)
        
        return RetrainResult(
            success=True, model_version=new_version, old_version=meta.version,
            metrics_before=metrics_before, metrics_after=canary_metrics,
            promoted=True
        )
    
    def _needs_retrain(self, meta: ModelMetadata, metrics: Dict) -> bool:
        """Check if model needs retraining based on drift thresholds."""
        # Brier score drift
        if 'brier' in meta.metrics and 'brier' in metrics:
            drift = (metrics['brier'] - meta.metrics['brier']) / meta.metrics['brier']
            if drift > self.config.max_brier_drift_pct:
                logger.warning(f"Model {meta.version} Brier drift: {drift:.2%}")
                return True
        
        # Log-loss drift
        if 'log_loss' in meta.metrics and 'log_loss' in metrics:
            drift = (metrics['log_loss'] - meta.metrics['log_loss']) / meta.metrics['log_loss']
            if drift > self.config.max_logloss_drift_pct:
                logger.warning(f"Model {meta.version} LogLoss drift: {drift:.2%}")
                return True
        
        # CLV drift
        if 'clv_pct' in meta.metrics and 'clv_pct' in metrics:
            clv_drift = (meta.metrics['clv_pct'] - metrics['clv_pct']) * 10000  # bps
            if clv_drift > self.config.max_clv_drift_bps:
                logger.warning(f"Model {meta.version} CLV drift: {clv_drift:.0f} bps")
                return True
        
        # CLV rate below threshold
        if metrics.get('clv_pct', 1.0) < self.config.min_clv_pct:
            logger.warning(f"Model {meta.version} CLV rate below threshold: {metrics['clv_pct']:.1%}")
            return True
        
        # Edge ROI below threshold
        if metrics.get('avg_edge', 1.0) < self.config.min_edge_roi:
            logger.warning(f"Model {meta.version} edge ROI below threshold: {metrics['avg_edge']:.2%}")
            return True
        
        return False
    
    async def _evaluate_model(self, meta: ModelMetadata) -> Dict[str, float]:
        """Evaluate a model on recent settled picks."""
        # Get recent picks for this model
        rows = dbmod.execute("""
            SELECT model_prob, implied_prob, price, edge, result, clv_delta, market
            FROM picks
            WHERE model_version = ? AND result IN ('win','loss')
              AND ts > ?
            ORDER BY ts DESC
            LIMIT 1000
        """, (meta.version, (datetime.utcnow() - timedelta(days=30)).timestamp())).fetchall()
        
        if len(rows) < self.config.min_calibration_samples:
            return {}
        
        return self._compute_metrics(rows)
    
    def _compute_metrics(self, rows: List) -> Dict[str, float]:
        """Compute evaluation metrics from pick rows."""
        if not rows:
            return {}
        
        n = len(rows)
        wins = sum(1 for r in rows if r['result'] == 'win')
        win_rate = wins / n
        
        edges = [r['edge'] for r in rows if r['edge'] is not None]
        avg_edge = np.mean(edges) if edges else 0
        
        units = [r['units'] or 0 for r in rows]
        total_units = sum(units)
        roi = total_units / n if n > 0 else 0
        
        # Brier score
        brier = 0.0
        log_loss = 0.0
        for r in rows:
            p = max(0.01, min(0.99, r['model_prob'] or 0.5))
            o = 1.0 if r['result'] == 'win' else 0.0
            brier += (p - o) ** 2
            log_loss += -(o * np.log(p) + (1 - o) * np.log(1 - p))
        
        brier /= n
        log_loss /= n
        
        # CLV
        clv_deltas = [r['clv_delta'] for r in rows if r['clv_delta'] is not None]
        clv_pct = sum(1 for d in clv_deltas if d > 0) / len(clv_deltas) if clv_deltas else 0
        avg_clv = np.mean(clv_deltas) if clv_deltas else 0
        
        # Edge ROI
        edge_roi = 0
        if edges:
            winning_edges = [e for i, e in enumerate(edges) if rows[i]['result'] == 'win']
            losing_edges = [e for i, e in enumerate(edges) if rows[i]['result'] == 'loss']
            edge_roi = (np.mean(winning_edges) - np.mean(losing_edges)) if winning_edges and losing_edges else 0
        
        return {
            'n': n,
            'win_rate': win_rate,
            'avg_edge': avg_edge,
            'roi': roi,
            'brier': brier,
            'log_loss': log_loss,
            'clv_pct': clv_pct,
            'avg_clv': avg_clv,
            'avg_edge': avg_edge,
            'edge_roi': edge_roi,
        }
    
    async def _retrain_model(self, meta: ModelMetadata) -> str:
        """Retrain a model with latest data and register new version."""
        # 1. Prepare training data
        X, y, feature_names = await self._prepare_training_data(meta)
        
        if len(X) < self.config.min_training_samples:
            raise ValueError(f"Insufficient training data: {len(X)} < {self.config.min_training_samples}")
        
        # 2. Train new model (using same framework as original)
        if meta.framework == 'xgboost':
            model, metrics = await self._train_xgboost(X, y, meta.training_config)
        elif meta.framework == 'lightgbm':
            model, metrics = await self._train_lightgbm(X, y, meta.training_config)
        else:
            raise ValueError(f"Unsupported framework: {meta.framework}")
        
        # 3. Calibrate
        calibrated_model = self._calibrate_model(model, X, y)
        
        # 2. Save artifact
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        new_version = f"{meta.name}_v{int(time.time())}"
        artifact_path = self.registry.artifact_dir / f"{new_version}.pkl"
        
        # Save model + calibration
        artifact = {
            'model': model,
            'calibrator': IsotonicRegression().fit([], []),  # placeholder
            'meta': {
                'version': new_version,
                'features': feature_names,
                'target': 'win',
                'trained_at': datetime.utcnow().isoformat(),
                'metrics': metrics,
            }
        }
        
        with open(artifact_path, 'wb') as f:
            pickle.dump(artifact, f)
        
        # 3. Register new version
        new_meta = self.registry.register_model(
            model=model,
            version=new_version,
            name=meta.name,
            model_type=meta.model_type,
            framework=meta.framework,
            framework_version=meta.framework_version,
            features=feature_names,
            target=meta.target,
            metrics=metrics,
            training_config=meta.training_config,
            training_data_hash=hashlib.sha256(pickle.dumps((X, y))).hexdigest()[:16],
            artifact_path=str(artifact_path),
            tags={'retrained_from': meta.version, 'auto': 'true'},
        )
        
        # Copy sharp book weights, etc.
        new_meta.training_data_hash = meta.training_data_hash
        
        return new_version
    
    async def _prepare_training_data(self, meta: ModelMetadata) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare training data from database."""
        # Get features and labels from picks table
        query = """
            SELECT category_scores, model_prob, implied_prob, price, point, 
                   market, sport, result, win_prob
            FROM picks
            WHERE model_version = ? AND result IN ('win','loss')
              AND ts > ?
            ORDER BY ts DESC
        """
        cutoff = (datetime.utcnow() - timedelta(days=self.config.lookback_days)).timestamp()
        rows = dbmod.execute(query, (meta.version, cutoff)).fetchall()
        
        if len(rows) < self.config.min_training_samples:
            raise ValueError(f"Insufficient data: {len(rows)} < {self.config.min_training_samples}")
        
        # Extract features
        X = []
        y = []
        feature_names = [
            'matchup', 'context', 'roster_news', 'market_clv',
            'edge', 'implied_prob', 'price', 'point'
        ]
        
        for row in rows:
            if row['result'] not in ('win', 'loss'):
                continue
            y.append(1 if row['result'] == 'win' else 0)
            
            cat = json.loads(row['category_scores']) if row['category_scores'] else {}
            X.append([
                cat.get('matchup', 0.5),
                cat.get('context', 0.5),
                cat.get('roster_news', 0.5),
                cat.get('market_clv', 0.5),
                row['edge'] or 0,
                row['implied_prob'] or 0.5,
                row['price'] or 0,
                row['point'] or 0,
            ])
        
        return np.array(X), np.array(y), feature_names
    
    async def _train_xgboost(self, X: np.ndarray, y: np.ndarray, config: Dict) -> Tuple[Any, Dict]:
        """Train XGBoost model with time-series CV."""
        dtrain = xgb.DMatrix(X, label=y)
        
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'eta': config.get('eta', 0.05),
            'max_depth': config.get('max_depth', 4),
            'subsample': config.get('subsample', 0.8),
            'colsample_bytree': config.get('colsample_bytree', 0.8),
            'min_child_weight': config.get('min_child_weight', 1),
            'seed': 42,
        }
        
        # Time-series CV
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dval = xgb.DMatrix(X_val, label=y_val)
            
            model = xgb.train(params, dtrain, num_boost_round=1000,
                            evals=[(dval, 'val')], early_stopping_rounds=20,
                            verbose_eval=False)
            cv_scores.append(model.best_score)
        
        # Final model on all data
        model = xgb.train(params, xgb.DMatrix(X, label=y), 
                         num_boost_round=model.best_iteration)
        
        return model, {'cv_logloss': np.mean(cv_scores), 'cv_logloss_std': np.std(cv_scores)}
    
    async def _train_lightgbm(self, X: np.ndarray, y: np.ndarray, config: Dict) -> Tuple[Any, Dict]:
        """Train LightGBM model."""
        lgb_train = lgb.Dataset(X, label=y)
        
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'learning_rate': config.get('learning_rate', 0.05),
            'num_leaves': config.get('num_leaves', 31),
            'feature_fraction': config.get('feature_fraction', 0.8),
            'bagging_fraction': config.get('bagging_fraction', 0.8),
            'bagging_freq': 5,
            'verbose': -1,
            'seed': 42,
        }
        
        model = lgb.train(params, lgb_train, num_boost_round=1000,
                         valid_sets=[lgb_train], early_stopping_rounds=20,
                         verbose_eval=False)
        
        return model, {'best_iteration': model.best_iteration}
    
    def _calibrate_model(self, model: Any, X: np.ndarray, y: np.ndarray) -> Any:
        """Apply isotonic calibration."""
        calibrator = IsotonicRegression(out_of_bounds='clip')
        
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X)[:, 1]
        elif hasattr(model, 'predict'):
            dtest = xgb.DMatrix(X)
            probs = model.predict(dtest)
        else:
            probs = model.predict(X)
        
        calibrator.fit(probs, y)
        return calibrator
    
    async def _evaluate_shadow(self, shadow_version: str, prod_version: str) -> Dict:
        """Evaluate shadow model against production."""
        # Get shadow picks vs production picks
        shadow_picks = dbmod.execute("""
            SELECT model_prob, implied_prob, edge, result, clv_delta
            FROM picks WHERE model_version = ? AND result IN ('win','loss')
            AND ts > ?
        """, (shadow_version, (datetime.utcnow() - timedelta(days=7)).timestamp())).fetchall()
        
        prod_picks = dbmod.execute("""
            SELECT model_prob, implied_prob, edge, result, clv_delta
            FROM picks WHERE model_version = ? AND result IN ('win','loss')
            AND ts > ?
        """, (prod_version, (datetime.utcnow() - timedelta(days=7)).timestamp())).fetchall()
        
        shadow_metrics = self._compute_metrics(shadow_picks)
        prod_metrics = self._compute_metrics(prod_picks)
        
        # Shadow must beat production on CLV and Brier
        return {
            'shadow_brier': shadow_metrics.get('brier', 1),
            'prod_brier': prod_metrics.get('brier', 1),
            'shadow_clv': shadow_metrics.get('clv_pct', 0),
            'prod_clv': prod_metrics.get('clv_pct', 0),
            'brier_improvement': (prod_metrics.get('brier', 1) - shadow_metrics.get('brier', 1)) / prod_metrics.get('brier', 1),
            'clv_improvement_bps': (shadow_metrics.get('clv_pct', 0) - prod_metrics.get('clv_pct', 0)) * 10000,
        }
    
    def _should_promote_from_shadow(self, prod_meta: ModelMetadata, shadow_metrics: Dict) -> bool:
        """Decide if shadow model should be promoted to canary."""
        # Must beat production on Brier and CLV
        if shadow_metrics['shadow_brier'] >= shadow_metrics['prod_brier']:
            logger.info(f"Shadow Brier {shadow_metrics['shadow_brier']:.4f} >= prod {shadow_metrics['prod_brier']:.4f}")
            return False
        
        if shadow_metrics['shadow_clv'] <= shadow_metrics['prod_clv']:
            logger.info(f"Shadow CLV {shadow_metrics['shadow_clv']:.1%} <= prod {shadow_metrics['prod_clv']:.1%}")
            return False
        
        if shadow_metrics['brier_improvement'] < 0.01:  # 1% Brier improvement
            return False
        
        if shadow_metrics['clv_improvement_bps'] < self.config.canary_min_clv_improvement_bps:
            return False
        
        return True
    
    async def _deploy_canary(self, new_version: str, prod_version: str) -> None:
        """Deploy new version as canary with small traffic split."""
        self.registry._traffic_splits[new_version] = self.config.canary_traffic_pct
        self.registry._traffic_splits[prod_version] = 1.0 - self.config.canary_traffic_pct
        
        self.registry._metadata[new_version].status = ModelStatus.CANARY
        self.registry._save_metadata(self.registry._metadata[new_version])
        
        logger.info(f"Deployed {new_version} as canary ({self.config.canary_traffic_pct*100}% traffic)")
    
    async def _evaluate_canary(self, canary_version: str) -> Dict:
        """Evaluate canary model performance."""
        rows = dbmod.execute("""
            SELECT model_prob, implied_prob, edge, result, clv_delta
            FROM picks WHERE model_version = ? AND result IN ('win','loss')
            AND ts > ?
        """, (canary_version, (datetime.utcnow() - timedelta(days=self.config.canary_duration_days)).timestamp())).fetchall()
        
        if len(rows) < self.config.canary_min_samples:
            return {'insufficient_samples': True, 'n': len(rows)}
        
        return self._compute_metrics(rows)
    
    def _should_promote_from_canary(self, prod_meta: ModelMetadata, canary_metrics: Dict) -> bool:
        """Decide if canary should be promoted to production."""
        if canary_metrics.get('insufficient_samples'):
            return False
        
        # Must beat production on edge ROI and CLV
        prod_edge = prod_meta.metrics.get('edge_roi', 0)
        if canary_metrics.get('edge_roi', 0) <= prod_edge + self.config.canary_min_edge_improvement:
            return False
        
        if canary_metrics.get('clv_pct', 0) < 0.52:  # 52% minimum CLV
            return False
        
        if canary_metrics.get('brier', 1) >= self._metadata[prod_meta.version].metrics.get('brier', 1):
            return False
        
        return True
    
    async def run_scheduled(self, interval_hours: int = 24):
        """Run retraining check on schedule."""
        self._running = True
        while self._running:
            try:
                results = await self.check_and_retrain_all()
                for r in results:
                    if r.success and r.promoted:
                        logger.info(f"Auto-promoted {r.model_version} to production")
                    elif r.error:
                        logger.warning(f"Retrain failed for {r.old_version}: {r.error}")
            except Exception as e:
                logger.error(f"Scheduled retrain failed: {e}")
            
            await asyncio.sleep(interval_hours * 3600)
    
    def stop(self):
        self._running = False


# Global retrainer instance
_retrainer: Optional[ModelRetrainer] = None
_retrainer_lock = threading.Lock()


def get_retrainer(config: Optional[RetrainConfig] = None) -> ModelRetrainer:
    global _retrainer
    with _retrainer_lock:
        if _retrainer is None:
            _retrainer = ModelRetrainer(config=config)
        return _retrainer


async def start_retrainer(interval_hours: int = 24):
    """Start the automated retraining loop."""
    retrainer = get_retrainer()
    await retrainer.run_scheduled(interval_hours)


async def check_and_retrain_now() -> List[RetrainResult]:
    """Run one retraining check immediately."""
    retrainer = get_retrainer()
    return await retrainer.check_and_retrain_all()