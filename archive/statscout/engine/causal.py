"""
Causal Analysis & Model Interpretability.
SHAP values, counterfactuals, regime detection, stress testing.
"""

from __future__ import annotations
import asyncio
import logging
import json
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Optional imports with fallbacks
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import shap.plots
    SHAP_PLOTS_AVAILABLE = True
except ImportError:
    SHAP_PLOTS_AVAILABLE = False

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from .. import db as dbmod
from ..engine import calibrate
from ..models.registry import get_model_registry, ModelRegistry, ModelMetadata, ModelStatus

logger = logging.getLogger(__name__)


@dataclass
class CausalConfig:
    """Configuration for causal analysis."""
    # SHAP settings
    shap_background_samples: int = 100      # Background samples for SHAP
    shap_max_evals: int = 500              # Max SHAP evaluations
    shap_sample_size: int = 100            # Samples for SHAP explanation
    
    # Counterfactual settings
    counterfactual_max_iter: int = 1000
    counterfactual_tol: float = 1e-4
    counterfactual_lr: float = 0.01
    
    # Regime detection
    regime_window_days: int = 30
    regime_min_samples: int = 50
    regime_confidence: float = 0.95
    
    # Stress testing
    stress_scenarios: List[str] = field(default_factory=lambda: [
        "all_favorites_win",
        "all_underdogs_win",
        "all_overs_hit",
        "all_unders_hit",
        "key_players_out",
        "extreme_weather",
        "line_moves_against_model",
        "reverse_line_movement",
    ])


@dataclass
class ShapExplanation:
    """SHAP explanation for a single prediction."""
    feature_values: Dict[str, float]
    shap_values: Dict[str, float]
    base_value: float
    prediction: float
    feature_names: List[str]


@dataclass
class CounterfactualResult:
    """Result of counterfactual analysis."""
    original_prediction: float
    counterfactual_prediction: float
    intervention: Dict[str, Any]
    feature_changes: Dict[str, Tuple[float, float]]  # feature -> (old, new)
    plausibility: float  # 0-1, how realistic is the counterfactual
    distance: float  # L2 distance from original


@dataclass
class RegimeInfo:
    """Detected regime information."""
    regime_name: str
    confidence: float
    start_date: datetime
    end_date: Optional[datetime]
    characteristics: Dict[str, Any]
    performance: Dict[str, float]


@dataclass
class StressTestResult:
    """Stress test result."""
    scenario: str
    portfolio_pnl: float
    max_drawdown: float
    worst_case_pnl: float
    var_95: float
    var_99: float
    affected_positions: int
    details: Dict[str, Any]


class SHAPExplainer:
    """SHAP-based model explanation."""
    
    def __init__(self, model, feature_names: List[str], background_data: np.ndarray = None):
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data
        self.explainer = None
        self._initialize()
    
    def _initialize(self):
        """Initialize SHAP explainer."""
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available, using fallback")
            return
        
        try:
            if hasattr(self.model, 'predict_proba'):
                predict_fn = lambda x: self.model.predict_proba(x)[:, 1]
            elif hasattr(self.model, 'predict'):
                predict_fn = self.model.predict
            else:
                return
            
            if self.background_data is not None:
                self.explainer = shap.Explainer(predict_fn, self.background_data)
            else:
                self.explainer = shap.Explainer(predict_fn)
        except Exception as e:
            logger.warning(f"SHAP initialization failed: {e}")
            self.explainer = None
    
    def explain(self, instance: np.ndarray, max_evals: int = 500) -> Optional[ShapExplanation]:
        """Generate SHAP explanation for a single instance."""
        if not SHAP_AVAILABLE or self.explainer is None:
            return self._fallback_explanation(instance)
        
        try:
            shap_values = self.explainer(instance, max_evals=max_evals)
            
            if hasattr(shap_values, 'values'):
                values = shap_values.values[0] if shap_values.values.ndim > 1 else shap_values.values
                base = shap_values.base_values[0] if hasattr(shap_values, 'base_values') else 0
            else:
                values = shap_values[0] if shap_values.ndim > 1 else shap_values
                base = 0.5
            
            feature_values = instance[0] if instance.ndim > 1 else instance
            
            return ShapExplanation(
                feature_values=dict(zip(self.feature_names, feature_values)),
                shap_values=dict(zip(self.feature_names, values)),
                base_value=base,
                prediction=base + sum(values),
                feature_names=self.feature_names,
            )
        except Exception as e:
            logger.warning(f"SHAP explanation failed: {e}")
            return self._fallback_explanation(instance)
    
    def _fallback_explanation(self, instance: np.ndarray) -> ShapExplanation:
        """Fallback when SHAP unavailable."""
        feature_values = instance[0] if instance.ndim > 1 else instance
        return ShapExplanation(
            feature_values=dict(zip(self.feature_names, feature_values)),
            shap_values={name: 0.0 for name in self.feature_names},
            base_value=0.5,
            prediction=0.5,
            feature_names=self.feature_names,
        )
    
    def explain_batch(self, instances: np.ndarray, max_evals: int = 100) -> List[ShapExplanation]:
        """Explain multiple instances."""
        return [self.explain(inst.reshape(1, -1), max_evals) for inst in instances]
    
    def get_feature_importance(self, instances: np.ndarray) -> Dict[str, float]:
        """Get mean absolute SHAP values across instances."""
        explanations = self.explain_batch(instances)
        importance = defaultdict(float)
        for exp in explanations:
            if exp:
                for name, val in exp.shap_values.items():
                    importance[name] += abs(val)
        
        if explanations:
            for k in importance:
                importance[k] /= len(explanations)
        
        return dict(sorted(importance.items(), key=lambda x: -x[1]))


class CounterfactualGenerator:
    """Generates counterfactual explanations."""
    
    def __init__(
        self,
        model,
        feature_names: List[str],
        feature_ranges: Dict[str, Tuple[float, float]] = None,
        config: CausalConfig = None,
    ):
        self.model = model
        self.feature_names = feature_names
        self.feature_ranges = feature_ranges or {}
        self.config = config or CausalConfig()
    
    def generate(
        self,
        instance: np.ndarray,
        target_prediction: float,
        features_to_vary: List[str] = None,
    ) -> Optional[CounterfactualResult]:
        """Generate counterfactual for a target prediction."""
        if not self._is_valid_target(target_prediction):
            return None
        
        original = instance.copy()
        original_pred = self._predict(instance)
        
        # Features to vary
        if features_to_vary is None:
            features_to_vary = self.feature_names
        
        # Gradient-based optimization
        counterfactual = self._optimize_counterfactual(
            instance, target_prediction, features_to_vary
        )
        
        if counterfactual is None:
            return None
        
        # Compute changes
        changes = {}
        for i, name in enumerate(self.feature_names):
            if abs(counterfactual[i] - instance[i]) > 1e-4:
                changes[name] = (float(instance[i]), float(counterfactual[i]))
        
        cf_pred = self._predict(counterfactual)
        
        return CounterfactualResult(
            original_prediction=original_pred,
            counterfactual_prediction=cf_pred,
            intervention={},
            feature_changes=changes,
            plausibility=self._assess_plausibility(counterfactual),
            distance=np.linalg.norm(counterfactual - instance),
        )
    
    def _is_valid_target(self, target: float) -> bool:
        return 0.01 <= target <= 0.99
    
    def _predict(self, instance: np.ndarray) -> float:
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(instance.reshape(1, -1))[0, 1]
        elif hasattr(self.model, 'predict'):
            return float(self.model.predict(instance.reshape(1, -1))[0])
        return 0.5
    
    def _optimize_counterfactual(
        self,
        instance: np.ndarray,
        target: float,
        features_to_vary: List[str],
    ) -> Optional[np.ndarray]:
        """Gradient-based counterfactual optimization."""
        cf = instance.copy().astype(float)
        feature_indices = [self.feature_names.index(f) for f in features_to_vary if f in self.feature_names]
        
        if not feature_indices:
            return None
        
        lr = self.config.counterfactual_lr
        max_iter = self.config.counterfactual_max_iter
        tol = self.config.counterfactual_tol
        
        for iteration in range(max_iter):
            cf_tensor = cf.copy().reshape(1, -1)
            pred = self._predict(cf)
            
            loss = (pred - target) ** 2
            
            if loss < self.config.counterfactual_tol:
                break
            
            # Finite difference gradient
            grad = np.zeros_like(cf)
            eps = 1e-4
            
            for idx in feature_indices:
                cf_plus = cf.copy()
                cf_plus[idx] += eps
                pred_plus = self._predict(cf_plus)
                
                cf_minus = cf.copy()
                cf_minus[idx] -= eps
                pred_minus = self._predict(cf_minus)
                
                grad[idx] = (pred_plus - pred_minus) / (2 * eps)
            
            # Update only varied features
            cf[feature_indices] -= lr * grad[feature_indices]
            
            # Clip to valid ranges
            for idx in feature_indices:
                name = self.feature_names[idx]
                if name in self.feature_ranges:
                    lo, hi = self.feature_ranges[name]
                    cf[idx] = np.clip(cf[idx], lo, hi)
        
        # Verify
        final_pred = self._predict(cf)
        if abs(final_pred - target) < 0.05:
            return cf
        
        return None
    
    def _assess_plausibility(self, counterfactual: np.ndarray) -> float:
        """Assess how realistic the counterfactual is."""
        plausibility = 1.0
        for i, name in enumerate(self.feature_names):
            if name in self.feature_ranges:
                lo, hi = self.feature_ranges[name]
                val = counterfactual[i]
                if val < lo or val > hi:
                    return 0.0
                # Penalize extreme values
                range_size = hi - lo
                if range_size > 0:
                    normalized = (val - lo) / range_size
                    if normalized < 0.05 or normalized > 0.95:
                        plausibility *= 0.9
        return plausibility


class RegimeDetector:
    """Detects market regimes (early season, playoff mode, injury crisis, etc.)."""
    
    def __init__(self, db, config: CausalConfig = None):
        self.db = db
        self.config = config or CausalConfig()
        self._regime_cache: Dict[str, RegimeInfo] = {}
        self._cache_ttl = timedelta(hours=24)
    
    def detect_current_regime(self, sport: str = None) -> Optional[RegimeInfo]:
        """Detect current market regime."""
        cache_key = f"regime_{sport or 'all'}"
        if cache_key in self._regime_cache:
            cached, ts = self._regime_cache[cache_key]
            if datetime.utcnow() - ts < self._cache_ttl:
                return cached
        
        regime = self._detect_regime(sport)
        if regime:
            self._regime_cache[cache_key] = (regime, datetime.utcnow())
        return regime
    
    def _detect_regime(self, sport: str = None) -> Optional[RegimeInfo]:
        """Detect current regime using statistical tests."""
        try:
            # Get recent performance data
            query = """
                SELECT sport, market, result, edge, clv_delta, model_prob, ts
                FROM picks
                WHERE result IN ('win','loss')
                AND ts > ?
            """
            cutoff = (datetime.utcnow() - timedelta(days=self.config.regime_window_days)).timestamp()
            params = [time.time() - 86400 * self.config.regime_window_days]
            
            if sport:
                query += " AND sport = ?"
                params.append(sport)
            
            params.append(time.time() - 86400 * self.config.regime_window_days)
            rows = self.db.execute(query, tuple(params)).fetchall()
            
            if len(rows) < self.config.regime_min_samples:
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(rows)
            df['win'] = (df['result'] == 'win').astype(int)
            df['date'] = pd.to_datetime(df['ts'], unit='s')
            df['week'] = df['date'].dt.isocalendar().week
            
            # Detect regime shifts using structural break tests
            regime = self._detect_structural_breaks(df)
            
            if regime:
                return RegimeInfo(
                    regime_name=regime['name'],
                    confidence=regime['confidence'],
                    start_date=regime['start_date'],
                    end_date=regime.get('end_date'),
                    characteristics=regime['characteristics'],
                    performance=regime['performance'],
                )
            
        except Exception as e:
            logger.warning(f"Regime detection failed: {e}")
        
        return None
    
    def _detect_structural_breaks(self, df: pd.DataFrame) -> Optional[Dict]:
        """Detect structural breaks in performance."""
        if len(df) < self.config.regime_min_samples:
            return None
        
        # Simple approach: compare recent vs historical performance
        recent = df.tail(len(df) // 3)
        historical = df.head(len(df) - len(recent))
        
        recent_wr = recent['win'].mean()
        hist_wr = historical['win'].mean()
        recent_edge = recent['edge'].mean()
        hist_edge = historical['edge'].mean()
        recent_clv = recent['clv_delta'].mean() if 'clv_delta' in recent else 0
        hist_clv = historical['clv_delta'].mean() if 'clv_delta' in historical else 0
        
        # Determine regime
        regime_name = "normal"
        confidence = 0.5
        characteristics = {}
        performance = {}
        
        if recent_wr - hist_wr > 0.05:
            regime_name = "hot_streak"
            confidence = 0.8
        elif hist_wr - recent_wr > 0.05:
            regime_name = "cold_streak"
            confidence = 0.8
        elif recent_clv - hist_clv > 0.02:
            regime_name = "clv_improving"
            confidence = 0.7
        elif hist_clv - recent_clv > 0.02:
            regime_name = "clv_deteriorating"
            confidence = 0.7
        elif recent_edge - hist_edge > 0.02:
            regime_name = "edge_expanding"
            confidence = 0.7
        elif hist_edge - recent_edge > 0.02:
            regime_name = "edge_contracting"
            confidence = 0.7
        
        characteristics = {
            'recent_win_rate': recent_wr,
            'historical_win_rate': hist_wr,
            'recent_avg_edge': recent_edge,
            'historical_avg_edge': hist_edge,
            'recent_clv': recent_clv,
            'historical_clv': hist_clv,
            'sample_size_recent': len(recent),
            'sample_size_historical': len(historical),
        }
        
        performance = {
            'win_rate_diff': recent_wr - hist_wr,
            'edge_diff': recent_edge - hist_edge,
            'clv_diff': recent_clv - hist_clv,
        }
        
        if regime_name != "normal":
            return {
                'name': regime_name,
                'confidence': confidence,
                'start_date': datetime.utcnow() - timedelta(days=self.config.regime_window_days // 3),
                'end_date': None,
                'characteristics': characteristics,
                'performance': performance,
            }
        
        return None
    
    def get_regime_history(self, sport: str = None, days: int = 90) -> List[RegimeInfo]:
        """Get regime history for analysis."""
        # Would query regime history from database
        return []


class StressTester:
    """Stress testing engine for portfolio resilience."""
    
    def __init__(self, db, config: CausalConfig = None):
        self.db = db
        self.config = config or CausalConfig()
    
    def run_stress_test(
        self,
        portfolio: List[Dict],
        scenario: str,
        bankroll: float = 100.0,
    ) -> StressTestResult:
        """Run a specific stress scenario."""
        
        if scenario == "all_favorites_win":
            return self._stress_all_favorites_win(portfolio, bankroll)
        elif scenario == "all_underdogs_win":
            return self._stress_all_underdogs_win(portfolio, bankroll)
        elif scenario == "all_overs_hit":
            return self._stress_all_overs_hit(portfolio, bankroll)
        elif scenario == "all_unders_hit":
            return self._stress_all_unders_hit(portfolio, bankroll)
        elif scenario == "key_players_out":
            return self._stress_key_players_out(portfolio, bankroll)
        elif scenario == "extreme_weather":
            return self._stress_extreme_weather(portfolio, bankroll)
        elif scenario == "line_moves_against_model":
            return self._stress_line_moves_against(portfolio, bankroll)
        elif scenario == "reverse_line_movement":
            return self._stress_reverse_line_movement(portfolio, bankroll)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")
    
    def run_all_scenarios(self, portfolio: List[Dict], bankroll: float = 100.0) -> List[StressTestResult]:
        """Run all configured stress scenarios."""
        results = []
        for scenario in self.config.stress_scenarios:
            try:
                result = self.run_stress_test(portfolio, scenario, bankroll)
                results.append(result)
            except Exception as e:
                logger.error(f"Stress test {scenario} failed: {e}")
        return results
    
    def _stress_all_favorites_win(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """All favorites win scenario."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            if pos.get('side') == 'favorite' or pos.get('side') == 'home':
                # Favorite wins
                pnl += pos.get('units_at_risk', 0)
                affected += 1
            else:
                # Underdog loses
                pnl -= pos.get('units_at_risk', 0)
                affected += 1
        
        return StressTestResult(
            scenario="all_favorites_win",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'all_favorites_win'}
        )
    
    def _stress_all_underdogs_win(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """All underdogs win scenario."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            if pos.get('side') == 'underdog' or pos.get('side') == 'away':
                pnl += pos.get('units_at_risk', 0)
                affected += 1
            else:
                pnl -= pos.get('units_at_risk', 0)
                affected += 1
        
        return StressTestResult(
            scenario="all_underdogs_win",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'all_underdogs_win'}
        )
    
    def _stress_all_overs_hit(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """All overs hit scenario."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            market = pos.get('market', '').lower()
            side = pos.get('side', '').lower()
            
            if 'over' in side:
                pnl += pos.get('units_at_risk', 0)
                affected += 1
            elif 'under' in side:
                pnl -= pos.get('units_at_risk', 0)
                affected += 1
        
        return StressTestResult(
            scenario="all_overs_hit",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'all_overs_hit'}
        )
    
    def _stress_all_unders_hit(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        pnl = 0.0
        affected = 0
        for pos in portfolio:
            market = pos.get('market', '').lower()
            side = pos.get('side', '').lower()
            if 'under' in side:
                pnl += pos.get('units_at_risk', 0)
                affected += 1
            elif 'over' in side:
                pnl -= pos.get('units_at_risk', 0)
                affected += 1
        
        return StressTestResult(
            scenario="all_unders_hit",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'all_unders_hit'}
        )
    
    def _stress_key_players_out(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """Key players injured/suspended."""
        # Simplified: reduce edge on affected player props by 50%
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            if pos.get('market', '').startswith('player_'):
                # Reduce edge by 50%
                original_edge = pos.get('edge', 0)
                stressed_edge = original_edge * 0.5
                pnl += stressed_edge * pos.get('units_at_risk', 0) * 100  # approximate
                affected += 1
            else:
                pnl += pos.get('edge', 0) * pos.get('units_at_risk', 0) * 100
        
        return StressTestResult(
            scenario="key_players_out",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'player_props_edge_halved'}
        )
    
    def _stress_extreme_weather(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """Extreme weather impact (wind 20+ mph)."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            sport = pos.get('sport', '')
            market = pos.get('market', '').lower()
            
            if sport in ('americanfootball_nfl', 'americanfootball_ncaaf') and 'total' in market:
                # High wind -> unders hit
                side = pos.get('side', '').lower()
                if 'over' in side:
                    pnl -= pos.get('units_at_risk', 0)
                elif 'under' in side:
                    pnl += pos.get('units_at_risk', 0)
                affected += 1
            else:
                pnl += pos.get('edge', 0) * pos.get('units_at_risk', 0) * 100
        
        return StressTestResult(
            scenario="extreme_weather",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'wind_20mph_all_games'}
        )
    
    def _stress_line_moves_against(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """Line moves against our position."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            # Assume 2% adverse line move reduces edge by 50%
            original_edge = pos.get('edge', 0)
            stressed_edge = original_edge * 0.5
            pnl += stressed_edge * pos.get('units_at_risk', 0) * 100
            affected += 1
        
        return StressTestResult(
            scenario="line_moves_against_model",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'edge_halved'}
        )
    
    def _stress_reverse_line_movement(self, portfolio: List[Dict], bankroll: float) -> StressTestResult:
        """Reverse line movement (sharp money against us)."""
        pnl = 0.0
        affected = 0
        
        for pos in portfolio:
            # RLM = sharp on other side, reduce our edge by 30%
            original_edge = pos.get('edge', 0)
            stressed_edge = original_edge * 0.7
            pnl += stressed_edge * pos.get('units_at_risk', 0) * 100
            affected += 1
        
        return StressTestResult(
            scenario="reverse_line_movement",
            portfolio_pnl=pnl,
            max_drawdown=abs(min(0, pnl)) / max(abs(self.bankroll), 1),
            worst_case_pnl=pnl,
            var_95=np.percentile([pnl], 5) if pnl else 0,
            var_99=np.percentile([pnl], 1) if pnl else 0,
            affected_positions=affected,
            details={'assumption': 'edge_reduced_30pct'}
        )


class CausalAnalyzer:
    """
    Main causal analysis interface.
    Combines SHAP, counterfactuals, regime detection, stress testing.
    """
    
    def __init__(
        self,
        db,
        model_registry: ModelRegistry = None,
        config: CausalConfig = None,
    ):
        self.db = db
        self.config = config or CausalConfig()
        self.registry = get_model_registry()
        
        # Initialize components
        self.shap_explainer: Optional[SHAPExplainer] = None
        self.counterfactual_gen: Optional[CounterfactualGenerator] = None
        self.regime_detector = RegimeDetector(db)
        self.stress_tester = StressTester(db)
        
        # Feature ranges for counterfactuals
        self.feature_ranges = {
            'matchup': (0.0, 1.0),
            'context': (0.0, 1.0),
            'roster_news': (0.0, 1.0),
            'market_clv': (0.0, 1.0),
            'edge': (-0.2, 0.2),
            'implied_prob': (0.01, 0.99),
            'price': (-500, 500),
            'point': (-50, 50),
        }
    
    def initialize_model(self, model_version: str = "production") -> bool:
        """Initialize explainers for a model version."""
        try:
            registry = get_model_registry()
            meta = registry._metadata.get(model_version)
            if not meta:
                return False
            
            model = registry.load_model(model_version)
            if not model:
                return False
            
            # Feature names from model metadata
            feature_names = meta.features if meta.features else [
                'matchup', 'context', 'roster_news', 'market_clv',
                'edge', 'implied_prob', 'price', 'point'
            ]
            
            # Get background data for SHAP
            background_data = self._get_background_data()
            
            self.shap_explainer = SHAPExplainer(model, feature_names, background_data)
            self.counterfactual_gen = CounterfactualGenerator(model, feature_names, self._get_feature_ranges())
            
            return True
        except Exception as e:
            logger.error(f"Failed to initialize causal analyzer: {e}")
            return False
    
    def _get_background_data(self, n_samples: int = 100) -> np.ndarray:
        """Get background data for SHAP."""
        try:
            rows = self.db.execute("""
                SELECT matchup, context, roster_news, market_clv
                FROM picks
                WHERE result IN ('win','loss')
                ORDER BY ts DESC
                LIMIT ?
            """, (n_samples,)).fetchall()
            
            if rows:
                return np.array([[r['matchup'] or 0.5, r['context'] or 0.5, 
                                 r['roster_news'] or 0.5, r['market_clv'] or 0.5] for r in rows])
        except Exception:
            pass
        
        # Default background
        return np.random.uniform(0, 1, (100, 4))
    
    def _get_feature_ranges(self) -> Dict[str, Tuple[float, float]]:
        return {
            'matchup': (0.0, 1.0),
            'context': (0.0, 1.0),
            'roster_news': (0.0, 1.0),
            'market_clv': (0.0, 1.0),
            'edge': (-0.2, 0.2),
            'implied_prob': (0.01, 0.99),
            'price': (-500, 500),
            'point': (-50, 50),
        }
    
    def explain_prediction(self, features: Dict[str, float]) -> Optional[ShapExplanation]:
        """Generate SHAP explanation for a prediction."""
        if not self.shap_explainer:
            return None
        
        instance = np.array([[features.get(name, 0) for name in self.shap_explainer.feature_names]])
        return self.shap_explainer.explain(instance)
    
    def explain_batch(self, instances: List[Dict[str, float]]) -> List[ShapExplanation]:
        """Explain multiple predictions."""
        if not self.shap_explainer:
            return []
        
        feature_names = self.shap_explainer.feature_names
        instances = np.array([[inst.get(name, 0) for name in feature_names] for inst in instances])
        return self.shap_explainer.explain_batch(instances)
    
    def get_feature_importance(self, instances: List[Dict[str, float]]) -> Dict[str, float]:
        """Get mean absolute SHAP importance across instances."""
        if not self.shap_explainer:
            return {}
        
        feature_names = self.shap_explainer.feature_names
        instances = np.array([[inst.get(name, 0) for name in feature_names] for inst in instances])
        return self.shap_explainer.get_feature_importance(instances)
    
    def generate_counterfactual(
        self,
        features: Dict[str, float],
        target_prediction: float,
        features_to_vary: List[str] = None,
    ) -> Optional[CounterfactualResult]:
        """Generate counterfactual for target prediction."""
        if not self.counterfactual_gen:
            return None
        
        feature_names = self.counterfactual_gen.feature_names
        instance = np.array([[features.get(name, 0) for name in feature_names]])
        
        if features_to_vary is None:
            features_to_vary = [n for n in feature_names if n not in ['implied_prob', 'price']]
        
        return self.counterfactual_gen.generate(instance, target_prediction, features_to_vary)
    
    def detect_regime(self, sport: str = None) -> Optional[RegimeInfo]:
        """Detect current market regime."""
        return self.regime_detector.detect_current_regime(sport)
    
    def get_regime_history(self, sport: str = None, days: int = 90) -> List[RegimeInfo]:
        return self.regime_detector.get_regime_history(sport, days)
    
    def run_stress_test(self, portfolio: List[Dict], scenario: str, bankroll: float = 100.0) -> StressTestResult:
        """Run a single stress test scenario."""
        return self.stress_tester.run_stress_test(portfolio, scenario, bankroll)
    
    def run_all_stress_tests(self, portfolio: List[Dict], bankroll: float = 100.0) -> List[StressTestResult]:
        """Run all configured stress scenarios."""
        return self.stress_tester.run_all_scenarios(portfolio, bankroll)
    
    def get_stress_summary(self, portfolio: List[Dict], bankroll: float = 100.0) -> Dict:
        """Get summary of all stress tests."""
        results = self.run_all_stress_tests(portfolio, bankroll)
        
        summary = {
            'worst_scenario': min(results, key=lambda r: r.portfolio_pnl).scenario,
            'worst_pnl': min(r.portfolio_pnl for r in results),
            'best_scenario': max(results, key=lambda r: r.portfolio_pnl).scenario,
            'best_pnl': max(r.portfolio_pnl for r in results),
            'avg_pnl': np.mean([r.portfolio_pnl for r in results]),
            'max_drawdown': max(r.max_drawdown for r in results),
            'scenarios': {r.scenario: {'pnl': r.portfolio_pnl, 'drawdown': r.max_drawdown} for r in results},
        }
        
        return summary
    
    def get_feature_importance(self, instances: List[Dict[str, float]]) -> Dict[str, float]:
        """Get feature importance from SHAP."""
        return self.get_feature_importance(instances)
    
    def get_regime_info(self, sport: str = None) -> Optional[RegimeInfo]:
        """Get current regime information."""
        return self.detect_regime(sport)
    
    def is_regime_anomaly(self, sport: str = None) -> Tuple[bool, str]:
        """Check if current regime is anomalous."""
        regime = self.detect_regime(sport)
        if not regime:
            return False, "No regime detected"
        
        if regime.confidence > 0.8 and regime.regime_name != "normal":
            return True, f"Strong {regime.regime_name} regime detected (confidence: {regime.confidence:.0%})"
        
        return False, "Normal regime"
    
    def get_counterfactual_scenarios(
        self,
        features: Dict[str, float],
        scenarios: List[float] = None,
    ) -> List[CounterfactualResult]:
        """Generate counterfactuals for multiple target predictions."""
        if scenarios is None:
            scenarios = [0.3, 0.4, 0.6, 0.7]  # Various probability targets
        
        results = []
        for target in scenarios:
            cf = self.generate_counterfactual(
                features, target,
                features_to_vary=[f for f in ['matchup', 'context', 'roster_news', 'market_clv', 'edge']]
            )
            if cf:
                results.append(cf)
        
        return results