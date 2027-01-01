"""
Walk-Forward Validation - Ties into existing walk_forward_cert for out-of-sample
certification of models and signals. Runs on paper ledger data.
"""

from __future__ import annotations
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

import numpy as np

from .. import db as dbmod
# Lazy imports to avoid circular dependency
# from ..engine import calibrate
# from ..engine.sharp_book import compute_calibration_metrics
from .ledger import PaperLedger, PaperPick

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    min_train_days: int = 30
    min_test_days: int = 10
    train_test_split: float = 0.8  # 80/20 split
    min_samples_per_family: int = 30
    recalibrate_interval_days: int = 7
    cert_threshold_brier: float = 0.0  # Must beat raw model
    cert_threshold_log_loss: float = 0.0
    max_train_gap_days: int = 3  # Max gap in training data


@dataclass
class FamilyCertification:
    """Certification result for a market family."""
    family: str
    n_train: int
    n_test: int
    brier_wf: float
    brier_raw: float
    log_loss_wf: float
    log_loss_raw: float
    ece_wf: float
    ece_raw: float
    ok: bool
    calibration_params: Dict[str, float] = field(default_factory=dict)
    notes: str = ""


@dataclass
class WalkForwardResult:
    """Complete walk-forward validation result."""
    run_id: str
    start_date: date
    end_date: date
    families: Dict[str, FamilyCertification]
    overall_ok: bool
    total_train: int
    total_test: int
    execution_time_sec: float
    timestamp: float = field(default_factory=time.time)


class WalkForwardValidator:
    """
    Walk-forward validator for model and signal certification.
    Reuses existing walk_forward_cert from calibrate.py and extends for signals.
    """
    
    def __init__(self, db, config: WalkForwardConfig = None):
        self.db = db
        self.config = config or WalkForwardConfig()
        self._cache: Dict[str, Tuple[float, Any]] = {}
    
    def validate_ledger(self, ledger: PaperLedger) -> WalkForwardResult:
        """
        Run walk-forward validation on a paper ledger.
        Returns certification per market family.
        """
        start_time = time.time()
        picks = ledger.get_graded_picks()
        
        if not picks:
            return WalkForwardResult(
                run_id=ledger.run_id,
                start_date=date.today(),
                end_date=date.today(),
                families={},
                overall_ok=False,
                total_train=0,
                total_test=0,
                execution_time_sec=time.time() - start_time
            )
        
        # Sort by graded timestamp (point-in-time)
        picks.sort(key=lambda p: p.graded_ts or 0)
        
        # Get date range
        first_ts = picks[0].graded_ts
        last_ts = picks[-1].graded_ts
        start_date = datetime.fromtimestamp(first_ts).date()
        end_date = datetime.fromtimestamp(last_ts).date()
        
        # Group by market family
        families = defaultdict(list)
        for pick in picks:
            family = self._market_family(pick.market)
            families[family].append(pick)
        
        # Run certification per family
        certifications = {}
        total_train = 0
        total_test = 0
        
        for family, family_picks in families.items():
            if len(family_picks) < self.config.min_samples_per_family:
                logger.warning(f"Family {family}: insufficient samples ({len(family_picks)})")
                continue
            
            cert = self._certify_family(family, family_picks)
            certifications[family] = cert
            total_train += cert.n_train
            total_test += cert.n_test
        
        overall_ok = all(c.ok for c in certifications.values())
        
        return WalkForwardResult(
            run_id=ledger.run_id,
            start_date=start_date,
            end_date=end_date,
            families=certifications,
            overall_ok=overall_ok,
            total_train=total_train,
            total_test=total_test,
            execution_time_sec=time.time() - start_time
        )
    
    def _certify_family(self, family: str, picks: List[PaperPick]) -> FamilyCertification:
        """Certify a single market family using walk-forward."""
        # Sort by graded timestamp
        picks.sort(key=lambda p: p.graded_ts or 0)
        
        # Time-based split
        split_idx = int(len(picks) * self.config.train_test_split)
        train_picks = picks[:split_idx]
        test_picks = picks[split_idx:]
        
        if len(train_picks) < self.config.min_train_days:
            return FamilyCertification(
                family=family,
                n_train=len(train_picks),
                n_test=len(test_picks),
                brier_wf=1.0, brier_raw=1.0,
                log_loss_wf=1.0, log_loss_raw=1.0,
                ece_wf=1.0, ece_raw=1.0,
                ok=False,
                notes="Insufficient training data"
            )
        
        # Train Platt scaler on training set
        train_data = [(p.model_prob, 1 if p.actual_result == "win" else 0) for p in train_picks]
        a, b = self._fit_platt(train_data)
        
        # Evaluate on test set
        test_probs = []
        test_outcomes = []
        for pick in test_picks:
            test_probs.append(pick.model_prob)
            test_outcomes.append(1 if pick.actual_result == "win" else 0)
        
        # Raw metrics
        brier_raw = sum((p - o) ** 2 for p, o in zip(test_probs, test_outcomes)) / len(test_outcomes)
        log_loss_raw = self._log_loss(test_probs, test_outcomes)
        ece_raw = self._ece(test_probs, test_outcomes)
        
        # Walk-forward (calibrated) metrics
        calibrated_probs = [1.0 / (1.0 + math.exp(-max(-30, min(30, a * math.log(p / (1 - p)) + b))))
                           for p in test_probs]
        brier_wf = sum((p - o) ** 2 for p, o in zip(calibrated_probs, test_outcomes)) / len(test_outcomes)
        log_loss_wf = self._log_loss(calibrated_probs, test_outcomes)
        ece_wf = self._ece(calibrated_probs, test_outcomes)
        
        # Certification passes if calibrated beats raw
        ok = (brier_wf <= brier_raw * (1 + self.config.cert_threshold_brier) and
              log_loss_wf <= log_loss_raw * (1 + self.config.cert_threshold_log_loss))
        
        return FamilyCertification(
            family=family,
            n_train=len(train_picks),
            n_test=len(test_picks),
            brier_wf=round(brier_wf, 4),
            brier_raw=round(brier_raw, 4),
            log_loss_wf=round(log_loss_wf, 4),
            log_loss_raw=round(log_loss_raw, 4),
            ece_wf=round(ece_wf, 4),
            ece_raw=round(ece_raw, 4),
            ok=ok,
            calibration_params={"a": a, "b": b},
            notes="Certified" if ok else "Failed certification"
        )
    
    def _fit_platt(self, data: List[Tuple[float, int]]) -> Tuple[float, float]:
        """Fit Platt scaling parameters."""
        if len(data) < 2:
            return 1.0, 0.0
        
        # Convert to logits
        logits = []
        targets = []
        for prob, target in data:
            p = max(1e-4, min(1 - 1e-4, prob))
            logit = math.log(p / (1 - p))
            logits.append(logit)
            targets.append(float(target))
        
        # Gradient descent for Platt scaling
        a, b = 1.0, 0.0
        n = len(data)
        
        for _ in range(1000):
            ga = gb = 0.0
            for logit, target in zip(logits, targets):
                z = a * logit + b
                pred = 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))
                error = pred - target
                ga += error * logit
                gb += error
            
            step = 0.1 / n
            a -= step * ga
            b -= step * gb
            
            if abs(ga) + abs(gb) < 1e-6:
                break
        
        return a, b
    
    def _log_loss(self, probs: List[float], outcomes: List[int]) -> float:
        """Compute log loss."""
        if not probs:
            return 0.0
        total = 0.0
        for p, y in zip(probs, outcomes):
            p = max(1e-4, min(1 - 1e-4, p))
            total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
        return total / len(probs)
    
    def _ece(self, probs: List[float], outcomes: List[int], n_bins: int = 10) -> float:
        """Expected Calibration Error."""
        if not probs:
            return 0.0
        
        bins = defaultdict(lambda: {"count": 0, "conf": 0.0, "acc": 0.0})
        for p, y in zip(probs, outcomes):
            bin_idx = min(int(p * n_bins), n_bins - 1)
            bins[bin_idx]["count"] += 1
            bins[bin_idx]["conf"] += p
            bins[bin_idx]["acc"] += y
        
        ece = 0.0
        total = len(probs)
        for bin_data in bins.values():
            if bin_data["count"] > 0:
                avg_conf = bin_data["conf"] / bin_data["count"]
                avg_acc = bin_data["acc"] / bin_data["count"]
                ece += (bin_data["count"] / total) * abs(avg_conf - avg_acc)
        
        return ece
    
    def _market_family(self, market: str) -> str:
        """Map market to family."""
        if market in ("h2h", "moneyline"):
            return "h2h"
        elif market in ("spreads", "alternate_spreads"):
            return "spreads"
        elif market in ("totals", "alternate_totals", "team_totals"):
            return "totals"
        elif market.startswith("player_") or market.startswith("prop_"):
            return "props"
        elif market in ("parlay", "sgp", "same_game_parlay"):
            return "parlay"
        return market
    
    def validate_signal(self, signal_name: str, ledger: PaperLedger) -> Dict[str, Any]:
        """
        Validate a specific signal's contribution using walk-forward.
        Compares picks with/without signal.
        """
        picks = ledger.get_graded_picks()
        
        # Split by whether signal fired
        with_signal = [p for p in picks if signal_name in p.tags]
        without_signal = [p for p in picks if signal_name not in p.tags]
        
        if len(with_signal) < 20 or len(without_signal) < 20:
            return {"error": "Insufficient data for signal validation"}
        
        def metrics(picks_list):
            if not picks_list:
                return {}
            graded = [p for p in picks_list if p.is_graded()]
            if not graded:
                return {}
            wins = sum(1 for p in graded if p.actual_result == "win")
            losses = sum(1 for p in graded if p.actual_result == "loss")
            total = len(graded)
            units = sum(p.pnl_units() for p in graded)
            return {
                "n": total,
                "win_rate": wins / (wins + losses) if (wins + losses) > 0 else 0,
                "total_units": units,
                "avg_units": units / total if total > 0 else 0
            }
        
        with_m = metrics(with_signal)
        without_m = metrics(without_signal)
        
        return {
            "signal": signal_name,
            "with_signal": with_m,
            "without_signal": without_m,
            "lift": {
                "win_rate": with_m.get("win_rate", 0) - without_m.get("win_rate", 0),
                "avg_units": with_m.get("avg_units", 0) - without_m.get("avg_units", 0)
            }
        }


# Reuse existing walk_forward_cert from calibrate for consistency
def run_walk_forward_cert(db, ledger: str = "paper_ledger", 
                          min_train: int = 30, min_test: int = 10) -> Dict[str, Any]:
    """
    Wrapper around calibrate.walk_forward_cert for paper ledger.
    """
    from ..engine.calibrate import walk_forward_cert
    return walk_forward_cert(db, ledger=ledger, min_train=min_train, min_test=min_test)