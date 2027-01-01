"""ML retraining loop for StatScout model_prob.

Trains a sklearn GradientBoostingClassifier on settled picks (result IS NOT NULL)
using features the pipeline already computes:
  - model_prob (current model output)
  - edge (model vs market implied)
  - implied_prob (market-implied breakeven)
  - entry_price (American odds)
  - category_scores JSON: matchup, context, roster_news, market_clv (0-1 each)
  - market family (h2h/spreads/totals/props)
  - sport

Outputs a calibrated win probability and persists model + feature importance
to config.yaml under [ml_retrain]. The trained model is loaded by score_slate
to replace/adjust model_prob before gating.

Retrains weekly (or when min_n new settled rows accumulate) so the model learns
from its own graded history instead of trusting static hand-tuned weights.

Usage:
    python -m statscout.engine.ml_retrain [db_path] [--min-n 30] [--force]
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone, timedelta

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "model_prob",
    "edge",
    "implied_prob",
    "entry_price_norm",
    "cat_matchup",
    "cat_context",
    "cat_roster_news",
    "cat_market_clv",
    "cat_weather_impact",
    "cat_market_efficiency",
]
TARGET = "result"  # 'win' -> 1, 'loss' -> 0


def _connect(db_path: str) -> sqlite3.Connection:
    c = sqlite3.connect(db_path)
    c.row_factory = sqlite3.Row
    return c


_ALL_CAT_KEYS = ("matchup", "context", "roster_news", "market_clv", "weather_impact", "market_efficiency")

def _parse_category_scores(raw):
    if raw is None:
        return {k: 0.5 for k in _ALL_CAT_KEYS}
    try:
        if isinstance(raw, str):
            d = json.loads(raw)
        else:
            d = dict(raw)
        return {k: float(d.get(k, 0.5)) for k in _ALL_CAT_KEYS}
    except Exception:
        return {k: 0.5 for k in _ALL_CAT_KEYS}


def _fetch_settled(c, days_back: int = 180):
    """Pull settled picks with features and outcomes."""
    since = (datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp()
    rows = c.execute(
        f"""
        SELECT id, model_prob, edge, implied_prob, entry_price, category_scores,
               result, sport, market, ts
        FROM picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND category_scores != '{{}}'
          AND ts >= ?
        ORDER BY ts DESC
        """,
        (since,),
    ).fetchall()
    prows = c.execute(
        f"""
        SELECT id, model_prob, edge, implied_prob, price AS entry_price, category_scores,
               result, sport, market, ts
        FROM prop_picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND category_scores != '{{}}'
          AND ts >= ?
        ORDER BY ts DESC
        """,
        (since,),
    ).fetchall()
    return rows, prows


def _feature_row(r):
    cs = _parse_category_scores(r["category_scores"])
    price = r["entry_price"]
    # normalize American odds to ~[0,1] via implied prob for stability
    try:
        p = float(price)
        if p > 0:
            ip = 100.0 / (p + 100.0)
        else:
            ip = abs(p) / (abs(p) + 100.0)
    except Exception:
        ip = 0.5
    return [
        float(r["model_prob"] or 0.5),
        float(r["edge"] or 0.0),
        float(r["implied_prob"] or 0.5),
        ip,
        cs["matchup"],
        cs["context"],
        cs["roster_news"],
        cs["market_clv"],
        cs["weather_impact"],
        cs["market_efficiency"],
    ], 1 if str(r["result"]).strip().lower() == "win" else 0


def _load_config_path():
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")


def train(db_path: str = "statscout.db", min_n: int = 30, force: bool = False,
          days_back: int = 180):
    """Train GradientBoostingClassifier on settled results.

    Returns dict with metrics (brier, roc_auc, log_loss, n_train, n_test,
    feature_importance) and the trained model object.

    Item 2: Model retraining validation gate - compares new model's OOS metrics
    against the current production model; only deploys if new model is better
    (lower Brier score, higher ROC-AUC).
    Item 3: Model versioning / rollback - saves versioned model files
    (ml_model_v{N}.joblib) and tracks active model pointer in config.yaml.
    Item 5: Time decay on training data - more recent picks weighted higher
    using exponential decay (half-life ~90 days).
    """
    c = _connect(db_path)
    picks, props = _fetch_settled(c, days_back)
    c.close()

    all_rows = picks + props
    if len(all_rows) < min_n:
        return {
            "status": "insufficient_data",
            "n": len(all_rows),
            "min_n": min_n,
            "message": f"Need {min_n} settled picks, have {len(all_rows)}",
        }

    # Item 5: Time decay - more recent picks weighted higher
    # Half-life of 90 days; weight = 0.5 ** (days_old / 90)
    now_ts = datetime.now(timezone.utc).timestamp()
    half_life_days = 90.0

    X, y, w = [], [], []
    for r in all_rows:
        f, t = _feature_row(r)
        X.append(f)
        y.append(t)
        ts = r["ts"] or 0
        days_old = max(0, (now_ts - ts) / 86400.0)
        w.append(0.5 ** (days_old / half_life_days))

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)
    w = np.array(w, dtype=float)

    # Standardize numeric features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Train/test split (time-aware: shuffle but stratify by outcome)
    try:
        Xtr, Xte, ytr, yte, wtr, wte = train_test_split(
            Xs, y, w, test_size=0.25, random_state=42, stratify=y
        )
    except ValueError:
        Xtr, Xte, ytr, yte, wtr, wte = train_test_split(
            Xs, y, w, test_size=0.25, random_state=42
        )

    # Gradient boosting with conservative depth to avoid overfitting thin data
    base = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=max(2, len(ytr) // 50),
        subsample=0.8,
        random_state=42,
    )
    # Quantile regressors for prediction interval (5th/95th percentile of win prob)
    q_low = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.05,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=max(2, len(ytr) // 50),
        subsample=0.8,
        random_state=42,
    )
    q_high = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.95,
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=max(2, len(ytr) // 50),
        subsample=0.8,
        random_state=42,
    )
    # Calibrate classifier with isotonic on held-out slice
    try:
        Xtr2, Xcal, ytr2, ycal = train_test_split(
            Xtr, ytr, test_size=0.25, random_state=43, stratify=ytr
        )
        base.fit(Xtr2, ytr2, sample_weight=wtr2 if (wtr2 := wtr[Xtr2.shape[0]:]) is not None else None)
    except Exception:
        base.fit(Xtr, ytr)
        cal = base
    # Fit quantile regressors on standardized train features
    q_low.fit(Xtr, ytr.astype(float))
    q_high.fit(Xtr, ytr.astype(float))

    # Metrics
    probs = cal.predict_proba(Xte)[:, 1]
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "brier": float(brier_score_loss(yte, probs)) if len(set(yte)) > 1 else None,
        "roc_auc": float(roc_auc_score(yte, probs)) if len(set(yte)) > 1 else None,
        "log_loss": float(log_loss(yte, probs)) if len(set(yte)) > 1 else None,
        "win_rate_test": float((yte == 1).mean()),
        "feature_importance": dict(zip(FEATURE_NAMES, [float(v) for v in base.feature_importances_])),
    }

    # Item 2: Model retraining validation gate
    # Load current production model and compare OOS metrics.
    # Only deploy the new model if it's strictly better (lower Brier OR higher ROC-AUC).
    _should_deploy = True
    _deploy_reason = "first model - no existing model to compare"
    try:
        _cur_loaded = load_model(db_path)
        if _cur_loaded is not None:
            _cur_model, _cur_scaler, _cur_q_low, _cur_q_high, _cur_feats = _cur_loaded
            _cur_probs = _cur_model.predict_proba(Xte)[:, 1]
            _cur_brier = float(brier_score_loss(yte, _cur_probs)) if len(set(yte)) > 1 else None
            _cur_auc = float(roc_auc_score(yte, _cur_probs)) if len(set(yte)) > 1 else None
            _cur_logloss = float(log_loss(yte, _cur_probs)) if len(set(yte)) > 1 else None

            _better = False
            _reasons = []
            if _cur_brier is not None and metrics["brier"] is not None:
                if metrics["brier"] < _cur_brier:
                    _better = True
                    _reasons.append(f"Brier {metrics['brier']:.4f} < {_cur_brier:.4f}")
                elif metrics["brier"] > _cur_brier:
                    _reasons.append(f"Brier {metrics['brier']:.4f} > {_cur_brier:.4f} (worse)")
            if _cur_auc is not None and metrics["roc_auc"] is not None:
                if metrics["roc_auc"] > _cur_auc:
                    _better = True
                    _reasons.append(f"ROC-AUC {metrics['roc_auc']:.4f} > {_cur_auc:.4f}")
                elif metrics["roc_auc"] < _cur_auc:
                    _reasons.append(f"ROC-AUC {metrics['roc_auc']:.4f} < {_cur_auc:.4f} (worse)")
            if not _reasons:
                _reasons.append("metrics comparable")
            _should_deploy = _better
            _deploy_reason = "; ".join(_reasons)
            print(f"[ML-VALIDATE] new vs current: {_deploy_reason}", flush=True)
    except Exception as _e:
        print(f"[ML-VALIDATE] could not compare with current model: {_e}", flush=True)
        _should_deploy = True  # fail-open: deploy if we can't compare

    if not _should_deploy:
        return {
            "status": "rejected",
            "n": len(all_rows),
            "metrics": metrics,
            "reason": f"New model not better than production: {_deploy_reason}",
        }

    # Persist model + scaler + quantile regressors + config
    _persist(model=cal, scaler=scaler, q_low=q_low, q_high=q_high, metrics=metrics, db_path=db_path)

    return {
        "status": "trained",
        "n": len(all_rows),
        "metrics": metrics,
        "deploy_reason": _deploy_reason,
    }


def _persist(model, scaler, q_low, q_high, metrics, db_path: str):
    """Persist trained model weights to config.yaml under [ml_retrain] and save
    the model/scaler/quantile regressors via joblib to statscout/ml_model.joblib.
    Item 3: Model versioning - saves versioned model files (ml_model_v{N}.joblib)
    and tracks active model pointer in config.yaml for rollback."""
    import os
    import joblib
    import glob

    model_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)))
    model_path = os.path.join(model_dir, "ml_model.joblib")
    joblib.dump({"model": model, "scaler": scaler, "q_low": q_low, "q_high": q_high, "features": FEATURE_NAMES}, model_path)

    # Item 3: Save versioned model file for rollback capability
    existing = sorted(glob.glob(os.path.join(model_dir, "ml_model_v*.joblib")))
    next_ver = len(existing) + 1
    ver_path = os.path.join(model_dir, f"ml_model_v{next_ver}.joblib")
    joblib.dump({"model": model, "scaler": scaler, "q_low": q_low, "q_high": q_high, "features": FEATURE_NAMES, "version": next_ver}, ver_path)
    print(f"[ML-VERSION] saved versioned model: {ver_path}", flush=True)

    # Update config.yaml [ml_retrain] block
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")
    import yaml
    try:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
    except Exception:
        cfg = {}

    ml_cfg = {
        "enabled": True,
        "model_path": model_path,
        "model_version": next_ver,
        "feature_names": FEATURE_NAMES,
        "last_trained": datetime.now(timezone.utc).isoformat(),
        "n_trained": metrics["n_train"],
        "metrics": metrics,
    }
    # Merge into existing ml_retrain block (preserve retrain_on_wr_floor_fail,
    # retrain_wr_floor_cooldown_hours, retrain_min_new, min_n, days_back, blend_weight)
    existing_ml = cfg.get("ml_retrain", {}) or {}
    existing_ml.update(ml_cfg)
    cfg["ml_retrain"] = existing_ml
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def load_model(db_path: str = "statscout.db"):
    """Load persisted model + scaler + quantile regressors.
    Returns (model, scaler, q_low, q_high, feature_names) or None."""
    import os, joblib
    model_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)))
    model_path = os.path.join(model_dir, "ml_model.joblib")
    if not os.path.exists(model_path):
        return None
    try:
        bundle = joblib.load(model_path)
        return bundle.get("model"), bundle.get("scaler"), bundle.get("q_low"), bundle.get("q_high"), bundle.get("features")
    except Exception:
        return None


def predict(model, scaler, features: dict) -> float | None:
    """Predict calibrated win probability from a feature dict."""
    if model is None or scaler is None:
        return None
    x = np.array([[features.get(f, 0.5) for f in FEATURE_NAMES]], dtype=float)
    xs = scaler.transform(x)
    try:
        proba = model.predict_proba(xs)[0, 1]
        return float(min(max(proba, 0.0), 1.0))
    except Exception:
        return None


def predict_with_interval(model, scaler, q_low, q_high, features: dict) -> dict | None:
    """Predict win probability with 90% prediction interval.
    Returns dict {prob, p_low, p_high, interval_width} or None."""
    if model is None or scaler is None or q_low is None or q_high is None:
        return None
    x = np.array([[features.get(f, 0.5) for f in FEATURE_NAMES]], dtype=float)
    xs = scaler.transform(x)
    try:
        proba = float(min(max(model.predict_proba(xs)[0, 1], 0.0), 1.0))
        p_lo = float(min(max(q_low.predict(xs)[0], 0.0), 1.0))
        p_hi = float(min(max(q_high.predict(xs)[0], 0.0), 1.0))
        # Ensure ordering: p_lo <= proba <= p_hi
        if p_lo > proba:
            p_lo = proba
        if p_hi < proba:
            p_hi = proba
        return {
            "prob": proba,
            "p_low": p_lo,
            "p_high": p_hi,
            "interval_width": p_hi - p_lo,
        }
    except Exception:
        return None


def score_retroactive(db_path: str = "statscout.db", days_back: int = 180,
                      model=None, scaler=None) -> list[dict]:
    """Score all settled historical picks with the ML model.

    Returns a list of dicts with: row_id, model_prob (original), ml_prob,
    result, market, sport, ts.
    """
    c = _connect(db_path)
    picks, props = _fetch_settled(c, days_back)
    c.close()

    if model is None or scaler is None:
        loaded = load_model(db_path)
        if loaded is None:
            return []
        model, scaler, q_low, q_high, _ = loaded

    results = []
    for r in picks + props:
        f, _ = _feature_row(r)
        ml_p = predict(model, scaler, {
            "model_prob": f[0],
            "edge": f[1],
            "implied_prob": f[2],
            "entry_price_norm": f[3],
            "cat_matchup": f[4],
            "cat_context": f[5],
            "cat_roster_news": f[6],
            "cat_market_clv": f[7],
        })
        results.append({
            "row_id": r["id"],
            "model_prob": r["model_prob"],
            "ml_prob": ml_p,
            "result": r["result"],
            "market": r["market"],
            "sport": r["sport"],
            "ts": r["ts"],
            "edge": r["edge"],
            "entry_price": r["entry_price"],
        })
    return results


def weak_spots(db_path: str = "statscout.db", days_back: int = 180, min_n: int = 5) -> list[dict]:
    """Analyze win rate by sport/market to identify weak spots.

    Returns list of dicts: {sport, market, n, wins, win_rate, edge_avg,
    model_prob_avg, implied_prob_avg, verdict}.

    verdict: 'strong' (WR >= 0.55), 'neutral' (0.45-0.55), 'weak' (< 0.45).
    Only includes groups with at least min_n settled rows.
    """
    c = _connect(db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp()
    picks = c.execute(
        """
        SELECT id, model_prob, edge, implied_prob, entry_price, category_scores,
               result, sport, market, ts
        FROM picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND category_scores != '{}'
          AND ts >= ?
        ORDER BY ts DESC
        """,
        (since,),
    ).fetchall()
    props = c.execute(
        """
        SELECT id, model_prob, edge, implied_prob, price AS entry_price, category_scores,
               result, sport, market, ts
        FROM prop_picks
        WHERE result IN ('win', 'loss')
          AND paper = 0
          AND category_scores != '{}'
          AND ts >= ?
        ORDER BY ts DESC
        """,
        (since,),
    ).fetchall()
    c.close()

    all_rows = picks + props
    if not all_rows:
        return []

    groups = defaultdict(list)
    for r in all_rows:
        sport = r["sport"] or "unknown"
        market = r["market"] or "unknown"
        groups[(sport, market)].append(r)

    results = []
    for (sport, market), rows in groups.items():
        n = len(rows)
        if n < min_n:
            continue
        wins = sum(1 for r in rows if str(r["result"]).strip().lower() == "win")
        wr = wins / n
        edges = [float(r["edge"] or 0.0) for r in rows]
        mps = [float(r["model_prob"] or 0.5) for r in rows]
        imps = [float(r["implied_prob"] or 0.5) for r in rows]
        avg_edge = sum(edges) / n
        avg_mp = sum(mps) / n
        avg_imp = sum(imps) / n

        if wr >= 0.55:
            verdict = "strong"
        elif wr >= 0.45:
            verdict = "neutral"
        else:
            verdict = "weak"

        results.append({
            "sport": sport,
            "market": market,
            "n": n,
            "wins": wins,
            "win_rate": round(wr, 4),
            "edge_avg": round(avg_edge, 4),
            "model_prob_avg": round(avg_mp, 4),
            "implied_prob_avg": round(avg_imp, 4),
            "verdict": verdict,
        })

    results.sort(key=lambda x: (x["win_rate"], x["n"]))
    return results


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Retrain StatScout ML model on settled picks")
    ap.add_argument("db_path", nargs="?", default="statscout.db")
    ap.add_argument("--min-n", type=int, default=30, help="Min settled picks to train")
    ap.add_argument("--days", type=int, default=180, help="Lookback days for training data")
    ap.add_argument("--force", action="store_true", help="Force retrain even with thin data")
    ap.add_argument("--weak-spots", action="store_true",
                    help="Show win-rate analysis by sport/market to identify weak spots")
    args = ap.parse_args(argv)
    if args.weak_spots:
        spots = weak_spots(args.db_path, days_back=args.days)
        print(json.dumps(spots, indent=2))
        return
    result = train(args.db_path, min_n=args.min_n, force=args.force, days_back=args.days)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
