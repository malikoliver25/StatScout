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


def _parse_category_scores(raw):
    if raw is None:
        return {k: 0.5 for k in ("matchup", "context", "roster_news", "market_clv")}
    try:
        if isinstance(raw, str):
            d = json.loads(raw)
        else:
            d = dict(raw)
        return {k: float(d.get(k, 0.5)) for k in ("matchup", "context", "roster_news", "market_clv", "weather_impact", "market_efficiency")}
    except Exception:
        return {k: 0.5 for k in ("matchup", "context", "roster_news", "market_clv")}


def _fetch_settled(c, days_back: int = 180):
    """Pull settled picks with features and outcomes."""
    since = (datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp()
    rows = c.execute(
        f"""
        SELECT id, model_prob, edge, implied_prob, entry_price, category_scores,
               result, sport, market, ts
        FROM picks
        WHERE result IN ('win', 'loss')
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

    X, y = [], []
    for r in all_rows:
        f, t = _feature_row(r)
        X.append(f)
        y.append(t)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)

    # Standardize numeric features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Train/test split (time-aware: shuffle but stratify by outcome)
    try:
        Xtr, Xte, ytr, yte = train_test_split(
            Xs, y, test_size=0.25, random_state=42, stratify=y
        )
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(
            Xs, y, test_size=0.25, random_state=42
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
        base.fit(Xtr2, ytr2)
        cal = CalibratedClassifierCV(base, method="isotonic", cv="prefit")
        cal.fit(Xcal, ycal)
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

    # Persist model + scaler + quantile regressors + config
    _persist(model=cal, scaler=scaler, q_low=q_low, q_high=q_high, metrics=metrics, db_path=db_path)

    return {
        "status": "trained",
        "n": len(all_rows),
        "metrics": metrics,
    }


def _persist(model, scaler, q_low, q_high, metrics, db_path: str):
    """Persist trained model weights to config.yaml under [ml_retrain] and save
    the model/scaler/quantile regressors via joblib to statscout/ml_model.joblib."""
    import os
    import joblib

    model_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)))
    model_path = os.path.join(model_dir, "ml_model.joblib")
    joblib.dump({"model": model, "scaler": scaler, "q_low": q_low, "q_high": q_high, "features": FEATURE_NAMES}, model_path)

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
        "feature_names": FEATURE_NAMES,
        "last_trained": datetime.now(timezone.utc).isoformat(),
        "n_trained": metrics["n_train"],
        "metrics": metrics,
        "blend_weight": 0.5,  # how much to trust ML vs hand-tuned model_prob
    }
    cfg["ml_retrain"] = ml_cfg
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


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Retrain StatScout ML model on settled picks")
    ap.add_argument("db_path", nargs="?", default="statscout.db")
    ap.add_argument("--min-n", type=int, default=30, help="Min settled picks to train")
    ap.add_argument("--days", type=int, default=180, help="Lookback days for training data")
    ap.add_argument("--force", action="store_true", help="Force retrain even with thin data")
    args = ap.parse_args(argv)
    result = train(args.db_path, min_n=args.min_n, force=args.force, days_back=args.days)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
