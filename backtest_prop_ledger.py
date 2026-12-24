"""Retrospective backtest: apply current gate logic + Platt calibration to the
graded prop_picks ledger. Measures win rate, CLV, and edge of picks that WOULD
have shipped under current gates vs what actually shipped (all paper=1).

Completely free — reads existing SQLite ledger only.
"""
import sqlite3
import math
import json
import os

DB = "statscout.db"
PLATT_JSON = os.path.join(os.path.dirname(__file__), "statscout/calibration_platt.json")


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def load_platt():
    try:
        with open(PLATT_JSON) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def platt_calibrate(model_prob, market, coeffs):
    p = min(max(float(model_prob), 1e-6), 1 - 1e-6)
    entry = coeffs.get(market)
    if not entry or "platt_a" not in entry or "platt_b" not in entry:
        return p
    a = float(entry["platt_a"])
    b = float(entry["platt_b"])
    return _sigmoid(a * _logit(p) + b)


def breakeven_pct(price):
    if price > 0:
        return 100.0 / (price + 100.0)
    return abs(price) / (abs(price) + 100.0)


def edge_from(model_prob, price):
    return model_prob - breakeven_pct(price)


def main():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    coeffs = load_platt()

    # Config values (must match statscout/config.yaml)
    MIN_EDGE = 0.08          # props edge floor
    MIN_MP = 0.55            # props model_prob floor
    MAX_MP = 0.88            # props model_prob ceiling
    MAX_PROP_PRICE = 180     # max_prop_price
    MIN_PROP_PRICE = -150    # min_prop_price

    rows = [dict(r) for r in db.execute("""
        SELECT id, sport, market, side, price, model_prob, implied_prob, edge,
               result, units
        FROM prop_picks
        WHERE paper=1 AND result IS NOT NULL AND result != 'void'
    """)]
    print(f"Graded paper props: {len(rows)}")
    print()

    # --- Actual shipped (all paper=1, no gate filter) ---
    actual_wins = sum(1 for r in rows if r["result"] == "win")
    actual_losses = sum(1 for r in rows if r["result"] == "loss")
    actual_wr = actual_wins / len(rows)
    actual_brier = sum((r["model_prob"] - (1 if r["result"] == "win" else 0)) ** 2
                       for r in rows) / len(rows)
    print(f"ACTUAL (shipped, no gate filter):")
    print(f"  n={len(rows)} win_rate={actual_wr:.1%} "
          f"({actual_wins}W-{actual_losses}L) brier={actual_brier:.4f}")
    avg_edge = sum(r["edge"] or 0 for r in rows) / len(rows)
    print(f"  avg_edge={avg_edge:+.2%} avg_model_prob={sum(r['model_prob'] for r in rows)/len(rows):.1%}")
    print()

    # --- With current gates + Platt calibration ---
    shipped = []
    gate_counts = {"mp_floor": 0, "mp_ceil": 0, "edge_floor": 0,
                   "price_band": 0, "edge_cap": 0}
    for r in rows:
        mp_raw = r["model_prob"]
        mp = platt_calibrate(mp_raw, r["market"], coeffs)
        price = r["price"]
        edge = edge_from(mp, price)

        # Gate: model_prob floor/ceiling (Platt-adjusted)
        if mp < MIN_MP:
            gate_counts["mp_floor"] += 1
            continue
        if mp > MAX_MP:
            gate_counts["mp_ceil"] += 1
            continue

        # Gate: edge floor
        if edge < MIN_EDGE:
            gate_counts["edge_floor"] += 1
            continue

        # Gate: price band
        if price > MAX_PROP_PRICE:
            gate_counts["price_band"] += 1
            continue
        if price < MIN_PROP_PRICE:
            gate_counts["price_band"] += 1
            continue

        # Gate: cap outlier/bad-data edge (>15%)
        if edge > 0.15:
            gate_counts["edge_cap"] += 1
            continue

        shipped.append(dict(r, model_prob_platt=mp, edge_platt=edge))

    sw = sum(1 for r in shipped if r["result"] == "win")
    sl = sum(1 for r in shipped if r["result"] == "loss")
    swr = sw / len(shipped) if shipped else 0
    sbrier = sum((r["model_prob_platt"] - (1 if r["result"] == "win" else 0)) ** 2
                 for r in shipped) / len(shipped) if shipped else 0
    print(f"WITH CURRENT GATES + PLATT CALIBRATION:")
    print(f"  shipped={len(shipped)} (filtered out {len(rows)-len(shipped)})")
    print(f"  gate_counts={gate_counts}")
    if shipped:
        print(f"  win_rate={swr:.1%} ({sw}W-{sl}L) brier={sbrier:.4f}")
        print(f"  avg_edge={sum(r['edge_platt'] for r in shipped)/len(shipped):+.2%}")
        print(f"  avg_model_prob={sum(r['model_prob_platt'] for r in shipped)/len(shipped):.1%}")
        # units P&L
        units = sum(r["units"] or 0 for r in shipped)
        print(f"  units P&L={units:+.2f}")
    print()

    # --- Win rate by edge bucket (Platt-calibrated) ---
    print("WIN RATE BY EDGE BUCKET (Platt-calibrated):")
    for lo, hi in [(0.05, 0.08), (0.08, 0.12), (0.12, 0.20), (0.20, 1.0)]:
        b = [r for r in shipped if lo <= r["edge_platt"] < hi]
        if not b:
            continue
        wr = sum(1 for r in b if r["result"] == "win") / len(b)
        print(f"  edge [{lo:.2f},{hi:.2f}): n={len(b)} win_rate={wr:.1%}")

    db.close()


if __name__ == "__main__":
    main()
