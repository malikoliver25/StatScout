"""Fit Platt scaling (logistic calibration) per prop market family on graded paper props.
Completely free — uses only the local SQLite ledger. Outputs calibrated model_prob
coefficients to write back into config.yaml or a calibration JSON for the run loop.
"""
import sqlite3, json, math, os
from collections import defaultdict

DB = "statscout.db"
OUT = "statscout/calibration_platt.json"

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def fit_platt(scores, labels):
    """Simple Platt scaling via gradient descent on log-loss. scores = model_prob (0-1),
    labels = 1 win / 0 loss. Returns (a, b) for calibrated = sigmoid(a*logit(p) + b)."""
    # work in logit space
    xs = []
    for p in scores:
        p = min(max(p, 1e-6), 1 - 1e-6)
        xs.append(math.log(p / (1 - p)))
    ys = labels

    a, b = 1.0, 0.0  # init: identity
    lr = 0.1
    for _ in range(5000):
        # gradient
        da = db = 0.0
        for x, y in zip(xs, ys):
            z = a * x + b
            pred = sigmoid(z)
            err = pred - y
            da += err * x
            db += err
        n = len(xs)
        a -= lr * da / n
        b -= lr * db / n
    return a, b

def main():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row

    rows = [dict(r) for r in db.execute("""
        SELECT model_prob, result, market FROM prop_picks
        WHERE paper=1 AND result IS NOT NULL AND model_prob IS NOT NULL
    """)]
    print(f"Graded paper props: {len(rows)}")

    # Group by market family (player_points, player_rebounds, etc.)
    families = defaultdict(list)
    for r in rows:
        families[r["market"]].append(r)

    results = {}
    for mkt, items in families.items():
        n = len(items)
        if n < 10:
            results[mkt] = {"n": n, "note": "too few samples"}
            continue
        scores = [r["model_prob"] for r in items]
        labels = [1 if r["result"] == "win" else 0 for r in items]
        a, b = fit_platt(scores, labels)

        # Evaluate calibration before/after: Brier + calibration error (ECE proxy)
        def brier(scores_, labels_):
            return sum((s - y) ** 2 for s, y in zip(scores_, labels_)) / len(scores_)

        def ece(scores_, labels_, n_bins=10):
            bins = defaultdict(lambda: [0, 0.0, 0.0])  # count, sum_pred, sum_actual
            for s, y in zip(scores_, labels_):
                bidx = min(int(s * n_bins), n_bins - 1)
                c, sp, sa = bins[bidx]
                bins[bidx] = (c + 1, sp + s, sa + y)
            total = len(scores_)
            err = 0.0
            for c, sp, sa in bins.values():
                if c == 0:
                    continue
                pred = sp / c
                act = sa / c
                err += (c / total) * abs(pred - act)
            return err

        before_brier = brier(scores, labels)
        before_ece = ece(scores, labels)

        calibrated = [sigmoid(a * math.log(min(max(s, 1e-6), 1 - 1e-6) / (1 - min(max(s, 1e-6), 1 - 1e-6))) + b) for s in scores]
        after_brier = brier(calibrated, labels)
        after_ece = ece(calibrated, labels)

        # Win rate before/after in calibrated buckets
        bins_out = []
        for lo, hi in [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 1.00)]:
            sel = [(s, y) for s, y in zip(calibrated, labels) if lo <= s < hi]
            if not sel:
                continue
            wr = sum(y for _, y in sel) / len(sel)
            avg_p = sum(s for s, _ in sel) / len(sel)
            bins_out.append({"bin": f"[{lo:.2f},{hi:.2f})", "n": len(sel),
                             "pred": round(avg_p, 3), "actual": round(wr, 3)})

        results[mkt] = {
            "n": n,
            "platt_a": round(a, 4),
            "platt_b": round(b, 4),
            "brier_before": round(before_brier, 4),
            "brier_after": round(after_brier, 4),
            "ece_before": round(before_ece, 4),
            "ece_after": round(after_ece, 4),
            "win_rate": round(sum(labels) / n, 3),
            "bins": bins_out,
        }

    db.close()

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Calibration results (written to {OUT}) ===")
    for mkt, res in results.items():
        if "note" in res:
            print(f"  {mkt}: n={res['n']} {res['note']}")
            continue
        print(f"\n  {mkt} (n={res['n']}, win_rate={res['win_rate']:.1%})")
        print(f"    Platt: a={res['platt_a']}, b={res['platt_b']}")
        print(f"    Brier: {res['brier_before']:.4f} -> {res['brier_after']:.4f}")
        print(f"    ECE:   {res['ece_before']:.4f} -> {res['ece_after']:.4f}")
        for b in res["bins"]:
            print(f"    {b['bin']}: n={b['n']} pred={b['pred']:.1%} actual={b['actual']:.1%}")

if __name__ == "__main__":
    main()
