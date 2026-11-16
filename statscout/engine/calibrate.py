"""Win-rate calibration: bins settled picks by model_prob and returns the actual
observed win rate in each bin. Future picks get their model_prob adjusted toward
the empirical rate, so '60% win' means ~60% historically, not just the model's
opinion. Bins with too few samples fall back to the raw probability."""
import math

BIN_EDGES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
MIN_SAMPLES = 5  # don't trust a bin until it has at least this many settled picks


def _bin_index(prob: float) -> int:
    prob = max(0.50, min(0.99, prob))
    for i in range(len(BIN_EDGES) - 1):
        if BIN_EDGES[i] <= prob < BIN_EDGES[i + 1]:
            return i
    return len(BIN_EDGES) - 2


def calibrate(db, model_prob: float) -> float:
    """Return the calibrated (empirically observed) win probability for a given
    model_prob. Falls back to raw model_prob when no settled data exists for the
    bin or neighboring bins."""
    rows = db.execute(
        "SELECT model_prob, result FROM picks WHERE result IS NOT NULL"
    ).fetchall()
    if not rows:
        return model_prob

    # accumulate per-bin wins/total
    wins = [0] * (len(BIN_EDGES) - 1)
    total = [0] * (len(BIN_EDGES) - 1)
    for r in rows:
        mp = r["model_prob"]
        res = r["result"]
        if mp is None or res not in ("win", "loss"):
            continue
        bi = _bin_index(mp)
        total[bi] += 1
        if res == "win":
            wins[bi] += 1

    bi = _bin_index(model_prob)
    if total[bi] >= MIN_SAMPLES:
        return wins[bi] / total[bi]

    # no local samples: expand outward to nearest bin with enough data
    best, best_dist = None, 999
    for i in range(len(total)):
        if total[i] >= MIN_SAMPLES:
            dist = abs(BIN_EDGES[i] + (BIN_EDGES[i + 1] - BIN_EDGES[i]) / 2 -
                       (BIN_EDGES[bi] + (BIN_EDGES[bi + 1] - BIN_EDGES[bi]) / 2))
            if dist < best_dist:
                best, best_dist = i, dist
    if best is not None:
        return wins[best] / total[best]
    return model_prob


def calibration_table(db) -> list[dict]:
    """Return per-bin stats for inspection/debugging: bin range, win rate, n."""
    rows = db.execute(
        "SELECT model_prob, result FROM picks WHERE result IS NOT NULL"
    ).fetchall()
    wins = [0] * (len(BIN_EDGES) - 1)
    total = [0] * (len(BIN_EDGES) - 1)
    for r in rows:
        mp = r["model_prob"]
        res = r["result"]
        if mp is None or res not in ("win", "loss"):
            continue
        bi = _bin_index(mp)
        total[bi] += 1
        if res == "win":
            wins[bi] += 1
    out = []
    for i in range(len(BIN_EDGES) - 1):
        lo, hi = BIN_EDGES[i], BIN_EDGES[i + 1]
        rate = (wins[i] / total[i]) if total[i] else None
        out.append({"bin": f"{lo:.0%}-{hi:.0%}", "win_rate": rate, "n": total[i]})
    return out
