"""ntfy.sh push: free, unlimited, no card. One HTTPS POST per alert.
Topic is a secret (long random string) — treat as password. Self-hostable later.
"""
import urllib.request

from ..secrets import NTFY_TOPIC

BASE = "https://ntfy.sh"

# human-readable market labels for digest output
MKT_LABEL = {"h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL", "player_prop": "PROP"}


def push(title: str, message: str, priority: int = 3, tags: str = "chart_with_downwards_trend") -> bool:
    if not NTFY_TOPIC:
        return False
    body = message.encode()
    req = urllib.request.Request(
        f"{BASE}/{NTFY_TOPIC}",
        data=body,
        headers={"Title": title, "Priority": str(priority), "Tags": tags},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def fmt_pick(p: dict) -> str:
    """One readable block per pick: team, bet type + line, odds, win%, edge, where."""
    mkt = MKT_LABEL.get(p.get("market", "h2h"), p.get("market", "h2h"))
    pt = p.get("point")
    line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
    venue = p.get("best_venue") or "?"
    vprice = p.get("best_price")
    return (
        f"{p['side']}\n"
        f"  {mkt}{line} @ {p['price']:+.0f}  (best: {venue} @ {vprice:+.0f})\n"
        f"  win% {p['model_prob']:.0%} | edge {p['edge']:+.1%} | EV {p['ev']:+.2f}/u"
        + (f"\n  why: {p['reason']}" if p.get("reason") else "")
    )


def digest(picks: list[dict]) -> bool:
    if not picks:
        return False
    body = "StatScout picks (ranked by win%):\n\n" + "\n\n".join(fmt_pick(p) for p in picks)
    return push("StatScout picks", body)

def dfs_digest(dfs: dict) -> bool:
    """DFS section of the push. STUB in v1: h2h-only legs, no joint-prob model, no props feed —
    this is a candidate list, NOT a ready-to-bet parlay/SGP."""
    if not dfs or not dfs.get("parlay"):
        return False
    lines = ["StatScout DFS (v1 stub — h2h legs only, not bet-ready):"]
    lines.append("parlay candidates (cross-game): " + " | ".join(
        f"{c['side']} {c['price']:+.0f} edge {c['edge']:+.1%}" for c in dfs["parlay"]))
    for ev_id, g in list(dfs.get("sgp_by_event", {}).items())[:3]:
        lines.append(f"SGP candidate legs {ev_id} (correlation NOT modeled in v1): " + " | ".join(
            f"{c['side']} {c['price']:+.0f}" for c in g["legs"]))
    return push("StatScout DFS (stub)", "\n".join(lines), priority=2, tags="warning")
