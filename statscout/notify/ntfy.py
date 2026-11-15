"""ntfy.sh push: free, unlimited, no card. One HTTPS POST per alert.
Topic is a secret (long random string) — treat as password. Self-hostable later.
"""
import urllib.request

from ..secrets import NTFY_TOPIC

BASE = "https://ntfy.sh"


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


def digest(picks: list[dict]) -> bool:
    if not picks:
        return False
    lines = ["StatScout digest:"]
    for p in picks:
        lines.append(
            f"- {p['side']} {p['price']:+.0f} | {p.get('reason','')} | model {p['model_prob']:.1%} vs implied {p['implied']:.1%} "
            f"| edge {p['edge']:+.1%} | EV/unit {p['ev']:+.3f} | venue {p.get('best_venue')}@{p.get('best_price')}"
        )
    return push("StatScout picks", "\n".join(lines))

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
