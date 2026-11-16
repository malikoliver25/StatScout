"""ntfy.sh push: free, unlimited, no card. One HTTPS POST per alert.
Topic is a secret (long random string) — treat as password. Self-hostable later.
"""
import urllib.request
from ..secrets import NTFY_TOPIC


import os as _os
# Public ntfy instances have per-topic daily quotas (429 when exhausted). NTFY_BASE may be a
# comma-separated list; push() tries each until one returns 200 (auto-failover like the odds fetch).
# Subscribe your phone to the same topic on each instance you list.
BASES = [b.strip() for b in (_os.environ.get("NTFY_BASE") or "").split(",") if b.strip()] or ["https://ntfy.sh", "https://ntfy.adminforge.de"]

# human-readable market labels for digest output
MKT_LABEL = {
    "h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL",
    "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
    "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR", "player_points_assists": "PA",
    "player_receptions": "REC", "player_receiving_yards": "RECV YDS", "player_anytime_td": "ANYTIME TD",
    "player_rush_attempts": "RUSH ATT", "player_threes_made": "3PM", "player_steals": "STL", "player_blocks": "BLK",
}


def push(title: str, message: str, priority: int = 3, tags: str = "chart_with_downwards_trend") -> bool:
    if not NTFY_TOPIC:
        return False
    body = message.encode()
    headers = {"Title": title, "Priority": str(priority), "Tags": tags}
    last_err = None
    for base in BASES:
        req = urllib.request.Request(
            f"{base}/{NTFY_TOPIC}",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                if r.status == 200:
                    return True
        except Exception as e:
            last_err = e
            continue
    return False


def fmt_pick(p: dict) -> str:
    """Minimal readable block: team/player + market(+line), win%, one-sentence why."""
    mkt = MKT_LABEL.get(p.get("market", "h2h"), p.get("market", "h2h"))
    pt = p.get("point")
    line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
    why = p.get("reason") or "model vs market"
    ev = p.get("event_label") or p.get("_teams") or ""
    evtxt = f" [{ev}]" if ev else ""
    mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw, single-sided)"
    out = f"{p['side']} — {mkt}{line}{evtxt} @ {p['price']:+.0f} | model {p['model_prob']:.0%} vs market {mktpct}. {why}."
    if p.get("single_book_fallback"):
        out += " [single-book fallback]"
    if p.get("summary"):
        out += f" {p['summary']}"
    return out


def digest(picks: list[dict]) -> bool:
    if not picks:
        return False
    body = "StatScout picks (ranked by win%):\n\n" + "\n\n".join(fmt_pick(p) for p in picks)
    return push("StatScout picks", body)

def dfs_digest(props: list[dict], event_notes: dict | None = None) -> bool:
    """DFS section: player props ranked by win%, each followed by its event's context note."""
    if not props:
        return False
    lines = ["StatScout Player Props (ranked by win%):"]
    for p in props:
        pt = p.get("point")
        line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
        label = MKT_LABEL.get(p.get("market", ""), "PROP")
        note = (event_notes or {}).get(p.get("event_id", ""), "")
        ev = p.get("event_label") or p.get("opponent") or ""
        evtxt = f" [{ev}]" if ev else ""
        mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw)"
        lines.append(f"{p['side']} {label}{line}{evtxt} @ {p['price']:+.0f} | model {p['model_prob']:.0%} vs market {mktpct}")
        note = p.get("summary") or note
        if note:
            lines.append(f"   {note}")
        lines.append("")  # blank line between props
    return push("StatScout Player Props", "\n".join(lines), priority=3, tags="game_soccer")

