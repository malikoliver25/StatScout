"""
Shared utilities module.
Consolidates common functions previously scattered in main.py.
"""
import re
import hashlib
from typing import Optional, Dict, Any, List


def redact(s: str) -> str:
    """Redact sensitive information from strings for logging."""
    # Redact API keys (common patterns)
    s = re.sub(r'(api[_-]?key["\']?\s*[:=]\s*["\']?)([a-zA-Z0-9_-]{10,})', r'\1***', s, flags=re.IGNORECASE)
    s = re.sub(r'(token["\']?\s*[:=]\s*["\']?)([a-zA-Z0-9_-]{10,})', r'\1***', s, flags=re.IGNORECASE)
    s = re.sub(r'(password["\']?\s*[:=]\s*["\']?)([^"\'\s]{8,})', r'\1***', s, flags=re.IGNORECASE)
    s = re.sub(r'(secret["\']?\s*[:=]\s*["\']?)([^"\'\s]{8,})', r'\1***', s, flags=re.IGNORECASE)
    # Redact URLs with tokens
    s = re.sub(r'(https?://[^/]+/)[^/\s]*token[^/\s]*', r'\1***', s)
    return s


def public_fade_ok(c: Dict, pb_map: Dict, threshold: float = 0.80) -> bool:
    """True unless public betting % on OUR side of a two-way market >= threshold (line inflated).
    2026-12-09: money% vs ticket% divergence overrides — if sharp money (money%) is >=10pts
    on the OPPONENT's side while tickets lean our way, the line hasn't moved yet but the smart
    money is against us: still fade. If money% is on OUR side, public lopsidedness is confirmed
    and the fade stands."""
    ep = (pb_map or {}).get(c.get("event_id"))
    if not ep:
        return True
    # 2026-12-09: per-market rows — pick the row for this pick's market. Totals store
    # Over in "home" / Under in "away", so map our side to the right key per market.
    _mkt = (c.get("market_key") or c.get("market") or "h2h")
    # 2026-12-09: per-market rows. A flat {home, away, ...} map (manual public_betting.json,
    # no market keys) is the legacy shape — use it directly.
    if isinstance(ep, dict) and any(k in ep for k in ("home", "away")):
        _row = ep  # legacy flat shape
    else:
        _row = ep.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_mkt, _mkt)) if isinstance(ep, dict) else None
    if not _row:
        return True
    side = (c.get("side_team") or c.get("side") or "")
    teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
    if _mkt in ("totals", "team_totals") or (side or "").lower() in ("over", "under"):
        our_key = "home" if (side or "").lower() in ("over", "o") else "away"  # Over stored as home
    elif len(teams) == 2:
        our_key = "away" if side == teams[1] else "home"
    else:
        return True  # can't resolve our side — no fade (pins the short-_teams guard)
    opp_key = "home" if our_key == "away" else "away"
    pct = _row.get(our_key)
    if pct is not None and pct >= threshold:
        # money% heavy on the opponent = pre-steam against us -> fade regardless
        opp_money = _row.get(f"{opp_key}_money")
        our_money = _row.get(f"{our_key}_money")
        if isinstance(opp_money, (int, float)) and isinstance(our_money, (int, float)):
            if float(opp_money) - float(our_money) >= 0.15:  # 2026-12-10: was 0.10 — 15pp divergence is the researched sharp threshold
                return False  # sharp money already on the other side
        return False
    return True


def match_espn_event(ev: Dict, sport: str) -> Optional[str]:
    """Match ESPN event to internal format."""
    # Simplified - would need full implementation
    return None


def normalize_team(name: str) -> str:
    """Normalize team name to abbreviation."""
    # Would need full implementation with team mappings
    return name.split()[-1].upper() if name else ""


def hash_string(s: str, length: int = 8) -> str:
    """Create short hash of string."""
    return hashlib.md5(s.encode()).hexdigest()[:length]


def safe_divide(num: float, den: float, default: float = 0.0) -> float:
    """Safe division with default."""
    return num / den if den != 0 else default


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value to range."""
    return max(min_val, min(max_val, value))
