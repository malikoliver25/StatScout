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
    """Check if public fade condition is met."""
    public_pct = c.get("public_pct")
    if public_pct is None:
        return True
    return public_pct <= threshold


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