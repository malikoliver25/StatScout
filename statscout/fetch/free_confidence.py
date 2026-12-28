"""Free win-probability confidence fetcher using MatchPrior.

MatchPrior offers a free tier: 250 requests/month, no credit card, no signup.
Returns model win probabilities per fixture that can be used as an external
confidence cross-check on fallback-path picks.

Usage: fetch_match_prior(sport, home_team, away_team) -> dict
       confidence_boost(prob, confidence_label) -> float
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from .. import db as _dbmod

MATCHPRIOR_BASE = "https://matchprior.com/v1/predictions"

MATCHPRIOR_SPORT_MAP: Dict[str, str] = {
    "soccer_epl": "football",
    "soccer_spain_la_liga": "football",
    "soccer_germany_bundesliga": "football",
    "soccer_italy_serie_a": "football",
    "soccer_france_ligue_one": "football",
    "soccer_uefa_champs_league": "football",
    "basketball_nba": "basketball",
    "basketball_ncaab": "basketball",
    "americanfootball_nfl": "american_football",
    "americanfootball_ncaaf": "american_football",
    "icehockey_nhl": "ice_hockey",
    "baseball_mlb": "baseball",
}

_cache: Dict[str, tuple] = {}
_CACHE_TTL = 86400  # 24h cache to respect free-tier limits


def _get(url: str, params: Optional[Dict] = None, timeout: int = 25) -> Optional[dict]:
    """GET with basic error handling. Returns None on failure."""
    try:
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _normalize_team_name(name: str) -> str:
    """Normalize team names for matching."""
    if not name:
        return ""
    return name.strip().lower().replace(" fc", "").replace(" cf", "").replace(" sc", "")


def fetch_match_prior(sport: str, home_team: str, away_team: str) -> Optional[dict]:
    """Fetch MatchPrior win probability for a fixture.

    MatchPrior doesn't have a team-lookup API, so we fetch the sport's fixture
    list and match by team names. Free tier: 250 req/month, so we cache 24h.

    Returns dict with home_win/draw/away_win probabilities, confidence label,
    and fair odds — or None on failure.
    """
    sport_slug = MATCHPRIOR_SPORT_MAP.get(sport)
    if not sport_slug:
        return None

    cache_key = f"mp:{sport}:{_normalize_team_name(home_team)}:{_normalize_team_name(away_team)}"

    now = time.time()
    if cache_key in _cache:
        ts, data = _cache[cache_key]
        if now - ts < _CACHE_TTL:
            return data

    data = _get(MATCHPRIOR_BASE, {"sport": sport_slug})
    if not data:
        return None

    fixtures = data.get("data", []) or []
    result = None
    for fx in fixtures:
        fx_home = _normalize_team_name(fx.get("home", ""))
        fx_away = _normalize_team_name(fx.get("away", ""))
        if fx_home == _normalize_team_name(home_team) and fx_away == _normalize_team_name(away_team):
            probs = fx.get("probs", {}) or {}
            confidence = probs.get("confidence", "MEDIUM")
            result = {
                "home_win": probs.get("home_win", 0),
                "draw": probs.get("draw", 0),
                "away_win": probs.get("away_win", 0),
                "confidence": confidence,
                "fair_odds": probs.get("fair_odds", {}),
                "source": "matchprior_free",
            }
            break

    if result:
        _cache[cache_key] = (now, result)

    return result


def confidence_boost(fallback_pick_prob: float, mp_confidence: str) -> float:
    """Adjust confidence based on MatchPrior external label.

    MatchPrior labels: HIGH / LEAN / LOW. We apply a small nudge to the
    fallback pick probability based on external agreement.
    """
    if not mp_confidence:
        return fallback_pick_prob

    conf = str(mp_confidence).upper()
    if conf == "HIGH":
        return min(0.95, fallback_pick_prob + 0.05)
    elif conf == "LEAN":
        return min(0.95, fallback_pick_prob + 0.02)
    elif conf == "LOW":
        return max(0.01, fallback_pick_prob - 0.03)
    return fallback_pick_prob


if __name__ == "__main__":
    print("Testing MatchPrior free confidence fetch...")
    result = fetch_match_prior("soccer_epl", "Brighton", "Tottenham Hotspur")
    print(f"Result: {result}")
