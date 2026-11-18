"""League-specific free APIs: MLB statsapi, NHL api-web, balldontlie (NBA stats only, 5 req/min)."""
import json
import urllib.request


def _get(url, headers=None, timeout=20):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def mlb_schedule(date):
    return _get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={date}")


def mlb_boxscore(game_pk):
    return _get(f"https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore")


def nhl_scoreboard(date):
    return _get(f"https://api-web.nhle.com/v1/score/{date}")


def nhl_schedule(date):
    return _get(f"https://api-web.nhle.com/v1/schedule/{date}")


def nhl_pbp(game_id):
    return _get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play")


def balldontlie_players():
    from ..secrets import BALLDONTLIE_API_KEY
    if not BALLDONTLIE_API_KEY:
        return None
    return _get("https://api.balldontlie.io/v1/players", headers={"Authorization": BALLDONTLIE_API_KEY})


_UMPIRE_CACHE = {}


def mlb_umpire_impact(date):
    """Map gamePk -> umpire run impact for a date, from umpscorecards (free, no key).
    Positive impact = umpire hurts the home team (favors away/unders slightly).
    Cached 24h. Returns {} on failure."""
    import time as _t
    cached = _UMPIRE_CACHE.get(date)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    out = {}
    try:
        d = _get(f"https://www.umpscorecards.com/api/games?season=2026")
        for g in d.get("rows", []):
            if str(g.get("date", ""))[:10] == date and g.get("umpire") and g.get("game_pk"):
                out[str(g["game_pk"])] = {
                    "umpire": g["umpire"],
                    "run_impact": g.get("total_run_impact") or g.get("total_run_impact_mean") or 0.0,
                    "accuracy": g.get("overall_accuracy"),
                    "home_team": g.get("home_team", ""),
                    "away_team": g.get("away_team", ""),
                }
    except Exception:
        pass
    _UMPIRE_CACHE[date] = (_t.time(), out)
    return out


def mlb_umpire_season_tendencies():
    """Umpire name -> avg run impact, from umpscorecards /api/umpires (free)."""
    import time as _t
    cached = _UMPIRE_CACHE.get("_season")
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    out = {}
    try:
        d = _get("https://www.umpscorecards.com/api/umpires")
        for r in d.get("rows", []):
            name = r.get("umpire")
            if name:
                out[name] = {
                    "n": r.get("n", 0),
                    "run_impact": r.get("total_run_impact_mean", 0.0),
                    "accuracy": (r.get("called_correct_sum", 0) / r.get("called_pitches_sum", 1)) if r.get("called_pitches_sum") else None,
                }
    except Exception:
        pass
    _UMPIRE_CACHE["_season"] = (_t.time(), out)
    return out
