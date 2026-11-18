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




_GOALIE_CACHE = {}


def nhl_team_goalies(season_id=20262027):
    """Map team abbreviation -> leading goalie {name, save_pct, gaa, games_started} from the free
    NHL stats REST API (top by gamesStarted per team). Cached 12h. Drives the NHL goalie-matchup
    signal: elite starter vs backup is worth ~25-40 cents of ML."""
    import time as _t, urllib.parse
    cached = _GOALIE_CACHE.get(season_id)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    out = {}
    try:
        url = f"https://api.nhle.com/stats/rest/en/goalie/summary?cayenneExp=seasonId={season_id}&limit=200"
        d = _get(url)
        by_team = {}
        for g in d.get("data", []):
            ab = (g.get("teamAbbrevs") or "").split(",")[0]
            if not ab:
                continue
            by_team.setdefault(ab, []).append(g)
        for ab, goalies in by_team.items():
            top = max(goalies, key=lambda g: g.get("gamesStarted") or 0)
            out[ab] = {
                "name": top.get("goalieFullName", ""),
                "save_pct": top.get("savePct"),
                "gaa": top.get("goalsAgainstAverage"),
                "games_started": top.get("gamesStarted", 0),
            }
    except Exception:
        pass
    _GOALIE_CACHE[season_id] = (_t.time(), out)
    return out


def nhl_starter_today(team_abbrev):
    """Who is starting tonight for this team? From the daily goalie starters endpoint if
    available, else None (caller falls back to season leader by gamesStarted)."""
    try:
        d = _get(f"https://api-web.nhle.com/v1/starting-goalies/{_get_today_ymd()}/nhl")
        for g in d.get("goalies", []) if isinstance(d, dict) else []:
            if g.get("teamAbbrev") == team_abbrev:
                return g.get("firstName", {}).get("default", "") + " " + g.get("lastName", {}).get("default", "")
    except Exception:
        return None
    return None


def _get_today_ymd():
    import datetime
    return datetime.date.today().strftime("%Y-%m-%d")
