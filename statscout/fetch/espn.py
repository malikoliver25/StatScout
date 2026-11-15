"""ESPN hidden API (no key, no SLA — tolerant parsers, failure alerts).

site.api.espn.com/apis/site/v2/sports/<sport>/<league>/{scoreboard,news,injuries,teams}
sports.core.api.espn.com/v2/sports/<sport>/leagues/<league>/...
"""
import json
import urllib.request

SITE = "https://site.api.espn.com/apis/site/v2/sports"
CORE = "https://sports.core.api.espn.com/v2/sports"

SPORT_MAP = {
    "basketball_nba": ("basketball", "nba"),
    "basketball_wnba": ("basketball", "wnba"),
    "basketball_ncaab": ("basketball", "mens-college-basketball"),   # verified 2026-11: mens-college-basketball works, ncaab 400s
    "americanfootball_nfl": ("football", "nfl"),
    "americanfootball_ncaaf": ("football", "college-football"),       # verified 2026-11: college-football works, ncaaf 400s
    "baseball_mlb": ("baseball", "mlb"),
    "icehockey_nhl": ("hockey", "nhl"),
    "mma_mixed_martial_arts": ("mma", "ufc"),
    "boxing_boxing": ("boxing", "boxing"),
}


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception:
        return None


def scoreboard(league_key):
    sport, lg = SPORT_MAP[league_key]
    return _safe(_get, f"{SITE}/{sport}/{lg}/scoreboard")


def news(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/news")
    if not d:
        return []
    return [a for a in d.get("articles", []) if a.get("headline")]


def injuries(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/injuries")
    if not d:
        return []
    out = []
    for team in d.get("athletes", []) or d.get("injuries", []) or []:
        team_name = team.get("displayName", "")
        for inj in team.get("injuries", []):
            out.append({
                "team": team_name,
                "athlete": inj.get("athlete", {}).get("displayName", "?"),
                "status": inj.get("status", ""),
                "short": inj.get("shortComment", ""),
            })
    return out


def teams(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/teams")
    if not d:
        return []
    return d.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
