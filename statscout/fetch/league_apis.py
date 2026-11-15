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
