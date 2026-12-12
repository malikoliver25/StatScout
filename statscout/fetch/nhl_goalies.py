"""DailyFaceoff NHL starting goalies (free, no key, server-rendered HTML): confirmed/backup status per game.
One GET per run, 1h cached. Parsed with stdlib html.parser — no new dependency.

Verified structure (2026-12-12): each game block contains two teams with goalie cards.
Confirmed goalies have "Confirmed" badge + timestamp; unconfirmed show "Unconfirmed".
Returns {team_abbr: {goalie_name, goalie_confirmed, backup_spot, gsax}} keyed by ESPN team abbreviation."""
import re
import urllib.request
from html.parser import HTMLParser
from datetime import datetime, timezone


URL = "https://www.dailyfaceoff.com/starting-goalies/"
_HDRS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


class _GoalieParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.games = []
        self.current_game = None
        self.current_team = None
        self.in_goalie_name = False
        self.in_status = False
        self.in_team_name = False
        self.buf = ""
        self.depth = 0
        self.goalie_count = 0  # track which goalie we're on (0=home, 1=away)
        self.status_count = 0  # track which status we're on (0=home, 1=away)

    def handle_starttag(self, tag, attrs):
        self.depth += 1
        cls = dict(attrs).get("class", "")

        # Game container
        if "starting-goalies__game" in cls:
            self.current_game = {"home": {}, "away": {}, "teams": []}
            self.games.append(self.current_game)
            self.goalie_count = 0
            self.status_count = 0

        # Team name
        if "starting-goalies__team-name" in cls:
            self.in_team_name = True
            self.buf = ""

        # Goalie name link
        if tag == "a" and "starting-goalies__goalie-name" in cls:
            self.in_goalie_name = True
            self.buf = ""

        # Status badge (Confirmed/Unconfirmed)
        if "starting-goalies__status" in cls:
            self.in_status = True
            self.buf = ""

    def handle_data(self, d):
        if self.in_team_name or self.in_goalie_name or self.in_status:
            self.buf += d

    def handle_endtag(self, tag):
        self.depth = max(0, self.depth - 1)

        if self.in_team_name and tag in ("div", "span", "a"):
            team_name = self.buf.strip()
            if team_name:
                if self.current_game:
                    self.current_game["teams"].append(team_name)
                    self.current_team = team_name
            self.in_team_name = False
            self.buf = ""

        if self.in_goalie_name and tag == "a":
            goalie_name = self.buf.strip()
            if goalie_name and self.current_game:
                if self.goalie_count == 0:
                    self.current_game["home"] = {"name": goalie_name}
                elif self.goalie_count == 1:
                    self.current_game["away"] = {"name": goalie_name}
                self.goalie_count += 1
            self.in_goalie_name = False
            self.buf = ""

        if self.in_status and tag in ("div", "span"):
            status = self.buf.strip().lower()
            confirmed = status == "confirmed"  # exact match, not substring
            if self.current_game:
                if self.status_count == 0 and "home" in self.current_game:
                    self.current_game["home"]["confirmed"] = confirmed
                    if not confirmed:
                        self.current_game["home"]["backup"] = True
                elif self.status_count == 1 and "away" in self.current_game:
                    self.current_game["away"]["confirmed"] = confirmed
                    if not confirmed:
                        self.current_game["away"]["backup"] = True
                self.status_count += 1
            self.in_status = False
            self.buf = ""


def _fetch_nhl_goalies():
    """Fetch and parse DailyFaceoff starting goalies page."""
    req = urllib.request.Request(URL, headers=_HDRS)
    with urllib.request.urlopen(req, timeout=15) as r:
        html = r.read().decode("utf-8", errors="replace")

    parser = _GoalieParser()
    parser.feed(html)
    return parser.games


def _normalize_team(name: str) -> str:
    """Normalize team name to ESPN abbreviation format."""
    name = name.strip().lower()
    mappings = {
        "new jersey devils": "njd",
        "boston bruins": "bos",
        "montreal canadiens": "mtl",
        "columbus blue jackets": "cbj",
        "pittsburgh penguins": "pit",
        "tampa bay lightning": "tbl",
        "winnipeg jets": "wpg",
        "minnesota wild": "min",
        "new york rangers": "nyr",
        "new york islanders": "nyi",
        "philadelphia flyers": "phi",
        "washington capitals": "wsh",
        "carolina hurricanes": "car",
        "florida panthers": "fla",
        "toronto maple leafs": "tor",
        "ottawa senators": "ott",
        "detroit red wings": "det",
        "buffalo sabres": "buf",
        "st. louis blues": "stl",
        "chicago blackhawks": "chi",
        "nashville predators": "nsh",
        "dallas stars": "dal",
        "colorado avalanche": "col",
        "edmonton oilers": "edm",
        "calgary flames": "cgy",
        "vancouver canucks": "van",
        "vegas golden knights": "vgk",
        "seattle kraken": "sea",
        "anaheim ducks": "ana",
        "los angeles kings": "lak",
        "san jose sharks": "sjs",
        "utah hockey club": "uta",
    }
    return mappings.get(name, name)


def nhl_goalies_today(db=None):
    """Return {normalized_team: {goalie_name, goalie_confirmed, backup_spot, gsax}}.
    Cached 1h under key `nhl_goalies_today`. gsax is None (separate source needed)."""
    if db is None:
        from .. import db as dbmod
        db = dbmod.connect()

    try:
        pv = dbmod.cache_get(db, "nhl_goalies_today", 3600)
        if pv is not None:
            return pv
    except Exception:
        pass

    out = {}
    try:
        games = _fetch_nhl_goalies()
        for game in games:
            teams = game.get("teams", [])
            home = game.get("home", {})
            away = game.get("away", {})

            if len(teams) >= 2:
                home_raw = teams[-2]
                away_raw = teams[-1]
                home_team = _normalize_team(home_raw)
                away_team = _normalize_team(away_raw)

                if home_team and home.get("name"):
                    out[home_team] = {
                        "goalie_name": home["name"],
                        "goalie_confirmed": home.get("confirmed", False),
                        "backup_spot": home.get("backup", False),
                        "gsax": None,
                    }
                if away_team and away.get("name"):
                    out[away_team] = {
                        "goalie_name": away["name"],
                        "goalie_confirmed": away.get("confirmed", False),
                        "backup_spot": away.get("backup", False),
                        "gsax": None,
                    }
    except Exception:
        return {}

    try:
        if out:
            dbmod.cache_set(db, "nhl_goalies_today", out)
    except Exception:
        pass
    return out


def nhl_goalie_for_game(game: dict, db=None) -> dict:
    """Attach goalie info to a game dict for score.py consumption.
    Returns dict with goalie_home_team, goalie_away_team keys."""
    goalies = nhl_goalies_today(db)
    home = game.get("home_team", "")
    away = game.get("away_team", "")

    from ..engine.calibrate import _normalize_team as _nt
    home_norm = _nt(home)
    away_norm = _nt(away)

    result = {}
    if home_norm in goalies:
        g = goalies[home_norm]
        result["goalie_home_team"] = {
            "goalie_name": g["goalie_name"],
            "goalie_confirmed": g["goalie_confirmed"],
            "backup_spot": g["backup_spot"],
            "gsax": g["gsax"],
        }
    if away_norm in goalies:
        g = goalies[away_norm]
        result["goalie_away_team"] = {
            "goalie_name": g["goalie_name"],
            "goalie_confirmed": g["goalie_confirmed"],
            "backup_spot": g["backup_spot"],
            "gsax": g["gsax"],
        }
    return result


def fetch_nhl_confirmed_goalies(db=None) -> dict:
    """Return {team_abbr: {name, confirmed: bool, confirmed_ts: str|None}} for main.py:2052.
    Compatible with existing DailyFaceoff integration."""
    if db is None:
        from .. import db as dbmod
        db = dbmod.connect()

    try:
        pv = dbmod.cache_get(db, "nhl_dfo_confirmed", 3600)
        if pv is not None:
            return pv
    except Exception:
        pass

    out = {}
    try:
        games = _fetch_nhl_goalies()
        for game in games:
            teams = game.get("teams", [])
            home = game.get("home", {})
            away = game.get("away", {})

            if len(teams) >= 2:
                home_raw = teams[-2]
                away_raw = teams[-1]
                home_abbr = _normalize_team(home_raw).upper()
                away_abbr = _normalize_team(away_raw).upper()

                if home.get("name") and home.get("confirmed"):
                    out[home_abbr] = {
                        "name": home["name"],
                        "confirmed": True,
                        "confirmed_ts": None,
                    }
                if away.get("name") and away.get("confirmed"):
                    out[away_abbr] = {
                        "name": away["name"],
                        "confirmed": True,
                        "confirmed_ts": None,
                    }
    except Exception:
        return {}

    try:
        if out:
            dbmod.cache_set(db, "nhl_dfo_confirmed", out)
    except Exception:
        pass
    return out