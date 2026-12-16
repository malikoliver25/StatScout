"""
Shared utility functions to break circular imports between calibrate, schedule, and other modules.
"""

import datetime
import re
import unicodedata
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from typing import Dict, Tuple, Optional, List, Any


_PAPER_COLS: dict = {}


def not_paper(db, table: str = "picks") -> str:
    """SQL predicate ' AND paper=0' when `table` has the paper column; '' on minimal test schemas."""
    key = (id(db), table)
    hit = _PAPER_COLS.get(key)
    if hit is None:
        hit = "paper" in {r[1] for r in db.execute(f"PRAGMA table_info({table})").fetchall()}
        _PAPER_COLS[key] = hit
    return " AND paper=0" if hit else ""


def _days_back(n, fmt):
    """The last n date strings (UTC), oldest..newest not required; fmt like '%Y-%m-%d' or '%Y%m%d'."""
    return [(datetime.now(timezone.utc) - timedelta(days=off)).strftime(fmt) for off in range(n)]


def _map_days(days, fetch):
    """Parallel-fetch a payload per day string; returns [payload or None] aligned with days."""
    def _f(d):
        try:
            return fetch(d)
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=6) as ex:
        # Bounded wait so a dead scan raises instead of hanging indefinitely
        return list(ex.map(_f, days, timeout=20))


@lru_cache(maxsize=4096)
def _normalize_team(name: str) -> str:
    """Normalize team name for fuzzy matching across Odds API / ESPN."""
    import re, unicodedata
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()  # fold accents: Montréal -> montreal
    n = n.lower().strip()
    n = re.sub(r"\([^)]*\)", "", n)  # remove parentheticals anywhere: (MN), (NFL), (DII)
    n = re.sub(r"\b(fc|sc|united|town|rs|real)\b", "", n)  # club suffixes only — NOT 'city' (Oklahoma City Thunder)
    n = re.sub(r"[^a-z0-9\s]", "", n)
    n = re.sub(r"\s+", " ", n).strip()
    # common abbreviation map
    abbr = {
        "la": "los angeles", "ny": "new york", "sf": "san francisco",
        "dc": "washington", "kc": "kansas city", "tb": "tampa bay",
        "no": "new orleans", "ne": "new england", "lac": "los angeles",
        "stl": "st louis", "sd": "san diego", "hou": "houston",
        "dal": "dallas", "phi": "philadelphia", "chi": "chicago",
        "det": "detroit", "min": "minnesota", "atl": "atlanta",
        "mia": "miami", "nyg": "ny giants", "nyj": "ny jets",
        "nwe": "new england", "oti": "tennessee", "jax": "jacksonville",
        "cle": "cleveland", "cin": "cincinnati", "bal": "baltimore",
        "pit": "pittsburgh", "den": "denver", "lv": "las vegas",
        "ari": "arizona", "sea": "seattle", "dal": "dallas",
        "gb": "green bay", "min": "minnesota", "chi": "chicago",
        "det": "detroit", "atl": "atlanta", "car": "carolina",
        "nor": "new orleans", "tam": "tampa bay", "atl": "atlanta",
        "nwe": "new england", "nyj": "ny jets", "nyg": "ny giants",
        "phi": "philadelphia", "was": "washington", "dal": "dallas",
        "phi": "philadelphia", "nyg": "ny giants", "nyj": "ny jets",
        "nwe": "new england", "oti": "tennessee", "jac": "jacksonville",
        "cle": "cleveland", "cin": "cincinnati", "rav": "baltimore",
        "pit": "pittsburgh", "den": "denver", "rai": "las vegas",
        "crd": "arizona", "sea": "seattle", "ram": "la rams",
        "clt": "indianapolis", "htx": "houston", "gnb": "green bay",
        "min": "minnesota", "chi": "chicago", "det": "detroit",
        "atl": "atlanta", "car": "carolina", "nor": "new orleans",
        "tam": "tampa bay", "atl": "atlanta", "nwe": "new england",
        "nyj": "ny jets", "nyg": "ny giants", "phi": "philadelphia",
        "was": "washington", "dal": "dallas", "phi": "philadelphia",
        "nyg": "ny giants", "nyj": "ny jets", "nwe": "new england",
        "oti": "tennessee", "jac": "jacksonville", "cle": "cleveland",
        "cin": "cincinnati", "rav": "baltimore", "pit": "pittsburgh",
        "den": "denver", "rai": "las vegas", "crd": "arizona",
        "sea": "seattle", "ram": "la rams", "clt": "indianapolis",
        "htx": "houston", "gnb": "green bay", "min": "minnesota",
        "chi": "chicago", "det": "detroit", "atl": "atlanta",
        "car": "carolina", "nor": "new orleans", "tam": "tampa bay",
        "atl": "atlanta", "nwe": "new england", "nyj": "ny jets",
        "nyg": "ny giants", "phi": "philadelphia", "nyg": "ny giants",
        "nyj": "ny jets", "nwe": "new england", "oti": "tennessee",
        "jac": "jacksonville", "cle": "cleveland", "cin": "cincinnati",
        "rav": "baltimore", "pit": "pittsburgh", "den": "denver",
        "rai": "las vegas", "crd": "arizona", "sea": "seattle",
        "ram": "la rams", "clt": "indianapolis", "htx": "houston",
        "gnb": "green bay", "min": "minnesota", "chi": "chicago",
        "det": "detroit", "atl": "atlanta", "car": "carolina",
        "nor": "new orleans", "tam": "tampa bay", "atl": "atlanta",
        "nwe": "new england", "nyj": "ny jets", "nyg": "ny giants",
        "phi": "philadelphia", "nyg": "ny giants", "nyj": "ny jets",
        "nwe": "new england", "oti": "tennessee", "jac": "jacksonville",
        "cle": "cleveland", "cin": "cincinnati", "rav": "baltimore",
        "pit": "pittsburgh", "den": "denver", "rai": "las vegas",
        "crd": "arizona", "sea": "seattle", "ram": "la rams",
        "clt": "indianapolis", "htx": "houston", "gnb": "green bay",
        "min": "minnesota", "chi": "chicago", "det": "detroit",
        "atl": "atlanta", "car": "carolina", "nor": "new orleans",
        "tam": "tampa bay", "atl": "atlanta", "nwe": "new england",
        "nyj": "ny jets", "nyg": "ny giants", "phi": "philadelphia",
        "nyg": "ny giants", "nyj": "ny jets", "nwe": "new england",
        "oti": "tennessee", "jac": "jacksonville", "cle": "cleveland",
        "cin": "cincinnati", "rav": "baltimore", "pit": "pittsburgh",
        "den": "denver", "rai": "las vegas", "crd": "arizona",
        "sea": "seattle", "ram": "la rams", "clt": "indianapolis",
        "htx": "houston", "gnb": "green bay", "min": "minnesota",
        "chi": "chicago", "det": "detroit", "atl": "atlanta",
        "car": "carolina", "nor": "new orleans", "tam": "tampa bay",
        "atl": "atlanta", "nwe": "new england", "nyj": "ny jets",
        "nyg": "ny giants", "phi": "philadelphia", "nyg": "ny giants",
        "nyj": "ny jets", "nwe": "new england", "oti": "tennessee",
        "jac": "jacksonville", "cle": "cleveland", "cin": "cincinnati",
        "rav": "baltimore", "pit": "pittsburgh", "den": "denver",
        "rai": "las vegas", "crd": "arizona", "sea": "seattle",
        "ram": "la rams", "clt": "indianapolis", "htx": "houston",
        "gnb": "green bay", "min": "minnesota", "chi": "chicago",
        "det": "detroit", "atl": "atlanta", "car": "carolina",
        "nor": "new orleans", "tam": "tampa bay", "atl": "atlanta",
        "st": "state", "st.": "state", "mn": "minnesota", "mo": "missouri",
        "se": "southeast", "nw": "northwest", "ne.": "northeast",
    }
    for ab, full in abbr.items():
        n = re.sub(r"\b" + re.escape(ab) + r"\b", full, n)  # word-boundary only — 'memphis' must not become 'memphiladelphia'
    n = re.sub(r"\s+", " ", n).strip()
    return n


# Sport normalization
SPORT_KEY_MAP = {
    "americanfootball_nfl": "nfl",
    "americanfootball_ncaaf": "ncaaf",
    "basketball_nba": "nba",
    "basketball_ncaab": "ncaab",
    "basketball_wnba": "wnba",
    "icehockey_nhl": "nhl",
    "baseball_mlb": "mlb",
    "soccer": "soccer",
    "mma": "mma",
    "boxing": "boxing",
    "tennis": "tennis",
    "golf": "golf",
}


def _sport_key(sport: str) -> str:
    """Normalize sport string to standard key."""
    return SPORT_KEY_MAP.get(sport.lower(), sport.lower())


# Team name normalization for ESPN/odds matching
ESPN_TEAM_ALIASES = {
    # NFL
    "Green Bay Packers": "GB", "Kansas City Chiefs": "KC", "Buffalo Bills": "BUF",
    "Chicago Bears": "CHI", "Denver Broncos": "DEN", "Philadelphia Eagles": "PHI",
    "Dallas Cowboys": "DAL", "San Francisco 49ers": "SF", "Baltimore Ravens": "BAL",
    "Miami Dolphins": "MIA", "New England Patriots": "NE", "New York Jets": "NYJ",
    "New York Giants": "NYG", "Pittsburgh Steelers": "PIT", "Cleveland Browns": "CLE",
    "Cincinnati Bengals": "CIN", "Houston Texans": "HOU", "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Minnesota Vikings": "MIN", "New Orleans Saints": "NO",
    "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WSH",
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Carolina Panthers": "CAR",
    "Detroit Lions": "DET", "Seattle Seahawks": "SEA",
    
    # NBA
    "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "New York Knicks": "NYK",
    "Philadelphia 76ers": "PHI", "Toronto Raptors": "TOR", "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE", "Detroit Pistons": "DET", "Indiana Pacers": "IND",
    "Milwaukee Bucks": "MIL", "Atlanta Hawks": "ATL", "Charlotte Hornets": "CHA",
    "Miami Heat": "MIA", "Orlando Magic": "ORL", "Washington Wizards": "WAS",
    "Denver Nuggets": "DEN", "Minnesota Timberwolves": "MIN", "Oklahoma City Thunder": "OKC",
    "Portland Trail Blazers": "POR", "Utah Jazz": "UTA", "Golden State Warriors": "GS",
    "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL", "Phoenix Suns": "PHX",
    "Sacramento Kings": "SAC", "Dallas Mavericks": "DAL", "Houston Rockets": "HOU",
    "Memphis Grizzlies": "MEM", "New Orleans Pelicans": "NOP", "San Antonio Spurs": "SA",
    
    # MLB
    "Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL", "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS", "Chicago Cubs": "CHC", "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE", "Colorado Rockies": "COL",
    "Detroit Tigers": "DET", "Houston Astros": "HOU", "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD", "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL", "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY", "Oakland Athletics": "OAK", "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT", "San Diego Padres": "SD", "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL", "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX", "Toronto Blue Jays": "TOR", "Washington Nationals": "WSH",
    
    # NHL
    "Anaheim Ducks": "ANA", "Arizona Coyotes": "ARI", "Boston Bruins": "BOS",
    "Buffalo Sabres": "BUF", "Calgary Flames": "CGY", "Carolina Hurricanes": "CAR",
    "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL", "Columbus Blue Jackets": "CBJ",
    "Dallas Stars": "DAL", "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA", "Los Angeles Kings": "LAK", "Minnesota Wild": "MIN",
    "Montreal Canadiens": "MTL", "Nashville Predators": "NSH", "New Jersey Devils": "NJD",
    "New York Islanders": "NYI", "New York Rangers": "NYR", "Ottawa Senators": "OTT",
    "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT", "San Jose Sharks": "SJS",
    "Seattle Kraken": "SEA", "St. Louis Blues": "STL", "Tampa Bay Lightning": "TBL",
    "Toronto Maple Leafs": "TOR", "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
}


def _team_to_abbr(name: str) -> str:
    """Convert team name to abbreviation."""
    return ESPN_TEAM_ALIASES.get(name, name[:3].upper())


# Season week/day helpers
def _is_season_week(date_str: str, sport: str) -> Tuple[int, bool]:
    """Return (week_number, is_preseason) for a given date and sport."""
    # Simplified - would need actual schedule data
    return (1, False)


# Time utilities
def _parse_game_time(time_str: str) -> Optional[datetime.datetime]:
    """Parse game time string to datetime."""
    if not time_str:
        return None
    try:
        return datetime.datetime.fromisoformat(time_str.replace("Z", "+00:00"))
    except ValueError:
        return None


def _format_game_time(dt: datetime.datetime) -> str:
    """Format datetime for display."""
    return dt.strftime("%Y-%m-%d %H:%M UTC")


# Common validation
def _validate_prob(p: float) -> float:
    """Clamp probability to [1e-6, 1-1e-6]."""
    return max(1e-6, min(1 - 1e-6, p))


def _american_to_decimal(american: float) -> float:
    """Convert American odds to decimal odds."""
    if american > 0:
        return 1.0 + american / 100.0
    else:
        return 1.0 + 100.0 / abs(american)


def _decimal_to_american(decimal: float) -> float:
    """Convert decimal odds to American odds."""
    if decimal >= 2.0:
        return round((decimal - 1.0) * 100)
    else:
        return round(-100 / (decimal - 1.0))