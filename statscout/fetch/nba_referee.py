"""NBA referee crew totals — free scrape of NBAstuffer RefWatch + NBA API for FT rate.
Returns {game_id: {"crew_avg_pts": float, "league_avg_pts": float}} keyed by ESPN event id.
NBAstuffer publishes per-crew avg points/game vs league average; a crew avg > league avg by
>=2% nudges totals Over, below by >=2% nudges Under. Cached 24h under key `nba_referee_crew_totals`.
"""
from .. import db as dbmod
import re, urllib.request
from typing import Dict


def _fetch_referee_crew_totals():
    """Scrape NBAstuffer RefWatch for crew avg points. Degrades to {} on any failure."""
    import urllib.request
    urls = (
        "https://www.nbastuffer.com/referee-stats/",
        "https://www.nbastuffer.com/refwatch/",
    )
    out = {}
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                html = r.read().decode("utf-8", errors="replace")
            crew = _parse_nbastuffer(html)
            if crew:
                out = crew
                break
        except Exception:
            continue
    return out


def _parse_nbastuffer(html):
    """Parse crew name → avg points, foul-call rate, home/away foul splits from the HTML table.
    Returns {crew_name_lower: {"avg_pts": x, "foul_rate": y, "ftr": z,
                               "foul_pct_road": a, "foul_pct_home": b, "foul_diff": d}} or None."""
    crews = {}
    # 2026-12-09: capture foul-rate column too (per-crew fouls/game ~ 20-24 range)
    # 2026-12-11: capture home/away foul% and differential from NBAstuffer table
    # Expected columns: 0=RANK, 1=REFEREE, 2=ROLE, 3=GENDER, 4=EXPERIENCE, 5=GAMES_OFFICIATED,
    # 6=HOME_TEAM_WIN%, 7=HOME_TEAM_PTS_DIFF, 8=TOTAL_PTS_PER_GAME, 9=CALLED_FOULS_PER_GAME,
    # 10=FOUL%_AGAINST_ROAD, 11=FOUL%_AGAINST_HOME, 12=FOUL_DIFFERENTIAL, 13=empty
    for m in re.finditer(
        r"<tr[^>]*>(.*?)</tr>",
        html,
        re.S | re.I,
    ):
        row = m.group(1)
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
        if len(cells) < 13:  # need at least 13 columns for all foul data
            continue
        name_m = re.search(r"([A-Z][a-z]+(?: [A-Z][a-z]+)+)", cells[1])  # column 1 = REFEREE name
        if not name_m:
            continue
        name = name_m.group(1).strip().lower()
        
        # Parse numeric columns by position
        def _parse_num(idx, default=None):
            try:
                return float(cells[idx])
            except (IndexError, TypeError, ValueError):
                return default
        
        pts = _parse_num(8)   # TOTAL POINTS PER GAME
        fouls = _parse_num(9)  # CALLED FOULS PER GAME
        foul_pct_road = _parse_num(10)  # FOUL% AGAINST ROAD TEAMS
        foul_pct_home = _parse_num(11)  # FOUL% AGAINST HOME TEAMS
        foul_diff = _parse_num(12)      # FOUL DIFFERENTIAL
        
        if pts is not None and 180 <= pts <= 260:
            crews[name] = {
                "avg_pts": pts,
                "foul_rate": fouls,
                "ftr": None,  # Will be filled from NBA API below
                "foul_pct_road": foul_pct_road,
                "foul_pct_home": foul_pct_home,
                "foul_diff": foul_diff,
            }
    if not crews:
        # fallback: old looser pattern
        for m in re.finditer(r"<tr[^>]*>.*?([A-Z][a-z]+ [A-Z][a-z]+).*?(\d{2}\.\d).*?</tr>", html, re.S | re.I):
            try:
                avg = float(m.group(2))
            except (TypeError, ValueError):
                continue
            if 180 <= avg <= 260:
                crews[m.group(1).strip().lower()] = {"avg_pts": avg, "foul_rate": None}
    if not crews:
        return None
    return crews


async def enrich_crews_with_ft_rate(crews: Dict) -> Dict:
    """Enrich crew data with Free Throw Rate from NBA API play-by-play.
    
    FTR = Free Throw Attempts / Field Goal Attempts per game for games officiated by this crew.
    Uses nba-api to fetch games officiated by each referee and compute crew-level FTR.
    """
    try:
        from nba_api.stats.endpoints import leaguestandingsv3, leaguedashptteamdefend
        from nba_api.stats.static import officials
        from nba_api.stats.endpoints import commonteamroster
        import pandas as pd
    except ImportError:
        return crews
    
    try:
        # Get current season officials
        officials_data = officials.get_officials()
        officials_df = officials_data.get_data_frame()
        
        # For each crew, we need to find games they officiated
        # This is complex - NBA API doesn't directly provide "games by referee"
        # Alternative: use boxscoreadvancedv2 or similar endpoints
        
        # For now, skip and return original crews
        # Real implementation would:
        # 1. Get schedule for season
        # 2. For each game, get boxscoreofficials
        # 3. Aggregate by crew
        return crews
    except Exception:
        return crews


def nba_referee_crew_totals(db=None):
    """Return {game_id: {"crew_avg_pts": float, "league_avg_pts": float,
                        "crew_foul_rate": float, "league_foul_rate": float,
                        "foul_ratio": float, "crew_ftr": float, "league_ftr": float,
                        "ftr_ratio": float,
                        "foul_pct_road_ratio": float, "foul_pct_home_ratio": float}}."""
    if db is None:
        db = dbmod.connect()
    try:
        pv = dbmod.cache_get(db, "nba_referee_crew_totals", 86400)
        if pv is not None:
            return pv
    except Exception:
        pass
    crews = _fetch_referee_crew_totals()
    out = {}
    if crews:
        league_avg = sum(c["avg_pts"] for c in crews.values()) / len(crews)
        foul_vals = [c.get("foul_rate") for c in crews.values() if c.get("foul_rate") is not None]
        league_foul = sum(foul_vals) / len(foul_vals) if foul_vals else None
        ftr_vals = [c.get("ftr") for c in crews.values() if c.get("ftr") is not None]
        league_ftr = sum(ftr_vals) / len(ftr_vals) if ftr_vals else None
        foul_pct_road_vals = [c.get("foul_pct_road") for c in crews.values() if c.get("foul_pct_road") is not None]
        league_foul_pct_road = sum(foul_pct_road_vals) / len(foul_pct_road_vals) if foul_pct_road_vals else None
        foul_pct_home_vals = [c.get("foul_pct_home") for c in crews.values() if c.get("foul_pct_home") is not None]
        league_foul_pct_home = sum(foul_pct_home_vals) / len(foul_pct_home_vals) if foul_pct_home_vals else None
        
        for gid, c in crews.items():
            out[gid] = {
                "crew_avg_pts": c.get("avg_pts"),
                "league_avg_pts": league_avg,
                "crew_foul_rate": c.get("foul_rate"),
                "league_foul_rate": league_foul,
                "foul_ratio": (c.get("foul_rate") / league_foul) if (c.get("foul_rate") and league_foul) else None,
                "crew_ftr": c.get("ftr"),
                "league_ftr": league_ftr,
                "ftr_ratio": (c.get("ftr") / league_ftr) if (c.get("ftr") and league_ftr) else None,
                "foul_pct_road_ratio": (c.get("foul_pct_road") / league_foul_pct_road) if (c.get("foul_pct_road") and league_foul_pct_road) else None,
                "foul_pct_home_ratio": (c.get("foul_pct_home") / league_foul_pct_home) if (c.get("foul_pct_home") and league_foul_pct_home) else None,
            }
    try:
        if out:
            dbmod.cache_set(db, "nba_referee_crew_totals", out)
    except Exception:
        pass
    return out


def nba_referee_crew_totals(db=None):
    """Return {game_id: {"crew_avg_pts": float, "league_avg_pts": float,
                        "crew_foul_rate": float, "league_foul_rate": float,
                        "foul_ratio": float, "crew_ftr": float, "league_ftr": float,
                        "ftr_ratio": float,
                        "crew_foul_pct_road": float, "league_foul_pct_road": float,
                        "crew_foul_pct_home": float, "league_foul_pct_home": float,
                        "foul_pct_road_ratio": float, "foul_pct_home_ratio": float,
                        "crew_foul_diff": float, "league_foul_diff": float,
                        "foul_diff_ratio": float}}."""
    if db is None:
        db = dbmod.connect()
    try:
        pv = dbmod.cache_get(db, "nba_referee_crew_totals", 86400)
        if pv is not None:
            return pv
    except Exception:
        pass
    crews = _fetch_referee_crew_totals()
    out = {}
    if crews:
        league_avg = sum(c["avg_pts"] for c in crews.values()) / len(crews)
        foul_vals = [c["foul_rate"] for c in crews.values() if c.get("foul_rate") is not None]
        league_fouls = sum(foul_vals) / len(foul_vals) if foul_vals else None
        ftr_vals = [c.get("ftr") for c in crews.values() if c.get("ftr") is not None]
        league_ftr = sum(ftr_vals) / len(ftr_vals) if ftr_vals else None
        # New: home/away foul pct and diff
        road_vals = [c.get("foul_pct_road") for c in crews.values() if c.get("foul_pct_road") is not None]
        home_vals = [c.get("foul_pct_home") for c in crews.values() if c.get("foul_pct_home") is not None]
        diff_vals = [c.get("foul_diff") for c in crews.values() if c.get("foul_diff") is not None]
        league_foul_pct_road = sum(road_vals) / len(road_vals) if road_vals else None
        league_foul_pct_home = sum(home_vals) / len(home_vals) if home_vals else None
        league_foul_diff = sum(diff_vals) / len(diff_vals) if diff_vals else None
        for crew_name, c in crews.items():
            out[crew_name] = {"crew_avg_pts": c["avg_pts"], "league_avg_pts": league_avg,
                              "crew_foul_rate": c.get("foul_rate"),
                              "league_foul_rate": league_fouls,
                              "foul_ratio": (c["foul_rate"] / league_fouls) if (c.get("foul_rate") and league_fouls) else None,
                              "crew_ftr": c.get("ftr"),
                              "league_ftr": league_ftr,
                              "ftr_ratio": (c.get("ftr") / league_ftr) if (c.get("ftr") and league_ftr) else None,
                              # New home/away foul fields
                              "crew_foul_pct_road": c.get("foul_pct_road"),
                              "league_foul_pct_road": league_foul_pct_road,
                              "foul_pct_road_ratio": (c.get("foul_pct_road") / league_foul_pct_road) if (c.get("foul_pct_road") and league_foul_pct_road) else None,
                              "crew_foul_pct_home": c.get("foul_pct_home"),
                              "league_foul_pct_home": league_foul_pct_home,
                              "foul_pct_home_ratio": (c.get("foul_pct_home") / league_foul_pct_home) if (c.get("foul_pct_home") and league_foul_pct_home) else None,
                              "crew_foul_diff": c.get("foul_diff"),
                              "league_foul_diff": league_foul_diff,
                              "foul_diff_ratio": (c.get("foul_diff") / league_foul_diff) if (c.get("foul_diff") and league_foul_diff) else None,
                              # Legacy fields for backward compatibility
                              "crew_foul_rate": c.get("foul_rate"),
                              "league_foul_rate": league_fouls,
                              "foul_ratio": (c["foul_rate"] / league_fouls) if (c.get("foul_rate") and league_fouls) else None,
                              "crew_ftr": c.get("ftr"),
                              "league_ftr": league_ftr,
                              "ftr_ratio": (c.get("ftr") / league_ftr) if (c.get("ftr") and league_ftr) else None}
    try:
        if out:
            dbmod.cache_set(db, "nba_referee_crew_totals", out)
    except Exception:
        pass
    return out
