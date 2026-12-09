"""NBA referee crew totals — free scrape of NBAstuffer RefWatch.
Returns {game_id: {"crew_avg_pts": float, "league_avg_pts": float}} keyed by ESPN event id.
NBAstuffer publishes per-crew avg points/game vs league average; a crew avg > league avg by
>=2% nudges totals Over, below by >=2% nudges Under. Cached 24h under key `nba_referee_crew_totals`.
"""
from .. import db as dbmod
import re, urllib.request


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
    """Parse crew name → avg points AND foul-call rate from the HTML table.
    Returns {crew_name_lower: {"avg_pts": x, "foul_rate": y}} or None."""
    crews = {}
    # 2026-12-09: capture foul-rate column too (per-crew fouls/game ~ 20-24 range)
    for m in re.finditer(
        r"<tr[^>]*>(.*?)</tr>",
        html,
        re.S | re.I,
    ):
        row = m.group(1)
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S | re.I)
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
        if len(cells) < 3:
            continue
        name_m = re.search(r"([A-Z][a-z]+(?: [A-Z][a-z]+)+)", cells[0])  # full name, all tokens — two-word truncation never matched ESPN's referee name
        if not name_m:
            continue
        name = name_m.group(1).strip().lower()
        nums = []
        for c in cells[1:]:
            try:
                nums.append(float(c))
            except (TypeError, ValueError):
                continue
        pts = next((n for n in nums if 180 <= n <= 260), None)
        fouls = next((n for n in nums if 18 <= n <= 26), None)  # fouls/game per crew
        if pts is not None:
            crews[name] = {"avg_pts": pts, "foul_rate": fouls}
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


def nba_referee_crew_totals(db=None):
    """Return {game_id: {"crew_avg_pts": float, "league_avg_pts": float}}."""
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
        for crew_name, c in crews.items():
            out[crew_name] = {"crew_avg_pts": c["avg_pts"], "league_avg_pts": league_avg,
                              "crew_foul_rate": c.get("foul_rate"),
                              "league_foul_rate": league_fouls,
                              "foul_ratio": (c["foul_rate"] / league_fouls) if (c.get("foul_rate") and league_fouls) else None}
    try:
        if out:
            dbmod.cache_set(db, "nba_referee_crew_totals", out)
    except Exception:
        pass
    return out
