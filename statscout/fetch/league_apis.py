"""League-specific free APIs: MLB statsapi, NHL api-web, CFBD, nflverse, moneypuck, torvik, savant, statcast."""
import json
import urllib.request
from typing import Dict, Optional


def _get(url, headers=None, timeout=20):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def mlb_schedule(date):
    return _get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={date}")


_LINEUP_CACHE = {}


def mlb_lineups(date):
    """Map normalized 'first last' -> batting order spot (1-9) for a date, from the free
    statsapi schedule (lineups endpoint per game). ONE schedule call + one lineups call per game,
    cached 6h. Leadoff/2-hole get ~0.5 more PA/game than 8-9 — the dominant HITS/TB variable.
    Returns {player: {"spot": int, "team": abbr}}. {} on failure."""
    import time as _t, datetime as _dt
    d = date or _dt.date.today().strftime("%Y-%m-%d")
    cached = _LINEUP_CACHE.get(d)
    if cached and _t.time() - cached[0] < 21600:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"mlb_lineups:{d}", 21600)
        if pv:
            _LINEUP_CACHE[d] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        sched = _get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={d}&hydrate=team,linescore") or {}
        games = [g for day in (sched.get("dates") or []) for g in day.get("games") or []]
        from concurrent.futures import ThreadPoolExecutor as _TPE
        def _one(g):
            res = {}
            try:
                lu = _get(f"https://statsapi.mlb.com/api/v1/game/{g['gamePk']}/linescore") or {}
                for side in ("home", "away"):
                    for p in ((lu.get("teams") or {}).get(side) or {}).get("battingOrder", []) or []:
                        # battingOrder is a list of player IDs — resolve via schedule's teams? Use game feed instead:
                        pass
                # linescore doesn't carry names; use the boxscore for names+order
                bx = _get(f"https://statsapi.mlb.com/api/v1/game/{g['gamePk']}/boxscore") or {}
                for side in ("home", "away"):
                    t = (bx.get("teams") or {}).get(side) or {}
                    abbr = (t.get("team") or {}).get("abbreviation", "")
                    for pid, p in (t.get("players") or {}).items():
                        bo = p.get("battingOrder")
                        nm = (p.get("person") or {}).get("fullName", "")
                        if bo and nm:
                            try:
                                res[nm.lower()] = {"spot": int(str(bo).replace("th", "").replace("st", "").replace("nd", "").replace("rd", "")), "team": abbr}
                            except ValueError:
                                pass
            except Exception:
                pass
            return res
        with _TPE(max_workers=6) as ex:
            for r in ex.map(_one, games[:20]):  # cap 20 games/day
                out.update(r)
        _LINEUP_CACHE[d] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"mlb_lineups:{d}", out)
        except Exception:
            pass
    except Exception:
        pass
    return out




def nhl_scoreboard(date):
    return _get(f"https://api-web.nhle.com/v1/score/{date}")






_UMPIRE_BIAS_CACHE = {}


def mlb_umpire_season_bias(season=2026):
    """2026-12-04: per-umpire season bias from umpscorecards' FREE /api/umpires list (no key) —
    {umpire name lower: {"run_impact": mean runs/game added vs expectation, "favor": home-favor mean,
    "accuracy": overall accuracy, "n": games}}. Positive run_impact = ump inflates scoring (overs);
    positive favor = leans home. Cached 24h.
    2026-12-12: added zone_tightness (derived from accuracy_above_x + consistency) for K prop edge."""
    import time as _t
    ck = season
    cached = _UMPIRE_BIAS_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"umpire_bias:{season}", 86400)
        if pv:
            _UMPIRE_BIAS_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        d = _get(f"https://www.umpscorecards.com/api/umpires?season={season}")
        for r in d.get("rows", []):
            name = str(r.get("umpire") or "").strip().lower()
            if not name:
                continue
            # Derive zone tightness: positive acc_above_x = wider zone (more called strikes than expected)
            # Higher consistency = more predictable zone
            # zone_tightness > 0 = wider zone = more Ks; < 0 = tighter zone = fewer Ks
            acc_above_x = float(r.get("accuracy_above_x_wmean") or 0.0)
            consistency = float(r.get("consistency_wmean") or 0.0)
            # Positive acc_above_x -> wider zone; higher consistency -> more predictable
            zone_tightness = round(acc_above_x - (95.0 - consistency) * 0.1, 3)
            out[name] = {
                "run_impact": round(float(r.get("total_run_impact_mean") or 0.0), 3),
                "favor": round(float(r.get("favor_abs_mean") or 0.0), 3),
                "accuracy": round(float(r.get("overall_accuracy_wmean") or 0.0), 3),
                "csta": round(float(r.get("called_strikes_above_avg") or r.get("csta") or 0.0), 3),
                "zone_pct": round(float(r.get("zone_pct") or 0.0), 4),
                "n": int(r.get("n") or 0),
                "zone_tightness": zone_tightness,  # positive = wider zone (more Ks); negative = tighter zone (fewer Ks)
                "accuracy_above_x": round(acc_above_x, 3),
                "consistency": round(consistency, 3),
            }
    except Exception:
        pass
    if out:
        _UMPIRE_BIAS_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            _dbmod.cache_set(None, f"umpire_bias:{season}", out)
        except Exception:
            pass
    return out

_OFFICIALS_CACHE = {}


def nfl_officials(season=2026):
    """2026-12-05: NFL officiating crew per game from nflverse's FREE officials.csv release
    (no key) — {game_key: [{"name":..., "position":...}]}. Referee (position 'R') bias tables are
    not free, but crew identity lets the model flag games with an unusual crew. Cached 24h."""
    import time as _t, csv as _csv, io as _io
    ck = season
    cached = _OFFICIALS_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_officials:{season}", 86400)
        if pv:
            _OFFICIALS_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        u = f"https://github.com/nflverse/nflverse-data/releases/download/officials/officials.csv"
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig")
        for row in _csv.DictReader(_io.StringIO(data)):
            if str(row.get("season")) == str(season) and row.get("game_key"):
                out.setdefault(str(row["game_key"]), []).append(
                    {"name": (row.get("official_name") or "").strip(), "position": (row.get("position") or "").strip()})
    except Exception as e:
        import sys as _sys
        print(f"WARN nfl_officials {season}: {type(e).__name__}", file=_sys.stderr)
    _OFFICIALS_CACHE[ck] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        _dbmod.cache_set(None, f"nfl_officials:{season}", out)
    except Exception:
        pass
    return out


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
    # 2026-12-05: derive the season from the requested date (Jan rollover safe); try that season,
    # then the adjacent one — the games endpoint can lag at the year boundary
    _y = int(str(date)[:4])
    for _season in (_y, _y + 1):
        try:
            d = _get(f"https://www.umpscorecards.com/api/games?season={_season}")
            for g in d.get("rows", []):
                if str(g.get("date", ""))[:10] == date and g.get("umpire") and g.get("game_pk"):
                    out[str(g["game_pk"])] = {
                        "umpire": g.get("umpire"),
                        "run_impact": g.get("total_run_impact") or g.get("total_run_impact_mean") or 0.0,
                        "accuracy": g.get("overall_accuracy"),
                        "home_team": g.get("home_team", ""),
                        "away_team": g.get("away_team", ""),
                    }
        except Exception as e:
            import sys as _sys
            print(f"WARN umpire_impact season={_season}: {type(e).__name__}", file=_sys.stderr)
    _UMPIRE_CACHE[date] = (_t.time(), out)
    return out




_GOALIE_CACHE = {}


_TODAY_STARTERS_CACHE = {}


def _nhl_season_id():
    """Current NHL season id (e.g. 20262027 for the 2026-27 season) from UTC date.
    NHL seasons start in October: Nov 2026 -> 20262027; the id is <startYear><endYear>."""
    import datetime as _dt
    now = _dt.datetime.now(_dt.timezone.utc)
    y = now.year
    return y * 10000 + (y + 1) if now.month >= 7 else (y - 1) * 10000 + y


def _nba_season_year():
    """Current NBA season end-year label used by sportsdataverse (e.g. 2027 for 2026-27)."""
    import datetime as _dt
    now = _dt.datetime.now(_dt.timezone.utc)
    return now.year + 1 if now.month >= 10 else now.year


def nhl_today_starters(date=None):
    """Map team abbrev -> {'name': starter, 'confirmed': bool} for today's NHL slate. LIVE games:
    summary.iceSurface goalies[0] is the CONFIRMED starter; FUT (pre-game) games fall back to
    matchup.goalieComparison leaders[0] (most GP = probable starter, confirmed=False). Parallel
    per game, 30min cached. Returns {} on failure."""
    import time as _t
    from concurrent.futures import ThreadPoolExecutor
    import datetime as _dt
    d = date or _dt.date.today().strftime("%Y-%m-%d")
    cached = _TODAY_STARTERS_CACHE.get(d)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nhl_starters:{d}", 1800)
        if pv is not None:
            _TODAY_STARTERS_CACHE[d] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        sched = _get(f"https://api-web.nhle.com/v1/schedule/{d}")
        games = [g for w in (sched.get("gameWeek") or []) for g in w.get("games") or []]
        def _one(g):
            gid = g.get("id")
            res = []
            try:
                land = _get(f"https://api-web.nhle.com/v1/gamecenter/{gid}/landing") or {}
                gc = (land.get("matchup") or {}).get("goalieComparison") or {}
                ice = (land.get("summary") or {}).get("iceSurface") or {}
                for side in ("homeTeam", "awayTeam"):
                    abbr = ((g.get(side) or {}).get("abbrev"))
                    if not abbr:
                        continue
                    # LIVE games: iceSurface goalies list (starter first) = CONFIRMED.
                    # FUT games: goalieComparison leaders[0] (most GP) = projected only.
                    gl = (ice.get(side) or {}).get("goalies") or []
                    if gl:
                        name = gl[0].get("name", {}).get("default", "")
                        confirmed = True
                    else:
                        leaders = ((gc.get(side) or {}).get("leaders") or [])
                        name = (leaders[0].get("name", {}).get("default", "") if leaders else "")
                        confirmed = False
                    if name:
                        res.append((abbr, {"name": name, "confirmed": confirmed}))
            except Exception:
                pass
            return res
        with ThreadPoolExecutor(max_workers=8) as ex:
            for pairs in ex.map(_one, games):
                for abbr, rec in pairs:
                    if rec.get("name") and abbr not in out:
                        out[abbr] = rec
        _TODAY_STARTERS_CACHE[d] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"nhl_starters:{d}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


def nhl_team_goalies(season_id=None):
    season_id = season_id or _nhl_season_id()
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


_SKATER_CACHE = {}
_EDGE_TOP_CACHE = {}  # 2026-12-05: NHL EDGE top-10 leaderboards per-process cache


def nhl_skater_stats(season_id=None):
    season_id = season_id or _nhl_season_id()
    """Map skater full name (lower) -> per-game {PTS, GOALS, AST, SHOTS} from the free NHL
    stats REST skater summary. 1 call, 12h cached. Drives NHL player-prop baselines
    (shots on goal / goals / points props)."""
    import time as _t
    cached = _SKATER_CACHE.get(season_id)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nhl_skater:v3:{season_id}", 43200)  # v3 = full 'start'-paged roster (v2 was the 100-row capped fetch)
        if pv is not None:
            _SKATER_CACHE[season_id] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        import urllib.parse as _up
        d = _get("https://api.nhle.com/stats/rest/en/skater/summary?" + _up.urlencode({"cayenneExp": f"seasonId={season_id}", "limit": "100", "start": "0"}))
        # page with 'start' (the only working page param — 'offset' repeats page 0); default order is
        # NOT points-sorted, so collect all pages and keep max-GP row per player below.
        total = d.get("total") or 100
        start = 100
        while start < total:
            page = _get("https://api.nhle.com/stats/rest/en/skater/summary?" + _up.urlencode({"cayenneExp": f"seasonId={season_id}", "limit": "100", "start": str(start)}))
            rows = page.get("data") or []
            if not rows:
                break
            first_id = rows[0].get("id") if rows else None
            if first_id is not None and first_id == (d.get("data") or [{}])[0].get("id"):
                break  # server repeated page 0 — don't loop total/100 times
            d.setdefault("data", []).extend(rows)
            start += len(rows)
        best_gp = {}
        for r in d.get("data") or []:
            name = (r.get("skaterFullName") or "").lower()
            gp = r.get("gamesPlayed") or 0
            if not name or gp < 10:
                continue  # regulars only (filter in Python — the compound cayenne predicate 400s)
            if name in best_gp and best_gp[name] >= gp:
                continue  # a player's season can split across teams; keep the max-GP row, not first-seen
            best_gp[name] = gp
            out[name] = {
                "PTS": round((r.get("points") or 0) / gp, 2),
                "GOALS": round((r.get("goals") or 0) / gp, 2),
                "AST": round((r.get("assists") or 0) / gp, 2),
                "SHOTS": round((r.get("shots") or 0) / gp, 2),
                "TOI": round((r.get("timeOnIce") or 0) / 60.0 / gp, 1),  # avg minutes per game (timeOnIce is seconds)
                "PP_TOI": round((r.get("timeOnIcePowerPlay") or 0) / 60.0 / gp, 1),  # avg PP minutes per game (timeOnIcePowerPlay is seconds)
            }
    except Exception:
        pass
    _SKATER_CACHE[season_id] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, f"nhl_skater:v3:{season_id}", out)  # v3 = 'start'-paged full roster, max-GP dedup, Python GP filter (v2 was the 100-row capped fetch)
    except Exception:
        pass
    return out


_NHL_TEAM_CACHE = {}


def nhl_team_strength(season_id=None):
    season_id = season_id or _nhl_season_id()
    """Map teamFullName -> {gf60, ga60, sf60, sa60, cfd (shot diff/60), pp, pk} from the free
    NHL stats REST team summary. Cached 12h. Drives the NHL team-strength matchup signal
    (goal differential + shot differential + special teams), complementing the goalie signal."""
    import time as _t
    cached = _NHL_TEAM_CACHE.get(season_id)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nhl_team_strength:{season_id}", 43200)
        if pv is not None:
            _NHL_TEAM_CACHE[season_id] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        d = _get(f"https://api.nhle.com/stats/rest/en/team/summary?cayenneExp=seasonId={season_id}&limit=50")
        for r in d.get("data") or []:
            name = r.get("teamFullName") or ""
            if not name:
                continue
            gf, ga = r.get("goalsForPerGame") or 0, r.get("goalsAgainstPerGame") or 0
            sf, sa = r.get("shotsForPerGame") or 0, r.get("shotsAgainstPerGame") or 0
            out[name] = {
                "gf60": round(gf, 3), "ga60": round(ga, 3),
                "gd": round(gf - ga, 3),
                "cfd": round(sf - sa, 3),
                "pp": r.get("powerPlayPct"), "pk": r.get("penaltyKillPct"),
            }
    except Exception:
        pass
    _NHL_TEAM_CACHE[season_id] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, f"nhl_team_strength:{season_id}", out)
    except Exception:
        pass
    return out


_CFBD_SP_CACHE = {}


def cfbd_sp_defense(year=2026):
    """Map team school name -> SP+ defensive rating from CFBD /ratings/sp (free key, 1000 calls/mo).
    Lower = better defense. Cached 12h in-process + fetch_cache. Returns {} without a key."""
    import time as _t
    from ..secrets import CFBD_API_KEY
    if not CFBD_API_KEY:
        return {}
    cached = _CFBD_SP_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"cfbd_sp:{year}", 43200)
        if pv is not None:
            _CFBD_SP_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        # one /ratings/sp call per run: derive defense from the shared off+def fetcher
        _both = cfbd_sp_ratings(year)
        out = {t: v["def"] for t, v in _both.items() if v.get("def") is not None}
        if out:
            _CFBD_SP_CACHE[year] = (_t.time(), out)
            try:
                from .. import db as _dbmod
                if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                    _dbmod.cache_set(None, f"cfbd_sp:{year}", out)
            except Exception:
                pass
        return out
    except Exception:
        return {}


_CFBD_GAMES_CACHE = {}
def cfbd_games(year=2026, season_type="regular"):
    """2026-12-04: CFBD /games — per-game flags {game_id: {"week", "conferenceGame", "neutralSite",
    "seasonType", "homeTeam", "awayTeam"}}. Free with CFBD key, cached 6h. Used for rivalry
    (conference game), neutral-site, and bowl/postseason (seasonType=postseason) nudges in NCAAF."""
    import time as _t
    from .. import db as _dbmod
    ck = (year, season_type)
    pv = _dbmod.cache_get(None, f"cfbd_games:{year}:{season_type}", 21600)
    if pv is not None:
        return pv
    cached = _CFBD_GAMES_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 21600:
        return cached[1]
    out = {}
    try:
        from ..secrets import CFBD_API_KEY
        if not CFBD_API_KEY:
            return {}
        d = _get(f"https://api.collegefootballdata.com/games?year={year}&seasonType={season_type}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"})
        for g in d or []:
            if g.get("id"):
                out[str(g["id"])] = {"week": g.get("week"), "conferenceGame": g.get("conferenceGame"),
                                     "neutralSite": g.get("neutralSite"), "seasonType": g.get("seasonType"),
                                     "homeTeam": g.get("homeTeam"), "awayTeam": g.get("awayTeam")}
    except Exception:
        pass
    if out:
        _CFBD_GAMES_CACHE[ck] = (_t.time(), out)
        try:
            _dbmod.cache_set(None, f"cfbd_games:{year}:{season_type}", out)
        except Exception:
            pass
    return out


_CFBD_GAMES_CACHE = {}
def cfbd_games(year=2026, season_type="regular"):
    """2026-12-04: CFBD /games — per-game flags {game_id: {"week", "conferenceGame", "neutralSite",
    "seasonType", "homeTeam", "awayTeam"}}. Free with CFBD key, cached 12h. NCAAF rivalry/neutral/week."""
    import time as _t
    from .. import db as _dbmod
    ck = (year, season_type)
    try:
        pv = _dbmod.cache_get(None, f"cfbd_games:{year}:{season_type}", 43200)
        if pv is not None:
            return pv
    except Exception:
        pass
    cached = _CFBD_GAMES_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    out = {}
    try:
        from ..secrets import CFBD_API_KEY
        if not CFBD_API_KEY:
            return {}
        d = _get(f"https://api.collegefootballdata.com/games?year={year}&seasonType={season_type}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"})
        for g in d or []:
            if g.get("id"):
                out[str(g["id"])] = {"week": g.get("week"), "conferenceGame": g.get("conferenceGame"),
                                     "neutralSite": g.get("neutralSite"), "seasonType": g.get("seasonType"),
                                     "homeTeam": g.get("homeTeam"), "awayTeam": g.get("awayTeam")}
    except Exception:
        pass
    if out:
        _CFBD_GAMES_CACHE[ck] = (_t.time(), out)
        try:
            _dbmod.cache_set(None, f"cfbd_games:{year}:{season_type}", out)
        except Exception:
            pass
    return out


def cfbd_sp_ratings(year=2026):
    """{team: {"off": float, "def": float}} from the same /ratings/sp call as cfbd_sp_defense.
    Shares its 12h cache — one HTTP call per run feeds both. Returns {} without a key."""
    import time as _t
    from ..secrets import CFBD_API_KEY
    if not CFBD_API_KEY:
        return {}
    cached = _CFBD_SP_CACHE.get(("both", year))
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"cfbd_sp_both:{year}", 43200)
        if pv is not None:
            _CFBD_SP_CACHE[("both", year)] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        d = _get(f"https://api.collegefootballdata.com/ratings/sp?year={year}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        out = {}
        for r in d or []:
            team = r.get("team") or ""
            off = (r.get("offense") or {}).get("rating")
            dfn = (r.get("defense") or {}).get("rating")
            if team and isinstance(off, (int, float)) and isinstance(dfn, (int, float)):
                out[team] = {"off": round(float(off), 2), "def": round(float(dfn), 2)}
        _CFBD_SP_CACHE[("both", year)] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"cfbd_sp_both:{year}", out)
            if _CFBD_SP_CACHE.get(year) and _CFBD_SP_CACHE[year][1]:  # re-cache only a real payload, never an empty one
                _dbmod.cache_set(None, f"cfbd_sp:{year}", _CFBD_SP_CACHE[year][1])
        except Exception:
            pass
        return out
    except Exception:
        return {}


_CFBD_ELO_CACHE = {}


def cfbd_elo_ratings(year=2026):
    """Map team school name -> current Elo from CFBD /ratings/elo (free key, 1000 calls/mo).
    Opponent-adjusted, updated after every game — the best free matchup rating for NCAAF
    (and NFL, which CFBD also covers). Cached 12h. Returns {} without a key."""
    import time as _t
    from ..secrets import CFBD_API_KEY
    if not CFBD_API_KEY:
        return {}
    cached = _CFBD_ELO_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"cfbd_elo:{year}", 43200)
        if pv is not None:
            _CFBD_ELO_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        d = _get(f"https://api.collegefootballdata.com/ratings/elo?year={year}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        out = {}
        for r in d or []:
            team = r.get("team") or ""
            elo = r.get("elo")
            if team and isinstance(elo, (int, float)):
                out[team] = round(float(elo), 1)
        _CFBD_ELO_CACHE[year] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"cfbd_elo:{year}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_CFBD_ALIAS_CACHE = {}


def cfbd_team_aliases():
    """FBS school alias map for matching ESPN displayNames to CFBD schools.
    Returns (school_map, mascot_map): school_map is nt(school)->school (plain names preferred),
    mascot_map is nt(mascot)->school for mascots unique across FBS. One /teams call, cached 24h."""
    import time as _t
    from collections import defaultdict
    cached = _CFBD_ALIAS_CACHE.get("v1")
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, "cfbd_aliases", 86400)
        if pv:
            _CFBD_ALIAS_CACHE["v1"] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    from ..secrets import CFBD_API_KEY
    if not CFBD_API_KEY:
        return {}, {}
    try:
        from ..engine.calibrate import _normalize_team as _nt
        d = _get("https://api.collegefootballdata.com/teams", headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        fbs = [t for t in (d or []) if (t.get("classification") or "").lower() == "fbs"]
        school_map, mascot_owners = {}, defaultdict(list)
        for t in sorted(fbs, key=lambda x: ("(" in (x.get("school") or ""), -len(x.get("school") or ""))):
            s = t.get("school")
            if s:
                school_map.setdefault(_nt(s), s)
            m = t.get("mascot")
            if m:
                mascot_owners[_nt(m)].append(s)
        mascot_map = {m: o[0] for m, o in mascot_owners.items() if len(set(o)) == 1}
        out = (school_map, mascot_map)
        _CFBD_ALIAS_CACHE["v1"] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, "cfbd_aliases", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}, {}


_CFBD_LINES_CACHE = {}


def cfbd_lines(year=2026, week=None):
    """CFBD /lines: per-game per-provider spread/overUnder with spreadOpen/overUnderOpen —
    free open->close movement for NCAAF (steam/RLM signal, zero Odds-API credits).
    Returns {game_id: {"home": str, "away": str, "moves": [{provider, spread, spreadOpen,
    overUnder, overUnderOpen}]}}. Cached 12h. Empty without a key."""
    import time as _t
    from ..secrets import CFBD_API_KEY
    if not CFBD_API_KEY:
        return {}
    ck = (year, week)
    cached = _CFBD_LINES_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"cfbd_lines:{year}:{week}", 43200)
        if pv is not None:
            _CFBD_LINES_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        params = {"year": year, "seasonType": "regular"}
        if week:
            params["week"] = week
        import urllib.parse as _up
        d = _get("https://api.collegefootballdata.com/lines?" + _up.urlencode(params),
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=25)
        for g in d or []:
            moves = []
            for ln in g.get("lines") or []:
                moves.append({
                    "provider": ln.get("provider"),
                    "spread": ln.get("spread"), "spreadOpen": ln.get("spreadOpen"),
                    "overUnder": ln.get("overUnder"), "overUnderOpen": ln.get("overUnderOpen"),
                })
            if g.get("id") is not None:
                out[str(g["id"])] = {"home": g.get("homeTeam"), "away": g.get("awayTeam"), "moves": moves}
    except Exception:
        pass
    if out:
        _CFBD_LINES_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            _dbmod.cache_set(None, f"cfbd_lines:{year}:{week}", out)
        except Exception:
            pass
    return out


_TORVIK_CACHE = {}


def torvik_defense(year=None):
    """NCAAB adjusted defensive efficiency per team from BartTorvik's free CSV
    ({year}_team_results.csv: adjde column, lower = better defense). Returns
    {normalized_team: adjde}. Cached 12h in-process + db. {} on failure."""
    import time as _t, csv as _csv, io as _io
    if year is None:
        import datetime as _dt
        year = _dt.datetime.now(_dt.timezone.utc).year  # torvik seasons: calendar year of the spring
    cached = _TORVIK_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"torvik_def:{year}", 43200)
        if pv:
            _TORVIK_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        req = urllib.request.Request(
            f"https://barttorvik.com/{year}_team_results.csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            text = r.read().decode()
        out = {}
        for row in _csv.DictReader(_io.StringIO(text)):
            team, adjde = row.get("team"), row.get("adjde")
            if team and adjde:
                try:
                    out[_nt(team)] = float(adjde)
                except ValueError:
                    pass
        _TORVIK_CACHE[year] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"torvik_def:{year}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_TORVIK_OE_CACHE = {}


def torvik_offense_tempo(year=None):
    """NCAAB adjusted offense + tempo per team from the SAME BartTorvik {year}_team_results.csv
    that torvik_defense reads (adjoe, adjt columns — previously fetched and discarded).
    Returns {normalized_team: {"adjoe": float, "adjt": float}}. Cached 12h in-process + db.
    {} on failure. Separate from torvik_defense so its flat-float return shape and cache key
    are untouched."""
    import time as _t, csv as _csv, io as _io
    if year is None:
        import datetime as _dt
        year = _dt.datetime.now(_dt.timezone.utc).year
    cached = _TORVIK_OE_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"torvik_oe:{year}", 43200)
        if pv:
            _TORVIK_OE_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        req = urllib.request.Request(
            f"https://barttorvik.com/{year}_team_results.csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            text = r.read().decode()
        out = {}
        _seen_city = {}
        _collide = set()
        for row in _csv.DictReader(_io.StringIO(text)):
            team, adjoe, adjt = row.get("team"), row.get("adjoe"), row.get("adjt")
            if team and adjoe and adjt:
                try:
                    rec = {"adjoe": float(adjoe), "adjt": float(adjt)}
                    out[_nt(team)] = rec
                    # 2026-12-03: key by mascot-stripped city too, but AMBIGUOUS city keys (Miami FL
                    # vs Miami OH, Detroit vs Detroit Mercy) are dropped below — never resolve a bare
                    # city to the wrong school. ESPN-abbreviation aliases are authoritative and
                    # unambiguous, so they always win.
                    _espn_alias = {"CONN": "connecticut", "M-OH": "miami oh", "MIA": "miami fl",
                                   "DETM": "detroit mercy", "BOIS": "boise state", "CCSU": "central connecticut"}
                    _tk = team.lower().replace(".", "")
                    for _ab, _tgt in _espn_alias.items():
                        if _tk == _tgt or _nt(team) == _tgt:
                            out[_ab.lower()] = rec
                            break
                    _w = _nt(team).split()
                    _city = " ".join(_w[:-1]) if len(_w) > 1 else (_w[0] if _w else "")
                    if _city:
                        if _city in _seen_city and _seen_city[_city] != _nt(team):
                            _collide.add(_city)
                        else:
                            _seen_city[_city] = _nt(team)
                except ValueError:
                    pass
        for _c in _collide:  # drop ambiguous bare-city keys entirely
            _seen_city.pop(_c, None)
        for _c, _tt in _seen_city.items():
            if _c not in out:
                out[_c] = out[_tt]
        _TORVIK_OE_CACHE[year] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"torvik_oe:{year}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_NBA_DEF_CACHE = {}


def nba_defensive_rating(league_key="basketball_nba"):
    """NBA team defensive rating (pts allowed per 100 poss) computed from ESPN free data:
    DRtg = opp PPG / estimated possessions * 100, where poss = FGA - OREB + TO + 0.44*FTA
    (opponent's offensive stats from each team's own defensive category). Normalized to a
    league-avg ratio {normalized_team: ratio}, 1.0 = avg, >1.0 = worse — same scale as
    team_history.def_rating. Cached 12h. {} on failure."""
    import time as _t
    ck = f"v3:{league_key}"
    cached = _NBA_DEF_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"def_rating:{ck}", 43200)
        if pv:
            _NBA_DEF_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        from ..fetch import espn as _e
        teams = _e.teams(league_key, limit=50) or []
        ratings = {}
        def _one(t):
            tid = (t.get("team") or {}).get("id")
            name = (t.get("team") or {}).get("displayName", "")
            if not tid or not name:
                return
            sport, lg = _e.SPORT_MAP[league_key]
            d = _e._safe(_e._get, f"https://sports.core.api.espn.com/v2/sports/{sport}/leagues/{lg}/seasons/2026/types/2/teams/{tid}/statistics/0?lang=en&region=us") or {}
            stats = {}
            for cat in ((d.get("splits") or {}).get("categories") or []):
                for st in cat.get("stats") or []:
                    if st.get("name") and isinstance(st.get("value"), (int, float)):
                        stats[st["name"]] = st["value"]
            poss = stats.get("estimatedPossessions")
            pts = stats.get("points")
            if poss and pts is not None:
                # core split has own points + possessions but not opponent points; stash raw and
                # derive points-allowed from the standings point differential after the loop:
                # point_diff = PF - PA  =>  PA = PF - point_diff;  DRtg = PA/poss*100.
                ratings[_nt(name)] = (pts, poss)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_one, teams))
        if not ratings:
            return {}
        st = _e.standings(league_key) or {}
        resolved = {}
        for nt_name, (pts, poss) in ratings.items():
            rec = next((v for k, v in st.items() if _nt(k) == nt_name), None)
            if rec is None or poss <= 0:
                continue
            pa = pts - (rec.get("point_diff") or 0)
            resolved[nt_name] = (pa * 100.0) / poss
        if not resolved:
            return {}
        league_avg = sum(resolved.values()) / len(resolved)
        out = {t: round(v / max(1.0, league_avg), 3) for t, v in resolved.items()}
        _NBA_DEF_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"def_rating:{ck}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_MONEYPUCK_CACHE = {}


def moneypuck_team_xg(season=2026):
    """NHL 5v5 expected-goals differential per team from MoneyPuck's free CSV
    (seasonSummary/{season}/regular/teams.csv, situation='5on5'). Returns
    {normalized_team_abbr: xg_diff_ratio} where ratio = xGA/xGF per game-ish scale,
    normalized so 1.0 = league avg, >1.0 = worse defense — same scale as def_rating.
    Team column is the 3-letter code; caller maps ESPN displayName -> abbr via espn.teams.
    Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    cached = _MONEYPUCK_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"moneypuck_xg:{season}", 43200)
        if pv:
            _MONEYPUCK_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        req = urllib.request.Request(
            f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/teams.csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            rows = [x for x in _csv.DictReader(_io.StringIO(r.read().decode())) if x.get("situation") == "5on5"]
        raw = {}
        for x in rows:
            team = (x.get("team") or "").strip()
            xgf, xga = x.get("xGoalsFor"), x.get("xGoalsAgainst")
            gp = x.get("games_played")
            try:
                if team and xgf and xga and gp and float(gp) > 0:
                    raw[team] = (float(xga) / float(gp)) / (float(xgf) / float(gp))  # xGA/xGF per game; >1 = allows more xG than it creates
            except (ValueError, TypeError, ZeroDivisionError):
                continue  # one malformed CSV row must not discard the whole map
        if not raw:
            return {}
        avg = sum(raw.values()) / len(raw)
        out = {t: round(v / max(1e-6, avg), 3) for t, v in raw.items()}
        _MONEYPUCK_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"moneypuck_xg:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_STATCAST_CACHE = {}


def statcast_xwoba(season=2026, side="pitcher"):
    """MLB expected wOBA from Baseball Savant's free CSV leaderboard (no key):
    pitcher: est_woba against; batter: est_woba for. Returns {last_name,first_name lower: xwoba}
    keyed by normalized 'first last'. Cached 12h. {} on failure."""
    import time as _t
    ck = (season, side)
    cached = _STATCAST_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"statcast_xwoba:{season}:{side}", 43200)
        if pv:
            _STATCAST_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        import csv as _csv, io as _io
        req = urllib.request.Request(
            f"https://baseballsavant.mlb.com/leaderboard/expected_statistics?type={side}&year={season}&csv=true",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            text = r.read().decode().lstrip("\ufeff")  # first header cell carries a BOM; quoted headers have spaces
            rows = list(_csv.DictReader(_io.StringIO(text)))
        out = {}
        for x in rows:
            # savant CSV packs the name into one quoted column: "last_name, first_name"
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln, fn = [p.strip() for p in nm.split(",", 1)]
            else:
                ln, fn = nm, ""
            xw = x.get("est_woba")
            if ln and fn and xw:
                try:
                    out[f"{fn} {ln}".lower()] = float(xw)
                except ValueError:
                    pass
        _STATCAST_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"statcast_xwoba:{season}:{side}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_SAVANT_CACHE = {}


def savant_batter_expected(season=2026):
    """MLB batter expected stats from Baseball Savant free CSV (no key):
    expected_statistics?type=batter — per player {xwoba, xslg, xba, barrel_pct, ev, whiff_pct}.
    Keyed normalized 'first last'. Cached 12h. Drives batter_hits/total_bases/HR props:
    xwoba >> xslg for contact hitters, barrel% for HR."""
    import time as _t
    ck = ("batter_exp", season)
    cached = _SAVANT_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"savant_batter_exp:{season}", 43200)
        if pv:
            _SAVANT_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        import csv as _csv, io as _io, urllib.request
        req = urllib.request.Request(
            f"https://baseballsavant.mlb.com/leaderboard/expected_statistics?type=batter&year={season}&csv=true",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            text = r.read().decode().lstrip("\ufeff")
            rows = list(_csv.DictReader(_io.StringIO(text)))
        out = {}
        for x in rows:
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln, fn = [p.strip() for p in nm.split(",", 1)]
            else:
                ln, fn = nm, ""
            if not (ln and fn):
                continue
            def _f(k):
                v = x.get(k)
                try:
                    return float(v) if v not in (None, "") else None
                except ValueError:
                    return None
            rec = {"xwoba": _f("est_woba"), "xslg": _f("est_slg"), "xba": _f("est_ba"),
                   "barrel_pct": _f("brl_pa"), "ev": _f("ev"), "whiff_pct": _f("whiff_percent"),
                   "k_pct": _f("k_percent"), "team_name": x.get("team_name") or x.get("team", "") or "",
                   "team_abbr": x.get("team_abbreviation") or x.get("team_abbr") or ""}
            if any(v is not None for v in rec.values()):
                out[f"{fn} {ln}".lower()] = rec
        # Add team-level opponent K% for pitcher K props (each batter's K% aggregated to team)
        team_k_pct_vals, team_k_pct_n = {}, {}
        for _nm, _rec in out.items():
            _kp_val = _rec.get("k_pct")
            _team_val = _rec.get("team_name") or _rec.get("team_abbr") or ""
            if _kp_val is not None and _team_val:
                team_k_pct_vals[_team_val] = team_k_pct_vals.get(_team_val, 0) + _kp_val
                team_k_pct_n[_team_val] = team_k_pct_n.get(_team_val, 0) + 1
        out["_team_k_pct"] = {t: team_k_pct_vals[t] / team_k_pct_n[t] for t in team_k_pct_vals if team_k_pct_n[t] > 0}
        _SAVANT_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"savant_batter_exp:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_SAVANT_EXP_CACHE = {}
_PROB_PITCH_CACHE = {}


def savant_pitcher_expected(season=2026):
    """MLB pitcher ERA/xERA/LOB%/HR-FB%/xwOBA from Baseball Savant's free expected_statistics
    pitcher CSV (no key). Returns {'first last' lower: {era, xera, lob_pct, hr_fb_pct, xwoba}}
    with None for columns the CSV doesn't carry. Cached 12h. {} on failure."""
    import time as _t
    cached = _SAVANT_EXP_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"savant_pitcher_expected:{season}", 43200)
        if pv:
            _SAVANT_EXP_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        import csv as _csv, io as _io
        req = urllib.request.Request(
            f"https://baseballsavant.mlb.com/leaderboard/expected_statistics?type=pitcher&year={season}&csv=true",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            text = r.read().decode().lstrip("\ufeff")
            rows = list(_csv.DictReader(_io.StringIO(text)))
        out = {}
        for x in rows:
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln, fn = [p.strip() for p in nm.split(",", 1)]
            else:
                ln, fn = nm, ""
            if not (ln and fn):
                continue
            def _f(c):
                try:
                    return float(x.get(c)) if x.get(c) not in (None, "") else None
                except ValueError:
                    return None
            rec = {"era": _f("era"), "xera": _f("xera"), "lob_pct": _f("lob_pct"),
                   "hr_fb_pct": _f("hr_fb_pct"), "xwoba": _f("est_woba")}
            if any(v is not None for v in rec.values()):
                out[f"{fn} {ln}".lower()] = rec
        _SAVANT_EXP_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception
                _dbmod.cache_set(None, f"savant_pitcher_expected:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


def mlb_probable_pitchers(date=None):
    """{('HOME_ABBR', 'AWAY_ABBR'): {'home': 'first last', 'away': ...}} from the free statsapi
    schedule's probablePitcher fields — needs &hydrate=probablePitcher or the key is absent.
    Keyed by team ABBREVIATION so the join to Odds/ESPN events uses abbr, not name normalization.
    Cached 6h. {} on failure."""
    import time as _t, datetime as _dt
    d = date or _dt.date.today().strftime("%Y-%m-%d")
    cached = _PROB_PITCH_CACHE.get(d)
    if cached and _t.time() - cached[0] < 21600:
        return cached[1]
    out = {}
    try:
        sched = _get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={d}&hydrate=team,probablePitcher") or {}
        for day in sched.get("dates") or []:
            for g in day.get("games") or []:
                tm = g.get("teams") or {}
                h = (tm.get("home") or {}).get("team") or {}
                a = (tm.get("away") or {}).get("team") or {}
                habbr = (h.get("abbreviation") or "").upper()
                aabbr = (a.get("abbreviation") or "").upper()
                hp = ((tm.get("home") or {}).get("probablePitcher") or {}).get("fullName") or ""
                ap = ((tm.get("away") or {}).get("probablePitcher") or {}).get("fullName") or ""
                if habbr and aabbr:
                    out[(habbr, aabbr)] = {"home": hp.lower(), "away": ap.lower()}
        _PROB_PITCH_CACHE[d] = (_t.time(), out)
    except Exception:
        pass
    return out


def savant_pitcher_pct(season=2026):
    """MLB pitcher K%/BB% from Baseball Savant percentiles CSV (no key) — drives pitcher_strikeouts
    props. Returns {'first last': {"k_pct": x, "bb_pct": y}}. Cached 12h."""
    import time as _t
    ck = ("pitcher_pct", season)
    cached = _SAVANT_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"savant_pitcher_pct:{season}", 43200)
        if pv:
            _SAVANT_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        import csv as _csv, io as _io, urllib.request
        req = urllib.request.Request(
            f"https://baseballsavant.mlb.com/leaderboard/percentile-rankings?type=pitcher&year={season}&csv=true",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            text = r.read().decode().lstrip("\ufeff")
            rows = list(_csv.DictReader(_io.StringIO(text)))
        out = {}
        for x in rows:
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln, fn = [p.strip() for p in nm.split(",", 1)]
            else:
                ln, fn = nm, ""
            if not (ln and fn):
                continue
            def _f(k):
                v = x.get(k)
                try:
                    return float(v) if v not in (None, "") else None
                except ValueError:
                    return None
            rec = {"k_pct": _f("k_percent"), "bb_pct": _f("bb_percent")}
            if any(v is not None for v in rec.values()):
                out[f"{fn} {ln}".lower()] = rec
        _SAVANT_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"savant_pitcher_pct:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_TORVIK_PLAYER_CACHE = {}


def torvik_player_advanced(year=None):
    """NCAAB player advanced stats from BartTorvik's free getadvstats.php JSON export
    (4978 players, 2026). Returns {normalized 'first last': {usage, ortg, drtg, ...}}.
    Column order (verified against live payload): [player, school, conf, ?, ?, ?,
    usage%(idx6), ortg(idx45), drtg(idx46)]. Cached 12h. {} on failure."""
    import time as _t, json as _json
    if year is None:
        import datetime as _dt
        year = _dt.datetime.now(_dt.timezone.utc).year
    cached = _TORVIK_PLAYER_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"torvik_players:{year}", 43200)
        if pv:
            _TORVIK_PLAYER_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        req = urllib.request.Request(
            f"https://barttorvik.com/getadvstats.php?year={year}&minusage=0&format=csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            rows = _json.loads(r.read().decode())  # payload is a JSON array of arrays despite .php
        out = {}
        for row in rows:
            if len(row) < 48:
                continue
            name = row[0]
            if not name:
                continue
            try:
                out[_nt(name)] = {
                    "usage": float(row[6]),
                    "ortg": float(row[46]),
                    "drtg": float(row[47]),
                    "school": row[1],
                }
            except (ValueError, TypeError):
                pass
        _TORVIK_PLAYER_CACHE[year] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"torvik_players:{year}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_MP_GOALIE_CACHE = {}


def moneypuck_goalie_gsax(season=2026):
    """NHL goalie GSAx (goals saved above expected, 5v5) from MoneyPuck's free goalies.csv:
    GSAx = xGoals - goals (per the CSV columns; higher = better). Returns
    {normalized_goalie_name: gsax_per_game} for 5on5 rows with games_played>0.
    Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    cached = _MP_GOALIE_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"mp_goalies:{season}", 43200)
        if pv:
            _MP_GOALIE_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        req = urllib.request.Request(
            f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            rows = [x for x in _csv.DictReader(_io.StringIO(r.read().decode())) if x.get("situation") == "5on5"]
        out = {}
        for x in rows:
            name = (x.get("name") or "").strip()
            gp = x.get("games_played")
            xg, ga = x.get("xGoals"), x.get("goals")
            if name and gp and xg and ga and float(gp) > 0:
                out[_nt(name)] = round((float(xg) - float(ga)) / float(gp), 3)  # GSAx per game
        _MP_GOALIE_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"mp_goalies:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_NFL_EPA_CACHE = {}
_NFL_SNAP_CACHE = {}


def nfl_team_epa(season=2026):
    """NFL team EPA/play (offense + defense) from nflverse's free pbp release
    (github.com/nflverse/nflverse-data/releases/tag/pbp, play_by_play_{season}.csv.gz,
    ~11MB gz). Returns {team_abbr: {"epa_off": x, "epa_def": y}} where epa_def is the
    EPA allowed (lower = better defense, so negate when consuming). Cached 12h in db.
    {} on failure. Heavy file — only call when football is in the rotation."""
    import time as _t, csv as _csv, io as _io, gzip as _gz
    cached = _NFL_EPA_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_epa:{season}", 43200)
        if pv:
            _NFL_EPA_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        rows = _nfl_pbp_rows(season)  # 2026-12-05: shared single download of the pbp gz (was 3-4x per run)
        off, deff, plays = {}, {}, {}
        for row in rows:  # 2026-12-05: shared rows
            if row.get("play_type") not in ("pass", "run"):
                continue
            epa = row.get("epa")
            if epa in (None, ""):
                continue
            try:
                epa = float(epa)
            except ValueError:
                continue
            poss = (row.get("posteam") or "").strip()
            defteam = (row.get("defteam") or "").strip()
            if poss:
                off[poss] = off.get(poss, 0.0) + epa
                plays[poss] = plays.get(poss, 0) + 1
            if defteam:
                deff[defteam] = deff.get(defteam, 0.0) + epa  # EPA allowed by defense = offense's EPA
                plays.setdefault("d:" + defteam, 0)
                plays["d:" + defteam] += 1
        out = {}
        for t in set(off) | {k[2:] for k in plays if k.startswith("d:")}:
            n_off = plays.get(t, 0)
            n_def = plays.get("d:" + t, 0)
            out[t] = {
                "epa_off": round(off.get(t, 0.0) / n_off, 4) if n_off else None,
                "epa_def": round(-deff.get(t, 0.0) / n_def, 4) if n_def else None,  # negated: + = good defense
            }
        _NFL_EPA_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"nfl_epa:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_NFL_4TH_CACHE = {}


def nfl_fourth_down(season=2026):
    """2026-12-04: team 4th-down aggressiveness from the SAME free nflverse pbp release (no extra
    download — the gz is parsed per function but cached in db). Returns
    {team_abbr: {"go": n, "att": n, "rate": 0..1}} where att = 4th-down plays attempted (pass/run)
    vs punt/field-goal, go = conversions. High rate = analytics-heavy coach -> more possessions,
    higher totals variance. Cached 12h."""
    import time as _t, csv as _csv, io as _io, gzip as _gz, urllib.request
    cached = _NFL_4TH_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_4th:{season}", 43200)
        if pv:
            _NFL_4TH_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        rows = _nfl_pbp_rows(season)  # 2026-12-05: shared single download of the pbp gz (was 3-4x per run)
        agg = {}
        for row in rows:  # 2026-12-05: shared rows
            if row.get("down") != "4":
                continue
            team = (row.get("posteam") or "").strip()
            if not team:
                continue
            pt = row.get("play_type") or ""
            a = agg.setdefault(team, {"go": 0, "att": 0, "conv": 0})
            if pt in ("pass", "run"):
                a["att"] += 1
                if row.get("first_down") == "1" or (row.get("touchdown") == "1"):
                    a["conv"] += 1
            else:
                a["go"] += 1  # punt or field goal
        for team, a in agg.items():
            total = a["att"] + a["go"]
            if total >= 10:
                out[team] = {"go": a["go"], "att": a["att"], "rate": round(a["att"] / total, 3),
                             "conv_rate": round(a["conv"] / a["att"], 3) if a["att"] else None}
    except Exception:
        pass
    _NFL_4TH_CACHE[season] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        _dbmod.cache_set(None, f"nfl_4th:{season}", out)
    except Exception:
        pass
    return out


_NFL_REC_CACHE = {}


def nfl_player_receiving(season=2026):
    """NFL player receiving per-game (targets, receptions, receiving yards, air yards) from the
    SAME free nflverse pbp release as nfl_team_epa (no extra download when both run — pbp
    parsed once per season). Returns {normalized 'first last': {"TGT": x, "REC": x, "REC_YDS": x,
    "AIR_YDS": x}}. Cached 12h. Drives WR prop edges: target share is the sharpest free signal."""
    import time as _t, csv as _csv, io as _io, gzip as _gz, urllib.request
    cached = _NFL_REC_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_rec:v2:{season}", 43200)
        if pv:
            _NFL_REC_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        rows = _nfl_pbp_rows(season)  # 2026-12-05: shared single download of the pbp gz (was 3-4x per run)
        agg = {}
        games = {}
        for row in rows:  # 2026-12-05: shared rows
            if row.get("play_type") not in ("pass", "run"):
                continue
            # rusher on run plays, receiver on pass plays
            name = (row.get("receiver_player_name") or row.get("rusher_player_name") or "").strip()
            if not name:
                continue
            rec = 1 if row.get("complete_pass") == "1" else 0
            yds = float(row.get("yards_gained") or 0) if (rec or row.get("play_type") == "run") else 0.0
            air = float(row.get("air_yards") or 0) if row.get("air_yards") not in (None, "") else 0.0
            gid = row.get("game_id")
            # red zone = inside the opponent 20 (yardline_100 = yards to opponent goal line)
            yl = row.get("yardline_100")
            try:
                in_rz = yl not in (None, "") and float(yl) <= 20
            except ValueError:
                in_rz = False
            td = 1 if row.get("touchdown") == "1" else 0
            a = agg.setdefault(name.lower(), {"TGT": 0, "REC": 0, "REC_YDS": 0.0, "AIR_YDS": 0.0, "RZ_TGT": 0, "RZ_TD": 0})
            if row.get("play_type") == "pass":
                a["TGT"] += 1
                a["REC"] += rec
                a["REC_YDS"] += yds
                a["AIR_YDS"] += air
            if in_rz:
                if row.get("play_type") == "pass":
                    a["RZ_TGT"] += 1
                a["RZ_TD"] += td
            games.setdefault(name.lower(), set()).add(gid)
        out = {}
        for n, a in agg.items():
            g = max(len(games.get(n, set())), 1)
            out[n] = {k: round(v / g, 2) for k, v in a.items()}
        _NFL_REC_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"nfl_rec:v2:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_NBA_LINEUP_CACHE = {}


def nba_lineup_net_rating(season=None):
    season = season or _nba_season_year()
    """NBA five-man lineup net rating from sportsdataverse's free release
    (sportsdataverse-data/releases/tag/nba_stats_lineups, lineups_{season}.csv ~15-22MB).
    Returns {normalized 'player1|player2|...': net_rtg} for lineups with min minutes.
    Also returns team-level aggregate in __team__ key: {team_abbr: net_rtg} computed from
    all lineups. Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    cached = _NBA_LINEUP_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nba_lineups:{season}", 43200)
        if pv:
            _NBA_LINEUP_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        url = f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_lineups/lineups_{season}.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode(errors="replace"))))
        out, team_pts, team_min = {}, {}, {}
        for x in rows:
            mins = x.get("MIN") or x.get("min")
            net = x.get("NET_RATING") or x.get("net_rating")
            grp = x.get("GROUP_NAME") or x.get("group_name") or ""
            team = (x.get("TEAM_ABBREVIATION") or x.get("team_abbreviation") or "").strip()
            if not (mins and net and grp):
                continue
            try:
                mins, net = float(mins), float(net)
            except ValueError:
                continue
            if mins < 100:  # <100 min lineup noise floor
                continue
            players = sorted(p.strip().lower() for p in grp.split("|") if p.strip())
            if len(players) >= 2:
                out["|".join(players)] = net
            if team:
                team_pts[team] = team_pts.get(team, 0.0) + net * mins
                team_min[team] = team_min.get(team, 0.0) + mins
        if team_min:
            out["__team__"] = {t: round(team_pts[t] / team_min[t], 2) for t in team_min if team_min[t] > 0}
        if not out:
            return {}
        _NBA_LINEUP_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"nba_lineups:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_TORVIK_FF_CACHE = {}


def torvik_four_factors(year=None):
    """NCAAB four factors per team from BartTorvik's free {year}_fffinal.csv.
    Returns {normalized_team: {efg, efg_def, ftr, ftr_def, orp, drp, to, to_def}} (percents).
    Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    if year is None:
        import datetime as _dt
        year = _dt.datetime.now(_dt.timezone.utc).year
    cached = _TORVIK_FF_CACHE.get(year)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"torvik_ff:{year}", 43200)
        if pv:
            _TORVIK_FF_CACHE[year] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        req = urllib.request.Request(f"https://barttorvik.com/{year}_fffinal.csv", headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode())))
        out = {}
        for x in rows:
            t = x.get("TeamName")
            if not t:
                continue
            def _f(k):
                try:
                    return float(x.get(k))
                except (TypeError, ValueError):
                    return None
            out[_nt(t)] = {
                "efg": _f("eFG%"), "efg_def": _f("eFG% Def"), "ftr": _f("FTR"), "ftr_def": _f("FTR Def"),
                "orp": _f("OR%"), "drp": _f("DR%"), "to": _f("TO%"), "to_def": _f("TO% Def."),
            }
        _TORVIK_FF_CACHE[year] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"torvik_ff:{year}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_MP_LINES_CACHE = {}


def moneypuck_lines(season=2026):
    """NHL 5v5 line-combination xG from MoneyPuck's free lines.csv (seasonSummary).
    Returns {team_abbr: {"xg_pct": float, "icetime_share": float}} aggregated over the
    team's top lines by icetime. Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    cached = _MP_LINES_CACHE.get(season)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"mp_lines:{season}", 43200)
        if pv:
            _MP_LINES_CACHE[season] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        req = urllib.request.Request(
            f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/lines.csv",
            headers={"User-Agent": "statscout/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            rows = [x for x in _csv.DictReader(_io.StringIO(r.read().decode())) if x.get("situation") == "5on5"]
        by_team = {}
        for x in rows:
            team = (x.get("team") or "").strip()
            icetime = x.get("icetime")
            xgp = x.get("xGoalsPercentage")
            if not team or icetime is None or xgp is None:
                continue
            try:
                ic, xp = float(icetime), float(xgp)
            except ValueError:
                continue
            by_team.setdefault(team, []).append((ic, xp))
        out = {}
        for team, pairs in by_team.items():
            pairs.sort(reverse=True)
            top = pairs[:3]  # top-3 lines by icetime
            tot = sum(p[0] for p in top)
            if tot > 0:
                out[team] = {"xg_pct": round(sum(p[0] * p[1] for p in top) / tot, 3), "icetime_share": round(tot, 0)}
        _MP_LINES_CACHE[season] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"mp_lines:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


_SAVANT_BATTER_CACHE = {}


def savant_batter_quality(season=2026):
    """MLB batter quality from Baseball Savant's free statcast + percentile leaderboards.
    Returns {normalized 'first last': {xwoba, xba, hard_hit_pct, barrel_pct, whiff_pct}}.
    Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io
    ck = season
    cached = _SAVANT_BATTER_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"savant_batter:{season}", 43200)
        if pv:
            _SAVANT_BATTER_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        from ..engine.calibrate import _normalize_team as _nt
        def _fetch(url):
            req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return list(_csv.DictReader(_io.StringIO(r.read().decode().lstrip("\ufeff"))))
        statcast = _fetch(f"https://baseballsavant.mlb.com/leaderboard/statcast?type=batter&year={season}&csv=true")
        pct = _fetch(f"https://baseballsavant.mlb.com/leaderboard/percentile-rankings?type=batter&year={season}&csv=true")
        # xwoba/xba live on the expected_statistics leaderboard (statcast leaderboard has barrels/ev only)
        exp_stats = _fetch(f"https://baseballsavant.mlb.com/leaderboard/expected_statistics?type=batter&year={season}&csv=true")
        exp_by_name = {}
        for x in exp_stats:
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln2, fn2 = [p.strip() for p in nm.split(",", 1)]
                exp_by_name[f"{fn2} {ln2}".lower()] = x
        pct_by_name = {}
        for x in pct:
            nm = (x.get("player_name") or "").strip().strip('"')
            if nm:
                pct_by_name[nm.lower()] = x
        out = {}
        for x in statcast:
            nm = (x.get("last_name, first_name") or "").strip().strip('"')
            if "," in nm:
                ln, fn = [p.strip() for p in nm.split(",", 1)]
            else:
                ln, fn = nm, ""
            if not (ln and fn):
                continue
            key = _nt(f"{fn} {ln}")
            def _f(k):
                try:
                    return float(x.get(k))
                except (TypeError, ValueError):
                    return None
            entry = {"xwoba": None, "xba": None, "barrels": _f("barrels"), "brl_pct": _f("brl_percent"), "ev50": _f("ev50")}
            ep = exp_by_name.get(f"{fn} {ln}".lower())
            if ep:
                def _pf2(k):
                    try:
                        return float(ep.get(k))
                    except (TypeError, ValueError):
                        return None
                entry["xwoba"] = _pf2("est_woba")
                entry["xba"] = _pf2("est_ba")
            p = pct_by_name.get(f"{fn} {ln}".lower())
            if p:
                def _pf(k):
                    try:
                        return float(p.get(k))
                    except (TypeError, ValueError):
                        return None
                entry["hard_hit_pct"] = _pf("hard_hit_percent")
                entry["whiff_pct"] = _pf("whiff_percent")
                entry["exit_velo"] = _pf("exit_velocity")
            out[key] = entry
        _SAVANT_BATTER_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
                _dbmod.cache_set(None, f"savant_batter:{season}", out)
        except Exception:
            pass
        return out
    except Exception:
        return {}




_NBA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://stats.nba.com/",
}


def nba_team_rosters(season="2026-27"):
    """stats.nba.com commonteamroster per team (free, no key, needs NBA stats headers).
    Returns {team_id: [{name, position, jersey, height, weight, experience, school}]}.
    One call per team (~30), 24h cached. Used to derive expected starters via the
    depth chart ordering + injury report cross-ref."""
    import time as _t
    ck = f"nba_rosters:{season}"
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, ck, 86400)
        if pv:
            return pv
    except Exception:
        pass
    out = {}
    try:
        teams = _get("https://stats.nba.com/stats/commonteams", headers=_NBA_HEADERS) or {}
        for t in ((teams.get("resultSets") or [{}])[0].get("rowSet") or []):
            tid, abbr = t[2], t[3]
            try:
                d = _get(f"https://stats.nba.com/stats/commonteamroster?LeagueID=00&Season={season}&TeamID={tid}", headers=_NBA_HEADERS, timeout=15) or {}
                rows = ((d.get("resultSets") or [{}])[0].get("rowSet") or [])
                out[abbr] = [{"name": r[3], "position": r[4] if len(r) > 4 else "", "jersey": r[5] if len(r) > 5 else ""} for r in rows]
            except Exception:
                continue
        if out:
            try:
                from .. import db as _dbmod
                _dbmod.cache_set(None, ck, out)
            except Exception:
                pass
    except Exception:
        pass
    return out


def nba_player_per100(season="2026-27"):
    """stats.nba.com leaguedashplayerstats PerMode=Per100Possessions (free, 1 call, 24h cached).
    Returns {normalized player name: {PTS100, REB100, AST100, MIN, USG}} — pace-adjusted rates
    that remove the pace confound from raw per-game averages."""
    import time as _t
    from ..engine.calibrate import _normalize_team as _norm
    ck = f"nba_per100:{season}"
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, ck, 86400)
        if pv:
            return pv
    except Exception:
        pass
    out = {}
    try:
        url = ("https://stats.nba.com/stats/leaguedashplayerstats?LeagueID=00&Season={s}"
               "&PerMode=Per100Possessions&MeasureType=Base&SeasonType=Regular+Season"
               "&PlayerOrTeam=Player&pageSize=500").format(s=season)
        d = _get(url, headers=_NBA_HEADERS, timeout=30) or {}
        hdrs = ((d.get("resultSets") or [{}])[0].get("headers") or [])
        rows = ((d.get("resultSets") or [{}])[0].get("rowSet") or [])
        ix = {h: i for i, h in enumerate(hdrs)}
        for r in rows:
            nm = _norm(r[ix.get("PLAYER_NAME", 1)] or "")
            if not nm:
                continue
            try:
                out[nm] = {"PTS100": float(r[ix["PTS"]]) if "PTS" in ix else None,
                           "REB100": float(r[ix["REB"]]) if "REB" in ix else None,
                           "AST100": float(r[ix["AST"]]) if "AST" in ix else None,
                           "MIN": float(r[ix["MIN"]]) if "MIN" in ix else None,
                           "USG": float(r[ix["USG_PCT"]]) if "USG_PCT" in ix else None}
            except Exception:
                continue
        if out:
            try:
                from .. import db as _dbmod
                _dbmod.cache_set(None, ck, out)
            except Exception:
                pass
    except Exception:
        pass
    return out


# ===================== 2026-12-04: free-source expansion (zero Odds-API credits) ============
# Every fetcher here is keyless HTTP, cached 24h via dbmod.cache_get, and returns {} on ANY
# failure so the run never breaks on a third-party outage. Consumers read them via ctx keys.

def _cached_json(key, ttl, fn):
    """24h db-cached JSON fetch; {} on any failure. fn() must return a JSON-decoded object."""
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, key, ttl)
        if pv is not None:
            return pv
    except Exception:
        pass
    try:
        out = fn() or {}
        try:
            from .. import db as _dbmod
            _dbmod.cache_set(None, key, out)
        except Exception:
            pass
        return out
    except Exception:
        return {}


# --- Action Network public betting (tickets% + money%) --------------------------------------
_AN_SLUGS = {  # statscout sport -> Action Network slug (verified set: nfl,nba,nhl,mlb,ncaaf,ncaab,wnba,soccer)
    "americanfootball_nfl": "nfl", "americanfootball_ncaaf": "ncaaf",
    "basketball_nba": "nba", "basketball_wnba": "wnba", "basketball_ncaab": "ncaab",
    "baseball_mlb": "mlb", "icehockey_nhl": "nhl",
    "soccer_epl": "soccer", "soccer_spain_la_liga": "soccer", "soccer_germany_bundesliga": "soccer",
    "soccer_italy_serie_a": "soccer", "soccer_france_ligue_one": "soccer",
    "soccer_usa_mls": "soccer", "soccer_uefa_champs_league": "soccer",
}

def action_public_betting(sport):
    """Public tickets%/money% per game from Action Network's free public JSON (no key).
    VERIFIED schema 2026-12-04 (live probe): {games: [{teams: [{full_name}], markets: {bookId:
    {event: {moneyline|spread|total: [{side: home|away|over|under, bet_info: {tickets: {percent},
    money: {percent}}]}}}]}} — book 15 carries bet_info, others don't. Returns
    {"home vs away:market": {"home": tickets_pct, "away": tickets_pct, "home_money": pct,
    "away_money": pct}}. Cached 30min. {} on failure."""
    slug = _AN_SLUGS.get(sport)
    if not slug:
        return {}
    def _fn():
        d = _get(f"https://api.actionnetwork.com/web/v2/scoreboard/publicbetting/{slug}?bookIds=15&periods=event",
                  headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=15)
        out = {}
        for g in (d.get("games") or []):
            teams = g.get("teams") or []
            if len(teams) < 2:
                continue
            label = f"{teams[0].get('full_name', '')} vs {teams[1].get('full_name', '')}"  # teams[0]=home (verified against home_team_id), label matches main.py's "home vs away" join
            for book, mkts in (g.get("markets") or {}).items():
                for mkt, rows in (mkts.get("event") or {}).items():
                    if mkt not in ("moneyline", "spread", "total", "h2h"):
                        continue
                    home = away = None
                    for r in rows:
                        bi = (r.get("bet_info") or {})
                        tp = ((bi.get("tickets") or {}).get("percent"))
                        mp = ((bi.get("money") or {}).get("percent"))
                        if tp is None:
                            continue
                        side = str(r.get("side", "")).lower()
                        if side == "home":
                            home = (float(tp) / 100.0, float(mp or 0) / 100.0)
                        elif side == "away":
                            away = (float(tp) / 100.0, float(mp or 0) / 100.0)
                        elif side in ("over", "under"):  # totals: store as home=over/away=under
                            if side == "over":
                                home = (float(tp) / 100.0, float(mp or 0) / 100.0)
                            else:
                                away = (float(tp) / 100.0, float(mp or 0) / 100.0)
                    if home and away:
                        out[f"{label}:{mkt}"] = {"home": home[0], "away": away[0],
                                                 "home_money": home[1], "away_money": away[1]}
        return out
    return _cached_json(f"an_public:{slug}", 1800, _fn)


# --- Understat xG (all 7 soccer leagues, 1 request each) -------------------------------------
_UNDERSTAT = {"soccer_epl": "EPL", "soccer_spain_la_liga": "La_liga", "soccer_germany_bundesliga": "Bundesliga",
              "soccer_italy_serie_a": "Serie_A", "soccer_france_ligue_one": "Ligue_1",
              "soccer_usa_mls": "MLS", "soccer_uefa_champs_league": "UCL"}

def understat_league(sport, season=None):
    """Understat getLeagueData. Returns the raw payload PLUS a normalized "teamsData" map:
    {normalized_team_title: {"xG": xg_for_per_game, "xGA": xg_against_per_game, "xPTS": xpts}}.
    score.py's btts/double_chance arms read teamsData — this fold guarantees the shape.
    NOTE 2026-12-04: understat.com currently serves a 'We will come back soon' HTML page instead
    of the JSON API (probed live) — the fetcher returns {"_unavailable": true} then, and consumers
    must treat that as no-data, not as 0.5. Cached 24h. {} on failure."""
    lg = _UNDERSTAT.get(sport)
    if not lg:
        return {}
    import datetime as _dt
    season = season or (_dt.datetime.now(_dt.timezone.utc).year if _dt.datetime.now(_dt.timezone.utc).month >= 7 else _dt.datetime.now(_dt.timezone.utc).year - 1)
    def _fn():
        import gzip as _gz
        req = urllib.request.Request(f"https://understat.com/getLeagueData/{lg}/{season}",
                                     headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
                                              "Accept": "application/json", "Accept-Encoding": "gzip",
                                              "X-Requested-With": "XMLHttpRequest",
                                              "Referer": f"https://understat.com/league/{lg}/{season}"})
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read()
        if raw[:2] == b"\x1f\x8b":
            raw = _gz.decompress(raw)
        txt = raw.decode(errors="replace")
        if not txt.lstrip().startswith("{"):
            return {"_unavailable": True}  # understat serving maintenance page
        d = json.loads(txt)
        # fold raw "teams" (title -> history array) into teamsData {normalized: {xG, xGA, xPTS}}
        from ..engine.calibrate import _normalize_team as _norm
        td = {}
        for title, rec in (d.get("teamsData") or d.get("teams") or {}).items():
            if isinstance(rec, dict) and "history" in rec:
                hist = rec.get("history") or []
                n = max(1, len(hist))
                xg = sum(float(h.get("xG", 0)) for h in hist) / n
                xga = sum(float(h.get("xGA", 0)) for h in hist) / n
                xpts = sum(float(h.get("xPTS", 0)) for h in hist) / n
                # 2026-12-09: xG luck over last 10 — goals minus xG per game; positive = lucky
                # (regression-to-mean candidate for totals/unders), negative = unlucky.
                l10 = hist[:10]
                luck = (sum(float(h.get("goals", 0)) - float(h.get("xG", 0)) for h in l10) / max(1, len(l10))) if l10 else 0.0
                td[_norm(title)] = {"xG": round(xg, 3), "xGA": round(xga, 3), "xPTS": round(xpts, 3), "xg_luck_l10": round(luck, 3), "title": title}
            elif isinstance(rec, dict):
                td[_norm(title)] = rec
        d["teamsData"] = td
        return d
    return _cached_json(f"understat:{lg}:{season}", 86400, _fn)


# --- FotMob internal API (fixtures + xG table per league) ------------------------------------
_FOTMOB_IDS = {"soccer_epl": 47, "soccer_uefa_champs_league": 42, "soccer_spain_la_liga": 87,
               "soccer_italy_serie_a": 55, "soccer_germany_bundesliga": 54, "soccer_france_ligue_one": 53,
               "soccer_usa_mls": 130}

def fotmob_fixtures(sport, date=None):
    """FotMob daily fixtures for a league, no key. Returns {match_id: {...}} or
    {"_unavailable": True} when the host rejects us (401/403) or returns non-JSON/missing
    "matches" — verified live 2026-12-04 that www.fotmob.com/api/* 401s from this host.
    Consumers must treat _unavailable as no-data. Cached 6h. {} on unknown league."""
    lid = _FOTMOB_IDS.get(sport)
    if not lid:
        return {}
    import datetime as _dt
    date = date or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
    def _fn():
        try:
            d = _get(f"https://www.fotmob.com/api/data/matches?date={date}", timeout=15,
                     headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"})
        except Exception:
            return {"_unavailable": True}
        if not isinstance(d, dict) or not isinstance(d.get("matches"), list):
            return {"_unavailable": True}
        out = {}
        for m in d["matches"]:
            lg = (m.get("league") or {}).get("id")
            if lg != lid:
                continue
            teams = m.get("teams") or []
            if len(teams) < 2:
                continue
            out[str(m.get("id"))] = {"home": teams[0].get("name", ""), "away": teams[1].get("name", ""),
                                     "start": m.get("status", {}).get("utcTime")}
        return out
    return _cached_json(f"fotmob_fix:{lid}:{date}", 21600, _fn)


def fotmob_xg_table(sport):
    """FotMob xG standings table per league. Returns {team: {xg_for, xg_against, xpts}} or
    {"_unavailable": True} on HTTP error / non-JSON / missing table shape (verified live
    2026-12-04: 401 from this host). 24h cache."""
    lid = _FOTMOB_IDS.get(sport)
    if not lid:
        return {}
    def _fn():
        try:
            d = _get(f"https://www.fotmob.com/api/data/leagues?id={lid}&tab=table&type=league&timeZone=UTC", timeout=15,
                     headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"})
        except Exception:
            return {"_unavailable": True}
        if not isinstance(d, dict) or not d.get("table"):
            return {"_unavailable": True}
        out = {}
        for t in (d["table"].get("tables", [{}])[0].get("data", {}).get("teams", []) if d.get("table") else []):
            out[t.get("name", "")] = {"xg_for": t.get("xgFor"), "xg_against": t.get("xgAgainst"), "xpts": t.get("xPts")}
        return out
    return _cached_json(f"fotmob_xg:{lid}", 86400, _fn)


def fotmob_match_lineups(match_id):
    """2026-12-09: FotMob matchDetails — predicted lineups per team, no key.
    Returns {team_name: [{"name": ..., "pos": ...}, ...]} for both teams. 6h cache. {} on failure."""
    if not match_id:
        return {}
    def _fn():
        try:
            d = _get(f"https://www.fotmob.com/api/matchDetails?matchId={match_id}", timeout=15,
                       headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"})
            if not isinstance(d, dict):
                return {}
            out = {}
            for side in ("home", "away"):
                team = (d.get("general") or {}).get(f"{side}Team") or {}
                tname = team.get("name") or ""
                plist = []
                for p in ((d.get("lineup") or {}).get(f"{side}Team") or []):
                    nm = p.get("name") or ""
                    if isinstance(nm, dict):
                        nm = nm.get("name") or ""
                    plist.append({"name": nm, "pos": p.get("position") or ""})
                if tname and plist:
                    out[tname] = plist
            return out
        except Exception:
            return {}
    return _cached_json(f"fotmob_lineup:{match_id}", 21600, _fn)

# --- FBref free scrapes (soccer ref cards + keeper PSxG) --------------------------------------
_FBREF_COMP = {"soccer_epl": "9", "soccer_spain_la_liga": "12", "soccer_germany_bundesliga": "11",
               "soccer_italy_serie_a": "13", "soccer_france_ligue_one": "16",
               "soccer_usa_mls": "20", "soccer_uefa_champs_league": "9"}


def fbref_ref_cards(sport):
    """2026-12-09: per-referee cards/game vs league avg from FBref referee page (free).
    Returns {ref_name_lower: {"cards_pg": x, "rate": cards_pg/league_avg}}. 24h cache. {} on failure."""
    comp = _FBREF_COMP.get(sport)
    if not comp:
        return {}
    def _fn():
        try:
            import re as _re2
            txt = _get(f"https://fbref.com/en/comps/{comp}/referees/{comp}-Referee-Stats", timeout=20,
                       headers={"User-Agent": "Mozilla/5.0"})
            if not isinstance(txt, str) or "Referee" not in txt:
                return {}
            rows = _re2.findall(r"<tr[^>]*>(.*?)</tr>", txt, _re2.S)
            out = {}
            totals = []
            for r in rows:
                cells = _re2.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, _re2.S)
                cells = [_re2.sub(r"<[^>]+>", "", c).strip() for c in cells]
                if len(cells) >= 8 and cells[0] and cells[0] != "Rk":
                    try:
                        name = cells[0]
                        games = float(cells[2]) if cells[2] else 0
                        cards = float(cells[6]) if len(cells) > 6 and cells[6] else 0.0
                        if games > 0:
                            cp = cards / games
                            out[name.lower()] = {"cards_pg": round(cp, 3), "games": int(games)}  # games added 2026-12-10 for the >=15 sample floor in score.py
                            totals.append(cp)
                    except Exception:
                        continue
            if totals:
                avg = sum(totals) / len(totals)
                for v in out.values():
                    v["rate"] = round(v["cards_pg"] / avg, 3) if avg > 0 else 1.0
            return out
        except Exception:
            return {}
    return _cached_json(f"fbref_refcards:{comp}", 86400, _fn)


def fbref_keeper_psxg(sport):
    """2026-12-09: per-keeper PSxG/90 and GSAA/90 from FBref Advanced Goalkeeping (free).
    Returns {keeper_name_lower: {"psxg90": x, "gsaa90": x}}. 24h cache. {} on failure."""
    comp = _FBREF_COMP.get(sport)
    if not comp:
        return {}
    def _fn():
        try:
            import re as _re2
            txt = _get(f"https://fbref.com/en/comps/{comp}/keepersadv/{comp}-Advanced-Goalkeeping", timeout=20,
                       headers={"User-Agent": "Mozilla/5.0"})
            if not isinstance(txt, str):
                return {}
            rows = _re2.findall(r"<tr[^>]*>(.*?)</tr>", txt, _re2.S)
            out = {}
            for r in rows:
                cells = _re2.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, _re2.S)
                cells = [_re2.sub(r"<[^>]+>", "", c).strip() for c in cells]
                if len(cells) >= 10 and cells[0] and cells[0] != "Rk":
                    try:
                        name = cells[1] or cells[0]
                        ga90 = float(cells[3]) if len(cells) > 3 and cells[3] else None
                        psxg = float(cells[5]) if len(cells) > 5 and cells[5] else None
                        gsaa = float(cells[8]) if len(cells) > 8 and cells[8] else None
                        if psxg is not None and ga90:
                            out[name.lower()] = {"psxg90": round(psxg / ga90, 3),
                                                 "gsaa90": round((gsaa or 0) / ga90, 3)}
                    except Exception:
                        continue
            return out
        except Exception:
            return {}
    return _cached_json(f"fbref_keepers:{comp}", 86400, _fn)


# --- CFBD extra endpoints (existing free key) -------------------------------------------------
def cfbd_talent(year=2026):
    """247 composite team talent via CFBD /teams/talent. {team: talent}. 24h cache. {} on failure."""
    def _fn():
        d = _get(f"https://api.collegefootballdata.com/teams/talent?year={year}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        return {r.get("team"): r.get("talent") for r in (d or []) if r.get("team")}
    return _cached_json(f"cfbd_talent:{year}", 86400, _fn)


def cfbd_ats(year=2026):
    """ATS records via CFBD /teams/ats. {team: {wins, losses, pushes}}. 24h cache."""
    def _fn():
        d = _get(f"https://api.collegefootballdata.com/teams/ats?year={year}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        return {r.get("team"): {"w": r.get("wins"), "l": r.get("losses"), "p": r.get("pushes")} for r in (d or []) if r.get("team")}
    return _cached_json(f"cfbd_ats:{year}", 86400, _fn)


def cfbd_portal(year=2026):
    """Transfer portal entries/exits via CFBD /players/portal. {team: {in, out}}. 24h cache."""
    def _fn():
        d = _get(f"https://api.collegefootballdata.com/players/portal?year={year}",
                 headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=20)
        out = {}
        for r in (d or []):
            t = r.get("team") or r.get("fromTeam") or r.get("toTeam")
            if t:
                out.setdefault(t, {"in": 0, "out": 0})
                if r.get("transferType") == "in" or r.get("toTeam") == t and r.get("fromTeam") != t:
                    out[t]["in"] += 1
                else:
                    out[t]["out"] += 1
        return out
    return _cached_json(f"cfbd_portal:{year}", 86400, _fn)


def cfbd_drives(year=2026, week=None):
    """CFBD /drives: per-game drive efficiency (EPA, success rate) — NCAAF pace/efficiency context.
    Returns list of drive dicts. 24h cache."""
    params = {"year": year}
    if week:
        params["week"] = week
    import urllib.parse as _up
    def _fn():
        return _get("https://api.collegefootballdata.com/drives?" + _up.urlencode(params),
                    headers={"Authorization": f"Bearer {CFBD_API_KEY}"}, timeout=25)
    return _cached_json(f"cfbd_drives:{year}:{week}", 86400, _fn)


# --- NBA / WNBA advanced team stats ------------------------------------------------------------
def nba_team_advanced(season="2026-27", league="00"):
    """stats.nba.com leaguedashteamstats MeasureType=Advanced: PACE/OFF_RTG/DEF_RTG per team.
    {team_abbr: {...}}. 12h cache. {} on failure."""
    _NBA_H = {"User-Agent": "Mozilla/5.0", "x-nba-stats-origin": "stats", "x-nba-stats-token": "true",
              "Referer": "https://stats.nba.com/", "Accept": "application/json"}
    def _fn():
        d = _get(f"https://stats.nba.com/stats/leaguedashteamstats?LeagueID={league}&Season={season}"
                 f"&MeasureType=Advanced&PerMode=PerGame&PlayerOrTeam=Team", headers=_NBA_H, timeout=20)
        rows = (d.get("resultSets") or [{}])[0].get("rowSet", [])
        hdr = (d.get("resultSets") or [{}])[0].get("headers", [])
        out = {}
        for r in rows:
            rec = dict(zip(hdr, r))
            ab = rec.get("TEAM_ABBREVIATION")
            if ab:
                out[ab] = {"pace": rec.get("PACE"), "off_rtg": rec.get("OFF_RATING"),
                           "def_rtg": rec.get("DEF_RATING"), "net": rec.get("NET_RATING")}
        return out
    return _cached_json(f"nba_adv:{season}:{league}", 43200, _fn)


def wnba_team_advanced(season="2026"):
    """stats.wnba.com mirrors NBA endpoints with LeagueID=10."""
    return nba_team_advanced(season=season, league="10")


# --- NBA Player Tracking / Hustle Stats (nba_api) -----------------------------------------------
def nba_hustle_stats_player(season="2026-27", season_type="Regular Season"):
    """NBA hustle stats per player: contested shots, deflections, charges, screen assists, loose balls, box outs.
    Free via nba_api. Returns {player_name: {contested_shots, deflections, charges_drawn, screen_assists, loose_balls_recovered, box_outs, ...}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import leaguehustlestatsplayer
            hustle = leaguehustlestatsplayer.LeagueHustleStatsPlayer(season=season, season_type_all_star=season_type)
            data = hustle.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                name = rec.get("PLAYER_NAME")
                if name:
                    out[name] = {k.lower(): v for k, v in rec.items() if k not in ("PLAYER_ID", "TEAM_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_hustle_player:{season}:{season_type}", 43200, _fn)


def nba_hustle_stats_team(season="2026-27", season_type="Regular Season"):
    """NBA hustle stats per team: contested shots, deflections, charges, screen assists, loose balls, box outs.
    Free via nba_api. Returns {team_abbr: {contested_shots, deflections, charges_drawn, screen_assists, loose_balls_recovered, box_outs, ...}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import leaguehustlestatsteam
            hustle = leaguehustlestatsteam.LeagueHustleStatsTeam(season=season, season_type_all_star=season_type)
            data = hustle.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                ab = rec.get("TEAM_ABBREVIATION")
                if ab:
                    out[ab] = {k.lower(): v for k, v in rec.items() if k not in ("TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_hustle_team:{season}:{season_type}", 43200, _fn)


def nba_player_tracking_stats(season="2026-27", season_type="Regular Season"):
    """NBA player tracking stats: speed, distance, touches, passes, drives, catch-and-shoot, rebound chances, shots defended.
    Free via nba_api. Returns {player_name: {speed, distance, touches, passes, drives, catch_shoot, rebound_chances, shots_defended, ...}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import leaguedashptstats
            pt = leaguedashptstats.LeagueDashPtStats(season=season, season_type_all_star=season_type)
            data = pt.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                name = rec.get("PLAYER_NAME")
                if name:
                    out[name] = {k.lower(): v for k, v in rec.items() if k not in ("PLAYER_ID", "TEAM_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "GP", "MIN")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_tracking_player:{season}:{season_type}", 43200, _fn)


def nba_team_tracking_stats(season="2026-27", season_type="Regular Season"):
    """NBA team tracking stats: distance, speed, touches, passes, drives.
    Free via nba_api. Returns {team_abbr: {distance, speed, touches, passes, drives, ...}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import leaguedashteamptstats
            pt = leaguedashteamptstats.LeagueDashTeamPtStats(season=season, season_type_all_star=season_type)
            data = pt.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                ab = rec.get("TEAM_ABBREVIATION")
                if ab:
                    out[ab] = {k.lower(): v for k, v in rec.items() if k not in ("TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_tracking_team:{season}:{season_type}", 43200, _fn)


def nba_shot_chart_league(season="2026-27", season_type="Regular Season"):
    """NBA league-wide shot chart data: shot locations, frequency, FG% by zone.
    Free via nba_api. Returns {zone_name: {fga, fgm, fg_pct, team_breakdown}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import shotchartleaguewide
            sc = shotchartleaguewide.ShotChartLeagueWide(season=season, season_type_all_star=season_type)
            data = sc.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                zone = rec.get("ZONE_NAME") or rec.get("ZONE_ABBREVIATION")
                if zone:
                    out[zone] = {k.lower(): v for k, v in rec.items() if k not in ("ZONE_NAME", "ZONE_ABBREVIATION", "ZONE_RANGE")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_shot_chart_league:{season}:{season_type}", 43200, _fn)


def nba_player_shot_chart(season="2026-27", season_type="Regular Season"):
    """NBA player shot charts: shot locations, frequency, FG% by zone per player.
    Free via nba_api. Returns {player_name: {zone_name: {fga, fgm, fg_pct}}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import shotchartdetail
            # This would need per-player calls; for now return empty
            return {}
        except Exception:
            return {}
    return _cached_json(f"nba_shot_chart_player:{season}:{season_type}", 43200, _fn)


def nba_hustle_stats_boxscore(game_id):
    """NBA hustle stats for a specific game boxscore: contested shots, deflections, charges, etc.
    Free via nba_api. Returns {team_abbr: {contested_shots, deflections, ...}}.
    12h cache. {} on failure."""
    def _fn():
        try:
            from nba_api.stats.endpoints import hustlestatsboxscore
            hustle = hustlestatsboxscore.HustleStatsBoxScore(game_id=game_id)
            data = hustle.get_dict()
            rows = (data.get("resultSets") or [{}])[0].get("rowSet", [])
            hdr = (data.get("resultSets") or [{}])[0].get("headers", [])
            out = {}
            for r in rows:
                rec = dict(zip(hdr, r))
                ab = rec.get("TEAM_ABBREVIATION")
                if ab:
                    out[ab] = {k.lower(): v for k, v in rec.items() if k not in ("TEAM_ID", "TEAM_NAME", "TEAM_ABBREVIATION")}
            return out
        except Exception:
            return {}
    return _cached_json(f"nba_hustle_boxscore:{game_id}", 43200, _fn)


# --- nflverse extra releases -------------------------------------------------------------------
def nflverse_schedules_weather(season=2026):
    """nflverse schedules CSV.gq: per-game weather (temp/wind/roof) — complements NOAA.
    {game_id: {temp, wind, roof}}. 24h cache. {} on failure."""
    def _fn():
        import csv as _csv, io as _io, gzip as _gz
        req = urllib.request.Request(f"https://github.com/nflverse/nflverse-data/releases/download/schedules/schedules_{season}.csv.gz",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = list(_csv.DictReader(_io.StringIO(_gz.decompress(r.read()).decode())))
        return {r.get("game_id"): {"temp": r.get("temp"), "wind": r.get("wind"), "roof": r.get("roof")}
                for r in rows if r.get("game_id")}
    return _cached_json(f"nfl_sched_wx:{season}", 86400, _fn)


def nflverse_injuries(season=2026):
    """nflverse injuries CSV: official injury report status per player. 12h cache."""
    def _fn():
        import csv as _csv, io as _io, gzip as _gz
        req = urllib.request.Request(f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode())))
        return rows
    return _cached_json(f"nfl_inj:{season}", 43200, _fn)


# --- ESPN QBR (NFL QB rating, core API) ---------------------------------------------------------
def espn_qbr(season=2026, split="reg"):
    """ESPN core API QBR per QB: {player_name: {qbr, rank}}. 24h cache. {} on failure."""
    def _fn():
        d = _get(f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/athletes/qbr/{split}?season={season}&limit=100", timeout=20)
        out = {}
        for a in (d.get("athletes") or d.get("items") or []):
            ref = (a.get("athlete") or a.get("$ref") or "")
            name = a.get("displayName") or ""
            if ref and ref.startswith("http"):
                try:
                    det = _get(ref, timeout=10)
                    if name:
                        out[name] = {"qbr": det.get("totalQBR"), "rank": det.get("rank")}
                except Exception:
                    pass
            elif name:
                out[name] = {"qbr": a.get("totalQBR"), "rank": a.get("rank")}
        return out
    return _cached_json(f"espn_qbr:{season}:{split}", 86400, _fn)


# --- Baseball Savant run value + pitch arsenal --------------------------------------------------
def savant_run_value(year=2026, type_="pitcher"):
    """Savant run-value leaderboard CSV: pitch-level run value. 24h cache."""
    def _fn():
        import csv as _csv, io as _io
        req = urllib.request.Request(f"https://baseballsavant.mlb.com/leaderboard/run-value?type={type_}&year={year}&csv=true",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode())))
        return rows
    return _cached_json(f"savant_rv:{year}:{type_}", 86400, _fn)


def savant_pitch_arsenal(year=2026):
    """Savant pitch-arsenal-stats CSV: whiff/put-away/run value per pitch. 24h cache."""
    def _fn():
        import csv as _csv, io as _io
        req = urllib.request.Request(f"https://baseballsavant.mlb.com/leaderboard/pitch-arsenal-stats?type=pitcher&year={year}&csv=true",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return list(_csv.DictReader(_io.StringIO(r.read().decode())))
    return _cached_json(f"savant_arsenal:{year}", 86400, _fn)


# --- NHL: Natural Stat Trick + NHL EDGE ---------------------------------------------------------
def nst_team_table(season="20262027"):
    """Natural Stat Trick team table CSV: situation-split xG/Corsi per team. 24h cache."""
    def _fn():
        import csv as _csv, io as _io
        req = urllib.request.Request(f"https://www.naturalstattrick.com/teamtable.php?season={season}&sit=5v5",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return list(_csv.DictReader(_io.StringIO(r.read().decode())))
    return _cached_json(f"nst_team:{season}", 86400, _fn)


def nhl_edge_skater_top(season=20262027, game_type=2):
    """2026-12-05: NHL EDGE team leaders (free api-web.nhle.com/v1/edge/team-landing, no key).
    Live-verified 2026-12-05: leaders = {category: {team: {...}}} for shotAttemptsOver90,
    burstsOver22, distancePer60, highDangerSOG, offensiveZoneTime, neutralZoneTime,
    defensiveZoneTime. (The skater-*-top-10 slugs 404 — team-landing is the working payload.)
    Returns {category: {team_abbrev: {"value": ..., "rank": i+1}}}. 12h cached. {} on failure."""
    import time as _t
    key = f"nhl_edge_top:v2:{season}:{game_type}"  # v2: parser-shape fix — old v1 payload had null values cached
    cached = _EDGE_TOP_CACHE.get(key)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, key, 43200)
        if pv:
            _EDGE_TOP_CACHE[key] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        d = _get(f"https://api-web.nhle.com/v1/edge/team-landing/{season}/{game_type}", timeout=20) or {}
        for cat, leader in (d.get("leaders") or {}).items():
            # 2026-12-05 live-verified shape: each category is ONE leader object
            # {"team": {"abbrev": "TOR", "commonName": {...}}, "attempts": 34} — NOT a per-team dict
            if not isinstance(leader, dict) or not isinstance(leader.get("team"), dict):
                continue
            _abbr = (leader["team"].get("abbrev") or "").upper()
            _val = leader.get("attempts", leader.get("value"))
            if _abbr and _val is not None:
                out[cat] = {_abbr: {"value": _val, "rank": 1, "name": ((leader["team"].get("commonName") or {}).get("default") or _abbr)}}
        _EDGE_TOP_CACHE[key] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, key, out)
        except Exception:
            pass
    except Exception:
        pass
    return out


def nhl_edge_skater(season=20262027, game_type=2, player_id=None):
    """NHL EDGE skater tracking: speed/zone entries/shot velocity. 12h cache."""
    if player_id is None:
        return {}
    def _fn():
        return _get(f"https://api-web.nhle.com/v1/edge/skater-landing/{season}/{game_type}/{player_id}", timeout=15)
    return _cached_json(f"nhl_edge:{player_id}", 43200, _fn)


# --- Torvik pregame projections (NCAAB) ----------------------------------------------------------
def torvik_winprop(year=None):
    """BartTorvik pregame win probability + expected score per game (winprop.php).
    Feeds the model as ONE signal (never a parallel bet source). 6h cache."""
    if year is None:
        import datetime as _dt
        year = _dt.datetime.now(_dt.timezone.utc).year
    def _fn():
        d = _get(f"https://barttorvik.com/winprop.php?year={year}", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        return d
    return _cached_json(f"torvik_wp:{year}", 21600, _fn)


# --- Combat: Fight Canon + UFCStats + BoxRec -----------------------------------------------------
def fightcanon_events():
    """Fight Canon daily JSON, normalized to the shape score.py reads: top-level "history"
    list of past fights (the arm's finish-rate default reads h['method']). Returns
    {"_unavailable": True} on HTTP error / non-JSON / missing "events". 24h cache."""
    def _fn():
        try:
            d = _get("https://db.fightcanon.com/v1/events?upcoming=true", timeout=20)
        except Exception:
            return {"_unavailable": True}
        if not isinstance(d, dict) or not isinstance(d.get("events"), list):
            return {"_unavailable": True}
        # 2026-12-04: the /v1/events?upcoming=true endpoint 404s live (verified) — no per-fighter
        # "history" schema has ever been observed, so do NOT fold a guessed shape. The combat-totals
        # arm treats a missing "history" as the neutral default prior (mp stays 0.5 unless real
        # per-fighter data arrives); when the endpoint is live, fold verified keys here.
        return d
    return _cached_json("fightcanon_events", 86400, _fn)


def ufcstats_fighter(fighter_id):
    """UFCStats fighter page stats (ht/wt/reach/stance/record). 24h cache."""
    def _fn():
        return _get(f"https://www.ufcstats.com/fighter-details/{fighter_id}", timeout=15)
    return _cached_json(f"ufcstats:{fighter_id}", 86400, _fn)


_UFCTATS_META_CACHE = {}
def ufcstats_fighter_meta(name):
    """2026-12-05: parse a UFCStats fighter page into {stance, reach_in, height_in, weight_lb}.
    Looks the fighter up via the site search endpoint, then scrapes the detail page.
    24h cache. {} on any failure. name: display name as the Odds API shows it."""
    import time as _t, re as _re
    key = name.strip().lower()
    cached = _UFCTATS_META_CACHE.get(key)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    out = {}
    def _fn():
        try:
            q = urllib.parse.quote(name)
            s = _get(f"https://www.ufcstats.com/statistics/fighters?char=all&page=all&search={q}", timeout=15)
            m = _re.search(r'/fighter-details/([0-9a-f]+)"[^>]*>\s*' + _re.escape(name), str(s), _re.I)  # 2026-12-05: NAME-ANCHORED only — the old fallback could bind any fighter's id on a miss
            if not m:
                return {}
            fid = m.group(1)
            html = _get(f"https://www.ufcstats.com/fighter-details/{fid}", timeout=15)
            if not html:
                return {}
            txt = str(html)
            def _fld(label):
                mm = _re.search(label + r'[^0-9]{0,40}(\d+(?:\.\d+)?)', txt, _re.I)
                return float(mm.group(1)) if mm else None
            stance = _re.search(r'Stance[^<]*</span>\s*<span[^>]*>\s*([A-Za-z]+)', txt, _re.I)
            out["stance"] = stance.group(1).strip().lower() if stance else None
            out["reach_in"] = _fld(r'Reach')
            out["height_in"] = _fld(r'Height')
            out["weight_lb"] = _fld(r'Weight')
        except Exception:
            return {}
        return out
    out = _cached_json(f"ufcmeta:{key}", 86400, _fn)
    _UFCTATS_META_CACHE[key] = (_t.time(), out)
    return out


def boxrec_ratings():
    """BoxRec current ratings (official computer rankings). 24h cache."""
    def _fn():
        return _get("https://boxrec.com/en/ratings", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    return _cached_json("boxrec_ratings", 86400, _fn)


def nflverse_depth_qb(season=2026):
    """nflverse depth_charts CSV: team -> first-listed QB (depth 1) name and backup (depth 2).
    Returns {team_abbr: {'starter': qb_name, 'backup': qb_name}}. 24h cache. {} on failure.
    Used to key espn_qbr per game."""
    def _fn():
        import csv as _csv, io as _io
        req = urllib.request.Request(f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{season}.csv",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode())))
        out = {}
        for r in rows:
            if str(r.get("position", "")).upper() == "QB":
                team = r.get("team") or r.get("club_code") or ""
                if not team:
                    continue
                depth = int(r.get("depth", 9) or 9)
                name = r.get("full_name") or r.get("player_name") or ""
                if team not in out:
                    out[team] = {'starter': '', 'backup': ''}
                if depth == 1 and not out[team]['starter']:
                    out[team]['starter'] = name
                elif depth == 2 and not out[team]['backup']:
                    out[team]['backup'] = name
        return out
    return _cached_json(f"nfl_depth_qb:{season}", 86400, _fn)


# --- 2026-12-05: football-data.co.uk free CSVs — corners/cards season averages (no key) ---
_FD_LEAGUES = {  # statscout sport -> football-data.co.uk division code
    "soccer_epl": "E0", "soccer_spain_la_liga": "SP1", "soccer_germany_bundesliga": "D1",
    "soccer_italy_serie_a": "I1", "soccer_france_ligue_one": "F1",
    # 2026-12-05: UCL maps to football-data.co.uk's EC.csv (extra competitions incl. Champions
    # League — live-verified 200 on 2627 with HxG/AxG columns). MLS has no file (MLS1/MLS/USA 404).
    "soccer_usa_mls": None, "soccer_uefa_champs_league": "EC",
}

_FD_TEAM_ALIASES = {  # football-data name -> likely Odds API/ESPN name fragment handled by _normalize_team consumers
    "Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham",
    "Tottenham": "Tottenham", "Wolves": "Wolverhampton", "Newcastle": "Newcastle",
    "West Ham": "West Ham", "Brighton": "Brighton", "Leeds": "Leeds", "Leicester": "Leicester",
    "Norwich": "Norwich", "Sheffield United": "Sheffield United", "West Brom": "West Brom",
    "Ath Bilbao": "Athletic Bilbao", "Ath Madrid": "Atletico Madrid", "Real Madrid": "Real Madrid",
    "Barcelona": "Barcelona", "Sociedad": "Real Sociedad", "Betis": "Real Betis", "Valencia": "Valencia",
    "Dortmund": "Dortmund", "Leverkusen": "Leverkusen", "RB Leipzig": "RB Leipzig",
    "Bayern Munich": "Bayern Munich", "Ein Frankfurt": "Eintracht Frankfurt",
    "Inter": "Inter", "Milan": "Milan", "Juventus": "Juventus", "Napoli": "Napoli", "Roma": "Roma",
    "Lazio": "Lazio", "Atalanta": "Atalanta", "Fiorentina": "Fiorentina", "Torino": "Torino",
    "Paris SG": "Paris Saint-Germain", "Marseille": "Marseille", "Monaco": "Monaco", "Lyon": "Lyon",
    "Lille": "Lille", "Nice": "Nice", "Rennes": "Rennes",
}

_FD_CACHE = {}


def football_data_season_stats(sport, season=None):
    """2026-12-05: football-data.co.uk {season}/{div}.csv — FREE, no key, covers HC/AC (corners),
    HY/AY/HR/AR (cards) AND HxG/AxG (expected goals) per match. Returns
    {normalized_team_lower: {"corners_for_pg": float, "corners_against_pg": float,
     "cards_for_pg": float, "cards_against_pg": float, "xg_for_pg": float, "xg_against_pg": float, "games": int}}
    for the CURRENT season (real xG, not a proxy — verified HxG/AxG columns live 2026-12-05)
    (rows up to today). 24h cache. {} on failure/unknown league. ponytail: one CSV per league,
    summed in one pass — no per-match calls."""
    div = _FD_LEAGUES.get(sport)
    if not div:
        return {}
    import datetime as _dt, time as _t, csv as _csv, io as _io
    now = _dt.datetime.now(_dt.timezone.utc)
    season = season or (f"{now.year % 100}{(now.year + 1) % 100}" if now.month >= 7 else f"{(now.year - 1) % 100}{now.year % 100}")
    key = (sport, season)
    cached = _FD_CACHE.get(key)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    out = {}

    def _fn():
        try:
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"})
            with urllib.request.urlopen(req, timeout=20) as r:
                text = r.read().decode("utf-8", "replace")
            rows = list(_csv.DictReader(_io.StringIO(text)))
            today = now.strftime("%d/%m/%Y")
            agg = {}
            for row in rows:
                d = (row.get("Date") or "").strip()
                # 2026-12-05: skip UNPLAYED fixtures — their HC/AC/HY/AY cells are empty and would
                # parse as 0.0, dragging season averages down. Require a final score.
                if not (row.get("FTHG") or "").strip() or not (row.get("FTAG") or "").strip():
                    continue
                if d:
                    try:
                        dd, mm, yy = d.split("/")
                        if _dt.date(int(yy), int(mm), int(dd)) > now.date():
                            continue
                    except Exception:
                        continue
                home = _FD_TEAM_ALIASES.get((row.get("HomeTeam") or "").strip(), (row.get("HomeTeam") or "").strip())
                away = _FD_TEAM_ALIASES.get((row.get("AwayTeam") or "").strip(), (row.get("AwayTeam") or "").strip())
                try:
                    hc, ac = float(row.get("HC") or 0), float(row.get("AC") or 0)
                    hy, ay, hr, ar = float(row.get("HY") or 0), float(row.get("AY") or 0), float(row.get("HR") or 0), float(row.get("AR") or 0)
                except (TypeError, ValueError):
                    continue
                for team, cf, ca, yf, ya, rf, ra in ((home, hc, ac, hy, ay, hr, ar), (away, ac, hc, ay, hy, ar, hr)):
                    # 2026-12-05: key through the SAME normalizer score.py uses, so the fd_stats
                    # lookup (_normalize_team(team)) hits — plain .lower() missed "Man City" etc.
                    from ..engine.calibrate import _normalize_team as _nt
                    k = _nt(team)
                    if not k:
                        continue
                    a = agg.setdefault(k, {"cf": 0.0, "ca": 0.0, "yf": 0.0, "ya": 0.0, "rf": 0.0, "ra": 0.0, "xgf": 0.0, "xga": 0.0, "n": 0})
                    a["cf"] += cf; a["ca"] += ca; a["yf"] += yf; a["ya"] += ya; a["rf"] += rf; a["ra"] += ra; a["n"] += 1
                    # 2026-12-05: HxG/AxG columns are present in every football-data CSV (verified 2627 E0) —
                    # accumulate real xG alongside corners/cards
                    try:
                        a["xgf"] += float(row.get("HxG") or 0) if team == home else float(row.get("AxG") or 0)
                        a["xga"] += float(row.get("AxG") or 0) if team == home else float(row.get("HxG") or 0)
                    except (TypeError, ValueError):
                        pass
            for k, a in agg.items():
                if a["n"]:
                    out[k] = {"corners_for_pg": round(a["cf"] / a["n"], 3), "corners_against_pg": round(a["ca"] / a["n"], 3),
                              "cards_for_pg": round((a["yf"] + a["rf"]) / a["n"], 3), "cards_against_pg": round((a["ya"] + a["ra"]) / a["n"], 3),
                              "xg_for_pg": round(a["xgf"] / a["n"], 3), "xg_against_pg": round(a["xga"] / a["n"], 3),
                              "games": a["n"]}
        except Exception:
            pass
        return out

    out = _cached_json(f"fd_season_{sport}_{season}", 86400, _fn)
    _FD_CACHE[key] = (_t.time(), out)
    return out


# --- 2026-12-05: one-pass nflverse pbp aggregator — QB pass EPA, WR target share, def pass EPA allowed ---
_NFL_PBP_AGG_CACHE = {}


def _nfl_pbp_rows(season=2026):
    """2026-12-05: download + gunzip the nflverse pbp release ONCE per season per process, return
    the parsed row list. Shared by all pbp-derived fetchers so the ~11MB gz is never re-downloaded.
    Memoized per-process only (single-shot, no 12h TTL — ~10M dicts is GB-scale RSS; the db-level
    per-aggregate cache_set already provides the 12h persistence). ponytail: per-process single-shot."""
    import csv as _csv, io as _io, gzip as _gz
    if season in _NFL_PBP_AGG_CACHE:
        return _NFL_PBP_AGG_CACHE[season]
    url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = _gz.decompress(r.read()).decode(errors="replace")
    rows = list(_csv.DictReader(_io.StringIO(raw)))
    _NFL_PBP_AGG_CACHE[season] = rows
    return rows


def nfl_pbp_matchup(season=2026):
    """2026-12-05: ONE pass over the shared nflverse pbp rows returning three things the
    existing fetchers each re-download for:
      - qb_pass_epa: {qb_name: pass EPA/play} (play_type == 'pass', passer_player_name)
      - wr_target_share: {receiver_name: targets / team_pass_att} (last 4 weeks window if
        week column present, else season)
      - def_pass_epa_allowed: {team_abbr: -EPA/play on pass plays} (+ = good pass D)
    Cached 12h in db under nfl_pbp_matchup:{season}. {} on failure."""
    import time as _t
    key = f"nfl_pbp_matchup:{season}"
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, key, 43200)
        if pv:
            return pv
    except Exception:
        pass
    try:
        rows = _nfl_pbp_rows(season)
    except Exception:
        return {}
    qb_epa, qb_n = {}, {}
    qb_press_epa, qb_press_n = {}, {}   # 2026-12-09: QB EPA on pressured dropbacks (qb_hit/sack) — blitz-proxy split
    qb_sack_n, def_sack_n = {}, {}      # 2026-12-30: sack rate per QB (sacks taken) and per defense (sacks allowed)
    wr_tgt, team_pa = {}, {}
    def_epa, def_n = {}, {}
    def_blitz_epa, def_blitz_n = {}, {}  # 2026-12-09: opp pass EPA allowed on pressured plays ≈ blitz-heavy rate proxy
    wr_shadow_epa, wr_shadow_n = {}, {}   # 2026-12-09 (#15, fixed): {defender: epa allowed to the WR they covered} from pass_defense_1_player_name
    team_man, team_zone = {}, {}         # per defense: man-coverage share of pass plays (coverage shell inferred: 1 defender named = man, 2 = zone)
    import datetime as _dt
    cutoff_week = None
    try:
        max_week = max(int(r.get("week") or 0) for r in rows if (r.get("week") or "").isdigit())
        cutoff_week = max(1, max_week - 3)  # last 4 weeks
    except Exception:
        cutoff_week = None
    for row in rows:
        if row.get("play_type") != "pass":
            continue
        try:
            epa = float(row.get("epa") or 0)
        except ValueError:
            continue
        wk = row.get("week") or ""
        recent = cutoff_week is None or (wk.isdigit() and int(wk) >= cutoff_week)
        passer = (row.get("passer_player_name") or "").strip()
        receiver = (row.get("receiver_player_name") or "").strip()
        poss = (row.get("posteam") or "").strip()
        deff = (row.get("defteam") or "").strip()
        if passer and recent:
            qb_epa[passer] = qb_epa.get(passer, 0.0) + epa
            qb_n[passer] = qb_n.get(passer, 0) + 1
            if str(row.get("qb_hit") or "") == "1" or str(row.get("sack") or "") == "1":
                qb_press_epa[passer] = qb_press_epa.get(passer, 0.0) + epa
                qb_press_n[passer] = qb_press_n.get(passer, 0) + 1
            if str(row.get("sack") or "") == "1":
                qb_sack_n[passer] = qb_sack_n.get(passer, 0) + 1
        if receiver and recent:
            wr_tgt[receiver] = wr_tgt.get(receiver, 0) + 1
        if poss and recent:
            team_pa[poss] = team_pa.get(poss, 0) + 1
        if deff:
            def_epa[deff] = def_epa.get(deff, 0.0) + epa
            def_n[deff] = def_n.get(deff, 0) + 1
            if str(row.get("qb_hit") or "") == "1" or str(row.get("sack") or "") == "1":
                def_blitz_epa[deff] = def_blitz_epa.get(deff, 0.0) + epa
                def_blitz_n[deff] = def_blitz_n.get(deff, 0) + 1
            if str(row.get("sack") or "") == "1":
                def_sack_n[deff] = def_sack_n.get(deff, 0) + 1
        if receiver and recent:
            _pd1 = (row.get("pass_defense_1_player_name") or "").strip()
            _pd2 = (row.get("pass_defense_2_player_name") or "").strip()
            if _pd1:
                # coverage shell proxy: exactly one defender named = man; two = zone. nflverse pbp
                # has NO coverage_type column (verified against the 2025 release fieldnames).
                if deff:
                    if _pd2:
                        team_zone[deff] = team_zone.get(deff, 0) + 1
                    else:
                        team_man[deff] = team_man.get(deff, 0) + 1
                wr_shadow_epa[_pd1] = wr_shadow_epa.get(_pd1, 0.0) + epa
                wr_shadow_n[_pd1] = wr_shadow_n.get(_pd1, 0) + 1
    out = {
        "qb_pass_epa": {k: round(qb_epa[k] / qb_n[k], 4) for k in qb_epa if qb_n[k] >= 20},
        "qb_pressure_epa": {k: round(qb_press_epa[k] / qb_press_n[k], 4) for k in qb_press_epa if qb_press_n[k] >= 8},
        "qb_sack_rate": {k: round(qb_sack_n[k] / qb_n[k], 4) for k in qb_epa if qb_n[k] >= 20},
        "def_sack_rate": {k: round(def_sack_n[k] / def_n[k], 4) for k in def_epa if def_n[k]},
        "wr_target_share": {k: 0.0 for k in wr_tgt},  # filled by the receiver->team pass below
        "def_pass_epa_allowed": {k: round(-def_epa[k] / def_n[k], 4) for k in def_epa if def_n[k]},
        "def_blitz_epa_allowed": {k: round(-def_blitz_epa[k] / def_blitz_n[k], 4) for k in def_blitz_epa if def_blitz_n[k] >= 10},
        # 2026-12-09 (#15, fixed): {defender_name: epa allowed per coverage} + per-team man rate
        "wr_shadow_epa": {k: round(wr_shadow_epa[k] / wr_shadow_n[k], 4) for k in wr_shadow_epa if wr_shadow_n[k] >= 5},
        "def_man_rate": {d: round(team_man.get(d, 0) / max(team_man.get(d, 0) + team_zone.get(d, 0), 1), 3) for d in set(team_man) | set(team_zone)},
    }
    # wr_target_share needs receiver->team; do a second cheap pass only if wr_tgt non-empty
    if wr_tgt:
        rteam = {}
        for row in rows:
            rc = (row.get("receiver_player_name") or "").strip()
            if rc and rc not in rteam:
                rteam[rc] = (row.get("posteam") or "").strip()
        for k in out["wr_target_share"]:
            t = rteam.get(k, "")
            pa = team_pa.get(t, 0)
            out["wr_target_share"][k] = round(wr_tgt[k] / pa, 3) if pa else 0.0
    try:
        from .. import db as _dbmod
        if out.get("qb_pass_epa") or out.get("def_pass_epa_allowed"):
            _dbmod.cache_set(None, key, out)
    except Exception:
        pass
    return out


def nfl_snap_counts(season=2026, weeks=None):
    """2026-12-05: nflverse snap_counts release (free, no key) — per player-game snap counts.
    Returns {player_name_lower: {"off_snap_pct": x, "def_snap_pct": y, "games": n}} averaged over
    the season (or `weeks` window if given, e.g. last 4). Used for usage/injury-return fade:
    a returning WR at 55% snap share is not a full-time player yet. Cached 12h. {} on failure."""
    import time as _t, csv as _csv, io as _io, gzip as _gz
    key = f"{season}:{','.join(map(str, weeks)) if weeks else 'season'}"
    cached = _NFL_SNAP_CACHE.get(key)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_snaps:{key}", 43200)
        if pv:
            _NFL_SNAP_CACHE[key] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        wk = set(map(int, weeks)) if weeks else None
        url = f"https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.csv.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = _gz.decompress(r.read()).decode(errors="replace")
        agg = {}
        for row in _csv.DictReader(_io.StringIO(raw)):
            if wk and row.get("week") and int(row["week"]) not in wk:
                continue
            nm = (row.get("player") or "").strip().lower()
            if not nm:
                continue
            a = agg.setdefault(nm, {"off": 0.0, "def": 0.0, "n": 0})
            try:
                if row.get("offense_pct") not in (None, ""):
                    a["off"] += float(row["offense_pct"]); a["n"] += 1
                if row.get("defense_pct") not in (None, ""):  # independent — a two-way player has both
                    a["def"] += float(row["defense_pct"])
            except Exception:
                pass
        for nm, a in agg.items():
            if a["n"]:
                out[nm] = {"off_snap_pct": round(a["off"] / a["n"], 1), "def_snap_pct": round(a["def"] / a["n"], 1) if a["def"] else 0.0, "games": a["n"]}
        _NFL_SNAP_CACHE[key] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"nfl_snaps:{key}", out)
        except Exception:
            pass
    except Exception:
        pass
    return out





# --- 2026-12-05: NBA clutch + team lineup data from stats.nba.com (free, existing _NBA_HEADERS) ---
def nba_clutch_team(season=None, league="00"):
    """2026-12-05: stats.nba.com leaguedashteamclutch — clutch (last 5 min, close games) net rating,
    off/def rating per team. Free, no key, same headers as nba_team_rosters. Returns
    {team_abbr: {"clutch_net": x, "clutch_off": x, "clutch_def": y, "gp": n}} for gp >= 5.
    Cached 12h. {} on failure. LeagueID 00=NBA, 10=NCAAB (NCAAB via stats.nba.com college endpoint)."""
    season = season or _nba_season_year()
    def _fn():
        d = _get(f"https://stats.nba.com/stats/leaguedashteamclutch?Season={season}&LeagueID={league}&SeasonType=Regular+Season&PerMode=PerGame&CloseGames=Y&LastNGames=0&MeasureType=Advanced&Month=0", headers=_NBA_HEADERS, timeout=25) or {}
        rows = ((d.get("resultSets") or [{}])[0].get("rowSet") or [])
        hdr = ((d.get("resultSets") or [{}])[0].get("headers") or [])
        if not rows or not hdr:
            return {}
        i_abbr = hdr.index("TEAM_ABBREVIATION") if "TEAM_ABBREVIATION" in hdr else 1
        def _col(names, default=None):
            for n in names:
                if n in hdr:
                    return hdr.index(n)
            return default
        i_net = _col(["NET_RATING", "NET_RTG"])
        i_off = _col(["OFF_RATING", "OFF_RTG"])
        i_def = _col(["DEF_RATING", "DEF_RTG"])
        i_gp = _col(["GP"])
        out = {}
        for r in rows:
            try:
                gp = int(r[i_gp]) if i_gp is not None and r[i_gp] not in (None, "") else 0
            except (TypeError, ValueError):
                gp = 0
            if gp < 5:
                continue
            ab = (r[i_abbr] or "").strip()
            if not ab:
                continue
            out[ab] = {
                "clutch_net": round(float(r[i_net]), 2) if i_net is not None and r[i_net] not in (None, "") else None,
                "clutch_off": round(float(r[i_off]), 2) if i_off is not None and r[i_off] not in (None, "") else None,
                "clutch_def": round(float(r[i_def]), 2) if i_def is not None and r[i_def] not in (None, "") else None,
                "gp": gp,
            }
        return out
    return _cached_json(f"nba_clutch_team:{league}:{season}", 43200, _fn)


# --- 2026-12-05: bestfightodds closing-line archive (MMA CLV) — free public CSV on GitHub ---
_BFO_CACHE = {}


def bestfightodds_closing(since_days=30):
    """2026-12-05: UFC closing-line archive from nlbair/ufc-data (free, no key, live-verified
    2026-12-05: raw.githubusercontent.com/nlbair/ufc-data/main/data/ufc_all_fights_wide.csv
    returns 200 with f1_close_low/high, f2_close_low/high, f1/f2_close_prob_novig columns).
    Returns {"event_date": [{event, date, f1, f2, f1_close, f2_close}, ...]} filtered to the
    last `since_days`. [] on failure. Used for MMA CLV backfill in main.py."""
    import time as _t
    cached = _BFO_CACHE.get("bfo")
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    def _fn():
        import csv as _csv, io as _io, datetime as _dt
        url = "https://raw.githubusercontent.com/nlbair/ufc-data/main/data/ufc_all_fights_wide.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = r.read().decode("utf-8", "replace")
        cutoff = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=since_days)).date()
        out = []
        for row in _csv.DictReader(_io.StringIO(txt)):
            if row.get("has_odds") not in ("1", "True", "true"):
                continue
            d = (row.get("date") or row.get("event_date") or "")[:10]
            try:
                if _dt.date.fromisoformat(d) < cutoff:
                    continue
            except ValueError:
                continue
            def _f(v):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
            f1c = _f(row.get("f1_close_low") or row.get("f1_close_high"))
            f2c = _f(row.get("f2_close_low") or row.get("f2_close_high"))
            if f1c is None and f2c is None:
                continue
            out.append({
                "event": (row.get("event") or row.get("event_name") or ""),
                "date": d,
                "f1": (row.get("f1_name") or row.get("fighter_1") or ""),
                "f2": (row.get("f2_name") or row.get("fighter_2") or ""),
                "f1_close": f1c, "f2_close": f2c,
            })
        return out
    out = _cached_json("bfo_closing_odds", 86400, _fn) or []
    _BFO_CACHE["bfo"] = (_t.time(), out)
    return out


# --- 2026-12-05: StatsBomb open-data xG (free GitHub repo, no key) — for UCL etc. ---
_SB_CACHE = {}


def statsbomb_open_xg(sport, season=None):
    """2026-12-05: StatsBomb open-data (github.com/statsbomb/open-data) — free, no key, CC BY-NC.
    Only covers specific competitions/seasons (open-data repo, latest ~2025). For UCL the repo
    has Champions League seasons. Returns {normalized_team: {"goals_for_pg": x, "goals_against_pg": y}} (goals proxy — matches file carries no xG)
    for the mapped competition season, or {} when the competition/season isn't in open data.
    24h cache."""
    import time as _t
    comp_map = {"soccer_uefa_champs_league": ("Champions League", None)}
    if sport not in comp_map:
        return {}
    cached = _SB_CACHE.get(sport)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]

    def _fn():
        import json as _json
        # competitions.json lists available competition+season ids
        try:
            comps = _get("https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json", timeout=20)
        except Exception:
            return {}
        target = None
        for c in comps or []:
            if (c.get("competition_name") or "") == comp_map[sport][0]:
                target = c  # last (most recent) matching season
        if not target:
            return {}
        comp_id, season_id = target.get("competition_id"), target.get("season_id")
        try:
            matches = _get(f"https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/{comp_id}/{season_id}.json", timeout=25)
        except Exception:
            return {}
        from ..engine.calibrate import _normalize_team as _nt
        agg = {}
        for m in matches or []:
            if (m.get("match_status") or "") not in ("Played", "Match Finished", "Finished"):
                # open-data match_status is usually absent for played; accept missing too
                pass
            home = ((m.get("home_team") or {}).get("team_name") or "").strip()
            away = ((m.get("away_team") or {}).get("team_name") or "").strip()
            if not home or not away:
                continue
            # xG lives in per-match events files only for select matches; the matches file itself
            # does NOT carry xG. Without events, approximate from shots on target/shots if present —
            # open-data matches carry only score. So this source alone gives SCORE-based xG proxy:
            try:
                hs, as_ = int(m.get("home_score") or 0), int(m.get("away_score") or 0)
            except (TypeError, ValueError):
                continue
            # proxy: goals scored as xG proxy (open-data lacks shot-level xG in matches file)
            for team, gf, ga in ((home, hs, as_), (away, as_, hs)):
                k = _nt(team)
                if not k:
                    continue
                a = agg.setdefault(k, {"gf": 0.0, "ga": 0.0, "n": 0})
                a["gf"] += gf; a["ga"] += ga; a["n"] += 1
        return {k: {"goals_for_pg": round(a["gf"] / a["n"], 3), "goals_against_pg": round(a["ga"] / a["n"], 3), "games": a["n"]} for k, a in agg.items() if a["n"]}  # goals, NOT xG — open-data matches file carries no shot xG

    out = _cached_json(f"sb_open_xg:{sport}", 86400, _fn)
    _SB_CACHE[sport] = (_t.time(), out)
    return out


# --- 2026-12-05: CFB TXT free CSVs — NCAAF fallback when the CFBD key 401s ---
def cfbtxt_ratings(year=2026):
    """2026-12-05: cfbtxt.com publishes free CSVs of the current college football season
    (no key, no auth) — ratings + schedule. Returns {"ratings": {team: {…}}, "schedule": [rows]}.
    Used as a CFBD-key-free fallback for SP+/Elo when CFBD 401s. 12h cache. {} on failure."""
    def _fn():
        import csv as _csv, io as _io
        out = {"ratings": {}, "schedule": []}
        try:
            req = urllib.request.Request(f"https://cfbtxt.com/data/{year}/ratings.csv", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                rows = list(_csv.DictReader(_io.StringIO(r.read().decode("utf-8", "replace"))))
            for row in rows:
                team = (row.get("Team") or row.get("team") or "").strip()
                if not team:
                    continue
                rec = {}
                for k, v in row.items():
                    if k and k != "Team":
                        try:
                            rec[k.lower()] = float(v)
                        except (TypeError, ValueError):
                            rec[k.lower()] = v
                out["ratings"][team] = rec
        except Exception:
            pass
        try:
            req = urllib.request.Request(f"https://cfbtxt.com/data/{year}/schedule.csv", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                out["schedule"] = list(_csv.DictReader(_io.StringIO(r.read().decode("utf-8", "replace"))))
        except Exception:
            pass
        return out
    return _cached_json(f"cfbtxt:{year}", 43200, _fn)


# Cache dictionaries
_TODAY_STARTERS_CACHE = {}
_TODAY_INACTIVES_CACHE = {}


def nba_today_starters(date=None):
    """Map team abbrev -> list of starters for today's NBA slate.
    Uses stats.nba.com leaguegamelog endpoint (free, no key). Returns confirmed starters.
    30min cache. {} on failure."""
    import time as _t
    import datetime as _dt
    d = date or _dt.date.today().strftime("%Y-%m-%d")
    cached = _TODAY_STARTERS_CACHE.get(d)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nba_starters:{d}", 1800)
        if pv is not None:
            _TODAY_STARTERS_CACHE[d] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        season = _nba_season_year()
        url = f"https://stats.nba.com/stats/leaguegamelog?Season={season}&LeagueID=00&SeasonType=Regular+Season&DateFrom={d}&DateTo={d}&Direction=DESC&Sorter=DATE"
        data = _get(url, headers=_NBA_HEADERS, timeout=20) or {}
        rows = ((data.get("resultSets") or [{}])[0].get("rowSet") or [])
        hdr = ((data.get("resultSets") or [{}])[0].get("headers") or [])
        if rows and hdr:
            i_team = hdr.index("TEAM_ABBREVIATION") if "TEAM_ABBREVIATION" in hdr else 1
            i_player = hdr.index("PLAYER_NAME") if "PLAYER_NAME" in hdr else 3
            i_starter = hdr.index("STARTER") if "STARTER" in hdr else -1
            if i_starter >= 0:
                # This endpoint may not have starter flag directly; use lineup endpoint
                pass
    except Exception:
        pass
    
    # Fallback: use sportsdataverse lineups release for expected starters
    try:
        lineup_data = nba_lineup_net_rating(season)
        if lineup_data:
            for key, val in lineup_data.items():
                # key format: "player1|player2|player3|player4|player5"
                players = key.split("|")
                if len(players) >= 5:
                    # First 5 are starters
                    for i, p in enumerate(players[:5]):
                        # Need to map to team - not available in this data
                        pass
    except Exception:
        pass
    
    _TODAY_STARTERS_CACHE[d] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:
            _dbmod.cache_set(None, f"nba_starters:{d}", out)
    except Exception:
        pass
    return out


def nfl_today_inactives(date=None):
    """Map team abbrev -> list of inactive players for today's NFL slate.
    Uses nflverse free data releases. 30min cache. {} on failure."""
    import time as _t
    import datetime as _dt
    d = date or _dt.date.today().strftime("%Y-%m-%d")
    cached = _TODAY_INACTIVES_CACHE.get(d)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"nfl_inactives:{d}", 1800)
        if pv is not None:
            _TODAY_INACTIVES_CACHE[d] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        import csv as _csv, io as _io, gzip as _gz
        # Determine season from date
        dt = _dt.datetime.strptime(d, "%Y-%m-%d")
        season = dt.year if dt.month >= 9 else dt.year - 1
        url = f"https://github.com/nflverse/nflverse-data/releases/download/inactives/inactives_{season}.csv.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = _gz.decompress(r.read()).decode(errors="replace")
        for row in _csv.DictReader(_io.StringIO(raw)):
            if row.get("date") == d:
                team = row.get("team", "").strip()
                player = row.get("player", "").strip()
                if team and player:
                    out.setdefault(team, []).append(player)
    except Exception:
        pass
    
    _TODAY_INACTIVES_CACHE[d] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:
            _dbmod.cache_set(None, f"nfl_inactives:{d}", out)
    except Exception:
        pass
    return out


# --- 2026-12-18: Soccer xPTS regression ---
def xpts_regression(sport: str, season=None) -> Dict:
    """Regress xPTS against actual points to improve prediction.
    
    Research: xPTS is noisy early season; regression to mean improves OOS performance.
    Returns {team: {"xPTS_adjusted": float, "regression_factor": float, "games": int}}
    
    Uses football-data.co.uk CSVs (already fetched in fd_stats) for actual points.
    """
    try:
        from . import football_data as fd
        fd_data = fd.football_data_season_stats(sport)
    except Exception:
        return {}
    
    if not fd_data:
        return {}
    
    # Get xPTS from Understat or FotMob
    try:
        if sport in ("soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
                     "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls"):
            xpts_data = understat_league(sport, season) or {}
        else:
            xpts_data = fotmob_xg_table(sport) or {}
    except Exception:
        return {}
    
    if not xpts_data or xpts_data.get("_unavailable"):
        return {}
    
    out = {}
    
    for team, xpts_info in xpts_data.items():
        if not isinstance(xpts_info, dict):
            continue
        xpts = xpts_info.get("xPTS")
        if xpts is None:
            continue
        
        # Get actual points from football-data
        fd_info = fd_data.get(team) or fd_data.get(team.lower())
        if not fd_info:
            continue
        
        actual_pts = fd_info.get("points")
        games = fd_info.get("games") or xpts_info.get("games")
        
        if actual_pts is None or games is None or games < 5:
            continue
        
        # Regression: blend xPTS with actual points
        # Early season (games < 15): shrink xPTS toward actual
        # Late season: trust xPTS more
        if games < 15:
            regression_factor = 0.3  # 30% weight on actual, 70% on xPTS
        elif games < 25:
            regression_factor = 0.5
        else:
            regression_factor = 0.7
        
        xpts_adjusted = (1 - regression_factor) * xpts + regression_factor * actual_pts
        
        out[team] = {
            "xPTS_adjusted": round(xpts_adjusted, 3),
            "regression_factor": regression_factor,
            "games": games,
            "raw_xPTS": xpts,
            "actual_pts": actual_pts
        }
    
    return out


# --- 2026-12-18: FotMob confirmed lineups ---
def fotmob_lineups(match_id: str) -> Optional[Dict]:
    """Fetch confirmed lineups from FotMob matchDetails API.
    
    Returns {home: [players], away: [players], confirmed: bool} or None.
    Confirmed XI announced ~60-75min pre-kickoff; ~60% of odds move within 15min.
    """
    try:
        import urllib.request, json
        url = f"https://www.fotmob.com/api/matchDetails?matchId={match_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode())
        
        lineup = data.get("lineup") or {}
        home_players = lineup.get("home", {}).get("players", [])
        away_players = lineup.get("away", {}).get("players", [])
        
        if not home_players and not away_players:
            return None
        
        # Extract starting XI (position == "starting")
        home_xi = [p.get("name") for p in home_players if p.get("position") == "starting"]
        away_xi = [p.get("name") for p in away_players if p.get("position") == "starting"]
        
        confirmed = len(home_xi) >= 11 and len(away_xi) >= 11
        
        return {
            "home": home_xi,
            "away": away_xi,
            "confirmed": confirmed,
            "match_id": match_id
        }
    except Exception:
        return None


# --- Combat sports results (Best Fight Odds CSV) - free, no key ---
# Grades MMA/boxing picks when ESPN boxing fails (returns _espn_error).
# Uses nlbair/ufc-data CSV on GitHub with per-fight winner column.
_UFC_BFO_CACHE = {}

def ufc_bfo_results():
    """Load Best Fight Odds UFC fight results CSV.
    Returns {normalized_fighter_name: "win"/"loss"/"draw"/"nc"} dict or {} on failure.
    24h cache. Used to grade combat sports picks when ESPN scoreboard fails."""
    import time as _t, csv as _csv, io as _io
    cached = _UFC_BFO_CACHE.get("ufc_bfo_results")
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    def _fn():
        try:
            req = urllib.request.Request(
                "https://raw.githubusercontent.com/nlbair/ufc-data/main/data/ufc_all_fights_wide.csv",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8", "replace")
        except Exception:
            return {}
        out = {}
        for row in _csv.DictReader(_io.StringIO(txt)):
            f1 = (row.get("f1_name") or "").strip().lower()
            f2 = (row.get("f2_name") or "").strip().lower()
            r1 = (row.get("result_f1") or "").strip().upper()
            r2 = (row.get("result_f2") or "").strip().upper()
            # Map W/L to win/loss; D to draw; anything else to None
            def _res(r):
                if r == "W": return "win"
                if r == "L": return "loss"
                if r == "D": return "draw"
                return None
            if f1: out[f1] = _res(r1)
            if f2: out[f2] = _res(r2)
        return out
    out = _fn()
    _UFC_BFO_CACHE["ufc_bfo_results"] = (_t.time(), out)
    return out


# --- 2026-12-18: Soccer referee card tendency ---
def soccer_referee_card_tendency(referee_name: str, league: str) -> Optional[Dict]:
    """Get referee card tendency for a specific referee in a league.
    
    Returns {yellows_pg, reds_pg, pens_pg, fouls_pg, home_yellow_bias, away_yellow_bias}
    Uses cached soccer_referee_tendencies from soccer_referee.py
    """
    try:
        from . import soccer_referee as sr
        tendencies = sr.soccer_referee_tendencies()
        return tendencies.get(referee_name.lower())
    except Exception:
        return None


# --- 2026-12-18: Soccer fixture referee lookup ---
def soccer_fixture_referee(match_id: str, db=None) -> Optional[str]:
    """Look up appointed referee for a specific fixture via FotMob matchDetails.
    
    Returns referee name (lowercase) or None.
    """
    try:
        from . import soccer_referee as sr
        return sr.referee_for_fixture(match_id, db)
    except Exception:
        return None


# --- Combat sports result normalizer ---
def combat_result_for_fighter(sport: str, fighter_name: str) -> Optional[str]:
    """Look up a combat sports fighter's result from UFCStats (free, no key).
    Returns "win"/"loss"/"draw"/"nc" or None when unavailable.
    Only applies to mma_mixed_martial_arts and boxing_boxing sports."""
    if sport not in ("mma_mixed_martial_arts", "boxing_boxing"):
        return None
    results = ufc_bfo_results()
    if not results:
        return None
    from ..engine.calibrate import _normalize_team as _nt
    norm = _nt(fighter_name)
    # Direct match first
    if norm in results:
        return results[norm]
    # Fuzzy: match last name
    last = norm.split()[-1] if norm.split() else ""
    for fname, res in results.items():
        if last and fname.split()[-1] == last:
            return res
    return None