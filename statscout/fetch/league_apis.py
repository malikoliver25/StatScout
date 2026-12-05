"""League-specific free APIs: MLB statsapi, NHL api-web, CFBD, nflverse, moneypuck, torvik, savant, statcast."""
import json
import urllib.request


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
    positive favor = leans home. Cached 24h."""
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
            out[name] = {
                "run_impact": round(float(r.get("total_run_impact_mean") or 0.0), 3),
                "favor": round(float(r.get("favor_abs_mean") or 0.0), 3),
                "accuracy": round(float(r.get("overall_accuracy_wmean") or 0.0), 3),
                "n": int(r.get("n") or 0),
            }
    except Exception:
        pass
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
    """Map team abbrev -> starting goalie name for today's NHL slate. For pre-game (FUT) games the
    gamecenter landing's matchup.goalieComparison.<side>Team.leaders[0] (most gamesPlayed = season
    starter, i.e. probable starter); for LIVE games summary.iceSurface goalies[0]. Parallel per game,
    30min cached in-process + fetch_cache. Returns {} on failure."""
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
                    # LIVE games: iceSurface goalies list (starter first). FUT games: goalieComparison leaders[0] (most GP).
                    gl = (ice.get(side) or {}).get("goalies") or []
                    if gl:
                        name = gl[0].get("name", {}).get("default", "")
                    else:
                        leaders = ((gc.get(side) or {}).get("leaders") or [])
                        name = (leaders[0].get("name", {}).get("default", "") if leaders else "")
                    if name:
                        res.append((abbr, name))
            except Exception:
                pass
            return res
        with ThreadPoolExecutor(max_workers=8) as ex:
            for pairs in ex.map(_one, games):
                for abbr, name in pairs:
                    if name and abbr not in out:
                        out[abbr] = name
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
    _CFBD_LINES_CACHE[ck] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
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
                   "barrel_pct": _f("brl_pa"), "ev": _f("ev"), "whiff_pct": _f("whiff_percent")}
            if any(v is not None for v in rec.values()):
                out[f"{fn} {ln}".lower()] = rec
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
        url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = _gz.decompress(r.read()).decode(errors="replace")
        off, deff, plays = {}, {}, {}
        for row in _csv.DictReader(_io.StringIO(raw)):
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
        url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = _gz.decompress(r.read()).decode(errors="replace")
        agg = {}
        for row in _csv.DictReader(_io.StringIO(raw)):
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
        url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = _gz.decompress(r.read()).decode(errors="replace")
        agg = {}
        games = {}
        for row in _csv.DictReader(_io.StringIO(raw)):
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
                td[_norm(title)] = {"xG": round(xg, 3), "xGA": round(xga, 3), "xPTS": round(xpts, 3), "title": title}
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
            m = _re.search(r'/fighter-details/([0-9a-f]+)"[^>]*>\s*' + _re.escape(name), str(s), _re.I) or _re.search(r'/fighter-details/([0-9a-f]+)', str(s))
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
    """nflverse depth_charts CSV: team -> first-listed QB (depth 1) name. Returns
    {team_abbr: qb_name}. 24h cache. {} on failure. Used to key espn_qbr per game."""
    def _fn():
        import csv as _csv, io as _io
        req = urllib.request.Request(f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{season}.csv",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = list(_csv.DictReader(_io.StringIO(r.read().decode())))
        out = {}
        for r in rows:
            if str(r.get("position", "")).upper() == "QB" and int(r.get("depth", 9) or 9) == 1:
                team = r.get("team") or r.get("club_code") or ""
                if team and team not in out:
                    out[team] = r.get("full_name") or r.get("player_name") or ""
        return out
    return _cached_json(f"nfl_depth_qb:{season}", 86400, _fn)
