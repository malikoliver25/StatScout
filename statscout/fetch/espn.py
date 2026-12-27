"""ESPN hidden API (no key, no SLA — tolerant parsers, failure alerts).

site.api.espn.com/apis/site/v2/sports/<sport>/<league>/{scoreboard,news,injuries,teams}
sports.core.api.espn.com/v2/sports/<sport>/leagues/<league>/...
"""
import json
import urllib.request
import socket
from typing import Dict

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
    # soccer -> ESPN site slug (verified live 2026-11-30: scoreboard/news work; injuries endpoint exists)
    "soccer_epl": ("soccer", "eng.1"),
    "soccer_spain_la_liga": ("soccer", "esp.1"),
    "soccer_germany_bundesliga": ("soccer", "ger.1"),
    "soccer_italy_serie_a": ("soccer", "ita.1"),
    "soccer_france_ligue_one": ("soccer", "fra.1"),
    "soccer_usa_mls": ("soccer", "usa.1"),
    "soccer_uefa_champs_league": ("soccer", "uefa.champions"),
}

# Hard global socket timeout so DNS resolution and connect cannot hang
socket.setdefaulttimeout(5)


def _get(url, timeout=8):
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _safe_url(url):
    """Only fetch response-supplied URLs that are https and on an ESPN host — a $ref like
    file:///etc/passwd from a hostile upstream must never reach urlopen."""
    import urllib.parse as _up
    u = _up.urlparse(url.replace("http://", "https://"))  # upgrade scheme first, then check host
    host = u.hostname or ""
    return u.scheme == "https" and (host.endswith(".espn.com") or host == "espn.com")
def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception:
        return None


_SCOREBOARD_CACHE = {}


def scoreboard(league_key, date=None):
    # in-process memo: past dates are immutable (permanent); today/yesterday TTL 120s.
    # Six prefetch helpers + grading re-walk the same dates every run.
    import time as _t
    _ck = (league_key, date)
    _hit = _SCOREBOARD_CACHE.get(_ck)
    if _hit and (_hit[1] is None or _t.time() - _hit[1] < 120):
        return _hit[0]
    sport, lg = SPORT_MAP[league_key]
    url = f"{SITE}/{sport}/{lg}/scoreboard"
    params = {}
    if date:
        params["dates"] = date
    if lg == "mens-college-basketball":
        # default scoreboard only returns D1; groups=50 adds DII/DIII so DIII picks (St. Thomas etc.) grade. NOTE: groups= takes ONE id (comma lists 400); 50 covers the non-D1 games we hit.
        params["groups"] = "50"
        params["limit"] = "600"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    d = _safe(_get, url)
    if d is None:
        return {"_espn_error": True}  # fetch failed — distinguishable from a genuine empty slate ([] events)
    import datetime as _dt
    _today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
    _SCOREBOARD_CACHE[_ck] = (d, _t.time()) if date in (None, "", _today) else (d, None)
    return d


def live_minute(league_key, espn_event_id):
    """Soccer in-play match minute (float) from the free scoreboard, or None.
    2026-12-10 (#12 late-goal minutes), fixed 2026-12-10 after live-payload check:
    - state lives at status.type.state (main.py _is_actually_live path), not status.state
    - soccer displayClock counts UP and is "67'" / "67'+2'" (minutes + apostrophe), NOT mm:ss
    - elapsed = (period-1)*45 + clock_minutes; soccer halves are a constant 45 min (format.regulation.periods is the half COUNT, not minutes)"""
    try:
        sb = scoreboard(league_key) or {}
        ev = next((x for x in sb.get("events") or [] if str(x.get("id")) == str(espn_event_id)), None)
        if not ev:
            return None
        comp = (ev.get("competitions") or [{}])[0]
        st = comp.get("status") or {}
        if ((st.get("type") or {}).get("state")) != "in":
            return None
        period = int(st.get("period") or 1)
        # format.regulation.periods is the COUNT of halves (2), not minutes per half —
        # the payload has no minutes-per-period field, so the half length is the constant 45.
        half = 45.0
        # sanity cap: never trust period beyond the declared number of regulation periods (+OT)
        _n_periods = int(((comp.get("format") or {}).get("regulation") or {}).get("periods") or 2)
        period = min(period, _n_periods + 2)
        clock = str(st.get("displayClock") or "0'")
        try:
            clock_min = float(clock.replace("'", "").replace("+", "").strip() or 0)
        except Exception:
            clock_min = 0.0
        elapsed = (period - 1) * half + clock_min
        return max(0.0, min(120.0, elapsed))
    except Exception:
        return None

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
            pos = (inj.get("athlete", {}).get("position") or {})
            out.append({
                "team": team_name,
                "athlete": inj.get("athlete", {}).get("displayName", "?"),
                "status": inj.get("status", "") or (inj.get("details", {}) or {}).get("fantasyStatus", {}).get("description", ""),
                "short": inj.get("shortComment", ""),
                "position": pos.get("abbreviation", "") or pos.get("name", ""),
                "updateDate": inj.get("updateDate") or "",  # ISO ts — feeds injury recency decay
            })
    return out


def prop_bets(league_key, event_id, competition_id, provider_id="100"):
    """ESPN core propBets (free, no key): per-athlete props with line (current.target) and
    over/under prices (odds.american). Returns [{player, market, point, price}].
    Props without a verifiable athlete name or real market odds are dropped — never
    fabricate a name or price."""
    sport, lg = SPORT_MAP[league_key]
    ref = f"{CORE}/{sport}/leagues/{lg}/events/{event_id}/competitions/{competition_id}/odds/{provider_id}/propBets?lang=en&region=us"
    d = _safe(_get, ref)
    if not d or not d.get("items"):
        return []
    out = []
    for it in d["items"]:
        ath_ref = (it.get("athlete") or {}).get("$ref", "")
        if not ath_ref:
            continue  # no athlete reference — cannot verify player name, skip
        ath = _safe(_get, ath_ref.replace("http://", "https://")) if _safe_url(ath_ref) else None
        player = (ath or {}).get("displayName", "?")
        if player == "?":
            continue  # unknown player — skip rather than fabricate a name
        t = (it.get("type") or {}).get("name", "prop")
        cur = it.get("current") or {}
        opn = it.get("open") or {}
        tgt = (cur.get("target") or {}).get("value")
        otgt = (opn.get("target") or {}).get("value")
        odds = it.get("odds") or {}
        am = odds.get("american") or {}
        val = am.get("value")
        # ESPN core propBets often omits prices — skip those props rather than inventing odds.
        try:
            price = int(float(val))
        except Exception:
            price = None
        if price is not None and tgt is not None:
            # Line movement (open→current target) is the only prop-specific signal available.
            # Small probability adjustment based on normalized line movement so props
            # differentiate instead of all scoring 0.5.
            move = 0.0
            if otgt is not None and otgt != 0:
                move = (tgt - otgt) / abs(otgt)
            move = max(-1.0, min(1.0, move))  # clamp
            model_prob = 0.5 + 0.05 * move  # ±5% max adjustment
            out.append({"player": player, "market": f"prop_{t.lower().replace(' ', '_')}", "point": float(tgt), "price": price, "model_prob": model_prob})
    return out


_TEAMS_CACHE = {}


def teams(league_key, limit=None):
    import time as _t
    _ck = (league_key, limit)
    _hit = _TEAMS_CACHE.get(_ck)
    if _hit and _t.time() - _hit[0] < 3600:
        return _hit[1]
    sport, lg = SPORT_MAP[league_key]
    q = f"?limit={limit}" if limit else ""
    d = _safe(_get, f"{SITE}/{sport}/{lg}/teams{q}")
    if not d:
        return []
    _out = ((d.get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams") or []
    _TEAMS_CACHE[_ck] = (_t.time(), _out)
    return _out


_TEAM_ADV_CACHE = {}


def team_season_advanced(league_key, season=2026):
    """Map team displayName -> {pace, off_rtg, def_rtg, net_rtg, efg, ts} from ESPN core
    team statistics (free, no key). One call per team (~30/league), parallel, cached 12h in-process
    + fetch_cache. off/def rtg = points per 100 estimated possessions. Returns {} on failure."""
    import time as _t
    from concurrent.futures import ThreadPoolExecutor
    sport, lg = SPORT_MAP[league_key]
    ck = (league_key, season)
    cached = _TEAM_ADV_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 43200:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"team_adv:v2:{league_key}:{season}", 43200)  # v2 = limit=1000 full team list; old key served a 100-team map for up to 12h
        if pv is not None:
            _TEAM_ADV_CACHE[ck] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    out = {}
    try:
        tlist = teams(league_key, limit=1000) or []  # NCAAB has 365 teams; limit=100 silently dropped most (Kansas -> None)
        def _one(t):
            tid = (t.get("team") or {}).get("id")
            name = (t.get("team") or {}).get("displayName", "")
            if not tid or not name:
                return name, None
            if sport == "soccer":
                # soccer core team statistics are behind a $ref: /v2/.../teams/{tid}/statistics -> .../statistics/0
                d0 = _safe(_get, f"{CORE}/{sport}/leagues/{lg}/seasons/{season}/types/1/teams/{tid}/statistics?lang=en&region=us") or {}
                ref = d0.get("$ref") or ""
                if ref.startswith("http"):
                    ref = ref.replace("http://", "https://")
                    ref = ref + ("/0?lang=en&region=us" if ref.endswith("statistics") else "?lang=en&region=us")
                    d = _safe(_get, ref) or {}
                else:
                    d = {}
                stats = {}
                for cat in ((d.get("splits") or {}).get("categories") or []):
                    for st in cat.get("stats") or []:
                        nm, val = st.get("name"), st.get("value")
                        if nm and isinstance(val, (int, float)):
                            stats[nm] = val
                if not stats:
                    return name, None
                gp = stats.get("gamesPlayed") or stats.get("games") or 0
                gf_pg = (stats.get("avgGoals") if stats.get("avgGoals") is not None else (stats.get("totalGoals") / gp if gp else None))
                ga_pg = (stats.get("avgGoalsConceded") if stats.get("avgGoalsConceded") is not None else (stats.get("goalsConceded") / gp if gp else None))
                xgf = stats.get("avgExpectedGoals"); xga = stats.get("avgExpectedGoalsConceded")
                off = xgf if xgf is not None else gf_pg
                deff = xga if xga is not None else ga_pg
                if off is None:
                    return name, None
                # scale to a points-ish rating: goals/game ~0.8-2.8 -> x50 puts it near 40-140 like off_rtg
                return name, {"pace": None, "off_rtg": off * 50.0, "def_rtg": (deff * 50.0 if deff is not None else None), "gf_pg": gf_pg, "ga_pg": ga_pg}
            d = _safe(_get, f"{CORE}/{sport}/leagues/{lg}/seasons/{season}/types/2/teams/{tid}/statistics/0?lang=en&region=us") or {}
            stats = {}
            for cat in ((d.get("splits") or {}).get("categories") or []):
                for st in cat.get("stats") or []:
                    nm, val = st.get("name"), st.get("value")
                    if nm and isinstance(val, (int, float)):
                        stats[nm] = val
            if not stats:
                return name, None
            return name, {
                "pace": stats.get("paceFactor"),
                # pointsPerEstimatedPossessions ~ offensive rating per 100 poss
                "off_rtg": (stats.get("pointsPerEstimatedPossessions") or 0) * 100 if stats.get("pointsPerEstimatedPossessions") else None,
                "efg": stats.get("effectiveFGPct"),
                "ts": stats.get("trueShootingPct"),
            }
        with ThreadPoolExecutor(max_workers=8) as ex:
            # overall deadline: bulk walk must not hang a cron run even if upstream stalls (per-call timeout bounds each, this bounds the aggregate)
            import concurrent.futures as _cf
            futs = {ex.submit(_one, t): t for t in tlist}
            for fut in _cf.as_completed(futs):
                try:
                    name, adv = fut.result(timeout=30)  # per-team bound; stragglers never block the aggregate
                except Exception:
                    continue
                if adv:
                    out[name] = adv
            for fut in futs:  # cancel any stragglers past the deadline
                if not fut.done():
                    fut.cancel()
    except Exception:
        pass
    if out:
        _TEAM_ADV_CACHE[ck] = (_t.time(), out)
        try:
            from .. import db as _dbmod
            _dbmod.cache_set(None, f"team_adv:v2:{league_key}:{season}", out)
        except Exception:
            pass
    return out


_PLAYER_STATS_CACHE = {}


def player_season_stats(league_key):
    """Map player displayName (lower) -> per-game season averages {PTS, REB, AST, ...} from ESPN
    core API (free). Walks each team's roster (1 call/team) then each athlete's statistics $ref
    (1 call/player) — cached 24h. Returns {} on any failure. Used to score player props off real
    player baselines instead of the 0.5 neutral default."""
    import time as _t
    cached = _PLAYER_STATS_CACHE.get(league_key)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    try:  # persistent across cold cron runs (24h TTL in the db)
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"player_stats:{league_key}", 86400)
        if pv is not None:
            _PLAYER_STATS_CACHE[league_key] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        # collect rosters (parallel per team), then athlete stats (parallel per player) —
        # ~500 calls sequential would take minutes; parallel(8) is ~30s, cached 24h
        tlist = teams(league_key, limit=1000) or []  # NCAAB has 365 teams; limit=100 silently dropped most rosters
        # 2026-12-10: do NOT silently truncate the roster list — a partial roster ships partial
        # baselines that look authoritative. Instead bound the PHASE by wall-clock: if the fan-out
        # can't finish within the budget, skip it entirely and degrade to neutral baselines
        # (the docstring already promises that on failure). Deadline passed in via env from main.
        import os as _os
        _deadline = float(_os.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
        _t0 = _t.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(lambda t=t: _safe(_get, f"{SITE}/{sport}/{lg}/teams/{(t.get('team') or {}).get('id')}/roster?limit=50") or {}): ((t.get('team') or {}).get('displayName') or "") for t in tlist}
            from concurrent.futures import as_completed as _ac
            rosters = []  # (team_display_name, roster_payload) — team kept so stats carry _team for prop identity
            for fut in _ac(list(futs)):
                if _deadline and _t.time() > _deadline:  # env deadline is an absolute epoch (main.py sets time.time()+30)
                    for _f in futs: _f.cancel()
                    rosters = None
                    break
                rosters.append((futs.get(fut, ""), fut.result()))
            if rosters is None:
                return {}  # cold-cache + time pressure: neutral baseline, warm run fills the cache
        players, seen = [], set()
        for _ros_team, ros in rosters:
            for a in ros.get("athletes") or []:
                name, aid = (a.get("displayName") or "").lower(), a.get("id")
                if name and aid and name not in seen:
                    seen.add(name)
                    players.append((name, aid, ((a.get("position") or {}).get("abbreviation") or ""), _ros_team))  # 2026-12-03: keep _pos for per-position DvP; _team for prop attribution
        import os as _os2
        _deadline2 = float(_os2.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
        _t02 = _t.time()

        def _fetch_stats(item):
            name, aid, pos, _team = item
            det = _safe(_get, f"{CORE}/{sport}/leagues/{lg}/athletes/{aid}") or {}
            sref = (det.get("statistics") or {}).get("$ref")
            # 2026-12-03: the athlete $ref pins to seasons/2026/types/1, which for current
            # players returns only ~4 appearances (wrong season/type). The un-pinned
            # league-level statistics/0 returns the real current-season totals.
            if sport == "soccer" and sref:
                sref = f"{CORE}/{sport}/leagues/{lg}/athletes/{aid}/statistics/0"
            if not sref or not _safe_url(sref):
                return name, None, pos, _team
            st = _safe(_get, sref.replace("http://", "https://")) or {}
            per = {}
            for cat in ((st.get("splits") or {}).get("categories") or []):
                for x in cat.get("stats") or []:
                    nm, val = x.get("name"), x.get("value")
                    if nm and isinstance(val, (int, float)):
                        if nm.lower().startswith("avg"):
                            per[nm] = val
                        else:
                            per.setdefault("_tot", {})[nm] = val  # 2026-12-03: soccer core stats carry totals, not avg*
            return name, per, pos, _team

        import concurrent.futures as _cf  # 2026-12-20 FIX: _cf was only imported in player_last5; player_season_stats used it without import -> NameError -> 0 players
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_fetch_stats, item): item for item in players}
            _pending = set(futs)
            _started = {f: _t.time() for f in _pending}
            from concurrent.futures import wait, FIRST_COMPLETED as _FC
            while _pending:
                # overall deadline: if wall-clock pressure kills the fan-out,
                # bail entirely and degrade to neutral baselines
                if _deadline2 and _t.time() > _deadline2:
                    for _f in list(_pending):
                        _f.cancel()  # with-exit would otherwise drain the whole queue
                    break
                _done, _pending = wait(_pending, timeout=2, return_when=_FC)
                _now = _t.time()
                _to_cancel = [f for f in _pending if _now - _started[f] > 120]
                for _f in _to_cancel:
                    _item = futs[_f]
                    print(f"[espn] athlete {_item[0]} hung (>120s) — cancelling", flush=True)
                    _f.cancel()
                    _pending.discard(_f)
                for fut in _done:
                    try:
                        name, per, pos, _team_name = fut.result(timeout=5)
                    except Exception:
                        continue
                    if per:
                        out[name] = {
                            "PTS": per.get("avgPoints"),
                            "REB": per.get("avgRebounds"),
                            "AST": per.get("avgAssists"),
                            # football baselines — NFL watchlist props (receptions, anytime TD)
                            "REC": per.get("avgReceptions"),
                            "TD": per.get("avgTouchdowns"),
                            "RUSH_YDS": per.get("avgRushingYards"),
                            "PASS_YDS": per.get("avgPassingYards") or per.get("avgYardsPassing"),
                            "COMP": per.get("avgCompletions") or per.get("avgPassCompletions") or per.get("avgCompletedPasses"),
                            "RUSH_ATT": per.get("avgRushingAttempts") or per.get("avgRushAttempts"),
                            "PASS_ATT": per.get("avgPassingAttempts") or per.get("avgPassAttempts"),
                            "REC_YDS": per.get("avgReceivingYards"),
                            # hockey / NBA / MLB extras (ESPN core names differ per league)
                            "GOALS": per.get("avgGoals"),
                            "SHOTS": per.get("avgShots") or per.get("avgShotsOnGoal"),
                            "SAVES": per.get("avgSaves"),
                            "SV_PCT": per.get("avgSavePct") or per.get("savePct"),
                            "3PM": per.get("avgThreePointFieldGoalsMade") or per.get("avgThreesMade"),
                            # 2026-12-09 (swarm #1): 3PA per game — volume drives 3PM, market prices makes
                            "FG3A": per.get("avgThreePointFieldGoalsAttempted") or per.get("avgThreesAttempted") or per.get("avgThreePointAttempts"),
                            "FG3_PCT": per.get("threePointFieldGoalPct") or per.get("avgThreePointPct") or per.get("threePointPct"),
                            "STL": per.get("avgSteals"),
                            "BLK": per.get("avgBlocks"),
                            "MIN": per.get("avgMinutes"),
                            "HITS": per.get("avgHits"),
                            "TB": per.get("avgTotalBases"),
                            "HR": per.get("avgHomeRuns"),
                            "RBI": per.get("avgRunsBattedIn"),
                            "K": per.get("avgStrikeouts"),
                            # soccer (ESPN core avg names): goals/shots/xG per game
                            "SOCCER_GOALS": per.get("avgGoals"),
                            "SOCCER_SHOTS": per.get("avgShots") or per.get("avgShotsOnGoal"),
                            "XG": per.get("avgExpectedGoals") or per.get("avgXg") or per.get("avgxG"),
                            # 2026-12-11: NBA usage rate (offensive load %) for usage-cliff signal
                            "USAGE": per.get("usageRate"),
                        }
                        # 2026-12-03: soccer core stats arrive as SEASON TOTALS (totalGoals, shotAssists,
                        # appearances), not avg* — derive per-game rates here. shotAssists is ESPN's
                        # assist proxy (goalAssists only exists per-game in boxscores). Without this,
                        # soccer player_stats was {} and every soccer prop shipped at flat 0.518.
                        _tot = per.get("_tot") or {}
                        _apps = _tot.get("appearances") or per.get("avgAppearances")
                        if _tot and _apps:
                            _gp = float(_apps)
                            out[name]["SOCCER_GOALS"] = (_tot.get("totalGoals") or 0) / _gp
                            out[name]["GOALS"] = out[name]["SOCCER_GOALS"]
                            out[name]["AST"] = (_tot.get("shotAssists") or 0) / _gp * 0.15  # core has no goalAssists; shotAssists overstates true assists ~6x (McGinn 1.20->0.18 vs ledger-true 0.31). Last-5 boxscore goalAssists remains the sharper per-game source.
                            out[name]["SHOTS"] = sum((_tot.get(k) or 0) for k in ("shotsOnTarget", "shotsOffTarget", "blockedShots", "leftFootedShots", "rightFootedShots", "shotsHeaded", "freeKickShots", "shotsOnPost")) / _gp
                            out[name]["SOT"] = (_tot.get("shotsOnTarget") or 0) / _gp  # on-target only; SHOTS above is total attempts
                            # 2026-12-03: fouls/cards per game for the player_fouls / player_to_receive_card
                            # markets. CARDS weights a red 2x (a red guarantees the booking market hits).
                            out[name]["FOULS"] = (_tot.get("foulsCommitted") or 0) / _gp
                            out[name]["CARDS"] = ((_tot.get("yellowCards") or 0) + 2 * (_tot.get("redCards") or 0)) / _gp
                            if pos in ("G", "GK") and _tot.get("saves"):
                                out[name]["SAVES"] = _tot["saves"] / _gp
                            _mins = (_tot.get("timeEnded") or 0) - (_tot.get("timeStarted") or 0)
                            if _mins > 0:
                                out[name]["MIN"] = round((_mins / 60.0) / _gp, 1)
                        # combo props (PRA/PR/PA) = sums of components; compute so score.py's
                        # prop baseline finds them instead of None
                        def _f(x):
                            try:
                                return float(x)
                            except (TypeError, ValueError):
                                return None
                        _p, _r, _a = _f(out[name].get("PTS")), _f(out[name].get("REB")), _f(out[name].get("AST"))
                        if None not in (_p, _r, _a):
                            out[name]["PRA"] = round(_p + _r + _a, 2)
                        if None not in (_p, _r):
                            out[name]["PR"] = round(_p + _r, 2)
                        if None not in (_p, _a):
                            out[name]["PA"] = round(_p + _a, 2)
                        if pos:
                            out[name]["_pos"] = pos  # 2026-12-03: per-position DvP key
                        if _team_name:
                            out[name]["_team"] = _team_name  # prop->team attribution for summaries/rest/defense
    except Exception as e:
        print(f"player_season_stats {league_key} failed: {type(e).__name__}")  # no raw exception text (keeps logs uniform with _redact)
    _PLAYER_STATS_CACHE[league_key] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, f"player_stats:{league_key}", out)
    except Exception:
        pass
    return out
def standings(league_key):
    """Map team displayName -> {wins, losses, win_pct, streak, point_diff} from the
    web API standings. ONE HTTP call, cached 6h. Used for opponent-quality (SOS) context."""
    from ..engine.cache import get_cache_manager
    cache = get_cache_manager()
    cached = cache.get("standings", league_key)
    if cached is not None:
        return cached
    # persistent cache across cold cron runs (Actions restores statscout.db via cache)
    from .. import db as _dbmod
    try:
        pv = _dbmod.cache_get(None, f"standings:{league_key}", 21600)
        if pv is not None:
            cache.set("standings", league_key, pv, ttl=21600)
            return pv
    except Exception:
        pass
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        d = _safe(_get, f"{WEB.replace('site/v2', 'v2')}/{sport}/{lg}/standings") or _safe(_get, f"https://site.web.api.espn.com/apis/v2/sports/{sport}/{lg}/standings")
        def walk(obj):
            if isinstance(obj, dict):
                if isinstance(obj.get("entries"), list) and obj["entries"]:
                    for e in obj["entries"]:
                        name = (e.get("team") or {}).get("displayName", "")
                        if not name:
                            continue
                        s = {x.get("name"): x.get("value") for x in e.get("stats", [])}
                        out[name] = {
                            "wins": s.get("wins", 0), "losses": s.get("losses", 0),
                            "win_pct": s.get("winPercent", 0.5),
                            "streak": s.get("streak", ""),
                            "point_diff": s.get("pointDifferential", 0),
                            "playoff_seed": s.get("playoffSeed"),
                            "games_behind": s.get("gamesBehind"),
                            # 2026-12-09: clinch/eliminated — verified against the live NFL standings
                            # payload: ESPN ships "clincher" (magic-number style; None once locked)
                            # and "eliminatedDate". clincher None + low seed = clinched; a set
                            # eliminatedDate = out. Keep the common variants as fallbacks.
                            "playoff_clinched": (s.get("clincher") is None and s.get("playoffSeed") is not None and (s.get("playoffSeed") or 99) <= 8) or s.get("clinchedPlayoffSpot") or s.get("playoffClinched") or s.get("clinched"),
                            "eliminated": bool(s.get("eliminatedDate")) or s.get("eliminatedFromPlayoffRace") or s.get("playoffEliminated") or s.get("eliminated"),
                        }
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
        if d:
            walk(d)
    except Exception:
        pass
    from ..engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("standings", league_key, out, ttl=21600)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, f"standings:{league_key}", out)
    except Exception:
        pass
    return out
WEB = "https://site.web.api.espn.com/apis/site/v2/sports"


CITY_COORDS = {  # metro centroids for NOAA weather (indoor venues skip weather anyway)
    "Baltimore": (39.29, -76.61), " Buffalo": (42.89, -78.88), "Kansas City": (39.10, -94.58),
    "Green Bay": (44.50, -88.06), "Chicago": (41.88, -87.63), "Detroit": (42.33, -83.05),
    "Atlanta": (33.75, -84.39), "Arlington": (32.75, -97.11), "Los Angeles": (34.05, -118.24),
    "San Francisco": (37.77, -122.42), "Denver": (39.74, -104.99), "Pittsburgh": (40.44, -80.00),
    "Houston": (29.76, -95.37), "Las Vegas": (36.17, -115.14), "Minneapolis": (44.98, -93.27),
    "Cincinnati": (39.10, -84.51), "Nashville": (36.16, -86.78), "Seattle": (47.61, -122.33),
    "New York": (40.71, -74.01), "Boston": (42.36, -71.06), "Toronto": (43.65, -79.38),
    "Cleveland": (41.50, -81.69), "Phoenix": (33.45, -112.07), "Portland": (45.52, -122.68),
    "Sacramento": (38.58, -121.49), "San Antonio": (29.42, -98.49), "Orlando": (28.54, -81.38),
    "Miami": (25.76, -80.19), "Charlotte": (35.23, -80.84), "New Orleans": (29.95, -90.07),
    "Oakland": (37.80, -122.27), "Glendale": (33.54, -112.26), "Landover": (38.91, -76.86),
}
# Elevation (ft) for cities with altitude effects. Visitors fatigue late in high-altitude games.
ALTITUDE_FT = {
    "Denver": 5280, "Salt Lake City": 4226, "Phoenix": 1086, "Albuquerque": 5312,
    "El Paso": 3762, "Las Vegas": 2001, "Boise": 2700, "Laramie": 7220,
    "Lubbock": 3282, "Colorado Springs": 6035, "Provo": 4528, "Spokane": 1909, "Reno": 4505,
}


def city_altitude(city: str):
    if not city:
        return 0
    if city in ALTITUDE_FT:
        return ALTITUDE_FT[city]
    for candidate in (" ".join(city.split()[:-1]) if " " in city else city, city.split()[0]):
        if candidate in ALTITUDE_FT:
            return ALTITUDE_FT[candidate]
    return 0


def team_cities(league_key):
    """Map team displayName -> city name. ONE HTTP call (teams list), cached 24h.
    Weather then uses CITY_COORDS centroid — no per-team venue fetches."""
    from ..engine.cache import get_cache_manager
    cache = get_cache_manager()
    cached = cache.get("team_cities", league_key)
    if cached is not None:
        return cached
    try:  # persistent 24h across cold cron runs
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"team_cities:{league_key}", 86400)
        if pv is not None:
            cache.set("team_cities", league_key, pv, ttl=86400)
            return pv
    except Exception:
        pass
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        lst = _safe(_get, f"{WEB}/{sport}/{lg}/teams")
        for entry in (((lst.get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams") or [] if lst else []):
            t = entry.get("team", {})
            name = t.get("displayName", "")
            loc = t.get("location", "")
            if name:
                out[name] = loc or name.split()[-1]  # 'Baltimore Ravens' -> 'Ravens'? no: use location field
                out[name] = t.get("location") or name
    except Exception:
        pass
    from ..engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("team_cities", league_key, out, ttl=86400)
    try:
        from .. import db as _dbmod
        if out:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, f"team_cities:{league_key}", out)
    except Exception:
        pass
    return out


def city_coords(city: str):
    """Lat/lon for a city name, stripped of team suffixes ('Baltimore' from 'Baltimore Ravens')."""
    if not city:
        return None
    c = city.strip()
    if c in CITY_COORDS:
        return CITY_COORDS[c]
    # try first word (handles 'San Francisco 49ers' -> 'San'? no; try full minus last word)
    for candidate in (c, " ".join(c.split()[:-1]) if " " in c else c, c.split()[0]):
        if candidate in CITY_COORDS:
            return CITY_COORDS[candidate]
    return None


_BOX_CACHE = {}
_EVENT_DETAIL_CACHE = {}  # 2026-12-05: was referenced but never defined — NameError swallowed on every event_details/inactives call


def boxscore_player_stats(league_key, espn_event_id):
    """Per-player box score for a finished event: {player_name_lower: {PTS, REB, AST, ...}}.
    From the free site summary endpoint. Cached 24h. Returns {} if unavailable."""
    import time as _t
    cached = _BOX_CACHE.get((league_key, espn_event_id))
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        d = _safe(_get, f"{WEB}/{sport}/{lg}/summary?event={espn_event_id}")
        if not d:
            return {}
        players_blocks = (d.get("boxscore", {}).get("players") or [])
        if players_blocks:
            # Merge ALL stat categories (not just [0]): NFL boxes split passing/rushing/
            # receiving, and [0] alone starved REC/RUSH_YDS last5+gamelog. Raw names are
            # canonicalized per (category, raw) so YDS resolves by block, not collision.
            _CATMAP = {
                ("passing", "YDS"): "PASS_YDS", ("passing", "CMP"): "COMP", ("passing", "COMP"): "COMP",
                ("passing", "ATT"): "PASS_ATT", ("passing", "TD"): "TD",
                ("rushing", "YDS"): "RUSH_YDS", ("rushing", "ATT"): "RUSH_ATT", ("rushing", "TD"): "RUSH_TD",
                ("receiving", "REC"): "REC", ("receiving", "YDS"): "REC_YDS", ("receiving", "TD"): "REC_TD",
                ("general", "G"): "GOALS", ("general", "SOG"): "SHOTS", ("general", "SHOTS"): "SHOTS",
                ("general", "SV"): "SAVES", ("general", "SA"): "SHOTS_AGAINST",
            }
            _RAW_KNOWN = {"PTS", "REB", "AST", "MIN", "FG3A", "3PM", "STL", "BLK", "TO", "PF",
                          "REC", "TD", "SHOTS", "SOT", "GOALS", "SAVES", "HITS", "K", "HR", "RBI",
                          "TB", "AB", "R", "H", "SB", "BB", "COMP", "INT", "SACKS", "FOULS"}
            for team in players_blocks:
                _tabbr = ((team.get("team") or {}).get("abbreviation") or "").lower()  # 2026-12-04: player-H2H attribution
                for stat_block in (team.get("statistics") or []):
                    _cat = str(stat_block.get("name") or "").lower()
                    names = stat_block.get("names") or []
                    for a in stat_block.get("athletes", []):
                        ath = a.get("athlete") or {}
                        pname = (ath.get("displayName") or "").lower()
                        if not pname:
                            continue
                        stats = a.get("stats") or []
                        entry = out.setdefault(pname, {})
                        for i in range(min(len(names), len(stats))):
                            _raw = names[i]
                            if not _raw:
                                continue
                            _canon = _CATMAP.get((_cat, str(_raw).upper())) or (str(_raw).upper() if str(_raw).upper() in _RAW_KNOWN else None)
                            if _canon:
                                entry[_canon] = stats[i]
                        entry["_dnp"] = bool(a.get("didNotPlay")) or "DNP" in str(a.get("reason") or "").upper()
                        entry["_pos"] = (ath.get("position") or {}).get("abbreviation") or ""
                        entry["_starter"] = bool(a.get("starter"))
                        entry["_aid"] = str(ath.get("id") or "")
                        entry["_team"] = _tabbr
            for _e in out.values():
                _tds = [float(_e[k]) for k in ("TD", "RUSH_TD", "REC_TD") if _e.get(k) not in (None, "", "--")]
                if _tds:
                    try:
                        _e["TD"] = sum(_tds) if _e.get("TD") is None else _e["TD"]
                    except (TypeError, ValueError):
                        pass
        elif sport == "soccer":
            # 2026-12-03: soccer summaries carry per-athlete stats under rosters[].roster[]
            # (flat list; stats are name/value dicts, not parallel arrays). Without this the
            # soccer player cache was always {} and every soccer prop shipped at flat 0.518
            # (12 losses, ids 6-17). Map to the keys score.py's prop lookup reads:
            # player_goals/player_goal_scorer_anytime -> GOALS/SOCCER_GOALS,
            # player_shots_on_goal -> SHOTS, player_assists -> AST, player_saves -> SAVES.
            _SOCCER_MAP = {"totalGoals": "GOALS", "goalAssists": "AST", "shotsOnTarget": "SOT",
                           "totalShots": "SHOTS", "saves": "SAVES", "foulsCommitted": "FOULS",
                           "yellowCards": "YELLOW", "redCards": "RED"}
            for rblock in (d.get("rosters") or []):
                for a in (rblock.get("roster") or []):
                    ath = a.get("athlete") or {}
                    pname = (ath.get("displayName") or "").lower()
                    if not pname:
                        continue
                    entry = {}
                    for s in (a.get("stats") or []):
                        nm = s.get("name")
                        if nm in _SOCCER_MAP:
                            try:
                                v = float(s.get("value") or 0)
                                entry[_SOCCER_MAP[nm]] = v
                                if nm == "totalGoals":
                                    entry["SOCCER_GOALS"] = v  # anytime-goalscorer path reads this key
                            except (TypeError, ValueError):
                                pass
                    entry["CARDS"] = entry.get("YELLOW", 0.0) + 2.0 * entry.get("RED", 0.0)
                    # minutes: starter ~90, subbed out at subbedOut minute, subbed in + (90 - subbedIn)
                    if a.get("subbedOut"):
                        try:
                            entry["MIN"] = float(a["subbedOut"])
                        except (TypeError, ValueError):
                            entry["MIN"] = 90.0
                    elif a.get("subbedIn") is not None:
                        try:
                            entry["MIN"] = max(0.0, 90.0 - float(a["subbedIn"]))
                        except (TypeError, ValueError):
                            entry["MIN"] = 45.0
                    else:
                        entry["MIN"] = 90.0
                    entry["_dnp"] = not a.get("active", True)
                    entry["_pos"] = (a.get("position") or {}).get("abbreviation") or ""
                    entry["_starter"] = bool(a.get("starter"))
                    entry["_aid"] = str(ath.get("id") or "")
                    out[pname] = entry
    except Exception:
        pass
    if out:
        _BOX_CACHE[(league_key, espn_event_id)] = (_t.time(), out)
    return out


def event_details(league_key, espn_event_id):
    """2026-12-04: per-event venue + officials from the free site summary endpoint.
    Returns {"venue_id", "venue_name", "grass", "referee", "umpire_hp"}. Cached 6h. {} on failure.
    NOTE: venue.indoor is absent on live payloads — grass is the real surface signal."""
    import time as _t
    cached = _EVENT_DETAIL_CACHE.get((league_key, espn_event_id))
    if cached and _t.time() - cached[0] < 21600:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        d = _safe(_get, f"{WEB}/{sport}/{lg}/summary?event={espn_event_id}", timeout=10)
        if d:
            gi = d.get("gameInfo") or {}
            v = gi.get("venue") or {}
            if isinstance(v, dict) and (v.get("id") or v.get("fullName")):
                out["venue_id"] = str(v.get("id") or v.get("fullName"))
                out["venue_name"] = v.get("fullName")
                out["grass"] = v.get("grass")
            for o in gi.get("officials") or []:
                pos = ((o.get("position") or {}).get("name") or "").lower()
                if pos == "referee" and o.get("fullName"):
                    out["referee"] = o["fullName"]; break
                if "home plate" in pos and o.get("fullName"):
                    out["umpire_hp"] = o["fullName"]
    except Exception:
        pass
    if out:
        _EVENT_DETAIL_CACHE[(league_key, espn_event_id)] = (_t.time(), out)
    return out


def event_inactives(league_key, espn_event_id):
    """2026-12-05: per-event injury list for this game, from the league injuries endpoint filtered to the
    event's teams (live-verified 2026-12-05: site summary carries no per-game inactives).
    Cached 30min. Returns ["Name (POS): STATUS", ...]. [] on failure."""
    import time as _t
    key = (league_key, espn_event_id)
    cached = _EVENT_DETAIL_CACHE.get(("inactives",) + key)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = []
    try:
        # 2026-12-05 live-verified: the site summary payload carries NO per-game inactives/injuries
        # (NFL tested); the league injuries endpoint is the only free source — filter it to THIS
        # event's teams via one scoreboard lookup. Cached 30min.
        _sb = _safe(_get, f"{SITE}/{sport}/{lg}/scoreboard") or {}
        _mine = next((e for e in _sb.get("events") or [] if str(e.get("id")) == str(espn_event_id)), None)
        if _mine is None:
            return []  # scoreboard fetched without a dates param — non-today events miss here; without
                       # this guard the empty _teams set short-circuits and the WHOLE league injury
                       # list would be returned as this game's scratches
        _teams = set()
        if _mine:
            for _c in ((_mine.get("competitions") or [{}])[0].get("competitors") or []):
                _ab = ((_c.get("team") or {}).get("abbreviation") or "").lower()
                _dn = ((_c.get("team") or {}).get("displayName") or "").lower()
                if _ab: _teams.add(_ab)
                if _dn: _teams.add(_dn)
        for i in injuries(league_key) or []:
            _tm = (i.get("team") or "").lower()
            if _teams and not any(t and (t in _tm or _tm in t) for t in _teams):
                continue
            ath = i.get("athlete") or ""
            pos = (i.get("position") or "").upper()
            st = (i.get("status") or "").upper()
            # 2026-12-05 live-verified: the injuries payload marks nearly everyone ACTIVE — only keep
            # actionable statuses; ACTIVE/DAY-TO-DAY noise would swamp the LLM context
            # keep QUESTIONABLE* — it is the game-time-decision signal; only drop clean statuses
            if ath and st and not st.startswith(("ACTIVE", "PROBABLE")): 
                out.append(f"{ath} ({pos}): {st}" if pos else f"{ath}: {st}")
    except Exception:
        pass
    if out:
        _EVENT_DETAIL_CACHE[("inactives",) + key] = (_t.time(), out)
    return out


_YESTERDAY_BULLPEN_CACHE = {}
def yesterday_bullpen_usage(league_key, date_iso):
    """2026-12-05: MLB bullpen fatigue. For each team's YESTERDAY game, sum relief-pitcher
    innings + appearances from the free summary endpoint's boxscore pitching block.
    Returns {team_displayName: {"relief_ip": float, "relief_app": int, "game_id": str}} keyed by
    DISPLAY NAME (matches ev home/away team names). Innings "X.Y" parsed as X + Y/3 (2.1 = 2 1/3).
    Cached 24h per date. {} on failure."""
    import time as _t
    cached = _YESTERDAY_BULLPEN_CACHE.get((league_key, date_iso))
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        sb = _safe(_get, f"{SITE}/{sport}/{lg}/scoreboard?dates={date_iso.replace('-', '')}")
        for ev in (sb or {}).get("events") or []:
            st = ((ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
            if st.get("state") not in ("post", "final"):
                continue  # only finished games count toward fatigue
            eid = ev.get("id")
            d = _safe(_get, f"{WEB}/{sport}/{lg}/summary?event={eid}")
            if not d:
                continue
            for team in (d.get("boxscore") or {}).get("teams") or []:
                _tname = (team.get("team") or {}).get("displayName") or ""
                _tabbr = ((team.get("team") or {}).get("abbreviation") or "").lower()
                if not _tname and not _tabbr:
                    continue
                _key = _tname or _tabbr
                rec = out.setdefault(_key, {"relief_ip": 0.0, "relief_app": 0, "game_id": str(eid)})
                if _tabbr and _tname and _tabbr != _key:
                    out[_tabbr] = rec  # alias abbr -> same record so both lookups hit
                # pitching athletes live under boxscore.players[].statistics where the
                # position is P/REL; the summary payload nests them per team in
                # boxscore.players[].statistics with names[] — walk athletes directly.
                for pteam in (d.get("boxscore") or {}).get("players") or []:
                    if ((pteam.get("team") or {}).get("abbreviation") or "").lower() != _tabbr:
                        continue  # strict abbr match — the _tabbr-empty fallback double-counted both teams' players into one record
                    stat_block = (pteam.get("statistics") or [{}])[0]
                    names = stat_block.get("names") or []
                    for a in stat_block.get("athletes") or []:
                        ath = a.get("athlete") or {}
                        pos = ((ath.get("position") or {}).get("abbreviation") or "").upper()
                        if pos not in ("P", "SP", "RP", "REL", "CL"):
                            continue
                        stats = a.get("stats") or []
                        entry = {names[i]: stats[i] for i in range(min(len(names), len(stats))) if names[i]}
                        starter = bool(a.get("starter"))
                        ip_raw = entry.get("IP") or entry.get("inningsPitched") or "0"
                        try:
                            _ips = str(ip_raw).strip()
                            if "." in _ips and _ips.split(".", 1)[1].isdigit():  # baseball notation: "2.1" = 2 1/3, "2.2" = 2 2/3
                                _w, _f = _ips.split(".", 1)
                                ip = float(_w or 0) + int(_f) / 3.0
                            else:
                                ip = float(_ips)
                        except (TypeError, ValueError):
                            ip = 0.0
                        if not starter:
                            rec["relief_ip"] += ip
                            rec["relief_app"] += 1
    except Exception:
        pass
    if out:
        _YESTERDAY_BULLPEN_CACHE[(league_key, date_iso)] = (_t.time(), out)
    return out

def bullpen_usage_3day(league_key, today_iso=None):
    """2026-12-10: 3-day rolling relief IP/appearances per team = sum of yesterday_bullpen_usage
    over the last 3 finished days (each day cached 24h, so this is ~3 scoreboard calls on day 1).
    Returns {team: {"relief_ip_3d": float, "relief_app_3d": int}}. {} on failure."""
    import datetime as _dt
    if today_iso is None:
        today_iso = _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    out = {}
    for _d in range(1, 4):
        _iso = (_dt.date.fromisoformat(today_iso) - _dt.timedelta(days=_d)).isoformat()
        _day = yesterday_bullpen_usage(league_key, _iso) or {}
        for _k, _rec in _day.items():
            _o = out.setdefault(_k, {"relief_ip_3d": 0.0, "relief_app_3d": 0})
            _o["relief_ip_3d"] += float(_rec.get("relief_ip") or 0.0)
            _o["relief_app_3d"] += int(_rec.get("relief_app") or 0)
    return out

_YESTERDAY_STARTER_IP_CACHE = {}
def yesterday_starting_pitcher_ip(league_key, date_iso):
    """2026-12-09: {team_displayName_or_abbr: starter IP} from yesterday's finished MLB games.
    A starter who threw <2 IP yesterday signals an opener/bullpen game today (#9). Same
    scoreboard+summary walk as yesterday_bullpen_usage; cached 24h. {} on failure."""
    import time as _t
    ck = (league_key, date_iso)
    cached = _YESTERDAY_STARTER_IP_CACHE.get(ck)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        sb = _safe(_get, f"{SITE}/{sport}/{lg}/scoreboard?dates={date_iso.replace('-', '')}")
        for ev in (sb or {}).get("events") or []:
            st = ((ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
            if st.get("state") not in ("post", "final"):
                continue
            eid = ev.get("id")
            d = _safe(_get, f"{WEB}/{sport}/{lg}/summary?event={eid}")
            if not d:
                continue
            for pteam in (d.get("boxscore") or {}).get("players") or []:
                _tabbr = ((pteam.get("team") or {}).get("abbreviation") or "").lower()
                _tname = ((pteam.get("team") or {}).get("displayName") or "")
                if not (_tname or _tabbr):
                    continue
                stat_block = (pteam.get("statistics") or [{}])[0]
                names = stat_block.get("names") or []
                for a in stat_block.get("athletes") or []:
                    if not a.get("starter"):
                        continue
                    entry = {names[i]: (a.get("stats") or [])[i] for i in range(min(len(names), len(a.get("stats") or []))) if names[i]}
                    ip_raw = entry.get("IP") or entry.get("inningsPitched") or "0"
                    try:
                        _ips = str(ip_raw).strip()
                        if "." in _ips and _ips.split(".", 1)[1].isdigit():
                            _w, _f = _ips.split(".", 1)
                            ip = float(_w or 0) + int(_f) / 3.0
                        else:
                            ip = float(_ips)
                    except (TypeError, ValueError):
                        ip = 0.0
                    out[_tname or _tabbr] = ip
                    if _tabbr and _tname:
                        out[_tabbr] = ip
    except Exception:
        pass
    if out:
        _YESTERDAY_STARTER_IP_CACHE[ck] = (_t.time(), out)
    return out


# ----------------------------------------------------------------------
# Player Gamelog (expanded history via nba-api / nflverse)
# ----------------------------------------------------------------------
def player_gamelog(league_key: str, n: int = 20) -> Dict:
    """
    Fetch player game logs for last N games using league-specific free APIs.
    Returns dict: player_name -> [{game_date, opponent, stats...}, ...]
    """
    import time as _t
    cache_key = f"player_gamelog:{league_key}:{n}"
    try:
        from .. import db as _dbmod
        cached = _dbmod.cache_get(None, cache_key, 86400)
        if cached is not None:
            return cached
    except Exception:
        pass
    
    sport, lg = SPORT_MAP.get(league_key, ("", ""))
    out = {}
    
    if sport == "basketball" and "nba" in lg:
        # NBA: use nba-api for game logs
        try:
            from nba_api.stats.endpoints import playergamelog, leaguegamelog
            from nba_api.stats.static import players
            
            # Derive current NBA season from date
            import datetime as _dt
            today = _dt.date.today()
            if today.month >= 10:
                season = f"{today.year}-{str(today.year + 1)[-2:]}"
            else:
                season = f"{today.year - 1}-{str(today.year)[-2:]}"
            
            # Get today's game IDs to filter players (performance: only fetch players with games today)
            today_iso = today.isoformat()
            player_ids_today = set()
            try:
                gl = leaguegamelog.LeagueGameLog(season=season, season_type_all_star='Regular Season', date_from=today_iso, date_to=today_iso)
                data = gl.get_dict()
                rows = (gl.get('resultSets', [{}])[0]).get('rowSet', [])
                hdr = (gl.get('resultSets', [{}])[0]).get('headers', [])
                # Headers: SEASON_ID, TEAM_ID, TEAM_ABBREVIATION, TEAM_NAME, GAME_ID, GAME_DATE, MATCHUP, WL, MIN, ...
                # Get team IDs playing today
                team_ids_today = set()
                game_ids_today = set()
                for row in rows:
                    game_ids_today.add(row[4])  # GAME_ID
                    team_ids_today.add(row[1])   # TEAM_ID
                
                # Now get boxscores for today's games to get player IDs
                from nba_api.stats.endpoints import boxscoretraditionalv2
                for gid in game_ids_today:
                    try:
                        bx = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=gid).get_dict()
                        rows_bx = (bx.get('resultSets', [{}])[0]).get('rowSet', [])
                        for r in rows_bx:
                            player_ids_today.add(r[4])  # PLAYER_ID
                    except Exception:
                        continue
            except Exception:
                # Fallback: use all active players if filtering fails
                pass
            
            # Get active players - filter to today's players if we have them
            all_players = players.get_active_players()
            if player_ids_today:
                all_players = [p for p in all_players if p.get('id') in player_ids_today]
            
            # Map headers to indices for safety (verified against nba-api PlayerGameLog)
            HDR_MAP = {
                'date': 3, 'matchup': 4, 'wl': 5, 'min': 6,
                'fgm': 7, 'fga': 8, 'fg_pct': 9,
                'fg3m': 10, 'fg3a': 11, 'fg3_pct': 12,
                'ftm': 13, 'fta': 14, 'ft_pct': 15,
                'oreb': 16, 'dreb': 17, 'reb': 18,
                'ast': 19, 'stl': 20, 'blk': 21,
                'tov': 22, 'pf': 23, 'pts': 24,
                'plus_minus': 25,
            }
            
            out = {}
            for p in all_players:
                try:
                    pid = p.get('id')
                    name = p.get('full_name', '').lower()
                    if not pid or not name:
                        continue
                    
                    gl = playergamelog.PlayerGameLog(
                        player_id=pid,
                        season=season,
                        season_type_all_star='Regular Season'
                    ).get_dict()
                    
                    rs = (gl.get('resultSets', [{}])[0])
                    rows = rs.get('rowSet', [])
                    if not rows:
                        continue
                    
                    games = []
                    for row in rows[:20]:
                        games.append({
                            'date': row[HDR_MAP['date']],
                            'matchup': row[HDR_MAP['matchup']],
                            'wl': row[HDR_MAP['wl']],
                            'min': row[HDR_MAP['min']],
                            'fgm': row[HDR_MAP['fgm']],
                            'fga': row[HDR_MAP['fga']],
                            'fg_pct': row[HDR_MAP['fg_pct']],
                            'fg3m': row[HDR_MAP['fg3m']],
                            'fg3a': row[HDR_MAP['fg3a']],
                            'fg3_pct': row[HDR_MAP['fg3_pct']],
                            'ftm': row[HDR_MAP['ftm']],
                            'fta': row[HDR_MAP['fta']],
                            'ft_pct': row[HDR_MAP['ft_pct']],
                            'oreb': row[HDR_MAP['oreb']],
                            'dreb': row[HDR_MAP['dreb']],
                            'reb': row[HDR_MAP['reb']],
                            'ast': row[HDR_MAP['ast']],
                            'stl': row[HDR_MAP['stl']],
                            'blk': row[HDR_MAP['blk']],
                            'tov': row[HDR_MAP['tov']],
                            'pf': row[HDR_MAP['pf']],
                            'pts': row[HDR_MAP['pts']],
                            'plus_minus': row[HDR_MAP['plus_minus']] if len(row) > HDR_MAP['plus_minus'] else None,
                        })
                    out[name] = games[:20]
                except Exception:
                    continue
            
            try:
                from .. import db as _dbmod
                if out:
                    _dbmod.cache_set(None, f"player_gamelog:{league_key}:20", out)
            except Exception:
                pass
            return out
        except Exception:
            pass
    
    elif sport == "football" and "nfl" in lg:
        # NFL: use nflverse play-by-play data (list of dicts from csv_cache)
        try:
            from ..fetch.csv_cache import load_csv
            pbp = load_csv("pbp", 2024)
            if not pbp:
                return out
            out = {}
            # Group by player and get recent games (list of dicts, not DataFrame)
            from collections import defaultdict
            player_rows = defaultdict(list)
            for row in pbp:
                pid = row.get('player_id') or row.get('passer_player_id') or row.get('receiver_player_id') or row.get('rusher_player_id')
                if pid:
                    player_rows[pid].append(row)
            
            for pid, rows in player_rows.items():
                # Sort by game_date descending, take last 20
                rows_sorted = sorted(rows, key=lambda r: r.get('game_date', ''), reverse=True)[:20]
                games = []
                for row in rows_sorted:
                    games.append({
                        'date': str(row.get('game_date', '')),
                        'opponent': row.get('defteam', '') if row.get('posteam') else row.get('posteam', ''),
                        'home_away': 'home' if row.get('home_team') == row.get('posteam') else 'away',
                        'passing_yards': int(row.get('passing_yards', 0) or 0),
                        'rushing_yards': int(row.get('rushing_yards', 0) or 0),
                        'receiving_yards': int(row.get('receiving_yards', 0) or 0),
                        'receptions': int(row.get('receptions', 0) or 0),
                        'tds': int(row.get('td', 0) or 0),
                        'passing_tds': int(row.get('passing_tds', 0) or 0),
                        'rushing_tds': int(row.get('rushing_tds', 0) or 0),
                        'receiving_tds': int(row.get('receiving_tds', 0) or 0),
                        'targets': int(row.get('targets', 0) or 0),
                        'carries': int(row.get('carries', 0) or 0),
                    })
                    out[str(pid)] = games[:20]
            try:
                from .. import db as _dbmod
                if out:
                    _dbmod.cache_set(None, f"player_gamelog:nfl:20", out)
            except Exception:
                pass
            return out
        except Exception:
            pass
    
    # MLB: use pybaseball
    elif sport == "baseball" and "mlb" in lg:
        try:
            from pybaseball import batting_stats_bref, pitching_stats_bref
            # For MLB, we use season stats as proxy; game logs would need statcast
            # This is a placeholder - full game logs need statcast or daily data
            pass
        except Exception:
            pass
    
    # Cache whatever we got
        try:
            from .. import db as _dbmod
            if out:
                _dbmod.cache_set(None, f"player_gamelog:{league_key}:20", out)
        except Exception:
            pass
    
    return out


# ---------------------------------------------------------------------------
# Live game state for context-aware Monte Carlo
# ---------------------------------------------------------------------------


def live_game_state(league_key: str, espn_event_id: str) -> dict | None:
    """Return the live game state for an in-play event from the free ESPN scoreboard.

    Returns a dict with:
      - state: ESPN status dict (period, displayClock, status.type.state)
      - sport: league_key
      - event_id: espn_event_id
      - home_score, away_score: current scores (float or None)
      - home_team, away_team: display names
      - clock: raw displayClock string
      - period: current period (int)
      - state_text: e.g. "in", "halftime", "final"

    Returns None if the event is not live / not found / unreadable.
    Cached 60s in-process (live scores change quickly).
    """
    import time as _t
    _ck = (league_key, str(espn_event_id))
    _hit = _LIVE_GAME_STATE_CACHE.get(_ck)
    if _hit and _t.time() - _hit[1] < 60:
        return _hit[0]

    try:
        sb = scoreboard(league_key) or {}
    except Exception:
        sb = {}
    out = None
    try:
        for ev in (sb or {}).get("events") or []:
            if str(ev.get("id")) != str(espn_event_id):
                continue
            comp = (ev.get("competitions") or [{}])[0]
            st = comp.get("status") or {}
            stype = st.get("type") or {}
            comps = comp.get("competitors") or []
            home = away = None
            home_team = away_team = None
            for c in comps:
                t = (c.get("team") or {}).get("displayName", "")
                s = c.get("score")
                if c.get("homeAway") == "home":
                    home_team = t
                    home = float(s) if s is not None else None
                elif c.get("homeAway") == "away":
                    away_team = t
                    away = float(s) if s is not None else None
            out = {
                "sport": league_key,
                "event_id": str(espn_event_id),
                "state": st,
                "state_text": stype.get("state"),
                "period": st.get("period"),
                "clock": st.get("displayClock"),
                "home_team": home_team,
                "away_team": away_team,
                "home_score": home,
                "away_score": away,
            }
            break
    except Exception:
        out = None

    try:
        _LIVE_GAME_STATE_CACHE[_ck] = (out, _t.time())
    except Exception:
        pass
    return out


_LIVE_GAME_STATE_CACHE: dict = {}
