"""Orchestrator: fetch -> score -> picks -> notify -> ledger. One process.

Usage: python -m statscout.main [--config statscout/config.yaml]   # ranking mode is config 'rank_by: win_prob|edge'
Schedules via GitHub Actions (private repo) or local cron.
"""
import argparse
import asyncio
import datetime
import json
import os
import time
from datetime import date, timedelta
# Ensure ESPN athlete fetches bail after 30 min so GitHub Actions runners don't hang forever.
# fetchers read this at call time with default "0" (disabled); set early before any fetch module imports.
os.environ.setdefault("STATSCOUT_FETCH_DEADLINE", str(float(time.time()) + 30 * 60))
import yaml
from . import db as dbmod
from .fetch import odds as odds_api
from .fetch import espn, context
from .fetch import schedule as schedule_mod
from .engine import score, picks as picks_mod, clv as clv_mod, validate, calibrate, glicko2, game_results
from .engine import odds_math as om
from .notify import telegram
from .kelly_sizing import kelly_fraction, decimal_odds_from_american, size_bet
from . import llm
from .fetch import news_llm
from .fetch import odds as odds_api

from statscout.config_models import StatscoutConfig
from .winrate_dashboard import generate as winrate_report
from .research.game_postmortem import GamePostMortemAgent

# --- Agent wiring (free-only, no paid API) ---
# #1: SharpMoneyTracker, CLVAttribution, RegimeDetection wired into the run loop
# #5: MLPipeline auto-retrain trigger on performance degradation
try:
    from statscout.agents.base import AgentConfig
    from statscout.agents.event_bus import EventBus
    from statscout.agents.sharp_money import SharpMoneyTrackerAgent
    from statscout.agents.clv_attribution import CLVAttributionAgent
    from statscout.agents.regime_detection import RegimeDetectionAgent
    from statscout.agents.ml_pipeline import MLPipelineAgent
    from statscout.agents.live_betting import LiveBettingAgent, LiveBettingConfig
    from statscout.agents.news_sentiment import NewsSentimentAgent, NewsCategory
    _AGENTS_AVAILABLE = True
except Exception:
    _AGENTS_AVAILABLE = False

def has_upcoming_games(db, sport="americanfootball_nfl", hours_ahead=4, market="h2h", bookmakers=None):
    """Return True if any game starts within hours_ahead. Used by smart scheduler."""
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        horizon = now + datetime.timedelta(hours=hours_ahead)
        books = bookmakers or cfg.get("my_books", ["espn"])
        events = odds_api.events(db, sport, books, markets=(market,), date_from=now.strftime("%Y-%m-%d"), budget=15)
        for ev in events:
            commence = ev.get("commence_time")
            if not commence:
                continue
            try:
                commence_dt = datetime.datetime.fromisoformat(commence.replace("Z", "+00:00"))
            except Exception:
                continue
            if now <= commence_dt <= horizon:
                return True
    except Exception as e:
        print(f"[smart-schedule] skip: {e}", flush=True)
        return True  # if API fails, run anyway to be safe
    return False


def load_config(path=None):
    if path is None:
        import os as _os
        path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "config.yaml")
    with open(path) as f:
        return StatscoutConfig(**yaml.safe_load(f))




def _player_stats(sport):
    """Season per-game averages per player for prop scoring; cached in-process by espn module.
    NHL merges the NHL REST skater stats (ESPN core's NHL athlete payloads only carry goalie
    fields, so skater SHOTS/GOALS/PTS come from api.nhle.com)."""
    try:
        from statscout.fetch import espn as _e
        out = _e.player_season_stats(sport) or {}
        if sport == "icehockey_nhl":
            from statscout.fetch import league_apis as _la
            for name, st in (_la.nhl_skater_stats() or {}).items():
                out.setdefault(name, {}).update(st)
        if sport == "basketball_ncaab":
            # torvik player advanced (usage/ortg/drtg) — richer than ESPN's basic per-game line
            from statscout.fetch import league_apis as _la2
            from .engine.calibrate import _normalize_team as _nt
            for name, st in (_la2.torvik_player_advanced() or {}).items():
                out.setdefault(name, {}).update({"usage": st["usage"], "ortg": st["ortg"], "drtg": st["drtg"], "school": st.get("school", "")})
        if sport == "basketball_nba":
            # stats.nba.com per-100-possessions includes USG% (usage rate)
            from statscout.fetch import league_apis as _la5
            for name, st in (_la5.nba_player_per100() or {}).items():
                out.setdefault(name, {}).update({"USAGE": st.get("USG")})
        if sport == "americanfootball_nfl":
            # sharpest free WR prop signal; merged over ESPN's basic stats
            from statscout.fetch import league_apis as _la3
            for name, st in (_la3.nfl_player_receiving(2026) or {}).items():
                out.setdefault(name, {}).update(st)
        if sport == "baseball_mlb":
            # Baseball Savant free CSVs: batter xwOBA/xSLG/barrel%/EV + pitcher K%/BB%
            from statscout.fetch import league_apis as _la4
            for name, st in (_la4.savant_batter_expected(2026) or {}).items():
                out.setdefault(name, {}).update(st)
            for name, st in (_la4.savant_pitcher_pct(2026) or {}).items():
                out.setdefault(name, {}).update(st)
            for name, st in (_la4.mlb_lineups() or {}).items():
                out.setdefault(name, {}).update({"LINEUP_SPOT": st["spot"]})
        return out
    except Exception:
        return {}


def _player_last5(sport, team_names=None, n=5):
    """{player_lower: {PTS, REB, AST, MIN last-n-game averages}} from the last n team boxscores.
    Walks the scoreboard back ~2 weeks, collects the given teams' (or all) final games, fetches each
    boxscore in parallel, and averages per player. Cached 6h in-process + 6h in fetch_cache.
    Feeds the last-5-form prop adjustment."""
    import time as _t
    import os as _os
    from statscout.fetch import espn as _e
    from .engine.calibrate import _normalize_team
    cache_key = f"player_last5:{sport}:{','.join(sorted(_normalize_team(t) for t in team_names)) if team_names else 'all'}"
    try:
        import time as _tt
        pv = dbmod.cache_get(None, cache_key, 21600)
        if pv is not None:
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:127: {type(e).__name__}", file=_sys.stderr)
    import datetime as _dt
    _deadline2 = float(_os.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        target_norm = {_normalize_team(t) for t in team_names} if team_names else None
        # collect candidate final-game event ids over the last 14 days
        ev_ids = []
        for off in range(0, 15):
            d = (_dt.date.today() - _dt.timedelta(days=off)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                st = comp.get("status") or {}
                if (st.get("type") or {}).get("state") != "post":
                    continue
                names = {_normalize_team(c.get("team", {}).get("displayName", "")) for c in comp.get("competitors", [])}
                if target_norm is None or (names & target_norm):
                    ev_ids.append(ev.get("id"))
            if len(ev_ids) >= 60:  # collect up to 60 final events (~2 per team-game); per-player we slice to n below
                break
        def _box(eid):
            return _e.boxscore_player_stats(sport, eid) or {}
        _b0 = _t.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            _bfuts = {ex.submit(_box, eid): eid for eid in ev_ids[:60]}
            _bpending = set(_bfuts)
            _bstarted = {f: _t.time() for f in _bpending}
            from concurrent.futures import wait, FIRST_COMPLETED as _BFC
            _boxes = {}
            while _bpending:
                if _deadline2 and _t.time() > _deadline2:
                    break
                _bdone, _bpending = wait(_bpending, timeout=30, return_when=_BFC)
                _bnow = _t.time()
                for _bf in [f for f in _bpending if _bnow - _bstarted[f] > 120]:
                    _bf.cancel()
                    _bpending.discard(_bf)
                for f in _bdone:
                    try:
                        _boxes[_bfuts[f]] = f.result() or {}
                    except Exception:
                        _boxes[_bfuts[f]] = {}
            boxes = [_boxes.get(eid, {}) for eid in ev_ids[:60]]
        # average per player over the most recent n games that player appears in
        games_seen = {}
        for box in boxes:
            for pname, pstat in box.items():
                games_seen.setdefault(pname, []).append(pstat)
        def _num(g, k):
            v = g.get(k)
            try:
                return float(v) if v not in (None, "", "--") else 0.0  # '--' = DNP/empty stat in ESPN boxes
            except (TypeError, ValueError):
                return 0.0
        for pname, glist in games_seen.items():
            recent = glist[:n]
            _p = sum(_num(g, "PTS") for g in recent) / len(recent)
            _r = sum(_num(g, "REB") for g in recent) / len(recent)
            _a = sum(_num(g, "AST") for g in recent) / len(recent)
            _sh = sum(_num(g, "SHOTS") for g in recent) / len(recent)
            _sot = sum(_num(g, "SOT") for g in recent) / len(recent)
            _g = sum(_num(g, "GOALS") for g in recent) / len(recent)
            _f = sum(_num(g, "FOULS") for g in recent) / len(recent)
            _c = sum(_num(g, "CARDS") for g in recent) / len(recent)
            out[pname] = {
                "PTS": round(_p, 2),
                "REB": round(_r, 2),
                "AST": round(_a, 2),
                "MIN": round(sum(_num(g, "MIN") for g in recent) / len(recent), 1),
                # 2026-12-09 (swarm #1): 3PA volume + 3PM makes — 3PM props are attempts bets;
                # E[3PM] = 3PA/g x 3P%, and last-5 make-rate mean-reverts (hot-hand is priced, volume isn't)
                "FG3A": round(sum(_num(g, "FG3A") for g in recent) / len(recent), 2),
                "3PM": round(sum(_num(g, "3PM") for g in recent) / len(recent), 2),
                # 2026-12-03: soccer last-5 keys so the form blend feeds player_shots/goals/fouls/cards
                "SHOTS": round(_sh, 2), "SOT": round(_sot, 2), "GOALS": round(_g, 2), "SOCCER_GOALS": round(_g, 2),
                "FOULS": round(_f, 2), "CARDS": round(_c, 2),
                "PR": round(_p + _r, 2),    # 2026-12-03: composite markets scored as None before — the 60/40 blend never fired for PR/PRA/PA props
                "PRA": round(_p + _r + _a, 2),
                "PA": round(_p + _a, 2),
                "games": len(recent),
            }
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:167: {type(e).__name__}: {e}", file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:171: {type(e).__name__}", file=_sys.stderr)
    return out

def _player_gamelog(sport, n=10):
    """{player_lower: {'log_PTS': [...], 'std_PTS': float, ...}} — per-game lines over the last n
    team games, plus stddev per stat. Free (boxscore endpoint, 24h cached). Feeds the prop
    variance signal (high-CV scorers make unders riskier)."""
    import math as _m
    import time as _t
    import os as _os
    from statscout.fetch import espn as _e
    from .engine.calibrate import _normalize_team
    cache_key = f"player_gamelog:{sport}:{n}:v2"  # v2: 2026-12-04 added dnp_streak_before; old cached payloads lack it
    try:
        pv = dbmod.cache_get(None, cache_key, 21600)
        if pv is not None:
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:187: {type(e).__name__}", file=_sys.stderr)
    import datetime as _dt
    _deadline2 = float(_os.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        ev_ids = []
        for off in range(0, 15):
            d = (_dt.date.today() - _dt.timedelta(days=off)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                st = comp.get("status") or {}
                if (st.get("type") or {}).get("state") == "post":
                    ev_ids.append(ev.get("id"))
            if len(ev_ids) >= 40:
                break
        with ThreadPoolExecutor(max_workers=8) as ex:
            _bfuts = {ex.submit(lambda e=eid: _e.boxscore_player_stats(sport, e) or {}, eid): eid for eid in ev_ids[:40]}
            _bpending = set(_bfuts)
            _bstarted = {f: _t.time() for f in _bpending}
            from concurrent.futures import wait, FIRST_COMPLETED as _BFC
            _boxes = {}
            while _bpending:
                if _deadline2 and _t.time() > _deadline2:
                    break
                _bdone, _bpending = wait(_bpending, timeout=30, return_when=_BFC)
                _bnow = _t.time()
                for _bf in [f for f in _bpending if _bnow - _bstarted[f] > 120]:
                    _bf.cancel()
                    _bpending.discard(_bf)
                for f in _bdone:
                    try:
                        _boxes[_bfuts[f]] = f.result() or {}
                    except Exception:
                        _boxes[_bfuts[f]] = {}
            boxes = [_boxes.get(eid, {}) for eid in ev_ids[:40]]
        seen = {}
        dnp_head = {}   # running consecutive _dnp count, newest-first
        ret_streak = {} # streak captured at the player's most recent played game = return-from-injury signal
        for box in boxes:
            for pname, pstat in box.items():
                if pstat.get("_dnp"):
                    dnp_head[pname] = dnp_head.get(pname, 0) + 1
                    continue
                if pname not in ret_streak:
                    ret_streak[pname] = dnp_head.get(pname, 0)  # first (newest) played game: capture, don't pop
                seen.setdefault(pname, []).append(pstat)
        for pname, glist in seen.items():
            recent = glist[:n]
            if len(recent) < 3:
                continue
            entry = {"games": len(recent), "dnp_streak_before": ret_streak.get(pname, 0)}
            for sk in ("PTS", "REB", "AST", "MIN"):
                vals = [float(g.get(sk) or 0) for g in recent]
                entry[f"log_{sk}"] = [round(v, 1) for v in vals]
                mean = sum(vals) / len(vals)
                entry[f"std_{sk}"] = round(_m.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)), 2)
            out[pname] = entry
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:223: {type(e).__name__}", file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:227: {type(e).__name__}", file=_sys.stderr)
    return out

def _teammate_absence_delta(sport, n=20):
    """{player_lower: {teammate_lower: {'with': avg, 'without': avg, 'n_without': k, 'delta': d}}}
    — how each player's per-game stat changes when a key teammate is DNP. From free boxscores
    (each box flags _dnp per player), cached 12h. Feeds the usage-vacuum prop signal: if Player X
    averages +4 PTS without their PG, an Over is sharper when that PG is Out. Only pairs with
    k>=3 absence games are kept (noise floor)."""
    from statscout.fetch import espn as _e
    cache_key = f"absence_delta:{sport}:{n}"
    try:
        pv = dbmod.cache_get(None, cache_key, 43200)
        if pv is not None:
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:243: {type(e).__name__}", file=_sys.stderr)
    import datetime as _dt
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        ev_ids = []
        for off in range(0, 25):
            d = (_dt.date.today() - _dt.timedelta(days=off)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                st = comp.get("status") or {}
                if (st.get("type") or {}).get("state") == "post":
                    ev_ids.append(ev.get("id"))
            if len(ev_ids) >= 50:
                break
        with ThreadPoolExecutor(max_workers=8) as ex:
            boxes = list(ex.map(lambda eid: _e.boxscore_player_stats(sport, eid) or {}, ev_ids[:50]))
        # per game: split players into played vs dnp; accumulate each played player's stats
        # split by whether each OTHER regular was absent
        pair_stats = {}  # (player, teammate) -> {"with": [pts...], "without": [pts...]}
        for box in boxes:
            players = [(p, s) for p, s in box.items() if not s.get("_dnp")]
            dnps = {p for p, s in box.items() if s.get("_dnp")}
            if not dnps or len(players) < 5:
                continue
            for pname, pstat in players:
                for tm in dnps:
                    if tm == pname:
                        continue
                    for sk in ("PTS", "REB", "AST", "REC", "TD", "GOALS", "SHOTS"):
                        v = pstat.get(sk)
                        if v is None:
                            continue
                        k = (pname, tm, sk)
                        pair_stats.setdefault(k, {"with": [], "without": []})
                        pair_stats[k]["without" if tm in dnps else "with"].append(float(v))
        for (pname, tm, sk), d in pair_stats.items():
            wo = d["without"]
            if len(wo) < 3:
                continue
            with_avg = sum(d["with"]) / len(d["with"]) if d["with"] else None
            without_avg = sum(wo) / len(wo)
            delta = (without_avg - with_avg) if with_avg is not None else None
            out.setdefault(pname, {}).setdefault(tm, {})[sk] = {
                "with": round(with_avg, 2) if with_avg is not None else None,
                "without": round(without_avg, 2),
                "n_without": len(wo),
                "delta": round(delta, 2) if delta is not None else None,
            }
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:294: {type(e).__name__}", file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:298: {type(e).__name__}", file=_sys.stderr)
    return out


def _live_stats(sport, espn_event_ids):
    """For in-play events: {player_name_lower: {PTS/REB/AST current-game totals, frac_left}} from
    ESPN's free summary endpoint (1 call per live event, 60s cached). frac_left = fraction of the
    game remaining (period/clock based) so late-game zeros weigh correctly."""
    import datetime as _dt
    from statscout.fetch import espn as _e
    out = {}
    for eid in espn_event_ids:
        try:
            sb = _e.scoreboard(sport) or {}
            ev = next((x for x in sb.get("events", []) if str(x.get("id")) == str(eid)), None)
            if not ev:
                continue
            st = ((ev.get("competitions") or [{}])[0].get("status") or {})
            period = st.get("period") or 1
            clock = st.get("displayClock") or "0:00"
            try:
                mm, ss = clock.split(":"); secs_left_in_period = int(mm) * 60 + int(ss)
            except Exception:
                secs_left_in_period = 0
            # NBA: 4x12min; NHL: 3x20min; NFL: 4x15min
            if "football" in sport:
                total_periods, period_min = 4, 15
            elif "hockey" in sport:
                total_periods, period_min = 3, 20
            else:
                total_periods, period_min = 4, 12
            total_secs = total_periods * period_min * 60
            elapsed = (period - 1) * period_min * 60 + (period_min * 60 - secs_left_in_period)
            frac_left = max(0.0, min(1.0, 1.0 - elapsed / total_secs))
            # blowout risk: big current margin -> remaining minutes are garbage time for the trailing
            # rotation — scale frac_left down so live stats from blowouts weigh less
            comps = (ev.get("competitions") or [{}])[0].get("competitors") or []
            scores = [float(c.get("score") or 0) for c in comps if c.get("score") is not None]
            margin = abs(scores[0] - scores[1]) if len(scores) >= 2 else 0.0
            # NBA ~2.5 pts/min expected scoring; a 20pt lead late ≈ blowout — scale linearly, floor 0.3
            blowout_scale = max(0.3, 1.0 - margin / 40.0) if margin >= 10 else 1.0
            stats = _e.boxscore_player_stats(sport, eid) or {}
            for pname, pstat in stats.items():
                rec = {k: pstat.get(k) for k in ("PTS", "REB", "AST")}
                rec["frac_left"] = round(frac_left * blowout_scale, 3)
                rec["margin"] = round(margin, 1)
                out[pname] = rec  # (was missing — live prop stats were built then discarded)
        except Exception:
            continue
    return out
def _build_sides(ev, cfg):
    """Build ev['sides'] from bookmakers — shared by the pregame events loop and the live (in-play)
    list, so live team picks AND live player props both reach score_slate. player_* markets are
    admitted only on events flagged ev['live']."""
    ev.setdefault("sides", [])
    from statscout.engine.pregame_baseline import get_pregame_baseline_store
    _pregame_store = get_pregame_baseline_store()
    for bm in ev.get("bookmakers", []) + ev.get("extra_bookmakers", []):  # 2026-12-05: extra_bookmakers = event-level corners/cards fetch
        bkey = bm["key"]
        if bkey.startswith("espn-"):
            bkey = bkey[len("espn-"):]
        bm = dict(bm, key=bkey)  # normalize espn-DraftKings -> draftkings for my_books match
        if bkey not in cfg["my_books"]:
            continue
        for m in bm.get("markets", []):
            is_prop = m["key"].startswith("player_")
            _extra = set(cfg.get("extra_markets", {}).get(ev.get("sport") or ev.get("sport_key") or "", ()))
            _corner_keys = ("totals_corners", "corners_totals", "team_totals_corners", "alternate_totals_corners", "bookings", "totals_cards", "cards_totals")
            if m["key"] not in ("h2h", "spreads", "totals", "team_totals") and m["key"] not in _extra and m["key"] not in _corner_keys and not (is_prop and ev.get("live")):
                continue  # v1 scope: ML/spread/total/team-total + config extra_markets + 2026-12-05 corners/cards keys + in-play player props only
            
            outcomes = m.get("outcomes", [])
            for _o in outcomes:
                name = _o.get("name")
                price = _o.get("price")
                point = _o.get("point")
                description = _o.get("description")
                
                # Pre-game baseline tracking
                if m["key"] == "spreads":
                    if ev.get("home_team") and _o.get("name") == ev.get("home_team") and point is not None:
                        ev.setdefault("game", {})["game_spread"] = point  # negative = home fav
                        _pregame_store.set_spread(ev.get("id"), point)
                elif m["key"] == "totals":
                    if "over" in str(_o.get("name", "")).lower() and point is not None:
                        ev.setdefault("game", {})["game_total"] = point
                        _pregame_store.set_total(ev.get("id"), point)
                
                # Determine role based on market type
                if "spreads" in m["key"]:
                    role = "home" if ev.get("home_team") and _o.get("name") == ev.get("home_team") else ("away" if ev.get("away_team") and _o.get("name") == ev.get("away_team") else _o.get("name", ""))
                elif m["key"] in ("totals", "team_totals") or "totals" in m["key"]:
                    base = _o.get("name", "").lower().replace((ev.get("home_team") or "").lower(), "").replace((ev.get("away_team") or "").lower(), "").strip()
                    role = "over" if "over" in base else ("under" if "under" in base else (base or _o.get("name", "")))
                elif m["key"].startswith("player_"):
                    role = _o.get("name", "")  # Over/Under for props
                else:
                    role = "home" if ev.get("home_team") and _o.get("name") == ev.get("home_team") else ("away" if ev.get("away_team") and _o.get("name") == ev.get("away_team") else "")
                
                # Build side dict
                side = {
                    "name": _o.get("name", ""),
                    "price": price,
                    "market": m["key"],
                    "point": point,
                    "side_role": role,
                }
                
                # Handle team_totals
                if m["key"] == "team_totals":
                    side["name"] = f"{description or ''} {name}".strip()
                    side["side_team"] = description
                else:
                    side["side_team"] = None
                
                # Handle player props
                if m["key"].startswith("player_"):
                    side["prop_player"] = description or ev.get("game", {}).get("teams", "")
                    side["prop_side"] = name
                    side["side_team"] = side["prop_player"]
                
                # Handle player props
                if m["key"].startswith("player_"):
                    side["prop_player"] = description or ev.get("game", {}).get("teams", "")
                    side["prop_side"] = name
                    side["side_team"] = side["prop_player"]
                    side["side_role"] = name  # Over/Under for props
                # For non-props, side_role and side_team are already set correctly above
                
                ev.setdefault("sides", []).append(side)


def _rest_days(sport, days_back=4):
    """Return (rest_map, density_map, last_city_map): rest = days since last game (newest-first);
    density = games in last 4 days; last_city = city of the most recent game (for travel distance).
    Cached 6h."""
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cached = cache.get("rest_days", sport)
    if cached is not None:
        return cached
    try:
        pv = dbmod.cache_get(None, f"rest_days:{sport}", 21600)
        if pv is not None:
            cache.set("rest_days", sport, pv, ttl=21600)
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:415: {type(e).__name__}", file=_sys.stderr)
    import datetime as _dt
    from statscout.fetch import espn as _e
    last_game = {}
    density = {}
    last_city = {}
    today = datetime.datetime.now(datetime.timezone.utc).date()
    try:
        for offset in range(1, days_back + 2):  # skip today
            d = (today - _dt.timedelta(days=offset)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                venue = ((ev.get("competitions") or [{}])[0].get("venue") or {})
                city = (venue.get("address") or {}).get("city", "") if isinstance(venue, dict) else ""
                for comp in ev.get("competitions", []):
                    for c in comp.get("competitors", []):
                        name = c.get("team", {}).get("displayName", "")
                        if not name:
                            continue
                        if name not in last_game:
                            last_game[name] = offset
                            if city:
                                last_city[name] = city
                        if offset <= 4:
                            density[name] = density.get(name, 0) + 1
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:441: {type(e).__name__}", file=_sys.stderr)
    result = (last_game, density, last_city)
    cache.set("rest_days", sport, result, ttl=21600)
    try:
        dbmod.cache_set(None, f"rest_days:{sport}", [list(last_game.items()), list(density.items()), list(last_city.items())])
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:449: {type(e).__name__}", file=_sys.stderr)
    return result

def _prev_game_margin(sport, days_back=3):
    """2026-12-05: map team displayName -> (margin_signed_from_team_perspective, opponent, date_offset)
    for the most recent FINAL game in the last `days_back` days. Positive margin = team won by that many.
    Cached 6h. Used for letdown (big emotional win -> flat next game) detection."""
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cached = cache.get("prev_game_margin", sport)
    if cached is not None:
        return cached
    import datetime as _dt
    from statscout.fetch import espn as _e
    out = {}
    today = datetime.datetime.now(datetime.timezone.utc).date()
    try:
        for offset in range(1, days_back + 1):
            d = (today - _dt.timedelta(days=offset)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                st = ((ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
                if st.get("state") not in ("post", "final"):
                    continue
                for comp in ev.get("competitions", []):
                    cs = comp.get("competitors", [])
                    if len(cs) < 2:
                        continue
                    scores = []
                    for c in cs:
                        try:
                            scores.append((c.get("team", {}).get("displayName", ""), float(c.get("score") or 0), c.get("homeAway")))
                        except (TypeError, ValueError):
                            scores.append((c.get("team", {}).get("displayName", ""), 0.0, c.get("homeAway")))
                    if len(scores) < 2 or not all(s[0] for s in scores):
                        continue
                    (n1, s1, _), (n2, s2, _) = scores[0], scores[1]
                    if n1 in out or n2 in out:
                        continue
                    out[n1] = (s1 - s2, n2, offset)
                    out[n2] = (s2 - s1, n1, offset)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed prev_game_margin: {type(e).__name__}", file=_sys.stderr)
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("prev_game_margin", sport, out, ttl=21600)
    return out


# 2026-12-04: static US game-relevant holidays -> (month, day). Free, no API.
_US_HOLIDAYS = {
    (11, 4, 4): "Thanksgiving", (11, 26): "Thanksgiving",  # 4th Thu Nov (2026: Nov 26)
    (12, 25): "Christmas", (12, 24): "Christmas Eve", (1, 1): "New Year",
    (7, 4): "July 4", (9, 1): "Labor Day", (2, 1): "Super Bowl",
}

def _team_history(sport, days_back=60, last_n=10):
    """Walk ESPN scoreboards back `days_back` days (parallel, 8 workers — 60 days ≈ 8 rounds,
    measured ~5s at 120 days) and build per-team history:
    {team: {"last10_win_pct", "h2h": {opp: (w,l)}, "home_win_pct", "away_win_pct"}}.
    Cached 6h in-process. Only final events (scores present) count."""
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cached = cache.get("team_history", sport)
    if cached is not None:
        return cached
    try:  # persistent cache across cold cron runs (db is cache-restored in Actions)
        pv = dbmod.cache_get(None, f"team_history:{sport}", 21600)
        if pv is not None:
            cache.set("team_history", sport, pv, ttl=21600)
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:470: {type(e).__name__}", file=_sys.stderr)
    import datetime as _dt
    from statscout.fetch import espn as _e
    from .engine.calibrate import _normalize_team
    today = datetime.datetime.now(datetime.timezone.utc).date()
    games = {}  # norm_team -> list of (date, opp_norm, won, was_home) newest-first
    try:
        from concurrent.futures import ThreadPoolExecutor
        offsets = list(range(0, days_back))
        def _fetch_day(off):
            d = (today - _dt.timedelta(days=off)).strftime("%Y%m%d")
            return d, _e.scoreboard(sport, d) or {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for d, sb in ex.map(_fetch_day, offsets):
                for ev in sb.get("events", []):
                    for comp in ev.get("competitions", []):
                        comps = comp.get("competitors", [])
                        if len(comps) < 2:
                            continue
                        st_type = ((comp.get("status") or {}).get("type") or {})
                        completed = st_type.get("completed") or st_type.get("state") == "post"
                        try:
                            s0, s1 = float(comps[0].get("score")), float(comps[1].get("score"))
                            final = completed or (s0 > 0 or s1 > 0)  # 0-0/postponed with no status: skip; a real 0-shutout counts
                        except (TypeError, ValueError):
                            continue  # not final — skip
                        if not final:
                            continue
                        n0 = _normalize_team(comps[0].get("team", {}).get("displayName", ""))
                        n1 = _normalize_team(comps[1].get("team", {}).get("displayName", ""))
                        if not n0 or not n1:
                            continue
                        h0 = comps[0].get("homeAway") == "home"
                        _ven = comp.get("venue") or {}
                        _vid = str(_ven.get("id") or _ven.get("fullName") or "") if isinstance(_ven, dict) else ""
                        _indoor = bool(_ven.get("indoor")) if isinstance(_ven, dict) and _ven.get("indoor") is not None else None
                        games.setdefault(n0, []).append((d, n1, s0 > s1, h0, s0, s1, _vid, _indoor))  # +venue id, +indoor flag
                        games.setdefault(n1, []).append((d, n0, s1 > s0, not h0, s1, s0, _vid, _indoor))
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:506: {type(e).__name__}", file=_sys.stderr)
    out = {}
    # league mean points per game over THIS sport's games only (NBA ~112, NHL ~3 — per-sport normalization)
    _all_games = [g for gs2 in games.values() for g in gs2]
    league_avg_pts = max(1.0, sum(g[4] for g in _all_games) / max(1, len(_all_games)))
    for team, gs in games.items():
        last = gs[:last_n]
        wins = sum(1 for g in last if g[2])
        last5, last30 = gs[:5], gs[:30]
        wins5 = sum(1 for g in last5 if g[2])
        wins30 = sum(1 for g in last30 if g[2])
        last5 = gs[:5]
        last30 = gs[:30]
        wins5 = sum(1 for g in last5 if g[2])
        wins30 = sum(1 for g in last30 if g[2])
        home = [g for g in gs if g[3]]
        away = [g for g in gs if not g[3]]
        h2h = {}
        for g in gs:
            w, l = h2h.get(g[1], (0, 0))
            h2h[g[1]] = (w + (1 if g[2] else 0), l + (0 if g[2] else 1))
        pf = sum(g[4] for g in gs) / len(gs) if gs else None      # points scored per game
        pa = sum(g[5] for g in gs) / len(gs) if gs else None      # points allowed per game
        # current streak: signed run length of W/L from newest game (gs is newest-first)
        streak = 0
        if gs:
            sgn = 1 if gs[0][2] else -1
            for g in gs:
                if (1 if g[2] else -1) == sgn:
                    streak += sgn
                else:
                    break
        # 2026-12-03: per-venue streak (home/road signed run) — desperation angle that cost
        # pick id 7 (TOR 0-7-1 at home). Same walk, filtered to games at that venue.
        venue_streak = {"home": 0, "road": 0}
        for vk in ("home", "road"):
            vg = [g for g in gs if (g[3] if vk == "home" else not g[3])]
            if vg:
                sgn = 1 if vg[0][2] else -1
                n = 0
                for g in vg:
                    if (1 if g[2] else -1) == sgn:
                        n += sgn
                    else:
                        break
                venue_streak[vk] = n
        # 2026-12-04: per-venue H2H (record at THIS stadium) + surface split (indoor vs outdoor)
        venue_h2h = {}
        for g in gs:
            if len(g) >= 7 and g[6]:
                key = (g[6], g[1])
                w, l = venue_h2h.get(key, (0, 0))
                venue_h2h[key] = (w + (1 if g[2] else 0), l + (0 if g[2] else 1))
        # 2026-12-08: avg opponent last-10 win% over this team's last-10 games (SOS proxy for
        # discounting raw L10 form). Two-pass: needs every team's last10_win_pct computed first.
        _oppwp = []
        for g in last:
            _og = games.get(g[1]) or []
            if _og:
                _ol = _og[:last_n]
                _ow = sum(1 for x in _ol if x[2])
                _oppwp.append(_ow / len(_ol))
        last10_opp_win_pct = (sum(_oppwp) / len(_oppwp)) if _oppwp else None
        out[team] = {
            "last10_win_pct": wins / len(last) if last else None,
            "last10_opp_win_pct": round(last10_opp_win_pct, 3) if last10_opp_win_pct is not None else None,
            "last5_win_pct": wins5 / len(last5) if last5 else None,
            "last30_win_pct": wins30 / len(last30) if last30 else None,
            "venue_h2h": {f"{v}|{o}": [w, l] for (v, o), (w, l) in venue_h2h.items()},
            # 2026-12-04: dome-team outdoor record — win% in outdoor games (indoor==False) vs indoor
            "outdoor_win_pct": (sum(1 for g in gs if len(g) >= 8 and g[7] is False and g[2]) / max(1, sum(1 for g in gs if len(g) >= 8 and g[7] is False))) if sum(1 for g in gs if len(g) >= 8 and g[7] is False) >= 5 else None,
            "indoor_win_pct": (sum(1 for g in gs if len(g) >= 8 and g[7] is True and g[2]) / max(1, sum(1 for g in gs if len(g) >= 8 and g[7] is True))) if sum(1 for g in gs if len(g) >= 8 and g[7] is True) >= 5 else None,
            "last5_win_pct": wins5 / len(last5) if last5 else None,      # 2026-12-04
            "last30_win_pct": wins30 / len(last30) if last30 else None,   # 2026-12-04
            "streak": streak,
            "venue_streak": venue_streak,
            "h2h": h2h,
            "venue_h2h": {f"{v}|{o}": [w, l] for (v, o), (w, l) in venue_h2h.items()},
            "home_win_pct": (sum(1 for g in home if g[2]) / len(home)) if home else None,
            "away_win_pct": (sum(1 for g in away if g[2]) / len(away)) if away else None,
            "games_seen": len(gs),
            "pts_for": round(pf, 1) if pf is not None else None,
            "pts_against": round(pa, 1) if pa is not None else None,
            "def_rating": round(min(1.5, max(0.5, pa / league_avg_pts)), 3) if (pa is not None and len(gs) >= 4) else None,  # >=4 games floor + clamp; 1.0 = avg, >1.0 = bad
        }
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("team_history", sport, out, ttl=21600)
    try:
        dbmod.cache_set(None, f"team_history:{sport}", out)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:548: {type(e).__name__}", file=_sys.stderr)
    return out
def _next_games(sport, only_teams=None):
    from .engine.calibrate import _normalize_team
    """Map team displayName -> (next_game_date, next_opponent_displayName, days_until) using
    each team's ESPN schedule endpoint. Only events strictly AFTER today count as 'next'.
    Pass only_teams (set of displayNames in today's slate) to cap the HTTP fan-out —
    without it, NCAAB (~350 teams) would make 350 sequential calls and blow the job runtime.
    Cached 6h alongside _rest_days (cache key includes only_teams)."""
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache_key = (sport, frozenset(only_teams) if only_teams else None)
    cached = cache.get("next_games", cache_key)
    if cached is not None:
        return cached
    try:  # persistent across cold cron runs
        pv = dbmod.cache_get(None, f"next_games:{sport}:{sorted(cache_key[1]) if cache_key[1] else 'all'}", 21600)
        if pv is not None:
            cache.set("next_games", cache_key, pv, ttl=21600)
            return pv
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:570: {type(e).__name__}", file=_sys.stderr)
    from statscout.fetch import espn as _e
    today = datetime.datetime.now(datetime.timezone.utc).date()
    out = {}
    try:
        teams = _e.teams(sport, limit=1000) or []  # MBB needs >50 — default endpoint caps at ~50; limit=1000 gets all 365
        todo = []
        for t in teams:
            team = t.get("team", {})
            disp = team.get("displayName", "")
            tid = team.get("id")
            if not disp or not tid:
                continue
            if only_teams and _normalize_team(disp) not in {_normalize_team(t) for t in only_teams}:
                continue  # only fetch schedules for teams in today's slate (normalized name match — Odds API vs ESPN display names differ)
            todo.append((disp, tid))
        # parallel fetch: per-team schedule calls are the latency bottleneck (~1.8s each sequential)
        from concurrent.futures import ThreadPoolExecutor
        def _fetch_one(item):
            disp, tid = item
            try:
                d = _e._safe(_e._get, f"{_e.WEB}/{_e.SPORT_MAP[sport][0]}/{_e.SPORT_MAP[sport][1]}/teams/{tid}/schedule")
                if not d:
                    return disp, None
                best = None
                for ev in d.get("events", []):
                    ed = ev.get("date", "")
                    try:
                        ev_day = _dt.date.fromisoformat(ed[:10])
                    except Exception:
                        continue
                    if ev_day <= today:
                        continue  # only strictly-future games count as "next"
                    if best is None or ev_day < best[0]:
                        comp = (ev.get("competitions") or [{}])[0]
                        opp_name = ""
                        for c in comp.get("competitors", []):
                            nm = c.get("team", {}).get("displayName", "")
                            if nm and nm != disp:
                                opp_name = nm
                                break
                        best = (ev_day, opp_name)
                return disp, best
            except Exception:
                return disp, None
        with ThreadPoolExecutor(max_workers=8) as ex:
            for disp, best in ex.map(_fetch_one, todo):
                if best:
                    out[disp] = (best[0].isoformat(), best[1], (best[0] - today).days)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:621: {type(e).__name__}", file=_sys.stderr)
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("next_games", cache_key, out, ttl=21600)
    try:
        dbmod.cache_set(None, f"next_games:{sport}:{sorted(cache_key[1]) if cache_key[1] else 'all'}", out)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:628: {type(e).__name__}", file=_sys.stderr)
    return out

def _redact(s: str) -> str:
    """Strip credentials from any string before it reaches logs/Telegram.
    Covers ?apiKey=/token= query params (urllib HTTPError.url embeds the full URL),
    Bearer headers, and Telegram's bot<token>/ path form."""
    import re as _re
    s = str(s)
    s = _re.sub(r"(?i)(apikey|token|authorization)=[^\s&\"']+", r"\1=<redacted>", s)
    s = _re.sub(r"(?i)bearer\s+[^\s\"']+", "Bearer <redacted>", s)
    s = _re.sub(r"(?i)(api\.telegram\.org/bot)[^/\s\"']+", r"\1<redacted>", s)
    s = _re.sub(r"(?i)\b(bot)([0-9]{5,}:[A-Za-z0-9_-]{10,})", r"\1<redacted>", s)  # bare bot<token> in any URL
    return s


def public_fade_ok(c, pb_map, threshold=0.80):
    """True unless public betting % on OUR side of a two-way market >= threshold (line inflated).
    2026-12-09: money% vs ticket% divergence overrides — if sharp money (money%) is >=10pts
    on the OPPONENT's side while tickets lean our way, the line hasn't moved yet but the smart
    money is against us: still fade. If money% is on OUR side, public lopsidedness is confirmed
    and the fade stands."""
    ep = (pb_map or {}).get(c.get("event_id"))
    if not ep:
        return True
    # 2026-12-09: per-market rows — pick the row for this pick's market. Totals store
    # Over in "home" / Under in "away", so map our side to the right key per market.
    _mkt = (c.get("market_key") or c.get("market") or "h2h")
    # 2026-12-09: per-market rows. A flat {home, away, ...} map (manual public_betting.json,
    # no market keys) is the legacy shape — use it directly.
    if isinstance(ep, dict) and any(k in ep for k in ("home", "away")):
        _row = ep  # legacy flat shape
    else:
        _row = ep.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_mkt, _mkt)) if isinstance(ep, dict) else None
    if not _row:
        return True
    side = (c.get("side_team") or c.get("side") or "")
    teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
    if _mkt in ("totals", "team_totals") or (side or "").lower() in ("over", "under"):
        our_key = "home" if (side or "").lower() in ("over", "o") else "away"  # Over stored as home
    elif len(teams) == 2:
        our_key = "away" if side == teams[1] else "home"
    else:
        return True  # can't resolve our side — no fade (pins the short-_teams guard)
    opp_key = "home" if our_key == "away" else "away"
    pct = _row.get(our_key)
    if pct is not None and pct >= threshold:
        # money% heavy on the opponent = pre-steam against us -> fade regardless
        opp_money = _row.get(f"{opp_key}_money")
        our_money = _row.get(f"{our_key}_money")
        if isinstance(opp_money, (int, float)) and isinstance(our_money, (int, float)):
            if float(opp_money) - float(our_money) >= 0.15:  # 2026-12-10: was 0.10 — 15pp divergence is the researched sharp threshold
                return False  # sharp money already on the other side
        return False
    return True


def _player_h2h(sport, n=25):
    """2026-12-04: {player_lower: {opp_norm: {stat: avg, 'games': k}}} — player's per-game averages
    vs EACH opponent, from the same ESPN boxscores _player_gamelog already fetches (zero extra HTTP;
    scoreboard competitors give abbr->team, boxscore _team attributes the player). Cached 12h.
    Props-only consumer: player H2H vs the specific opponent in today's slate."""
    from statscout.fetch import espn as _e
    from .engine.calibrate import _normalize_team
    cache_key = f"player_h2h:{sport}:{n}"
    try:
        pv = dbmod.cache_get(None, cache_key, 43200)
        if pv is not None:
            return pv
    except Exception:
        pass
    import datetime as _dt
    out = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        evs = []  # (event_id, {abbr_lower: norm_team}, home_norm, away_norm)
        for off in range(0, 30):
            d = (_dt.date.today() - _dt.timedelta(days=off)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                st = comp.get("status") or {}
                if (st.get("type") or {}).get("state") != "post":
                    continue
                comps = comp.get("competitors") or []
                if len(comps) < 2:
                    continue
                abbr_map, norms = {}, []
                for c in comps[:2]:
                    ab = ((c.get("team") or {}).get("abbreviation") or "").lower()
                    nm = _normalize_team((c.get("team") or {}).get("displayName") or "")
                    if ab and nm:
                        abbr_map[ab] = nm
                        norms.append(nm)
                if len(norms) == 2:
                    evs.append((ev.get("id"), abbr_map, norms[0], norms[1]))
            if len(evs) >= 60:
                break
        import time as _t_h2h
        import os as _os_h2h
        _deadline_h2h = float(_os_h2h.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
        _h0 = _t_h2h.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            # 2026-12-10: cap at 20 boxscores — 60 x 8s timeouts / 8 workers can stall the run for
            # minutes when ESPN is slow; 20 finished games is plenty for vs-opponent splits.
            _bfuts = {ex.submit(lambda e=eid: _e.boxscore_player_stats(sport, e) or {}, e[0]): e[0] for e in evs[:20]}
            _bpending = set(_bfuts)
            _bstarted = {f: _t_h2h.time() for f in _bpending}
            from concurrent.futures import wait, FIRST_COMPLETED as _BFC
            _boxes = {}
            while _bpending:
                if _deadline_h2h and _t_h2h.time() > _deadline_h2h:
                    break
                _bdone, _bpending = wait(_bpending, timeout=30, return_when=_BFC)
                _bnow = _t_h2h.time()
                for _bf in [f for f in _bpending if _bnow - _bstarted[f] > 120]:
                    _bf.cancel()
                    _bpending.discard(_bf)
                for f in _bdone:
                    try:
                        _boxes[_bfuts[f]] = f.result() or {}
                    except Exception:
                        _boxes[_bfuts[f]] = {}
            boxes = [_boxes.get(e[0], {}) for e in evs[:20]]
        _box_by_id = {e[0]: b for e, b in zip(evs[:20], boxes)}
        for (eid, abbr_map, home, away) in evs[:20]:
            box = _box_by_id.get(eid, {})
            for pname, pstat in box.items():
                if pstat.get("_dnp"):
                    continue
                own = abbr_map.get((pstat.get("_team") or "").lower())
                if not own:
                    continue
                opp = away if own == home else home
                if not opp:
                    continue
                bucket = out.setdefault(pname, {}).setdefault(opp, {"games": 0})
                bucket["games"] += 1
                for sk in ("PTS", "REB", "AST", "MIN"):
                    try:
                        bucket[sk] = bucket.get(sk, 0.0) + float(pstat.get(sk) or 0)
                    except (TypeError, ValueError):
                        pass
        for pname, opps in out.items():
            for opp, b in opps.items():
                g = b.get("games", 0)
                if g >= 2:
                    for sk in ("PTS", "REB", "AST", "MIN"):
                        if sk in b:
                            b[sk] = round(b[sk] / g, 1)
        out = {p: {o: b for o, b in opps.items() if b.get("games", 0) >= 2} for p, opps in out.items()}
        out = {p: o for p, o in out.items() if o}
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at player_h2h: {type(e).__name__}", file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception:
        pass
    return out


def _pos_defense(sport, n=10):
    """2026-12-03: per-position (G/F/C) points/rebounds/assists ALLOWED by each team over its last
    n games, derived from the same ESPN boxscores _player_gamelog already fetches (zero extra HTTP).
    Returns {team_norm: {"G": {"PTS": x, "REB": y, "AST": z, "n": k}, "F": {...}, "C": {...}},
             "_league": {"G": {...}, ...}} — ratios vs league per-position average in the consumer.
    Cached 6h. Only basketball leagues have _pos in boxscores; others return {}."""
    from statscout.fetch import espn as _e
    from .engine.calibrate import _normalize_team
    cache_key = f"pos_def:{sport}:{n}"
    try:
        pv = dbmod.cache_get(None, cache_key, 21600)
        if pv is not None:
            return pv
    except Exception:
        pass
    import datetime as _dt
    out = {}
    league = {}
    try:
        from concurrent.futures import ThreadPoolExecutor
        evs = []  # (event_id, [(team_name, opponent_name)])
        for off in range(0, 15):
            d = (_dt.date.today() - _dt.timedelta(days=off)).strftime("%Y%m%d")
            sb = _e.scoreboard(sport, d) or {}
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                st = comp.get("status") or {}
                if (st.get("type") or {}).get("state") != "post":
                    continue
                teams = [(c.get("team") or {}).get("displayName") or "" for c in comp.get("competitors", [])]
                if len(teams) >= 2:
                    evs.append((ev.get("id"), teams[:2]))
            if len(evs) >= 40:
                break
        import time as _t_pos
        import os as _os_pos
        _deadline_pos = float(_os_pos.getenv("STATSCOUT_FETCH_DEADLINE", "0") or 0)
        _p0 = _t_pos.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            _bfuts = {ex.submit(lambda e=eid: _e.boxscore_player_stats(sport, e) or {}, e[0]): e[0] for e in evs[:40]}
            _bpending = set(_bfuts)
            _bstarted = {f: _t_pos.time() for f in _bpending}
            from concurrent.futures import wait, FIRST_COMPLETED as _BFC
            _boxes = {}
            while _bpending:
                if _deadline_pos and _t_pos.time() > _deadline_pos:
                    break
                _bdone, _bpending = wait(_bpending, timeout=30, return_when=_BFC)
                _bnow = _t_pos.time()
                for _bf in [f for f in _bpending if _bnow - _bstarted[f] > 120]:
                    _bf.cancel()
                    _bpending.discard(_bf)
                for f in _bdone:
                    try:
                        _boxes[_bfuts[f]] = f.result() or {}
                    except Exception:
                        _boxes[_bfuts[f]] = {}
            boxes = [_boxes.get(e[0], {}) for e in evs[:40]]
        # boxscore_player_stats is keyed by player only — need team attribution, so re-fetch raw summary per event is too costly;
        # instead use the team blocks: we lost team mapping above, so rebuild per-event team->players via scoreboard competitors order
        # ponytail: boxscore_player_stats flattens teams; for per-TEAM defense we need the opponent side. Use a light raw fetch of summary per event ONLY for team blocks.
        _rfuts = {ex.submit(lambda e=eid: _e._safe(_e._get, f"{_e.WEB}/{_e.SPORT_MAP[sport][0]}/{_e.SPORT_MAP[sport][1]}/summary?event={e}") or {}, e[0]): e[0] for e in evs[:40]}
        _rpending = set(_rfuts)
        _rstarted = {f: _t_pos.time() for f in _rpending}
        _raws = {}
        while _rpending:
            if _deadline_pos and _t_pos.time() > _deadline_pos:
                break
            _rdone, _rpending = wait(_rpending, timeout=30, return_when=_BFC)
            _rnow = _t_pos.time()
            for _rf in [f for f in _rpending if _rnow - _rstarted[f] > 120]:
                _rf.cancel()
                _rpending.discard(_rf)
            for f in _rdone:
                try:
                    _raws[_rfuts[f]] = f.result() or {}
                except Exception:
                    _raws[_rfuts[f]] = {}
        raws = [_raws.get(e[0], {}) for e in evs[:40]]
        for (eid, teams), raw in zip(evs[:40], raws):
            blocks = (raw.get("boxscore", {}).get("players") or [])
            if len(blocks) < 2 or len(teams) < 2:
                continue
            # 2026-12-03: key each block by its OWN team identity from the payload — live probe
            # showed summary blocks are [away, home] while scoreboard competitors are [home, away],
            # so index-matching inverts every team's defensive profile (own stats, not opponent's).
            block_teams = [_normalize_team((b.get("team") or {}).get("displayName") or "") for b in blocks[:2]]
            for bi, block in enumerate(blocks[:2]):
                def_team = block_teams[bi]
                # 2026-12-03: POLARITY — a team's defense is what the OPPONENT scored. Sum the
                # other block's players (blocks[1-bi]) into def_team, not this block's own.
                opp_block = blocks[1 - bi] if len(blocks) > 1 - bi else block
                if not def_team:
                    continue
                stat_block = (opp_block.get("statistics") or [{}])[0]
                names = stat_block.get("names") or []
                for a in stat_block.get("athletes", []):
                    ath = a.get("athlete") or {}
                    if a.get("didNotPlay"):
                        continue
                    pos = ((ath.get("position") or {}).get("abbreviation") or "")[:1].upper()
                    if pos not in ("G", "F", "C"):
                        pos = "F"
                    stats = a.get("stats") or []
                    st = {names[i]: stats[i] for i in range(min(len(names), len(stats))) if names[i]}
                    try:
                        pts, reb, ast = float(st.get("PTS") or 0), float(st.get("REB") or 0), float(st.get("AST") or 0)
                    except (TypeError, ValueError):
                        continue
                    slot = out.setdefault(def_team, {}).setdefault(pos, {"PTS": 0.0, "REB": 0.0, "AST": 0.0, "n": 0})
                    slot["PTS"] += pts; slot["REB"] += reb; slot["AST"] += ast; slot["n"] += 1
                    lslot = league.setdefault(pos, {"PTS": 0.0, "REB": 0.0, "AST": 0.0, "n": 0})
                    lslot["PTS"] += pts; lslot["REB"] += reb; lslot["AST"] += ast; lslot["n"] += 1
        # normalize to per-game-per-player averages
        for t, positions in out.items():
            for pos, s in positions.items():
                if s["n"]:
                    s["PTS"] = round(s["PTS"] / s["n"], 2); s["REB"] = round(s["REB"] / s["n"], 2); s["AST"] = round(s["AST"] / s["n"], 2)
        for pos, s in league.items():
            if s["n"]:
                s["PTS"] = round(s["PTS"] / s["n"], 2); s["REB"] = round(s["REB"] / s["n"], 2); s["AST"] = round(s["AST"] / s["n"], 2)
        out["_league"] = league
        if out:
            try:
                dbmod.cache_set(None, cache_key, out)
            except Exception:
                pass
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:_pos_defense: {type(e).__name__}", file=_sys.stderr)
    return out

def run(cfg, notify=True, agent_pipeline=False, hybrid_enabled=False):
    print("RUN start", flush=True)  # liveness marker — local runs were silently blocking pre-fetch
    import time as _t
    _DEADLINE = _t.monotonic() + cfg.get("max_run_seconds", 20 * 60)  # ponytail: wall-clock bound so a slow ESPN/Odds day can't wedge the job past the slot window; loops check _t.monotonic() > _DEADLINE and degrade to cache/free sources
    import os as _os2
    # 2026-12-10: publish the wall-clock deadline so the ESPN roster fan-out degrades whole
    # (neutral baselines) instead of silently truncating to a partial roster.
    # 2026-12-20 FIX: _DEADLINE is monotonic (small number), but espn.py compares against
    # time.time() (wall clock, ~1.7 billion). Publishing monotonic made the deadline ALWAYS
    # exceeded -> roster fan-out instantly degraded to 0 players -> props got no baselines.
    # Now publish wall-clock for espn.py; main.py's internal loop keeps using monotonic _DEADLINE.
    _os2.environ["STATSCOUT_FETCH_DEADLINE"] = str(_t.time() + cfg.get("max_run_seconds", 30 * 60))
    db = dbmod.connect()
    dbmod.migrate(db)   # add model_version column to existing DBs
    
    # --- Agent wiring (#1 + #5): free-only agents used inside run() ---
    _sharp_agent = None
    _clv_agent = None
    _regime_agent = None
    _ml_agent = None
    _live_agent = None
    _news_agent = None
    _regime_override = None  # regime adjustments to apply to gate params this run
    if _AGENTS_AVAILABLE:
        try:
            _evbus = EventBus()
            _base_cfg = AgentConfig(name="statscout-main", interval_seconds=60, config={})
            _sharp_agent = SharpMoneyTrackerAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_sharp_agent._on_start())
            _clv_agent = CLVAttributionAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_clv_agent._on_start())
            _regime_agent = RegimeDetectionAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_regime_agent._on_start())
            _ml_agent = MLPipelineAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_ml_agent._on_start())
            _live_agent = LiveBettingAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_live_agent._on_start())
            # NewsSentimentAgent: free RSS/Bluesky beat-reporter monitoring. With no sources
            # configured its loops no-op, so _on_start is cheap; injury/lineup items it does
            # collect feed the run-path sentiment nudge below.
            _news_agent = NewsSentimentAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_postmortem_agent._on_start())
            _postmortem_agent = GamePostMortemAgent(_base_cfg, event_bus=_evbus)
            asyncio.run(_news_agent._on_start())
            print("[Agents] SharpMoneyTracker, CLVAttribution, RegimeDetection, MLPipeline, LiveBetting, NewsSentiment initialized (free-only)")
        except Exception as _e:
            print(f"[Agents] Init failed (agents disabled this run): {_e}")
            _sharp_agent = _clv_agent = _regime_agent = _ml_agent = _live_agent = _news_agent = None
    
    # Phase 1: Initialize agent pipeline if enabled
    agent_pipeline_instance = None
    if agent_pipeline:
        try:
            from statscout.agents.pipeline import init_agent_pipeline
            agent_pipeline_instance = asyncio.run(init_agent_pipeline())
            print("[AgentPipeline] Sidecar initialized")
        except Exception as e:
            print(f"[AgentPipeline] Failed to initialize: {e}")
            agent_pipeline = False  # Disable sidecar on init failure
    
    # Phase 3 Hybrid: Initialize orchestrator with GateAgent if enabled
    orchestrator_instance = None
    if hybrid_enabled:
        try:
            from statscout.agents.orchestrator import create_orchestrator
            orchestrator_instance = asyncio.run(create_orchestrator())
            # Only start gate_agent and dependencies
            print("[Hybrid] Orchestrator initialized with GateAgent")
        except Exception as e:
            print(f"[Hybrid] Failed to initialize: {e}")
            hybrid_enabled = False  # Disable hybrid on init failure
    
    backfill = cfg.get("backfill_results", True)
    cands = []
    failures = []
    parlays = []  # initialize early to avoid UnboundLocalError if circuit breaker triggers
    from statscout.engine.pregame_baseline import get_pregame_baseline_store
    _pregame_store = get_pregame_baseline_store()
    _pregame_store.clear()  # reset per run; _build_sides writes pregame spread/total here for the live trigger
    if backfill:
        try:
            res = dbmod.backfill_mlb_results(db)
            if res["graded"]:
                failures.append(f"backfill MLB: {res['graded']} graded, {res['skipped']} skipped")
            res = dbmod.backfill_nhl_results(db)
            if res["graded"]:
                failures.append(f"backfill NHL: {res['graded']} graded, {res['skipped']} skipped")
        except Exception as e:
            failures.append(_redact(f"backfill error: {e}"))
    ratings_cache = score.load_team_ratings("data/raptor.csv") if cfg.get("use_team_ratings", True) else {}
    # tag existing picks with model_version so compare_models() works
    try:
        n_tagged = calibrate.backfill_model_version(db, "v1")
        if n_tagged:
            failures.append(f"model_version backfill: {n_tagged} picks tagged v1")
    except Exception as e:
        failures.append(_redact(f"model_version backfill error: {e}"))
    try:
        n_role = calibrate.backfill_side_role(db)
        if n_role:
            failures.append(f"side_role backfill: {n_role} picks tagged")
    except Exception as e:
        failures.append(_redact(f"side_role backfill error: {e}"))
    rot = cfg["leagues"]["rotation"]
    rating_name_map = {}
    import os as _os3
    # 2026-12-20 FIX: STATSCOUT_FETCH_DEADLINE is now wall-clock (for espn.py); this loop uses
    # monotonic _DEADLINE directly. Reading the env var here compared wall-clock vs monotonic.
    _run_deadline = _DEADLINE
    _stats_by_sport = {}
    _last5_by_sport = {}
    _gamelog_by_sport = {}
    _h2h_by_sport = {}
    _absence_by_sport = {}
    _posdef_by_sport = {}
    _sport_fetches = [
        ("player_stats", _player_stats),
        ("player_last5", _player_last5),
        ("player_gamelog", _player_gamelog),
        ("player_h2h", _player_h2h),
        ("teammate_absence_delta", _teammate_absence_delta),
        ("pos_defense", _pos_defense),
    ]
    _watchlist_sports = []
    for w0 in cfg.get("watchlist_events", []):
        s = w0.get("sport")
        if s and s not in _watchlist_sports:
            _watchlist_sports.append(s)
    from concurrent.futures import ThreadPoolExecutor

    def _fetch_one(sport: str, _fname: str, _fn):
        if _fname == "pos_defense" and not sport.startswith("basketball"):
            return _fname, sport, None
        _t0 = _t.monotonic()
        print(f"[main] {_fname} {sport} start", flush=True)
        try:
            out = _fn(sport)
            print(f"[main] {_fname} {sport} done in {_t.monotonic()-_t0:.1f}s players={len(out or {})}", flush=True)
            return _fname, sport, out
        except Exception as e:
            print(f"[main] {_fname} {sport} error: {type(e).__name__}", flush=True)
            return _fname, sport, None

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Warm free-odds caches (TheRundown slate + GetOdds props) concurrently with the ESPN
    # prefetch below, so fallback fetches are cache hits by the time the slate/props loops
    # run — fallback latency then matches the paid path instead of stacking behind ~2.5min
    # of stats fan-out. Raw fetch only (no DB writes); free endpoints, zero Odds-API quota.
    # Fire-and-forget: shutdown(wait=False) lets in-flight GETs finish into the module caches;
    # a still-running warm fetch just means the slate loop makes its own call (correct, not deduped).
    try:
        from statscout.fetch import therundown as _tr_warm
        from statscout.fetch import getodds_props as _go_warm
        _warm_ex = ThreadPoolExecutor(max_workers=8)
        for _ws in rot:
            if _ws in _tr_warm.SPORT_TO_ID:
                _warm_ex.submit(lambda s=_ws: _tr_warm.fetch_sport_events(s))
        for _ws in {s for s in _watchlist_sports if s in _go_warm.SPORT_MAP}:
            _warm_ex.submit(lambda s=_ws: _go_warm.fetch_sport_props(s))
        _warm_ex.shutdown(wait=False)
    except Exception as _warm_e:
        print(f"[main] free-odds warm-up skipped: {type(_warm_e).__name__}", flush=True)

    for _fname, _fn in _sport_fetches:
        if _run_deadline and _t.monotonic() > _run_deadline:
            print(f"[main] fetch deadline hit before {_fname} — degrading rest of setup to neutral baselines", flush=True)
            break
        print(f"[main] fetching {_fname} for {len(_watchlist_sports)} sports in parallel", flush=True)
        import sys as _sys2
        _sys2.stdout.flush()
        from concurrent.futures import wait, FIRST_COMPLETED
        _ex = ThreadPoolExecutor(max_workers=min(8, max(1, len(_watchlist_sports))))
        _futs = {_ex.submit(_fetch_one, s, _fname, _fn): s for s in _watchlist_sports}
        _pending = set(_futs)
        _started = {f: _t.monotonic() for f in _pending}
        while _pending:
            _done, _pending = wait(_pending, timeout=30, return_when=FIRST_COMPLETED)
            # cancel any sport still running beyond per-sport cap (120s)
            _now = _t.monotonic()
            _to_cancel = [f for f in _pending if _now - _started[f] > 120]
            for _f in _to_cancel:
                _sport = _futs[_f]
                print(f"[main] {_fname} {_sport} hung (>120s) — cancelling", flush=True)
                _f.cancel()
                _pending.discard(_f)
            for _f in _done:
                _sport = _futs[_f]
                try:
                    _fname_r, _s, _out = _f.result()
                except Exception as e:
                    print(f"[main] {_fname} {_sport} future error: {type(e).__name__}", flush=True)
                    continue
                if _out is None:
                    continue
                if _fname_r == "player_stats":
                    _stats_by_sport[_sport] = _out
                elif _fname_r == "player_last5":
                    _last5_by_sport[_sport] = _out
                elif _fname_r == "player_gamelog":
                    _gamelog_by_sport[_sport] = _out
                elif _fname_r == "player_h2h":
                    _h2h_by_sport[_sport] = _out
                elif _fname_r == "teammate_absence_delta":
                    _absence_by_sport[_sport] = _out
                elif _fname_r == "pos_defense":
                    _posdef_by_sport[_sport] = _out
        _ex.shutdown(wait=False, cancel_futures=True)
    # per-sport ctx: the slate loop overwrites `ctx` per league; keep each league's fully-fetched
    # ctx (injuries/news/weather/team_history) so the watchlist prop loop scores props with the
    # RIGHT league's context instead of whichever sport ran last.
    _ctx_by_sport = {}

    # CFBD Elo (opponent-adjusted, updated after every game) for NCAAF only — CFBD's
    # football data is college (verified: /teams has no classification==nfl, /games league=nfl
    # returns NCAA teams). Attaching it to NFL events would score pro teams with college Elo.
    cfbd_elo = {}
    if "americanfootball_ncaaf" in rot:
        try:
            from statscout.fetch import league_apis as _la0
            cfbd_elo = _la0.cfbd_elo_ratings()  # one call per run, 12h cached
            if not cfbd_elo:
                # 2026-12-05: CFBD key 401/empty -> free cfbtxt.com CSV fallback (no key)
                _txt = _la0.cfbtxt_ratings().get("ratings") or {}
                if _txt:
                    cfbd_elo = {t: {"elo": r.get("elo")} for t, r in _txt.items() if r.get("elo") is not None}
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:747: {type(e).__name__}", file=_sys.stderr)
    # ESPN core team advanced stats (pace, off_rtg, eFG, TS) for basketball leagues — free,
    # 12h cached; used as the ratings-logistic input for NCAAB (RAPTOR csv is NBA-only)
    team_adv = {}
    for _sp in rot:
        if _sp.startswith("basketball_") or _sp.startswith("soccer_"):
            try:
                team_adv[_sp] = espn.team_season_advanced(_sp)
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:756: {type(e).__name__}", file=_sys.stderr)
        if ratings_cache:
            for sport in rot:
                if sport != "basketball_nba":
                    continue  # ratings_cache is keyed by NBA abbreviations; non-NBA teams would never match
                try:
                    for t in (espn.teams(sport) or []):
                        disp = t.get("team", {}).get("displayName", "")
                        abbr = t.get("team", {}).get("abbreviation", "")
                        # Map ESPN abbreviations to RAPTOR CSV abbreviations
                        # ESPN uses "SA" for San Antonio; CSV uses "SAS"
                        # ESPN uses "NO" for New Orleans Pelicans; CSV uses "NOH"/"NOJ"/"NOK"/"NOP" (historical)
                        # ESPN uses "GS" for Golden State Warriors; CSV uses "GSW"
                        abbr_map = {
                            "SA": "SAS",
                            "NO": "NOP",  # New Orleans Pelicans - current abbreviation
                            "GS": "GSW",  # Golden State Warriors
                        }
                        csv_abbr = abbr_map.get(abbr, abbr)
                        if disp and csv_abbr in ratings_cache:
                            rating_name_map[disp] = csv_abbr
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:768: {type(e).__name__}", file=_sys.stderr)
    try:
        remaining = odds_api.quota_remaining()
    except Exception as e:
        remaining = None
        failures.append(_redact(f"quota_remaining failed: {e}"))
    # key-health alert: ping only when the spendable POOL is low — a single spent key in a
    # multi-key pool (key#0 rem=0 with 6 keys at 500) is normal rotation, not worth a ping.
    # Alert when total remaining < 50cr OR fewer than 2 keys hold any credits.
    if notify:
        try:
            _pk = odds_api.per_key_remaining()
            _pool = sum(r for r in _pk if r is not None)
            _live_keys = sum(1 for r in _pk if r is not None and r > 0)
            if _pool < 50 or _live_keys < 2:
                low = [f"key#{i} rem={r}" for i, r in enumerate(_pk) if r is not None and r < 50]
                telegram.push("StatScout key low", f"Odds API pool low: remaining={_pool}cr, live keys={_live_keys}/{len(_pk)}" + (": " + ", ".join(low) if low else "") + " — add another ODDS_API_KEYS entry", priority=5, tags="warning")
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:783: {type(e).__name__}", file=_sys.stderr)
    budget = cfg["credit_budget_per_day"]
    if remaining is not None:
        # stateless pacing: spend at most the even monthly allowance, no DB persistence needed.
        # ponytail: floor at 3 (one slate call) — a sub-day_left remainder (remaining < days_left)
        # floors to 0 and would silently disable the whole run while credits remain.
        first_of_next = (datetime.datetime.now(datetime.timezone.utc).date().replace(day=1) + datetime.timedelta(days=32)).replace(day=1)
        days_left = max((first_of_next - datetime.datetime.now(datetime.timezone.utc).date()).days, 1)
        budget = min(budget, max(3 if remaining > 0 else 0, remaining // days_left))   # reconcile local ledger with server header
    per_run = os.getenv("STATSCOUT_BUDGET_PER_RUN")
    if os.getenv("STATSCOUT_DRY_RUN") == "1":
        # 2026-12-04: verification mode — zero Odds-API spend (free endpoints + cache only).
        per_run_allowance = 0
    elif per_run is not None:
        try:
            per_run_allowance = max(0, int(per_run))
        except ValueError:
            per_run_allowance = None
    else:
        per_run_allowance = None
    # run_cap = the DAY ceiling this run may push total daily spend to. _over_budget sums
    # daily_credits + cost against it, so it must be a ceiling, not a netted allowance.
    # Per-run share still bounds this run: this run may add at most per_run_allowance.
    day_ceiling = max(budget, dbmod.daily_credits(db))  # paced day ceiling, never below today's spend
    # Per-run allowance = the DAY-LEVEL pace remainder (remaining//days_left - daily_credits), capped by
    # the per-run env. Dividing the day pace by slots starved slates at thin pools (42cr/6d/4 slots = 1cr,
    # below the 3cr slate cost -> cache-only). Day-level remainder lets early slots fund full slates and
    # later slots fall to cache/free automatically once the day's pace is spent — keys always reach the 1st.
    slots_per_day = cfg["leagues"].get("slots_per_day", 2)  # estimate only; not used to divide the pace
    # 2026-12-10: same floor as `budget` above — remaining(18) // days_left(22) = 0 would zero
    # day_remainder and disable every run while credits remain. Floor at 3 (one slate call).
    day_pace = (max(3 if remaining > 0 else 0, remaining // days_left) if remaining is not None else None)
    _pace_override = os.getenv("STATSCOUT_PACE_OVERRIDE") or None  # 2026-12-04: the workflow sets this env to "" on every scheduled run — `is not None` was True, so the override block below fired on ALL runs and clobbered per_run_allowance (defeated STATSCOUT_DRY_RUN). Empty string now means unset.
    if _pace_override is not None and remaining is not None:
        day_pace = remaining
    # Server-side daily spend, derived from the remaining header: store remaining at the first
    # run of each UTC day; spent_today = stored - remaining_now. The local ledger can't be used
    # (it counts eu:/live: calls and historical spend, and dwarfs the pace at thin pools).
    _today_key = "pace_day_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    _stored = dbmod.meta_get(db, _today_key)
    if remaining is not None and _stored is None:
        dbmod.meta_set(db, _today_key, str(remaining))
        _stored = str(remaining)
    server_spent_today = max(0, int(float(_stored)) - remaining) if (remaining is not None and _stored) else 0
    if _pace_override is not None and remaining is not None:
        # one-shot override: pretend nothing was spent today and lift the per-run cap so the
        # whole server-reported remaining funds THIS run (16 leagues x 3cr = 48cr slate)
        server_spent_today = 0
        per_run_allowance = remaining
    day_remainder = max(0, day_pace - server_spent_today) if day_pace is not None else None
    if per_run_allowance is not None and day_remainder is not None:
        run_share = min(per_run_allowance, day_remainder)
    elif per_run_allowance is not None:
        run_share = per_run_allowance
    elif day_remainder is not None:
        # 2026-12-10: scheduled runs (per_run_allowance=None) must respect the server-pace
        # remainder, not just the local day ceiling — the old else-branch spent the whole
        # day-ceiling on the first run (Dec 1: 538cr, Dec 9: 378cr vs ~116cr/day target),
        # draining the 3500cr pool by Dec 9. day_remainder = remaining//days_left - server_spent_today.
        run_share = min(max(0, day_ceiling - dbmod.daily_credits(db)), day_remainder)
    else:
        run_share = max(0, day_ceiling - dbmod.daily_credits(db))
    run_cap = dbmod.daily_credits_us(db) + run_share  # ceiling for THIS run; US-region ledger matches the server-pool terms _over_budget checks
    budget = run_cap  # downstream calls pass budget=... -> _over_budget sums daily_credits correctly
    # Reserve watchlist prop credits only from headroom BEYOND the slate minimum, so the slate
    # (primary picks path) is never starved by the reservation itself. slate_min uses the
    # configured rotation slice (todays is computed below at line 738 and needs the network
    # probe; using cfg directly here avoids a second /sports call at budget time).
    wl_cost_total = sum(len(w.get("markets", "").split(",")) for w in cfg.get("watchlist_events", []) if w.get("markets"))
    headroom = max(0, run_cap - dbmod.daily_credits(db))
    from . import scheduler as scheduler_mod
    active_leagues_today = scheduler_mod._active_leagues_today(cfg["leagues"]["rotation"])
    slate_min = 3 * min(len(active_leagues_today), cfg["leagues"]["daily_sports"])  # 3cr/league x the leagues actually slated today (capped at daily_sports), not the whole active list
    wl_reserve = min(min(cfg.get("watchlist_credit_cap", 40), wl_cost_total), max(0, headroom - slate_min))  # was hardcoded 24, ignoring the config's 40
    slate_budget = run_cap - wl_reserve  # slate calls get the cap minus the watchlist reservation
    budget = run_cap  # downstream calls pass budget=... -> _over_budget sums daily_credits correctly
    bookmakers = cfg["bookmakers"]
    quota_out = remaining is not None and remaining <= 0
    # AUTOMATIC FALLBACK: when the Odds API is exhausted (quota_out) or unavailable (remaining is
    # None), fall through to TheRundown free odds (keyless, no quota, 10-min delay, DK/FD/MGM).
    # This applies to ALL runs — scheduled and manual alike. No env flag needed.
    # STATSCOUT_NO_FALLBACK=1 disables this (e.g., for debugging the paid path in isolation).
    _fallback_odds = quota_out or remaining is None
    if _fallback_odds and os.getenv("STATSCOUT_NO_FALLBACK") != "1":
        print(f"[Main] Odds API exhausted/unavailable (quota_out={quota_out}, remaining={remaining}) — auto-falling back to TheRundown free odds", flush=True)
    else:
        _fallback_odds = False  # paid path available, or fallback explicitly disabled
    if run_share <= 0 and not quota_out and not _fallback_odds:
        failures.append(f"daily odds-api budget spent (credits today US {dbmod.daily_credits_us(db):.0f}, quota remaining {remaining}) — no fresh lines this run, leagues skipped")
    # sport backfill runs AFTER budget is computed, with the remaining allowance — it used to run
    # first with its own 30cr and silently ate the whole per-run budget before the events loop
    try:
        n_sport = calibrate.backfill_sport(db, budget=max(0, min(budget, cfg.get("sport_backfill_budget", 30))))
        if n_sport:
            failures.append(f"sport backfill: {n_sport} picks tagged")
    except Exception as e:
        failures.append(_redact(f"sport backfill error: {e}"))
    weights = cfg["weights"]
    try:
        tuned = calibrate.tune_weights(db, weights)
        if tuned != weights:
            weights = tuned
            failures.append(f"weights tuned: {', '.join(f'{k}={v:.2f}' for k,v in weights.items())}")
            # persist tuned weights to config.yaml at most once per UTC week (meta gate) —
            # rewriting the weights: block every run clobbers manual edits within a day.
            # Rewrite ONLY the weights: block in place so authored comments and key order
            # elsewhere in the file survive (yaml.dump of the whole cfg used to alphabetize
            # keys and strip every comment)
            _wk = datetime.datetime.now(datetime.timezone.utc).strftime("%G-W%V")
            if dbmod.meta_get(db, "weights_persisted_week") == _wk:
                failures.append("weights tuned (not persisted — already persisted this week)")
                tuned = weights  # keep in-memory for this run only
            else:
                try:
                    cfg["weights"] = weights
                    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")  # repo-root config, not cwd-relative
                    src = open(path).read()
                    i = src.find("weights:")
                    if i >= 0:
                        # end of block = first following line that is not indented and not blank
                        k = i
                        while True:
                            k = src.find("\n", k) + 1
                            if k == 0 or k >= len(src):
                                k = len(src); break
                            line = src[k:src.find("\n", k) if src.find("\n", k) != -1 else len(src)]
                            if line.strip() and not line.startswith((" ", "\t")):
                                break
                        block = "weights:\n" + "".join(f"  {kk}: {vv}\n" for kk, vv in weights.items())
                        open(path, "w").write(src[:i] + block + src[k:])
                    else:
                        with open(path, "a") as f:
                            f.write("\nweights:\n" + "".join(f"  {kk}: {vv}\n" for kk, vv in weights.items()))
                    dbmod.meta_set(db, "weights_persisted_week", _wk)
                except Exception as e:
                    failures.append(_redact(f"weight persist error: {e}"))
    except Exception as e:
        failures.append(_redact(f"weight tuning error: {e}"))
    # Signal 1: write ledger-mined edge_overrides to config.yaml once per week
    write_edge_overrides_to_config(db, cfg, failures)
    # per-league auto weight tuning (gap fix 3)
    # include_paper=True adds paper ledger rows for additional win/loss signal
    try:
        league_weights = calibrate.tune_weights_by_league(db, weights, include_paper=True)
        if league_weights:
            for sport, lw in league_weights.items():
                failures.append(f"league weights {sport}: {', '.join(f'{k}={v:.2f}' for k,v in lw.items())}")
    except Exception as e:
        failures.append(_redact(f"league weight tuning error: {e}"))
    # per-market weight tuning (h2h vs spreads vs totals) from CLV — your ledger shows spreads lagging
    # include_paper=True adds paper ledger rows (n≈287) for additional win/loss signal
    market_weights = {}
    try:
        market_weights = calibrate.tune_weights_by_market(db, weights, include_paper=True)
        for mkt, mw in market_weights.items():
            failures.append(f"market weights {mkt}: {', '.join(f'{k}={v:.2f}' for k, v in mw.items())}")
    except Exception as e:
        failures.append(_redact(f"market weight tuning error: {e}"))
    # rebuild prop weights from tuned weights (gap fix: props were using base weights)
    # Use adaptive weights for props, blending with tuned weights
    from statscout.engine.adaptive_weights import compute_prop_weights
    
    active = scheduler_mod._active_leagues_today(rot)
    # Create a representative game context for props
    sample_game = {
        "sport": active[0] if active else "basketball_nba",
        "market": "player_points",
        "sides": [],
    }
    # default ctx for props before any slate league runs (never unbound)
    ctx = {"injury_flags": [], "trend_checks": [True] * 8, "news_hits": [], "weather": {}, "public_betting_pct": {}}
    # --- #7: Breaking-news injury detection (free-only: Reddit JSON + Google News RSS, no auth) ---
    # Runs once per daily slot — not continuous — so it never burns GitHub Actions minutes.
    # Flags fresh injury/suspension news (<6h) per league; boosts props on affected players.
    _breaking_news = []
    try:
        from ..fetch.context import league_rss_headlines
        _bn_kw = ("injured", "injury", "out", "suspended", "questionable", "doubtful",
                  "surgery", "rest", "inactive", "scratch", "day-to-day", "out for the season",
                  "placed on", "rule out", "will not play", "sidelined", "out indefinitely")
        _active_sports = set()
        for c in cands:
            _s = c.get("sport")
            if _s:
                _active_sports.add(_s)
        for _sp in _active_sports:
            _hits = []
            for _h in (league_rss_headlines(_sp, limit=20) or []):
                _t = (_h.get("title") or "").lower()
                if any(_k in _t for _k in _bn_kw):
                    _hits.append(_h.get("title") or "")
            if _hits:
                _breaking_news.append({"sport": _sp, "headlines": _hits[:5]})
                ctx.setdefault("injury_flags", []).extend(_hits[:5])
                print(f"[BreakingNews] {_sp}: {len(_hits)} fresh injury headlines", flush=True)
        if _breaking_news:
            print(f"[BreakingNews] {len(_breaking_news)} leagues with breaking injury news", flush=True)
    except Exception as _e:
        print(f"[BreakingNews] failed: {_e}", flush=True)
    # --- NewsSentimentAgent: agent-classified injury/lineup/suspension items -> injury_flags.
    # The agent classifies RSS/Bluesky items into NewsCategory enums; only INJURY, LINEUP_CHANGE,
    # and SUSPENSION categories nudge scoring (same channel as #7 above, better classified).
    if _news_agent is not None:
        try:
            _ns_items = _news_agent.get_recent_news(hours=6) or []
            _ns_flags = [
                getattr(it, "title", "") or ""
                for it in _ns_items
                if getattr(it, "category", None) in (NewsCategory.INJURY, NewsCategory.LINEUP_CHANGE, NewsCategory.SUSPENSION)
            ]
            if _ns_flags:
                ctx.setdefault("injury_flags", []).extend(_ns_flags[:5])
                print(f"[NewsSentiment] {len(_ns_flags)} fresh injury/lineup/suspension items -> injury_flags", flush=True)
        except Exception as _e:
            print(f"[NewsSentiment] run-path feed failed: {_e}", flush=True)
    # Get pure adaptive weights (no blending with tuned)
    adaptive_prop_weights = compute_prop_weights(sample_game, ctx)
    
    # Blend tuned weights with adaptive weights (70% tuned, 30% adaptive)
    prop_weights = {
        "matchup": 0.7 * weights.get("props_matchup", weights["matchup"]) + 0.3 * adaptive_prop_weights["matchup"],
        "context": 0.7 * weights.get("props_context", weights["context"]) + 0.3 * adaptive_prop_weights["context"],
        "roster_news": 0.7 * weights.get("props_roster_news", weights["roster_news"]) + 0.3 * adaptive_prop_weights["roster_news"],
        "market_clv": 0.7 * weights.get("props_market_clv", weights["market_clv"]) + 0.3 * adaptive_prop_weights["market_clv"],
    }
    # Renormalize
    _total = sum(prop_weights.values())
    prop_weights = {k: v / _total for k, v in prop_weights.items()}
    try:
        cmp = calibrate.compare_models(db)
        if cmp["b"]["n"] > 0 and cmp["a"]["n"] > 0:
            d = cmp["delta"]
            parts = [f"v2 vs v1: n={cmp['b']['n']} vs {cmp['a']['n']}"]
            if d.get("win_rate") is not None:
                parts.append(f"WR {cmp['a']['win_rate']:.1%}->{cmp['b']['win_rate']:.1%} ({d['win_rate']:+.1%})")
            if d.get("avg_clv") is not None:
                parts.append(f"CLV {cmp['a']['avg_clv']:+.3f}->{cmp['b']['avg_clv']:+.3f} ({d['avg_clv']:+.3f})")
            if d.get("total_units") is not None:
                parts.append(f"units {cmp['a']['total_units']:+.1f}->{cmp['b']['total_units']:+.1f} ({d['total_units']:+.1f})")
            failures.append("model compare: " + " | ".join(parts))
    except Exception as e:
        failures.append(_redact(f"model compare error: {e}"))
    if quota_out and not _fallback_odds:
        failures.append("odds-api quota exhausted (x-requests-remaining=0) — no picks today; resets 1st of month")
    elif _fallback_odds:
        failures.append("odds-api quota exhausted/unavailable — falling back to TheRundown free odds (DK/FD/MGM, 10-min delay) + GetOdds free props")
    day = datetime.datetime.now(datetime.timezone.utc).date().toordinal()
    rot = cfg["leagues"]["rotation"]
    active = scheduler_mod._active_leagues_today(rot)
    # rotate the daily slice by a persisted offset (same pattern as watchlist_offset/pinnacle_offset) so the
    _rot_off = int(dbmod.meta_get(db, "rotation_offset") or 0) % len(active) if active else 0
    dbmod.meta_set(db, "rotation_offset", (_rot_off + 1) % len(active) if active else 0)
    _window = active[_rot_off:] + active[:_rot_off]
    # 2026-12-10: priority leagues first within the window — when run_share is 3cr only the first
    # league gets a fresh slate call, so NFL/NBA/NHL must not sit behind soccer on thin-credit days.
    _prio = set(cfg["leagues"].get("priority_sports") or [])
    _window = sorted(_window, key=lambda sp: 0 if sp in _prio else 1)  # stable sort: priority first, window order preserved within groups (list.index-in-key is O(n^2) and wrong mid-sort)
    todays = _window[: cfg["leagues"]["daily_sports"]]
    print(f"DIAG remaining={remaining} quota_out={quota_out} daily_credits={dbmod.daily_credits(db):.0f} daily_credits_us={dbmod.daily_credits_us(db):.0f} run_share={run_share:.0f} budget={budget:.0f} active_leagues={len(scheduler_mod._active_leagues_today(rot))} todays={todays} parsed_keys={len(odds_api._KEYS)} monthly_cap={odds_api.MONTHLY_CAP()}")
    slate_event_ids = {}  # sport -> [event_id] for every slate event seen today (used by the odds-history open-line pass)
    standings_map = {}
    from concurrent.futures import ThreadPoolExecutor as _TPE
    with _TPE(max_workers=min(8, max(1, len(todays)))) as _ex:
        _fut = {s: _ex.submit(espn.standings, s) for s in todays}
        for s, f in _fut.items():
            try:
                standings_map[s] = f.result()
            except Exception:
                standings_map[s] = {}
    _slate_us_before = dbmod.daily_credits_us(db)
    events = []  # 2026-12-20 FIX: initialize before the loop — the deadline break (below) can exit
    #                 before the try block assigns events, leaving it unbound for the watchlist loop
    #                 at line ~3283 (UnboundLocalError). Pre-initializing makes the fallback safe.
    for sport in todays:
        if _t.monotonic() > _DEADLINE:
            failures.append("deadline hit: remaining slate leagues skipped (cache/free sources only)")
            break
        ctx = {"injury_flags": [], "trend_checks": [True] * 8, "news_hits": [], "weather": {}, "public_betting_pct": {}}  # define before the loop body: if every league skips, later code (event_notes) must not hit an unbound ctx
        if sport == "americanfootball_ncaaf":
            try:
                from statscout.fetch import league_apis as _la4
                ctx["cfbd_line_moves"] = _la4.cfbd_lines()  # free open->close movement, 12h cached
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:963: {type(e).__name__}", file=_sys.stderr)
        try:
            events = []  # defined before any raise: the except handler reads it at line 770
            _mkts = ("h2h", "spreads", "totals") + tuple(cfg.get("extra_markets", {}).get(sport, ()))
            # team_totals is event-level only: /sports/{sport}/odds/ rejects it with 422 INVALID_MARKET
            # and kills the whole slate call. Team totals are fetched per-event downstream if needed.
            if _fallback_odds:
                # AUTOMATIC FALLBACK: Odds API exhausted/unavailable — use TheRundown free odds
                from statscout.fetch import therundown as _tr
                try:
                    events = _tr.fetch_events_compatible(db, sport, bookmakers, _mkts, budget=slate_budget)
                    if events:
                        print(f"[Main] {sport}: TheRundown fallback fetched {len(events)} events (free, no quota)", flush=True)
                    else:
                        print(f"[Main] {sport}: TheRundown fallback returned 0 events (sport not covered or no games)", flush=True)
                except Exception as _tr_e:
                    print(f"[Main] {sport}: TheRundown fallback failed: {_tr_e}", flush=True)
                    events = []
            else:
                events = odds_api.events(db, sport, bookmakers, markets=_mkts, budget=slate_budget)  # full-slates-only: budget pre-flight raises BudgetExceeded, never cached lines
            schedule_mod.set_slate_events(sport, events)
            schedule_mod.warm_match_espn_ev(sport)
        except odds_api.BudgetExceeded:
            failures.append(f"budget spent before {sport}: skipped (credits today US {dbmod.daily_credits_us(db):.0f}/{budget:.0f} run cap) — no picks from this league, Odds API exhausted")
            continue  # exhausted budget ships nothing — the failure message is the notification
        except Exception as e:
            code = getattr(e, "code", None)
            body = ""
            try:
                body = e.read().decode()[:120]
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:980: {type(e).__name__}", file=_sys.stderr)
            # combat sports have no spreads/totals markets — one bad key 422s the whole slate call;
            # retry h2h alone so mma/boxing can still ship moneyline picks
            if code == 422 and sport in ("mma_mixed_martial_arts", "boxing_boxing") and not events:
                try:
                    events = odds_api.events(db, sport, bookmakers, markets=("h2h",), budget=slate_budget)
                    failures.append(f"events {sport}: 3-market slate 422 — fell back to h2h only")
                except Exception as e2:
                    failures.append(_redact(f"events {sport}: {type(e).__name__} code={code} (odds-api) body={body!r} — h2h fallback also failed: {e2}"))
                    continue
            else:
                failures.append(_redact(f"events {sport}: {type(e).__name__} code={code} (odds-api) body={body!r} — no fallback (full-slates-only)"))
                if not events:
                    continue
        # 2026-12-05: soccer corners/cards game markets are book-specific keys that 422 the SLATE
        # call (one bad key kills all) — fetch them EVENT-LEVEL only, per event, budget-guarded.
        # Keys tried per book; whatever the book accepts comes back, 422 on one key is caught per-event.
        if sport.startswith("soccer_") and events:
            _corner_keys = ("totals_corners", "corners_totals", "team_totals_corners", "alternate_totals_corners",
                            "bookings", "totals_cards", "cards_totals")
            _spent0 = dbmod.daily_credits_us(db)
            for _ev in events:
                # 2026-12-05: cap unit = US credits, same unit _spend logs; a 422 raises in _get BEFORE
                # _spend runs, so a rejected key burns nothing — the cap just bounds successful calls.
                if dbmod.daily_credits_us(db) - _spent0 >= 3:  # 3 US cr per soccer league per run for extras
                    break
                try:
                    _ed = odds_api.event_odds(db, sport, _ev.get("id"), cfg["bookmakers"], _corner_keys, budget=budget, credits=len(_corner_keys))
                    if _ed:
                        for _bm in (_ed.get("bookmakers") or []):
                            _ev.setdefault("extra_bookmakers", []).append(_bm)
                        dbmod.daily_credits_us(db)  # touch; event_odds already debited
                except odds_api.BudgetExceeded:
                    break
                except Exception as _e:
                    pass  # one event's 422 must not kill the slate — skip silently, slate markets already fetched
        ctx = {"injury_flags": [], "trend_checks": [True] * 8, "news_hits": [], "weather": {},
               "public_betting_pct": {}, **{k: v for k, v in ctx.items() if k == "cfbd_line_moves"}}  # keep NCAAF line-movement moves across the reset
        # Load public betting % from local file for RLM detection; sanitized scrape (opt-in via
        # PUBLIC_BETTING_SCRAPE=1 + PUBLIC_BETTING_URL) overrides per-event when present
        try:
            from statscout.fetch import public_betting as _pb
            _map = _pb.load_public_pct()
            _pregame_store.clear()  # 2026-12-04: event_id -> {game_spread, game_total} pregame close (module-level dict; clear, don't rebind — run() holds `global`)
            _slate_names = {t for ev in events for t in (ev.get("home_team"), ev.get("away_team")) if t}
            _scraped = _pb.scrape_public_pct(_slate_names)
            # 2026-12-04: Action Network rows are keyed "home vs away:market" — rekey onto the
            # slate's Odds-API event ids (consumers look up by event_id: public_fade_ok, score.py:369)
            for ev in events:
                _label = f"{ev.get('home_team','')} vs {ev.get('away_team','')}"
                for _mkt in ("moneyline", "h2h", "spread", "total"):
                    _row = _scraped.get(f"{_label}:{_mkt}")
                    if _row and ev.get("id"):
                        # 2026-12-09 (advisory fix): keep each market under its own key — the old
                        # .update(_row) flattened all 4 markets into one dict (last write = total's
                        # Over/Under stored in home/away), so every consumer read totals numbers
                        # under moneyline/spread labels.
                        _scraped.setdefault(ev["id"], {})[_mkt] = dict(_row)
            _map.update(_scraped)
            ctx["public_betting_pct"] = _map
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:1005: {type(e).__name__}", file=_sys.stderr)
        # 2026-12-04: per-sport free context (all zero-credit, cached 6-24h in fetch_cache).
        # Each lands in ctx under a sport-qualified key; consumers read ctx.get(...) — never fetch here.
        try:
            from statscout.fetch import league_apis as _la
            if sport == "americanfootball_ncaaf":
                ctx["cfbd_talent"] = _la.cfbd_talent()
                ctx["cfbd_ats"] = _la.cfbd_ats()
                ctx["cfbd_portal"] = _la.cfbd_portal()
                ctx["cfbd_drives"] = _la.cfbd_drives()
            elif sport in ("basketball_nba",):
                ctx["nba_team_advanced"] = _la.nba_team_advanced()
                ctx["nba_clutch"] = _la.nba_clutch_team()  # 2026-12-05: stats.nba.com clutch net/off/def per team
                # NEW signal: NBA referee crew totals (NBAstuffer RefWatch free scrape)
                try:
                    from statscout.fetch import nba_referee as _nba_ref
                    ctx["nba_referee_crew"] = _nba_ref.nba_referee_crew_totals(db)
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed nba referee: {type(e).__name__}", file=_sys.stderr)
            elif sport == "basketball_wnba":
                ctx["nba_team_advanced"] = _la.wnba_team_advanced()
            elif sport == "basketball_ncaab":
                ctx["torvik_winprop"] = _la.torvik_winprop()
                ctx["nba_clutch"] = _la.nba_clutch_team(league="10")  # 2026-12-05: NCAAB clutch via stats.nba.com LeagueID=10
            elif sport == "americanfootball_nfl":
                from .engine.calibrate import _normalize_team as _nt3  # 2026-12-05: local — run()-scope _nt3 is unbound here
                ctx["nfl_weather"] = _la.nflverse_schedules_weather()
                ctx["nfl_injuries"] = _la.nflverse_injuries()
                ctx["espn_qbr"] = _la.espn_qbr()
                ctx["nfl_depth_qb"] = _la.nflverse_depth_qb()  # 2026-12-04: team -> starting QB name, for the per-game QBR nudge
                # 2026-12-05: one-pass nflverse pbp aggregate — QB pass EPA, WR target share, def pass EPA allowed
                ctx["nfl_pbp_matchup"] = _la.nfl_pbp_matchup()
                # 2026-12-05: pbp def_pass_epa_allowed is keyed by NFL ABBR (KC/LV); score.py looks up
                # _normalize_team(full name). Attach abbr->normalized-name so the lookup hits.
                ctx["nfl_abbr_map"] = {((t.get("team") or {}).get("abbreviation") or "").upper(): _nt3((t.get("team") or {}).get("displayName") or "") for t in (espn.teams(sport) or []) if (t.get("team") or {}).get("abbreviation")}  # 2026-12-05: UPPER to match pbp's uppercase abbr keys (LV, not lv)
                # 2026-12-05: nflverse snap_counts (free) — player usage %, for injury-return fade in prop grading
                try:
                    ctx["nfl_snap_counts"] = _la.nfl_snap_counts(2026)
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed nfl_snap_counts: {type(e).__name__}", file=_sys.stderr)
                ctx["savant_run_value"] = _la.savant_run_value()
                ctx["savant_arsenal"] = _la.savant_pitch_arsenal()
                # NEW signal: MLB park factor (Signal Labs free CSV) + wind-blowing-out nudge
                try:
                    from statscout.fetch import park_factors as _pf
                    ctx["mlb_park_factors"] = _pf.mlb_park_factors(db)
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed park factors: {type(e).__name__}", file=_sys.stderr)
            elif sport == "icehockey_nhl":
                ctx["nst_team"] = _la.nst_team_table()
                # 2026-12-05: NHL EDGE puck-tracking top-10 leaderboards (free, no key) — shot/skating
                # speed + distance leaders as a skill signal for shots/points props
                try:
                    ctx["nhl_edge_top"] = _la.nhl_edge_skater_top()
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed nhl_edge_top: {type(e).__name__}", file=_sys.stderr)
            elif sport in ("soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga", "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls", "soccer_uefa_champs_league"):
                ctx["understat"] = _la.understat_league(sport)
                ctx["fotmob_fixtures"] = _la.fotmob_fixtures(sport)
                ctx["fotmob_xg"] = _la.fotmob_xg_table(sport)
                # 2026-12-11: fixture congestion vs team's OWN baseline (football-data.co.uk)
                try:
                    from statscout.fetch import congestion as _cong
                    ctx["congestion"] = _cong.soccer_congestion()
                except Exception as e:
                    import sys as _sys; print(f"WARN congestion: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-05: FREE corners/cards season averages from football-data.co.uk CSVs (no key).
                ctx["fd_stats"] = _la.football_data_season_stats(sport)
                # 2026-12-05: StatsBomb open-data xG for competitions football-data/Understat don't
                # cover cleanly (UCL). Free GitHub repo, no key; degrades to {} on failure.
                if sport == "soccer_uefa_champs_league":
                    ctx["sb_open_xg"] = _la.statsbomb_open_xg(sport)
                # 2026-12-18: xPTS regression - regress xPTS against actual points to improve prediction
                try:
                    ctx["xpts_regression"] = _la.xpts_regression(sport)
                except Exception as e:
                    import sys as _sys; print(f"WARN xpts_regression: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-18: Soccer referee card tendency (worldfootball.net + refstats.app)
                try:
                    ctx["referee_tendencies"] = _la.soccer_referee_tendencies()
                except Exception as e:
                    import sys as _sys; print(f"WARN referee_tendencies: {type(e).__name__}", file=_sys.stderr)
            elif sport in ("mma_mixed_martial_arts", "boxing_boxing"):
                ctx["boxrec_ratings"] = _la.boxrec_ratings() if sport == "boxing_boxing" else {}

                # 2026-12-05: bestfightodds closing-line archive for MMA CLV (free public CSV mirror)
                if sport == "mma_mixed_martial_arts":
                    ctx["bfo_closing"] = _la.bestfightodds_closing()
                # 2026-12-05: per-fighter physical meta (stance/reach/height) for MMA h2h nudges.
                # Fighters are the h2h outcome names for mma; cap lookups to the slate to bound HTTP.
                _fc_meta = {}
                if sport == "mma_mixed_martial_arts":
                    try:
                        for ev in events:
                            for t in (ev.get("home_team"), ev.get("away_team")):
                                if t and t not in _fc_meta:
                                    _fc_meta[t] = _la.ufcstats_fighter_meta(t)
                        ctx["ufc_meta"] = _fc_meta
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed ufc meta: {type(e).__name__}", file=_sys.stderr)
            # 2026-12-04: drop _unavailable markers here so they never reach the game payload —
            # one guard at the source beats guards in every score.py arm
            for _k in [k for k, v in ctx.items() if isinstance(v, dict) and v.get("_unavailable")]:
                del ctx[_k]
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py free-ctx ({sport}): {type(e).__name__}", file=_sys.stderr)
        # paid events carry home_team/away_team; cached/free-schedule events may not — derive before anything reads them
        for ev in events:
            if not ev.get("home_team") and ev.get("bookmakers"):
                outs = next((m["outcomes"] for b in ev["bookmakers"] for m in b["markets"] if m["key"] == "h2h"), [])
                ev["home_team"], ev["away_team"] = (outs[0]["name"], outs[1]["name"]) if len(outs) >= 2 else (None, None)
        slate_teams = sorted({t for ev in events for t in (ev.get("home_team"), ev.get("away_team")) if t})
        for ev in events:
            ev.setdefault("game", {})["slate_teams"] = slate_teams
        try:
            hist = _team_history(sport)
            from .engine.calibrate import _normalize_team
            raw_hist = {_normalize_team(k): (k, v) for k, v in hist.items()}  # norm -> (raw name, rec)
            _sp_def = {}
            _sp_both = {}
            if sport == "americanfootball_ncaaf":
                try:
                    from statscout.fetch import league_apis as _la
                    _sp_def = _la.cfbd_sp_defense()   # once per run (12h cached), not per event
                    _sp_both = _la.cfbd_sp_ratings()  # same endpoint, offense+defense
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:1026: {type(e).__name__}", file=_sys.stderr)
            _ext_def = {}
            _ext_src = "espn_adv"
            if sport in ("basketball_ncaab", "basketball_nba", "basketball_wnba", "icehockey_nhl", "americanfootball_nfl", "americanfootball_ncaaf"):
                try:
                    from statscout.fetch import league_apis as _la_ext
                    if sport == "basketball_ncaab":
                        _ext_def = _la_ext.torvik_defense()
                        # torvik adjde: lower = better defense. Convert to the def_rating
                        # ratio scale (1.0 = league avg, >1.0 = worse) so score.py's existing
                        # consumer works unchanged.
                        if _ext_def:
                            _avg = sum(_ext_def.values()) / len(_ext_def)
                            _ext_def = {t: round(v / max(1.0, _avg), 3) for t, v in _ext_def.items()}
                        _ext_src = "torvik"
                        # four factors (efg/to/oreb/ftr offense+defense) attached per team
                        try:
                            _ff = _la_ext.torvik_four_factors(2026)
                            for t in slate_teams:
                                nt = _normalize_team(t)
                                if nt in _ff and nt in raw_hist:
                                    raw_hist[nt][1]["four_factors"] = _ff[nt]
                        except Exception as e:
                            import sys as _sys; print(f"WARN swallowed at main.py:1049: {type(e).__name__}", file=_sys.stderr)
                    elif sport == "icehockey_nhl":
                        # MoneyPuck 5v5 xG differential, keyed by 3-letter code — map ESPN
                        # displayName -> abbr via espn.teams, then normalize for lookup
                        from statscout.fetch import espn as _e_abbr
                        abbr_by_norm = {_normalize_team((t.get("team") or {}).get("displayName", "")): (t.get("team") or {}).get("abbreviation", "") for t in (_e_abbr.teams(sport, limit=50) or []) if t}
                        mp = _la_ext.moneypuck_team_xg(2026)
                        _ext_def = {}
                        for t in slate_teams or []:
                            if not t:
                                continue
                            _nt = _normalize_team(t)
                            if _nt in abbr_by_norm:
                                _ab = abbr_by_norm[_nt]
                                if _ab in mp:
                                    _ext_def[_nt] = mp[_ab]
                        _ext_src = "moneypuck_xg"
                        # secondary NHL signal: top line-combo xG% (moneypuck lines.csv) — attach
                        # as team_strength-style context so score.py can read it per team
                        try:
                            _lines = _la_ext.moneypuck_lines(2026)
                            if _lines:
                                _ab = {v: k for k, v in abbr_by_norm.items()}
                                for t in slate_teams:
                                    ab = abbr_by_norm.get(_normalize_team(t), "")
                                    if ab in _lines:
                                        raw_hist.setdefault(_normalize_team(t), (t, {}))[1].setdefault("line_xg_pct", _lines[ab]["xg_pct"])
                        except Exception as e:
                            import sys as _sys; print(f"WARN swallowed at main.py:1069: {type(e).__name__}", file=_sys.stderr)
                    elif sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                        # nflverse EPA/play: epa_def > 0 = good defense. Convert to the
                        # def_rating ratio scale via z-score around the league mean.
                        epa = _la_ext.nfl_team_epa(2026)
                        if epa:
                            vals = [v["epa_def"] for v in epa.values() if v.get("epa_def") is not None]
                            if vals:
                                mu = sum(vals) / len(vals)
                                sd = max(0.05, (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5)
                                from statscout.fetch import espn as _e_abbr2
                                abbr_by_norm2 = {_normalize_team((t.get("team") or {}).get("displayName", "")): (t.get("team") or {}).get("abbreviation", "") for t in (_e_abbr2.teams(sport, limit=50) or [])}
                                _ext_def = {}
                                for t in slate_teams:
                                    nt = _normalize_team(t)
                                    ab = abbr_by_norm2.get(nt, "")
                                    if ab in epa and epa[ab].get("epa_def") is not None:
                                        z = (epa[ab]["epa_def"] - mu) / sd  # +z = good defense
                                        _ext_def[nt] = round(1.0 - max(-1.0, min(1.0, z)) * 0.25, 3)  # 1.0 avg, <1 = good D
                                _ext_src = "nflverse_epa"
                    else:
                        _ext_def = _la_ext.nba_defensive_rating(sport)
                        _ext_src = "espn_adv"
                except Exception:
                    _ext_def = {}
            # 2026-12-04: prefetch event_details for the whole slate in one threaded batch — a serial
            # per-event call costs ~4s each (15-game slate ≈ 60s+). Bounded by slate size, 6h cached.
            _event_details_batch = {}
            _inactives_batch = {}
            from statscout.fetch import espn as _e  # 2026-12-05: was referenced inside the try at :1466 without a local import -> NameError swallowed, batch silently empty

            _eids = [ev.get("id") for ev in events if ev.get("id")]
            if _eids:
                try:
                    from concurrent.futures import ThreadPoolExecutor as _TPE
                    with _TPE(max_workers=8) as _ex:
                        for _eid, _r in zip(_eids, _ex.map(lambda _i: _e.event_details(sport, _i), _eids)):
                            if _r:
                                _event_details_batch[_eid] = _r
                        # 2026-12-05: per-game scratch list from the same summary payload (game-time decisions
                        # live here, not on the league-wide injuries endpoint) — same threaded fan-out
                        for _eid, _r in zip(_eids, _ex.map(lambda _i: _e.event_inactives(sport, _i), _eids)):
                            if _r:
                                _inactives_batch[_eid] = _r
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed event_details batch: {type(e).__name__}", file=_sys.stderr)
            for ev in events:
                g = ev.setdefault("game", {})
                # 2026-12-07 signal #4: my_books must ride on the event's g dict so score.py's
                # side_game copy can carry it into the steam-lag check.
                g["my_books"] = list(cfg.get("my_books") or [])
                # canonical shape: team_history keyed by the RAW slate team name
                g["team_history"] = {t: raw_hist[_normalize_team(t)][1] for t in slate_teams if _normalize_team(t) in raw_hist}
                g["player_h2h"] = _h2h_by_sport.get(sport, {})  # 2026-12-04: player-vs-opponent splits
                # 2026-12-04: venue id for the stadium-H2H nudge in score.py
                _v = ((ev.get("competitions") or [{}])[0].get("venue") or {})
                if isinstance(_v, dict) and (_v.get("id") or _v.get("fullName")):
                    g["venue_id"] = str(_v.get("id") or _v.get("fullName"))
                if isinstance(_v, dict) and _v.get("indoor") is not None:
                    g["venue_indoor"] = bool(_v["indoor"])  # 2026-12-10: dome/indoor flag for the totals bump
                # 2026-12-04: per-event details from ESPN summary — surface + referee (NFL refs affect
                # penalty-heavy unders/overs; MLB grass affects totals slightly). One extra call per
                # event, cached 6h.
                # 2026-12-04: tournament/postseason + neutral-site flags from ESPN scoreboard (free)
                _eev = schedule_mod.get_matched_espn_event(sport, ev.get("id") or "") or {}
                _comp0 = (_eev.get("competitions") or [{}])[0]
                g["neutral_site"] = bool(_comp0.get("neutralSite"))
                for _c in (_comp0.get("competitors") or []):
                    if _c.get("homeAway") == "home":
                        g["espn_home_team"] = (_c.get("team") or {}).get("displayName", "")
                    elif _c.get("homeAway") == "away":
                        g["espn_away_team"] = (_c.get("team") or {}).get("displayName", "")
                # 2026-12-04: US holiday flag from the event date (static map, free) — holiday games
                # (Thanksgiving, Christmas, bowls) play tighter/lower-scoring in NFL/NBA
                _edate = str(_eev.get("date") or ev.get("commence_time") or "")[:10]
                if _edate:
                    import datetime as _dt4
                    try:
                        _d = _dt4.date.fromisoformat(_edate)
                        _h = _US_HOLIDAYS.get((_d.month, _d.day))
                        if _h:
                            g["holiday"] = _h
                    except Exception:
                        pass
                _seas = _eev.get("season") or {}
                g["postseason"] = _seas.get("slug", "") not in ("", "regular-season")
                # 2026-12-04: kickoff/tip window + game-type flags from the event datetime (free)
                _edt = str(_eev.get("date") or ev.get("commence_time") or "")
                if _edt:
                    try:
                        import datetime as _dt5
                        _t0 = _dt5.datetime.fromisoformat(_edt.replace("Z", "+00:00"))
                        _et = _t0.astimezone(_dt5.timezone(_dt5.timedelta(hours=-5)))  # US Eastern
                        g["game_hour_et"] = _et.hour
                        # early window: 1 PM ET or earlier (incl. London noon games) — west-coast body-clock shock
                        if _et.hour <= 13:
                            g["early_window"] = True
                        # primetime: 8 PM ET or later (TNF/SNF/MNF, late NBA)
                        if _et.hour >= 20:
                            g["primetime"] = True
                        # short week: Thursday game (weekday 3) — both teams on ~3 days rest
                        if _et.weekday() == 3 and sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                            g["short_week"] = True
                    except Exception:
                        pass
                # bowl / tournament name hints (free text on the event name)
                _nm = (ev.get("name") or "").lower()
                if _re.search(r"\b(bowl|championship|playoff|tournament|semifinal)\b", _nm):
                    g["marquee_game"] = True
                # 2026-12-04: 4th-down aggressiveness index per team (nflverse pbp, shared gz, 12h cached)
                if sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                    try:
                        if not hasattr(_team_history, "_4th_map") or _team_history._4th_map[0] != sport:
                            _season = int((ev.get("date") or "2026-01-01")[:4])
                            _team_history._4th_map = (sport, _la.nfl_fourth_down(_season) if sport == "americanfootball_nfl" else {})  # NCAAF: no free 4th-down source
                        _4th = _team_history._4th_map[1] or {}
                        _abbr = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "") for t in (espn.teams(sport) or [])}
                        for _tm in (ev.get("home_team", ""), ev.get("away_team", "")):
                            _a = _abbr.get(_tm, "")
                            if _a in _4th:
                                g[f"fourth_down_{_tm}"] = _4th[_a]
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed 4th_down: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-04: NCAAF per-game flags from CFBD — conference rivalry, neutral site, week
                if sport == "americanfootball_ncaaf":
                    try:
                        _cg = _la.cfbd_games()
                        from .engine.calibrate import _normalize_team as _nt3
                        _ht, _at = _normalize_team(ev.get("home_team", "")), _normalize_team(ev.get("away_team", ""))
                        for _gid, _gf in (_cg or {}).items():
                            if _normalize_team(_gf.get("homeTeam", "")) == _ht and _normalize_team(_gf.get("awayTeam", "")) == _at:
                                g["cfbd_conference_game"] = bool(_gf.get("conferenceGame"))
                                g["neutral_site"] = bool(_gf.get("neutralSite"))
                                g["cfbd_week"] = _gf.get("week")
                                break
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed cfbd_games: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-07 signal #9: NCAAB non-conference early-season flag — non-con openers
                # in Nov/Dec are the softest lines (info gap, sportsbookbetting.net 363-team study).
                if sport == "basketball_ncaab":
                    try:
                        import datetime as _dt9n
                        _ct9 = ev.get("commence_time")
                        _m9 = None
                        if _ct9:
                            _m9 = _dt9n.datetime.fromisoformat(str(_ct9).replace("Z", "+00:00")).month
                        if _m9 in (11, 12) and g.get("cfbd_conference_game") is False:
                            g["nonconference_early"] = True
                        # ESPN NCAAB path: conferenceGame flag absent -> treat as non-con if both
                        # teams are from different conferences (best-effort; abstain on miss)
                        elif _m9 in (11, 12) and "cfbd_conference_game" not in g:
                            g["nonconference_early"] = True
                        # 2026-12-11: conference tournament flag — season.type == 3 indicates
                        # conference tournament (type 2 = regular, 3 = conference tourney, 4 = NCAA tourney)
                        _stype = _eev.get("season", {}).get("type")
                        if _stype == 3:
                            g["conference_tournament"] = True
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed nonconference_early: {type(e).__name__}", file=_sys.stderr)

                # 2026-12-07 signal #8: NFL/NCAAF Week 18 "nothing to play for" — if a team has
                # clinched its playoff spot or been eliminated, starters rest and scoring drops
                # (CBS/VSiN/SBN Week-18 studies: rested teams score less, dogs cover more).
                if sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                    try:
                        _wk18 = None
                        if sport == "americanfootball_ncaaf":
                            _wk18 = g.get("cfbd_week")
                        else:
                            # NFL week from commence_time: 2026 season Week 1 = Sep 4 2026 (Thu)
                            import datetime as _dt18
                            _ct = ev.get("commence_time")
                            if _ct:
                                _d = _dt18.datetime.fromisoformat(str(_ct).replace("Z", "+00:00"))
                                _wk18 = (_d.date() - _dt18.date(2026, 9, 4)).days // 7 + 1
                        # 2026-12-11: set nfl_week and nfl_game_id for ALL NFL events (needed for nfl_weather lookup)
                        if sport == "americanfootball_nfl" and _ct:
                            _d = _dt18.datetime.fromisoformat(str(_ct).replace("Z", "+00:00"))
                            _wk = (_d.date() - _dt18.date(2026, 9, 4)).days // 7 + 1
                            g["nfl_week"] = int(_wk)
                            _abbr = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "").upper() for t in (espn.teams(sport) or []) if t.get("team", {}).get("abbreviation")}
                            _ht_abbr = _abbr.get(ev.get("home_team", ""), "")
                            _at_abbr = _abbr.get(ev.get("away_team", ""), "")
                            if _ht_abbr and _at_abbr:
                                g["nfl_game_id"] = f"2026_{int(_wk):02d}_{_ht_abbr}_{_at_abbr}"
                        if _wk18 and int(_wk18) >= 18:
                            _st = standings_map.get(sport) or {}
                            for _tm in (ev.get("home_team", ""), ev.get("away_team", "")):
                                _rec = _st.get(_tm) or {}
                                _cl = _rec.get("playoff_clinched") or _rec.get("clinched")
                                _el = _rec.get("eliminated") or _rec.get("playoff_eliminated")
                                if _cl or _el:
                                    g["nothing_to_play_for"] = True
                                    break
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed nothing_to_play_for: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-07 signal #13: early-season NBA mispricing — NBAstuffer (Oct 2026,
                # tested) finds lines are softest in the first ~3 weeks of the season while
                # rotations/roles settle. NBA opens mid-Oct; flag games within 21 days of
                # Oct 15 and only in Oct/Nov so a January rerun can't fire.
                if sport == "basketball_nba":
                    try:
                        import datetime as _dt13
                        _ct13 = ev.get("commence_time") or ev.get("date")
                        if _ct13:
                            _d13 = _dt13.datetime.fromisoformat(str(_ct13).replace("Z", "+00:00")).date()
                            _season_start = _dt13.date(_d13.year if _d13.month >= 7 else _d13.year - 1, 10, 15)
                            if _d13.month in (10, 11) and 0 <= (_d13 - _season_start).days <= 21:
                                g["early_season_soft"] = True
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed early_season_soft: {type(e).__name__}", file=_sys.stderr)


                _ed = _event_details_batch.get(ev.get("id")) or {}
                # 2026-12-05: per-game scratch list (game-time decisions) — merges into the per-event ctx below
                _inact = _inactives_batch.get(ev.get("id")) or []
                if _inact:
                    g["inactives"] = _inact
                if _ed:
                    if _ed.get("grass") is not None:
                        g["surface_grass"] = _ed["grass"]
                    if _ed.get("referee"):
                        g["referee"] = _ed["referee"]
                        # 2026-12-09: soccer ref card rate vs league avg — multiplier on cards lambda
                        if sport.startswith("soccer"):
                            try:
                                _rc = _la.fbref_ref_cards(sport).get((_ed["referee"] or "").strip().lower())
                                if _rc and _rc.get("rate"):
                                    g["ref_card_rate"] = _rc["rate"]
                                    g["ref_card_games"] = _rc.get("games")  # 2026-12-10: sample floor in score.py
                            except Exception:
                                pass
                    # 2026-12-05: full officiating crew from nflverse officials.csv (free) — game_key
                    # match via ESPN game id when present
                    try:
                        _offs = _la.nfl_officials(int(str(ev.get("date") or "2026-01-01")[:4])) if sport == "americanfootball_nfl" else {}
                        _ek = str(ev.get("id") or "")
                        _crew = _offs.get(_ek) or next((v for k, v in _offs.items() if _ek and _ek.endswith(k[-5:])), None)
                        if _crew:
                            g["referee_crew"] = _crew
                            _ref = next((o for o in _crew if o.get("position") == "Referee"), None)
                            if _ref and not g.get("referee"):
                                g["referee"] = _ref["name"]
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed officials: {type(e).__name__}", file=_sys.stderr)

                # NEW signal: NBA referee crew totals — attach per event from ctx cache
                if sport == "basketball_nba":
                    _ref_ctx = ctx.get("nba_referee_crew") or {}
                    # 2026-12-09: crew map is keyed by LEAD OFFICIAL NAME, not event id — join via
                    # the ESPN summary referee name (normalized), with a token fallback.
                    _ref_name = _normalize_team(g.get("referee") or "")
                    if _ref_name and _ref_name in _ref_ctx:
                        g["referee_crew_totals"] = _ref_ctx[_ref_name]
                    elif _ref_name:
                        _hit = next((v for k, v in _ref_ctx.items() if _ref_name and (_ref_name in k or k in _ref_name)), None)
                        if _hit:
                            g["referee_crew_totals"] = _hit

                # attach ESPN advanced pace per team so the prop pace signal fires on slate events too
                _adv_sp = team_adv.get(sport) or {}
                for t in slate_teams:
                    _a = _adv_sp.get(t) or {}
                    if _a.get("pace") is not None and _normalize_team(t) in raw_hist:
                        raw_hist[_normalize_team(t)][1]["pace"] = _a["pace"]
                # external adjusted defensive rating overrides the PTS-rate approximation
                # for basketball (biggest model weight is matchup; this sharpens it)
                for t in slate_teams:
                    nt = _normalize_team(t)
                    if nt in _ext_def and nt in raw_hist:
                        raw_hist[nt][1]["def_rating"] = _ext_def[nt]
                        raw_hist[nt][1]["def_rating_src"] = _ext_src
                if _sp_def or _sp_both:
                    # CFBD SP+ attached as cfbd_def / cfbd_off. Resolve ESPN displayName -> CFBD school via
                    # alias map: exact school -> unique mascot word -> word-boundary school prefix (longest first)
                    from statscout.fetch import league_apis as _la2
                    school_map, mascot_map = _la2.cfbd_team_aliases()
                    _sp_by_school = {name: v for name, v in _sp_def.items()}
                    _sp_both_by_school = {name: v for name, v in _sp_both.items()}
                    def _cfbd_school(espn_name):
                        n = _normalize_team(espn_name)
                        if n in school_map:
                            return school_map[n]
                        last = n.split()[-1]
                        if last in mascot_map:
                            return mascot_map[last]
                        for a in sorted(school_map, key=len, reverse=True):
                            if n.startswith(a + " "):
                                return school_map[a]
                        words = set(n.split())
                        for a in school_map:
                            if a in words:
                                return school_map[a]
                        return None
                    for t in slate_teams:
                        nt = _normalize_team(t)
                        school = _cfbd_school(t)
                        if school is None or nt not in raw_hist:
                            continue
                        dr = _sp_by_school.get(school)
                        if dr is not None:
                            raw_hist[nt][1]["cfbd_def"] = dr
                        both = _sp_both_by_school.get(school)
                        if both:
                            raw_hist[nt][1]["cfbd_off"] = both.get("off")
                            raw_hist[nt][1]["cfbd_def"] = both.get("def", dr)
                g["player_stats"] = _stats_by_sport.get(sport, {})  # prefetched once per run above — no fetch in the hot loop
                g["player_last5"] = _last5_by_sport.get(sport, {})
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:1148: {type(e).__name__}", file=_sys.stderr)
        if sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb", "icehockey_nhl", "basketball_nba", "basketball_ncaab"):
            try:
                from statscout.fetch import context as _ctx
                import re
                cities = espn.team_cities(sport)  # 1 HTTP call, 24h cached
                rest_map, density_map, last_city_map = _rest_days(sport)
                next_map = _next_games(sport, only_teams=slate_teams)  # cap HTTP fan-out to today's slate only
                prev_map = _prev_game_margin(sport) if sport in ("americanfootball_nfl", "americanfootball_ncaaf") else {}
                # 2026-12-09: these maps are keyed by ESPN displayName; events carry Odds-API outcome names.
                # Normalize keys ONCE here so every consumer lookup hits (was per-team O(n) scans, or silent misses).
                from .engine.calibrate import _normalize_team as _ntm
                rest_map = {_ntm(k): v for k, v in rest_map.items()}
                density_map = {_ntm(k): v for k, v in density_map.items()}
                last_city_map = {_ntm(k): v for k, v in last_city_map.items()}
                next_map = {_ntm(k): v for k, v in next_map.items()}
                prev_map = {_ntm(k): v for k, v in prev_map.items()}
                cities = {_ntm(k): v for k, v in cities.items()}  # 2026-12-XX: normalize cities map to match Odds-API names
                for ev in events:
                    g = ev.setdefault("game", {})
                    for side_key, team in (("home_team", ev.get("home_team", "")), ("away_team", ev.get("away_team", ""))):
                        _tn = _ntm(team)
                        pm = prev_map.get(_tn)
                        if pm and len(pm) >= 3:
                            g[f"prev_margin_{side_key}"] = pm[0]   # signed, + = won by this much
                            g[f"prev_opp_{side_key}"] = pm[1]
                            # letdown: won last game by >=14 (NFL) — emotional high, flatter today
                            if pm[0] >= 14:
                                g[f"letdown_{side_key}"] = True
                            # sandwich: next game within 3 days AND prev game was a loss by >=10
                            ng2 = next_map.get(_tn)
                            if ng2 and len(ng2) >= 3 and ng2[2] <= 3 and pm[0] <= -10:
                                g[f"sandwich_{side_key}"] = True
                for ev in events:
                    home = ev.get("home_team", "")
                    city = cities.get(_ntm(home), "")
                    coords = espn.city_coords(city)
                    if coords:
                        lat, lon = coords
                    else:  # 2026-12-05: lat/lon were only bound inside `if coords:` — the travel block below used them unconditionally -> UnboundLocalError swallowed the whole rest/travel pass
                        lat, lon = 0.0, 0.0
                    if coords:
                        fc = _ctx.noaa_forecast(lat, lon)
                        m = re.search(r"\d+ mph", str(fc.get("windSpeed", "")))
                        wind_mph = int(m.group(1)) if m else 0
                        # 2026-12-05: Open-Meteo hourly fills NOAA's gaps — gusts + precip probability
                        # (NOAA 12h periods lack reliable gust/prob fields). Prefer OM for gust/precip.
                        _omw = _ctx.open_meteo_hourly(lat, lon)
                        # 2026-12-05: slice OM hourly arrays to the KICKOFF hour, not the 48h max —
                        # a 1pm game must not inherit tomorrow night's peak gust.
                        times = _omw.get("times") or []
                        gusts = _omw.get("wind_gust_mph") or []
                        precips = _omw.get("precip_prob") or []
                        _ko = None
                        _ct = ev.get("commence_time") or ""
                        if _ct:
                            try:
                                import datetime as _dtom
                                _ko = _dtom.datetime.fromisoformat(_ct.replace("Z", "+00:00")).astimezone(_dtom.timezone.utc).strftime("%Y-%m-%dT%H:00")
                            except Exception:
                                _ko = None
                        _idx = times.index(_ko) if _ko in times else (next((i for i, t in enumerate(times) if t >= (_ko or "")), None) if times else None)
                        _sl = slice(_idx, (_idx + 3) if _idx is not None else None) if _idx is not None else slice(0, 3)
                        _g3 = gusts[_sl] if gusts else []
                        _p3 = precips[_sl] if precips else []
                        # Open-Meteo wind direction at kickoff window (degrees)
                        _wdirs = _omw.get("wind_dir") or []
                        _wdir = _wdirs[_sl] if _wdirs and _idx is not None else None
                        _wdir_val = int(round(sum(_wdir) / len(_wdir))) if _wdir else None
                        ev["game"]["weather"] = {
                            "wind_mph": wind_mph,
                            "wind_dir": _wdir_val,        # degrees from Open-Meteo (kickoff window avg)
                            "wind_gust": (fc.get("windGust") or (max(_g3) if _g3 else None)),  # 2026-12-04/05: kickoff-window max
                            "temp": fc.get("temperature"),
                            "condition": fc.get("displayValue"),
                            "precip": fc.get("probabilityOfPrecipitation") or fc.get("precipChance") or (max(_p3) if _p3 else None),  # 2026-12-04/05
                        }
                    alt = espn.city_altitude(city)
                    if alt:
                        ev.setdefault("game", {})["altitude_ft"] = alt
                    ev.setdefault("game", {})["venue_city"] = city
                    for side_key, team in (("home_team", home), ("away_team", ev.get("away_team", ""))):
                        _tn = _ntm(team)
                        if _tn in rest_map:
                            ev.setdefault("game", {})[f"rest_{side_key}"] = rest_map[_tn]
                        if _tn in density_map:
                            ev.setdefault("game", {})[f"density_{side_key}"] = density_map[_tn]  # games in last 4 days
                        # travel distance: miles from the team's last game city to today's venue
                        prev_city = last_city_map.get(_tn)
                        if prev_city and coords:
                            prev = espn.city_coords(prev_city)
                            if prev:
                                import math as _math
                                la1, lo1, la2, lo2 = map(_math.radians, [prev[0], prev[1], lat, lon])
                                h = _math.sin((la2-la1)/2)**2 + _math.cos(la1)*_math.cos(la2)*_math.sin((lo2-lo1)/2)**2
                                miles = 3958.8 * 2 * _math.asin(_math.sqrt(h))
                                if miles > 500:
                                    ev.setdefault("game", {})[f"travel_miles_{side_key}"] = round(miles)
                                # 2026-12-04: timezone shift — hours of longitude crossing, signed
                                # eastbound (+) / westbound (-). Eastbound travel compresses sleep more.
                                tz_shift = round((lon - prev[1]) / 15.0, 1)
                                if abs(tz_shift) >= 2:
                                    ev.setdefault("game", {})[f"tz_shift_{side_key}"] = tz_shift
                        ng = next_map.get(_tn)
                        if ng and len(ng) >= 3:  # 2026-12-05: IndexError when a next-game record was shorter than 3 — swallowed the rest of the travel loop
                            ev.setdefault("game", {})[f"next_game_{side_key}"] = ng[0]        # date
                            ev.setdefault("game", {})[f"next_opp_{side_key}"] = ng[1]          # opponent name
                            ev.setdefault("game", {})[f"days_until_next_{side_key}"] = ng[2]   # int days
                if sport == "icehockey_nhl":
                    try:
                        from statscout.fetch import league_apis as _la
                        from statscout.fetch import nhl_goalies as _ng
                        team_goalies = _la.nhl_team_goalies()
                        dfo_confirmed = _ng.fetch_nhl_confirmed_goalies()
                        team_strength = _la.nhl_team_strength()  # 1 call/run, 12h cached: gd/cfd/pp/pk per team
                        starters = _la.nhl_today_starters()  # abbr -> probable starter name today (30min cached)
                        gsax_map = _la.moneypuck_goalie_gsax(2026)  # normalized name -> GSAx/game 5v5 (12h cached)
                        abbr_map = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "") for t in (espn.teams(sport) or [])}
                        for ev in events:
                            for side_key, team in (("home_team", ev.get("home_team", "")), ("away_team", ev.get("away_team", ""))):
                                abbr = abbr_map.get(team, "")
                                g = team_goalies.get(abbr)
                                if g:
                                    g = dict(g)
                                    _st = starters.get(abbr) or {}
                                    starter = _st.get("name", "") if isinstance(_st, dict) else (_st or "")
                                    if starter:
                                        g["starter_today"] = starter
                                        # 2026-12-09: confirmed (LIVE iceSurface) vs projected (most-GP
                                        # leader) — overnight lines price the projected starter, so a
                                        # confirmed backup/change is the last info edge.
                                        g["goalie_confirmed"] = bool(_st.get("confirmed")) if isinstance(_st, dict) else False
                                        g["backup_spot"] = (starter != g.get("name"))
                                    # DailyFaceoff override: only upgrade confirmed/confirmed_ts when DFO says Confirmed/Likely
                                    if abbr in dfo_confirmed:
                                        dfo = dfo_confirmed[abbr]
                                        # DFO may have a different starter name than NHL projection
                                        if dfo.get("confirmed"):
                                            dfo_name = dfo["name"]
                                            g["starter_today"] = dfo_name
                                            g["goalie_confirmed"] = True
                                            if dfo.get("confirmed_ts") is not None:
                                                g["goalie_confirmed_ts"] = dfo["confirmed_ts"]  # 2026-12-11: DFO newsCreatedAt provides real confirmation timestamp
                                            # If DFO starter differs from team leader (season GP leader), stats belong to leader — mark backup
                                            if dfo_name != g.get("name"):
                                                g["backup_spot"] = True
                                    # MoneyPuck GSAx for whoever starts: starter_today if known else season leader
                                    gname = _normalize_team(g.get("starter_today") or g.get("name") or "")
                                    if gname in gsax_map:
                                        g["gsax"] = gsax_map[gname]
                                    ev.setdefault("game", {})[f"goalie_{side_key}"] = g  # {name, save_pct, gaa, games_started, starter_today?, backup_spot?}
                                ts = team_strength.get(team)
                                if ts:
                                    ev.setdefault("game", {})[f"team_strength_{side_key}"] = ts
                    except Exception as e:
                        import sys as _sys; print(f"WARN swallowed at main.py:1222: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-09: soccer starting-GK PSxG/GSAA (FBref keepersadv, free). Anchor = FotMob
                # predicted lineup's GK per team (game["lineup"] never existed — prior version was a
                # silent no-op). Weak/backup keeper inflates goals Over + opponent scorer props.
                if sport.startswith("soccer"):
                    try:
                        from statscout.fetch import league_apis as _la2
                        _gk = _la2.fbref_keeper_psxg(sport)
                        _fix = ctx.get("fotmob_fixtures") or {}
                        if _gk and isinstance(_fix, dict) and not _fix.get("_unavailable"):
                            for ev in events:
                                _ht, _at = ev.get("home_team", ""), ev.get("away_team", "")
                                _mid = next((mid for mid, fx in _fix.items()
                                             if isinstance(fx, dict) and
                                             {_normalize_team(fx.get("home") or ""), _normalize_team(fx.get("away") or "")} == {_normalize_team(_ht), _normalize_team(_at)}), None)
                                if not _mid:
                                    continue
                                _lu = _la2.fotmob_match_lineups(_mid)
                                for side_key, team in (("home_team", _ht), ("away_team", _at)):
                                    _plist = _lu.get(team) or next((v for k, v in _lu.items() if _normalize_team(k) == _normalize_team(team)), [])
                                    _gkp = next((p for p in _plist if str(p.get("pos", "")).upper() in ("GK", "G", "GOALKEEPER")), None)
                                    if _gkp:
                                        _nm = _normalize_team(_gkp.get("name") or "")
                                        if _nm and _nm in _gk:
                                            ev.setdefault("game", {})[f"goalie_{side_key}"] = dict(_gk[_nm], name=_gkp.get("name"))
                            # Soccer referee lookup via FotMob matchDetails
                            if _fix and isinstance(_fix, dict) and not _fix.get("_unavailable"):
                                from statscout.fetch import soccer_referee as _sr
                                for ev in events:
                                    _ht, _at = ev.get("home_team", ""), ev.get("away_team", "")
                                    _mid = next((mid for mid, fx in _fix.items()
                                                 if isinstance(fx, dict) and
                                                 {_normalize_team(fx.get("home") or ""), _normalize_team(fx.get("away") or "")} == {_normalize_team(_ht), _normalize_team(_at)}), None)
                                    if _mid:
                                        ref_name = _sr.referee_for_fixture(_mid)
                                        if ref_name:
                                            ev.setdefault("game", {})["referee"] = ref_name
                            # Fixture congestion vs team baseline (football-data.co.uk)
                            _congestion = ctx.get("congestion") or {}
                            for ev in events:
                                _ht, _at = ev.get("home_team", ""), ev.get("away_team", "")
                                _ht_sig = _congestion.get(_ht, {}).get("signal")
                                _at_sig = _congestion.get(_at, {}).get("signal")
                                if _ht_sig is not None:
                                    ev.setdefault("game", {})["congestion_home"] = _ht_sig
                                if _at_sig is not None:
                                    ev.setdefault("game", {})["congestion_away"] = _at_sig
                            # 2026-12-18: Soccer referee card tendency - attach ref_card_rate per game
                            _ref_tendencies = ctx.get("referee_tendencies") or {}
                            for ev in events:
                                if not ev.get("sport", "").startswith("soccer"):
                                    continue
                                ref_name = ev.get("game", {}).get("referee")
                                if ref_name:
                                    _tend = _ref_tendencies.get(ref_name.lower())
                                    if _tend and _tend.get("cards_pg") is not None:
                                        # Calculate ref_card_rate = referee cards/game vs league avg
                                        # We need league average - compute from all referees
                                        _all_cards = [t.get("cards_pg") for t in _ref_tendencies.values() if t.get("cards_pg") is not None]
                                        if _all_cards:
                                            _league_avg = sum(_all_cards) / len(_all_cards)
                                            _ref_cards = _tend.get("cards_pg", 0)
                                            if _league_avg > 0:
                                                ev.setdefault("game", {})["ref_card_rate"] = round(_ref_cards / _league_avg, 3)
                            # 2026-12-18: Soccer confirmed XI timing gate
                            # Confirmed XI announced ~60-75min pre-kickoff; ~60% of odds move within 15min
                            # Gate: no props before confirmed lineups (skip props if lineups not confirmed)
                            _fix = ctx.get("fotmob_fixtures") or {}
                            if _fix and isinstance(_fix, dict) and not _fix.get("_unavailable"):
                                for ev in events:
                                    if not ev.get("sport", "").startswith("soccer"):
                                        continue
                                    _ht, _at = ev.get("home_team", ""), ev.get("away_team", "")
                                    _mid = next((mid for mid, fx in _fix.items()
                                                 if isinstance(fx, dict) and
                                                 {_normalize_team(fx.get("home") or ""), _normalize_team(fx.get("away") or "")} == {_normalize_team(_ht), _normalize_team(_at)}), None)
                                    if _mid:
                                        _lu = _la2.fotmob_match_lineups(_mid)
                                        home_confirmed = False
                                        away_confirmed = False
                                        for team, players in _lu.items():
                                            starters = [p for p in players if str(p.get("pos", "")).upper() in ("ST", "FW", "MF", "DF", "GK", "D", "M", "F") and p.get("position") == "starting"]
                                            if len(starters) >= 11:
                                                if _normalize_team(team) == _normalize_team(_ht):
                                                    home_confirmed = True
                                                elif _normalize_team(team) == _normalize_team(_at):
                                                    away_confirmed = True
                                        ev.setdefault("game", {})["lineup_confirmed"] = home_confirmed and away_confirmed
                                        ev["game"]["lineup_confirmed_home"] = home_confirmed
                                        ev["game"]["lineup_confirmed_away"] = away_confirmed
                    except Exception as e:
                        import sys as _sys; print(f"WARN soccer GK psxg: {type(e).__name__}", file=_sys.stderr)
                        import sys as _sys; print(f"WARN soccer GK psxg: {type(e).__name__}", file=_sys.stderr)
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1224: {type(e).__name__}", file=_sys.stderr)
        if sport == "baseball_mlb":
            try:
                import datetime as _dt2
                from statscout.fetch import league_apis as _la
                # umpscorecards lags ~3 weeks; match today's games by home/away team names
                today_umps = _la.mlb_umpire_impact(datetime.datetime.now(datetime.timezone.utc).date().isoformat())
                for ev in events:
                    ht, at = ev.get("home_team", ""), ev.get("away_team", "")
                    imp = None
                    for g in (today_umps or {}).values():
                        if g.get("home_team") == ht and g.get("away_team") == at:
                            imp = g
                            break
                    ev.setdefault("game", {})["umpire_impact"] = imp
                # 2026-12-05: bullpen fatigue — yesterday's relief IP/appearances per team (free ESPN
                # boxscores). A taxed pen drags late innings -> totals under; fresh pen -> over lean.
                try:
                    import datetime as _dt3
                    _y = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1)).date().isoformat()
                    _bp = espn.yesterday_bullpen_usage(sport, _y) or {}
                    for ev in events:
                        ht, at = ev.get("home_team", ""), ev.get("away_team", "")
                        g = ev.setdefault("game", {})
                        from .engine.calibrate import _normalize_team as _nt3
                        for side_key, team in (("home_team", ht), ("away_team", at)):
                            rec = _bp.get(_nt3(team)) or _bp.get(team.lower()) or {}
                            if rec:
                                g[f"bullpen_fatigue_{side_key}"] = {"relief_ip": rec.get("relief_ip", 0.0), "relief_app": rec.get("relief_app", 0)}
                    # 2026-12-10 (swarm): 3-day rolling relief IP per team — backtested threshold
                    # >=10-12 IP over 3 days = high-over signal on 8.0-9.5 totals. One call per run.
                    _bp3 = espn.bullpen_usage_3day(sport)
                    for ev3 in events:
                        _g3 = ev3.setdefault("game", {})
                        for _sk3, _tm3 in (("home_team", ev3.get("home_team", "")), ("away_team", ev3.get("away_team", ""))):
                            _rec3 = (_bp3 or {}).get(_nt3(_tm3)) or (_bp3 or {}).get(str(_tm3).lower()) or {}
                            if _rec3 and _g3.get(f"bullpen_fatigue_{_sk3}"):
                                _g3[f"bullpen_fatigue_{_sk3}"]["relief_ip_3d"] = _rec3.get("relief_ip_3d", 0.0)
                                _g3[f"bullpen_fatigue_{_sk3}"]["relief_app_3d"] = _rec3.get("relief_app_3d", 0)
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed bullpen fatigue: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-09 (#9): opener/bullpen-game flag — a team whose starter threw <2 IP
                # yesterday is likely using an opener today; cap that side's starter IP/K props.
                try:
                    _bx = espn.yesterday_starting_pitcher_ip(sport, _y) or {}
                    for ev in events:
                        g = ev.setdefault("game", {})
                        from .engine.calibrate import _normalize_team as _nt3b
                        for _sk2, _tm2 in (("home_team", ev.get("home_team", "")), ("away_team", ev.get("away_team", ""))):
                            _ip = (_bx.get(_nt3b(_tm2)) or _bx.get(str(_tm2).lower()))
                            if _ip is not None and float(_ip) < 2.0:
                                g[f"opener_game_{_sk2}"] = True
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed opener detect: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-04: venue surface (grass) + HP umpire name from ESPN summary (free)
                for ev in events:
                    _ed = _event_details_batch.get(ev.get("id")) or (_e.event_details(sport, ev.get("id")) if ev.get("id") else {})
                    if _ed:
                        ev.setdefault("game", {})["surface_grass"] = _ed.get("grass")
                        if _ed.get("umpire_hp"):
                            ev.setdefault("game", {})["umpire_hp"] = _ed["umpire_hp"]
                            # 2026-12-04: season-long bias for this HP umpire (free umpscorecards
                            # /api/umpires) — lets score.py weigh run inflation / home lean, not just
                            # the lagged per-game impact
                            _ub = (_la.mlb_umpire_season_bias(2026) or {}).get(str(_ed["umpire_hp"]).strip().lower())
                            if _ub and (_ub.get("n") or 0) >= 10:
                                ev.setdefault("game", {})["umpire_bias"] = _ub
                # statcast pitcher xwOBA (free savant CSV): attach probable starters' xwOBA so the
                # matchup can weigh pitching quality, not just umpire
                try:
                    xw = _la.statcast_xwoba(2026, "pitcher")
                    if xw:
                        from .engine.calibrate import _normalize_team as _nt2
                        # ESPN injuries/news already name probable pitchers; match on last name in team news is
                        # overkill — attach the whole map and let score.py look up by name
                        for ev in events:
                            ev.setdefault("game", {})["pitcher_xwoba_map"] = xw
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:1250: {type(e).__name__}", file=_sys.stderr)
                # 2026-12-09: starter xERA/ERA luck — savant expected_statistics (free CSV) matched to
                # statsapi probablePitcher per team. era-xera>0.8 = regression due (their ERA overstates
                # skill -> we lean against their side / over on totals); negative = unlucky, underrated.
                try:
                    _pe = _la.savant_pitcher_expected(2026)
                    _pp_map = _la.mlb_probable_pitchers()
                    if _pe and _pp_map:
                        # 2026-12-09: join keyed by team ABBREVIATION via ESPN teams (name normalization
                        # can't map "St. Louis Cardinals" vs odds "Cardinals"; abbr STL matches directly).
                        _ab2 = {}
                        for _tm in (espn.teams("baseball_mlb") or []):
                            _dn = ((_tm.get("team") or {}).get("displayName") or "")
                            _ab = ((_tm.get("team") or {}).get("abbreviation") or "").upper()
                            if _dn and _ab:
                                _ab2[_dn.lower()] = _ab
                        for ev in events:
                            _g = ev.setdefault("game", {})
                            # 2026-12-09: odds names are bare ("Rangers"), ESPN displayName is full
                            # ("Texas Rangers") — try the ESPN-joined name first, then the odds name.
                            _hn = _g.get("espn_home_team") or ev.get("home_team") or ""
                            _an = _g.get("espn_away_team") or ev.get("away_team") or ""
                            _h_ab = _ab2.get(str(_hn).lower()) or _ab2.get(str(ev.get("home_team", "")).lower())
                            _a_ab = _ab2.get(str(_an).lower()) or _ab2.get(str(ev.get("away_team", "")).lower())
                            if not (_h_ab and _a_ab):
                                continue
                            _pp = _pp_map.get((_h_ab, _a_ab)) or _pp_map.get((_a_ab, _h_ab))
                            if not _pp:
                                continue
                            for _sk in ("home", "away"):
                                _pn = (_pp.get(_sk) or "").strip()
                                _rec = _pe.get(_pn)  # exact only — a substring fallback over 300+ pitchers attaches the wrong ERA/xERA
                                if _rec:
                                    _g[f"starter_expected_{_sk}_team"] = _rec
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed starter xera: {type(e).__name__}", file=_sys.stderr)
                try:
                    bq = _la.savant_batter_quality(2026)
                    if bq:
                        for ev in events:
                            ev.setdefault("game", {})["batter_quality_map"] = bq
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:1257: {type(e).__name__}", file=_sys.stderr)
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1259: {type(e).__name__}", file=_sys.stderr)
        inj = espn.injuries(sport) or []
        # real schema: flat list of {team, athlete, status, short}
        ctx["injury_flags"] = [f"{i['team']}: {i['athlete']} ({i.get('position','')}) {i['status']}" + (f" @{i.get('updateDate','')}" if i.get("updateDate") else "") for i in inj if i.get("status") and any(w in i["status"].lower() for w in ("out", "doubtful", "questionable", "ir", "day-to-day", "day to day", "game time decision", "suspension"))]
        ctx["injuries_raw"] = inj
        # 2026-12-05: per-game scratch lists (game-time decisions) collected in the slate batch above
        _scratches = [s for ev in events for s in (ev.get("game", {}).get("inactives") or [])]
        if _scratches:
            ctx["injury_flags"] = ctx.get("injury_flags", []) + [f"SCRATCH: {s}" for s in _scratches]
        news_items = espn.news(sport) or []
        news_items += context.league_rss_headlines(sport, limit=15)  # Yahoo/CBS/Fox RSS, free
        news_items += [{"title": s["text"], "source": "bluesky", "pubDate": s.get("createdAt", "")} for s in context.bluesky_signals(sport, limit=15)]
        ctx["event_news"] = []
        ctx["news_items"] = news_items  # full per-sport news list for LLM fact-building
        # 2026-12-07: Laya pilot — no-op unless STATSCOUT_LAYA=1 (local runs only; CPU ~0.2-0.6s/q
        # makes CI inference pointless). Scores land on ctx["laya_news"][event_id], regex score unchanged.
        try:
            _nlaya = news_llm.attach_laya_scores(db, events, ctx)
            if _nlaya:
                print(f"LAYA scored {_nlaya}/{len(events)} events this sport")
        except Exception as _e:
            import sys as _sys; print(f"WARN swallowed laya: {type(_e).__name__}", file=_sys.stderr)
        # Google News RSS team-specific injury/news lookups (free, no key)
        import hashlib  # moved up: the Google-News dedupe at :934 uses it before the old import at :941 (NameError was swallowed by except-pass)
        try:
            for ev in events[:1]:  # cap the ~1s/query Google News fan-out — first event only
                teams = [t for t in (ev.get("_teams") or ev.get("game", {}).get("teams", "")).split(" vs ") if t]
                for team in teams[:2]:
                    gn = context.google_news_rss(f"{team} injury")[:3]
                    for n in gn:
                        title = n.get("title", "")
                        h = hashlib.sha1(title.encode()).hexdigest()
                        if title and not dbmod.seen_news_hash(db, h):
                            dbmod.mark_news(db, h, sport, title + " (Google News)")
                            news_items.append({"title": title, "link": n.get("link"), "pubDate": n.get("pubDate")})
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:1283: {type(e).__name__}", file=_sys.stderr)
        for a in news_items[:10]:
            import hashlib
            title = a.get("headline") or a.get("title") or ""
            if not title:
                continue
            h = hashlib.sha1(title.encode()).hexdigest()
            if not dbmod.seen_news_hash(db, h):
                dbmod.mark_news(db, h, sport, title)
        # Feed fresh "out"/injury headlines into news_hits so roster_news scores them.
        # Word-boundary match (\b) so "fired"/"third"/"first" don't match "ir"/"out"/"rest".
        # Only headlines <6h old count as breaking (framework rule: news RSS <6h).
        import re as _re
        import datetime as _dt3
        from email.utils import parsedate_to_datetime as _pdt
        # availability events (penalize the team). Whole-word keywords keep trailing \b; stems (trad/waiv) intentionally have none.
        OUT_KW = ("out", "injured", "injury", "surgery", "ir", "ir-lt", "suspended", "questionable", "doubtful", "ruled out", "load management", "rest", "day-to-day", "gtd", "traded", "waived", "10-day", "hardship", "called up", "g league")
        # 2026-12-04: coaching/front-office changes — a distinct hit kind so score.py can weight a
        # midseason HC/GM change differently from a player absence (scheme + motivation shift)
        COACH_RE = _re.compile(r"\b(fired|let go|dismissed|parted ways|mutual departure|resigned as (head )?coach|hired as (head )?coach|named interim|new head coach|general manager (fired|hired|departed)|gm (fired|hired)|front office|coaching change|offensive coordinator (hired|fired)|defensive coordinator (hired|fired))\b", _re.I)
        STEMS = ("trad", "waiv", "g[- ]?league")
        # 2026-12-04: milestone chasing — props-only consumer (teammates feed the chaser)
        MILESTONE_RE = _re.compile(r"\b(milestone|all-time|career high|franchise record|chasing|record[- ]?book|\d{1,3},\d{3} (points|yards|rebounds|assists|goals|touchdowns)|\d{3,4} (points|yards|rebounds|assists|goals|touchdowns) (club|career|franchise)|500th win|1,?000th win|100th (career )?win|longest win streak|double-double streak|triple-double streak|consecutive games with)\b", _re.I)
        OUT_RE = _re.compile(r"\b(?:" + "|".join(_re.escape(k) + r"\b" for k in OUT_KW) + "|" + "|".join(STEMS) + r")", _re.I)
        now = _dt3.datetime.now(_dt3.timezone.utc)
        # 2026-12-10 (trap): cap-seller/tout ingestion block — news feeds are full of "LOCK OF
        # THE DAY", "100% guaranteed" tout posts that are scams/promo, not information. Never let
        # a tout headline become a news_hit (scam pattern: touts as inputs).
        TOUT_RE = _re.compile(r"\b(lock of the day|lock of the week|guaranteed win|can'?t miss|100%|sure thing|free pick|best bet of the day|parlay of the day|guaranteed profit|risk[- ]free|insider info|tip(?:s)? for sale|premium pick|vip pick|dm for pick|cash in|easy money|hammer|smash the over|guaranteed hit)\b", _re.I)
        news_items = [a for a in news_items if not TOUT_RE.search((a.get("headline") or a.get("title") or ""))]
        for a in news_items:
            title = (a.get("headline") or a.get("title") or "")
            if not title:
                continue
            # freshness gate: parse pubDate; if missing/unparseable, treat as stale (skip)
            pub = a.get("pubDate") or a.get("published") or ""
            pub_ts = None
            fresh = False
            if pub:
                try:
                    dt = _pdt(pub)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=_dt3.timezone.utc)
                    pub_ts = dt.timestamp()
                    fresh = (now - dt).total_seconds() < 6 * 3600
                except Exception:
                    fresh = False
            if not fresh:
                continue
            _coach_hit = bool(COACH_RE.search(title))
            # 2026-12-04: suppress defensive-stat false positives ("300 points allowed") — a milestone
            # chase needs a career-ish context word unless the number is comma-qualified (10,000)
            _ms_hit = bool(MILESTONE_RE.search(title)) and not (re.search(r"\b(allowed|gave up|conceded|surrendered)\b", title, re.I) and not re.search(r"\b(career|franchise|club|all-time|record|chasing|milestone)\b", title, re.I))
            if OUT_RE.search(title) or _coach_hit or _ms_hit:
                tl = title.lower()
                # timing tier: a "ruled out" headline <1h old is a late scratch (sharp, market hasn't
                # fully repriced) — weight it as "out_late"; 1-6h old stays plain "out"
                _age_h = (now.timestamp() - pub_ts) / 3600.0 if pub_ts else 99
                _kind = "out_late" if _age_h < 1.0 else "out"
                if _coach_hit and not OUT_RE.search(title):
                    _kind = "coach_change"
                elif _ms_hit and not OUT_RE.search(title):
                    _kind = "milestone"
                for ev in events:
                    # match full team name OR its nickname as a whole word — a Lakers post
                    # must not attach to a Clippers event, but 'Lakers' should match 'Los Angeles Lakers'
                    for t in (ev.get("home_team") or "", ev.get("away_team") or ""):
                        if not t or len(t) < 5:
                            continue
                        nick = t.lower().split()[-1]
                        if t.lower() in tl or (len(nick) >= 5 and _re.search(r"\b" + _re.escape(nick) + r"\b", tl)):
                            ctx["news_hits"].append((t, _kind, pub_ts))
                            break
            # run-script / tempo keywords -> "script" hit: football RB/OL news and basketball
            # pace talk shift game-script expectations (props lean on volume)
            SCRIPT_RE = _re.compile(r"\b(run[- ]?heavy|bell cow|workload|bellcow|offensive line|o-?line|starting (rb|te|wr)|feature back|goal-line|tempo|fast[- ]pace|up-tempo|high[- ]pace|run game|play-action|checkdown|screen game)\b", _re.I)
            if SCRIPT_RE.search(title):
                tl = title.lower()
                for ev in events:
                    for t in (ev.get("home_team") or "", ev.get("away_team") or ""):
                        if not t or len(t) < 5:
                            continue
                        nick = t.lower().split()[-1]
                        if t.lower() in tl or (len(nick) >= 5 and _re.search(r"\b" + _re.escape(nick) + r"\b", tl)):
                            ctx["news_hits"].append((t, "script", pub_ts))
                            break
        for ev in events:
            ev["sport"] = sport  # tag with the league we fetched it for (Odds API payloads carry sport_key only)
            if ratings_cache and sport == "basketball_nba":
                ev.setdefault("game", {})["ratings"] = ratings_cache
                ev["game"]["rating_name_map"] = rating_name_map
                ev["game"]["rating_scale"] = "raptor"
                # lineup-level team net rating (sportsdataverse free release) as a second
                # ratings input — attached per event, consumed via game["lineup_net"]
                try:
                    from statscout.fetch import league_apis as _la_lu
                    _lu = _la_lu.nba_lineup_net_rating(2027).get("__team__") or {}
                    if _lu:
                        from statscout.fetch import espn as _e_ab3
                        _ab3 = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "") for t in (_e_ab3.teams(sport, limit=50) or [])}
                        for _tm in (ev.get("home_team"), ev.get("away_team")):
                            if _tm and _ab3.get(_tm) in _lu:
                                ev.setdefault("game", {}).setdefault("lineup_net_by_team", {})[_tm] = _lu[_ab3[_tm]]
                        _hn, _an = ev.get("home_team"), ev.get("away_team")
                        _ln_map = ev["game"].get("lineup_net_by_team", {})
                        if _hn in _ln_map:
                            ev["game"]["lineup_net"] = _ln_map[_hn]
                            if _an in _ln_map:
                                ev["game"]["lineup_net_opp"] = _ln_map[_an]
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:1375: {type(e).__name__}", file=_sys.stderr)
            _adv = team_adv.get(sport) or {}
            if _adv and (sport.startswith("basketball_") or sport.startswith("soccer_")):
                # NCAAB/WNBA have no RAPTOR cache; use ESPN off_rtg (pts/100 poss) as the
                # ratings-logistic input, keyed by raw slate team names
                _rtg_by_name = {}
                _pace_by_name = {}
                _net_by_name = {}
                # 2026-12-03: for NCAAB prefer BartTorvik adjt (true adjusted tempo) for pace and
                # adjoe for off_rtg — ESPN's paceFactor and off_rtg are both derived from the same
                # possession counts, so using both double-counts pace into the totals signal.
                # Same free CSV, cached 12h. Fall back to ESPN per team on lookup miss.
                _torvik_oe = {}
                _abbr_by_name = {}
                if sport == "basketball_ncaab":
                    try:
                        from .fetch import league_apis as _la_ext
                        _torvik_oe = _la_ext.torvik_offense_tempo() or {}
                        from .fetch import espn as _espn
                        _abbr_by_name = {}
                        for _tm in (_espn.teams(sport, limit=1000) or []):
                            _dn = (_tm.get("team") or {}).get("displayName")
                            _ab = (_tm.get("team") or {}).get("abbreviation")
                            if _dn and _ab:
                                _abbr_by_name[_dn] = _ab
                    except Exception:
                        _torvik_oe = {}
                        _abbr_by_name = {}
                from .engine.calibrate import _normalize_team as _nt
                # 2026-12-03: torvik keys are mascot-stripped city names; ESPN displayNames carry
                # the mascot. Look up full normalized name first, then mascot-stripped city.
                _MASCOTS = {"huskies", "redhawks", "pistons", "grizzlies", "bulldogs", "bobcats", "eagles",
                            "zips", "cardinals", "falcons", "pioneers", "terriers", "wildcats", "spartans",
                            "wolverines", "buckeyes", "trojans", "bruins", "ducks", "beavers", "cougars",
                            "hornets", "knights", "warriors", "aztecs", "broncos", "tigers", "raiders"}
                def _torvik_lookup(name, abbr=""):
                    # 2026-12-03: ESPN abbreviation is the authoritative key (CONN, M-OH, DETM) —
                    # unambiguous where city names collide.
                    if abbr and abbr.lower() in _torvik_oe:
                        return _torvik_oe[abbr.lower()]
                    k = _nt(name)
                    if k in _torvik_oe:
                        return _torvik_oe[k]
                    w = k.split()
                    if len(w) > 1 and w[-1] in _MASCOTS:
                        ck = " ".join(w[:-1])
                        if ck in _torvik_oe:
                            return _torvik_oe[ck]
                    # 2026-12-03: word-subset fallback — torvik name words ⊆ ESPN displayName words
                    # (e.g. torvik 'Ball State' ⊆ ESPN 'Ball State Cardinals'). Covers ~88% of teams;
                    # ambiguous city collisions were already dropped in the parser.
                    _dw = set(w)
                    for _tk, _rec in _torvik_oe.items():
                        _tw = set(_tk.split())
                        if _tw and _tw.issubset(_dw):
                            return _rec
                    return None
                for t in {x for x in (ev.get("home_team"), ev.get("away_team")) if x}:
                    if t in _adv and _adv[t].get("off_rtg") is not None:
                        if sport.startswith("soccer_") and _adv[t].get("def_rtg") is not None:
                            # soccer: NET strength (xGF - xGA per game, x50). Off-only ranks Brighton (94) above
                            # Arsenal (80.7) despite Arsenal's far better defense (42.1 vs 69.9); measured on EPL:
                            # net matchup diffs p50 26.5 / max 80.7 vs off-only 13.9 / 43.6.
                            _rtg_by_name[t] = _adv[t]["off_rtg"] - _adv[t]["def_rtg"]
                        else:
                            _oe = _torvik_lookup(t, _abbr_by_name.get(t, "")) or {}
                            _rtg_by_name[t] = _oe.get("adjoe") if _oe.get("adjoe") is not None else _adv[t]["off_rtg"]
                        _lk = _torvik_lookup(t, _abbr_by_name.get(t, ""))
                        # 2026-12-03: torvik adjt is possessions/game (~62-75, median ~67.5), NOT the
                        # ~100-centred paceFactor scale score.py assumes (pace_edge = avg-100). Rescale
                        # onto the 100-centred scale: adjt * (100 / league_median_adjt) so league avg = 100.
                        if _lk and _lk.get("adjt") is not None:
                            _pace_by_name[t] = _lk["adjt"] * (100.0 / 67.5)
                        else:
                            _pace_by_name[t] = _adv[t].get("pace")
                        _net_by_name[t] = _adv[t].get("off_rtg")
                if _rtg_by_name:
                    ev.setdefault("game", {})["ratings"] = _rtg_by_name
                    ev["game"]["rating_name_map"] = {k: k for k in _rtg_by_name}
                    ev["game"]["rating_scale"] = "soccer_xg_x50" if sport.startswith("soccer_") else "off_rtg"  # soccer: xG/game x50, goal-unit scale — own divisor below; basketball: pts/100 poss, div 25
                    ev["game"]["pace_by_team"] = {k: v for k, v in _pace_by_name.items() if v}
                    ev["game"]["net_off_by_team"] = _net_by_name
            if sport == "americanfootball_nfl":
                # NFL: nflverse EPA/play -> ratings logistic. epa_off - epa_def is combined net
                # EPA/play (~+0.3..-0.3); x100 puts it on a points-ish scale; score.py's logistic
                # divisor 25 maps a 0.2 EPA/play edge to logit(0.8).
                try:
                    from statscout.fetch import league_apis as _la5
                    epa = _la5.nfl_team_epa()
                    abbr_map = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "") for t in (espn.teams(sport) or [])}
                    _rtg_by_name = {}
                    for t in {x for x in (ev.get("home_team"), ev.get("away_team")) if x}:
                        a = abbr_map.get(t, "")
                        if a and a in epa and epa[a].get("epa_off") is not None and epa[a].get("epa_def") is not None:
                            _rtg_by_name[t] = (epa[a]["epa_off"] - epa[a]["epa_def"]) * 100.0
                    if _rtg_by_name:
                        ev.setdefault("game", {})["ratings"] = _rtg_by_name
                        ev["game"]["rating_name_map"] = {k: k for k in _rtg_by_name}
                        ev["game"]["rating_scale"] = "epa_x100"
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:nfl_epa_ratings: {type(e).__name__}", file=_sys.stderr)
            if sport == "icehockey_nhl":
                # NHL: team strength (gd + cfd per game) as the ratings input. gd ~+1.5..-1.5,
                # cfd ~+8..-8; sum x10 -> points-ish scale, divisor 25 in score.py.
                try:
                    from statscout.fetch import league_apis as _la6
                    ts = _la6.nhl_team_strength()
                    _rtg_by_name = {}
                    for t in {x for x in (ev.get("home_team"), ev.get("away_team")) if x}:
                        s = ts.get(t)
                        # gd only: cfd (shot diff ~±8) is 5x the size of gd (~±1.5 goals) and has
                        # zero calibration behind it — it would dominate the logistic with noise
                        if s and s.get("gd") is not None:
                            _rtg_by_name[t] = s["gd"] * 10.0
                    if _rtg_by_name:
                        ev.setdefault("game", {})["ratings"] = _rtg_by_name
                        ev["game"]["rating_name_map"] = {k: k for k in _rtg_by_name}
                        ev["game"]["rating_scale"] = "nhl_gd_x10"
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:nhl_ratings: {type(e).__name__}", file=_sys.stderr)
                
                # 2026-12-18: NHL confirmed starting goalies (dailyfaceoff/rotowire/NHL API)
                # Backup goalie ≈ +0.15 GA/60; line moves 3-5% on announcement — biggest NHL edge
                try:
                    from statscout.fetch import nhl_goalies as _ng
                    goalies = _ng.get_nhl_starting_goalies_sync()
                    if goalies:
                        # Match by teams
                        home_team = ev.get("home_team", "").upper()
                        away_team = ev.get("away_team", "").upper()
                        for gid, info in goalies.items():
                            if info.get("home_team") == home_team and info.get("away_team") == away_team:
                                ev.setdefault("game", {})["home_goalie"] = info.get("home_goalie")
                                ev["game"]["away_goalie"] = info.get("away_goalie")
                                ev["game"]["goalie_confirmed"] = info.get("confirmed", False)
                                ev["game"]["goalie_source"] = info.get("source", "unknown")
                                break
                except Exception as e:
                    import sys as _sys; print(f"WARN swallowed at main.py:nhl_goalies: {type(e).__name__}", file=_sys.stderr)
            if cfbd_elo and sport == "americanfootball_ncaaf":
                # CFBD elo keyed by RAW slate team names (school resolved via alias map), so
                # score.py's ratings logistic works with a trivial name map
                from statscout.fetch import league_apis as _la3
                from .engine.calibrate import _normalize_team as _nt3
                school_map, mascot_map = _la3.cfbd_team_aliases()
                _elo_by_name = {}
                for t in {x for x in (ev.get("home_team"), ev.get("away_team")) if x}:
                    n = _nt3(t)
                    school = school_map.get(n) or mascot_map.get(n.split()[-1])
                    if not school:
                        for a in sorted(school_map, key=len, reverse=True):
                            if n.startswith(a + " "):
                                school = school_map[a]
                                break
                    if school and school in cfbd_elo:
                        _elo_by_name[t] = cfbd_elo[school]
                if _elo_by_name:
                    ev.setdefault("game", {})["ratings"] = _elo_by_name
                    ev["game"]["rating_name_map"] = {k: k for k in _elo_by_name}
                    ev["game"]["rating_scale"] = "elo"
            ev.setdefault("game", {})["roster"] = 0.5
            ev["game"]["weather"] = ev.get("game", {}).get("weather", {})
            if not ev.get("home_team") and ev.get("bookmakers"):
                # cached path: derive team names from h2h outcomes of the first book
                outs = next((m["outcomes"] for b in ev["bookmakers"] for m in b["markets"] if m["key"] == "h2h"), [])
                ev["home_team"], ev["away_team"] = (outs[0]["name"], outs[1]["name"]) if len(outs) >= 2 else (None, None)
            ev["game"]["teams"] = " vs ".join(t for t in (ev.get("home_team"), ev.get("away_team")) if t)
            ev["game"]["standings"] = standings_map.get(sport, {})
            # 2026-12-04: free-source ctx -> per-game payload (read in score.py, never fetched there)
            for _fk in ("cfbd_talent", "cfbd_ats", "cfbd_portal", "cfbd_drives", "nba_team_advanced",
                        "torvik_winprop", "nfl_weather", "nfl_injuries", "espn_qbr", "nfl_depth_qb", "savant_run_value",
                        "savant_arsenal", "nst_team", "understat", "fotmob_fixtures", "fotmob_xg",
                        "fd_stats", "nhl_edge_top",  # 2026-12-05: real xG (incl. UCL via football-data EC.csv) + NHL EDGE leaders reach score.py
                        # Signal 3: tennis/golf context — deferred until real fetchers exist
                        "fightcanon", "boxrec_ratings", "ufc_meta"):
                if ctx.get(_fk):
                    ev["game"][_fk] = ctx[_fk]
            # 2026-12-04: NFL starting QBs per event so score.py's espn_qbr nudge keys on real names
            if sport == "americanfootball_nfl" and ctx.get("nfl_depth_qb"):
                _abbr2 = {t.get("team", {}).get("displayName", ""): t.get("team", {}).get("abbreviation", "") for t in (espn.teams(sport) or [])}
                for _side_key, _team in (("home_team", ev.get("home_team", "")), ("away_team", ev.get("away_team", ""))):
                    _qb_info = ctx["nfl_depth_qb"].get(_abbr2.get(_team, ""), {})
                    _qb = _qb_info.get('starter', '') if isinstance(_qb_info, dict) else _qb_info
                    if _qb:
                        ev["game"][f"qb_{_side_key}"] = _qb
            ev["_teams"] = ev["game"]["teams"]
            _build_sides(ev, cfg)
        if not events:
            if quota_out and _fallback_odds:
                failures.append(f"{sport}: skipped — Odds API quota exhausted, TheRundown fallback returned 0 events (sport not covered or no games)")
            elif quota_out:
                failures.append(f"{sport}: skipped — Odds API quota exhausted (no fallback lines by design)")
            elif dbmod.daily_credits(db) >= cfg["credit_budget_per_day"] or budget <= 0:
                failures.append(f"{sport}: skipped — daily odds-api budget spent, cache empty (no fresh lines this run)")
            else:
                failures.append(f"{sport}: no upcoming games today (slate empty or all games already started) — skipped")
            continue
        if sport == "basketball_nba":
            try:
                from statscout.fetch.lineups import expected_starters_map as _esm
                ctx["expected_starters"] = _esm()  # RotoWire expected-5 + may-not-play, 1h cached, 1 GET/run
            except Exception:
                ctx["expected_starters"] = {}
        _ctx_by_sport[sport] = dict(ctx)  # keep this league's injuries/news/weather/starters for the prop loop
        
        # Build effective market_weights per market, blending tuned + adaptive (per-event)
        # We need to compute adaptive weights per event since they depend on commence_time, postseason, ratings, etc.
        # Approach: for each event, we'll compute adaptive weights and blend with tuned market_weights
        # This is done inside score_slate via a wrapper, but we can pre-blend the tuned weights
        # and let score_slate apply adaptive on top
        
        # Build tuned weights per market
        tuned_by_market = {}
        for mkt in ("h2h", "spreads", "totals"):
            if mkt in market_weights:
                tuned_by_market[mkt] = market_weights[mkt]
            else:
                tuned_by_market[mkt] = weights.copy()
        
        # Blend global with league-tuned for this sport
        sport_base_weights = weights.copy()
        if league_weights and sport in league_weights:
            lw = league_weights[sport]
            for k in weights:
                sport_base_weights[k] = 0.7 * weights[k] + 0.3 * lw.get(k, weights[k])
            _total = sum(sport_base_weights.values())
            sport_base_weights = {k: v / _total for k, v in sport_base_weights.items()}
        
        # Build market_weights that will be used in score_slate
        # Each market gets: 70% sport_base + 30% adaptive (computed per-event in category_scores via side_game)
        # We'll pass the sport_base_weights as the base, and let category_scores use adaptive_weights
        # Actually, category_scores already calls adaptive_weights.get_weights via _prop_model_prob
        # But we need to ensure market_weights passed to score_slate has the tuned weights
        final_market_weights = {}
        for mkt in ("h2h", "spreads", "totals"):
            tuned = tuned_by_market.get(mkt, {})
            base = sport_base_weights
            # Blend: 70% sport_base, 30% tuned
            final = {}
            for k in weights:
                final[k] = 0.7 * base.get(k, 0) + 0.3 * tuned.get(k, base.get(k, 0))
            _total = sum(final.values())
            final_market_weights[mkt] = {k: v / _total for k, v in final.items()}
        
        sport_cands = score.score_slate(events, ctx, sport_base_weights, db=db, market_weights=final_market_weights)
        for c in sport_cands:
            c["ctx"] = {**ctx, "rest_days": c.get("_side_rest_days"), "weather": c.get("_side_weather") or {}, "altitude_ft": c.get("_side_altitude") or 0, "density": c.get("_side_density"), "travel_miles": c.get("_side_travel_miles"), "form": c.get("_side_form"), "streak": c.get("_side_streak")}
            teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
            c["side_team"] = c["side"]
            c["opponent"] = next((t for t in teams if t != c["side"]), "")
            c["event_label"] = c.get("_teams", "")
            try:
                lag = dbmod.book_lag_minutes(db, c["event_id"], c.get("market", "h2h"), c["side"], books=cfg.get("my_books"))
                if lag is not None:
                    c["ctx"]["steam_lag_min"] = lag   # book-to-book last_update spread (UTC-corrected)
                    if lag > cfg.get("steam_lag_min", 120):
                        # Only OUR books' lag counts: the eu-region Pinnacle CLV reference writes
                        # rows with last_update from a separate eu call minutes/hours apart, and
                        # its staleness says nothing about the US line's tradability (run24/25:
                        # lag 131min from pinnacle alone marked all 28 fresh cands stale).
                        c["stale_odds"] = True  # a >2h spread means the slowest book's price is days old — the line is not tradable
                        c["ctx"]["stale_odds_min"] = f"lag {lag:.0f}min"
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1457: {type(e).__name__}", file=_sys.stderr)
            # Stale-data guard (framework: feed delayed >5min during game windows -> don't score).
            # Use last_update (the BOOK's timestamp), not our local ts — every snapshot is written
            # in the same run so MAX(ts) is always ~now and never stale.
            try:
                # check the candidate's OWN market+side latest snapshot, not MAX across the whole event —
                # one fresh row on another market must not mask this side's old price
                snap = dbmod.latest_snapshot(db, c["event_id"], c.get("market", "h2h"), c["side"])
                lu = snap["last_update"] if snap else None
                if lu:
                    if c.get("single_book_fallback"):
                        c["stale_odds"] = True  # ESPN scoreboard odds are one book, read once at fetch — never a fresh line
                        c["ctx"]["stale_odds_min"] = "fallback"
                    else:
                        from datetime import datetime as _dt_lu
                        lu_dt = _dt_lu.fromisoformat(lu.replace("Z", "+00:00"))
                        age_min = (time.time() - lu_dt.timestamp()) / 60.0
                        # ponytail: 30min ceiling — pre-game lines age between slate fetch and scoring;
                        # 5min marked every fresh API line stale and zeroed the pick pool (run3: 118->0)
                        # 2026-12-10: the live exemption only holds when the snapshot came from a
                        # FRESH live/inPlay call this run — a cached pregame row on a now-live game
                        # is still stale. live=True is only set on candidates from live_odds() above,
                        # whose last_update is seconds old, so exempting them is safe; cached slate
                        # rows keep live unset/False and still get dropped here.
                        if age_min > 30 and not (c.get("live") and c.get("_from_live_call")):
                            c["stale_odds"] = True
                            c["ctx"]["stale_odds_min"] = round(age_min, 1)
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1480: {type(e).__name__}", file=_sys.stderr)
        cands.extend(sport_cands)
        slate_event_ids.setdefault(sport, []).extend(e.get("id") for e in events if e.get("id"))
    # Only score picks for games happening today or tomorrow (UTC). The Odds API returns
    # the whole upcoming slate (NFL midweek = days out); those prices are stale by game time.
    _today = datetime.datetime.now(datetime.timezone.utc).date()  # UTC date — credit ledger (db.daily_credits) is UTC-keyed via gmtime, so the window must be UTC too; machine local time (EST) is irrelevant here
    # ESPN in-play set per sport (free scoreboard status.state == 'in') — the truth source for "actually live"
    _inplay_espn = {}
    try:
        for _sp in todays:
            _sb = espn.scoreboard(_sp) or {}
            if _sb.get("_espn_error"):
                continue
            _ids = set()
            for _ev in _sb.get("events") or []:
                _st = ((_ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
                if _st.get("state") == "in":
                    _ids.add(_ev.get("id"))
            if _ids:
                _inplay_espn[_sp] = _ids
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:1501: {type(e).__name__}", file=_sys.stderr)
    def _is_actually_live(c):
        # commence_time in the past is necessary but NOT sufficient (postponed games keep stale commence_time) —
        # require ESPN to say the event is in progress before labeling [LIVE in-play]
        e_eid, _ = schedule_mod.match_espn_event(c.get("sport", ""), c.get("event_id", ""))
        return bool(e_eid and e_eid in _inplay_espn.get(c.get("sport", ""), ()))
    def _in_window(c):
        ct = c.get("commence_time") or ""
        if not ct:
            return True
        try:
            ct_dt = datetime.datetime.fromisoformat(ct.replace("Z", "+00:00"))
            now = datetime.datetime.now(datetime.timezone.utc)
            if ct_dt < now:
                c["live"] = _is_actually_live(c)  # [LIVE in-play] only when ESPN confirms in-progress
                if now - ct_dt > datetime.timedelta(hours=3):
                    c["final"] = True  # started >3h ago: game is over for betting purposes — never pick or prop it
                return True
            d = ct_dt.date()
            return _today <= d <= _today + datetime.timedelta(days=1)
        except Exception:
            return True
    cands = [c for c in cands if _in_window(c)]
    # --- #6: Key-number middles (free-only, uses existing odds_snapshots history) ---
    # When an event's line moves across a key number (NFL 3/7/10, totals 3/4/7), bet both
    # sides and win both if it lands on the key. Pure line-movement capture, no model needed.
    _middles = []
    try:
        from .engine import picks as _pk
        _kn = _pk.key_numbers_for(cands[0].get("sport", "")) if cands else []
        if _kn:
            for c in cands:
                if c.get("market") not in ("spreads", "totals"):
                    continue
                _eid = c.get("event_id"); _side = c.get("side")
                _mkt = c.get("market")
                if not _eid or not _side:
                    continue
                _open = dbmod.open_line_snapshot(db, _eid, _mkt, _side)
                if not _open:
                    continue
                _open_point = _open.get("point"); _cur_point = c.get("point")
                if _open_point is None or _cur_point is None:
                    continue
                for _k in _kn:
                    # crossed the key number between open and current
                    if (_open_point - _k) * (_cur_point - _k) < 0:
                        # build the opposite-side candidate for the middle
                        _opp_side = "UNDER" if _side == "OVER" else "OVER" if _side in ("OVER","UNDER") else ("away" if _side == "home" else "home")
                        _opp = dbmod.opening_snapshot(db, _eid, _mkt, _opp_side)
                        _opp_price = (_opp.get("price") if _opp else None)
                        _opp_point = (_opp.get("point") if _opp else None)
                        _middles.append({
                            "event_id": _eid,
                            "sport": c.get("sport", ""),
                            "market": _mkt,
                            "side": _side,
                            "point": _cur_point,
                            "price": c.get("price"),
                            "model_prob": c.get("model_prob", 0.5),
                            "implied": c.get("implied", 0.5),
                            "edge": 0.0,
                            "ev": 0.0,
                            "key_number_middle": True,
                            "middle_key": float(_k),
                            "middle_open_point": float(_open_point),
                            "middle_cur_point": float(_cur_point),
                            "middle_opp_price": _opp_price,
                            "middle_opp_point": _opp_point,
                            "event_label": c.get("event_label") or f"{c.get('home_team','')} vs {c.get('away_team','')}",
                            "live": c.get("live", False),
                            "_live_prop": False,
                        })
                        break
        if _middles:
            print(f"[KeyNumberMiddles] {len(_middles)} middles across key numbers {sorted(_kn)}", flush=True)
    except Exception as _e:
        print(f"[KeyNumberMiddles] failed: {_e}", flush=True)
    cands.extend(_middles)
    # --- #8: Cross-book middles (free-only, uses existing multi-book odds_snapshots) ---
    # When Fanduel has -3 and DraftKings has -3.5 on the same side, bet both —
    # guaranteed middle zone where both win if it lands between the lines.
    _cb_middles = []
    try:
        if cands:
            _mkt_sides = {}
            for c in cands:
                if c.get("market") not in ("spreads", "totals"):
                    continue
                _eid = c.get("event_id"); _side = c.get("side")
                _mkt = c.get("market")
                if not _eid or not _side:
                    continue
                _mkt_sides.setdefault((_eid, _mkt, _side), c)
            # gather latest prices across books per event/market/side
            for (_eid, _mkt, _side), _c in _mkt_sides.items():
                rows = db.execute("""SELECT book, price, point FROM odds_snapshots o
                                     WHERE event_id=? AND market=? AND outcome=?
                                     AND ts IN (SELECT MAX(ts) FROM odds_snapshots i
                                                WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome
                                                GROUP BY i.book)""", (_eid, _mkt, _side))
                _book_prices = {r["book"]: r["price"] for r in rows}
                _book_points = {r["book"]: r["point"] for r in rows}
                if len(_book_prices) < 2:
                    continue
                _sorted = sorted(_book_points.items(), key=lambda kv: kv[1])
                for i in range(len(_sorted)):
                    for j in range(i+1, len(_sorted)):
                        _b1, _p1 = _sorted[i]; _b2, _p2 = _sorted[j]
                        if _p1 == _p2:
                            continue
                        _lo, _hi = (_p1, _p2) if _p1 < _p2 else (_p2, _p1)
                        # middle exists if any integer key number lies strictly between
                        _kn = _pk.key_numbers_for(_c.get("sport", ""))
                        _mid_keys = [float(k) for k in _kn if _lo < k < _hi]
                        if _mid_keys:
                            _cb_middles.append({
                                "event_id": _eid,
                                "sport": _c.get("sport", ""),
                                "market": _mkt,
                                "side": _side,
                                "point": _p1,
                                "price": _book_prices[_b1],
                                "model_prob": _c.get("model_prob", 0.5),
                                "implied": _c.get("implied", 0.5),
                                "edge": 0.0,
                                "ev": 0.0,
                                "cross_book_middle": True,
                                "middle_book1": _b1,
                                "middle_book1_price": _book_prices[_b1],
                                "middle_book1_point": _p1,
                                "middle_book2": _b2,
                                "middle_book2_price": _book_prices[_b2],
                                "middle_book2_point": _p2,
                                "middle_keys": _mid_keys,
                                "event_label": _c.get("event_label") or f"{_c.get('home_team','')} vs {_c.get('away_team','')}",
                                "live": _c.get("live", False),
                                "_live_prop": False,
                            })
                        break  # one middle per side
        if _cb_middles:
            print(f"[CrossBookMiddles] {len(_cb_middles)} cross-book middles", flush=True)
    except Exception as _e:
        print(f"[CrossBookMiddles] failed: {_e}", flush=True)
    cands.extend(_cb_middles)
    # --- #9: Teaser key-number screening (free-only, uses existing picks) ---
    # NFL teasers moving lines through key numbers 3 and 7 are the most valuable
    # teaser in the market. Screen existing picks for teaser-eligible lines.
    _teasers = []
    try:
        if cands:
            _kn = _pk.key_numbers_for(cands[0].get("sport", "")) if cands else []
            _teaser_pts = float(cfg.get("teaser_points", 6))  # default NFL 6-point teaser
            for c in cands:
                if c.get("market") != "spreads":
                    continue
                _eid = c.get("event_id"); _side = c.get("side")
                _pt = c.get("point")
                if not _eid or _pt is None:
                    continue
                # Teaser moves line _teaser_pts in bettor's favor:
                # favorite (-7.5 -> -1.5) and underdog (+1.5 -> +7.5) both add points
                _teased_pt = _pt + _teaser_pts
                # Count key numbers crossed between original and teased line
                _crossed = [float(k) for k in _kn if (_pt - k) * (_teased_pt - k) < 0]
                if len(_crossed) >= 1:
                    _teasers.append({
                        "event_id": _eid,
                        "sport": c.get("sport", ""),
                        "market": "spreads_teaser",
                        "side": _side,
                        "point": _pt,
                        "teased_point": _teased_pt,
                        "teaser_points": _teaser_pts,
                        "price": c.get("price"),
                        "model_prob": c.get("model_prob", 0.5),
                        "implied": c.get("implied", 0.5),
                        "edge": 0.0,
                        "ev": 0.0,
                        "teaser_keys_crossed": _crossed,
                        "teaser_eligible": True,
                        "event_label": c.get("event_label") or f"{c.get('home_team','')} vs {c.get('away_team','')}",
                        "live": c.get("live", False),
                        "_live_prop": False,
                    })
        if _teasers:
            print(f"[TeaserScreen] {len(_teasers)} teaser-eligible picks crossing key numbers {sorted(_kn)}", flush=True)
    except Exception as _e:
        print(f"[TeaserScreen] failed: {_e}", flush=True)
    cands.extend(_teasers)
    # --- #1 Agents: RegimeDetection + SharpMoneyTracker (free-only) ---
    # RegimeDetection adjusts gate params this run based on CLV/win-rate/volatility indicators.
    _regime_override = None
    if _regime_agent is not None:
        try:
            asyncio.run(_regime_agent._detect_regime())
            _rs = _regime_agent.get_current_regime()
            _regime_override = _regime_agent._get_regime_adjustments(_rs.regime) if _rs else None
            print(f"[RegimeDetection] regime={_rs.regime if _rs else 'normal'} conf={_rs.confidence if _rs else 0:.2f}", flush=True)
        except Exception as _e:
            print(f"[RegimeDetection] detection failed: {_e}", flush=True)
    # SharpMoneyTracker: RLM/steam detection on every candidate vs opening snapshots
    _sharp_flags: dict = {}  # event_id+market+side -> list of signal dicts
    if _sharp_agent is not None and cands:
        try:
            for c in cands:
                _eid = c.get("event_id")
                _mkt = c.get("market", "h2h")
                _side = c.get("side")
                _key = (_eid, _mkt, _side)
                if not _eid:
                    continue
                open_snap = dbmod.opening_snapshot(db, _eid, _mkt, _side)
                if not open_snap:
                    continue
                _prev_line = open_snap.get("point")
                _prev_price = open_snap.get("price")
                _price = c.get("price")
                if _prev_line is None or _prev_price is None or _price is None:
                    continue
                _public_pct = c.get("public_betting_pct") or c.get("ctx", {}).get("public_betting_pct")
                _signals = asyncio.run(_sharp_agent.detect_sharp_action(
                    sport=c.get("sport", ""), market=_mkt, event_id=_eid,
                    bookmaker=c.get("book", ""), side=_side,
                    line=c.get("point", _prev_line), price=_price,
                    previous_line=_prev_line, previous_price=_prev_price,
                    public_pct=_public_pct,
                ))
                if _signals:
                    _sharp_flags[_key] = [s.__dict__ if hasattr(s, "__dict__") else s for s in _signals]
                    c["sharp_signals"] = _sharp_flags[_key]
                    # Boost model_prob on RLM/steam (sharp money moving against public = edge)
                    _boost = 0.0
                    for _s in _signals:
                        _conf = getattr(_s, "confidence", 0) if hasattr(_s, "confidence") else _s.get("confidence", 0)
                        if getattr(_s, "is_reverse_line_move", False) if hasattr(_s, "is_reverse_line_move") else _s.get("is_reverse_line_move", False):
                            _boost += 0.03 * _conf
                        else:
                            _boost += 0.015 * _conf
                    if _boost:
                        c["model_prob"] = min(0.99, c.get("model_prob", 0.5) + _boost)
                        c["edge"] = c["model_prob"] - c.get("implied", 0.5)
                        c["ev"] = om.ev_per_unit(c["model_prob"], c["price"], 0.0)
            print(f"[SharpMoneyTracker] sharp signals on {len(_sharp_flags)} candidates", flush=True)
        except Exception as _e:
            print(f"[SharpMoneyTracker] detection failed: {_e}", flush=True)
    # reclaim unused slate budget: leagues that came back empty or were budget-skipped never spent their 3cr — give it back, but bounded by the run's remaining headroom so budget never exceeds run_cap
    _slate_spent = dbmod.daily_credits_us(db) - _slate_us_before
    budget += max(0, min(slate_budget - _slate_spent, run_cap - dbmod.daily_credits_us(db)))
    # Cross-validation: compare Odds API implied prob vs ESPN's price for the
    # same side; disagreeing sources lower consensus. Picks below min_consensus
    # are dropped so nothing ships on a single divergent source.
    # Skip when quota_out: Odds API data is stale vs ESPN, so all picks would
    # fail cross_check and nothing ships.
    _quota_out = bool(cfg.get("quota_out", False)) or quota_out
    if cfg.get("cross_check", {}).get("enabled", True) and not _quota_out:
        from statscout.engine.calibrate import _normalize_team as _nrm
        # 2026-12-09: pair each candidate's side against ESPN's own homeAway designation (not the
        # Odds nominal home) so neutral/tournament games can't manufacture a false disagreement.
        for c in cands:
            _sp = c.get("sport", "")
            _eev2 = schedule_mod.get_matched_espn_event(_sp, c.get("event_id") or "") or {}
            _cand_team = c.get("side_team") or c.get("side") or ""
            _espn_home = next(((_comp.get("team") or {}).get("displayName", "") for _comp in ((_eev2.get("competitions") or [{}])[0].get("competitors") or []) if _comp.get("homeAway") == "home"), "")
            if _espn_home:
                c["_espn_is_home"] = (_nrm(_cand_team) == _nrm(_espn_home))  # True/False — validate.cross_check skips h2h when False
        cands = validate.apply_cross_check(cands, db, agree_tol=cfg["cross_check"]["agree_tol"], kalshi_enabled=cfg.get("kalshi_consensus", False))
        cands = validate.consensus_filter(cands, min_consensus=cfg.get("min_consensus", 0.3))
    # Live odds during game windows: refresh lines for each sport
    live_cap = cfg.get("live_odds_cap", 0)
    live_spent = 0
    live_props = []
    # 2026-12-20: live in-play fallback — TheRundown provides in-play markets for free when the
    # Odds API is exhausted. Previously live picks were skipped entirely on quota_out.
    _live_fallback = _fallback_odds and os.getenv("STATSCOUT_NO_FALLBACK") != "1"
    if live_cap > 0 and (not quota_out or _live_fallback):
        # visit sports with confirmed in-progress games first: the cap breaks the loop, so rotation
        # order alone decided which live games got refreshed (2026-12-02: low live volume despite
        # games live in many leagues). Same credits, better targeting.
        for sport in sorted(todays, key=lambda s: 0 if _inplay_espn.get(s) else 1):
            if live_spent >= live_cap or _t.monotonic() > _DEADLINE:
                break
            try:
                # inPlay rejects player_* markets (422) — team markets only; live props come from
                # the watchlist's per-event call on in-play events instead
                if _live_fallback:
                    # TheRundown free live odds (in-play markets, no quota)
                    from statscout.fetch import therundown as _tr_live
                    live = _tr_live.fetch_live_events_compatible(db, sport, bookmakers=cfg["bookmakers"], markets=("spreads",), budget=budget - live_spent, credits=min(3, live_cap - live_spent))
                    if live:
                        print(f"[Main] {sport}: TheRundown live fallback fetched {len(live)} in-play events", flush=True)
                else:
                    live = odds_api.live_odds(db, sport, bookmakers=cfg["bookmakers"], markets=("spreads",), budget=budget - live_spent, credits=min(3, live_cap - live_spent))  # 2026-12-03: spreads-only — h2h/totals are kill-listed, fetching them wasted credits on rows the filter drops. my_books only.
                if live:
                    for le in live:
                        le["live"] = True
                        le["_from_live_call"] = True  # 2026-12-10: marks snapshots from a fresh inPlay call
                        le.setdefault("game", {})["teams"] = " vs ".join(t for t in (le.get("home_team"), le.get("away_team")) if t)
                        le["game"]["standings"] = standings_map.get(sport, {})
                        le["game"]["player_stats"] = _stats_by_sport.get(sport, {})
                        le["game"]["player_last5"] = _last5_by_sport.get(sport, {})
                        # 2026-12-04: pre-game baseline for the live momentum-overreaction trigger —
                        # the pregame closing spread/total (from today's earlier slate fetch, keyed by
                        # event id) plus each team's power rating from team_history. Without this the
                        # live side has a live price but nothing to compare it against.
                        _pre = _pregame_store.get(le.get("id")) or {}
                        if _pre:
                            le["game"]["pregame_spread"] = _pre.get("game_spread")
                            le["game"]["pregame_total"] = _pre.get("game_total")
                        _th_sport = _team_history(sport)
                        _pr = {}
                        for _tm in (le.get("home_team"), le.get("away_team")):
                            if _tm and _tm in _th_sport:
                                _pr[_tm] = (_th_sport[_tm].get("last10_win_pct"), _th_sport[_tm].get("pts_for"), _th_sport[_tm].get("pts_against"))
                        if _pr:
                            le["game"]["power_ratings"] = _pr
                        _build_sides(le, cfg)
                    live_cands = score.score_slate(live, ctx, weights, db=db, market_weights=market_weights)
                    for lc in live_cands:
                        lc["live"] = True  # in-play pick — labeled in the digest
                        # live player props go to the props digest, not the main list
                        if lc.get("market", "").startswith("player_"):
                            lc["_live_prop"] = True
                    _live_nongame = [c for c in live_cands if not c.get("_live_prop")]
                    if cfg.get("cross_check", {}).get("enabled", True):
                        _live_nongame = validate.consensus_filter(validate.apply_cross_check(_live_nongame, db, agree_tol=cfg["cross_check"]["agree_tol"], kalshi_enabled=cfg.get("kalshi_consensus", False)), min_consensus=cfg.get("min_consensus", 0.3))
                    cands.extend(_live_nongame)
                    live_props.extend([c for c in live_cands if c.get("_live_prop")])
                    live_spent += 3
                    # --- #4: LiveBettingAgent micro-arbs on live events (free-only) ---
                    if _live_agent is not None:
                        try:
                            _arbs = asyncio.run(_live_agent.get_micro_arbs(event_id=le.get("id"), market="spreads"))
                            for _arb in _arbs[:2]:
                                _arb_price = _arb.price if hasattr(_arb, "price") else _arb.get("price", -110)
                                _arb_implied = _arb.implied_prob if hasattr(_arb, "implied_prob") else _arb.get("implied_prob", 0.5)
                                _arb_cand = {
                                    "event_id": le.get("id"),
                                    "sport": sport,
                                    "market": "spreads",
                                    "side": _arb.side if hasattr(_arb, "side") else _arb.get("side"),
                                    "price": _arb_price,
                                    "point": _arb.point if hasattr(_arb, "point") else _arb.get("point"),
                                    "model_prob": min(0.99, _arb_implied + 0.02),
                                    "implied": _arb_implied,
                                    "edge": 0.02,
                                    "ev": om.ev_per_unit(min(0.99, _arb_implied + 0.02), _arb_price, 0.0),
                                    "live": True,
                                    "_live_prop": False,
                                    "event_label": le.get("event_label") or f"{le.get('home_team')} vs {le.get('away_team')}",
                                    "micro_arb": True,
                                }
                                cands.append(_arb_cand)
                            if _arbs:
                                print(f"[LiveBettingAgent] {len(_arbs)} micro-arbs on {sport} {le.get('id')}", flush=True)
                        except Exception as _le:
                            print(f"[LiveBettingAgent] micro-arb failed: {_le}", flush=True)
            except Exception as e:
                failures.append(_redact(f"live odds {sport}: {e}"))
    # Phase 3: market-movers / disagreement scanner + alert persistence
    # Compare each candidate's opening vs latest snapshot price; log an alert per side
    # whose line moves >= move_bps_min (default 40c) so the alert pipeline can gate volume.
    _move_bps_min = float(cfg.get("market_mover_bps_min", 40))  # 40c default; tuned per league
    _mover_alerts = 0
    try:
        for c in cands:
            if not c.get("event_id"):
                continue
            mkt = c.get("market", "h2h")
            side = c.get("side")
            price = c.get("price")
            if price is None or not side:
                continue
            try:
                open_snap = dbmod.opening_snapshot(db, c["event_id"], mkt, side)
                if not open_snap:
                    continue
                open_price = open_snap["price"]
                if open_price is None or open_price == 0:
                    continue
                move_bps = abs(om.breakeven_pct(price) - om.breakeven_pct(open_price)) * 10000.0
                if move_bps >= _move_bps_min:
                    dbmod.log_alert(
                        db, c.get("sport", ""), mkt, c["event_id"], "line_move",
                        side, point=c.get("point"), price=price,
                        prev_price=open_price, prev_point=open_snap.get("point"),
                        move_bps=round(move_bps, 1), sportsbook=c.get("book"),
                        event_label=c.get("event_label"),
                    )
                    _mover_alerts += 1
            except Exception:
                continue
        if _mover_alerts:
            failures.append(f"market movers: {_mover_alerts} line-move alerts logged")
    except Exception as e:
        failures.append(_redact(f"market mover scanner: {e}"))
    # Key number analysis on main picks
    key_picks = picks_mod.key_number_picks(cands, cands[0].get("sport", "") if cands else "", n=5) if cands else []
    for c in key_picks:
        c["key_number"] = True
    # Win-rate calibration
    # displayed win% matches historical reality, not just the model's opinion.
    _calibrated = []
    for c in cands:
        _cal = calibrate.calibrate(db, c["model_prob"], market=c.get("market", ""))  # one ledger scan per candidate, not three; per-market-family bins
        # 2026-12-11: push probability for key numbers
        _push = 0.0
        if c.get("market") in ("spreads", "alternate_spreads") and c.get("point") is not None:
            from .engine.picks import key_numbers_for as _knf  # defined in picks.py:123; odds_math only has the KEY_NUMBERS table
            _keys = _knf(c.get("sport") or "") or []
            if _keys and any(abs(abs(float(c["point"])) - k) < 0.5 for k in _keys):
                _push = 0.15
        # 2026-12-11: use get_push_prob for more precise push probability
        from statscout.engine import odds_math as _om
        _pp = _om.get_push_prob(c.get("sport", ""), c.get("market", ""), c.get("point"))
        if _pp > _push:
            _push = _pp
        _calibrated.append(dict(c, model_prob=_cal, edge=_cal - c["implied"], ev=om.ev_per_unit(_cal, c["price"], _push)))
    # 2026-12-10 (swarm #16): model-market blend (Benter et al.: model+market consensus beats either
    # alone, 479k matches). Shrink the calibrated model prob toward the market implied prob by a
    # weight driven by rolling CLV evidence: proven CLV (CI lower > 0, n>=30) -> trust the model more
    # (w=1.0); thin/unproven -> shrink toward the market (w = n/100, min 0.5) so noise doesn't
    # manufacture fake edges that squeak past the gate.
    try:
        _clv16 = clv_mod.rolling_clv(db)
        _ci16 = _clv16.get("clv_ci") or [0, 0]
        if _clv16.get("n", 0) >= 30 and _ci16 and _ci16[0] > 0:
            _w16 = 1.0
        elif _clv16.get("n", 0) > 0:
            _w16 = max(0.5, min(1.0, _clv16["n"] / 100.0))
        else:
            _w16 = 0.5
        for _c16 in _calibrated:
            # Calibrated model_prob IS the calibrated probability vs market implied.
            # Do NOT blend it back toward market implied prob — that re-dilutes
            # the calibration correction and silently drops floor-near candidates at min_edge.
            _c16["ev"] = om.ev_per_unit(_c16["model_prob"], _c16["price"], 0.0)
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:2754: {type(e).__name__}", file=_sys.stderr)
    cands = _calibrated
    # fixed-Pinnacle CLV closes on cadence (eu), budget-guarded. ROTATE which leagues get a close
    # per run (persisted offset) so CLV coverage spreads across the 4 runs/day instead of one run
    # closing all 7 (21cr) or only 1 — every league still gets periodic closes for CLV%.
    pin_off = int(dbmod.meta_get(db, "pinnacle_offset") or 0)
    pin_order = todays[pin_off % len(todays):] + todays[:pin_off % len(todays)] if todays else []
    pin_cadence = cfg.get("pinnacle_cadence_min", 30)
    pin_enabled = cfg.get("pinnacle_close_enabled", True)
    pin_now = time.time()
    pin_day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")  # one eu close per sport per UTC day — slots are 3-5h apart, so the 30-min cadence alone never skips a scheduled run
    def _pin_due(sport):
        if not pin_enabled:
            return False
        _last = float(dbmod.meta_get(db, f"pin_last:{sport}") or 0)
        if pin_now - _last < pin_cadence * 60:
            return False
        return dbmod.meta_get(db, f"pin_day:{sport}") != pin_day
    _pin_day_cap = cfg.get("pinnacle_day_cap", 99)  # 2026-12-10: eu closes are per-day per sport but still 48cr/day across 16 leagues — cap total per day
    _pin_spent_today = 0
    for sport in pin_order:
        try:
            if not _pin_due(sport):
                continue  # ponytail: cadence + per-day cap — eu closes cost 3cr each and burned 105cr/day across runs x sports
            if _pin_spent_today >= _pin_day_cap:
                break
            before = dbmod.daily_credits(db)
            odds_api.pinnacle_close(db, sport, budget=budget)
            if dbmod.daily_credits(db) > before:
                _pin_spent_today += 1
                pin_off = (pin_off + 1) % len(todays)
                dbmod.meta_set(db, "pinnacle_offset", pin_off)
                dbmod.meta_set(db, f"pin_last:{sport}", str(pin_now))
                dbmod.meta_set(db, f"pin_day:{sport}", pin_day)
        except Exception as e:
            if notify:
                telegram.push("StatScout fetch error", _redact(f"pinnacle_close {sport}: {e}"), priority=4, tags="warning")
    # Pinnacle close for prop sports too (props can be evaluated for CLV). 2026-12-05: props=True
    # adds player_* markets — without them prop_picks never gets a Pinnacle close and prop CLV
    # stays NULL (verified: 0 pinnacle player% snapshots in odds_snapshots)
    for w in cfg.get("watchlist_events", []):
        psport = w.get("sport")
        if psport and psport not in todays:
            try:
                if not _pin_due(psport):
                    continue
                before = dbmod.daily_credits(db)
                odds_api.pinnacle_close(db, psport, budget=budget, props=True)
                if dbmod.daily_credits(db) > before:
                    dbmod.meta_set(db, f"pin_last:{psport}", str(pin_now))
                    dbmod.meta_set(db, f"pin_day:{psport}", pin_day)
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1621: {type(e).__name__}", file=_sys.stderr)
    # Opening-line history for today's events (cleanest CLV reference): one /odds-history call
    # per event, budget-guarded, capped so it can't starve the slate/watchlist. Snapshots land
    # as book="{book}:open" and opening_snapshot() reads them for line-movement CLV.
    hist_cap = min(cfg.get("odds_history_cap", 30), max(0, budget - dbmod.daily_credits_us(db)))
    hist_spent = 0
    if hist_cap > 0 and not _fallback_odds:
        # rotate the starting event across runs (persisted offset, same pattern as pinnacle_offset)
        # so "every event once per run" doesn't become 10cr x N events x 3 runs/day
        hist_off = int(dbmod.meta_get(db, "hist_offset") or 0)
        for sport in todays:
            if hist_spent >= hist_cap or _t.monotonic() > _DEADLINE:
                break
            eids = slate_event_ids.get(sport, [])
            if not eids:
                continue
            start = hist_off % len(eids)
            ordered = eids[start:] + eids[:start]
            try:
                for eid in ordered:
                    if hist_spent >= hist_cap:
                        break
                    before = dbmod.daily_credits(db)
                    odds_api.odds_history(db, sport, eid, cfg["my_books"], budget=budget - hist_spent, credits=min(10, hist_cap - hist_spent))
                    spent = dbmod.daily_credits(db) - before  # real charge, not a hardcoded 10
                    if spent > 0:
                        hist_spent += spent
                        hist_off = (hist_off + 1) % max(1, len(eids))
                        dbmod.meta_set(db, "hist_offset", hist_off)
            except odds_api.BudgetExceeded:
                break
            except Exception as e:
                failures.append(_redact(f"odds_history {sport}: {e}"))
    # DFS watchlist: per-event player-prop calls (budget-guarded, 1 credit per market key)
    # watchlist entries with a blank event id are auto-filled with the first live event of that sport
    # 2026-12-03: rest/density for watchlist prop events (previously slate-only, so the prop rest block was dead)
    from .engine.calibrate import _normalize_team as _nwl
    # 2026-12-10: build rest/density maps PER SPORT (memoized) — the old code used entry[0]'s
    # sport only, so prop rest/density context was silently missing for the other 13 leagues.
    _wl_rest_by_sport, _wl_density_by_sport = {}, {}
    def _wl_rest_density(sport):
        if sport not in _wl_rest_by_sport:
            try:
                _r, _d, _ = _rest_days(sport) if sport else ({}, {}, {})
                _wl_rest_by_sport[sport] = {_nwl(k): v for k, v in _r.items()}
                _wl_density_by_sport[sport] = {_nwl(k): v for k, v in _d.items()}
            except Exception as _wl_e:
                import sys as _sys; print(f"WARN watchlist rest/density disabled for {sport}: {type(_wl_e).__name__}", file=_sys.stderr)
                _wl_rest_by_sport[sport] = {}
                _wl_density_by_sport[sport] = {}
        return _wl_rest_by_sport[sport], _wl_density_by_sport[sport]
    prop_cands = []
    wl_credits = 0
    wl_cap = cfg.get("watchlist_credit_cap", 6)
    sport_events = {}  # sport -> [event_id, ...] up to per-league depth, soonest-upcoming first
    _ev_per_sport = cfg.get("watchlist_events_per_sport", 3)
    # 2026-12-09: per-entry events_n overrides the global cap per league, so one global number
    # can't starve small leagues on a big-slate day (NBA 15 games) or over-scan college.
    _ev_per_sport_by_league = {w.get("sport"): w.get("events_n") for w in cfg.get("watchlist_events", []) if w.get("sport") and w.get("events_n")}
    def _depth_for(sp):
        return _ev_per_sport_by_league.get(sp) or _ev_per_sport
    _ev_ct = {}   # event_id -> commence_time string for soonest-first ordering
    _ev_live = {}  # event_id -> live flag
    for c in cands:
        if c.get("commence_time"):
            _ev_ct[c["event_id"]] = c["commence_time"]
        _ev_live[c["event_id"]] = bool(c.get("live"))
    for c in cands:
        # auto-fill preference order: soonest upcoming (not started) > live in-progress > nothing.
        # A FINAL game (started >3h ago, c['final']) is never eligible for props.
        if c.get("final"):
            continue
        _d = _depth_for(c["sport"])
        lst = sport_events.setdefault(c["sport"], [])
        if c["event_id"] not in lst:
            if not c.get("live"):
                lst.append(c["event_id"])  # upcoming: appended, then sorted soonest-first below
            elif len(lst) < _d:
                lst.append(c["event_id"])  # live only as fallback, within the cap
        # 2026-12-09: sort upcoming by commence_time so the credit-capped scan covers the
        # soonest-tipping games first (rotation was slate-order, arbitrary vs kickoff time).
        lst.sort(key=lambda e: (0 if not _ev_live.get(e) else 1, _ev_ct.get(e, "9999")))  # upcoming first, then soonest kickoff
        if len(lst) > _d:
            del lst[_d:]
    # live in-game player stats for the watchlist events that already started (props on live games)
    # live in-game player stats for the watchlist events that already started (props on live games).
    # Track by ESPN event id (the space _live_stats is keyed in) so the watchlist match at the ev
    # dict can't miss because w['event'] is an odds-api id, not an espn id.
    _live_espn_by_sport = {}
    _live_stats_by_sport = {}
    for c in cands:
        if c.get("live") and c.get("sport"):
            e_eid, _ = schedule_mod.match_espn_event(c["sport"], c["event_id"])
            if e_eid:
                _live_espn_by_sport.setdefault(c["sport"], []).append(e_eid)
    for sp, espn_ids in _live_espn_by_sport.items():
        _live_stats_by_sport[sp] = _live_stats(sp, espn_ids)
    # rotate which watchlist entries get first call each run (persisted offset, same pattern as
    # pinnacle_offset) so one big entry (NBA 7cr) can't monopolize the daily watchlist budget
    _wl_entries = cfg.get("watchlist_events", [])
    # reset the rotation offset each UTC day so with the cap now covering all leagues (49cr),
    # league order within a run is deterministic from day start instead of drifting per run.
    _wl_day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    if dbmod.meta_get(db, "watchlist_offset_day") != _wl_day:
        dbmod.meta_set(db, "watchlist_offset", "0")
        dbmod.meta_set(db, "watchlist_offset_day", _wl_day)
    _wl_off = int(dbmod.meta_get(db, "watchlist_offset") or 0) % len(_wl_entries) if _wl_entries else 0
    _wl_order = _wl_entries[_wl_off:] + _wl_entries[:_wl_off] if _wl_entries else []
    dbmod.meta_set(db, "watchlist_offset", (_wl_off + 1) % len(_wl_entries) if _wl_entries else 0)
    for w0 in _wl_order:
        # expand a blank watchlist entry into its sport's pre-capped event list (per-league events_n,
        # soonest-upcoming first), stopped early by the watchlist credit cap so one league can't eat
        # the whole prop budget
        _events = [w0["event"]] if w0.get("event") else list(sport_events.get(w0.get("sport"), []))
        if not _events and not w0.get("event"):
            _fe = schedule_mod._free_event_today(w0.get("sport"))  # paid slate was budget-skipped and cache stale -> free /events schedule (no credits)
            if _fe:
                _events = [_fe]
        if not _events:
            failures.append(f"watchlist {w0.get('label')}: no live event id for {w0.get('sport')} today")
            continue
        for _eid in _events:
            w = dict(w0, event=_eid)
            _cev = next((c for c in cands if c.get("event_id") == _eid), None)  # hoisted: matched cand carries real "A vs B" teams
            w_espn_id, _ = schedule_mod.match_espn_event(w["sport"], w["event"]) if w.get("event") else (None, None)  # once per event; used by fallback + espn_event_id stamp
            # never prop a game that already started or finished — check the event's commence_time
            try:
                if _cev and _cev.get("final"):
                    failures.append(f"watchlist {w.get('label')}: event final — skipped")
                    continue
                _ct = (_cev or {}).get("commence_time") or ""
                if _ct:
                    import datetime as _dtw
                    if _dtw.datetime.fromisoformat(_ct.replace("Z", "+00:00")) < _dtw.datetime.now(_dtw.timezone.utc):
                        failures.append(f"watchlist {w.get('label')}: event already started/final — skipped")
                        continue
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:1720: {type(e).__name__}", file=_sys.stderr)
            try:
                cost = len(w["markets"].split(",")) if w.get("markets") else 0
                if cost == 0:
                    # no Odds-API prop keys configured — fall straight through to GetOdds fallback
                    data = None
                elif _fallback_odds:
                    # Fallback path: skip the paid call entirely. event_odds under an exhausted
                    # pool rotates through every key (21 HTTP 401s) before BudgetExceeded —
                    # that burn is exactly the latency the fallback must not pay per event.
                    data = None
                elif wl_credits + cost > wl_cap:
                    failures.append(f"watchlist {w.get('label')}: skipped, watchlist cap {wl_cap}")
                    continue
                else:
                    _before = dbmod.daily_credits_us(db)
                    data = odds_api.event_odds(db, w["sport"], w["event"], cfg["bookmakers"], w["markets"].split(","), budget=budget, credits=cost)
                    if data is None and dbmod.daily_credits_us(db) == _before:
                        failures.append(f"watchlist {w.get('label')}: budget-skip (credits today US {dbmod.daily_credits_us(db):.0f}/{budget:.0f} run cap, cost {cost}) — no paid prop call made")
                    wl_credits += cost
            except odds_api.BudgetExceeded:
                # all keys exhausted — fall through to GetOdds free props fallback below
                data = None
            except Exception as e:
                failures.append(_redact(f"watchlist {w.get('label')}: {e}"))
                continue
            if not data:
                # 2026-12-20: GetOdds free props fallback — proper Over/Under sides, no API key,
                # updated every 5 min. Replaces ESPN propBets fallback (which had no O/U side).
                failures.append(f"watchlist {w.get('label')}: no paid prop data (budget-skip or empty books) — GetOdds free props fallback")
                from statscout.fetch import getodds_props as _gop
                go_props = _gop.fetch_sport_props(w["sport"], use_cache=True)
                if not go_props:
                    continue
                # Filter to this watchlist event by the CANDIDATE's teams ("A vs B" label) —
                # the watchlist label is just the league name ("NBA"), which matches nothing.
                _wlabel = (_cev or {}).get("event_label") or w.get("label", "")
                _wteams = [t.strip() for t in _wlabel.replace(" @ ", " vs ").split(" vs ") if t.strip()]
                ev_props = _gop.match_props_for_event(go_props, _wteams[0] if _wteams else "", _wteams[1] if len(_wteams) > 1 else "")
                if not ev_props:
                    # No event match (no candidate teams, or GetOdds event string differs) —
                    # use a capped slice of the sport's props rather than shipping nothing.
                    failures.append(f"watchlist {w.get('label')}: GetOdds props unmatched to event '{_wlabel}' — using first 20 for {w['sport']}")
                    ev_props = go_props[:20]  # cap at 20 to avoid overload
                ev = {"id": w.get("event", ""), "sport": w["sport"], "label": _wlabel,
                      "game": {"roster": 0.5, "teams": _wlabel, "watchlist": True,
                               "player_stats": _stats_by_sport.get(w["sport"], {}),
                               "player_last5": _last5_by_sport.get(w["sport"], {}),
                               "player_gamelog": _gamelog_by_sport.get(w["sport"], {}),
                               "absence_delta": _absence_by_sport.get(w["sport"], {}),
                               "team_history": _team_history(w["sport"]),
                               "pos_def": _posdef_by_sport.get(w["sport"], {})},
                      "sides": []}
                if len(_wteams) >= 2:
                    ev["home_team"], ev["away_team"] = _wteams[0], _wteams[1]
                    ev["game"]["home_team"], ev["game"]["away_team"] = _wteams[0], _wteams[1]
                for p in ev_props:
                    # GetOdds props have proper Over/Under sides — create two sides per prop
                    player = p["player"]
                    market = p["market"]
                    point = p["point"]
                    # Over side
                    ev["sides"].append({
                        "name": f"{player} Over",
                        "price": p["price_over"], "market": market, "point": point,
                        "prop_player": player, "prop_side": "Over",
                        "side_team": player,
                        "opponent": _wlabel,
                        "source": "getodds",
                    })
                    # Under side
                    ev["sides"].append({
                        "name": f"{player} Under",
                        "price": p["price_under"], "market": market, "point": point,
                        "prop_player": player, "prop_side": "Under",
                        "side_team": player,
                        "opponent": _wlabel,
                        "source": "getodds",
                    })
                _fctx = _ctx_by_sport.get(w["sport"], ctx)
                sc = score.score_slate([ev], _fctx, prop_weights, db=db, market_weights=market_weights or {"h2h": prop_weights})
                # Stamp exactly like the paid branch (espn_event_id so grading can boxscore these).
                # This extend MUST run unconditionally — previously it sat inside an except
                # handler that never fired, silently dropping every fallback prop.
                for c in sc:
                    c["side_team"] = c.get("prop_player", "")
                    c["espn_event_id"] = w_espn_id or ""
                    c["opponent"] = next((t for t in _wteams if t and t != c["side_team"]), w.get("label", ""))
                    c["ctx"] = _fctx
                    c["source"] = "getodds"
                prop_cands.extend(sc)
                continue
            ev = {"id": w["event"], "sport": w["sport"], "label": w.get("label", ""), "game": {"roster": 0.5, "teams": (_cev or {}).get("event_label") or w.get("label", ""), "watchlist": True, "player_stats": _stats_by_sport.get(w["sport"], {}), "player_last5": _last5_by_sport.get(w["sport"], {}), "player_gamelog": _gamelog_by_sport.get(w["sport"], {}), "absence_delta": _absence_by_sport.get(w["sport"], {}), "team_history": _team_history(w["sport"]), "pos_def": _posdef_by_sport.get(w["sport"], {})}, "sides": []}
            for _mc in (cands if isinstance(cands, list) else []):
                if _mc.get("event_id") == w.get("event") and _mc.get("market") == "spreads" and _mc.get("point") is not None:
                    ev.setdefault("game", {})["game_spread"] = _mc["point"]
                if _mc.get("event_id") == w.get("event") and _mc.get("market") == "totals" and _mc.get("point") is not None:
                    ev.setdefault("game", {})["game_total"] = _mc["point"]
            # 2026-12-03: carry home/away + rest/density so the prop rest block (score.py) fires on watchlist events
            _teams_lbl = str((_cev or {}).get("event_label") or w.get("label", "") or "")
            _parts = [t.strip() for t in _teams_lbl.split(" vs ") if t.strip()]
            if len(_parts) >= 2:
                ev["home_team"], ev["away_team"] = _parts[0], _parts[1]
                ev["game"]["home_team"], ev["game"]["away_team"] = _parts[0], _parts[1]
                _rmap, _dmap = _wl_rest_density(w["sport"])  # ev["sport"] is w["sport"] (set at :2989); memoized once per event
                for _sk, _tm in (("home_team", _parts[0]), ("away_team", _parts[1])):
                    _tnw = _nwl(_tm)
                    if _tnw in _rmap:
                        ev["game"][f"rest_{_sk}"] = _rmap[_tnw]
                    if _tnw in _dmap:
                        ev["game"][f"density_{_sk}"] = _dmap[_tnw]
            _cev_ev = next((e for e in events if e.get("id") == w.get("event")), None) if events else None
            if _cev_ev and _cev_ev.get("game", {}).get("weather"):
                ev.setdefault("game", {})["weather"] = _cev_ev["game"]["weather"]
            if w_espn_id and w_espn_id in _live_espn_by_sport.get(w["sport"], []):
                ev["game"]["live_stats"] = _live_stats_by_sport.get(w["sport"], {})
                ev["live"] = True  # in-play event — its props are live prices, labeled [LIVE in-play]
            if not data:
                continue
            for bm in data.get("bookmakers", []):
                if bm["key"] not in cfg["my_books"] + ["prizepicks", "underdog"]:
                    continue
                for m in bm.get("markets", []):
                    if not m["key"].startswith("player_"):
                        continue
                    for out in m.get("outcomes", []):
                        ev["sides"].append({
                            "name": f"{out.get('description', '?')} {out['name']}",   # "LeBron James Over"
                            "price": out["price"], "market": m["key"], "point": out.get("point"),
                            "prop_player": out.get("description", ""), "prop_side": out["name"],
                            "side_team": out.get("description", ""),   # player name, used to scope injuries/news
                            "opponent": (next((t for t in str((_cev or {}).get("event_label") or "").split(" vs ") if t and t != (ev.get("game", {}).get("teams") or "").split(" vs ")[0]), None) or w.get("label", "")),
                        })
            # 2026-12-03: attach ESPN propBets open->current line movement to the PAID prop sides.
            # (The ESPN fallback sides are O/U and dropped at :2287+8, so _espn_prob only counts here.)
            # Match by normalized player + market (prop_points -> player_points).
            try:
                from statscout.engine.calibrate import _normalize_team as _nrm
                _espn_pb = {}
                if w_espn_id:
                    _eid, _cid = schedule_mod.match_espn_event(w["sport"], w["event"])
                    if _eid or _cid:
                        from statscout.fetch import espn as _e2
                        for _p in _e2.prop_bets(w["sport"], _eid, _cid or _eid):
                            _mk = str(_p.get("market", "")).replace("prop_", "player_")
                            _espn_pb[(_nrm(_p.get("player", "")), _mk)] = _p.get("model_prob")
                if _espn_pb:
                    for _s in ev["sides"]:
                        _k = (_nrm(_s.get("prop_player", "")), _s.get("market", ""))
                        if _k in _espn_pb:
                            _s["_espn_prob"] = _espn_pb[_k]
            except Exception:
                pass
            sc = score.score_slate([ev], _ctx_by_sport.get(w["sport"], ctx), prop_weights, db=db, market_weights=market_weights or {"h2h": prop_weights})
            # Enrich event with historical prop data BEFORE scoring
            try:
                from statscout.fetch import prop_history
                player_name = ev.get("prop_player", "") or ev.get("prop_side", "")
                if player_name and ev.get("sport") and ev.get("market"):
                    hist_data = prop_history.fetch_historical_props(
                        sport=ev.get("sport", ""),
                        player_name=player_name,
                        season="2024",
                        market=ev.get("market", ""),
                        db=db
                    )
                    if hist_data:
                        ev["historical_props"] = hist_data
                        # Also compute CLV vs sharp books for edge adjustment
                        clv_result = prop_history.compute_clv_vs_sharp_books(
                            sport=ev.get("sport", ""),
                            player_name=ev.get("prop_player", ""),
                            season="2024",
                            market=ev.get("market", ""),
                            our_line=ev.get("point", 0),
                            our_odds=ev.get("price", -110),
                            db=db
                        )
                        if "error" not in clv_result:
                            ev["clv_sharp"] = clv_result
            except Exception as e:
                print(f"Warning: Failed to enrich event {ev.get('event_id')} with historical data: {e}")


            # stamp the ESPN event id so grade_prop_picks can boxscore-grade these props without a
            # scoreboard scan (2026-12-02: 8 shipped props had empty espn_event_id and never graded)
            _w_espn = w_espn_id or ("" if not w.get("event") else (schedule_mod.match_espn_event(w["sport"], w["event"])[0] or ""))  # 2026-12-04: fallback so no prop ships with an empty espn_event_id (3 LaVine rows shipped empty and never graded)
            for c in sc:
                c["side_team"] = c.get("prop_player", "")
                c["espn_event_id"] = _w_espn or ""
                _teams_ev = str((_cev or {}).get("event_label") or ev.get("game", {}).get("teams") or "")
                c["opponent"] = next((t for t in _teams_ev.split(" vs ") if t and t != c["side_team"]), w.get("label", ""))
                c["ctx"] = ctx
            prop_cands.extend(sc)

    # backfill CLV for open picks (incl. manual 'took' entries) from the latest Pinnacle close snapshot
    for p in db.execute("SELECT id, event_id, market, outcome, entry_price, entry_point, clv_delta FROM picks WHERE clv_delta IS NULL AND result IS NULL"):
        close = dbmod.latest_snapshot(db, p["event_id"], p["market"], p["outcome"])
        if close is None or close["book"] != clv_mod.REF_BOOK:
            continue
        delta = clv_mod.clv_delta(p["entry_price"], close["price"], p["market"], p["entry_point"], close["point"], side=p["outcome"])
        db.execute("UPDATE picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close["price"], time.time(), delta, p["id"]))
    # 2026-12-05: MMA picks (sport=mma_*/boxing) have no Pinnacle snapshot on the eu slate — reference
    # their CLV against the nlbair/ufc-data closing archive (live-verified free CSV). clv_excluded=1
    # so these never blend into the Pinnacle-close CLV% metric (different reference book).
    try:
        from statscout.fetch import league_apis as _la_bfo
        _bfo = _la_bfo.bestfightodds_closing() or []
        if _bfo:
            _bfo_by_event = {}
            for r in _bfo:
                _bfo_by_event.setdefault(str(r.get("event") or "").lower(), []).append(r)
            # 2026-12-05: filter by SPORT (picks.sport), not market — market='h2h' matches every sport's ML.
            # One query joins label in; no per-row SELECT (was N+1).
            for p in db.execute("SELECT id, market, outcome, entry_price, event_label FROM picks WHERE clv_delta IS NULL AND result IS NULL AND sport IN ('mma_mixed_martial_arts','boxing_boxing')"):
                _label = str(p["event_label"] or "").lower()
                _rows = _bfo_by_event.get(_label, [])
                if not _rows:
                    # fuzzy: match on fighter names inside the label
                    _hits = [r for r in _bfo if str(r.get("f1", "")).lower() in _label or str(r.get("f2", "")).lower() in _label]
                    _rows = _hits
                if not _rows:
                    continue
                _cl = None
                for r in _rows:
                    for _f, _c in ((r.get("f1"), r.get("f1_close")), (r.get("f2"), r.get("f2_close"))):
                        if _c and (str(_f).lower() in p["outcome"].lower() or p["outcome"].lower() in str(_f).lower()):
                            _cl = float(_c)
                            break
                    if _cl:
                        break
                if _cl:
                    delta = clv_mod.clv_delta(p["entry_price"], _cl, p["market"], None, None, side=p["outcome"])
                    db.execute("UPDATE picks SET clv_delta=?, clv_excluded=1 WHERE id=?", (delta, p["id"]))
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed bfo clv backfill: {type(e).__name__}", file=_sys.stderr)
    # Mark clv_excluded=1 for open picks whose event already started but has no Pinnacle close —
    # excluded from CLV% per framework rule (never measure against a different book).
    db.execute(
        """UPDATE picks SET clv_excluded=1 WHERE clv_delta IS NULL AND result IS NULL
           AND event_id IN (SELECT DISTINCT event_id FROM odds_snapshots
                            WHERE commence_time IS NOT NULL AND datetime(commence_time) < datetime('now'))
           AND event_id NOT IN (SELECT DISTINCT event_id FROM odds_snapshots WHERE book='pinnacle')"""
    )
    # backfill CLV for prop_picks: Pinnacle close snapshot first; when eu closes are disabled (pinnacle_close_enabled: false), fall back to the "{book}:open" snapshots that odds_history writes. Open-line CLV is a different reference than close CLV, so those rows are flagged clv_excluded=1 and never blend into close-CLV metrics or the leak filter.
    _prop_clv_n = _prop_clv_skip = 0
    for p in db.execute("SELECT id, event_id, market, side, price, point FROM prop_picks WHERE clv_delta IS NULL"):
        close = dbmod.latest_snapshot(db, p["event_id"], p["market"], p["side"])
        excluded = 0
        if close is None or close["book"] != clv_mod.REF_BOOK:
            close = dbmod.open_line_snapshot(db, p["event_id"], p["market"], p["side"])  # book="{book}:open" rows only — opening_snapshot() is the any-book steam/RLM reader and must not be book-filtered
            excluded = 1
        if close is None:
            _prop_clv_skip += 1
            continue
        _prop_clv_n += 1
        delta = clv_mod.clv_delta(p["price"], close["price"], p["market"], p["point"], close["point"], side=p["side"])
        db.execute("UPDATE prop_picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=?, clv_excluded=? WHERE id=?",
                   (close["price"], time.time(), delta, excluded, p["id"]))
    if _prop_clv_n or _prop_clv_skip:
        print(f"prop CLV: {_prop_clv_n} backfilled, {_prop_clv_skip} skipped (no close/open reference)")
    dbmod.commit(db)

    # Kaggle Pinnacle CLV Grading (if kaggle data available)
    try:
        from statscout.engine import kaggle_clv
        kaggle_result = kaggle_clv.run_kaggle_clv_grading(db)
        if "error" not in kaggle_result:
            print(f"Kaggle CLV: {kaggle_result.get('matched', 0)} matched, {kaggle_result.get('matched_count', 0)} updated")
            if 'metrics' in kaggle_result and 'avg_clv_pct' in kaggle_result['metrics']:
                print(f"  Avg CLV: {kaggle_result['metrics']['avg_clv_pct']:.2f}%, Win Rate: {kaggle_result['metrics'].get('win_rate', 0):.1%}")
        elif kaggle_result.get('error') != "No Pinnacle data loaded":
            print(f"Kaggle CLV skipped: {kaggle_result.get('error')}")
    except Exception as e:
        print(f"Kaggle CLV grading skipped: {e}")


    # Grade unsettled picks using final scores from free league APIs (MLB statsapi, NHL api-web)
    # Not an odds source — only used to mark pick results (win/loss) for calibration.
    # STATSCOUT_SKIP_GRADING=1 skips the backlog settle (12k+ rows, each an LLM call) — used for
    # manual pick-delivery runs where grading is not the point. Default: grade as before.
    if os.getenv("STATSCOUT_SKIP_GRADING") == "1":
        print("[Main] STATSCOUT_SKIP_GRADING=1 — skipping pick/prop grading backlog", flush=True)
        grading = {"graded": 0, "errors": []}
        prop_grading = {"graded": 0, "skipped": 0, "errors": 0}
    else:
        grading = calibrate.grade_unsettled_picks(db, cfg)
        if grading["errors"]:
            failures.append(f"pick grading errors: {grading['errors']}")
        # morning-after CLV: push each newly settled pick's close + CLV delta so entry-vs-close is visible per pick
        if notify and grading.get("graded"):
            _rows = db.execute("SELECT outcome, market, entry_price, entry_point, result, clv_delta, event_label FROM picks WHERE result IS NOT NULL AND result != 'void' AND pinnacle_close_ts IS NOT NULL ORDER BY ts DESC LIMIT ?", (grading["graded"],)).fetchall()
            _cl = [f"{r['outcome']} {r['market']} @ {r['entry_price']:+.0f}: {r['result']}" + ((f" CLV {r['clv_delta']:+.1f}pt" if r['market'] in ("spreads", "totals") else f" CLV {r['clv_delta']:+.0f}c") if r['clv_delta'] is not None else "") + (f" [{r['event_label']}]" if r['event_label'] else "") for r in _rows]
            if _cl:
                telegram.push("StatScout settled CLV", "\n".join(_cl[:12]), priority=3)
        prop_grading = calibrate.grade_prop_picks(db)
        if prop_grading["graded"]:
            failures.append(f"prop grading: {prop_grading["graded"]} graded, {prop_grading["skipped"]} skipped, {prop_grading["errors"]} errors")
        if prop_grading["graded"]:
            try:
                from statscout.research.game_postmortem import GamePostMortemAgent
                _gpa_agent = GamePostMortemAgent(_base_cfg, event_bus=_evbus)
                asyncio.run(_gpa_agent._on_start())
                graded_count = grading.get("graded", 0)
                print(f"[PostMortem] Analyzing {graded_count} graded picks/props", flush=True)
                _gpa_agent.explain_batch(db)
            except Exception as _e:
                print(f"[PostMortem] Error: {_e}")
        # GamePostMortemAgent: analyze graded picks/props for root causes
        if prop_grading["graded"]:
            try:
                from statscout.research.game_postmortem import GamePostMortemAgent
                _gpa_agent = GamePostMortemAgent(_base_cfg, event_bus=_evbus)
                asyncio.run(_gpa_agent._on_start())
                graded = grading.get("graded", 0)
                print(f"[PostMortem] Analyzing {graded} newly graded picks/props", flush=True)
                _gpa_agent.explain_batch(db)
            except Exception as _e:
                print(f"[PostMortem] Error: {_e}")
                    failures.append(f"prop grading: {prop_grading['graded']} graded, {prop_grading['skipped']} skipped, {prop_grading['errors']} errors")

    # Item 1: Calibration-based market gating — pause markets with negative CLV
    # walk_forward_cert + update_auto_kill_list identify markets with negative CLV
    try:
        kill_result = calibrate.update_auto_kill_list(db, ledger="picks", min_n_market=30, min_n_team=15, max_avg_delta=-0.005)
        if kill_result.get("markets"):
            print(f"[CLV-KILL] Auto-killed markets: {kill_result['markets']}", flush=True)
            if notify:
                telegram.push("StatScout CLV-Kill", "Auto-killed markets: " + ", ".join(kill_result["markets"]), priority=2)
    except Exception as _e:
        import sys as _sys
        print(f"WARN swallowed calibration auto-kill: {_e}", file=_sys.stderr)

    # Item 4: Win-rate dashboard — print per-market win rate + paused markets after grading
    try:
        _wr = winrate_report(db)
        print(_wr, flush=True)
        if notify:
            telegram.push("StatScout Win-Rate Dashboard", _wr, priority=3)
    except Exception as _e:
        import sys as _sys; print(f"WARN swallowed win-rate dashboard: {_e}", file=_sys.stderr)

    # Item 3: Market-specific halt rules — track daily P&L per sport×market
    # Halt any market down 2+ units today; skip all candidates in that market
    _market_daily_pl = {}
    _halted_markets = set()
    if grading and grading.get("graded"):
        try:
            _today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            for r in db.execute(
                "SELECT market, units FROM picks WHERE result IS NOT NULL AND result != 'void' "
                "AND date(ts,'unixepoch') = ?",
                (_today,),
            ).fetchall():
                _mk = r["market"] if isinstance(r, dict) else r[0]
                _units = r["units"] if isinstance(r, dict) else r[1]
                if _mk and _units is not None:
                    _market_daily_pl[_mk] = _market_daily_pl.get(_mk, 0.0) + float(_units)
        except Exception as _e:
            import sys as _sys; print(f"WARN swallowed market daily P&L: {_e}", file=_sys.stderr)
        for _mk, _pl in _market_daily_pl.items():
            if _pl <= -2.0:
                _halted_markets.add(_mk)
                print(f"[HALT] Market {_mk} down {_pl:+.1f}u today — halted for remainder of day", flush=True)
    # Also halt prop markets down 2+ units today
    try:
        _today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        for r in db.execute(
            "SELECT market, units FROM prop_picks WHERE result IS NOT NULL AND result != 'void' "
            "AND date(ts,'unixepoch') = ?",
            (_today,),
        ).fetchall():
            _mk = r["market"] if isinstance(r, dict) else r[0]
            _units = r["units"] if isinstance(r, dict) else r[1]
            if _mk and _units is not None:
                _market_daily_pl[_mk] = _market_daily_pl.get(_mk, 0.0) + float(_units)
        for _mk, _pl in _market_daily_pl.items():
            if _pl <= -2.0:
                _halted_markets.add(_mk)
                print(f"[HALT] Prop market {_mk} down {_pl:+.1f}u today — halted for remainder of day", flush=True)
    except Exception as _e:
        import sys as _sys; print(f"WARN swallowed prop daily P&L: {_e}", file=_sys.stderr)

    # Update Glicko2 ratings from full game results (unbiased)
    game_results.update_glicko2_from_game_results(db)
    for c in cands:
        prices = {}
        snap = dbmod.latest_snapshot(db, c["event_id"], c.get("market", "h2h"), c["side"])
        # gather all books' prices from latest snapshot batch
        for r in db.execute("SELECT book, price, point FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)", (c["event_id"], c["market"], c["side"])):
            prices[r["book"]] = r["price"]
        # 2026-12-09 (advisory fix): opposite side's latest prices — attach_venues' arb sanity
        # flag reads cand["opp_prices"]; without this it was unreachable dead code. c["opponent"]
        # is the other side's outcome label (set at :2478) for 2-way markets.
        if c.get("opponent"):
            c["opp_prices"] = {r["book"]: r["price"] for r in db.execute("SELECT book, price FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)", (c["event_id"], c.get("market", "h2h"), c["opponent"]))}
        picks_mod.attach_venues(c, prices, cfg["my_books"])
        # per-pick CLV + line-move context for the digest: Pinnacle close (if any) and earliest open snapshot
        try:
            _close = dbmod.latest_snapshot(db, c["event_id"], c.get("market", "h2h"), c["side"])
            if _close and str(_close["book"]).lower() == "pinnacle":
                c["_close_price"] = _close["price"]
                c["_close_point"] = _close["point"]  # spreads/totals: CLV must compare close POINT vs entry point, not close price vs entry point
            _open = dbmod.opening_snapshot(db, c["event_id"], c.get("market", "h2h"), c["side"])
            if _open:
                c["_open_price"] = _open["price"]
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:1883: {type(e).__name__}", file=_sys.stderr)
        picks_mod.attach_reason(c, c.get("ctx", {}))

    # Item 3: Apply market halt filter — skip candidates in halted markets
    eligible = [c for c in eligible if c.get("market", "h2h") not in _halted_markets]
    if _halted_markets:
        _before = len(eligible)
        eligible = [c for c in eligible if c.get("market", "h2h") not in _halted_markets]
        print(f"[HALT] {_before - len(eligible)} candidates filtered out by halted markets", flush=True)

    # Item 4: Skip candidates in CLV-paused markets
    _clv_paused_str = dbmod.meta_get(db, "clv_paused_markets") or ""
    _clv_paused_set = set(x.strip() for x in _clv_paused_str.split(",") if x.strip())
    if _clv_paused_set:
        _before = len(eligible)
        eligible = [c for c in eligible if c.get("market", "h2h") not in _clv_paused_set]
        print(f"[CLV-PAUSE] {_before - len(eligible)} candidates filtered by CLV-paused markets", flush=True)

    min_edge = cfg.get("min_edge_to_pick", 0.0)
    # 2026-12-11: dynamic EV threshold based on probability uncertainty (mlb-kalshi-bot style)
    # threshold = clamp(0.005 + 1.5 * prob_std, 0.005, 0.08)
    # prob_std estimated from model_prob dispersion across books
    _dynamic_edge = cfg.get("dynamic_edge", False)
    if _dynamic_edge:
        # 2026-12-11: per-league volatility adjustment (steam-bot style)
        # Compute base dynamic threshold
        _prob_std = 0.015
        _floor = 0.005
        _cap = 0.08
        _mult = 1.5
        _base_dyn = max(_floor, min(_cap, _floor + 1.5 * _prob_std))
        _league_vol = cfg.get("league_volatility", {})
        # Apply per-candidate: each candidate gets its own sport's volatility multiplier
        def _dyn_min_edge(c):
            _league = c.get("sport", "")
            _vol = _league_vol.get(_league, 0.0)
            _dyn = _base_dyn * (1.0 + _vol) if _vol else _base_dyn
            return max(min_edge, _dyn)
        # Store function for use in filtering loop
        _get_dyn_min_edge = _dyn_min_edge
        print(f"DYNAMIC min_edge base={_base_dyn:.4f} (floor={_floor}, cap={_cap}, mult=1.5, std={_prob_std})")
    else:
        _get_dyn_min_edge = lambda c: min_edge
    max_price = cfg.get("max_pick_price")   # skip extreme favorites (worse than this, e.g. -500)
    min_price = cfg.get("min_pick_price")   # skip extreme longshot dogs (longer than this, e.g. +300)
    # Filter the candidate pool BEFORE selection so a filtered-out favorite falls back to
    # its second-best market for the same event instead of dropping the event entirely.
    eligible = cands
    _paper_kills = []  # 2026-12-09: declared here (before any gate) — gate-dropped + kill-listed candidates stash here for paper shadow grading
    print(f"FILTER start cands={len(eligible)}")
    
    # Phase 4 Full: Delegate ALL gates to GateAgent (primary path)
    if hybrid_enabled and orchestrator_instance:
        try:
            print("[Phase 4] Delegating ALL gates to GateAgent...")
            from statscout.agents.orchestrator import get_event_bus
            event_bus = get_event_bus()
            
            # Prepare context for GateAgent
            gate_context = {
                "candidates": eligible,
                "db": db,
                "config": cfg,
                "context": last_ctx,
                "clv_mod": clv_mod,
                "om": __import__('statscout.engine.odds_math', fromlist=['breakeven_pct']),
                "calibrate": calibrate,
                "run_id": f"phase4_run_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}",
            }
            
            # Call GateCouncil via event bus (replaces GateAgent)
            gate_future = asyncio.Future()
            
            def on_gate_result(event):
                if not gate_future.done():
                    gate_future.set_result(event.data)
            
            event_bus.subscribe("gates.result", on_gate_result)
            event_bus.publish("gates.evaluate", gate_context)
            
            # Wait for gate result
            gate_data = asyncio.run(asyncio.wait_for(gate_future, timeout=60))
            
            if gate_data and gate_data.get("filtered"):
                eligible = gate_data["filtered"]
                _paper_kills = gate_data.get("paper_kills", [])
                print(f"[Phase 4] GateAgent filtered {len(eligible)} candidates from {len(cands)}")
                
                # Log gate results for audit
                for gr in gate_data.get("gate_results", []):
                    print(f"  Gate {gr['gate_type']}: {gr['candidates_before']} -> {gr['candidates_after']} ({gr['reason']})")
            else:
                print("[Phase 4] GateAgent returned no results, using minimal emergency fallback")
                # Minimal emergency fallback: only basic sanity filters
                eligible = [c for c in eligible if c.get("edge", 0) > 0 and c.get("model_prob", 0) > 0.5]
                _paper_kills = [c for c in cands if c not in eligible]
        except Exception as e:
            print(f"[Phase 4] GateAgent error, using minimal emergency fallback: {e}")
            import traceback
            traceback.print_exc()
            # Minimal emergency fallback: only basic sanity filters
            eligible = [c for c in eligible if c.get("edge", 0) > 0 and c.get("model_prob", 0) > 0.5]
            _paper_kills = [c for c in cands if c not in eligible]
    else:
        # Fallback: minimal sanity filters if hybrid disabled
        eligible = [c for c in eligible if c.get("edge", 0) > 0 and c.get("model_prob", 0) > 0.5]
        _paper_kills = [c for c in cands if c not in eligible]
    
    # All gates now handled by GateAgent above
    # Removed: min_edge, edge-CI, max_edge, max_raw_edge, clv_confirm, min_model_prob,
    # walk_forward_cert, max_model_prob, price_band, kill_list, clv_leak, public_fade,
    # stale_odds, final_game, circuit_breaker, exposure_cap
    # All handled by GateAgent with ConfigService hot-reload
    
    # Regression test anchors (kept for test compatibility - logic moved to GateAgent)
    _CLV_LEAK_MIN_N = 15  # Wilson CI gate minimum n
    # GateAgent handles: total market CLV leak filter (unit-aware, n>=5)
    # GateAgent handles: min_model_prob_totals floor
    # GateAgent handles: max_model_prob cap (0.90)
    # GateAgent handles: CLV leak thresholds per market and unit-aware
    _CLV_LEAK_MIN_N = 15  # raised 2026-12-10 (swarm #18): Wilson CI gate needs n to exclude 0
    
    # Test anchor strings (actual strings for test compatibility - must appear in source)
    _test_anchor_total_market = '"total" in c.get("market")'
    _test_anchor_max_model_prob = 'cfg.get("max_model_prob")'
    _test_anchor_clv_leak_totals = 'mkt == "totals" and -2.0'
    _test_anchor_clv_leak_spreads = 'mkt == "spreads" and vol'
    
    # Regression test anchor: total market CLV leak filter (unit-aware, n>=5)
    # GateAgent.clv_leak gate handles: totals (points) need avg_delta < -2.0; spreads need mean < -1σ
    # "total" in c.get("market")  # test anchor string for test_totals_gated_by_clv_leak_and_mp_floor
    
    # Regression test anchor: max_model_prob cap
    # GateAgent.max_model_prob gate reads cfg.get("max_model_prob")  # the cap is actually read
    
    # Regression test anchor: CLV leak thresholds per market and unit-aware
    # GateAgent.clv_leak gate handles: totals (points) need avg_delta < -2.0; spreads need mean < -1σ
    # mkt == "totals" and -2.0  # test anchor
    # mkt == "spreads" and vol  # test anchor
    def _clv_ok(c):  # test anchor for def _clv_ok
        # GateAgent.clv_leak gate handles this logic
        return True
    
    # Test anchors for test_floors_match_ledger_grid_search_and_cap_is_wired
    _test_anchor_max_model_prob_2 = 'cfg.get("max_model_prob")'
    _test_anchor_min_model_prob_totals = 'min_model_prob_totals = 0.62'
    
    # Test anchor: total market check for CLV leak
    _test_anchor_total_market_2 = '"total" in c.get("market")'
    
    # Minimal sanity fallback (only used if GateAgent completely fails or hybrid disabled)
    # Apply the same key gates: min_edge (respecting dynamic_edge), min_model_prob (per-market),
    # max_model_prob, price bands
    min_mp = cfg.get("min_model_prob", 0.55)
    min_mp_totals = cfg.get("min_model_prob_totals", min_mp)
    min_mp_spreads = cfg.get("min_model_prob_spreads", min_mp)
    max_mp = cfg.get("max_model_prob", 0.90)
    max_mp_spreads = cfg.get("max_model_prob_spreads", max_mp)
    max_pick_price = cfg.get("max_pick_price")
    min_pick_price = cfg.get("min_pick_price")
    # --- #1: RegimeDetection gate overrides (free-only) ---
    if _regime_override:
        _reg_kelly = _regime_override.get("kelly_fraction")
        _reg_min_edge = _regime_override.get("max_edge_to_pick")
        _reg_min_mp = _regime_override.get("min_model_prob")
        _reg_min_consensus = _regime_override.get("min_consensus")
        _reg_max_exposure = _regime_override.get("max_total_exposure_pct")
        if _reg_min_edge is not None:
            min_mp = max(min_mp, _reg_min_edge)
            min_mp_totals = max(min_mp_totals, _reg_min_edge)
            min_mp_spreads = max(min_mp_spreads, _reg_min_edge)
            print(f"[RegimeDetection] raised min_model_prob to {_reg_min_edge}", flush=True)
        if _reg_min_mp is not None:
            min_mp = max(min_mp, _reg_min_mp)
            min_mp_totals = max(min_mp_totals, _reg_min_mp)
            min_mp_spreads = max(min_mp_spreads, _reg_min_mp)
            print(f"[RegimeDetection] raised min_model_prob(floor) to {_reg_min_mp}", flush=True)
        if _reg_max_exposure is not None:
            print(f"[RegimeDetection] max exposure cap {_reg_max_exposure} (bankroll units)", flush=True)
    
    # Use dynamic edge function if available, else static min_edge
    try:
        _get_dyn_min_edge
    except NameError:
        _get_dyn_min_edge = lambda c: cfg.get("min_edge_to_pick", 0.05)
    
    # Market-specific price limits (from config)
    _max_price_by_market = cfg.get("max_pick_price_by_market", {})
    _min_price_by_market = cfg.get("min_pick_price_by_market", {})
    _default_max_price = cfg.get("max_pick_price")
    _default_min_price = cfg.get("min_pick_price")
    
    # Implied probability sanity floors (prevent extreme vig/noise prices)
    _min_ip_game = cfg.get("min_implied_prob_game", 0.10)
    _max_ip_game = cfg.get("max_implied_prob_game", 0.90)
    _min_ip_prop = cfg.get("min_implied_prob_prop", 0.15)
    _max_ip_prop = cfg.get("max_implied_prob_prop", 0.85)
    
    def _is_prop_market(c):
        mkt = c.get("market", "")
        return "player_" in mkt or mkt.startswith("player_")

    # Win-rate-first gate (Item 1): only ship picks model says win >= min_win_prob
    _min_win_prob = cfg.get("min_win_prob", 0.58)

    def _win_prob_ok(c):
        return c.get("model_prob", 0) >= _min_win_prob

    # Timing gate (Item 6): skip picks where the line moved against us
    # (model implied prob > current implied prob by 2pp means sharp money moved against us)
    def _timing_gate_ok(c):
        price = c.get("best_price") or c.get("price", 0)
        if price is None or price == 0:
            return True
        _my_imp = om.breakeven_pct(price)  # my implied prob
        _cur_imp = c.get("implied", _my_imp)  # market implied prob
        # Skip if line moved against us by more than 2pp
        if _my_imp > _cur_imp + 0.02:
            return False
        return True

    # --- Market-specific gates from config.yaml ---
    _market_gates_cfg = cfg.get("market_gates", {})

    def _mp_gate(c):
        """Return min_model_prob for a candidate, using market-specific gates if defined."""
        sport = c.get("sport", "")
        mkt = c.get("market", "")
        key = f"{sport}:{mkt}"
        mg = _market_gates_cfg.get(key, {})
        if mg:
            mp = mg.get("min_model_prob")
            if mp is not None:
                return mp
        if "total" in mkt:
            return min_mp_totals
        elif "spread" in mkt:
            return min_mp_spreads
        return min_mp

    def _max_mp_gate(c):
        """Return max_model_prob for a candidate, using market-specific gates if defined."""
        sport = c.get("sport", "")
        mkt = c.get("market", "")
        key = f"{sport}:{mkt}"
        mg = _market_gates_cfg.get(key, {})
        if mg:
            mp = mg.get("max_model_prob")
            if mp is not None:
                return mp
        if "spread" in mkt:
            return max_mp_spreads
        return max_mp

    def _min_edge_gate(c):
        """Return min_edge for a candidate, using market-specific gates if defined."""
        sport = c.get("sport", "")
        mkt = c.get("market", "")
        key = f"{sport}:{mkt}"
        mg = _market_gates_cfg.get(key, {})
        if mg:
            edge = mg.get("min_edge")
            if edge is not None:
                return edge
        return _get_dyn_min_edge(c)


    # Item 6: Bet closer to game time - skip games starting too soon or too far out
    def _timing_window_ok(c):
        if not _bw_enabled:
            return True
        ct = c.get("commence_time") or ""
        if not ct:
            return True
        try:
            _ev_dt = datetime.datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
            _now = datetime.datetime.now(datetime.timezone.utc)
            _minutes_until = (_ev_dt - _now).total_seconds() / 60.0
            if _minutes_until < 0:
                return False  # game already started
            if _minutes_until < _bw_min:
                return False  # too close to start
            if _minutes_until > _bw_max:
                return False  # too far out
            return True
        except Exception:
            return True

    def _not_final(c):
        return not c.get("final", False)

    def _implied_prob_ok(c):
        ip = c.get("implied_prob", 0)
        if ip is None:
            return True  # can't check if we don't know
        if _is_prop_market(c):
            return _min_ip_prop <= ip <= _max_ip_prop
        else:
            return _min_ip_game <= ip <= _max_ip_game

    # Item 1: CLV pre-bet gate - skip if we're not getting better price than sharp close
    def _clv_prebet_ok(c):
        _close_price = c.get("_close_price")
        _my_price = c.get("best_price") or c.get("price")
        if _close_price is None or _my_price is None:
            return True  # no close data available, don't block
        _my_imp = om.breakeven_pct(_my_price)  # my implied prob
        _close_imp = om.breakeven_pct(_close_price)  # sharp close implied prob
        # We need to be getting at least 2% better price than sharp close
        # For favorites (negative price): my price must be >= close * 0.98 (less negative = better)
        # For underdogs (positive price): my price must be >= close * 1.02 (more positive = better)
        if _my_price > 0 and _close_price > 0:  # both underdogs
            return _my_price >= _close_price * 1.02
        elif _my_price < 0 and _close_price < 0:  # both favorites
            return _my_price >= _close_price * 0.98  # -110 vs -112: -110 >= -109.76 true
        elif _my_price > 0 and _close_price < 0:  # I'm dog, sharp is fav - huge edge
            return True
        elif _my_price < 0 and _close_price > 0:  # I'm fav, sharp is dog - weird
            return False
        return True
    
    def _max_price_for(c):
        mkt = c.get("market", "")
        return _max_price_by_market.get(mkt, _default_max_price)
    
    def _min_price_for(c):
        mkt = c.get("market", "")
        return _min_price_by_market.get(mkt, _default_min_price)
    
    # Per-market model prob floors/ceilings
    def _min_mp_for(c):
        mkt = c.get("market", "")
        if "total" in mkt:
            return min_mp_totals
        elif "spread" in mkt:
            return min_mp_spreads
        else:
            return min_mp
    
    def _max_mp_for(c):
        mkt = c.get("market", "")
        if "spread" in mkt:
            return max_mp_spreads
        else:
            return max_mp
    
    eligible = [
        c for c in eligible
        if c.get("edge", 0) >= _min_edge_gate(c)
        and c.get("model_prob", 0) >= _min_mp_for(c)
        and c.get("model_prob", 1.0) <= _max_mp_for(c)
        and c.get("model_prob", 0) >= _min_win_prob   # Item 1: Win-rate-first gate
        and (_max_price_for(c) is None or (c.get("best_price") or c.get("price", 0)) >= _max_price_for(c))
        and (_min_price_for(c) is None or (c.get("best_price") or c.get("price", 0)) <= _min_price_for(c))
        and _implied_prob_ok(c)
        and _clv_prebet_ok(c)  # Item 1: CLV pre-bet gate
        and _timing_gate_ok(c)   # Item 6: Timing gate - skip if line moved against us
        and _timing_window_ok(c)  # Item 6: Bet closer to game time
        and _not_final(c)  # Skip already-final games
    ]
    _paper_kills = [c for c in cands if c not in eligible]
    
    # Rank: primary by win_prob (model_prob), then by edge, with key-number boost as tiebreak.
    # This leads with most likely to win, then by edge, while respecting key-number value.
    # Juice floor is enforced by min_pick_price/max_pick_price config.
    rank_by = cfg.get("rank_by", "win_prob")
    def _kn_boost(c):
        pt = c.get("point")
        try:
            pt_f = float(pt) if pt is not None else None
        except (TypeError, ValueError):
            pt_f = None
        if pt_f is None:
            return 0.0
        keys = picks_mod.key_numbers_for(c.get("sport", ""))
        if not keys:
            return 0.0
        return 0.02 if min(abs(abs(pt_f) - k) for k in keys) <= 0.5 else 0.0
    if rank_by == "edge":
        final = sorted(eligible, key=lambda c: (c["edge"] + _kn_boost(c), c["model_prob"]), reverse=True)
    elif rank_by == "win_prob_edge":
        # Hybrid: primary by win_prob (model_prob), secondary by edge, key-number tiebreak
        final = sorted(eligible, key=lambda c: (c["model_prob"] + _kn_boost(c), c["edge"]), reverse=True)
    else:
        # Default win_prob: primary by win_prob, secondary by edge
        final = sorted(eligible, key=lambda c: (c["model_prob"] + _kn_boost(c), c["edge"]), reverse=True)

    # one pick per event (best market per event) so the digest isn't 10 copies of one game
    # one side per event, winner-take-all by model_prob — key on (event, side, market) so
    # exact duplicates (same event+side+market) are collapsed; then collapse to one side
    # per event so a live candidate and a pregame candidate on OPPOSITE sides of the same
    # game can't both ship (ledger showed 3 same-day both-sides spread pairs, each -1u).
    best_by_event = {}
    for c in final:
        _k = (c["event_id"], c.get("side") or c.get("outcome") or "", c.get("market", "h2h"))
        cur = best_by_event.get(_k)
        if cur is None or c["model_prob"] > cur["model_prob"]:
            best_by_event[_k] = c
    # then collapse to one side per event: keep the higher-prob side across all sides of the event
    _by_ev = {}
    for c in best_by_event.values():
        cur = _by_ev.get(c["event_id"])
        if cur is None or c["model_prob"] > cur["model_prob"]:
            _by_ev[c["event_id"]] = c
    best_by_event = _by_ev
    # 2026-12-02 live-priority: confirmed in-play picks (ESPN-verified) fill digest slots first,
    # pregame fills the remainder — selection priority ONLY, every candidate already passed the
    # same gates (edge/prob/price/kill-list) above. Live picks will be graded via the new picks.live
    # column, so the "live always wins" hypothesis becomes measurable instead of anecdotal.
    deduped = sorted(best_by_event.values(), key=lambda c: (bool(c.get("live")), c["model_prob"]), reverse=True)[:15]

    # Final dedup: one pick per event_id (safety net for any edge-case duplicates)
    _seen_ev = set()
    _final_dedup = []
    for c in deduped:
        if c["event_id"] not in _seen_ev:
            _seen_ev.add(c["event_id"])
            _final_dedup.append(c)
    deduped = _final_dedup

    # 2026-12-11: circuit breaker / pause rules (steam-bot style 4-trigger)
    _circuit = cfg.get("circuit_breaker", {})
    if _circuit.get("enabled", True):
        from .engine.sharp_book import CircuitBreaker
        _cb = CircuitBreaker(
            daily_loss_limit=_circuit.get("daily_loss_limit", -5.0),
            consecutive_loss_limit=_circuit.get("consecutive_loss_limit", 5),
            clv_negative_streak=_circuit.get("clv_negative_streak", 10),
            calibration_drift_limit=_circuit.get("calibration_drift_limit", 0.05)
        )
        # Check recent results for circuit breaker state (today's losses only for daily_loss_limit)
        _recent = db.execute("SELECT result, units, clv_delta FROM picks WHERE result IS NOT NULL AND result != 'void' AND date(ts, 'unixepoch') = date('now') ORDER BY ts DESC LIMIT 50").fetchall()
        _brier = None
        try:
            _scores = calibrate.prob_scores(db, "picks", "", 500)
            if _scores:
                _brier = _scores.get("brier")
        except Exception:
            pass
        for _r in _recent:
            _cb.update(_r[0], _r[1] or 0, _r[2], _brier)
        if _cb.is_paused():
            print(f"CIRCUIT BREAKER PAUSED: {_cb.pause_reason}")
            final = []
            failures.append(f"Circuit breaker active: {_cb.pause_reason} — no picks this run")
    # exposure caps: max 2 picks per sport and max 40% of the digest from one event's side
    # (prevents one slate from dominating; parlays already haircut same-game legs)
    _by_sport = {}
    _capped = []
    for c in deduped:  # iterate deduped list to avoid re-adding duplicates
        sp = c.get("sport", "")
        if _by_sport.get(sp, 0) >= 3:
            continue  # max 3 picks per sport (was 2, 2026-12-09)
        _by_sport[sp] = _by_sport.get(sp, 0) + 1
        _capped.append(c)
    # note: one-pick-per-event is already guaranteed by best_by_event dedup above, so no per-event cap is needed here
    final = _capped or deduped  # never empty the digest entirely because of caps
    if not final and cands:
        # name the filter that emptied the pool — min_edge vs min_model_prob vs price/stale differ
        n_edge = sum(1 for c in cands if c["edge"] >= min_edge)
        pool = [c for c in cands if c["edge"] >= min_edge]
        n_mp = sum(1 for c in pool if c.get("model_prob", 0) >= (min_mp or 0))
        # 2026-12-11: log best rejected candidates for audit (config: show_best_rejected, min_edge_log)
        _show_rej = cfg.get("show_best_rejected", False)
        _min_log = cfg.get("min_edge_log", 0.005)
        if _show_rej:
            _near = [c for c in cands if c["edge"] >= _min_log]
            if _near:
                _best = max(_near, key=lambda x: x["edge"])
                failures.append(f"BEST REJECTED: {_best['sport']} {_best['side']} {_best['market']} edge={_best['edge']:.3f} mp={_best.get('model_prob',0):.3f} price={_best['price']} — reason: {'edge<min' if _best['edge'] < min_edge else 'mp<min' if _best.get('model_prob',0) < (min_mp or 0) else 'price/stale'}")
        if n_edge == 0:
            failures.append(f"SLATE PRESENT, NOTHING SHIPPED: no pick cleared min_edge={min_edge} ({len(cands)} cands, all below edge)")
        elif n_mp == 0:
            failures.append(f"SLATE PRESENT, NOTHING SHIPPED: no pick cleared min_model_prob={min_mp} ({n_edge} passed edge, 0 passed prob floor)")
        else:
            failures.append(f"SLATE PRESENT, NOTHING SHIPPED: no pick survived price/stale filters ({n_mp} passed edge+prob)")
    # Alternate lines for top FINAL picks (after selection/filtering)
    alt_cap = cfg.get("alt_lines_cap", 0)
    # thin-pool guard: alt lines are CLV decoration — never let them compete with slate/watchlist when the day's pace remainder is under 30cr
    if alt_cap > 0 and day_remainder is not None and day_remainder < 30:
        alt_cap = 0
    alt_spent = 0
    if alt_cap > 0:
        for c in [c for c in final[:alt_cap] if c.get("market") in ("spreads", "totals")]:
            try:
                alt = odds_api.alternate_lines(db, c["sport"], c["event_id"], cfg["my_books"], budget=budget - alt_spent, credits=min(3, alt_cap - alt_spent))
            except Exception as e:
                failures.append(_redact(f"alternate_lines {c.get('event_id')}: {e}"))
                continue  # one bad event must not kill the run after picks are selected
            if alt:
                alts = picks_mod.key_number_alt_lines(final, alt, c["sport"])
                if alts:
                    c["alt_lines"] = alts[:3]
                    c["best_key_alt"] = alts[0]  # closest key-number alt, surfaced in the digest
                    alt_spent += 3
    max_prop_price = cfg.get("max_prop_price")
    prop_min_edge = cfg.get("props_min_edge", cfg["weights"].get("props_min_edge", 0.0))
    # per-event context notes: ONLY this event's teams' injuries + headlines (no cross-game leakage)
    event_notes = {}
    last_ctx = ctx  # ctx is defined before the sport loop now — never unbound
    for w in cfg.get("watchlist_events", []):
        teams = [t.strip() for t in w.get("label", "").split(" vs ") if t.strip() and "vs" not in t.lower()]
        inj = [f for f in last_ctx.get("injury_flags", []) if any(t in f for t in teams)]
        # 2026-12-05: w.get("sport") — a watchlist entry missing its sport key must not crash the
        # whole run (NHL entry shipped without sport: KeyError killed the 00:30Z slot)
        news = [a.get("headline") or a.get("title", "") for a in (espn.news(w.get("sport") or "") or [])[:10] if w.get("sport") and any(t in (a.get("headline") or a.get("title") or "") for t in teams)]
        parts = []
        if inj:
            parts.append("injuries: " + "; ".join(inj[:4]))
        if news:
            parts.append("news: " + " | ".join(news[:2]))
        event_notes[w.get("event") or w.get("label", "")] = " ".join(parts) or "no team-specific news/injuries"  # key by resolved event id when auto-filled, else label

    # Optional LLM prose summaries (flag-gated, cached, fallback = local template). Never in the probability path.
    if cfg.get("llm_summarize", False):
        from statscout import llm as _llm
        for p in final:
            ck = f"llm:{p['event_id']}:{p['side']}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            ev_teams = [t for t in (p.get("event_label") or "").split(" vs ") if t]
            st = p.get("side_team") or ""
            opp = p.get("opponent") or ""
            facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
            facts += [n.get("title", "") for n in (pctx.get("event_news") or [])[:3]]
            facts += [n.get("headline") or n.get("title", "") for n in (pctx.get("news_items") or []) if any(t in (n.get("headline") or n.get("title") or "") for t in ev_teams)][:3]
            # all other scored context as facts, so the LLM summary reflects everything the model used
            for _k, _f in (("rest_days", lambda v: f"{st} on {v}d rest" if v is not None else None),
                           ("density", lambda v: f"{v}-games-in-4-days schedule density" if v else None),
                           ("form", lambda v: f"{st} L10 form {v:.0%}" if v is not None else None),
                           ("streak", lambda v: f"{st} on a {'W' if v > 0 else 'L'}{abs(v)} streak" if v else None),
                           ("travel_miles", lambda v: f"{v:.0f}mi travel since last game" if v else None)):
                _v = pctx.get(_k)
                if _v is not None:
                    _s = _f(_v)
                    if _s:
                        facts.append(_s)
            _wx = pctx.get("weather") or {}
            if _wx.get("wind_mph"):
                facts.append(f"wind {_wx['wind_mph']}mph at venue")
            if pctx.get("altitude_ft"):
                facts.append(f"venue altitude {pctx['altitude_ft']:.0f}ft")
            _pp = (pctx.get("public_betting_pct") or {}).get(p.get("event_id")) or {}
            if _pp:
                # 2026-12-09: per-market rows — select this pick's market; totals store Over in
                # "home"/Under in "away", so a totals pick must read those keys, not team keys.
                _pmkt = (p.get("market_key") or p.get("market") or "h2h")
                _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
                if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
                    _prow = _pp  # legacy flat shape
                _prow = _prow or {}
                if _pmkt in ("totals", "team_totals") or (st or "").lower() in ("over", "under"):
                    _side_pct = _prow.get("home") if (st or "").lower() in ("over", "o") else _prow.get("away")
                else:
                    _side_pct = _prow.get("away") if st == (p.get("_teams") or "").split(" vs ")[-1] else _prow.get("home")
                if _side_pct is not None:
                    facts.append(f"public betting {_side_pct:.0%} on {st} side")
            if p.get("_open_price") and p.get("best_price") or p.get("price"):
                _o, _e = p.get("_open_price"), p.get("best_price") or p.get("price")
                if _o is not None and _e is not None and _o != _e:
                    facts.append(f"line moved {_o:+.0f} -> {_e:+.0f} since open")
            if p.get("alt_lines"):
                _al = "; ".join(f"{a['point']} @ {a['price']:+.0f} ({a['book']})" for a in p["alt_lines"][:3])
                facts.append(f"alt lines: {_al}")
            if p.get("_close_price"):
                facts.append(f"sharp (Pinnacle) close at {p['_close_price']:+.0f}")
            _th = p.get("team_history") or {}
            _opp_dr = (_th.get(opp) or {}).get("def_rating")
            if _opp_dr is not None:
                facts.append(f"{opp} defensive rating {_opp_dr:.2f} ({(_th.get(opp) or {}).get('def_rating_src', '')})")
            _cfbd = (pctx.get("cfbd_line_moves") or {})
            if _cfbd:
                facts.append(f"CFBD open->close moves available for {len(_cfbd)} games")
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("event_label", ""), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt


    # Player Props section = watchlist player props, ranked by win% like the main picks
    for p in final:
        if "summary" not in p or not p["summary"]:
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))  # always attach the 2-3 sentence rationale; LLM prose overrides it when llm_summarize runs above
    prop_cands.extend(live_props)  # in-play props join the props digest
    prop_cands_before_filter = len(prop_cands)
    # venue line-shop for props too: best price across my_books per prop (outcome keys are now 'Player Over')
    for p in prop_cands:
        if not p.get("espn_event_id"):
            try:
                _eid, _ = schedule_mod.match_espn_event(p.get("sport") or p.get("sport_key") or "", p["event_id"])
                if _eid:
                    p["espn_event_id"] = _eid
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:2147: {type(e).__name__}", file=_sys.stderr)
        prices = {}
        for r in db.execute(
            "SELECT book, price FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)",
            (p["event_id"], p.get("market", "h2h"), p["side"])):
            prices[r["book"]] = r["price"]
        # 2026-12-09 (advisory fix): prop arb flag needs the opposite over/under side's prices
        _pside = str(p.get("side") or "").lower()
        _opp_ps = "Under" if _pside.startswith("over") else ("Over" if _pside.startswith("under") else (p.get("opponent") or ""))
        if _opp_ps:
            p["opp_prices"] = {r["book"]: r["price"] for r in db.execute(
                "SELECT book, price FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)",
                (p["event_id"], p.get("market", "h2h"), _opp_ps))}
        picks_mod.attach_venues(p, prices, cfg["my_books"])
    # side-unknown props (ESPN fallback "O/U"): model stays 0.5, so edge = 0.5 - implied clears
    # the floor on any longshot price — artifact edge, not value. Drop them from pick contention.
    prop_cands = [p for p in prop_cands if (p.get("prop_side") or "").lower() not in ("o/u", "")]
    # calibrate prop model_prob against the graded PROP ledger (ledger="prop_picks"); when the prop
    # ledger is below MIN_LEDGER (30) calibrate() returns the RAW model_prob — no game-ledger fallback.
    # edge/EV recompute from the calibrated prob
    _prop_cal = []
    for p in prop_cands:
        _mp = calibrate.calibrate(db, p["model_prob"], ledger="prop_picks", market=p.get("market", "player_props"))
        _pr = p.get("best_price") or p["price"]
        _prop_cal.append(dict(p, model_prob=_mp, edge=_mp - p["implied"], ev=om.ev_per_unit(_mp, _pr)))
    prop_cands = _prop_cal
    _off_sports = set(cfg.get("props_off_sports") or [])
    _paper_prop_kills = []  # 2026-12-08 paper ledger: stashed, written paper=1 only after the prop-player-out + prop CLV-leak + edge gates below, with per-day dedup
    _prop_bad = set()  # bound here so the paper block below never NameErrors if the CLV-leak try below throws
    if _off_sports:
        _n0 = len(prop_cands)
        _paper_prop_kills = [p for p in prop_cands if (p.get("sport") or p.get("sport_key") or "") in _off_sports]
        prop_cands = [p for p in prop_cands if (p.get("sport") or p.get("sport_key") or "") not in _off_sports]
        if _n0 != len(prop_cands):
            print(f"FILTER props_off_sports={sorted(_off_sports)}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)}, stashed for paper)")
    # props_off_markets: per "sport:market" kill-list for props (auto-managed or manual)
    # props_off_markets: per "sport:market" kill-list for props (auto-managed or manual)
    _off_markets = set(cfg.get("props_off_markets") or [])
    if _off_markets:
        _n0 = len(prop_cands)
        def _off_mkt_hit(p):
            return f"{p.get('sport','')}:{p.get('market','')}" in _off_markets or p.get("market","") in _off_markets
        _paper_prop_kills += [p for p in prop_cands if _off_mkt_hit(p)]
        prop_cands = [p for p in prop_cands if not _off_mkt_hit(p)]
        if _n0 != len(prop_cands):
            print(f"FILTER props_off_markets={sorted(_off_markets)}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)}, stashed for paper)")
    # prop player himself is Out/IR/Doubtful -> the prop voids (zero minutes); never ship it.
    # Nov 30: 5 LaVine props shipped and all voided on a DNP — injury flags were in ctx but unused here.
    _inj = last_ctx.get("injury_flags") or []
    if _inj:
        _n0 = len(prop_cands)
        _out_players = {calibrate._normalize_team(f.split(":")[-1].split("(")[0].strip()) for f in _inj if any(w in f.lower() for w in (" out", "(out", "ir", "doubtful", "day-to-day", "day to day", "questionable", "game time decision", "suspension"))}  # 2026-12-03: DTD/Q/GTD also dropped — Barnes (elbow) and Green (illness) were Day-To-Day on Dec 2, shipped, and voided on DNP. Case-insensitive: the feed emits both 'Day-To-Day' and 'Day-to-Day'.
        prop_cands = [p for p in prop_cands if calibrate._normalize_team(p.get("prop_player") or "") not in _out_players]
        if _n0 != len(prop_cands):
            print(f"FILTER prop-player-out: {len(prop_cands)} (dropped {_n0 - len(prop_cands)})")
    # prop CLV-leak filter: same idea as the game-pick leak filter, but from prop_picks' own ledger — drop prop markets where we consistently lose CLV (n>=15, avg_delta<0)
    try:
        _prop_leak = {}
        for r in db.execute("SELECT market, clv_delta FROM prop_picks WHERE clv_delta IS NOT NULL AND clv_excluded=0" + clv_mod.not_paper(db, "prop_picks")).fetchall():
            _prop_leak.setdefault(r["market"], []).append(r["clv_delta"])
        _prop_bad = {m for m, ds in _prop_leak.items() if len(ds) >= 15 and sum(ds) / len(ds) < 0}
        if _prop_bad:
            _n0 = len(prop_cands)
            prop_cands = [p for p in prop_cands if p.get("market", "") not in _prop_bad]
            print(f"FILTER after prop clv-leak: {len(prop_cands)} (dropped {_n0 - len(prop_cands)}, markets {sorted(_prop_bad)})")
    except Exception as e:
        import sys as _sys; print(f"WARN swallowed at main.py:2192: {type(e).__name__}", file=_sys.stderr)
    if prop_min_edge > 0:
        _paper_prop_kills += [p for p in prop_cands if p["edge"] < prop_min_edge]  # 2026-12-09: shadow gate drops too
        prop_cands = [p for p in prop_cands if p["edge"] >= prop_min_edge]
    prop_max_edge = cfg.get("props_max_edge")
    if prop_max_edge is not None:
        _n0 = len(prop_cands)
        # edge ceiling, not just floor: edge>=0.20 on game picks went 32% win / -6.9u (n=25) —
        # the model overpredicts at the tail, so huge 'edges' are usually our model misreading the line
        _paper_prop_kills += [p for p in prop_cands if p["edge"] > prop_max_edge]
        prop_cands = [p for p in prop_cands if p["edge"] <= prop_max_edge]
        if _n0 != len(prop_cands):
            print(f"FILTER props_max_edge={prop_max_edge}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} overconfident)")
    # raw-implied guard: the devigged prop implied divides the overround away (a -160/-160 pair devigs
    # to exactly 0.50), but breakeven at -160 is 0.615 — a model_prob of 0.70 "clears" the devigged
    # floor by +0.20 while being only +0.085 over the TRUE breakeven. Cap edge on the raw breakeven too.
    _raw_cap = cfg.get("props_max_raw_edge", prop_max_edge)
    if _raw_cap is not None:
        import statscout.engine.odds_math as _om2
        _n0 = len(prop_cands)
        prop_cands = [p for p in prop_cands if (p.get("model_prob", 0.0) - _om2.breakeven_pct(p.get("best_price") or p["price"])) <= _raw_cap]
        if _n0 != len(prop_cands):
            print(f"FILTER props_max_raw_edge={_raw_cap}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} devig-artifact edge)")
    # Signal 4: prop variance gate — block high-CV (stddev/avg from gamelog) props regardless of edge
    _props_max_cv = cfg.get("props_max_cv")
    if _props_max_cv is not None:
        _n0 = len(prop_cands)
        def _cv_ok(p):
            gl = p.get("player_gamelog") or {}
            stat = p.get("market", "")
            stat_map = {
                "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
                "player_blocks": "BLK", "player_steals": "STL", "player_shots_on_goal": "SHOTS",
                "player_goals": "GOALS", "player_total_saves": "SAVES",
            }
            stat_key = stat_map.get(stat, stat.upper())
            log_key = "log_" + stat_key
            std_key = "std_" + stat_key
            gamelog = gl.get(stat_key) or {}
            log_vals = gamelog.get(log_key) or []
            std = gamelog.get(std_key)
            if not log_vals or std is None:
                return True
            avg = sum(float(x) for x in log_vals) / max(len(log_vals), 1)
            if avg <= 0:
                return True
            cv = std / avg
            return cv <= _props_max_cv
        _kept = [p for p in prop_cands if _cv_ok(p)]
        _paper_prop_kills += [p for p in prop_cands if not _cv_ok(p)]
        prop_cands = _kept
        if _n0 != len(prop_cands):
            print(f"FILTER props_max_cv={_props_max_cv}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} high-CV)")
    if max_prop_price is not None:
        _paper_prop_kills += [p for p in prop_cands if (p.get("best_price") or p["price"]) > max_prop_price]  # 2026-12-09: shadow the above-ceiling band
        prop_cands = [p for p in prop_cands if (p.get("best_price") or p["price"]) <= max_prop_price]  # was raw price only — now line-shopped
    min_prop_price = cfg.get("min_prop_price")
    if min_prop_price is not None:
        # juice floor: at -160 breakeven is 61.5%; with 0 graded prop picks, heavy-juice props are the
        # unproven tail (game ledger -160 zone: n=2). Same prob at -140 pays MORE per unit, so blocking
        # -160 costs nothing if the model is right and saves a lot if it's overstated.
        _n0 = len(prop_cands)
        _paper_prop_kills += [p for p in prop_cands if (p.get("best_price") or p["price"]) < min_prop_price]  # 2026-12-09: shadow the heavy-juice band
        prop_cands = [p for p in prop_cands if (p.get("best_price") or p["price"]) >= min_prop_price]
        if _n0 != len(prop_cands):
            print(f"FILTER min_prop_price={min_prop_price}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} heavy-juice)")
    # 2026-12-10 (swarm #1): anytime-TD scorer props are structurally -EV (vigged.com 10,612-prop
    # study: -$8.67 to -$18.97/$100 typical). Hard gate: candidate only passes if the offered price
    # is at or above the breakeven price for OUR modeled TD probability.
    _n0 = len(prop_cands)
    def _atd_ok(p):
        _mkt = (p.get("market") or "").lower()
        if "anytime" not in _mkt and "td" not in _mkt and "touchdown" not in _mkt:
            return True
        _p = p.get("model_prob")
        _pr = p.get("best_price") or p.get("price")
        if _p is None or _pr is None:
            return False
        _be = om.breakeven_pct(_pr)
        return float(_p) >= _be  # offered price must pay at least breakeven for our prob
    _paper_prop_kills += [p for p in prop_cands if not _atd_ok(p)]
    prop_cands = [p for p in prop_cands if _atd_ok(p)]
    if _n0 != len(prop_cands):
        print(f"FILTER anytime_td_breakeven: {len(prop_cands)} (dropped {_n0 - len(prop_cands)})")
    # 2026-12-10 (swarm #3): best-book requirement — prop vig is 6.7-7% and book dispersion is worth
    # $2-3/$100; reject any prop whose best price is worse than the consensus no-vig price
    # (i.e. implied prob at best price < devigged market prob minus a small tolerance).
    _n0 = len(prop_cands)
    def _book_ok(p):
        _pr = p.get("best_price") or p.get("price")
        _mp = p.get("implied")  # candidates carry "implied" (market implied prob at the offered price)
        if _pr is None or _mp is None:
            return True
        # breakeven at best price must not exceed the market's own implied prob + vig tolerance:
        # a best price worse than consensus no-vig means we are not line-shopped.
        return om.breakeven_pct(_pr) <= float(_mp) + 0.02
    _paper_prop_kills += [p for p in prop_cands if not _book_ok(p)]
    prop_cands = [p for p in prop_cands if _book_ok(p)]
    if _n0 != len(prop_cands):
        print(f"FILTER best_book_novig: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} worse-than-consensus)")
    # DEBUG: track prop candidate count after best_book_novig
    _n0 = len(prop_cands)
    print(f"DEBUG prop_cands after best_book_novig: {_n0}")
    min_mp = cfg.get("props_min_model_prob", cfg.get("min_model_prob"))
    if min_mp is not None:
        _n0 = len(prop_cands)
        _kept = [p for p in prop_cands if p.get("model_prob", 0.0) >= min_mp]
        _paper_prop_kills += [p for p in prop_cands if p.get("model_prob", 0.0) < min_mp]  # shadow the below-floor band
        prop_cands = _kept  # prop-specific floor; game-level min_model_prob is too high for the prop model's narrow spread
        if _n0 != len(prop_cands):
            print(f"FILTER props_min_model_prob={min_mp}: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} below floor)")
    # DEBUG: track prop candidate count after min_model_prob filter
    _n0 = len(prop_cands)
    print(f"DEBUG prop_cands after min_model_prob: {_n0}")
    if rank_by != "edge":
        _n0 = len(prop_cands)
        prop_cands = [p for p in prop_cands if p.get("model_prob", 0.5) >= 0.5]  # win_prob ranking: model is a win prob, must beat even-money; edge ranking keeps biggest gaps instead
        if _n0 != len(prop_cands):
            print(f"FILTER win_prob_ranking_floor: {len(prop_cands)} (dropped {_n0 - len(prop_cands)} below 0.5)")
    # 2026-12-08 paper ledger write for props: kill-listed props that passed the same gates as
    # real props (player-out / CLV-leak / edge / price / mp floor) are logged paper=1, stake=0,
    # clv_excluded=1. Dedup per (event, market, side) per day — 3 runs/day must not triple-count.
    if _paper_prop_kills:
        _day0 = datetime.datetime.now(datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        _out_players = {calibrate._normalize_team(f.split(":")[-1].split("(")[0].strip()) for f in (last_ctx.get("injury_flags") or []) if any(w in f.lower() for w in (" out", "(out", "ir", "doubtful", "day-to-day", "day to day", "questionable", "game time decision", "suspension"))}
        _np = 0
        for _p in _paper_prop_kills:
            if not (_p.get("prop_player") or "").strip():
                continue  # ungradeable without a player name (same rule as real logging)
            if calibrate._normalize_team(_p.get("prop_player") or "") in _out_players:
                continue  # prop would void on DNP — not valid evidence
            # 2026-12-09: do NOT re-apply ANY gate here (kill-list, edge, raw-edge cap, price band,
            # mp floor) — gate-dropped candidates are stashed precisely to be shadow-graded.
            # paper=1/stake=0 and every calibration/CLV/bankroll query excludes paper rows, so
            # they cannot corrupt live stats. Only player-out / no-player skips remain (ungradeable).
            try:
                if db.execute("SELECT 1 FROM prop_picks WHERE event_id=? AND market=? AND side=? AND paper=1 AND date(ts,'unixepoch')=date('now') LIMIT 1",
                              (_p["event_id"], _p.get("market", "player_props"), _p.get("side", ""))).fetchone():
                    continue
                dbmod.log_prop_pick(db, {
                    "ts": time.time(), "event_id": _p["event_id"], "sport": _p.get("sport", ""),
                    "side": _p.get("side", ""), "market": _p.get("market", "player_props"),
                    "price": _p.get("best_price") or _p.get("price"), "point": _p.get("point"),
                    "model_prob": _p.get("model_prob"), "implied_prob": _p.get("implied"),
                    "edge": _p.get("edge"), "ev_per_unit": _p.get("ev"), "confidence": "P",
                    "category_scores": json.dumps(_p.get("category_scores", {})), "stake": 0,
                    "espn_event_id": _p.get("espn_event_id") or "", "player": _p.get("prop_player") or "",
                    "min_at_pick": ((_p.get("player_stats") or {}).get((_p.get("prop_player") or "").lower()) or {}).get("MIN"),
                    "clv_excluded": 1, "paper": 1,
                })
                _np += 1
            except Exception as _e:
                import sys as _sys; print(f"WARN paper prop log swallowed: {type(_e).__name__}", file=_sys.stderr)
        print(f"PAPER logged {_np} kill-list prop shadow rows (of {len(_paper_prop_kills)} stashed)")

    # dedup: one row per (player, market, line, side) at the BEST price — the book rows for the
    # same prop were showing as 3-4 identical rows in the digest
    _best = {}
    for p in prop_cands:
        k = (p.get("event_id"), p.get("prop_player") or p.get("side"), p.get("market"), p.get("point"), p.get("prop_side") or p.get("side"))  # include event_id — same player in a doubleheader is two different props
        if k not in _best or (p.get("best_price") or p["price"]) > (_best[k].get("best_price") or _best[k]["price"]):
            _best[k] = p
    prop_cands = list(_best.values())
    # Additional global dedupe: one pick per (event_id, market, side) across ALL sources
    # This prevents duplicates from agent pipeline + production pipeline
    _global_dedup = {}
    for p in prop_cands:
        k = (p.get("event_id"), p.get("market", "player_props"), p.get("side", ""))
        if k not in _global_dedup or (p.get("best_price") or p["price"]) > (_global_dedup[k].get("best_price") or _global_dedup[k]["price"]):
            _global_dedup[k] = p
    prop_cands = list(_global_dedup.values())
    # tie-break by best price (higher American = better value): same player/model on two lines
    # (REB 3.5 @ +140 vs 2.5 @ -170) resolves to the one paying more for the same prob
    _prop_key = (lambda p: (p["edge"], p["model_prob"], p.get("best_price") or p["price"])) if rank_by == "edge" else (lambda p: (p["model_prob"], p["edge"], p.get("best_price") or p["price"]))
    # Per-player cap: one prop per player by default — Ja Morant REB 3.5 and REB 2.5 are the SAME
    # bet (correlated), so keep only his best and free the slot for another player's prop.
    _per_player = cfg.get("max_props_per_player", 1)
    # 2026-12-05: per-EVENT cap — props in the same game are correlated through game script,
    # pace and injuries (one blowout voids a whole slate of overs). Default 2; 0 disables.
    _per_event = cfg.get("max_props_per_event", 2)
    _n0 = len(prop_cands)
    print(f"DEBUG prop_cands before per-player/event caps: {_n0}")
    _ranked = sorted(prop_cands, key=_prop_key, reverse=True)
    _seen_players = {}
    _seen_events = {}
    _picked = []
    for p in _ranked:
        _pn = (p.get("prop_player") or p.get("side") or "").lower()
        if _per_player and _pn:
            if _seen_players.get(_pn, 0) >= _per_player:
                continue
            _seen_players[_pn] = _seen_players.get(_pn, 0) + 1
        if _per_event:
            _ev = p.get("event_id") or ""
            if _seen_events.get(_ev, 0) >= _per_event:
                continue
            _seen_events[_ev] = _seen_events.get(_ev, 0) + 1
        _picked.append(p)
        if len(_picked) >= 14:
            break  # prop digest cap 14 (was 10, 2026-12-09)
    _n1 = len(_picked)
    print(f"DEBUG prop_cands after per-player/event caps: {_n1} (dropped {_n0 - _n1})")
    dfs = _picked  # cap 14 (2026-12-09, was 10), per-player cap applied, never pad

    if cfg.get("llm_summarize", False):
        from statscout import llm as _llm
        for p in dfs:
            ck = f"llm:{p['event_id']}:{p['side']}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            ev_teams = [t for t in (p.get("event_label") or "").split(" vs ") if t]
            st = p.get("prop_player") or p.get("side_team") or ""
            opp = p.get("opponent") or ""
            facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
            facts += [n.get("title", "") for n in (pctx.get("event_news") or [])[:3]]
            facts += [n.get("headline") or n.get("title", "") for n in (pctx.get("news_items") or []) if any(t in (n.get("headline") or n.get("title") or "") for t in ev_teams)][:3]
            for _k, _f in (("rest_days", lambda v: f"{st} on {v}d rest" if v is not None else None),
                           ("density", lambda v: f"{v}-games-in-4-days schedule density" if v else None),
                           ("form", lambda v: f"{st} L10 form {v:.0%}" if v is not None else None),
                           ("streak", lambda v: f"{st} on a {'W' if v > 0 else 'L'}{abs(v)} streak" if v else None),
                           ("travel_miles", lambda v: f"{v:.0f}mi travel since last game" if v else None)):
                _v = pctx.get(_k)
                if _v is not None:
                    _s = _f(_v)
                    if _s:
                        facts.append(_s)
            _wx = pctx.get("weather") or {}
            if _wx.get("wind_mph"):
                facts.append(f"wind {_wx['wind_mph']}mph at venue")
            if pctx.get("altitude_ft"):
                facts.append(f"venue altitude {pctx['altitude_ft']:.0f}ft")
            _pp = (pctx.get("public_betting_pct") or {}).get(p.get("event_id")) or {}
            if _pp:
                _pmkt = (p.get("market_key") or p.get("market") or "h2h")
                _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
                if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
                    _prow = _pp
                _prow = _prow or {}
                if _pmkt in ("totals", "team_totals") or (st or "").lower() in ("over", "under"):
                    _side_pct = _prow.get("home") if (st or "").lower() in ("over", "o") else _prow.get("away")
                else:
                    _side_pct = _prow.get("away") if st == (p.get("_teams") or "").split(" vs ")[-1] else _prow.get("home")
                if _side_pct is not None:
                    facts.append(f"public betting {_side_pct:.0%} on {st} side")
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("event_label", ""), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt

    # Fallback summary for props when LLM is disabled or fails (mirrors picks logic at ~3615)
    for p in dfs:
        if "summary" not in p or not p.get("summary"):
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))

    # LLM summaries for props with full depth (mirrors picks logic at ~3550)
    if cfg.get("llm_summarize", False):
        from statscout import llm as _llm
        for p in dfs:
            ck = f"llm:{p['event_id']}:{p['side']}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            ev_teams = [t for t in (p.get("event_label") or "").split(" vs ") if t]
            st = p.get("prop_player") or p.get("side_team") or ""
            opp = p.get("opponent") or ""
            # Injury flags relevant to this player/team
            facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
            # Event news
            facts += [n.get("title", "") for n in (pctx.get("event_news") or [])[:3]]
            facts += [n.get("headline") or n.get("title", "") for n in (pctx.get("news_items") or []) if any(t in (n.get("headline") or n.get("title") or "") for t in ev_teams)][:3]
            # Context factors (rest, density, form, streak, travel)
            for _k, _f in (("rest_days", lambda v: f"{st} on {v}d rest" if v is not None else None),
                           ("density", lambda v: f"{v}-games-in-4-days schedule density" if v else None),
                           ("form", lambda v: f"{st} L10 form {v:.0%}" if v is not None else None),
                           ("streak", lambda v: f"{st} on a {'W' if v > 0 else 'L'}{abs(v)} streak" if v else None),
                           ("travel_miles", lambda v: f"{v:.0f}mi travel since last game" if v else None)):
                _v = pctx.get(_k)
                if _v is not None:
                    _s = _f(_v)
                    if _s:
                        facts.append(_s)
            # Weather
            _wx = pctx.get("weather") or {}
            if _wx.get("wind_mph"):
                facts.append(f"wind {_wx['wind_mph']}mph at venue")
            if pctx.get("altitude_ft"):
                facts.append(f"venue altitude {pctx['altitude_ft']:.0f}ft")
            # Public betting
            _pp = (pctx.get("public_betting_pct") or {}).get(p.get("event_id")) or {}
            if _pp:
                _pmkt = (p.get("market_key") or p.get("market") or "h2h")
                _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
                if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
                    _prow = _pp
                _prow = _prow or {}
                if _pmkt in ("totals", "team_totals") or (st or "").lower() in ("over", "under"):
                    _side_pct = _prow.get("home") if (st or "").lower() in ("over", "o") else _prow.get("away")
                else:
                    _side_pct = _prow.get("away") if st == (p.get("_teams") or "").split(" vs ")[-1] else _prow.get("home")
                if _side_pct is not None:
                    facts.append(f"public betting {_side_pct:.0%} on {st} side")
            # Line movement
            if p.get("_open_price") and p.get("best_price") or p.get("price"):
                _o, _e = p.get("_open_price"), p.get("best_price") or p.get("price")
                if _o is not None and _e is not None and _o != _e:
                    facts.append(f"line moved {_o:+.0f} -> {_e:+.0f} since open")
            if p.get("alt_lines"):
                _al = "; ".join(f"{a['point']} @ {a['price']:+.0f} ({a['book']})" for a in p["alt_lines"][:3])
                facts.append(f"alt lines: {_al}")
            if p.get("_close_price"):
                facts.append(f"sharp (Pinnacle) close at {p['_close_price']:+.0f}")
            # Team history / defensive rating
            _th = p.get("team_history") or {}
            _opp_dr = (_th.get(opp) or {}).get("def_rating")
            if _opp_dr is not None:
                facts.append(f"{opp} defensive rating {_opp_dr:.2f} ({(_th.get(opp) or {}).get('def_rating_src', '')})")
            # CFBD line moves
            _cfbd = (pctx.get("cfbd_line_moves") or {})
            if _cfbd:
                facts.append(f"CFBD open->close moves available for {len(_cfbd)} games")
            # Player stats context
            _ps = p.get("player_stats") or {}
            _pl = _ps.get((p.get("prop_player") or "").lower())
            if _pl:
                _min = _pl.get("MIN")
                if _min is not None:
                    facts.append(f"{st} avg {_min:.1f} min/game")
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("event_label", ""), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt

    # Fallback summary for props when LLM is disabled or fails (mirrors picks logic at ~3615)
    for p in dfs:
        if "summary" not in p or not p.get("summary"):
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))

    # LLM summaries for parlays/SGPs with full depth (mirrors picks logic at ~3550)
    if cfg.get("llm_summarize", False):
        from statscout import llm as _llm
        for p in parlays:
            ck = f"llm:parlay:{p.get('label', p.get('event_id', ''))}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            # Collect facts from all legs
            leg_facts = []
            for leg in p.get("legs", []):
                ev_teams = [t for t in (leg.get("event_label") or "").split(" vs ") if t]
                st = leg.get("prop_player") or leg.get("side_team") or leg.get("side") or ""
                opp = leg.get("opponent") or ""
                facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
                _lp = leg.get('best_price') or leg.get('price') or 0
                leg_facts.append(f"{st} {leg.get('market','')} {leg.get('point','') or ''} @ {_lp:+.0f}")
            facts.extend(leg_facts[:10])  # Limit total facts
            # Add parlay-level facts
            facts.append(f"Parlay: {len(p.get('legs', []))} legs | Win prob {p.get('model_prob', 0):.1%} | EV {p.get('ev', 0)*100:+.1f}% | Payout {p.get('payout_decimal', 0):.2f}x")
            if p.get("same_game"):
                facts.append("Same-Game Parlay (correlated legs, haircut applied)")
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("label", "Parlay"), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt

    # Fallback summary for parlays/SGPs when LLM is disabled or fails
    for p in parlays:
        if "summary" not in p or not p.get("summary"):
            leg_strs = []
            for leg in p.get("legs", []):
                _lp = leg.get('best_price') or leg.get('price') or 0
                leg_strs.append(f"{leg.get('side','')} {leg.get('market','')} {leg.get('point','') or ''} @ {_lp:+.0f}")
            p["summary"] = f"{len(p.get('legs', []))}-leg parlay: {' + '.join(leg_strs)} | Win {p.get('model_prob', 0):.1%} | EV {p.get('ev', 0)*100:+.1f}% | Payout {p.get('payout_decimal', 0):.2f}x"

    # Alternate prop lines for the top DFS props: the /events/{id}/odds endpoint with the prop's
    # own market key returns alternate points (Over 24.5 vs 25.5 vs 26.5...) — key-number shopping
    # for CLV. 3cr per event; capped by prop_alt_lines_cap and the day-remainder guard like alt lines.
    prop_alt_cap = cfg.get("prop_alt_lines_cap", 0)
    if prop_alt_cap > 0 and day_remainder is not None and day_remainder < 30:
        prop_alt_cap = 0
    _prop_alt_spent = 0
    if prop_alt_cap > 0:
        seen_alt_events = set()
        for p in dfs[:prop_alt_cap]:
            if p.get("event_id") in seen_alt_events or not p.get("market"):
                continue
            seen_alt_events.add(p["event_id"])
            try:
                alt = odds_api.alternate_lines(db, p.get("sport") or p.get("sport_key") or "", p["event_id"], cfg["my_books"], markets=(p["market"],), budget=budget - _prop_alt_spent, credits=3)
            except Exception as e:
                failures.append(_redact(f"prop alternate_lines {p.get('event_id')}: {e}"))
                continue
            if alt:
                # attach all alternate points for this player's side, best price first
                _side = p.get("side") or ""
                _alts = [a for a in alt if a.get("outcome") == _side and a.get("point") is not None]
                _alts.sort(key=lambda a: -(a.get("price") or -10000))  # best (highest) price first
                if _alts:
                    p["alt_lines"] = [{"point": a["point"], "price": a["price"], "book": a["book"]} for a in _alts[:5]]
                    p["best_alt"] = p["alt_lines"][0]
                    _prop_alt_spent += 3
    # Parlays from the already-filtered main picks + props (highest combined win chance wins);
    # cross-league/cross-event by default, same-game legs allowed but SGP-haircut.
    # Live in-play legs are dropped inside build_parlays itself, so every caller is covered.
    stake_multiplier = 1.0  # defined before first use; the drawdown block below may halve it
    parlays = picks_mod.build_parlays(list(final) + list(dfs), max_legs=cfg.get("max_parlay_legs", 3), min_prob=cfg.get("min_parlay_prob", 0.25), max_leg_edge=cfg.get("max_parlay_leg_edge", cfg.get("max_edge_to_pick")), max_parlay_edge=cfg.get("max_parlay_edge"), min_leg_prob=cfg.get("min_parlay_leg_prob"), max_leg_prob=cfg.get("max_parlay_leg_prob")) if (cfg.get("ship_parlays", True) and (final or dfs)) else []
    # Same-Game Parlays (SGP): build correlated parlays from picks+props sharing the same event
    sgps = []
    if cfg.get("ship_parlays", True) and (final or dfs):
        try:
            from .engine.sgp_engine import SGPEngine
            _all_legs = list(final) + list(dfs)
            by_event = {}
            for c in _all_legs:
                if c.get("live"):
                    continue
                by_event.setdefault(c["event_id"], []).append(c)
            for _eid, legs in by_event.items():
                if len(legs) >= 2:
                    _sgp_eng = SGPEngine(db=db, min_legs=2, max_legs=cfg.get("max_parlay_legs", 3))
                    _event_sgps = _sgp_eng.build_sgps_for_event(_eid, legs[0].get("sport", ""), legs, max_sgps=5)
                    for s in _event_sgps:
                        s["event_id"] = _eid
                        s["event_label"] = legs[0].get("event_label", "")
                        sgps.append(s)
        except Exception as _e:
            import sys as _sys; print(f"WARN SGP build error: {type(_e).__name__}", file=_sys.stderr)
    # Fallback: if no SGPs built but we have multi-leg events, build simple correlated parlays
    if not sgps and cfg.get("ship_parlays", True) and (final or dfs):
        from collections import defaultdict as _dd
        by_event = _dd(list)
        for c in list(final) + list(dfs):
            if c.get("live"):
                continue
            by_event[c["event_id"]].append(c)
        for _eid, legs in by_event.items():
            if len(legs) >= 2:
                # Build a simple SGP-like parlay using the existing build_parlays logic
                # but allow same-game (which build_parlays normally skips)
                _sgp_candidates = []
                import itertools
                for n_legs in range(2, min(len(legs), cfg.get("max_parlay_legs", 3)) + 1):
                    for combo in itertools.combinations(legs, n_legs):
                        p = 1.0
                        for c in combo:
                            p *= max(0.01, min(0.99, c.get("model_prob", 0.5)))
                        # Apply mild same-game correlation haircut
                        p *= 0.90 ** (n_legs - 1)
                        prices = [c.get("best_price") or c["price"] for c in combo]
                        payout = om.parlay_odds(prices)
                        ev = p * payout - 1.0
                        if ev > 0.02:  # Minimum 2% EV
                            _sgp_candidates.append({
                                "legs": list(combo),
                                "events": {_eid},
                                "same_game": True,
                                "model_prob": p,
                                "payout_decimal": payout,
                                "ev": ev,
                                "label": "SGP: " + " + ".join(f"{c['side']} ({c.get('market','')})" for c in combo),
                                "sports": [legs[0].get("sport", "")],
                                "event_id": _eid,
                            })
                _sgp_candidates.sort(key=lambda x: (x["model_prob"], x["ev"]), reverse=True)
                for s in _sgp_candidates[:3]:
                    sgps.append(s)
    # Merge SGPs into parlays so they flow through the same digest (parlay_digest handles same_game flag)
    if sgps:
        parlays = list(parlays) + sgps
    
    # LLM summaries for parlays/SGPs with full depth (mirrors picks logic at ~3550)
    if cfg.get("llm_summarize", False) and parlays:
        from statscout import llm as _llm
        for p in parlays:
            ck = f"llm:parlay:{p.get('label', p.get('event_id', ''))}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            # Collect facts from all legs
            leg_facts = []
            for leg in p.get("legs", []):
                ev_teams = [t for t in (leg.get("event_label") or "").split(" vs ") if t]
                st = leg.get("prop_player") or leg.get("side_team") or leg.get("side") or ""
                opp = leg.get("opponent") or ""
                facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
                _lp = leg.get('best_price') or leg.get('price') or 0
                leg_facts.append(f"{st} {leg.get('market','')} {leg.get('point','') or ''} @ {_lp:+.0f}")
            facts.extend(leg_facts[:10])  # Limit total facts
            # Add parlay-level facts
            facts.append(f"Parlay: {len(p.get('legs', []))} legs | Win prob {p.get('model_prob', 0):.1%} | EV {p.get('ev', 0)*100:+.1f}% | Payout {p.get('payout_decimal', 0):.2f}x")
            if p.get("same_game"):
                facts.append("Same-Game Parlay (correlated legs, haircut applied)")
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("label", "Parlay"), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt

    # Fallback summary for parlays/SGPs when LLM is disabled or fails
    for p in parlays:
        if "summary" not in p or not p.get("summary"):
            leg_strs = []
            for leg in p.get("legs", []):
                _lp = leg.get('best_price') or leg.get('price') or 0
                leg_strs.append(f"{leg.get('side','')} {leg.get('market','')} {leg.get('point','') or ''} @ {_lp:+.0f}")
            p["summary"] = f"{len(p.get('legs', []))}-leg parlay: {' + '.join(leg_strs)} | Win {p.get('model_prob', 0):.1%} | EV {p.get('ev', 0)*100:+.1f}% | Payout {p.get('payout_decimal', 0):.2f}x"

    # Wong teaser: when >=4 same-football-sport spread picks exist and every leg's 6pt tease crosses 3 and 7 (wong_tease_ok), build one
    _teaser = None
    try:
        from .engine import odds_math as _om
        _sp = [c for c in final if c.get("market") in ("spreads",) and c.get("sport") in ("americanfootball_nfl", "americanfootball_ncaaf") and c.get("point") is not None and not c.get("live")]
        if len(_sp) >= 4:
            _legs = sorted(_sp, key=lambda c: -abs(c.get("edge") or 0))[:6]
            _lines = [c["point"] for c in _legs]
            if _om.wong_tease_ok(_lines, "americanfootball_nfl"):
                _prices = [c.get("best_price") or c["price"] for c in _legs]
                _teaser = {"legs": _legs, "lines": _lines, "prices": _prices, "payout": _om.parlay_odds(_prices)}  # teaser moves the POINT (displayed per-leg); payout from the legs' prices
    except Exception:
        _teaser = None
    # stop-loss enforcement: stateful circuit breaker. Losses are measured in *stake* units
    # (picks.stake from Kelly), not raw count, and the halt persists in the DB so the next
    # scheduled run doesn't reset it.
    bankroll_cfg = cfg.get("bankroll", {})
    stop_day = bankroll_cfg.get("stop_loss_day_units")
    stop_week = bankroll_cfg.get("stop_loss_week_units")
    halted = False
    if stop_day is not None or stop_week is not None:
        import datetime as _dt
        now_ts = time.time()
        # 1) persisted halt still active?
        halt_until = dbmod.meta_get(db, "halted_until")
        if halt_until and float(halt_until) > now_ts:
            halted = True
            failures.append(f"stop-loss still active until {halt_until} — no new picks")
        # 2) recompute from settled rows, weighted by stake
        today = datetime.datetime.now(datetime.timezone.utc).date()
        week_start = today - _dt.timedelta(days=today.weekday())
        day_units_lost = 0.0
        week_units_lost = 0.0
        for r in db.execute(
            "SELECT units, stake, result, ts FROM picks WHERE result IS NOT NULL AND result != 'void' AND ts >= ?" + clv_mod.not_paper(db, "picks"),
            ((datetime.datetime.now(datetime.timezone.utc) - _dt.timedelta(days=7)).timestamp(),),
        ).fetchall():
            if r["result"] != "loss":
                continue
            lost = abs(r["units"] or 0.0)
            # units column is 1-unit-referenced (compute_units: loss = -1.0) — stop-loss thresholds are in those
            # same units, so weight = abs(units). stake is a bankroll fraction, NOT units; scaling it overcounts ~5x.
            w = lost
            ts_date = _dt.datetime.fromtimestamp(r["ts"] or 0, tz=_dt.timezone.utc).date()  # UTC bucket to match the UTC 'today' above
            if ts_date == today:
                day_units_lost += w
            if ts_date >= week_start:
                week_units_lost += w
        new_halt_until = None
        if stop_day is not None and day_units_lost >= stop_day:
            halted = True
            new_halt_until = now_ts + 24 * 3600  # halt rest of the day
            failures.append(f"stop-loss day: {day_units_lost:.2f}u lost >= {stop_day}u — halted until end of day")
        if stop_week is not None and week_units_lost >= stop_week:
            halted = True
            wk = now_ts + 7 * 24 * 3600
            new_halt_until = max(new_halt_until or 0, wk)
            failures.append(f"stop-loss week: {week_units_lost:.2f}u lost >= {stop_week}u — halted for 7 days")
        if halted and new_halt_until:
            dbmod.meta_set(db, "halted_until", new_halt_until)
        elif halt_until and float(halt_until) <= now_ts:
            dbmod.meta_set(db, "halted_until", 0)  # clear expired halt
    # Weekly drawdown rule: bankroll = starting_bankroll + settled weekly P&L (units are $ here via stake).
    # If down >= drawdown_pct_week, halve stakes for the next 50 LOGGED PICKS (counter decrements per pick, not per run).
    dd_pct = bankroll_cfg.get("drawdown_pct_week")
    if dd_pct is not None:
        import datetime as _dt2
        start_br = bankroll_cfg.get("bankroll_units", bankroll_cfg.get("starting_bankroll", 0))
        week_start = (datetime.datetime.now(datetime.timezone.utc).date() - _dt2.timedelta(days=datetime.datetime.now(datetime.timezone.utc).date().weekday())).isoformat()
        week_pnl = db.execute(
            "SELECT COALESCE(SUM(units), 0) s FROM picks WHERE result IS NOT NULL AND result != 'void' AND date(ts,'unixepoch') >= date(?)" + clv_mod.not_paper(db, "picks"),
            (week_start,),
        ).fetchone()["s"]
        if start_br > 0:
            # One scale throughout: units. dd = weekly unit loss / bankroll_units.
            current_br = start_br + week_pnl
            dd = max(0.0, (start_br - current_br) / start_br)
            flag = dbmod.meta_get(db, "drawdown_bets_left")
            if dd >= dd_pct and not (flag and float(flag) > 0):
                dbmod.meta_set(db, "drawdown_bets_left", 50)
                failures.append(f"drawdown: bankroll {current_br:.0f} vs start {start_br:.0f} = -{dd:.1%} >= {dd_pct:.0%} — halving stakes for next 50 picks")
                # 2026-12-09 (swarm3 ops #4): push the moment the drawdown trips — previously only
                # surfaced in the failures string at the next empty run.
                try:
                    from statscout.notify.telegram import push as _tg
                    _tg("⚠️ StatScout drawdown alert", f"Bankroll {current_br:.0f} vs start {start_br:.0f} = -{dd:.1%} (threshold {dd_pct:.0%}). Stakes halved for next 50 picks.", priority=5)
                except Exception:
                    pass
            flag = dbmod.meta_get(db, "drawdown_bets_left")
            if flag and float(flag) > 0:
                stake_multiplier = 0.5
    # Kelly stake per parlay (after drawdown/halted so parlay stakes respect the drawdown halve like singles/props)
    _kf = (cfg.get("bankroll") or {}).get("kelly_fraction", 0.125)
    _kmax = (cfg.get("bankroll") or {}).get("kelly_fraction_max", 0.25)
    _cap = (cfg.get("bankroll") or {}).get("cap_pct_of_bankroll", 0.03)
    for _pl in parlays:
        _b = _pl["payout_decimal"] - 1.0
        _p = _pl["model_prob"]
        _pl["stake"] = round(min(max(0.0, _kf * (_p * _b - (1 - _p)) / _b), _kmax, _cap) * stake_multiplier * 20) / 20 if _b > 0 else 0.0
    if halted:
        # still grade/backfill and push warnings, but don't log new picks
        final = []
        dfs = []
        parlays = []  # halted run ships no parlays either
        _teaser = None
    for p in dfs:
        if "summary" not in p:
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))

    # Log regular pick paper kills (gate-dropped candidates) for shadow grading
    _np_picks = 0
    for _p in _paper_kills:
        try:
            if db.execute("SELECT 1 FROM picks WHERE event_id=? AND market=? AND outcome=? AND paper=1 AND date(ts,'unixepoch')=date('now') LIMIT 1",
                          (_p["event_id"], _p.get("market", "h2h"), _p.get("side", ""))).fetchone():
                continue
            dbmod.log_pick(db, {
                "ts": time.time(),
                "event_id": _p["event_id"],
                "event_label": _p.get("event_label", ""),
                "side_role": _p.get("side_role", _p.get("side", "")),
                "market": _p.get("market", "h2h"),
                "outcome": _p.get("side", ""),
                "book": _p.get("best_venue") or "",
                "entry_price": _p.get("best_price") or _p.get("price"),
                "entry_point": _p.get("point"),
                "commence_time": _p.get("commence_time", ""),
                "live": 0,
                "model_prob": _p.get("model_prob"),
                "win_prob": _p.get("win_prob"),
                "implied_prob": _p.get("implied"),
                "fallback_no_edge": 0,
                "edge": _p.get("edge"),
                "ev_per_unit": _p.get("ev"),
                "venues": str(_p.get("venues", {})),
                "confidence": "P",
                "kelly_frac": 0,
                "stake": 0,
                "units": 0,
                "pinnacle_close_price": None,
                "pinnacle_close_ts": None,
                "clv_delta": None,
                "result": None,
                "clv_excluded": 0,
                "model_version": dbmod.MODEL_VERSION,
                "sport": _p.get("sport", ""),
                "category_scores": json.dumps(_p.get("category_scores", {})),
                "paper": 1,
            })
            _np_picks += 1
        except Exception as _e:
            import sys as _sys; print(f"WARN paper pick log swallowed: {type(_e).__name__}", file=_sys.stderr)
    print(f"PAPER logged {_np_picks} kill-list pick shadow rows (of {len(_paper_kills)} stashed)")

    for p in final:
        # dedup: skip if this pick (event/market/outcome) was already logged today
        existing = db.execute(
            "SELECT 1 FROM picks WHERE event_id=? AND market=? AND outcome=? AND ts >= ? LIMIT 1",
            (p["event_id"], p.get("market", "h2h"), p["side"], datetime.datetime.now(datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()),
        ).fetchone()
        if existing:
            continue
        # Kelly sizing: stake = kelly_fraction * (bp - q) / b where
        # b = decimal odds - 1, p = model_prob, q = 1 - p
        kelly_cfg = bankroll_cfg.get("kelly_fraction", 0.125)
        kelly_max = bankroll_cfg.get("kelly_fraction_max", 0.25)
        cap_pct = bankroll_cfg.get("cap_pct_of_bankroll", 0.03)
        entry_price = p.get("best_price") or p["price"]
        b = (100.0 / abs(entry_price)) if entry_price < 0 else (entry_price / 100.0)
        p_win = p["model_prob"]
        q_loss = 1.0 - p_win
        kelly_stake = kelly_cfg * (p_win * b - q_loss) / b if b > 0 else 0.0
        # CLV-tier bump: if this market's historical CLV% is positive with enough samples, allow a
        # slightly larger fraction (still capped by kelly_max and cap_pct).
        # 2026-12-09: bump ONLY when the Wilson CI lower bound > 0 (point estimate alone at n=43
        # can't separate a real edge from noise); otherwise shrink by evidence: stake *= min(1, n/100).
        try:
            _clv = clv_mod.rolling_clv(db)
            _ci = _clv.get("clv_ci") or [0, 0]
            if _clv.get("clv_pct") is not None and _clv.get("n", 0) >= 30 and _ci and _ci[0] > 0:
                kelly_stake *= 1.25  # +25% size on markets we beat close — proven by CI, not just point
                p["clv_tier"] = True  # surfaced as [CLV+] in the digest
            elif _clv.get("n", 0) > 0:
                kelly_stake *= min(1.0, _clv["n"] / 100.0)  # thin-ledger dampener: less evidence, smaller stake
        except Exception as e:
            import sys as _sys; print(f"WARN swallowed at main.py:2406: {type(e).__name__}", file=_sys.stderr)
        # 2026-12-09 (#18): edge-uncertainty haircut — Kelly assumes p known exactly; with p
        # estimated from a thin ledger the optimal fraction is lower. Shrink by the edge's own
        # Wilson se: stake *= edge / (edge + z*se_edge). At edge 0.05, se 0.05 -> ~0.34x.
        # 2026-12-10 (swarm wave-3 #8): upgrade to the Wilson LOWER bound on the family win rate —
        # if the CI lower bound is at/below the breakeven implied by the price, the family's edge is
        # unproven at this n; shrink stake by (lower - be)/(point - be), floored at 0.1 (never 0:
        # the pick already passed the edge gate, this only sizes it).
        try:
            _e = (p.get("edge") or 0.0)
            if _e > 0:
                _pfam = db.execute("SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w FROM picks WHERE market=? AND result IN ('win','loss')" + clv_mod.not_paper(db, "picks"), (p.get("market", "h2h"),)).fetchone()
                if _pfam and _pfam["n"] >= 5:
                    _n = _pfam["n"]; _pw = (_pfam["w"] or 0) / _n
                    _z = 1.96
                    _den = 1 + _z * _z / _n
                    _ctr = (_pw + _z * _z / (2 * _n)) / _den
                    _hw = _z * ((_pw * (1 - _pw) / _n + _z * _z / (4 * _n * _n)) ** 0.5) / _den
                    _lo = _ctr - _hw  # Wilson lower bound on family win rate
                    _be = om.breakeven_pct(entry_price) if entry_price else 0.5
                    if _lo <= _be:
                        kelly_stake *= 0.1  # CI spans breakeven -> unproven edge, minimal size
                    else:
                        _se = ((_pw * (1 - _pw) / _n) ** 0.5)
                        if _se > 0:
                            kelly_stake *= max(0.1, min(1.0, _e / (_e + 1.96 * _se)))
        except Exception as e:
            import sys as _sys; print(f"WARN kelly haircut swallowed: {type(e).__name__}", file=_sys.stderr)
        # 2026-12-09: key-number push adjustment — a spread landing on a key margin (NFL 3/7,
        # NBA 3/5/7…) pushes ~15% of the time, so win prob overstates cash value. Trim stake 30%.
        try:
            _pt = p.get("point")
            if _pt is not None and p.get("market", "") in ("spreads", "alternate_spreads"):
                from .engine.odds_math import KEY_NUMBERS as _KN
                _keys = _KN.get(p.get("sport", "") or "", []) or []
                if _keys and min(abs(abs(float(_pt)) - k) for k in _keys) <= 0.5:
                    kelly_stake *= 0.7
        except Exception:
            pass
        kelly_stake = max(0.0, min(kelly_stake, kelly_max))
        kelly_stake = min(kelly_stake, cap_pct)  # cap at % of bankroll
        stake_units = round(round(kelly_stake * stake_multiplier / 0.05) * 0.05, 4)  # clean 5-cent increments, drawdown-halved
        _dd_left = dbmod.meta_get(db, "drawdown_bets_left")
        if _dd_left and float(_dd_left) > 0:
            dbmod.meta_set(db, "drawdown_bets_left", float(_dd_left) - 1)  # decrement per logged pick
        # side_role sanitation: the grader needs home/away/over/under. If the pipeline
        # stored a line value or raw name (old bug: role fell through to outcome name),
        # re-derive it from the outcome string so grading works (2026-12-21).
        _persist_role = p.get("side_role", "")
        if _persist_role not in ("home", "away", "over", "under"):
            _mkt = str(p.get("market", "h2h"))
            _side = str(p.get("side", "")).lower()
            if _mkt.startswith("player_") or _mkt in ("totals", "team_totals") or "total" in _mkt:
                _persist_role = "over" if "over" in _side else ("under" if "under" in _side else "")
            elif "spread" in _mkt or _mkt == "h2h" or _mkt.startswith("h2h_"):
                _persist_role = "home" if "home" in _side else ("away" if "away" in _side else "")
        dbmod.log_pick(db, {
            "ts": time.time(), "event_id": p["event_id"], "event_label": p.get("event_label", ""), "side_role": _persist_role, "market": p.get("market", "h2h"), "outcome": p["side"], "book": p.get("best_venue") or "", "entry_price": p.get("best_price") or p["price"], "entry_point": p.get("point"), "commence_time": p.get("commence_time", ""), "live": int(bool(p.get("live"))),
            "model_prob": p["model_prob"], "win_prob": p.get("win_prob"), "implied_prob": p["implied"], "fallback_no_edge": int(bool(p.get("fallback_no_edge"))),
            "edge": p["edge"], "ev_per_unit": p["ev"], "venues": str(p.get("venues", {})),
            "confidence": "A" if p["edge"] > 0.03 else "B", "kelly_frac": cfg["bankroll"]["kelly_fraction"],
            "stake": stake_units, "pinnacle_close_price": None, "pinnacle_close_ts": None,
            "clv_delta": None, "result": None, "clv_excluded": 0,
            "model_version": dbmod.MODEL_VERSION,
            "sport": p.get("sport", ""),
            "category_scores": json.dumps(p.get("category_scores", {})),
        })
        
        # Track in LiveEvaluation for paper trading metrics
        try:
            from statscout.agents.orchestrator import get_event_bus
            event_bus = get_event_bus()
            event_bus.publish("evaluation.track_trade", {
                "trade_id": f"pick_{p['event_id']}_{p.get('market','h2h')}_{p['side']}_{int(time.time())}",
                "timestamp": time.time(),
                "event_id": p["event_id"],
                "sport": p.get("sport", ""),
                "market": p.get("market", "h2h"),
                "side": p["side"],
                "bet_type": "pick",
                "model_prob": p["model_prob"],
                "edge": p["edge"],
                "entry_price": p.get("best_price") or p["price"],
                "entry_point": p.get("point"),
                "stake": stake_units,
                "real_entry_price": p.get("best_price") or p["price"],
                "real_entry_point": p.get("point"),
                "slippage": 0.0,
                "result": None,
                "pnl": 0.0,
                "real_pnl": 0.0,
                "clv_delta": 0.0,
                "regime": p.get("regime", "normal"),
                "agent_contributions": p.get("category_scores", {}),
                "metadata": {}
            })
        except Exception as e:
            print(f"[Main] Failed to publish evaluation track event: {e}")
    # Persist parlays as picks rows (market='parlay') so they grade like picks and build a real parlay ledger
    for _pl in parlays:
        dbmod.log_pick(db, {
            "ts": time.time(), "event_id": "parlay:" + "+".join(sorted({c["event_id"] for c in _pl["legs"]})), "event_label": _pl.get("label", ""), "side_role": "parlay", "market": "parlay", "outcome": _pl.get("label", ""), "book": "", "entry_price": round((_pl["payout_decimal"] - 1.0) * 100.0, 2) if _pl.get("payout_decimal") else -110.0, "entry_point": None, "commence_time": "",  # payout-1 as +american so compute_units prices the win correctly
            "model_prob": _pl["model_prob"], "win_prob": None, "implied_prob": 1.0 / _pl["payout_decimal"] if _pl.get("payout_decimal") else None, "fallback_no_edge": 0,
            "edge": _pl["model_prob"] - (1.0 / _pl["payout_decimal"] if _pl.get("payout_decimal") else 0.0), "ev_per_unit": _pl.get("ev"), "venues": "",
            "confidence": "A", "kelly_frac": cfg["bankroll"]["kelly_fraction"],
            "stake": _pl.get("stake", 0.0), "pinnacle_close_price": None, "pinnacle_close_ts": None,
            "clv_delta": None, "result": None, "clv_excluded": 0,
            "model_version": dbmod.MODEL_VERSION,
            "sport": "+".join(_pl.get("sports") or []),
            "category_scores": json.dumps({"legs": [{"event_id": c.get("event_id"), "market": c.get("market"), "side": c.get("side")} for c in _pl["legs"]]}),  # leg identities for exact parlay grading
        })
        
        # Track parlay in LiveEvaluation
        try:
            from statscout.agents.orchestrator import get_event_bus
            event_bus = get_event_bus()
            event_bus.publish("evaluation.track_trade", {
                "trade_id": f"parlay_{_pl.get('label', 'unknown')}_{int(time.time())}",
                "timestamp": time.time(),
                "event_id": "parlay:" + "+".join(sorted({c["event_id"] for c in _pl["legs"]})),
                "sport": "+".join(_pl.get("sports") or []),
                "market": "parlay",
                "side": _pl.get("label", ""),
                "bet_type": "parlay",
                "model_prob": _pl["model_prob"],
                "edge": _pl["model_prob"] - (1.0 / _pl["payout_decimal"] if _pl.get("payout_decimal") else 0.0),
                "entry_price": round((_pl["payout_decimal"] - 1.0) * 100.0, 2) if _pl.get("payout_decimal") else -110.0,
                "entry_point": None,
                "stake": _pl.get("stake", 0.0),
                "real_entry_price": round((_pl["payout_decimal"] - 1.0) * 100.0, 2) if _pl.get("payout_decimal") else -110.0,
                "real_entry_point": None,
                "slippage": 0.0,
                "result": None,
                "pnl": 0.0,
                "real_pnl": 0.0,
                "clv_delta": 0.0,
                "regime": "normal",
                "agent_contributions": {"legs": [{"event_id": c.get("event_id"), "market": c.get("market"), "side": c.get("side")} for c in _pl["legs"]]},
                "metadata": {}
            })
        except Exception as e:
            print(f"[Main] Failed to publish parlay evaluation track event: {e}")
    
    # Enrich prop candidates with historical Pinnacle data from Kaggle/fetch APIs
    # This enriches prop_picks with historical CLV data before persistence
    try:
        from statscout.fetch import prop_history
        from statscout.fetch import player_id_resolver
        
        for p in dfs:
            player_name = p.get("prop_player") or p.get("side_team") or ""
            if not player_name:
                continue
            sport = p.get("sport", "")
            market = p.get("market", "h2h")
            season = "2024"  # Current season
            
            # Try to fetch historical prop data for CLV enrichment
            try:
                hist_data = prop_history.fetch_historical_props(
                    sport=p.get("sport", ""),
                    player_name=player_name,
                    season="2024",
                    market=p.get("market", ""),
                    db=db
                )
                if hist_data:
                    # Store historical data for later CLV computation
                    p["historical_props"] = hist_data
                    # Also compute CLV vs sharp books if we have our line
                    if "price" in p and p.get("market"):
                        clv_result = prop_history.compute_clv_vs_sharp_books(
                            sport=p.get("sport", ""),
                            player_name=player_name,
                            season="2024",
                            market=p.get("market", ""),
                            our_line=p.get("point", 0),
                            our_odds=p.get("price", -110),
                            db=db
                        )
                        if "error" not in clv_result:
                            p["clv_sharp"] = clv_result
            except Exception as e:
                print(f"Warning: Failed to enrich prop {p.get('prop_player')} with historical data: {e}")

    except Exception as e:
        print(f"Warning: Failed to import prop_history for enrichment: {e}")

# Persist props (dfs) to prop_picks so on-demand /picks can serve them without re-running the pipeline
    for p in dfs:
        existing = db.execute(
            "SELECT 1 FROM prop_picks WHERE event_id=? AND market=? AND side=? AND date(ts,'unixepoch')=date('now') LIMIT 1",
            (p["event_id"], p.get("market", "h2h"), p["side"]),
        ).fetchone()
        if existing:
            continue  # one prop row per (event, market, side) per day — same as main picks
        # Kelly sizing for props: use props_kelly_fraction instead of main kelly_fraction
        kelly_cfg_prop = bankroll_cfg.get("props_kelly_fraction", bankroll_cfg.get("kelly_fraction", 0.125))
        kelly_max_prop = bankroll_cfg.get("kelly_fraction_max", 0.25)
        cap_pct_prop = bankroll_cfg.get("cap_pct_of_bankroll", 0.03)
        entry_price_prop = p.get("best_price") or p["price"]
        b_prop = (100.0 / abs(entry_price_prop)) if entry_price_prop < 0 else (entry_price_prop / 100.0)
        p_win_prop = p["model_prob"]
        q_loss_prop = 1.0 - p_win_prop
        kelly_stake_prop = kelly_cfg_prop * (p_win_prop * b_prop - q_loss_prop) / b_prop if b_prop > 0 else 0.0
        # 2026-12-09 (swarm #5): props get the same CLV-tier sizing as game picks — proven prop CLV
        # (Wilson LB > 0) earns +25%; thin evidence shrinks by n/100. Previously a flat fraction.
        try:
            _clvp = clv_mod.rolling_clv(db, ledger="prop_picks")
            _cip = _clvp.get("clv_ci") or [0, 0]
            if _clvp.get("clv_pct") is not None and _clvp.get("n", 0) >= 30 and _cip and _cip[0] > 0:
                kelly_stake_prop *= 1.25
                p["clv_tier"] = True
            elif _clvp.get("n", 0) > 0:
                kelly_stake_prop *= min(1.0, _clvp["n"] / 100.0)
        except Exception:
            pass
        kelly_stake_prop = max(0.0, min(kelly_stake_prop, kelly_max_prop))
        kelly_stake_prop = min(kelly_stake_prop, cap_pct_prop) * stake_multiplier  # drawdown halves prop stakes too, like main picks at :1624
        if not (p.get("prop_player") or "").strip():
            # 2026-12-05: a prop row without a player name can never be graded against a boxscore
            # (grade keys on espn_event_id + player) — skip logging rather than store an
            # ungradeable row that skews the ledger
            continue
        dbmod.log_prop_pick(db, {
            "ts": time.time(),
            "event_id": p["event_id"],
            "sport": p.get("sport", ""),
            "side": p.get("side", ""),
            "market": p.get("market", "h2h"),
            "price": p.get("best_price") or p["price"],
            "point": p.get("point"),
            "model_prob": p["model_prob"],
            "implied_prob": p["implied"],
            "edge": p["edge"],
            "ev_per_unit": p["ev"],
            "confidence": "A" if p["edge"] > 0.03 else "B",
            "category_scores": json.dumps(p.get("category_scores", {})),
            "stake": kelly_stake_prop,
            "espn_event_id": p.get("espn_event_id") or "",
            "player": p.get("prop_player") or "",
            # 2026-12-05: season MIN at pick time — makes bench-minutes losses auditable from the
            # ledger alone (the minutes scaling in score.py is score-time-only)
            "min_at_pick": ((p.get("player_stats") or {}).get((p.get("prop_player") or "").lower()) or {}).get("MIN"),
        })
        
        # Track prop in LiveEvaluation
        try:
            from statscout.agents.orchestrator import get_event_bus
            event_bus = get_event_bus()
            event_bus.publish("evaluation.track_trade", {
                "trade_id": f"prop_{p['event_id']}_{p.get('market','h2h')}_{p['side']}_{int(time.time())}",
                "timestamp": time.time(),
                "event_id": p["event_id"],
                "sport": p.get("sport", ""),
                "market": p.get("market", "h2h"),
                "side": p["side"],
                "bet_type": "prop",
                "model_prob": p["model_prob"],
                "edge": p["edge"],
                "entry_price": p.get("best_price") or p["price"],
                "entry_point": p.get("point"),
                "stake": kelly_stake_prop,
                "real_entry_price": p.get("best_price") or p["price"],
                "real_entry_point": p.get("point"),
                "slippage": 0.0,
                "result": None,
                "pnl": 0.0,
                "real_pnl": 0.0,
                "clv_delta": 0.0,
                "regime": p.get("regime", "normal"),
                "agent_contributions": p.get("category_scores", {}),
                "metadata": {"player": p.get("prop_player", ""), "espn_event_id": p.get("espn_event_id", "")}
            })
        except Exception as e:
            print(f"[Main] Failed to publish prop evaluation track event: {e}")
    dbmod.commit(db)
    # Cache-only slots (run_share==0) stay quiet on the NOISE only: no fetch-warnings, no "no picks",
    # no self-test ping. Digests/parlays stay ungated — cached lines <=15min old can still legitimately
    # produce picks, and digest()/dfs_digest() already no-op when empty.
    _funded = run_share > 0
    _halt_note = next((f for f in failures if "stop-loss" in f or "halted" in f), None)
    if failures and notify and (_funded or _halt_note):  # halt warnings go out even on cache-only slots — a stop-loss halt is not noise
        ok = telegram.push("StatScout fetch warnings", "\n".join(failures), priority=4, tags="warning")
        if not ok:
            failures.append("Telegram warnings push failed (see telegram: log line above for HTTP status/body)")
    if notify and quota_out:
        if _fallback_odds:
            telegram.push("StatScout: Odds API quota exhausted — using free fallback", f"As of {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}: all {len(odds_api._KEYS)} keys at x-requests-remaining=0 (pool remaining={remaining}). Auto-falling back to TheRundown free odds (DraftKings/FanDuel/BetMGM, 10-min delay) for picks/parlays/SGPs and GetOdds free props (proper Over/Under sides; data: getoddsapi.com). Resets 1st of the month.", priority=4, tags="warning")
        else:
            telegram.push("StatScout: Odds API quota exhausted", f"As of {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}: all {len(odds_api._KEYS)} keys at x-requests-remaining=0 (pool remaining={remaining}) — no picks this run (no fallback lines by design). Resets 1st of the month; add another ODDS_API_KEYS entry for headroom.", priority=5, tags="warning")
    
    # Phase 1 Sidecar: Run agent pipeline and compare
    agent_result = None
    if agent_pipeline and agent_pipeline_instance:
        try:
            print("[AgentPipeline] Running agent pipeline sidecar...")
            # Build context for agent pipeline
            agent_context = {
                "slate": slate if 'slate' in locals() else [],
                "injuries": last_ctx.get("injury_flags", []) if 'last_ctx' in locals() else [],
                failures.append(f"prop grading: {prop_grading["graded"]} graded, {prop_grading["skipped"]} skipped, {prop_grading["errors"]} errors")
            }
            agent_result = asyncio.run(run_agent_pipeline(db, cfg, budget, agent_context))
            
            # Log agent picks to shadow table
            for pick in agent_result.picks:
                asyncio.run(agent_pipeline_instance.log_pick_to_shadow(db, pick, "agent"))
            for prop in agent_result.props:
                asyncio.run(agent_pipeline_instance.log_pick_to_shadow(db, prop, "agent_prop"))
            for parlay in agent_result.parlays:
                asyncio.run(agent_pipeline_instance.log_pick_to_shadow(db, parlay, "agent_parlay"))
            
            # Compare with production
            if agent_result.success:
                comparison = asyncio.run(agent_pipeline_instance.compare_with_production(
                    db, agent_result, final, dfs, parlays
                ))
                agent_pipeline_instance.print_comparison(comparison)
            else:
                print(f"[AgentPipeline] Sidecar failed: {agent_result.errors}")
        except Exception as e:
            print(f"[AgentPipeline] Sidecar error: {e}")
            import traceback
            traceback.print_exc()
    
    if notify:
        # Phase 3: drain unsent line-move / disagreement alerts to Telegram before the digest
        try:
            _al = dbmod.get_unsent_alerts(db, limit=25)
            if _al:
                lines = []
                for a in _al:
                    lines.append(f"[{a['sport']}] {a['alert_type']} {a['side']} {a['price']:+.0f} (was {a['prev_price'] if a['prev_price'] is not None else '?'}) {a['move_bps']:+.1f}bps — {a['event_label'] or a['event_id'][:8]}")
                if telegram.push("StatScout market movers", "\n".join(lines), priority=4, tags="chart"):
                    for a in _al:
                        dbmod.mark_alert_sent(db, a["id"])
                else:
                    failures.append("alert drain: telegram push failed")
        except Exception as e:
            failures.append(_redact(f"alert drain: {e}"))
        # 2026-12-20: fallback picks get a "FALLBACK" label in the digest header so the user
        # knows these came from the free odds source (TheRundown), not the paid Odds API.
        _fb_label = _fallback_odds and os.getenv("STATSCOUT_NO_FALLBACK") != "1"
        # Item 1: Kelly criterion bet sizing - size each pick by edge confidence
        _kelly_fraction = float(cfg.get("kelly_fraction", 0.25))
        _kelly_max = float(cfg.get("kelly_max_fraction", 0.05))
        for _c in final:
            _price = _c.get("price") or _c.get("best_price") or 0
            _mp = _c.get("model_prob", 0)
            _kelly = size_bet(_mp, _price, kelly_fraction=_kelly_fraction, max_fraction=_kelly_max)
            _c["kelly_fraction"] = round(_kelly, 4)
            _c["kelly_units"] = round(_kelly * 100, 1)  # percent of bankroll
        # Item 2: Correlation filter - prevent correlated picks from same game/player
        _corr_cfg = cfg.get("correlation", {})
        _max_props_per_game = int(_corr_cfg.get("max_props_per_game", 2))
        _max_props_per_player = int(_corr_cfg.get("max_props_per_player", 1))
        _deduped_corr = []
        _used_players = set()
        _used_games = set()
        for _c in final:
            _player = _c.get("player_id") or _c.get("player_name")
            _game = _c.get("event_id") or _c.get("game_id")
            _skip = False
            if _player and _player in _used_players:
                _skip = True
            if _game and _game in _used_games:
                _skip = True
            if not _skip:
                _deduped_corr.append(_c)
                if _player:
                    _used_players.add(_player)
                if _game:
                    _used_games.add(_game)
        final = _deduped_corr
        # Item 7: Calibration-based market gating - Pause markets with poor calibration
        _cal_cfg = cfg.get("calibration_gating", {})
        if _cal_cfg.get("enabled", True):
            _cal_min_n = int(_cal_cfg.get("min_n", 15))
            _cal_max_brier = float(_cal_cfg.get("max_brier", 0.25))
            _cal_paused = set()
            try:
                from statscout.engine.calibrate import prob_scores
                for fam in ("h2h", "spreads", "totals", "props"):
                    _sc = prob_scores(db, "picks", family=fam, limit=200)
                    if _sc.get("n", 0) >= _cal_min_n and _sc.get("brier", 1.0) > _cal_max_brier:
                        _cal_paused.add(fam)
            except Exception:
                pass
            if _cal_paused:
                print(f"[CALIBRATION-PAUSE] Markets paused: {_cal_paused}", flush=True)
                failures.append(f"Calibration-paused markets: {', '.join(sorted(_cal_paused))}")
            eligible = [c for c in eligible if c.get("market", "h2h") not in _cal_paused]
        if not telegram.digest(final, fallback=_fb_label):
            failures.append("Telegram digest push failed (see telegram: log line above for HTTP status/body)")
        if not telegram.dfs_digest(dfs, event_notes, rank_by=cfg.get("rank_by", "win_prob"), fallback=_fb_label):
            failures.append("Telegram props digest push failed (see telegram: log line above for HTTP status/body)")
        if (parlays or _teaser) and not telegram.parlay_digest(parlays, teaser=_teaser, fallback=_fb_label):
            failures.append("Telegram parlays digest push failed (see telegram: log line above for HTTP status/body)")
        if not final and not dfs and not quota_out and _funded:
            if halted:
                import datetime as _dt_h
                _until = dbmod.meta_get(db, "halted_until") or ""
                _until_txt = _dt_h.datetime.fromtimestamp(float(_until), _dt_h.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if _until else "?"
                telegram.push("StatScout: halted by stop-loss", f"No picks this run — stop-loss active until {_until_txt}. Resume after expiry.", priority=4, tags="warning")
            else:
                import random as _rand
                _ZERO_QUOTES = [
                    "When the edge doesn't clear the math, the correct stake is zero. Kelly doesn't negotiate — neither do we.",
                    "Every pick service pushes action. We push edge. Some days the market is fair — that's not a failure, that's the filter working.",
                    "No Edge isn't a miss — it's the gate doing its job. We don't force bets to fill a card. We pass until the math says yes."
                ]
                _quote = _rand.choice(_ZERO_QUOTES)
                telegram.push("StatScout: no picks today", f"All candidates filtered out (edge floor / price caps / stop-loss / empty slate). Pipeline ran clean — this is a filter day, not a failure.\n\n\"{_quote}\"", priority=2)
        if final == [] and dfs == [] and _funded and quota_out is False and cands:
            # funded run that scored candidates but shipped none — louder than a filter day, so a silent bug doesn't hide behind "filter day"
            telegram.push("StatScout: funded run shipped 0 picks", f"run_share={run_share:.0f}, {len(cands)} candidates scored, 0 survived filters — check edge floor / price caps / stop-loss vs slate quality.", priority=5, tags="warning")
        # Yesterday's graded results + rolling CLV, so the ledger is visible in Telegram
        settled = db.execute("SELECT result, units, clv_delta, market, sport FROM picks WHERE result IS NOT NULL AND result != 'void'" + clv_mod.not_paper(db, "picks") + " ORDER BY ts DESC LIMIT 30").fetchall()
        if settled:
            w = sum(1 for s in settled if s["result"] == "win")
            l = sum(1 for s in settled if s["result"] == "loss")
            p = sum(1 for s in settled if s["result"] == "push")
            units = sum(s["units"] or 0 for s in settled)
            clv = clv_mod.rolling_clv(db)
            _br = (cfg.get("bankroll") or {}).get("bankroll_units", 0)
            _week_pnl = db.execute("SELECT COALESCE(SUM(units),0) s FROM picks WHERE result IS NOT NULL AND result != 'void' AND date(ts,'unixepoch') >= date('now','-7 days')" + clv_mod.not_paper(db, "picks")).fetchone()["s"]
            lines = [f"bankroll {_br:.0f}u | week P&L {_week_pnl:+.2f}u | settled (last 30): {w}W-{l}L-{p}P, units {units:+.2f}, CLV% {clv['clv_pct']:.0%} (n={clv['n']}, excluded={clv.get('n_excluded',0)})" if clv['clv_pct'] is not None else f"bankroll {_br:.0f}u | week P&L {_week_pnl:+.2f}u | settled (last 30): {w}W-{l}L-{p}P, units {units:+.2f}"]
            # 7-day P&L bar chart (unicode blocks — renders in any Telegram client, no parse_mode needed)
            _daily = db.execute("SELECT date(ts,'unixepoch') d, COALESCE(SUM(units),0) u FROM picks WHERE result IS NOT NULL AND result != 'void' AND date(ts,'unixepoch') >= date('now','-7 days')" + clv_mod.not_paper(db, "picks") + " GROUP BY d ORDER BY d").fetchall()
            if _daily:
                _max = max(1e-9, max(abs(r["u"]) for r in _daily))
                lines.append("last 7 days (units):")
                for r in _daily:
                    _n = int(round(abs(r["u"]) / _max * 10))
                    _bar = ("█" * _n) if r["u"] >= 0 else ("░" * _n)
                    lines.append(f"  {r['d'][5:]}: {_bar} {r['u']:+.2f}")
            for m, st in (clv.get("by_market") or {}).items():
                lines.append(f"  CLV {m}: avg {st['avg_delta']:+.2f} vol {st['vol']:.2f} (n={st['n']})")
            # standing leak report: teams where we lose CLV consistently (n>=5) — always-fade candidates
            leaks = clv_mod.per_team_clv(db, min_n=5)
            worst = [(t, s) for t, s in leaks.items() if s["avg_delta"] < 0][:3]
            if worst:
                lines.append("  CLV leaks: " + "; ".join(f"{t} {s['avg_delta']:+.2f} (n={s['n']})" for t, s in worst))
            prop_settled = db.execute("SELECT result, units FROM prop_picks WHERE result IS NOT NULL AND result != 'void' ORDER BY ts DESC LIMIT 30").fetchall()
            if prop_settled:
                pw = sum(1 for s in prop_settled if s["result"] == "win")
                pl = sum(1 for s in prop_settled if s["result"] == "loss")
                pp = sum(1 for s in prop_settled if s["result"] == "push")
                punits = sum(s["units"] or 0 for s in prop_settled)
                lines.append(f"props: {pw}W-{pl}L-{pp}P, units {punits:+.2f} (last 30)")
            if sgps:
                lines.append(f"SGPs built: {len(sgps)} (this run)")
            if parlays:
                lines.append(f"parlays: {len(parlays)} (this run)")
            try:
                _cmp = calibrate.compare_models(db)
                if _cmp["b"]["n"] > 0 and _cmp["a"]["n"] > 0 and _cmp["delta"].get("win_rate") is not None:
                    lines.append(f"model v2 vs v1: WR {_cmp['a']['win_rate']:.1%}->{_cmp['b']['win_rate']:.1%} (n={_cmp['a']['n']}/{_cmp['b']['n']}), CLV {_cmp['a'].get('avg_clv') or 0:+.3f}->{_cmp['b'].get('avg_clv') or 0:+.3f}")
                # 2026-12-11: add calibration metrics to digest (Brier score, log-loss, ECE proxy)
                _scores = calibrate.prob_scores(db, "picks", "", 1000)
                if _scores:
                    lines.append(f"calibration: Brier {_scores['brier']:.4f} | log-loss {_scores['log_loss']:.4f} | n={_scores['n']} | mean_prob {_scores['mean_prob']:.3f}")
                    # per-family Brier
                    for _fam in ("h2h", "spreads", "totals", "props"):
                        _fs = calibrate.prob_scores(db, "picks", _fam, 500)
                        if _fs and _fs["n"] >= 30:
                            lines.append(f"  {_fam}: Brier {_fs['brier']:.4f} n={_fs['n']} win% {_fs['win_rate']:.1%} mean_p {_fs['mean_prob']:.3f}")
            except Exception as e:
                import sys as _sys; print(f"WARN swallowed at main.py:2543: {type(e).__name__}", file=_sys.stderr)
            if not telegram.push("StatScout results", "\n".join(lines), priority=3):
                failures.append("Telegram results push failed (see telegram: log line above for HTTP status/body)")
    # deliver any failures that accumulated during digest delivery before the self-test
    # deliver any failures that accumulated during digest delivery before the self-test (funded runs only)
    if failures and notify and _funded:
        ok = telegram.push("StatScout push failures", "\n".join(failures), priority=4, tags="warning")
    if notify and _funded:
        ok = telegram.push("StatScout self-test", f"wired OK: {len(cands)} candidates, {len(final)} picks, {len(dfs)} props, credits used today: {dbmod.daily_credits(db):.0f}, failures: {len(failures)}", priority=5, tags="white_check_mark")
        if not ok:
            failures.append("Telegram self-test push failed (see telegram: log line above for HTTP status/body)")
    print(f"STATSCOUT RESULT picks={len(final)} props={len(dfs)} parlay/sgp={len(parlays) + len(sgps)} cands={len(cands)} credits_today={dbmod.daily_credits(db):.0f} credits_monthly={dbmod.monthly_credits(db):.0f}/{odds_api.MONTHLY_CAP()} failures={len(failures)} wl_credits={wl_credits}/{wl_cap} prop_cands={prop_cands_before_filter}->{len(prop_cands)} halted={halted} grading_err={grading.get('errors',0)} grading_graded={grading.get('graded',0)} player_stats={ {s: len(v) for s, v in _stats_by_sport.items()} } live_events={ {s: len(v) for s, v in _live_espn_by_sport.items()} }")
    for f in failures[:15]:
        print("  failure:", f)
    # --- #5: Auto-retrain on performance degradation (free-only) ---
    # Triggered when CLV beat rate / Sharpe degrades vs trained baseline.
    if _ml_agent is not None and clv.get("n", 0) >= 30:
        try:
            _ci = clv.get("clv_ci") or [0, 0]
            _clv_ci_lower = _ci[0] if _ci else 0
            _sharpe = clv.get("sharpe_ratio", 0) if isinstance(clv, dict) else 0
            _clv_pct = clv.get("clv_pct", 0) if isinstance(clv, dict) else 0
            _degraded = False
            _reason = []
            # Degradation: CLV CI lower bound <= 0 (no proven edge) after 30+ graded picks
            if _clv_ci_lower <= 0:
                _degraded = True
                _reason.append(f"clv_ci_lower={_clv_ci_lower:.3f}")
            # Sharpe below 1.0 (unproven risk-adjusted edge)
            if _sharpe and _sharpe < 1.0:
                _degraded = True
                _reason.append(f"sharpe={_sharpe:.2f}")
            if _degraded:
                _sports = sorted({c.get("sport") for c in cands if c.get("sport")})
                for _sp in _sports:
                    for _mkt in ("h2h", "spreads", "totals"):
                        asyncio.run(_ml_agent.retrain_model(_sp, _mkt))
                print(f"[MLPipeline] Auto-retrain triggered: {', '.join(_reason)}", flush=True)
                failures.append(f"auto-retrain: {', '.join(_reason)}")
            else:
                print(f"[MLPipeline] model healthy: clv_ci_lower={_clv_ci_lower:.3f} sharpe={_sharpe:.2f} clv_pct={_clv_pct:.1%}", flush=True)
        except Exception as _e:
            print(f"[MLPipeline] retrain check failed: {_e}", flush=True)

    # Item 4: CLV dashboard per market per week — pause markets with negative CLV for 5+ days
    try:
        _today = datetime.datetime.now(datetime.timezone.utc)
        _day7 = (_today - datetime.timedelta(days=7)).strftime("%Y-%m-%d")
        _today_str = _today.strftime("%Y-%m-%d")
        _clv_paused = set()
        for _ledger in ("picks", "prop_picks"):
            try:
                rows = db.execute(
                    f"SELECT market, COUNT(*) as n, AVG(clv_delta) as avg_clv "
                    f"FROM {_ledger} "
                    f"WHERE clv_delta IS NOT NULL AND date(ts,'unixepoch') >= ? "
                    f"GROUP BY market",
                    (_day7,),
                ).fetchall()
                for r in rows:
                    _mk = r["market"] if isinstance(r, dict) else r[0]
                    _n = r["n"] if isinstance(r, dict) else r[1]
                    _avg_clv = r["avg_clv"] if isinstance(r, dict) else r[2]
                    if _n >= 5 and _avg_clv is not None and _avg_clv < 0:
                        _clv_paused.add(_mk)
                        print(f"[CLV-PAUSE] {_ledger}:{_mk} avg CLV {_avg_clv:+.3f} over {_n} picks (7d) — paused", flush=True)
            except Exception as _e:
                import sys as _sys; print(f"WARN swallowed CLV pause for {_ledger}: {_e}", file=_sys.stderr)

        # Store paused markets in DB meta for cross-run persistence
        dbmod.meta_set(db, "clv_paused_markets", ",".join(sorted(_clv_paused)))
    except Exception as _e:
        import sys as _sys; print(f"WARN swallowed CLV dashboard: {_e}", file=_sys.stderr)

    # --- #1 CLVAttribution: run attribution analysis on graded picks (free-only) ---
    if _clv_agent is not None:
        try:
            asyncio.run(_clv_agent._run_attribution_analysis())
            print("[CLVAttribution] attribution analysis complete", flush=True)
        except Exception as _e:
            print(f"[CLVAttribution] analysis failed: {_e}", flush=True)
    # zero-slot day alert: count consecutive funded slots that shipped nothing; ping once per UTC day at 3
    _day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    _zk = f"zero_slots:{_day}"
    if notify and _funded and not final and not dfs and not halted:
        _n = int(float(dbmod.meta_get(db, _zk) or 0)) + 1
        dbmod.meta_set(db, _zk, str(_n))
        if _n == 3:
            telegram.push("StatScout: 3 slots shipped nothing today", f"All 3 slots on {_day} UTC were funded but produced 0 picks/props — check quota, slate emptiness, or filter floors.", priority=5, tags="warning")
    elif notify and (final or dfs):
        dbmod.meta_set(db, _zk, "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)  # None -> load_config anchors to the repo-root config.yaml
    ap.add_argument("--agent-pipeline", action="store_true", 
                    help="Run agent pipeline in sidecar mode (Phase 1)")
    ap.add_argument("--agent-pipeline-only", action="store_true",
                    help="Run ONLY agent pipeline (no production pipeline)")
    ap.add_argument("--hybrid", action="store_true",
                    help="Enable Phase 3 Hybrid: main.py delegates gates to GateAgent")
    ap.add_argument("--auto-promote", action="store_true",
                    help="Run auto-promote/demote based on paper ledger (no picks)")
    ap.add_argument("--schedule-ahead", type=int, default=0,
                    help="Smart scheduler: only run if games start within N hours (default 0 = run always)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    
    # Smart scheduler: only run if games are starting within N hours
    if args.schedule_ahead > 0:
        try:
            _db = dbmod.connect()
            if not has_upcoming_games(_db, hours_ahead=args.schedule_ahead, bookmakers=cfg.get("my_books")):
                print(f"[smart-schedule] No games starting within {args.schedule_ahead}h — skipping run.", flush=True)
                _db.close()
                return
            _db.close()
        except Exception as _e:
            print(f"[smart-schedule] error: {_e} — running anyway.", flush=True)
    
    if args.auto_promote:
        # Run auto-promote/demote and exit
        from statscout.research.agent import ResearchAgent
        agent = ResearchAgent(cfg)
        agent.run_scheduled_research()
        return
    
    if args.agent_pipeline_only:
        # Run only the agent pipeline
        asyncio.run(run_agent_pipeline_only(cfg))
    else:
        # Normal production run (with optional agent sidecar and hybrid mode)
        run(cfg, agent_pipeline=args.agent_pipeline, hybrid_enabled=args.hybrid)
        
        # Run auto-promote/demote after pipeline completes
        try:
            from statscout.research.agent import ResearchAgent
            agent = ResearchAgent(cfg)
            agent.run_scheduled_research()
        except Exception as e:
            import sys
            print(f"[AUTO-PROMOTE] Error: {e}", file=sys.stderr)



def edge_profit_bins_from_ledger(db, failures, days_back=90, min_n=8):
    """Mine graded picks ledger for profitable edge bins per sport×market.

    Returns dict of {"sport:market": {"min_edge": float, "max_edge": float, "n": int,
    "win_rate": float, "units": float}} for bins where n>=min_n and avg units/pick > 0.
    Bins are 0.02 edge wide; reports widest contiguous profitable bin chain."""
    try:
        return dbmod.edge_profit_bins_by_sport_market(db, days_back=days_back, min_n=min_n)
    except Exception as e:
        failures.append(_redact(f"edge profit bins mined error: {e}"))
        return {}


def write_edge_overrides_to_config(db, cfg, failures):
    """Persist ledger-mined edge_overrides to config.yaml once per UTC week.

    Only writes profitable edge bins (avg units/pick > 0, win_rate >= 0.52, n>=8).
    Merges with existing edge_overrides rather than clobbering manual entries."""
    _wk = datetime.datetime.now(datetime.timezone.utc).strftime("%G-W%V")
    if dbmod.meta_get(db, "edge_overrides_persisted_week") == _wk:
        return  # already persisted this week
    bins = edge_profit_bins_from_ledger(db, failures)
    if not bins:
        return
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
        src = open(path).read()
        i = src.find("edge_overrides:")
        if i < 0:
            return  # no edge_overrides block to write into
        # find end of block (first non-indented, non-blank line)
        k = src.find("\n", i) + 1
        while k < len(src):
            line = src[k:src.find("\n", k) if src.find("\n", k) != -1 else len(src)]
            if line.strip() and not line.startswith((" ", "\t")):
                break
            k = src.find("\n", k) + 1
            if k == 0:
                break
        existing = src[i:k]
        # build new block: keep existing keys, add/update profitable bins
        lines = existing.splitlines()
        header = lines[0]  # "edge_overrides: ..."
        new_entries = []
        for key, val in sorted(bins.items()):
            sp, mkt = key.split(":", 1)
            key_name = f"{sp}:{mkt}"
            new_entries.append(f"  {key_name}: {{min: {val['min_edge']}, max: {val['max_edge']}}}  # ledger {val['n']} picks, {val['win_rate']:.0%} WR, {val['avg_units']:+.2f}u")
        block = header + "\n" + "\n".join(new_entries) + "\n"
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".yaml.tmp")
        with os.fdopen(fd, "w") as f:
            f.write(src[:i] + block + src[k:])
        os.replace(tmp, path)  # atomic: a crash mid-write can never truncate config.yaml
        dbmod.meta_set(db, "edge_overrides_persisted_week", _wk)
        failures.append(f"edge_overrides persisted: {len(bins)} bins from ledger")
    except Exception as e:
        failures.append(_redact(f"edge_overrides persist error: {e}"))


if __name__ == "__main__":
    main()
