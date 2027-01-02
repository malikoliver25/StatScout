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
import uuid
from datetime import date, timedelta
from typing import Dict
# Ensure ESPN athlete fetches bail after 30 min so GitHub Actions runners don't hang forever.
# fetchers read this at call time with default "0" (disabled); set early before any fetch module imports.
os.environ.setdefault("STATSCOUT_FETCH_DEADLINE", str(float(time.time()) + 30 * 60))
import yaml
from . import db as dbmod
from .fetch import odds as odds_api
from .fetch import espn, context
from .fetch import schedule as schedule_mod
from .engine import score, picks as picks_mod, clv as clv_mod, validate, calibrate, glicko2, game_results
from statscout.engine.calibrate import prob_scores
from .engine import odds_math as om
from .engine.platt import calibrate as platt_calibrate
from .notify import telegram
from .kelly_sizing import kelly_fraction, decimal_odds_from_american, size_bet, size_bet_edge_uncertainty
from statscout.engine.mc_simulate import (
    gate_monte_carlo as _mc_gate,
    gate_parlay_monte_carlo as _mc_gate_parlay,
    kelly_from_mc as _kelly_from_mc,
    price_moved_against as _price_moved_against,
    simulate_single_pick as _mc_simulate_single,
    apply_correlation as _mc_apply_correlation,
    # Context-aware Monte Carlo (injuries, weather, news, live game state)
    gate_contextual_monte_carlo as _mc_gate_ctx,
    gate_contextual_parlay_monte_carlo as _mc_gate_ctx_parlay,
    simulate_contextual_pick as _mc_simulate_ctx,
    contextual_win_prob as _ctx_win_prob,
    elapsed_fraction as _ctx_elapsed_fraction,
    sharp_book_lag_gate as _sharp_book_lag_gate,
)
from . import llm
from .fetch import news_llm
from .fetch import odds as odds_api

from statscout.config_models import StatscoutConfig
from .winrate_dashboard import generate as winrate_report

# Agents archived (agent/): not used in production run path.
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:127: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
            _rec = sum(_num(g, "REC") for g in recent) / len(recent)
            _rush = sum(_num(g, "RUSH_YDS") for g in recent) / len(recent)
            _recyds = sum(_num(g, "REC_YDS") for g in recent) / len(recent)
            _passyds = sum(_num(g, "PASS_YDS") for g in recent) / len(recent)
            _comp = sum(_num(g, "COMP") for g in recent) / len(recent)
            _td = sum(_num(g, "TD") for g in recent) / len(recent)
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
                "REC": round(_rec, 2), "RUSH_YDS": round(_rush, 2), "REC_YDS": round(_recyds, 2),
                "PASS_YDS": round(_passyds, 2), "COMP": round(_comp, 2), "TD": round(_td, 2),
                "RUSH_ATT": round(sum(_num(g, "RUSH_ATT") for g in recent) / len(recent), 2),
                "PASS_ATT": round(sum(_num(g, "PASS_ATT") for g in recent) / len(recent), 2),
                "SAVES": round(sum(_num(g, "SAVES") for g in recent) / len(recent), 2),
                "HITS": round(sum(_num(g, "HITS") for g in recent) / len(recent), 2),
                "K": round(sum(_num(g, "K") for g in recent) / len(recent), 2),
                "HR": round(sum(_num(g, "HR") for g in recent) / len(recent), 2),
                "RBI": round(sum(_num(g, "RBI") for g in recent) / len(recent), 2),
                "TB": round(sum(_num(g, "TB") for g in recent) / len(recent), 2),
                "STL": round(sum(_num(g, "STL") for g in recent) / len(recent), 2),
                "BLK": round(sum(_num(g, "BLK") for g in recent) / len(recent), 2),
                "PR": round(_p + _r, 2),    # 2026-12-03: composite markets scored as None before — the 60/40 blend never fired for PR/PRA/PA props
                "PRA": round(_p + _r + _a, 2),
                "PA": round(_p + _a, 2),
                "games": len(recent),
            }
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:167: {type(e).__name__}: {e}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:171: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
    cache_key = f"player_gamelog:{sport}:{n}:v4"  # v4: +RUSH_ATT/FOULS/CARDS/TB keys and PR/PRA/PA combo logs computed from components; v3: per-sport keys
    try:
        pv = dbmod.cache_get(None, cache_key, 21600)
        if pv is not None:
            return pv
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:187: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
            # v3: log every stat any recent boxscore carries (NFL REC/RUSH_YDS, NHL SHOTS/GOALS,
            # soccer SOCCER_GOALS...) so prop hit-rates exist beyond NBA PTS/REB/AST. A stat is
            # only logged when >=3 recent games actually carry it (no zero-filled phantom logs).
            for sk in ("PTS", "REB", "AST", "MIN", "REC", "RUSH_YDS", "REC_YDS", "PASS_YDS", "COMP",
                       "TD", "SHOTS", "SOT", "GOALS", "SOCCER_GOALS", "SAVES", "HITS", "K", "3PM",
                       "FG3A", "STL", "BLK", "RBI", "HR", "RUSH_ATT", "PASS_ATT", "FOULS", "TB"):
                vals = []
                for g in recent:
                    _v = g.get(sk)
                    if _v not in (None, "", "--"):
                        try:
                            vals.append(float(_v))
                        except (TypeError, ValueError):
                            pass
                if len(vals) < 3:
                    continue
                entry[f"log_{sk}"] = [round(v, 1) for v in vals]
                mean = sum(vals) / len(vals)
                entry[f"std_{sk}"] = round(_m.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)), 2)
            # combo logs from components (raw boxes never carry PR/PRA/PA)
            if all(f"log_{k}" in entry for k in ("PTS", "REB")):
                _nmin = min(len(entry["log_PTS"]), len(entry["log_REB"]))
                entry["log_PR"] = [round(entry["log_PTS"][i] + entry["log_REB"][i], 1) for i in range(_nmin)]
            if all(f"log_{k}" in entry for k in ("PTS", "REB", "AST")):
                _nmin = min(len(entry["log_PTS"]), len(entry["log_REB"]), len(entry["log_AST"]))
                entry["log_PRA"] = [round(entry["log_PTS"][i] + entry["log_REB"][i] + entry["log_AST"][i], 1) for i in range(_nmin)]
                entry["log_PA"] = [round(entry["log_PTS"][i] + entry["log_AST"][i], 1) for i in range(_nmin)]
            if "YELLOW" in entry or "RED" in entry:
                _ny = len(entry.get("log_YELLOW") or [])
                _nr = len(entry.get("log_RED") or [])
                if _ny >= 3 or _nr >= 3:
                    _nn = max(_ny, _nr)
                    _yl = entry.get("log_YELLOW") or [0.0] * _nn
                    _rl = entry.get("log_RED") or [0.0] * _nn
                    if len(_yl) < _nn: _yl = _yl + [0.0] * (_nn - len(_yl))
                    if len(_rl) < _nn: _rl = _rl + [0.0] * (_nn - len(_rl))
                    entry["log_CARDS"] = [round(_yl[i] + 2.0 * _rl[i], 1) for i in range(_nn)]
            out[pname] = entry
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:223: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:227: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:243: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:294: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    try:
        dbmod.cache_set(None, cache_key, out)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:298: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
                    "book": bkey,  # book that offered this price — used for line shopping + per-book CLV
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:415: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:441: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    result = (last_game, density, last_city)
    cache.set("rest_days", sport, result, ttl=21600)
    try:
        dbmod.cache_set(None, f"rest_days:{sport}", [list(last_game.items()), list(density.items()), list(last_city.items())])
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:449: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:470: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import time as _t_h
        _th0 = _t_h.time()
        from concurrent.futures import as_completed as _ac
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_fetch_day, off) for off in offsets]
            for fut in _ac(futs):
                if _t_h.time() - _th0 > 20:
                    print(f"[main] {sport}: team_history fetch hit 60s cap — degrading to partial history", flush=True)
                    for _f in futs:
                        _f.cancel()
                    break
                d, sb = fut.result()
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:506: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
            "scoring_std": round(
                (sum((g[4] - g[5] - (pf or 0) + (pa or 0)) ** 2 for g in gs) / len(gs)) ** 0.5, 1
            ) if len(gs) >= 4 else None,  # std dev of scoring margin, >=4 games floor
            "def_rating": round(min(1.5, max(0.5, pa / league_avg_pts)), 3) if (pa is not None and len(gs) >= 4) else None,  # >=4 games floor + clamp; 1.0 = avg, >1.0 = bad
        }
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("team_history", sport, out, ttl=21600)
    try:
        dbmod.cache_set(None, f"team_history:{sport}", out)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:548: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:570: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:621: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    from statscout.engine.cache import get_cache_manager
    cache = get_cache_manager()
    cache.set("next_games", cache_key, out, ttl=21600)
    try:
        dbmod.cache_set(None, f"next_games:{sport}:{sorted(cache_key[1]) if cache_key[1] else 'all'}", out)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:628: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
            _bfuts = {ex.submit(_e.boxscore_player_stats, sport, e[0]): e[0] for e in evs[:20]}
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at player_h2h: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
        ex = ThreadPoolExecutor(max_workers=8)
        try:
            _bfuts = {ex.submit(_e.boxscore_player_stats, sport, e[0]): e[0] for e in evs[:40]}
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
                        ev_id = _bfuts.get(f)
                        if ev_id is None:
                            continue
                        _boxes[ev_id] = f.result() or {}
                    except Exception:
                        if ev_id is not None:
                            _boxes[ev_id] = {}
            boxes = [_boxes.get(e[0], {}) for e in evs[:40]]
            # boxscore_player_stats is keyed by player only — need team attribution, so re-fetch raw summary per event is too costly;
            # instead use the team blocks: we lost team mapping above, so rebuild per-event team->players via scoreboard competitors order
            # ponytail: boxscore_player_stats flattens teams; for per-TEAM defense we need the opponent side. Use a light raw fetch of summary per event ONLY for team blocks.
            _rfuts = {ex.submit(lambda ev=e[0]: _e._safe(_e._get, f"{_e.WEB}/{_e.SPORT_MAP[sport][0]}/{_e.SPORT_MAP[sport][1]}/summary?event={ev}") or {}, e[0]): e[0] for e in evs[:40]}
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
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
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
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:_pos_defense: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
    # Ponytail: cap ESPN stats fetch deadline at 90s wall-clock so a cold cache can't wedge
    # the run before odds/picks/Telegram delivery. Warm runs hit the 24h DB cache.
    _os2.environ["STATSCOUT_FETCH_DEADLINE"] = str(_t.time() + min(cfg.get("max_run_seconds", 30 * 60), 30))
    db = dbmod.connect()
    dbmod.migrate(db)   # add model_version column to existing DBs

    # Auto-grade unsettled picks and props at the START of every run so the ledger
    # stays current even if the run hits the wall-clock deadline before shipping.
    try:
        g = calibrate.grade_unsettled_picks(db, cfg) or {}
        pg = calibrate.grade_prop_picks(db) or {}
        dbmod.commit(db)
        print(f"[AUTO-GRADE] picks: graded={g.get('graded', 0)} skipped={g.get('skipped', 0)} errors={g.get('errors', 0)} | "
              f"props: graded={pg.get('graded', 0)} skipped={pg.get('skipped', 0)} errors={pg.get('errors', 0)}", flush=True)
    except Exception as _e:
        import sys as _sys
        print(f"WARN auto-grade failed: {_e}", file=_sys.stderr)

    # Ingest manually-tracked bets from backfill/manual_bets.jsonl if present.
    # This captures bets placed outside the pipeline (Telegram, manual entry) so they
    # are graded and tracked alongside auto-generated picks/props. Deduplication is
    # handled inside log_pick/log_prop_pick (event+market+side key).
    try:
        import json as _json
        import os as _os2
        bf_path = _os2.path.join(_os2.path.dirname(__file__), "backfill", "manual_bets.jsonl")
        if _os2.path.exists(bf_path):
            picked = props = 0
            with open(bf_path) as _f:
                for _line in _f:
                    _line = _line.strip()
                    if not _line:
                        continue
                    try:
                        _row = _json.loads(_line)
                    except Exception:
                        continue
                    _mkt = (_row.get("market") or "").lower()
                    if _mkt in ("totals", "spreads", "h2h") or _mkt.endswith("_spreads") or _mkt.endswith("_totals") or _mkt.endswith("_h2h"):
                        dbmod.log_pick(db, _row)
                        picked += 1
                    else:
                        dbmod.log_prop_pick(db, _row)
                        props += 1
            dbmod.commit(db)
            print(f"[BACKFILL] ingested {picked} picks + {props} props from manual_bets.jsonl", flush=True)
    except Exception as _e:
        import sys as _sys
        print(f"WARN manual bet ingestion failed: {_e}", file=_sys.stderr)

    _regime_override = None  # regime adjustments to apply to gate params this run
    # Agents archived (agent/): not used in production run path.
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
                print(f"[BACKFILL] MLB: {res['graded']} graded, {res['skipped']} skipped", flush=True)
            res = dbmod.backfill_nhl_results(db)
            if res["graded"]:
                print(f"[BACKFILL] NHL: {res['graded']} graded, {res['skipped']} skipped", flush=True)
        except Exception as e:
            failures.append(_redact(f"backfill error: {e}"))
    ratings_cache = score.load_team_ratings("data/raptor.csv") if cfg.get("use_team_ratings", True) else {}
    # tag existing picks with model_version so compare_models() works
    try:
        n_tagged = calibrate.backfill_model_version(db, "v1")
        if n_tagged:
            print(f"[BACKFILL] model_version: {n_tagged} picks tagged v1", flush=True)
    except Exception as e:
        failures.append(_redact(f"model_version backfill error: {e}"))
    try:
        n_role = calibrate.backfill_side_role(db)
        if n_role:
            print(f"[BACKFILL] side_role: {n_role} picks tagged", flush=True)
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
    # Skip offseason leagues AND sports with no games today — only fetch player stats
    # for sports that actually have events today. Saves ESPN athlete fetches for sports
    # with no slate (NFL on off-days, MLB in offseason, etc.).
    try:
        from statscout.fetch import therundown as _tr_warm
        _active_today = set()
        for s in _watchlist_sports:
            if s in _tr_warm.SPORT_TO_ID:
                try:
                    _evs = _tr_warm.fetch_sport_events(s, use_cache=True)
                    if _evs:
                        _active_today.add(s)
                except Exception:
                    pass
        _watchlist_sports = [s for s in _watchlist_sports if s in _active_today]
        print(f"[main] watchlist sports with games today: {_watchlist_sports}", flush=True)
    except Exception:
        pass
    from concurrent.futures import ThreadPoolExecutor

    _fetch_errors = []
    def _fetch_one(sport: str, _fname: str, _fn):
        if _fname == "pos_defense" and not sport.startswith("basketball"):
            return _fname, sport, None, None
        _t0 = _t.monotonic()
        print(f"[main] {_fname} {sport} start", flush=True)
        try:
            out = _fn(sport)
            print(f"[main] {_fname} {sport} done in {_t.monotonic()-_t0:.1f}s players={len(out or {})}", flush=True)
            return _fname, sport, out, None
        except Exception as e:
            _err = f"{_fname} {sport}: {type(e).__name__}: {e}"
            print(f"[main] {_fname} {sport} error: {type(e).__name__}", flush=True)
            _fetch_errors.append(_err)
            return _fname, sport, None, _err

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
                    _fname_r, _s, _out, _ferr = _f.result()
                except Exception as e:
                    print(f"[main] {_fname} {_sport} future error: {type(e).__name__}", flush=True)
                    continue
                if _ferr is not None:
                    print(f"[FETCH] {_ferr}", flush=True)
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
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:747: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
    # ESPN core team advanced stats (pace, off_rtg, eFG, TS) for basketball leagues — free,
    # 12h cached; used as the ratings-logistic input for NCAAB (RAPTOR csv is NBA-only)
    team_adv = {}
    for _sp in rot:
        if _sp.startswith("basketball_") or _sp.startswith("soccer_"):
            try:
                team_adv[_sp] = espn.team_season_advanced(_sp)
            except Exception as e:
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:756: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:768: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:783: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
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
    if _pace_override is not None and remaining is not None and os.getenv("STATSCOUT_DRY_RUN") != "1":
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
    if _pace_override is not None and remaining is not None and os.getenv("STATSCOUT_DRY_RUN") != "1":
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
    _paid_available = remaining is not None and remaining > 0 and run_share > 0
    _fallback_odds = not _paid_available
    _fc = None  # MatchPrior free confidence client — only set on fallback path
    # Compute fallback reason unconditionally so the Telegram/print path can always reference it.
    if os.getenv("STATSCOUT_DRY_RUN") == "1":
        _fb_reason = "dry_run"
    elif remaining is None:
        _fb_reason = f"odds-api probe failed — {len(odds_api._KEYS or [])} keys unverified"
    elif quota_out:
        _fb_reason = f"monthly pool exhausted — remaining={remaining}"
    else:
        _fb_reason = f"day pace spent — remaining={remaining:,} credits still in pool"
    if _fallback_odds and os.getenv("STATSCOUT_NO_FALLBACK") != "1":
        _why = _fb_reason
        print(f"[Main] Odds API not usable ({_why}) — auto-falling back to TheRundown free odds", flush=True)
    else:
        _fallback_odds = False  # paid path available, or fallback explicitly disabled
    # Run is "funded" when we have budget or a free fallback path to ship picks.
    _funded = bool(run_share > 0 or _fallback_odds or os.getenv("STATSCOUT_DRY_RUN") == "1")
    # Halted when stop-loss/drawdown circuit breaker is active (persisted meta).
    _halted_until = float(dbmod.meta_get(db, "halted_until") or 0)
    halted = _halted_until > 0 and time.time() < _halted_until
    if run_share <= 0 and not quota_out and not _fallback_odds:
        failures.append(f"daily odds-api pace spent (credits today US {dbmod.daily_credits_us(db):.0f}, monthly pool remaining={remaining}) — no fresh lines this run, leagues skipped")
    # sport backfill runs AFTER budget is computed, with the remaining allowance — it used to run
    # first with its own 30cr and silently ate the whole per-run budget before the events loop
    try:
        n_sport = calibrate.backfill_sport(db, budget=max(0, min(budget, cfg.get("sport_backfill_budget", 30))))
        if n_sport:
            print(f"[BACKFILL] sport: {n_sport} picks tagged", flush=True)
    except Exception as e:
        failures.append(_redact(f"sport backfill error: {e}"))
    weights = cfg["weights"]
    try:
        tuned = calibrate.tune_weights(db, weights)
        if tuned != weights:
            weights = tuned
            print(f"[TUNE] weights: {', '.join(f'{k}={v:.2f}' for k,v in weights.items())}", flush=True)
            # persist tuned weights to config.yaml at most once per UTC week (meta gate) —
            # rewriting the weights: block every run clobbers manual edits within a day.
            # Rewrite ONLY the weights: block in place so authored comments and key order
            # elsewhere in the file survive (yaml.dump of the whole cfg used to alphabetize
            # keys and strip every comment)
            _wk = datetime.datetime.now(datetime.timezone.utc).strftime("%G-W%V")
            if dbmod.meta_get(db, "weights_persisted_week") == _wk:
                print("[TUNE] weights tuned (not persisted — already persisted this week)", flush=True)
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
    # (function not yet implemented — skip gracefully so it never blocks the run)
    try:
        write_edge_overrides_to_config(db, cfg, failures)
    except NameError:
        pass
    except Exception as e:
        failures.append(_redact(f"edge_overrides write error: {e}"))
    # per-league auto weight tuning (gap fix 3)
    # include_paper=True adds paper ledger rows for additional win/loss signal
    league_weights = {}
    try:
        league_weights = calibrate.tune_weights_by_league(db, weights, include_paper=True)
        if league_weights:
            for sport, lw in league_weights.items():
                print(f"[TUNE] league {sport}: {', '.join(f'{k}={v:.2f}' for k,v in lw.items())}", flush=True)
    except Exception as e:
        failures.append(_redact(f"league weight tuning error: {e}"))
    # per-market weight tuning (h2h vs spreads vs totals) from CLV — your ledger shows spreads lagging
    # include_paper=True adds paper ledger rows (n≈287) for additional win/loss signal
    market_weights = {}
    try:
        market_weights = calibrate.tune_weights_by_market(db, weights, include_paper=True)
        for mkt, mw in market_weights.items():
            print(f"[TUNE] market {mkt}: {', '.join(f'{k}={v:.2f}' for k, v in mw.items())}", flush=True)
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
            for _h in (context.league_rss_headlines(_sp, limit=20) or []):
                _ht = (_h.get("title") or "").lower()
                if any(_k in _ht for _k in _bn_kw):
                    _hits.append(_h.get("title") or "")
            if _hits:
                _breaking_news.append({"sport": _sp, "headlines": _hits[:5]})
                ctx.setdefault("injury_flags", []).extend(_hits[:5])
                print(f"[BreakingNews] {_sp}: {len(_hits)} fresh injury headlines", flush=True)
        if _breaking_news:
            print(f"[BreakingNews] {len(_breaking_news)} leagues with breaking injury news", flush=True)
    except Exception as _e:
        print(f"[BreakingNews] failed: {_e}", flush=True)
    # NewsSentimentAgent archived (agent/): RSS/Bluesky injury headlines still feed ctx["injury_flags"]
    # via the breaking-news block above; no agent classification.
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
            print(f"[COMPARE] model compare: " + " | ".join(parts), flush=True)
    except Exception as e:
        failures.append(_redact(f"model compare error: {e}"))
    if quota_out and not _fallback_odds:
        failures.append("odds-api quota exhausted (x-requests-remaining=0) — no picks today; resets 1st of month")
    elif _fallback_odds:
        print(f"[FALLBACK] odds-api ({_fb_reason}) — falling back to TheRundown free odds (DK/FD/MGM, 10-min delay) + GetOdds free props", flush=True)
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
    # Honor explicit watchlist_sports override so single-sport runs work
    _wl = []
    for w0 in cfg.get("watchlist_events", []):
        s = w0.get("sport")
        if s and s not in _wl:
            _wl.append(s)
    if _wl:
        _wl = [s for s in _wl if s in _window]
        if _wl:
            todays = _wl[: cfg["leagues"]["daily_sports"]]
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
        # Preserve breaking-news injury flags computed before the slate loop (Reddit JSON +
        # Google News RSS, <6h). The per-sport ctx reset would otherwise drop them, so
        # injury context never reaches pick/prop scoring — a silent loss leak.
        _inj_flags_preserved = ctx.get("injury_flags", [])
        ctx = {"injury_flags": list(_inj_flags_preserved), "trend_checks": [True] * 8, "news_hits": [], "weather": {}, "public_betting_pct": {}}
        if sport == "americanfootball_ncaaf":
            try:
                from statscout.fetch import league_apis as _la4
                ctx["cfbd_line_moves"] = _la4.cfbd_lines()  # free open->close movement, 12h cached
            except Exception as e:
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:963: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
        # Re-check breaking news per-sport right before scoring, so injuries that break
        # mid-run (between sports) still reach scoring instead of waiting for next run.
        # GitHub Actions minutes are unlimited for public repos, so this is cheap.
        try:
            _bn_kw = ("injured", "injury", "out", "suspended", "questionable", "doubtful",
                      "surgery", "rest", "inactive", "scratch", "day-to-day", "out for the season",
                      "placed on", "rule out", "will not play", "sidelined", "out indefinitely")
            _bn_hits = []
            for _h in (context.league_rss_headlines(sport, limit=20) or []):
                _ht = (_h.get("title") or "").lower()
                if any(_k in _ht for _k in _bn_kw):
                    _bn_hits.append(_h.get("title") or "")
            if _bn_hits:
                ctx["injury_flags"].extend(_bn_hits[:5])
                print(f"[BreakingNews] {sport}: {len(_bn_hits)} fresh headlines mid-run", flush=True)
        except Exception:
            pass
        try:
            events = []  # defined before any raise: the except handler reads it at line 770
            _mkts = ("h2h", "spreads", "totals") + tuple(cfg.get("extra_markets", {}).get(sport, ()))
            # team_totals is event-level only: /sports/{sport}/odds/ rejects it with 422 INVALID_MARKET
            # and kills the whole slate call. Team totals are fetched per-event downstream if needed.
            if _fallback_odds:
                # AUTOMATIC FALLBACK: Odds API exhausted/unavailable — use TheRundown free odds
                # TheRundown prices are ~10 minutes delayed (free tier). Tag every event so
                # summaries and digests say "FALLBACK — free odds source" and users know the
                # line is not tradable right now for live betting.
                from statscout.fetch import therundown as _tr
                try:
                    events = _tr.fetch_events_compatible(db, sport, bookmakers, _mkts, budget=slate_budget)
                    for e in events or []:
                        e["fallback_source"] = "therundown"
                        e["fallback_delay_min"] = 10
                    if events:
                        print(f"[Main] {sport}: TheRundown fallback fetched {len(events)} events (free, no quota, 10-min delay)", flush=True)
                    else:
                        print(f"[Main] {sport}: TheRundown fallback returned 0 events (sport not covered or no games)", flush=True)
                    # Also fetch Pinnacle sharp lines (free, real-time) so CLV and sharp-lag
                    # gates can run on fallback picks — same as paid path.
                    try:
                        from statscout.fetch import pinnapi as _pp
                        _pp_events = _pp.fetch_sport_odds(sport, use_cache=True)
                        if _pp_events:
                            _pp.write_to_db(db, sport, _pp_events)
                            print(f"[Main] {sport}: Pinnapi sharp lines fetched {len(_pp_events)} events (free, real-time)", flush=True)
                    except Exception as _pp_e:
                        print(f"[Main] {sport}: Pinnapi fetch failed: {_pp_e}", flush=True)
                    # Also fetch MatchPrior free win-probability for confidence cross-check
                    try:
                        from statscout.fetch import free_confidence as _fc
                    except Exception:
                        _fc = None
                    # Also fetch ParlayAPI free live in-play odds — real-time alternative
                    # to delayed TheRundown for CLV/sharp-lag gates on fallback picks.
                    try:
                        from statscout.fetch import parlayapi as _ppa
                        _ppa_count = _ppa.write_live_odds_to_db(db, sport, use_cache=True)
                        if _ppa_count:
                            print(f"[Main] {sport}: ParlayAPI live odds fetched {_ppa_count} events (free, in-play)", flush=True)
                    except Exception as _ppa_e:
                        print(f"[Main] {sport}: ParlayAPI live odds failed: {_ppa_e}", flush=True)
                    # Also fetch PropLine free live player props — real-time player props
                    # for fallback path when GetOdds has no live data.
                    try:
                        from statscout.fetch import propline as _pl
                        _pl_count = _pl.write_live_props_to_db(db, sport, use_cache=True)
                        if _pl_count:
                            print(f"[Main] {sport}: PropLine live props fetched {_pl_count} events (free, in-play)", flush=True)
                    except Exception as _pl_e:
                        print(f"[Main] {sport}: PropLine live props failed: {_pl_e}", flush=True)
                except Exception as _tr_e:
                    print(f"[Main] {sport}: TheRundown fallback failed: {_tr_e}", flush=True)
                    events = []
            else:
                events = odds_api.events(db, sport, bookmakers, markets=_mkts, budget=slate_budget)  # full-slates-only: budget pre-flight raises BudgetExceeded, never cached lines
            schedule_mod.set_slate_events(sport, events)
            schedule_mod.warm_match_espn_ev(sport)
        except odds_api.BudgetExceeded:
            # mid-run exhaustion: retry this league on the free source instead of shipping nothing
            if os.getenv("STATSCOUT_NO_FALLBACK") != "1" and os.getenv("STATSCOUT_DRY_RUN") != "1":
                try:
                    from statscout.fetch import therundown as _tr2
                    _mkts_fb = ("h2h", "spreads", "totals") + tuple(cfg.get("extra_markets", {}).get(sport, ()))
                    events = _tr2.fetch_events_compatible(db, sport, bookmakers, _mkts_fb, budget=slate_budget)
                    if events:
                        for e in events:
                            e["fallback_source"] = "therundown"
                            e["fallback_delay_min"] = 10
                        print(f"[BUDGET] budget spent before {sport} — retried on TheRundown free odds ({len(events)} events)", flush=True)
                        schedule_mod.set_slate_events(sport, events)
                        schedule_mod.warm_match_espn_ev(sport)
                    else:
                        print(f"[BUDGET] budget spent before {sport}: skipped (credits today US {dbmod.daily_credits_us(db):.0f}/{budget:.0f} run cap) — no picks from this league, Odds API exhausted", flush=True)
                        continue
                except Exception as _tr2e:
                    print(f"[BUDGET] budget spent before {sport}: Therundown retry failed ({type(_tr2e).__name__}) — league skipped", flush=True)
                    continue
            else:
                print(f"[BUDGET] budget spent before {sport}: skipped (credits today US {dbmod.daily_credits_us(db):.0f}/{budget:.0f} run cap) — no picks from this league, Odds API exhausted", flush=True)
                continue
        except Exception as e:
            code = getattr(e, "code", None)
            body = ""
            try:
                body = e.read().decode()[:120]
            except Exception as e:
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:980: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
            # combat sports have no spreads/totals markets — one bad key 422s the whole slate call;
            # retry h2h alone so mma/boxing can still ship moneyline picks
            if code == 422 and sport in ("mma_mixed_martial_arts", "boxing_boxing") and not events:
                try:
                    events = odds_api.events(db, sport, bookmakers, markets=("h2h",), budget=slate_budget)
                    print(f"[EVENTS] {sport}: 3-market slate 422 — fell back to h2h only", flush=True)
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
        # Second ctx reset (prop fallback / watchlist path): preserve breaking-news injury
        # flags and NCAAF line moves across the reset.
        _inj_flags_preserved2 = ctx.get("injury_flags", [])
        _cfbd_preserved = ctx.get("cfbd_line_moves")
        ctx = {"injury_flags": list(_inj_flags_preserved2), "trend_checks": [True] * 8, "news_hits": [], "weather": {}, "public_betting_pct": {}}
        if _cfbd_preserved:
            ctx["cfbd_line_moves"] = _cfbd_preserved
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
            # Wire sharp-money divergence config into ctx so market_clv_score can read it
            ctx["_cross_check"] = {
                "sharp_divergence_enabled": bool((cfg.get("cross_check") or {}).get("sharp_divergence_enabled", True)),
                "sharp_divergence_threshold": float((cfg.get("cross_check") or {}).get("sharp_divergence_threshold", 0.15)),
                "sharp_divergence_nudge": float((cfg.get("cross_check") or {}).get("sharp_divergence_nudge", 0.02)),
            }
        except Exception as e:
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1005: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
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
                    from statscout.fetch import soccer_referee as _sr
                    ctx["referee_tendencies"] = _sr.soccer_referee_tendencies()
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
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py free-ctx ({sport}): {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1026: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
                            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1049: {type(e).__name__}", file=_sys.stderr)
                            print(_tb.format_exc(), file=_sys.stderr)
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
                            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1069: {type(e).__name__}", file=_sys.stderr)
                            print(_tb.format_exc(), file=_sys.stderr)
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
                import re as _re
                _nm = (ev.get("name") or "").lower()
                if _re.search(r"\b(bowl|championship|playoff|tournament|semifinal)\b", _nm):
                    g["marquee_game"] = True
                # 2026-12-04: 4th-down aggressiveness index per team (nflverse pbp, shared gz, 12h cached)
                if sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                    try:
                        if not hasattr(_team_history, "_4th_map") or _team_history._4th_map[0] != sport:
                            _season = int((ev.get("date") or "2026-01-01")[:4])
                            _fd = _la.nfl_fourth_down(_season) if sport == "americanfootball_nfl" else {}
                            _team_history._4th_map = (sport, _fd if _fd is not None else {})  # NCAAF: no free 4th-down source
                        _4th = (_team_history._4th_map[1] or {}) if _team_history._4th_map else {}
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
                g["player_gamelog"] = _gamelog_by_sport.get(sport, {})
        except Exception as e:
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1148: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
        if sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb", "icehockey_nhl", "basketball_nba", "basketball_ncaab"):
            try:
                from statscout.fetch import context as _ctx
                import re
                cities = espn.team_cities(sport)  # 1 HTTP call, 24h cached
                rest_map, density_map, last_city_map = _rest_days(sport)
                # _rest_days caches lists (list(dict.items())) — convert back to dicts before .items()
                rest_map = dict(rest_map) if not isinstance(rest_map, dict) else rest_map
                density_map = dict(density_map) if not isinstance(density_map, dict) else density_map
                last_city_map = dict(last_city_map) if not isinstance(last_city_map, dict) else last_city_map
                next_map = _next_games(sport, only_teams=slate_teams)  # cap HTTP fan-out to today's slate only
                prev_map = _prev_game_margin(sport) if sport in ("americanfootball_nfl", "americanfootball_ncaaf") else {}
                prev_map = prev_map or {}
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
                        wind_mph = int(m.group(0).split()[0]) if m else 0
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
                        dfo_confirmed = asyncio.run(_ng.fetch_nhl_starting_goalies())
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
                        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1222: {type(e).__name__}", file=_sys.stderr)
                        print(_tb.format_exc(), file=_sys.stderr)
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
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1224: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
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
                import time as _uv_t
                _uv0 = _uv_t.time()
                for ev in events:
                    if _uv_t.time() - _uv0 > 20:
                        break
                    _ed = _event_details_batch.get(ev.get("id")) or {}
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1250: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1257: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
            except Exception as e:
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1259: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
        inj = espn.injuries(sport) or []
        # real schema: flat list of {team, athlete, status, short}
        # Recency decay: injuries older than 24h get flagged as stale so MC contextual_win_prob
        # can weight them less (delayed odds + stale injury = weaker signal).
        import time as _ttime
        _now_ts = _ttime.time()
        _inj_flags = []
        for i in inj:
            if not i.get("status") or not any(w in i["status"].lower() for w in ("out", "doubtful", "questionable", "ir", "day-to-day", "day to day", "game time decision", "suspension")):
                continue
            _flag = f"{i['team']}: {i['athlete']} ({i.get('position','')}) {i['status']}" + (f" @{i.get('updateDate','')}" if i.get("updateDate") else "")
            _stale = False
            try:
                if i.get("updateDate"):
                    from datetime import datetime as _dtm
                    _upd = _dtm.fromisoformat(i["updateDate"].replace("Z", "+00:00"))
                    _age_h = (_now_ts - _upd.timestamp()) / 3600.0
                    if _age_h > 24:
                        _stale = True
            except Exception:
                pass
            _inj_flags.append(_flag + (" [STALE]" if _stale else ""))
        ctx["injury_flags"] = _inj_flags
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
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1283: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1375: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:nfl_epa_ratings: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:nhl_ratings: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
                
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
                    import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:nhl_goalies: {type(e).__name__}", file=_sys.stderr)
                    print(_tb.format_exc(), file=_sys.stderr)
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
                print(f"[SKIP] {sport}: Odds API quota exhausted, TheRundown fallback returned 0 events", flush=True)
            elif quota_out:
                print(f"[SKIP] {sport}: Odds API quota exhausted (no fallback lines by design)", flush=True)
            elif dbmod.daily_credits(db) >= cfg["credit_budget_per_day"] or budget <= 0:
                print(f"[SKIP] {sport}: daily odds-api budget spent, cache empty (no fresh lines this run)", flush=True)
            else:
                print(f"[SKIP] {sport}: no upcoming games today (slate empty or all games already started)", flush=True)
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
        # --- Ensemble disagreement filter ---
        # Run a second score_slate pass with perturbed weights. Add market-implied
        # probability as a third vote (bookmakers' collective view). Require 2-of-3
        # agreement — a candidate kept only if model+perturbed agree OR market agrees
        # with at least one of them. Disagreement on all three signals overconfidence.
        _ens_en = bool(cfg.get("ensemble_disagreement", True))
        _third_vote_drops = 0
        if _ens_en and sport_cands and not any(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded") for c in sport_cands):
            _w2 = dict(sport_base_weights)
            _w2["matchup"] = min(1.0, _w2.get("matchup", 0.35) + 0.05)
            _w2["context"] = max(0.0, _w2.get("context", 0.24) - 0.05)
            _w2["roster_news"] = min(1.0, _w2.get("roster_news", 0.21) + 0.02)
            _w2["market_clv"] = max(0.0, _w2.get("market_clv", 0.21) - 0.02)
            _w2_sum = sum(_w2.values())
            _w2 = {k: v / _w2_sum for k, v in _w2.items()}
            _ens_cands = score.score_slate(events, ctx, _w2, db=db, market_weights=final_market_weights)
            _ens_by_key = {}
            for _ec in _ens_cands:
                _k = (_ec.get("event_id"), _ec.get("market"), _ec.get("side"))
                _ens_by_key[_k] = _ec.get("model_prob", 0.5)
            _kept = []
            _third_vote_drops = 0
            for _c in sport_cands:
                _k = (_c.get("event_id"), _c.get("market"), _c.get("side"))
                _p1 = _c.get("model_prob", 0.5)
                _p2 = _ens_by_key.get(_k)
                # Third vote: market-implied probability (devigged close/open line)
                _implied = float(_c.get("implied", 0.5) or 0.5)
                if _p2 is None:
                    # Second model couldn't score — fall back to market-implied as second vote
                    _p2 = _implied
                # Count votes above 0.5 (pick side wins)
                _votes = (1 if _p1 > 0.5 else 0) + (1 if _p2 > 0.5 else 0) + (1 if _implied > 0.5 else 0)
                # 2-of-3 agreement: need at least 2 models to think this pick wins (>0.5).
                # Fewer than 2 votes = disagreement on whether the pick wins at all — drop.
                if _votes < 2:
                    _c["ensemble_drop"] = True
                    _third_vote_drops += 1
                    continue
                # Within tolerance between the two model votes
                if abs(_p1 - _p2) > float(cfg.get("ensemble_max_pp_diff", 0.08)):
                    _c["ensemble_drop"] = True
                    _third_vote_drops += 1
                    continue
                _c["ensemble_pp_diff"] = round(abs(_p1 - _p2), 4)
                _c["ensemble_votes"] = _votes
                _kept.append(_c)
            sport_cands = _kept
        # Item 8: Data quality checks — skip picks from markets with stale prices,
        # missing books, or invalid odds. Fallback picks: delayed free odds are
        # pre-labeled stale and already penalized at candidate formation; do not
        # re-penalize here — the MC gate applies Beta uncertainty before shipping.
        _dq_cfg = cfg.get("data_quality", {})
        if _dq_cfg.get("enabled", True) and not any(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded") for c in sport_cands):
            _dq_max_age = int(_dq_cfg.get("max_odds_age_minutes", 60))
            _dq_max_books_missing = int(_dq_cfg.get("max_books_missing", 2))
            _dq_reject_alt = bool(_dq_cfg.get("reject_alt_lines", True))
            _dq_dropped = 0
            _dq_kept = []
            for _c in sport_cands:
                _skip_dq = False
                _age_min = _c.get("odds_age_min")
                if _age_min is not None and _age_min > _dq_max_age:
                    _skip_dq = True
                _books_missing = _c.get("books_missing", 0)
                if _books_missing is not None and _books_missing > _dq_max_books_missing:
                    _skip_dq = True
                if _dq_reject_alt and _c.get("is_alt_line"):
                    _skip_dq = True
                if _skip_dq:
                    _dq_dropped += 1
                    continue
                _dq_kept.append(_c)
            sport_cands = _dq_kept
            if _dq_dropped:
                print(f"[DATA-QUALITY] dropped {_dq_dropped} candidates failing data quality checks", flush=True)
        if sport_cands:
            print(f"[ENSEMBLE] kept {len(sport_cands)} candidates after 2-of-3 agreement filter ({_third_vote_drops} dropped)", flush=True)
        for c in sport_cands:
            c["ctx"] = {**ctx, "rest_days": c.get("_side_rest_days"), "weather": c.get("_side_weather") or {}, "altitude_ft": c.get("_side_altitude") or 0, "density": c.get("_side_density"), "travel_miles": c.get("_side_travel_miles"), "form": c.get("_side_form"), "streak": c.get("_side_streak")}
            teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
            # prop identity fix: slate props keep the player as side_team (side is just Over/Under);
            # opponent comes from score's prop_team resolution, never a first-team guess.
            c["side_team"] = c.get("prop_player") or c["side"]
            c["opponent"] = c.get("_opponent_name") or c.get("opponent") or (next((t for t in teams if t != c["side"]), "") if not c.get("prop_player") else "")
            c["event_label"] = c.get("_teams", "")
            # Mark fallback-sourced candidates — TheRundown prices are ~10 min delayed, so
            # they're not tradable for live betting. Tag but don't drop: pregame picks are
            # still useful, just labeled in the digest as fallback.
            if c.get("fallback_source"):
                c["stale_odds"] = True
                c["ctx"]["stale_odds_min"] = c.get("fallback_delay_min", 10)
                # Fallback degradation: Pinnacle lines move 6.35% pre-match->close and 44.5%
                # move 5%+. A 10-min delayed free source is meaningfully degraded — penalize
                # edge so fallback picks need a wider margin to ship.
                # Set model_prob = breakeven+0.05 so calibration (calibrate.calibrate(db, mp)) 
                # doesn't crush a 0 default and zero all fallback edges. Beta uncertainty in 
                # the MC gate decides if they actually ship.
                _price_for_mp = c.get("price", 0)
                if _price_for_mp:
                    c["model_prob"] = om.breakeven_pct(_price_for_mp) + 0.05
                c["edge"] = max(c.get("edge", 0) - 0.03, 0)
                c["ev"] = om.ev_per_unit(c.get("model_prob", 0.5), c.get("price", 0), 0)
                c["fallback_degraded"] = True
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
                import sys as _sys; print(f"WARN swallowed at main.py book_lag: {type(e).__name__}: {e}", file=_sys.stderr)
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
                        # Block live/in-play picks when we only have pre-game odds (TheRundown
                        # free tier = pre-match only; ParlayAPI/PropLine need API keys). A
                        # pre-game price on a now-live game is stale — the line may have moved
                        # significantly (e.g., Arizona -12.5 pre-game -> -7 live).
                        if c.get("live") and not c.get("_from_live_call"):
                            c["stale_odds"] = True
                            c["ctx"]["stale_odds_min"] = "live_no_live_odds"
                            c["stale_odds"] = True
                            c["ctx"]["stale_odds_min"] = round(age_min, 1)
            except Exception as e:
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1480: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
        # Attach 2-3 sentence rationale + one-line why to every candidate so Telegram picks/props
        # digests render summaries instead of the generic "model vs market" fallback.
        for c in sport_cands:
            picks_mod.attach_reason(c, c.get("ctx", {}) or {})
        print(f"[DIAG-SPORT {sport}] score_slate produced {len(sport_cands)} candidates", flush=True)
        cands.extend(sport_cands)
        slate_event_ids.setdefault(sport, []).extend(e.get("id") for e in events if e.get("id"))
    # Only score picks for games happening today or tomorrow (UTC). The Odds API returns
    # the whole upcoming slate (NFL midweek = days out); those prices are stale by game time.
    _today = datetime.datetime.now(datetime.timezone.utc).date()  # UTC date — credit ledger (db.daily_credits) is UTC-keyed via gmtime, so the window must be UTC too; machine local time (EST) is irrelevant here
    # ESPN in-play set per sport (free scoreboard status.state == 'in') — the truth source for "actually live"
    # Stores {event_id: {home_team, away_team}} for fallback name matching when event_id lookup fails
    _inplay_espn = {}
    try:
        for _sp in todays:
            _sb = espn.scoreboard(_sp) or {}
            if _sb.get("_espn_error"):
                continue
            _entries = {}
            for _ev in _sb.get("events") or []:
                _comp = (_ev.get("competitions") or [{}])[0]
                _st = (_comp.get("status") or {}).get("type") or {}
                if _st.get("state") == "in":
                    _eid = _ev.get("id")
                    if _eid:
                        _teams = {}
                        for _ct in (_comp.get("competitors") or []):
                            _team_obj = _ct.get("team") or {}
                            _tname = _team_obj.get("displayName") or _team_obj.get("shortDisplayName") or _team_obj.get("name")
                            if _tname:
                                if _ct.get("homeAway") == "home":
                                    _teams["home"] = _tname
                                elif _ct.get("homeAway") == "away":
                                    _teams["away"] = _tname
                        _entries[_eid] = _teams
            if _entries:
                _inplay_espn[_sp] = _entries
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1501: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    def _is_actually_live(c):
        # commence_time in the past is necessary but NOT sufficient (postponed games keep stale commence_time) —
        # require ESPN to say the event is in progress before labeling [LIVE in-play]
        e_eid, _ = schedule_mod.match_espn_event(c.get("sport", ""), c.get("event_id", ""))
        _sp = c.get("sport", "")
        # Primary: match by ESPN event ID
        if e_eid and e_eid in _inplay_espn.get(_sp, ()):
            return True
        # Fallback: match by team names from event_label against ESPN scoreboard (covers cases where
        # Odds API event_id doesn't map to ESPN, or Odds API quota is exhausted)
        _el = c.get("event_label", "")
        _entries = _inplay_espn.get(_sp, {})
        if _el and _entries:
            _parts = [_p.strip() for _p in re.split(r"\s+@\s+|\s+vs\s+|\s+vs\.\s+", _el, flags=re.IGNORECASE)]
            if len(_parts) == 2:
                _a, _b = _parts[0].lower(), _parts[1].lower()
                for _eid, _teams in _entries.items():
                    _h = (_teams.get("home") or "").lower()
                    _v = (_teams.get("away") or "").lower()
                    # Substring match: "Ole Miss" matches "Ole Miss Rebels", etc.
                    # Normalize via alias map for abbreviated names like "USC" vs "Southern California Trojans"
                    _h_norm = _norm_team_name(_h)
                    _v_norm = _norm_team_name(_v)
                    _a_norm = _norm_team_name(_a)
                    _b_norm = _norm_team_name(_b)
                    _h_match = _h_norm == _a_norm or _a_norm in _h_norm or _h_norm in _a_norm
                    _v_match = _v_norm == _b_norm or _b_norm in _v_norm or _v_norm in _b_norm
                    if _h_match and _v_match:
                        return True
                    # Also check swapped order
                    _h_match2 = _h == _b or _b in _h or _h in _b
                    _v_match2 = _v == _a or _a in _v or _v in _a
                    if _h_match2 and _v_match2:
                        return True
        return False
    def _in_window(c):
        ct = c.get("commence_time") or ""
        if not ct:
            return True
        try:
            ct_dt = datetime.datetime.fromisoformat(ct.replace("Z", "+00:00"))
            now = datetime.datetime.now(datetime.timezone.utc)
            # --- Betting-window timing enforcement (config: betting_window) ---
            # Bet closer to game time for better info (lineups/injuries/weather known).
            # Too early = stale info; too close = may miss late news / can't get down.
            _bw = cfg.get("betting_window") or {}
            if _bw.get("enabled", True):
                _min_min = float(_bw.get("min_minutes_before_start", 30))
                _max_min = float(_bw.get("max_minutes_before_start", 180))
                _pref_min = float(_bw.get("prefer_minutes_before_start", 60))
                _allow_within = float(_bw.get("allow_within_minutes", 15))
                _mins_until = (ct_dt - now).total_seconds() / 60.0
                if ct_dt < now:
                    # game already started — mark live/final as before
                    c["live"] = _is_actually_live(c)
                    if now - ct_dt > datetime.timedelta(hours=3):
                        c["final"] = True
                    return True
                # last-minute edge: always allow within allow_within_minutes
                if _mins_until <= _allow_within:
                    c["_bet_timing"] = "last_minute"
                elif _mins_until < _min_min:
                    # too close to start (outside last-minute edge) — skip
                    c["_bet_timing"] = "too_close"
                    return False
                elif _mins_until > _max_min:
                    # too early — stale info, skip
                    c["_bet_timing"] = "too_early"
                    return False
                else:
                    # within the window; note how close to the preferred minute
                    c["_bet_timing"] = "window"
                    c["_bet_timing_delta"] = abs(_mins_until - _pref_min)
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
                        _mprob = c.get("model_prob", 0.5)
                        _price = c.get("price") or 0
                        _d = om.american_to_decimal(_price) if _price else 2.0
                        _middles.append({
                            "event_id": _eid,
                            "sport": c.get("sport", ""),
                            "market": _mkt,
                            "side": _side,
                            "point": _cur_point,
                            "price": c.get("price"),
                            "model_prob": _mprob,
                            "implied": c.get("implied", 0.5),
                            "edge": _mprob - (1.0 / _d),
                            "ev": _mprob * _d - 1.0,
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
                try:
                    _pt = float(_pt)
                except (TypeError, ValueError):
                    continue
                # Teaser moves line _teaser_pts in bettor's favor:
                # favorite (-7.5 -> -1.5) and underdog (+1.5 -> +7.5) both add points
                _teased_pt = _pt + _teaser_pts
                # Count key numbers crossed between original and teased line
                _crossed = [float(k) for k in _kn if (_pt - k) * (_teased_pt - k) < 0]
                if len(_crossed) >= 1:
                    _tprob = c.get("model_prob", 0.5)
                    _tprice = c.get("price") or 0
                    _td = om.american_to_decimal(_tprice) if _tprice else 2.0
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
                        "edge": _tprob - (1.0 / _td),
                        "ev": _tprob * _td - 1.0,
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
    # Agents archived (agent/): RegimeDetection + SharpMoneyTracker not used in run path.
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
                    live = _tr_live.fetch_live_events_compatible(db, sport, bookmakers=cfg["bookmakers"], markets=("spreads", "totals", "h2h"), budget=budget - live_spent, credits=min(3, live_cap - live_spent))
                    if live:
                        print(f"[Main] {sport}: TheRundown live fallback fetched {len(live)} in-play events", flush=True)
                else:
                    live = odds_api.live_odds(db, sport, bookmakers=cfg["bookmakers"], markets=("spreads", "totals", "h2h"), budget=budget - live_spent, credits=min(3, live_cap - live_spent))  # spreads + totals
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
        # Set model_prob for any pick with crushed probability (below breakeven) before
        # calibration runs. Calibration is trained on paid odds and would crush fallback
        # pick probabilities (breakeven+0.05) down to ~0.387, killing all fallback edges.
        if c.get("model_prob", 0) < 0.49 and c.get("price"):
            c["model_prob"] = om.breakeven_pct(c["price"]) + 0.05
            c["fallback_degraded"] = True  # mark so Platt/temp skip it too
        # Fallback picks: skip calibration entirely - MC gate + Beta uncertainty decide.
        # Apply free MatchPrior external confidence cross-check to boost/reduce prob.
        _mp_conf = None
        if _fc:
            try:
                _mp_res = _fc.fetch_match_prior(c.get("sport", ""), c.get("home_team", ""), c.get("away_team", ""))
                if _mp_res:
                    _mp_conf = _mp_res.get("confidence")
                    if c.get("market", "") == "h2h":
                        _pick_side = c.get("side_team", "").lower()
                        _home = c.get("home_team", "").lower()
                        if _pick_side == _home:
                            _mp_mp = _mp_res.get("home_win", 0.5)
                        elif _pick_side == c.get("away_team", "").lower():
                            _mp_mp = _mp_res.get("away_win", 0.5)
                        else:
                            _mp_mp = None
                        if _mp_mp is not None:
                            _mp_boost = _fc.confidence_boost(_mp_mp, _mp_conf)
                            c["mp_confidence"] = _mp_conf
                            c["model_prob"] = max(c.get("model_prob", 0.5), _mp_boost)
            except Exception:
                pass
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
    # Platt scaling per market family — corrects the inverted prop model
    # (graded paper props showed higher model_prob = lower actual win rate).
    # Applied after ledger calibration; identity fallback if no coefficients.
    try:
        from statscout.engine.platt import calibrate as _platt_calibrate
        for _c in _calibrated:
            if _c.get("fallback_source") or _c.get("fallback_degraded") or _c.get("model_prob", 0) < 0.49:
                continue
            _mp = _c.get("model_prob", 0.5)
            _mkt = _c.get("market", "")
            _c["model_prob"] = _platt_calibrate(_mp, _mkt)
            _c["edge"] = _c["model_prob"] - _c.get("implied", 0.5)
            _c["ev"] = om.ev_per_unit(_c["model_prob"], _c["price"], 0.0)
    except Exception as _e:
        import sys as _sys
        print(f"WARN Platt calibration skipped: {_e}", file=_sys.stderr)
    # Temperature scaling — final softening pass after Platt. Family-scoped (h2h/spreads/totals/props),
    # softens overconfident probabilities (T > 1). Returns identity when < MIN_LEDGER settled rows
    # or T == 1.0. No extra API spend — reads from settled ledger only.
    try:
        from statscout.engine.calibrate import temperature_calibrate as _temp_cal, _market_family as _mf
        for _c in _calibrated:
            if _c.get("fallback_source") or _c.get("fallback_degraded") or _c.get("model_prob", 0) < 0.49:
                continue
            _mp = _c.get("model_prob", 0.5)
            _mkt = _c.get("market", "")
            _c["model_prob"] = _temp_cal(db, _mp, _mkt)
            _c["edge"] = _c["model_prob"] - _c.get("implied", 0.5)
            _c["ev"] = om.ev_per_unit(_c["model_prob"], _c["price"], 0.0)
    except Exception as _e:
        import sys as _sys
        print(f"WARN temperature calibration skipped: {_e}", file=_sys.stderr)
    # Safety cap: model_prob must never ship at 1.0 (EV breaks) or above 0.70
    # (heavy favorites don't make money — one -1400 loss wipes out ~14 wins).
    # Combined with min_edge: 0.08, this blocks any pick where implied prob
    # exceeds ~62% (price worse than roughly -163).
    for _c in _calibrated:
        _mp = max(0.01, min(0.70, float(_c.get("model_prob", 0.5))))
        _c["model_prob"] = _mp
        _c["edge"] = _mp - _c.get("implied", 0.5)
        _c["ev"] = om.ev_per_unit(_mp, _c.get("price", 0), 0.0)
    # ML retraining loop — sklearn GradientBoostingClassifier trained on settled
    # results (model_prob, edge, implied, entry_price, category_scores) with
    # isotonic calibration. Blends ML probability with calibrated probability
    # to replace hand-tuned weights with data-learned probabilities.
    _ml_cfg = cfg.get("ml_retrain", {})
    _ml_enabled = bool(_ml_cfg.get("enabled", False))
    _ml_blend = float(_ml_cfg.get("blend_weight", 0.5))
    _ml_model = None
    _ml_scaler = None
    _ml_q_low = None
    _ml_q_high = None
    _ml_feats = None
    if _ml_enabled and _calibrated:
        try:
            from statscout.engine.ml_retrain import load_model, predict as _ml_predict, predict_with_interval as _ml_predict_ci
            _db_path = cfg.get("db_path", "statscout.db")
            _loaded = load_model(_db_path)
            if _loaded:
                _ml_model, _ml_scaler, _ml_q_low, _ml_q_high, _ml_feats = _loaded
        except Exception:
            _ml_model = None
    if _ml_model is not None and _ml_scaler is not None:
        _ml_n = 0
        _ml_n_ci = 0
        for _c in _calibrated:
            # Fallback picks: ML model trained on paid odds would crush fallback
            # probabilities (breakeven+0.05) down below breakeven, killing all
            # fallback pick edges — skip blending, keep formation-time prob.
            if _c.get("fallback_source") or _c.get("fallback_degraded"):
                continue
            _cs = _c.get("category_scores") or {}
            _price = _c.get("entry_price") or _c.get("best_price") or _c.get("price") or 0
            try:
                if _price > 0:
                    _ip = 100.0 / (_price + 100.0)
                else:
                    _ip = abs(_price) / (abs(_price) + 100.0)
            except Exception:
                _ip = 0.5
            _ml_feats_dict = {
                "model_prob": _c.get("model_prob", 0.5),
                "edge": _c.get("edge", 0.0),
                "implied_prob": _c.get("implied", _ip),
                "entry_price_norm": _ip,
                "cat_matchup": float((_cs.get("matchup") if isinstance(_cs, dict) else 0.5) or 0.5),
                "cat_context": float((_cs.get("context") if isinstance(_cs, dict) else 0.5) or 0.5),
                "cat_roster_news": float((_cs.get("roster_news") if isinstance(_cs, dict) else 0.5) or 0.5),
                "cat_market_clv": float((_cs.get("market_clv") if isinstance(_cs, dict) else 0.5) or 0.5),
            }
            _ml_p = _ml_predict(_ml_model, _ml_scaler, _ml_feats_dict)
            if _ml_p is not None:
                # Blend ML prob with calibrated prob: blend_weight controls trust in ML
                _c["model_prob"] = (1.0 - _ml_blend) * _c.get("model_prob", 0.5) + _ml_blend * _ml_p
                _c["edge"] = _c["model_prob"] - _c.get("implied", 0.5)
                _c["ev"] = om.ev_per_unit(_c["model_prob"], _c["price"], 0.0)
                _c["ml_blended"] = True
                _ml_n += 1
            # Item 2: Confidence interval — only ship if lower bound of PI clears edge floor
            _ci = _ml_predict_ci(_ml_model, _ml_scaler, _ml_q_low, _ml_q_high, _ml_feats_dict)
            if _ci is not None:
                _c["ml_p_low"] = _ci["p_low"]
                _c["ml_p_high"] = _ci["p_high"]
                _c["ml_ci_width"] = _ci["interval_width"]
                # Confidence-adjusted edge: use lower bound of PI for edge calc
                _c["edge_ci_low"] = _ci["p_low"] - _c.get("implied", _ip)
                _ml_n_ci += 1
        if _ml_n:
            print(f"[ML-RETRAIN] blended {_ml_n} picks with sklearn model (blend={_ml_blend})", flush=True)
        if _ml_n_ci:
            print(f"[ML-CI] {_ml_n_ci} picks with 90% prediction interval", flush=True)
    # 2026-12-20: walk-forward certification gate (arXiv 2303.06021: WF certification > in-sample).
    # Fit Platt on pre-split rows, measure held-out Brier per market family. Families whose held-out
    # Brier does NOT beat raw baseline have no proven calibration — raise their edge floor so
    # degraded models can't manufacture fake edges. Fail-open: families with no cert entry keep
    # current behavior.
    _wf_fail_families: set = set()
    _wf_min_train = int(cfg.get("wf_min_train", 30))
    _wf_min_test = int(cfg.get("wf_min_test", 10))
    try:
        _wf_result = calibrate.walk_forward_cert(db, min_train=_wf_min_train, min_test=_wf_min_test)
        for _fam, _cert in _wf_result.items():
            if not _cert.get("ok", True):
                _wf_fail_families.add(_fam)
                print(f"[WF-CERT] {_fam}: NOT CERTIFIED (wf_brier={_cert.get('brier_wf')}, raw_brier={_cert.get('brier_raw')}) — raising edge floor", flush=True)
            else:
                print(f"[WF-CERT] {_fam}: certified (wf_brier={_cert.get('brier_wf')}, raw_brier={_cert.get('brier_raw')}, n_train={_cert.get('n_train')}, n_test={_cert.get('n_test')})", flush=True)
    except Exception as _e:
        import sys as _sys
        print(f"WARN walk-forward cert skipped: {_e}", file=_sys.stderr)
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
            # Benter model-market blend: shrink calibrated model_prob toward market implied
            # when CLV evidence is thin. With no settled data (w=0.5), big-odds underdogs
            # (e.g. Butler +270 at 59%) get pulled down toward the market's 26%, fixing
            # the inflated-probability problem that put bad-data picks at the top of the feed.
            # Fallback picks already carry a dedicated 4.5c edge proxy gate (CLV confirm for
            # fallback_degraded); skip blending to avoid double-penalizing on day 1.
            if _c16.get("fallback_degraded"):
                _c16["edge"] = _c16["model_prob"] - _c16.get("implied", 0.5)
                continue
            _imp = _c16.get("implied", 0.5)
            _c16["model_prob"] = _w16 * _c16["model_prob"] + (1.0 - _w16) * _imp
            _c16["edge"] = _c16["model_prob"] - _imp
            _c16["ev"] = om.ev_per_unit(_c16["model_prob"], _c16["price"], 0.0)
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:2754: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
    cands = _calibrated
    # CLV-weighted per-pick edge — CLV predicts realized profit 1:1 (slope 1.02, Open Family
    # Office 98k matches). Boost picks in families with positive recent CLV, shrink picks in
    # families with negative recent CLV. Weight grows with settled n toward 100.
    _clvew_cfg = cfg.get("clv_edge_weight", {})
    if _clvew_cfg.get("enabled", True) and cands:
        _clvew_weight = float(_clvew_cfg.get("weight", 0.25))
        _clvew_lookback = int(_clvew_cfg.get("lookback", 100))
        _clvew_min_n = int(_clvew_cfg.get("min_n", 10))
        try:
            _clv_rc = clv_mod.rolling_clv(db, limit=_clvew_lookback) or {}
            _by_mkt = _clv_rc.get("by_market") or {}
            _fam_clv = {}  # family -> avg_delta
            for _mk, _stats in _by_mkt.items():
                _fam = _mf(_mk) if _mk else ""
                if _fam not in _fam_clv:
                    _fam_clv[_fam] = []
                _fam_clv[_fam].append(_stats.get("avg_delta", 0.0))
            _fam_avg_clv = {k: sum(v) / len(v) for k, v in _fam_clv.items() if len(v) > 0}
            _clvew_n = 0
            for _c in cands:
                _mkt = _c.get("market", "")
                _fam = _mf(_mkt) if _mkt else ""
                _fam_avg = _fam_avg_clv.get(_fam)
                if _fam_avg is None:
                    continue
                _fam_stats = _by_mkt.get(_mkt, {})
                if _fam_stats.get("n", 0) < _clvew_min_n:
                    continue
                _c["edge"] = round(max(0.0, _c.get("edge", 0) + _clvew_weight * _fam_avg), 4)
                _c["ev"] = om.ev_per_unit(_c.get("model_prob", 0.5), _c.get("price", 0), 0)
                _c["clv_edge_boost"] = round(_clvew_weight * _fam_avg, 4)
                _clvew_n += 1
            if _clvew_n:
                print(f"[CLV-EDGE] weighted {_clvew_n} picks by family recent CLV", flush=True)
        except Exception as _e:
            import sys as _sys; print(f"WARN CLV-edge weighting skipped: {_e}", file=_sys.stderr)
    # Raise edge floor for uncertified market families — degraded calibration can't be trusted.
    if _wf_fail_families:
        _wf_edge_penalty = float(cfg.get("wf_edge_penalty", 0.02))
        for _c in cands:
            _mkt = _c.get("market", "")
            _fam = _mf(_mkt) if _mkt else ""
            if _fam in _wf_fail_families:
                _c["edge"] = max(_c.get("edge", 0) - _wf_edge_penalty, 0)
                _c["ev"] = om.ev_per_unit(_c.get("model_prob", 0.5), _c.get("price", 0), 0)
                _c["wf_uncertified"] = True
    # Max line movement allowed from open to current — blocks stale delayed odds
    _max_line_move_cfg = cfg.get("max_line_move_points") or {}
    _default_max_move = float(_max_line_move_cfg.get("default", 2.0))

    # Attach CLV close price and line-movement direction to candidates BEFORE gating so the
    # clv_confirm and line_against gates actually fire (they were showing 0 because the fields
    # were never populated). Uses latest/opening snapshots already in odds_snapshots from the
    # Pinnacle close fetch and odds-history calls — no extra API spend.
    try:
        for _c in cands:
            _eid = _c.get("event_id")
            _mkt = _c.get("market", "h2h")
            _side = _c.get("side")
            if not _eid or not _side:
                continue
            # CLV confirm: latest Pinnacle close for this side's market
            _snap = dbmod.latest_snapshot(db, _eid, _mkt, _side)
            if _snap and _snap.get("price") is not None:
                _c["_close_price"] = _snap["price"]
            # Line movement: opening vs current best price
            _open = dbmod.opening_snapshot(db, _eid, _mkt, _side)
            if _open and _open.get("price") is not None:
                _c["_open_price"] = _open["price"]
                _c["_line_change"] = om.breakeven_pct(_c.get("price") or 0) - om.breakeven_pct(_open["price"])
                # Block if line moved more than max allowed for this league (delayed odds can't react)
                _sport = _c.get("sport", "")
                _max_move = float(_max_line_move_cfg.get(_sport, _default_max_move))
                # Convert line movement to points: for spreads/totals, compare point directly
                # for moneylines, convert price move to implied prob diff
                if _mkt in ("spreads", "totals"):
                    _cur_point = float(_c.get("point") or 0)
                    _open_point = float(_open.get("point") or 0)
                    _point_diff = abs(_cur_point - _open_point)
                    if _point_diff > _max_move:
                        _c["_line_move_blocked"] = True
                        _c["_line_move_reason"] = f"line moved {_point_diff:.1f}pts from open {_open_point} (max {_max_move})"
                elif _mkt == "h2h":
                    # For h2h, price move > 20 cents is significant
                    _cur_price = float(_c.get("price") or 0)
                    _open_price = float(_open.get("price") or 0)
                    _price_diff = abs(_cur_price - _open_price)
                    if _price_diff >= 20:
                        _c["_line_move_blocked"] = True
                        _c["_line_move_reason"] = f"line moved {_price_diff:.0f}c from open {_open_price} (max 20c)"
    except Exception as e:
        import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:clv-attach: {type(e).__name__}", file=_sys.stderr)
        print(_tb.format_exc(), file=_sys.stderr)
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
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1621: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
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
                # _rest_days caches lists (list(dict.items())) — convert back to dicts
                _r = dict(_r) if not isinstance(_r, dict) else _r
                _d = dict(_d) if not isinstance(_d, dict) else _d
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
            print(f"[WATCHLIST] {w0.get('label')}: no live event id for {w0.get('sport')} today", flush=True)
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
                import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:1720: {type(e).__name__}", file=_sys.stderr)
                print(_tb.format_exc(), file=_sys.stderr)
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
                    print(f"[WATCHLIST] {w.get('label')}: skipped, watchlist cap {wl_cap}", flush=True)
                    continue
                else:
                    _before = dbmod.daily_credits_us(db)
                    data = odds_api.event_odds(db, w["sport"], w["event"], cfg["bookmakers"], w["markets"].split(","), budget=budget, credits=cost)
                    if data is None and dbmod.daily_credits_us(db) == _before:
                        print(f"[WATCHLIST] {w.get('label')}: budget-skip (credits today US {dbmod.daily_credits_us(db):.0f}/{budget:.0f} run cap, cost {cost}) — no paid prop call made", flush=True)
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
                print(f"[WATCHLIST] {w.get('label')}: no paid prop data (budget-skip or empty books) — GetOdds free props fallback", flush=True)
                from statscout.fetch import getodds_props as _gop
                print(f"[PROP-FETCH] {w.get('label')}: about to fetch GetOdds props for {w['sport']}", flush=True)
                try:
                    go_props = _gop.fetch_sport_props(w["sport"], use_cache=True)
                except Exception as _e:
                    print(f"[PROP-FETCH] {w.get('label')}: GetOdds fetch error: {type(_e).__name__}", flush=True)
                    go_props = []
                print(f"[PROP-FETCH] {w.get('label')}: GetOdds returned {len(go_props) if go_props else 0} props for {w['sport']}", flush=True)
                if not go_props:
                    print(f"[PROP-FETCH] {w.get('label')}: GetOdds returned 0 props — API down, rate-limited, or no props for {w['sport']} today", flush=True)
                    continue
                # Filter to this watchlist event by the CANDIDATE's teams ("A vs B" label) —
                # the watchlist label is just the league name ("NBA"), which matches nothing.
                # Priority: candidate's _teams field ("A vs B") > event_label > watchlist label.
                _wlabel = (_cev or {}).get("_teams") or (_cev or {}).get("event_label") or w.get("label", "")
                _wteams = [t.strip() for t in _wlabel.replace(" @ ", " vs ").split(" vs ") if t.strip()]
                if not _wteams and _cev:
                    # Last resort: try home/away teams from candidate
                    _ht = _cev.get("home_team") or _cev.get("_teams_home")
                    _at = _cev.get("away_team") or _cev.get("_teams_away")
                    if _ht and _at:
                        _wteams = [_ht, _at]
                ev_props = _gop.match_props_for_event(go_props, _wteams[0] if _wteams else "", _wteams[1] if len(_wteams) > 1 else "")
                _ev_verified = bool(ev_props)  # unmatched slice props have no verified event/team — summaries suppress event-attributed facts for them
                if ev_props:
                    # Matched props for this watchlist event — process them normally below.
                    _match_msg = f"matched {len(ev_props)} props"
                else:
                    # No match for this watchlist event's teams. Don't ship random props from
                    # other games — instead, build candidate events from GetOdds props grouped
                    # by their actual game, so we ship props for games that actually have data.
                    # Process each distinct GetOdds event as its own watchlist event entry.
                    _by_event: dict = {}
                    for p in go_props:
                        _ev_name = p.get("event") or ""
                        if not _ev_name:
                            continue
                        _by_event.setdefault(_ev_name, []).append(p)
                    _matched_n = 0
                    for _ev_name, _ev_props in _by_event.items():
                        _ev_teams = [t.strip() for t in _ev_name.replace(" @ ", " vs ").split(" vs ") if t.strip()]
                        _home = _ev_teams[0] if len(_ev_teams) > 0 else ""
                        _away = _ev_teams[1] if len(_ev_teams) > 1 else ""
                        _fb_ev = {
                            "id": f"getodds_{w['sport']}_{_ev_name.replace(' ', '_').replace('@', 'at')}",
                            "sport": w["sport"],
                            "label": _ev_name,
                            "game": {"roster": 0.5, "teams": _ev_name, "watchlist": True,
                                     "player_stats": _stats_by_sport.get(w["sport"], {}),
                                     "player_last5": _last5_by_sport.get(w["sport"], {}),
                                     "player_gamelog": _gamelog_by_sport.get(w["sport"], {}),
                                     "absence_delta": _absence_by_sport.get(w["sport"], {}),
                                     "team_history": _team_history(w["sport"]),
                                     "pos_def": _posdef_by_sport.get(w["sport"], {}),
                                     "home_team": _home, "away_team": _away},
                            "sides": [],
                            "home_team": _home,
                            "away_team": _away,
                        }
                        # Rest/density context for both teams:
                        _rmap_f, _dmap_f = _wl_rest_density(w["sport"])
                        for _sk_f, _tm_f in (("home_team", _home), ("away_team", _away)):
                            _tnw_f = _nwl(_tm_f)
                            if _tnw_f in _rmap_f:
                                _fb_ev["game"][f"rest_{_sk_f}"] = _rmap_f[_tnw_f]
                            if _tnw_f in _dmap_f:
                                _fb_ev["game"][f"density_{_sk_f}"] = _dmap_f[_tnw_f]
                        def _resolve_getodds_team(_hint, _teams=_ev_teams):
                            # GetOdds rows carry a team hint (name/abbr-ish) — resolve to an event team or ""
                            if not _hint or len(_teams) < 2:
                                return ""
                            _hn = _nwl(str(_hint))
                            for _t in _teams:
                                _tn = _nwl(_t)
                                if _hn and _tn and (_hn == _tn or _hn in _tn or _tn in _hn):
                                    return _t
                            return ""
                        for p in _ev_props:
                            player = p["player"]
                            market = p["market"]
                            point = p["point"]
                            _pteam = _resolve_getodds_team(p.get("team"), _ev_teams)
                            _popp = next((t for t in _ev_teams if t and _pteam and t != _pteam), "") if _pteam else ""
                            # Over side
                            _fb_ev["sides"].append({
                                "name": f"{player} Over",
                                "price": p["price_over"], "market": market, "point": point,
                                "prop_player": player, "prop_side": "Over",
                                "side_team": player,
                                "prop_team": _pteam, "opponent": _popp, "event_verified": True,
                                "source": "getodds",
                            })
                            # Under side
                            _fb_ev["sides"].append({
                                "name": f"{player} Under",
                                "price": p["price_under"], "market": market, "point": point,
                                "prop_player": player, "prop_side": "Under",
                                "side_team": player,
                                "prop_team": _pteam, "opponent": _popp, "event_verified": True,
                                "source": "getodds",
                            })
                        # Score this GetOdds-built event as a watchlist prop event
                        _fctx = _ctx_by_sport.get(w["sport"], ctx)
                        _sc = score.score_slate([_fb_ev], _fctx, prop_weights, db=db, market_weights=market_weights or {"h2h": prop_weights})
                        for c in _sc:
                            c["side_team"] = c.get("prop_player", "")
                            c["espn_event_id"] = f"getodds_{w['sport']}_{_ev_name.replace(' ', '_').replace('@', 'at')}"
                            c["opponent"] = c.get("_opponent_name") or c.get("opponent") or ""
                            c["ctx"] = _fctx
                            c["source"] = "getodds"
                            # Tag as fallback so pre-MC gates skip real-time CLV/lag checks
                            c["fallback_source"] = "getodds"
                            c["stale_odds"] = True
                            c["fallback_degraded"] = True
                        prop_cands.extend(_sc)
                        _matched_n += len(_ev_props)
                    if _matched_n:
                        print(f"[PROP-FALLBACK] {w.get('label')}: built props for {len(_by_event)} GetOdds events ({_matched_n} props)", flush=True)
                    else:
                        failures.append(f"watchlist {w.get('label')}: GetOdds props unmatched to event '{_wlabel}' — no usable props")
                    continue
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
                    # Mirror the paid branch's context copies so fallback props get rest/density/weather:
                    _rmap_f, _dmap_f = _wl_rest_density(w["sport"])
                    for _sk_f, _tm_f in (("home_team", _wteams[0]), ("away_team", _wteams[1])):
                        _tnw_f = _nwl(_tm_f)
                        if _tnw_f in _rmap_f:
                            ev["game"][f"rest_{_sk_f}"] = _rmap_f[_tnw_f]
                        if _tnw_f in _dmap_f:
                            ev["game"][f"density_{_sk_f}"] = _dmap_f[_tnw_f]
                    _cev_fb = next((e for e in (events or []) if e.get("game", {}).get("weather") and {e.get("home_team"), e.get("away_team")} == set(_wteams)), None)
                    if _cev_fb:
                        ev["game"]["weather"] = _cev_fb["game"]["weather"]
                def _resolve_getodds_team(_hint):
                    # GetOdds rows carry a team hint (name/abbr-ish) — resolve to an event team or ""
                    if not _hint or len(_wteams) < 2:
                        return ""
                    _hn = _nwl(str(_hint))
                    for _t in _wteams:
                        _tn = _nwl(_t)
                        if _hn and _tn and (_hn == _tn or _hn in _tn or _tn in _hn):
                            return _t
                    return ""
                for p in ev_props:
                    # GetOdds props have proper Over/Under sides — create two sides per prop
                    player = p["player"]
                    market = p["market"]
                    point = p["point"]
                    _pteam = _resolve_getodds_team(p.get("team")) if _ev_verified else ""
                    _popp = next((t for t in _wteams if t and _pteam and t != _pteam), "") if _pteam else ""
                    # Over side
                    ev["sides"].append({
                        "name": f"{player} Over",
                        "price": p["price_over"], "market": market, "point": point,
                        "prop_player": player, "prop_side": "Over",
                        "side_team": player,
                        "prop_team": _pteam, "opponent": _popp, "event_verified": _ev_verified,
                        "source": "getodds",
                    })
                    # Under side
                    ev["sides"].append({
                        "name": f"{player} Under",
                        "price": p["price_under"], "market": market, "point": point,
                        "prop_player": player, "prop_side": "Under",
                        "side_team": player,
                        "prop_team": _pteam, "opponent": _popp, "event_verified": _ev_verified,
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
                    # score-resolved opponent (true other team via prop_team) wins; never first-team guess
                    c["opponent"] = c.get("_opponent_name") or c.get("opponent") or ""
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
            # stamp the ESPN event id so grade_prop_picks can boxscore-grade these props without a
            # scoreboard scan (2026-12-02: 8 shipped props had empty espn_event_id and never graded)
            _w_espn = w_espn_id or ("" if not w.get("event") else (schedule_mod.match_espn_event(w["sport"], w["event"])[0] or ""))  # 2026-12-04: fallback so no prop ships with an empty espn_event_id (3 LaVine rows shipped empty and never graded)
            for c in sc:
                c["side_team"] = c.get("prop_player", "")
                c["espn_event_id"] = _w_espn or ""
                # score-resolved opponent (true other team via prop_team/_team) wins; never first-team guess
                c["opponent"] = c.get("_opponent_name") or c.get("opponent") or ""
                c["ctx"] = _ctx_by_sport.get(w["sport"], ctx)
            prop_cands.extend(sc)

    # ================== PICKS / PROPS / PARLAYS / SGPs ASSEMBLY ==================
    _run_id = f"run_{int(time.time())}"
    _rank_by = cfg.get("rank_by", "win_prob")

    # --- main picks: non-props from calibrated cands ---
    # teasers are multi-leg constructs built later by build_teasers(); never ship them as standalone picks
    # Block picks whose line moved more than max allowed from open (delayed odds can't react)
    main_cands = [
        c
        for c in cands
        if not c.get("market", "").startswith("player_")
        and c.get("market", "") != "spreads_teaser"
        and not c.get("_line_move_blocked")
    ]
    # --- props: player_* markets ---
    prop_cands_all = [
        c for c in cands if c.get("market", "").startswith("player_") and not c.get("_line_move_blocked")
    ] + [p for p in prop_cands if not p.get("_line_move_blocked")]
    prop_cands_before_filter = len(prop_cands_all)

    # Inline pick generation (replaces PicksAgent — avoids importing broken agents package)
    _picks_cfg = {
        # Win-rate-first gates from config.yaml (primary: win prob, edge is secondary)
        "max_pick_price": cfg.get("max_odds", -250),
        "min_pick_price": cfg.get("min_odds", -140),
        # Per-market price bands: don't bet heavy favorites (more negative than max) or big dogs (more positive than min)
        "max_pick_price_by_market": {"h2h": cfg.get("max_odds", -250), "spreads": -140, "totals": -140},
        "min_pick_price_by_market": {"h2h": cfg.get("min_odds", -140), "spreads": 250, "totals": 250},
        # RESEARCH: model is badly overconfident — higher model_prob = LOWER actual win rate
        # edge<0.05 + mp<0.55 = 83.1% win; edge>=0.08 + mp>=0.55 = 17.5% win
        # We SHIP picks where model_prob <= max_win_prob (model underconfident)
        # and DON'T ship where model_prob > max_win_prob (model overconfident)
        "min_model_prob": float(cfg.get("max_win_prob", 0.545)),   # primary gate: model_prob <= this (underselling model)
        "min_model_prob_totals": cfg.get("min_model_prob_totals", 0.57),
        "min_model_prob_spreads": cfg.get("min_model_prob_spreads", 0.55),
        "max_model_prob": cfg.get("max_model_prob", 0.95),   # never ship model_prob above this (overconfident)
        "max_model_prob_spreads": cfg.get("max_model_prob_spreads", 0.80),
        "min_edge_to_pick": cfg.get("min_edge_to_pick", 0.05),   # research: 5% edge floor keeps picks near historical win rate
        "min_edge_to_pick_by_market": cfg.get("min_edge_to_pick_by_market", {}),
        "edge_overrides": cfg.get("edge_overrides", {}),   # ledger-mined profitable bins, read back into gating
        "max_edge_to_pick": cfg.get("max_edge_to_pick", 0.15),  # cap outlier/bad-data picks
        "max_picks": cfg.get("max_picks", 15),
        "rank_by": _rank_by,
        "min_edge_to_pick_by_market": cfg.get("min_edge_to_pick_by_market", {}),
        "edge_overrides": cfg.get("edge_overrides", {}),   # ledger-mined profitable bins, read back into gating
        "max_edge_to_pick": cfg.get("max_edge_to_pick", 0.15),  # cap outlier/bad-data picks
        "max_picks": cfg.get("max_picks", 15),
        "rank_by": _rank_by,
    }
    # Directional over/under prop gates per market type.
    # Research: NBA unders hit ~51.3% vs overs ~48.7%; overs systematically overpriced.
    # Adjust floors per market/direction so overs need higher bar than unders.
    _prop_dir_adjust = (cfg.get("props", {}) or {}).get("prop_direction_adjust", {}) or {}
    # min_win_prob conditional on calibration evidence
    _settled_n_local = 0
    try:
        _sr = db.execute("SELECT COUNT(*) n FROM picks WHERE result IS NOT NULL AND result != 'void'").fetchone()
        _settled_n_local = _sr[0] if _sr else 0
    except Exception:
        pass
    # min_win_prob conditional on calibration evidence
    # RESEARCH: model is badly overconfident — higher model_prob = LOWER actual win rate
    # edge<0.05 + mp<0.55 = 83.1% win; edge>=0.08 + mp>=0.55 = 17.5% win
    # So we SHIP picks where model_prob <= max_win_prob (model underconfident)
    # and DON'T ship where model_prob > max_win_prob (model overconfident)
    _settled_n_local = 0
    try:
        _sr = db.execute("SELECT COUNT(*) n FROM picks WHERE result IS NOT NULL AND result != 'void'").fetchone()
        _settled_n_local = _sr[0] if _sr else 0
    except Exception:
        pass
    _max_win_prob_base = float(_picks_cfg["min_model_prob"])
    if _settled_n_local < 30:
        _max_win_prob_effective = 0.55  # just above breakeven at -110 (52.38%)
    else:
        _max_win_prob_effective = _max_win_prob_base
    _max_mp = _max_win_prob_effective
    _max_mp_totals = _picks_cfg["min_model_prob_totals"]
    print(f"[DIAG] settled picks={_settled_n_local} max_win_prob_effective={_max_win_prob_effective:.3f}", flush=True)
    _max_mp_spreads = _max_win_prob_effective   # separate from _max_mp to avoid overwrite
    _max_mp_prop_cap = _max_win_prob_effective   # separate from _max_mp to avoid overwrite
    _min_edge = _picks_cfg["min_edge_to_pick"]
    _max_edge = _picks_cfg["max_edge_to_pick"]
    _max_prop_edge = float(cfg.get("props_max_edge", 0.2))

    def _mkt_edge_floor(c, side=None):
        mkt = c.get("market", "")
        sport = c.get("sport", "")
        by_mkt = _picks_cfg.get("min_edge_to_pick_by_market") or {}
        # Exact stat-type keys first (player_pts, player_reb, etc.) before wildcard player_*
        if mkt in by_mkt:
            base_floor = float(by_mkt[mkt])
        else:
            for prefix, val in by_mkt.items():
                if prefix.endswith("*") and mkt.startswith(prefix[:-1]):
                    base_floor = float(val)
                    break
                if prefix == mkt:
                    base_floor = float(val)
                    break
            else:
                # ledger-mined edge_overrides: sport:market -> {min, max}
                _eo = _picks_cfg.get("edge_overrides") or {}
                _key = f"{sport}:{mkt}"
                if _key in _eo:
                    _entry = _eo[_key]
                    if isinstance(_entry, dict) and _entry.get("min") is not None:
                        base_floor = float(_entry["min"])
                    else:
                        base_floor = float(_picks_cfg.get("min_edge_to_pick", 0.05))
                else:
                    base_floor = float(_picks_cfg.get("min_edge_to_pick", 0.05))
        # MARKET EFFICIENCY: inefficient markets (implied deviates from model_prob) get lower
        # edge floor because the market is mispriced relative to our model. Efficient markets
        # keep the normal floor.
        _me = c.get("market_efficiency")
        if _me is not None:
            try:
                _me = float(_me)
                # inefficient market -> lower edge floor by up to 50%
                _discount = (_me - 0.5) * 0.5  # 0.75 -> -0.125 discount (lower floor)
                base_floor = max(0.01, base_floor - _discount)
            except (ValueError, TypeError):
                pass
        # FALLBACK SOURCE: free odds (TheRundown) are ~10 min stale — edge already
        # penalized by 0.03 at candidate formation; do not double-penalize here.
        # MC gate also relaxes edge floor by 50% for fallback picks.
        if c.get("fallback_source"):
            pass  # no additional edge floor penalty
        # DIRECTIONAL OVER/UNDER ADJUSTMENT: overs systematically overpriced — need higher bar
        # than unders (NBA unders hit ~51.3% vs overs ~48.7%). Apply per-market, per-direction.
        if side and mkt.startswith("player_") and _prop_dir_adjust:
            side_key = str(side).lower()
            if side_key in ("over", "o"):
                side_key = "over"
            elif side_key in ("under", "u"):
                side_key = "under"
            else:
                side_key = None
            if side_key:
                dir_cfg = None
                # Exact market match first
                if mkt in _prop_dir_adjust:
                    dir_cfg = _prop_dir_adjust[mkt].get(side_key)
                # Fallback to default
                if dir_cfg is None and "default" in _prop_dir_adjust:
                    dir_cfg = _prop_dir_adjust["default"].get(side_key)
                if dir_cfg:
                    edge_adj = float(dir_cfg.get("edge_adj", 0.0))
                    base_floor = max(0.01, base_floor + edge_adj)
        return base_floor

    def _mp_ceiling(c, side=None):
        """
        RESEARCH: model is badly overconfident — higher model_prob = LOWER actual win rate.
        edge<0.05 + mp<0.55 = 83.1% win; edge>=0.08 + mp>=0.55 = 17.5% win.
        We SHIP picks where model_prob <= ceiling (model underconfident = good)
        and DON'T ship where model_prob > ceiling (model overconfident).
        """
        mkt = c.get("market", "")
        # _max_win_prob_effective is 0.55 when <30 settled picks (just above -110 breakeven),
        # otherwise uses config max_win_prob (0.545). Never return > 0.9 — that ships
        # overconfident models that lose ~80%.
        if _settled_n_local < 30:
            base_ceil = _max_win_prob_effective
        elif "total" in mkt:
            base_ceil = _max_mp_totals
        elif "spread" in mkt:
            base_ceil = _max_mp_spreads
        elif mkt.startswith("player_"):
            base_ceil = float(cfg.get("props", {}).get("max_prop_prob", 0.545))  # props need <= 0.545
        else:
            base_ceil = _max_mp
        # DIRECTIONAL OVER/UNDER ADJUSTMENT: overs need LOWER bar than unders
        # (overs systematically overpriced, unders systematically underpriced)
        if side and mkt.startswith("player_") and _prop_dir_adjust:
            side_key = str(side).lower()
            if side_key in ("over", "o"):
                side_key = "over"
            elif side_key in ("under", "u"):
                side_key = "under"
            else:
                side_key = None
            if side_key:
                dir_cfg = None
                if mkt in _prop_dir_adjust:
                    dir_cfg = _prop_dir_adjust[mkt].get(side_key)
                if dir_cfg is None and "default" in _prop_dir_adjust:
                    dir_cfg = _prop_dir_adjust["default"].get(side_key)
                if dir_cfg:
                    win_prob_adj = float(dir_cfg.get("win_prob_adj", 0.0))
                    base_ceil = max(0.01, min(0.99, base_ceil + win_prob_adj))
        return base_ceil

    def _mp_ceil(c):
        mkt = c.get("market", "")
        if "spread" in mkt:
            return _max_mp_spreads
        return _max_mp

    def _price_band(c):
        mkt = c.get("market", "")
        mx = _picks_cfg["max_pick_price_by_market"].get(mkt, _picks_cfg["max_pick_price"])
        mn = _picks_cfg["min_pick_price_by_market"].get(mkt, _picks_cfg["min_pick_price"])
        return mx, mn

    def _key_num_boost(c):
        pt = c.get("point")
        if pt is None:
            return 0.0
        try:
            pt = float(pt)
        except (TypeError, ValueError):
            return 0.0
        try:
            keys = picks_mod.key_numbers_for(c.get("sport", ""))
        except Exception:
            keys = []
        if not keys:
            return 0.0
        return 0.02 if min(abs(abs(pt) - k) for k in keys) <= 0.5 else 0.0

    eligible = []
    # Guard: don't re-ship picks already paper-traded and pending settlement
    _open_pick_keys = set()
    try:
        _open_rows = db.execute(
            "SELECT sport, market, side, event_id FROM picks WHERE paper=1 AND result IS NULL"
        ).fetchall()
        for _r in _open_rows:
            _open_pick_keys.add((_r["sport"], _r["market"], _r["side"], _r["event_id"]))
    except Exception:
        _open_pick_keys = set()
    # Dedup within this run: one entry per game/market/side per run
    _seen_pick_keys = set()
    # Also block re-shipping props already paper-traded and pending settlement
    _open_prop_keys = set()
    try:
        _open_prop_rows = db.execute(
            "SELECT sport, market, prop_player, event_id FROM prop_picks WHERE paper=1 AND result IS NULL"
        ).fetchall()
        for _r in _open_prop_rows:
            _open_prop_keys.add((_r["sport"], _r["market"], _r["prop_player"], _r["event_id"]))
    except Exception:
        _open_prop_keys = set()
    for _ci, c in enumerate(main_cands):
        if _run_deadline and _t.monotonic() > _run_deadline:
            print(f"[main] run deadline hit — shipping eligible picks from this run, skipping remaining candidates", flush=True)
            break
        # Skip picks already paper-traded and pending settlement
        _c_key = (
            c.get("sport", ""),
            c.get("market", ""),
            c.get("side", c.get("outcome", "")),
            c.get("event_id", ""),
        )
        if _c_key in _open_pick_keys:
            continue
        # Dedup within this run: one entry per game/market/side per run
        if _c_key in _seen_pick_keys:
            continue
        _seen_pick_keys.add(_c_key)
        edge = c.get("edge", 0)
        mp = c.get("model_prob", 0)
        price = c.get("best_price") or c.get("price", 0)
        # model_price = price at fire time; gate compares current price vs this to
        # detect live line movement against the model before shipping.
        c["model_price"] = price
        _side = c.get("side", c.get("outcome", ""))
        # Item 2: Confidence interval — use lower bound of PI for gating when available
        # If ML CI says lower bound of win prob is below implied, we don't have real edge
        _ci_low = c.get("ml_p_low")
        _edge_ci_low = c.get("edge_ci_low")
        _is_fb = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
        # MC gate receives raw model_prob (not CI low). CI low only floors the pre-filter
        # edge/prob checks below; feeding CI low into simulation would crush adj_prob to
        # ~0.25 and reject every paid pick.
        mp_for_gate = mp
        edge_for_gate = edge
        if _is_fb:
            # Fallback picks: raw model_prob/edge (CI bounds create negative edges).
            # Fallback picks from TheRundown may not have model_prob set (default 0),
            # which would make MC gate compute adj_prob≈0 and reject everything.
            # Set to breakeven+0.05 so MC gate evaluates them; Beta uncertainty decides.
            if mp <= 0.0:
                mp_for_gate = min(0.99, om.breakeven_pct(price) + 0.05)
        elif _ci_low is not None:
            # For paid picks with CI bounds, still use raw edge for pre-filter --
            # the MC gate applies Beta uncertainty (conservative 5th percentile)
            # so double-penalizing with CI low rejects everything.
            edge_for_gate = edge
        # Attach live game state (score/time/period) for in-play picks so the
        # context-aware Monte Carlo re-anchors to the actual rest-of-game state
        # instead of the pregame prior.
        _live_state = None
        _live_score = None
        if c.get("live"):
            _espn_eid = c.get("espn_event_id")
            if not _espn_eid and c.get("event_id"):
                try:
                    _espn_eid, _ = schedule_mod.match_espn_event(c.get("sport", ""), c.get("event_id"))
                except Exception:
                    _espn_eid = None
            if _espn_eid:
                try:
                    _ls = espn.live_game_state(c.get("sport", ""), _espn_eid)
                    if _ls:
                        _live_state = _ls.get("state")
                        _live_score = (_ls.get("home_score"), _ls.get("away_score")) if (
                            _ls.get("home_score") is not None and _ls.get("away_score") is not None
                        ) else None
                        c["live_state"] = _ls
                except Exception:
                    pass

        # Item 8: Monte Carlo simulation gate — simulate thousands of outcomes
        # based on model-implied win probability, adjusted for full context:
        # injuries, weather, roster news, rest/travel, and — for live picks —
        # the actual rest-of-game state (score, time remaining, period).
        # Only ship picks where MC shows positive expected value with high
        # confidence (P(profit) > 55%).
        _mc_cfg = cfg.get("monte_carlo", {})
        _mc_enabled = bool(_mc_cfg.get("enabled", True))
        _mc_min_prob_profit = float(_mc_cfg.get("min_prob_profit", 0.55))
        _mc_n_sims = int(_mc_cfg.get("n_simulations", 5000))
        _mc_n = 0
        _mc_dropped = 0
        if _mc_enabled and mp_for_gate is not None and price is not None:
            try:
                _is_fb = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
                # Fallback picks: looser MC gate — delayed free odds can't hit paid
                # edge/profit bars; Beta uncertainty applied inside simulator.
                # Edge already penalized 0.03 at formation — use half floor to avoid
                # double-penalizing fallback picks.
                _pick_min_edge = float(_mkt_edge_floor(c, _side))
                _pick_min_pp = _mc_min_prob_profit
                # Live odds sensitivity — skip if line moved against model since it fired.
                # Pinnacle sharp lines are real-time, so a line move is real signal.
                _live_check = _price_moved_against(
                    c.get("model_price", price),
                    price,
                    max_move_cents=float(_mc_cfg.get("max_move_cents", 10)),
                )
                if _live_check and _live_check["moved_against"]:
                    _mc_dropped += 1
                    _c["mc_reject_reason"] = f"live odds moved {_live_check['move_cents']:+.1f}c against model"
                    continue
                # Sharp-book lag detection — pass-through when no Pinnacle data.
                _lag_check = _sharp_book_lag_gate(c)
                if _lag_check is not None and not _lag_check["pass"]:
                    _mc_dropped += 1
                    _c["mc_reject_reason"] = _lag_check["reason"]
                    continue
                _mc_result = _mc_gate_ctx(
                    {**c, "model_prob": mp_for_gate, "price": price},
                    c.get("ctx") or {},
                    min_edge=_pick_min_edge,
                    min_prob_profit=_pick_min_pp,
                    n_simulations=_mc_n_sims,
                    check_live_odds=True,
                    sport=c.get("sport", ""),
                    side_team=c.get("side_team"),
                    side=_side,
                    market=c.get("market", ""),
                    point=c.get("point"),
                    is_live=bool(c.get("live")),
                    live_state=_live_state,
                    live_score=_live_score,
                    venues=c.get("book_prices") or {},
                    db_conn=db,
                )
                _mc_n += 1
                if not _mc_result["pass"]:
                    _mc_dropped += 1
                    _c["mc_reject_reason"] = _mc_result["reason"]
                    print(f"[PICK-MC-DROP] event={c.get('event_id','')} market={c.get('market','')} price={price} mp={mp_for_gate:.3f} edge={edge_for_gate:+.3f} reason={_mc_result['reason']}", flush=True)
                    continue
                _c["mc_sim"] = _mc_result["sim"]
                _c["mc_edge"] = _mc_result["sim"]["edge"]
                _c["mc_prob_profit"] = _mc_result["sim"]["prob_profit"]
                _c["mc_expected_value"] = _mc_result["sim"]["expected_value"]
                # Item 4: Kelly sizing from Monte Carlo variance — size smaller when uncertainty is high
                # Item 4b: High-variance NCAAB spreads size smaller — extreme spreads
                # (>10 pts) have higher margin prediction error, so cap kelly lower.
                _max_kelly = float(_mc_cfg.get("max_kelly", 0.05))
                _mkt = c.get("market", "")
                _sport = c.get("sport", "")
                _point = c.get("point")
                if _sport == "americanfootball_ncaaf" and _mkt == "spreads" and _point is not None:
                    try:
                        if abs(float(_point)) >= 10.0:
                            _max_kelly = min(_max_kelly, 0.025)  # half Kelly for large NCAAB spreads
                    except (TypeError, ValueError):
                        pass
                _kelly_result = _kelly_from_mc(
                    _mc_result["sim"],
                    price,
                    kelly_fraction=float(_mc_cfg.get("kelly_fraction", 0.25)),
                    max_kelly=_max_kelly,
                )
                _c["kelly_fraction"] = round(_kelly_result["kelly_fraction"], 4)
                _c["kelly_units"] = round(_kelly_result["kelly_units"], 4)
                _c["kelly_from_mc"] = True
            except Exception as _e:
                import sys as _sys
                print(f"WARN swallowed Monte Carlo gate: {_e}", file=_sys.stderr)
        # Hard edge floor — never ship picks the market prices as more likely than the model
        min_edge = _mkt_edge_floor(c, _side)
        # Item 4c: High-spread penalty — extreme spreads (>10 pts) have higher margin
        # prediction error, so require a wider edge to ship (ODU -14.5 lost at +8.3% edge).
        _spread_mkt = c.get("market", "")
        _spread_point = c.get("point")
        if _spread_mkt == "spreads" and _spread_point is not None:
            try:
                if abs(float(_spread_point)) >= 10.0:
                    min_edge = max(min_edge, 0.10)
            except (TypeError, ValueError):
                pass
        _is_fb = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
        # Combat sports never ship below 0.08 edge — −950 to −1600 favorites with
        # ~0.003 edge are not bets, they're donations. Full floor applies even
        # for fallback sources.
        if c.get("sport") in ("boxing_boxing", "mma_mixed_martial_arts"):
            min_edge = max(min_edge, 0.08)
        # Team-form edge floor: losing-streak teams need wider edge to ship
        _ctx = c.get("ctx") or {}
        _streak = _ctx.get("streak", 0)
        try:
            _streak = int(_streak)
        except (TypeError, ValueError):
            _streak = 0
        if _streak < 0:
            min_edge = max(min_edge, min(0.15, abs(_streak) * 0.01))
        # Fallback picks already had edge penalized 0.03 at formation (TheRundown delayed odds).
        if edge_for_gate < min_edge:
            continue
        # Max edge cap: outliers/bad-data picks with implausibly high edge don't ship
        if _max_edge is not None and edge_for_gate > _max_edge:
            _mc_dropped += 1
            _c["mc_reject_reason"] = f"edge {edge_for_gate:+.3f} exceeds max_edge_to_pick {_max_edge:.2f}"
            continue
        # Market-specific win-prob floor: compare against each bet's own breakeven + cushion.
        # Flat 50% blocks +EV underdogs (Brighton +135 needs only 42.6%) and under-protects
        # heavy favorites (-200 needs 66.7%). Fallback gets +1-3pt cushion for stale odds.
        if _is_fb:
            _be = om.breakeven_pct(price) if price else 0.50
            _mkt = c.get("market", "")
            if _mkt == "spreads":
                _floor_adj = 0.03      # spreads need same bar as totals (breakeven+0.03)
            elif _mkt == "totals":
                _floor_adj = 0.03      # totals are OK at 60%
            elif _mkt == "h2h":
                _floor_adj = 0.01      # h2h is perfect but small sample
            else:
                _floor_adj = 0.02
            # League adjustment: lower variance leagues need less cushion
            _league_adj = {"nhl": -0.01, "mlb": -0.01, "ncaab": -0.005}.get(c.get("sport", ""), 0.0)
            _mp_floor_val = _be + _floor_adj + _league_adj
            # Also enforce the configured per-market min_model_prob floor on fallback picks
            # so stale free odds can't ship coin flips below the configured bar (e.g. 0.55
            # spreads / 0.57 totals / 0.58 h2h). Take the higher of breakeven+cushion and
            # the configured floor.
            _mp_floor_val = max(_mp_floor_val, _mp_ceiling(c, _side))
            # Never below 40% (no coin flips even at plus money)
            _mp_floor_val = max(0.40, min(0.90, _mp_floor_val))
        else:
            _be = om.breakeven_pct(price) if price else 0.50
            _mkt = c.get("market", "")
            if _mkt == "spreads":
                _floor_adj = 0.03      # spreads need same bar as totals (breakeven+0.03)
            elif _mkt == "totals":
                _floor_adj = 0.03      # totals are OK at 60%
            elif _mkt == "h2h":
                _floor_adj = 0.01      # h2h is perfect but small sample
            else:
                _floor_adj = 0.02
            # League adjustment: lower variance leagues need less cushion
            _league_adj = {"nhl": -0.01, "mlb": -0.01, "ncaab": -0.005}.get(c.get("sport", ""), 0.0)
            _mp_floor_val = max(0.40, min(0.90, _be + _floor_adj + _league_adj))
            # h2h wins 100% (10 samples) — lower floor to 0.50 to ship all confident h2h.
            if _mkt == "h2h":
                _mp_floor_val = min(_mp_floor_val, 0.50)
            # League-specific spread floors — NCAAF spreads win at 60% WR across
            # 5 graded picks, NBA/NCAAB/EPL are 0% WR (n=15 combined). Instead of
            # skipping, raise the floor so only high-confidence spreads ship.
            if _mkt == "spreads":
                _sport = c.get("sport", "")
                if _sport == "americanfootball_ncaaf":
                    _mp_floor_val = max(_mp_floor_val, 0.65)   # NCAAF: 60% WR
                elif _sport in ("basketball_nba", "basketball_ncaab", "soccer_epl"):
                    _mp_floor_val = max(_mp_floor_val, 0.70)   # 0% WR leagues: require high confidence
                else:
                    _mp_floor_val = max(_mp_floor_val, 0.60)   # other leagues
                # Granular spread filters — dig into each game's losses:
                #   Home/away split, rest-day split, line-movement direction.
                _spread_ctx = c.get("ctx") or {}
                _th = c.get("team_history") or {}
                _team_name = str(c.get("side_team") or c.get("team") or "")
                _team_hist = _th.get(_team_name) or {}
                # Home/away: teams bad on the road (away_win_pct < 0.35) lose spreads
                _is_home = str(c.get("side_role", "")).lower() == "home"
                _away_wp = _team_hist.get("away_win_pct") if not _is_home else None
                _home_wp = _team_hist.get("home_win_pct") if _is_home else None
                _away_or_home_wp = _away_wp if not _is_home else _home_wp
                if _away_or_home_wp is not None and _away_or_home_wp < 0.30:
                    _mp_floor_val = max(_mp_floor_val, 0.70)   # road dogs with bad away WP
                    print(f"[SPREAD-ROAD-WP] {c.get('matchup','?')} {_team_name} road/away WP {_away_or_home_wp:.2f} < 0.30 — wider floor")
                # Rest-day split: teams on 0 rest (back-to-back) lose spreads
                _rest = c.get("rest_days") or 0
                try:
                    _rest = int(_rest)
                except (TypeError, ValueError):
                    _rest = 0
                if _rest == 0 and not _is_home:
                    _mp_floor_val = max(_mp_floor_val, 0.70)   # road back-to-back
                    print(f"[SPREAD-REST0] {c.get('matchup','?')} road team 0 rest — wider floor")
                # Travel miles: teams traveling 500+ miles perform worse on the road
                _travel = c.get("travel_miles") or 0
                try:
                    _travel = float(_travel)
                except (TypeError, ValueError):
                    _travel = 0
                if not _is_home and _travel >= 500:
                    _mp_floor_val = max(_mp_floor_val, 0.70)   # road team traveling 500+ miles
                    print(f"[SPREAD-TRAVEL] {c.get('matchup','?')} road team traveling {_travel:.0f} miles — wider floor")
                # Line-movement direction: betting against the move (steam against us)
                # cfbd_line_moves: {team: {"open": X, "close": Y, "move": Z}}
                _lm = _spread_ctx.get("cfbd_line_moves") or {}
                _lm_team = _lm.get(_team_name) or {}
                _lm_move = _lm_team.get("move", 0) or 0
                # If line moved against our side (move > 0 means line moved toward opponent),
                # and we're on the underdog side, the public is fading us — skip.
                if abs(_lm_move) >= 1.0:
                    _is_dog = price > 0  # underdog has positive American odds
                    if _is_dog and _lm_move > 0:
                        _mp_floor_val = max(_mp_floor_val, 0.72)   # line moved against dog
                        print(f"[SPREAD-LINE-MOVE] {c.get('matchup','?')} line moved {_lm_move:+.1f} against dog — wider floor")
                    elif not _is_dog and _lm_move < 0:
                        _mp_floor_val = max(_mp_floor_val, 0.72)   # line moved against favorite
                        print(f"[SPREAD-LINE-MOVE] {c.get('matchup','?')} line moved {_lm_move:+.1f} against fav — wider floor")
            # NHL back-to-back gate — rested team wins 58.3% when only one team
            # is on second night of back-to-back (PuckWired). Skip picks on the
            # tired team unless confidence is very high.
            if _mkt == "spreads" and _sport == "icehockey_nhl":
                _th_nhl = _th or {}
                _t1_name = str(c.get("home_team") or "")
                _t2_name = str(c.get("away_team") or "")
                _t1_hist = _th_nhl.get(_t1_name) or {}
                _t2_hist = _th_nhl.get(_t2_name) or {}
                _t1_rest = _t1_hist.get("rest_days", 0) or 0
                _t2_rest = _t2_hist.get("rest_days", 0) or 0
                try:
                    _t1_rest = int(_t1_rest)
                    _t2_rest = int(_t2_rest)
                except (TypeError, ValueError):
                    _t1_rest = _t2_rest = 0
                # Only one team on back-to-back (0 rest) while other has 1+ rest
                _t1_rest_0 = (_t1_rest == 0 and _t2_rest > 0)
                _t2_rest_0 = (_t2_rest == 0 and _t1_rest > 0)
                if _t1_rest_0 or _t2_rest_0:
                    _tired_team = _t1_name if _t1_rest_0 else _t2_name
                    _is_home_team_on_road = str(c.get("side_team", "")) == str(c.get("away_team", ""))
                    # If betting on the tired team, raise floor
                    if str(c.get("side_team", "")) == _tired_team:
                        _mp_floor_val = max(_mp_floor_val, 0.72)
                        print(f"[SKIP-PICK-NHL-B2B] {c.get('matchup','?')} {_tired_team} on back-to-back vs rested opponent — wider floor")
        _streak = _ctx.get("streak", 0)
        try:
            _streak = int(_streak)
        except (TypeError, ValueError):
            _streak = 0
        if _streak < 0:
            _streak_penalty = min(0.06, abs(_streak) * 0.02)
            _mp_floor_val = max(0.40, min(0.90, _mp_floor_val + _streak_penalty))
        # Totals pace-volatility gate — UMass/Akron Dec 30: pre-game projected total
        # 149.5, game went 151 driven by a second-half scoring explosion (Akron 51 pts
        # in 2H vs 65 combined in 1H). When both teams show high scoring variance
        # (std dev of scoring margin > 12 pts) the total is a coin flip regardless of
        # pre-game projection. Skip totals where scoring volatility is elevated.
        # Data source: team_history[team]["scoring_std"], computed in _team_history()
        # from per-game scoring margins over the last ~10 games.
        if _mkt == "totals":
            _th = c.get("team_history") or {}
            _t1 = str(c.get("home_team") or c.get("team1") or c.get("side_team") or "")
            _t2 = str(c.get("away_team") or c.get("team2") or c.get("opp_team") or "")
            _t1_hist = _th.get(_t1) or {}
            _t2_hist = _th.get(_t2) or {}
            _t1_vol = _t1_hist.get("scoring_std") or 0
            _t2_vol = _t2_hist.get("scoring_std") or 0
            _combined_vol = max(_t1_vol, _t2_vol)
            if _combined_vol > 12.0:
                print(f"[SKIP-PICK-TOTALS-VOL] {c.get('matchup','?')} totals scoring volatility {_combined_vol:.1f} > 12.0 — skip")
                continue

        # NFL wind gate — under hits 57% when wind ≥ 15 mph (Verdecto).
        # Skip NFL OVER when wind is strong enough to depress scoring.
        if _mkt == "totals" and c.get("sport") == "americanfootball_nfl":
            _gw = c.get("game") or {}
            _w = _gw.get("weather") or {}
            _wind = _w.get("wind_mph")
            try:
                _wind = int(_wind) if _wind is not None else 0
            except (TypeError, ValueError):
                _wind = 0
            if _wind >= 15 and _side.lower() in ("over", "o"):
                print(f"[SKIP-PICK-NFL-WIND] {c.get('matchup','?')} NFL totals OVER wind {_wind} mph ≥ 15 — under hits 57%")
                continue

        # Totals live-momentum gate — UMass/Akron Dec 30: pre-game projected 149.5,
        # game went 151 driven by second-half scoring explosion. For IN-PLAY totals,
        # if scoring is running far above/below projected pace in the 2nd half, the
        # rest-of-game total is already decided — skip instead of chasing.
        # Data source: ESPN live_game_state (period, clock, home_score, away_score).
        if _mkt == "totals" and c.get("live"):
            _ls = c.get("live_state") or {}
            _ls_period = _ls.get("period") or 1
            _ls_clock = _ls.get("clock") or ""
            _ls_home = _ls.get("home_score")
            _ls_away = _ls.get("away_score")
            _ls_pt = c.get("entry_point")  # projected total
            if _ls_period is not None and _ls_home is not None and _ls_away is not None and _ls_pt:
                _current_total = _ls_home + _ls_away
                _sport = c.get("sport", "")
                if _sport.startswith("basketball"):
                    _total_periods = 4
                elif _sport.startswith("americanfootball"):
                    _total_periods = 4
                elif _sport.startswith("icehockey"):
                    _total_periods = 3
                elif _sport.startswith("soccer"):
                    _total_periods = 2
                else:
                    _total_periods = 4
                _period_frac = max(0, min(1, (_total_periods - _ls_period) / max(1, _total_periods - 1)))
                if _ls_period >= 2 and abs(_current_total - _ls_pt) <= 2.0:
                    print(f"[SKIP-PICK-TOTALS-LIVE] {c.get('matchup','?')} totals live period {_ls_period}, current {_current_total:.0f} vs proj {_ls_pt:.1f} — rest-of-game locked")
                    continue
                _elapsed_periods = _ls_period - 1 + (1 - _period_frac)
                if _elapsed_periods > 0:
                    _per_period_rate = _current_total / _elapsed_periods
                    _proj_per_period = _ls_pt / _total_periods
                    if _per_period_rate > _proj_per_period * 1.4 and _side.lower() in ("over", "o"):
                        print(f"[SKIP-PICK-TOTALS-LIVE-OVER] {c.get('matchup','?')} live pace {_per_period_rate:.1f} vs proj {_proj_per_period:.1f} — OVER skip")
                        continue
                    if _per_period_rate < _proj_per_period * 0.6 and _side.lower() in ("under", "u"):
                        print(f"[SKIP-PICK-TOTALS-LIVE-UNDER] {c.get('matchup','?')} live pace {_per_period_rate:.1f} vs proj {_proj_per_period:.1f} — UNDER skip")
                        continue
        # NHL totals goalie gate: applies to both paid and fallback picks. When both
        # goalies are hot (SV% > 0.915), unders hit ~60%; when both cold (< 0.880),
        # overs hit ~60%. Skip the wrong direction instead of shipping blind on a totals
        # line. (Florida/Buffalo Dec 30: both goalies posted .900+ save %, game went
        # Under 8.5 with 7 goals.)
        _gh = c.get("goalie_home_team") or {}
        _ga = c.get("goalie_away_team") or {}
        if _mkt == "totals" and c.get("sport") == "icehockey_nhl":
            _gh_sv = _gh.get("save_pct")
            _ga_sv = _ga.get("save_pct")
            _gh_gs = _gh.get("games_started") or 0
            _ga_gs = _ga.get("games_started") or 0
            if _gh_sv is not None and _ga_sv is not None and _gh_gs >= 10 and _ga_gs >= 10:
                _both_hot = _gh_sv >= 0.915 and _ga_sv >= 0.915
                _both_cold = _gh_sv <= 0.880 and _ga_sv <= 0.880
                if _both_hot and _side.lower() in ("over", "o"):
                    _mp_floor_val = max(_mp_floor_val, 0.60)
                    print(f"[SKIP-PICK-WINPROB] {c.get('matchup','?')} NHL totals OVER blocked: both goalies hot ({_gh_sv:.3f}/{_ga_sv:.3f})")
                    continue
                if _both_cold and _side.lower() in ("under", "u"):
                    _mp_floor_val = max(_mp_floor_val, 0.60)
                    print(f"[SKIP-PICK-WINPROB] {c.get('matchup','?')} NHL totals UNDER blocked: both goalies cold ({_gh_sv:.3f}/{_ga_sv:.3f})")
                    continue
        # PICK path: skip if model_prob BELOW floor (player_* handled by the dedicated
        # props loop below with its own ceiling + edge gates)
        if mp_for_gate < _mp_floor_val:
            print(f"[SKIP-PICK-WINPROB] {c.get('player', c.get('matchup','?'))} {c.get('sport')} {c.get('market')} mp={mp_for_gate:.3f} < floor={_mp_floor_val:.3f}")
            continue
        # Line-movement / public-betting secondary filter — additive-only: skips picks,
        # never adds them, so win rate can only go up or stay flat.
        # Research: line moved toward winner ~55-58% of time; CLV correlates with profit.
        # Skip when line moved against our side (sharp money disagrees) OR public >80%
        # on our side (line inflated by public money).
        _pb_ctx = c.get("ctx") or {}
        _pb_map = _pb_ctx.get("public_betting_pct") or {}
        _lm_map = _pb_ctx.get("cfbd_line_moves") or {}
        _pub_pct = None
        _row = None
        if isinstance(_pb_map, dict):
            _row = _pb_map.get(c.get("event_id"))
            if isinstance(_row, dict) and any(k in _row for k in ("home", "away")):
                _side_key = "home" if str(c.get("side_role", "")).lower() == "home" else "away"
                _pub_pct = _row.get(_side_key)
            elif isinstance(_row, dict):
                _pub_pct = _row.get(c.get("market_key") or c.get("market") or "h2h")
        _lm_row = None
        if isinstance(_lm_map, dict):
            _lm_row = _lm_map.get(c.get("event_id"))
            if isinstance(_lm_row, dict) and any(k in _lm_row for k in ("home", "away")):
                _lm_side_key = "home" if str(c.get("side_role", "")).lower() == "home" else "away"
                _lm_row = _lm_row.get(_lm_side_key)
        _skip_lm_pub = False
        if _pub_pct is not None:
            try:
                _pub_pct = float(_pub_pct)
            except (TypeError, ValueError):
                _pub_pct = None
        if _pub_pct is not None and _pub_pct >= 0.80:
            _skip_lm_pub = True
            print(f"[SKIP-PICK-PUBLIC] {c.get('matchup','?')} public {_pub_pct:.0%} on our side — line inflated")
        if _lm_row is not None:
            _lm_move = _lm_row.get("move", 0) or 0
            try:
                _lm_move = float(_lm_move)
            except (TypeError, ValueError):
                _lm_move = 0
            _is_dog = (price or 0) > 0
            if abs(_lm_move) >= 1.0:
                if _is_dog and _lm_move > 0:
                    _skip_lm_pub = True
                    print(f"[SKIP-PICK-LINE-MOVE] {c.get('matchup','?')} line moved {_lm_move:+.1f} against dog")
                elif not _is_dog and _lm_move < 0:
                    _skip_lm_pub = True
                    print(f"[SKIP-PICK-LINE-MOVE] {c.get('matchup','?')} line moved {_lm_move:+.1f} against fav")
        if _skip_lm_pub:
            continue
        # Timing gate — don't ship picks where entry is closer to Pinnacle close than open
        # Timing gate — don't ship picks where entry is closer to Pinnacle close than open
        # (betting at close = most efficient price, no edge). If we entered after the line
        # already moved toward us, we missed the edge.
        _open_px = c.get("_open_price")
        _close_px = c.get("_close_price")
        _entry_px = price
        if _open_px is not None and _close_px is not None and _entry_px:
            try:
                entry_be = om.breakeven_pct(_entry_px)
                open_be = om.breakeven_pct(_open_px)
                close_be = om.breakeven_pct(_close_px)
                # entry closer to close than open = we paid the sharp price
                if abs(entry_be - close_be) < abs(entry_be - open_be):
                    # close gate: skip unless edge is strong enough to overcome stale price
                    # Fallback picks: delayed free odds — skip timing gate, MC gate decides
                    if _is_fb:
                        c["late_entry"] = True
                        c["late_entry_reason"] = "fallback delayed odds"
                        continue  # stale fallback odds — don't ship late entry without sharp edge
                    elif edge < 0.10:  # need 10%+ edge to overcome late entry
                        continue
                    c["late_entry"] = True
            except Exception:
                pass  # fail-open if odds math fails

        # CLV gate — only ship picks in families with proven positive CLV
        _clv_gate_cfg = cfg.get("clv_pick_gate", {})
        if _clv_gate_cfg.get("enabled", True):
            _clv_gate_min_n = int(_clv_gate_cfg.get("min_n", 10))
            _clv_gate_min_clv = float(_clv_gate_cfg.get("min_clv", 0.0))
            try:
                from statscout.engine.clv import rolling_clv
                _clv_rc = rolling_clv(db, limit=100) or {}
                _clv_by_mkt = _clv_rc.get("by_market") or {}
                _clv_gate_family = _mf(c.get("market", "")) if c.get("market") else ""
                _clv_stats = _clv_by_mkt.get(c.get("market", ""))
                if _clv_stats and _clv_stats.get("n", 0) >= _clv_gate_min_n:
                    if _clv_stats.get("avg_delta", 0.0) <= _clv_gate_min_clv:
                        continue
                    _c["clv_gate_passed"] = True
            except Exception:
                pass  # fail-open: if CLV lookup fails, don't block the pick
        # Cap extreme longshots and extreme favorites
        if price > 500 or price < -1500:
            continue
        # Enforce config price bands: max_odds (no favorites beyond -150) / min_odds (no dogs beyond +100)
        if price < 0:
            mx = _picks_cfg["max_pick_price_by_market"].get(c.get("market", "h2h"), _picks_cfg["max_pick_price"])
            if price < mx:
                continue
        else:
            mn = _picks_cfg["min_pick_price_by_market"].get(c.get("market", "h2h"), _picks_cfg["min_pick_price"])
            if mn > 0 and price > mn:
                continue
        # ensure best_price is set for downstream formatting
        if not c.get("best_price"):
            c["best_price"] = price
        eligible.append(c)

    # Rank eligible picks by edge (EV) first, then win% — top-k selection.
    # Profit comes from price vs true probability, not raw win chance.
    ranked = sorted(eligible, key=lambda c: (c.get("edge", 0), c.get("model_prob", 0)), reverse=True)

    # Deduplicate: keep highest edge per (event, side, market) in this run, AND skip any
    # event/market/side already shipped in a prior run (paper or real). Without the DB
    # check, the same side ships repeatedly across runs — Tottenham spreads x6, etc.
    already_shipped = set()
    if db is not None:
        for _row in db.execute(
            "SELECT event_id, market, outcome FROM picks WHERE result IS NULL OR result IN ('win','loss','push','void')"
        ).fetchall():
            already_shipped.add((_row[0], _row[1], _row[2]))
    deduped = {}
    for c in ranked:
        key = (c["event_id"], c.get("side") or c.get("outcome") or "", c.get("market", "h2h"))
        if key in deduped or key in already_shipped:
            continue
        deduped[key] = c
    best_by_event = {}
    for c in deduped.values():
        cur = best_by_event.get(c["event_id"])
        if cur is None or c.get("edge", 0) > cur.get("edge", 0):
            best_by_event[c["event_id"]] = c
    deduped = sorted(best_by_event.values(), key=lambda c: (c.get("edge", 0), c.get("model_prob", 0)), reverse=True)  # strict edge first (live picks intermix by edge)
    # WR floor enforcement: tighten pick gate if live WR below floor
    _wr_floor_cfg = cfg.get("wr_floor", {})
    _wr_floor_result = calibrate.check_wr_floor(db, cfg)
    _pre_floor = _wr_floor_result.get("picks_pregame", {})
    _inplay_floor = _wr_floor_result.get("picks_inplay", {})
    _pre_status = _pre_floor.get("status", "insufficient_sample")
    _inplay_status = _inplay_floor.get("status", "insufficient_sample")
    _pre_n = _pre_floor.get("n", 0)
    _inplay_n = _inplay_floor.get("n", 0)
    _pick_edge_multiplier_pregame = 1.0
    _pick_edge_multiplier_inplay = 1.0
    _pick_max_picks_multiplier_pregame = 1.0
    _pick_max_picks_multiplier_inplay = 1.0
    _pre_floor_val = _pre_floor.get("floor", 0.0)
    _inplay_floor_val = _inplay_floor.get("floor", 0.0)
    _pre_margin = (_pre_floor.get("wr") or 0) - _pre_floor_val
    _inplay_margin = (_inplay_floor.get("wr") or 0) - _inplay_floor_val
    if _pre_status == "fail":
        _pick_edge_multiplier_pregame = 2.0
        _pick_max_picks_multiplier_pregame = 0.5
        print(f"[WR FLOOR] picks_pregame WR={_pre_floor.get('wr','n/a')} below floor={_pre_floor_val} (n={_pre_n}) — tightening pregame edge floor 2x, max picks 0.5x", flush=True)
    elif _pre_status == "pass":
        if _pre_margin >= 0.10:
            _pick_edge_multiplier_pregame = 0.5
            _pick_max_picks_multiplier_pregame = 1.2
            print(f"[WR FLOOR] picks_pregame WR={_pre_floor.get('wr')} >= floor+0.10={_pre_floor_val + 0.10} (n={_pre_n}) — relaxing pregame edge floor 2x, max picks 1.2x", flush=True)
        else:
            print(f"[WR FLOOR] picks_pregame WR={_pre_floor.get('wr')} >= floor={_pre_floor_val} (n={_pre_n}) — shipping pregame picks", flush=True)
    elif _pre_status == "insufficient_sample":
        print(f"[WR FLOOR] picks_pregame insufficient sample (n={_pre_n} < min_n={_pre_floor.get('min_n',15)}) — shipping pregame picks", flush=True)
    if _inplay_status == "fail":
        _pick_edge_multiplier_inplay = max(_pick_edge_multiplier_inplay, 2.0)
        _pick_max_picks_multiplier_inplay = min(_pick_max_picks_multiplier_inplay, 0.5)
        print(f"[WR FLOOR] picks_inplay WR={_inplay_floor.get('wr','n/a')} below floor={_inplay_floor.get('floor','n/a')} (n={_inplay_n}) — tightening inplay edge floor 2x, max picks 0.5x", flush=True)
    elif _inplay_status == "insufficient_sample":
        print(f"[WR FLOOR] picks_inplay insufficient sample (n={_inplay_n} < min_n={_inplay_floor.get('min_n',15)}) — shipping in-play picks", flush=True)
    elif _inplay_status == "pass":
        if _inplay_margin >= 0.10:
            _pick_edge_multiplier_inplay = 0.5
            _pick_max_picks_multiplier_inplay = 1.2
            print(f"[WR FLOOR] picks_inplay WR={_inplay_floor.get('wr')} >= floor+0.10={_inplay_floor_val + 0.10} (n={_inplay_n}) — relaxing inplay edge floor 2x, max picks 1.2x", flush=True)
        else:
            print(f"[WR FLOOR] picks_inplay WR={_inplay_floor.get('wr')} >= floor={_inplay_floor_val} (n={_inplay_n}) — shipping in-play picks", flush=True)

    max_picks_pregame = int(min(_picks_cfg["max_picks"], 8) * _pick_max_picks_multiplier_pregame)
    max_picks_pregame = max(max_picks_pregame, 1)
    max_picks_inplay = int(min(_picks_cfg["max_picks"], 8) * _pick_max_picks_multiplier_inplay)
    max_picks_inplay = max(max_picks_inplay, 1)
    final_picks = []
    _count_pregame = 0
    _count_inplay = 0
    _llm_summary_count = 0
    _llm_summary_total = 0
    for c in deduped:
        if len(final_picks) >= max_picks_pregame + max_picks_inplay:
            break
        _c_live = bool(c.get("live"))
        if _c_live:
            if _count_inplay >= max_picks_inplay:
                continue
        else:
            if _count_pregame >= max_picks_pregame:
                continue
        _c_edge_mult = _pick_edge_multiplier_inplay if _c_live else _pick_edge_multiplier_pregame
        if c.get("edge", 0) < _c_edge_mult * 0.05:
            continue
        if _c_live:
            _count_inplay += 1
        else:
            _count_pregame += 1
        final_picks.append(c)


    # Data-driven plain-language summaries: injuries, rest, weather, opponent defense,
    # player stats, public betting, line movement, model-vs-market gap. LLM polish rewrites
    # the deterministic template from the same verified facts; any failure keeps the template.
    def _reason_summary(_cand):
        nonlocal _llm_summary_count, _llm_summary_total
        _fb = picks_mod.pick_reasoning_summary(_cand)
        _llm_summary_total += 1
        try:
            from statscout.llm import summarize_facts as _llm_summarize
            _label = _cand.get("event_label") or _cand.get("_teams") or ""
            _llm = _llm_summarize(_label, _cand, _fb)
            if _llm:
                _llm_summary_count += 1
                return _llm
        except Exception:
            pass
        return _fb

    for c in final_picks:
        c["summary"] = _reason_summary(c)

    print(f"[LLM-SUMMARY] picks: {_llm_summary_count}/{_llm_summary_total} used LLM", flush=True)
    _llm_summary_count = 0
    _llm_summary_total = 0

    # Format main picks (kelly sizing applied below)
    formatted_picks = [
        {
            "event_id": c["event_id"],
            "sport": c["sport"],
            "market": c["market"],
            "side": c.get("side", c.get("outcome", "")),
            "model_prob": c["model_prob"],
            "edge": c["edge"],
            "best_price": c.get("best_price") or c.get("price", 0),
            "implied": c.get("implied") or c.get("implied_prob", 0),
            "point": c.get("point"),
            "book": c.get("best_price_book") or c.get("book") or c.get("bookmaker") or "",
            "live": c.get("live", False),
            "category_scores": c.get("category_scores"),
            "model_name": c.get("model_name", ""),
            "run_id": _run_id,
            # Kelly sizing from Monte Carlo — size smaller when uncertainty high.
            # Fall back to flat stake only if kelly_units missing (legacy path).
            "stake": c.get("kelly_units") if c.get("kelly_units") else c.get("stake"),
            "summary": c.get("summary") or picks_mod.event_summary(c, c.get("ctx", {}) or {}),
            "_teams": c.get("_teams") or c.get("event_label") or "",
            # model_price = price at fire time, used by price_moved_against to detect
            # live line movement against the model before shipping.
            "model_price": c.get("best_price") or c.get("price", 0),
            # game + ctx carry injuries, weather, rest/travel, teams for contextual MC.
            "game": c.get("game", {}),
            "ctx": c.get("ctx", {}),
            "espn_event_id": c.get("espn_event_id"),
        }
        for c in final_picks
    ]

    # Split props out of main picks (props never go in the main digest)
    # Win-rate-first: props need 8%+ edge (config player_*: 0.08) and 55%+ model prob
    # Over-discount: player prop overs are systematically overpriced — only ~1/3 of
    # "beat the close" edge on overs is real (Upside Tools research). Discount over
    # probabilities by ~33% so overs face a higher bar than unders.
        # Player props carry the highest market margin (7.93% vs 4.77-5.45% for straight
    # markets — betbetter.world). Discount overs more aggressively since only ~1/3 of
    # "beat the close" edge on overs is real (Upside Tools research).
    # Props need both edge floor AND min win probability — no coin flips (50% at -110
    # is below breakeven 52.38%).
    price_cap_lo, price_cap_hi = 500, -1500
    _prop_edge_skipped = 0
    _prop_prob_skipped = 0
    _prop_prop_skipped = 0
    _prop_survived = 0
    _prop_mc_dropped = 0
    _prop_min_prob = float(cfg.get("props", {}).get("min_prop_prob", 0.55))
    _dfs = []
    for c in prop_cands_all:
        # Skip props already paper-traded and pending settlement
        _p_key = (
            c.get("sport", ""),
            c.get("market", ""),
            c.get("prop_player", c.get("player", "")),
            c.get("event_id", ""),
        )
        if _p_key in _open_prop_keys:
            continue
        price = c.get("best_price") or c.get("price", 0)
        c["model_price"] = price
        if price > price_cap_lo or price < price_cap_hi:
            continue
        # Fallback pick detection: delayed free odds from TheRundown
        _prop_is_fallback = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
        mx = _picks_cfg["max_pick_price_by_market"].get(c.get("market", "h2h"), _picks_cfg["max_pick_price"])
        mn = _picks_cfg["min_pick_price_by_market"].get(c.get("market", "h2h"), _picks_cfg["min_pick_price"])
        if price < 0 and mx < 0 and price < mx:
            continue
        if price > 0 and mn > 0 and price > mn:
            continue
        # Prop edge floor — fallback props face the same floor as paid; delayed
        # free odds are already degraded (model_prob capped at breakeven+0.05,
        # edge -0.03 at formation), no additional loosening needed.
        _prop_side = c.get("side", c.get("outcome", ""))
        _prop_is_fallback = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
        # Prop edge floor — lower edge props win at HIGHER rates (71.1% WR at edge < 0.05
        # vs 50.0% at edge >= 0.10 per graded ledger data). Raise floor only for extreme
        # outliers; keep low-edge props shipping since they win at ~78%.
        _prop_mkt_l = str(c.get("market", "")).lower()
        _prop_is_fallback = bool(c.get("fallback_source") or c.get("stale_odds") or c.get("fallback_degraded"))
        _pcfg = cfg.get("props", {})
        _prop_edge_floor_eff = float(_pcfg.get("props_edge_floor_paid", 0.05))
        if _prop_is_fallback:
            _prop_edge_floor_eff = float(_pcfg.get("props_edge_floor_fallback", 0.06))
        # Over props are systematically overpriced — need higher edge floor
        _prop_side_l = str(c.get("side", c.get("outcome", ""))).lower()
        if _prop_side_l in ("over", "o"):
            _prop_edge_floor_eff = max(_prop_edge_floor_eff, float(_pcfg.get("prop_edge_floor_over", 0.10)))
        if _prop_mkt_l in ("player_pra", "player_pa", "player_ra"):
            # Combined-stat props: higher edge floor due to multi-stat variance
            _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.02)
        if _prop_mkt_l in ("player_passing_tds", "player_passing_touchdowns", "player_interceptions"):
            # TD/INT props: higher edge floor due to binary outcome nature
            _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.02)
        # Item 2: Confidence interval — use lower bound of PI for prop gating when available.
        _ci_low = c.get("ml_p_low")
        _edge_ci_low = c.get("edge_ci_low")
        if _ci_low is not None:
            prop_mp_for_gate = _ci_low
            prop_edge_for_gate = _edge_ci_low if _edge_ci_low is not None else _ci_low - c.get("implied", 0.5)
        else:
            prop_mp_for_gate = c.get("model_prob", 0)
            prop_edge_for_gate = c.get("edge", 0)
        # Props never ship at zero or negative edge — coin flips (mp=imp=0.5 at -114)
        # bleed the win rate. Strictly positive edge required.
        if prop_edge_for_gate <= 0.0:
            _prop_edge_skipped += 1
            continue
        if prop_edge_for_gate < _prop_edge_floor_eff:
            _prop_edge_skipped += 1
            continue
        # Prop max edge cap — outliers/bad-data props don't ship
        if _max_prop_edge is not None and prop_edge_for_gate > _max_prop_edge:
            _prop_edge_skipped += 1
            _c["prop_skip_reason"] = f"prop edge {prop_edge_for_gate:+.3f} exceeds props_max_edge {_max_prop_edge:.2f}"
            continue
        # Prop win-prob floor — market-specific breakeven + cushion + directional
        # over/under adjustment for fallback props.
        # Overs are systematically overpriced across all leagues (NBA 46.7% vs 49.4% fair,
        # NHL 31.0% vs 32.9% fair), so overs need higher floor, unders get slight break.
        if _prop_is_fallback:
            _be = om.breakeven_pct(price) if price else 0.50
            _prop_prob_floor_eff = max(0.35, min(0.80, _be + 0.03))
            # Never ship props above the max_win_prob ceiling even as fallback —
            # model is overconfident above the ceiling (edge>=0.08 + mp>=0.55 = 17.5% win).
            _prop_prob_floor_eff = min(_prop_prob_floor_eff, _max_mp)
            # Apply directional adjustment (same config as paid path)
            _prop_mkt = c.get("market", "")
            _prop_side_key = str(c.get("side", c.get("outcome", ""))).lower()
            if _prop_side_key in ("over", "o"):
                _prop_side_key = "over"
            elif _prop_side_key in ("under", "u"):
                _prop_side_key = "under"
            if _prop_side_key and _prop_dir_adjust:
                _dir_cfg = None
                if _prop_mkt in _prop_dir_adjust:
                    _dir_cfg = _prop_dir_adjust[_prop_mkt].get(_prop_side_key)
                if _dir_cfg is None and "default" in _prop_dir_adjust:
                    _dir_cfg = _prop_dir_adjust["default"].get(_prop_side_key)
                if _dir_cfg:
                    _wp_adj = float(_dir_cfg.get("win_prob_adj", 0.0))
                    _prop_prob_floor_eff = max(0.35, min(0.80, _prop_prob_floor_eff + _wp_adj))
            # Variance-based adjustment: high variance props (blocks, steals, TDs, yards)
            # need higher over floor; low variance props (points) need less.
            # League override takes priority: NHL/MLB are high variance regardless of stat type.
            _league_var_override = (cfg.get("props", {}) or {}).get("prop_variance_league_override", {})
            _league = c.get("sport", "").lower()
            if _league in _league_var_override:
                _var_bucket = _league_var_override[_league]
            else:
                _var_bucket = (cfg.get("props", {}) or {}).get("prop_variance_map", {}).get(
                    _prop_mkt,
                    (cfg.get("props", {}) or {}).get("prop_variance_map", {}).get("default", "medium"),
                )
            _var_cfg = (cfg.get("props", {}) or {}).get("prop_variance_adjust", {}).get(_var_bucket, {})
            if _var_cfg and _prop_side_key:
                _var_side_cfg = _var_cfg.get(_prop_side_key, {})
                if _var_side_cfg:
                    _var_wp_adj = float(_var_side_cfg.get("win_prob_adj", 0.0))
                    _prop_prob_floor_eff = max(0.35, min(0.80, _prop_prob_floor_eff + _var_wp_adj))
        else:
            _prop_prob_floor_eff = min(_max_mp, _mp_ceiling(c, _prop_side))
        if prop_mp_for_gate > _prop_prob_floor_eff:
            _prop_prob_skipped += 1
            continue
        # Line-movement / public-betting secondary filter for props — additive-only.
        _pb_ctx_prop = c.get("ctx") or {}
        _pb_map_prop = _pb_ctx_prop.get("public_betting_pct") or {}
        _lm_map_prop = _pb_ctx_prop.get("cfbd_line_moves") or {}
        _pub_pct_prop = None
        _row_prop = None
        if isinstance(_pb_map_prop, dict):
            _row_prop = _pb_map_prop.get(c.get("event_id"))
            if isinstance(_row_prop, dict) and any(k in _row_prop for k in ("home", "away")):
                _pub_pct_prop = _row_prop.get("home" if str(c.get("side", "")).lower() == "home" else "away")
            elif isinstance(_row_prop, dict):
                _pub_pct_prop = _row_prop.get(c.get("market", "h2h"))
        _lm_row_prop = None
        if isinstance(_lm_map_prop, dict):
            _lm_row_prop = _lm_map_prop.get(c.get("event_id"))
            if isinstance(_lm_row_prop, dict) and any(k in _lm_row_prop for k in ("home", "away")):
                _lm_row_prop = _lm_row_prop.get("home" if str(c.get("side", "")).lower() == "home" else "away")
        _skip_lm_pub_prop = False
        if _pub_pct_prop is not None:
            try:
                _pub_pct_prop = float(_pub_pct_prop)
            except (TypeError, ValueError):
                _pub_pct_prop = None
        if _pub_pct_prop is not None and _pub_pct_prop >= 0.80:
            _skip_lm_pub_prop = True
            print(f"[SKIP-PROP-PUBLIC] {c.get('prop_player','?')} {c.get('market')} public {_pub_pct_prop:.0%} on our side — line inflated")
        if _lm_row_prop is not None:
            _lm_move_prop = _lm_row_prop.get("move", 0) or 0
            try:
                _lm_move_prop = float(_lm_move_prop)
            except (TypeError, ValueError):
                _lm_move_prop = 0
            _is_dog_prop = (price or 0) > 0
            if abs(_lm_move_prop) >= 1.0:
                if _is_dog_prop and _lm_move_prop > 0:
                    _skip_lm_pub_prop = True
                    print(f"[SKIP-PROP-LINE-MOVE] {c.get('prop_player','?')} {c.get('market')} line moved {_lm_move_prop:+.1f} against dog")
                elif not _is_dog_prop and _lm_move_prop < 0:
                    _skip_lm_pub_prop = True
                    print(f"[SKIP-PROP-LINE-MOVE] {c.get('prop_player','?')} {c.get('market')} line moved {_lm_move_prop:+.1f} against fav")
        if _skip_lm_pub_prop:
            continue
        # Prop CLV gate — props bet at worse price than closing line lose long-term.
        # CLV correlates with profit (SharpROI: picks beating close returned +10.38%
        # vs -9.70% for rest). Skip props with negative CLV.
        _clv_cfg = cfg.get("clv_pick_gate", {})
        _clv_gate_enabled = bool(_clv_cfg.get("enabled", True))
        _clv_min_n = int(_clv_cfg.get("min_n", 10))
        if _clv_gate_enabled and c.get("clv_delta") is not None:
            _clv_delta = float(c["clv_delta"]) if c["clv_delta"] is not None else None
            if _clv_delta is not None and _clv_delta < 0.0:
                print(f"[SKIP-PROP-CLV] {c.get('prop_player','?')} {c.get('market')} CLV={_clv_delta:+.2%} negative — skipping")
                continue
        # Props need edge above floor to ship — high-edge props are better, not worse.
        # Low-edge props (edge < floor) are systematically overpriced and lose long-term.
        # No maximum edge cap — high-edge props are the best bets, not outliers to skip.
        # NBA assist variance penalty: assists are high-variance (Ace Bailey Dec 30:
        # 5 AST vs 1.9 season avg). Skip assist overs when recent assist std dev is large
        # relative to mean — the mean overstates the likely outcome.
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and ("ast" in _pmkt or "assist" in _pmkt) and _pprop:
                _gl = (c.get("player_gamelog") or {}).get(_pprop.lower()) or {}
                _ast_log = _gl.get("log_AST") or []
                if len(_ast_log) >= 3:
                    _ast_avg = sum(_ast_log) / len(_ast_log)
                    _ast_std = (sum((v - _ast_avg) ** 2 for v in _ast_log) / max(len(_ast_log) - 1, 1)) ** 0.5
                    if _ast_avg > 0 and _ast_std / _ast_avg >= 0.60 and _side.lower() in ("over", "o"):
                        _cv = _ast_std / _ast_avg
                        _prop_mp_for_gate = min(_prop_mp_for_gate, 0.50 + 0.10 * (1.0 - _cv))
                        print(f"[SKIP-PROP-AST-VAR] {_pprop} AST CV={_cv:.2f} too high for OVER, mp reduced to {_prop_mp_for_gate:.3f}")

        # Player consistency filter — volatile props lose at ~40%, steady at 85%
        # (PropsDNA). Skip props on high-volatility players (std dev of scoring margin
        # > 30% of mean over last 10 games) for player-count markets.
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and _pprop:
                _gl = (c.get("player_gamelog") or {}).get(_pprop.lower()) or {}
                _stat_key = _pmkt.replace("player_", "").upper()
                # Map market to stat key for std dev lookup
                _stat_map = {"points": "PTS", "rebounds": "REB", "assists": "AST",
                             "points_assists": "PTS", "points_rebounds": "PTS",
                             "points_rebounds_assists": "PTS", "threes": "3PM"}
                _stat_key = _stat_map.get(_stat_key) if _stat_map.get(_stat_key) else _stat_map.get(_pmkt.replace("player_", ""))
                if _stat_key:
                    _gl_stats = _gl.get(f"log_{_stat_key}") or []
                    _gl_std = _gl.get(f"std_{_stat_key}")
                    if _gl_stats and len(_gl_stats) >= 5 and _gl_std is not None:
                        _gl_avg = sum(_gl_stats) / len(_gl_stats)
                        if _gl_avg > 0:
                            _consistency_cv = _gl_std / _gl_avg
                            if _consistency_cv >= 0.60:
                                print(f"[SKIP-PROP-CONSISTENCY] {_pprop} {_pmkt} CV={_consistency_cv:.2f} too volatile — skipping")
                                continue

        # Player momentum filter — players on recent hot streaks tend to continue
        # hitting over; players on cold streaks tend to continue missing.
        # (SportsDataHQ: 4,274-game walk-forward study)
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and _pprop:
                _gl = (c.get("player_gamelog") or {}).get(_pprop.lower()) or {}
                _stat_key = _pmkt.replace("player_", "").upper()
                _stat_map = {"points": "PTS", "rebounds": "REB", "assists": "AST",
                             "points_assists": "PTS", "points_rebounds": "PTS",
                             "points_rebounds_assists": "PTS", "threes": "3PM"}
                _stat_key = _stat_map.get(_stat_key) if _stat_map.get(_stat_key) else _stat_map.get(_pmkt.replace("player_", ""))
                if _stat_key:
                    _gl_stats = _gl.get(f"log_{_stat_key}") or []
                    if len(_gl_stats) >= 5:
                        _gl_avg = sum(_gl_stats) / len(_gl_stats)
                        _recent_avg = sum(_gl_stats[:3]) / min(3, len(_gl_stats))
                        if _gl_avg > 0:
                            _momentum_ratio = _recent_avg / _gl_avg
                            if _side.lower() in ("over", "o") and _momentum_ratio < 0.85:
                                print(f"[SKIP-PROP-MOMENTUM] {_pprop} {_pmkt} cold streak ratio={_momentum_ratio:.2f} < 0.85 — skipping")
                                continue
                            if _side.lower() in ("under", "u") and _momentum_ratio > 1.15:
                                print(f"[SKIP-PROP-MOMENTUM] {_pprop} {_pmkt} hot streak ratio={_momentum_ratio:.2f} > 1.15 — skipping")
                                continue

        # Prop CLV gate — props bet at worse price than closing line lose long-term.
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and _pprop:
                _th = c.get("team_history") or {}
                _tm_name = str(c.get("team", "")) or str(c.get("side_team", ""))
                _tm_hist = _th.get(_tm_name) or {}
                _is_home = str(c.get("side_role", "")).lower() == "home"
                _away_wp = _tm_hist.get("away_win_pct") if not _is_home else None
                _home_wp = _tm_hist.get("home_win_pct") if _is_home else None
                _away_or_home_wp = _away_wp if not _is_home else _home_wp
                if _away_or_home_wp is not None and _away_or_home_wp < 0.40:
                    print(f"[SKIP-PROP-HOME-AWAY] {_pprop} {_pmkt} {'road' if not _is_home else 'home'} WP={_away_or_home_wp:.2f} < 0.40 — skipping")
                    continue

        # Prop CLV gate — props bet at worse price than closing line lose long-term.
        # CLV correlates with profit (SharpROI: picks beating close returned +10.38%
        # vs -9.70% for rest). Skip props with negative CLV.
        _clv_gate_enabled = bool(_clv_cfg.get("enabled", True))
        if _clv_gate_enabled:
            _clv_delta = c.get("clv_delta")
            if _clv_delta is not None:
                try:
                    _clv_delta = float(_clv_delta)
                    if _clv_delta < 0.0:
                        print(f"[SKIP-PROP-CLV] {_pprop} {_pmkt} CLV={_clv_delta:+.2%} negative — skipping")
                        continue
                except (TypeError, ValueError):
                    pass  # fail-open

        # Under bias filter — NBA prop overs hit <50% across all markets
        # (points 48.4%, rebounds 48.1%, assists 48.6%). Skip overs on player-count
        # props — unders are systematically better.
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and _pmkt in ("player_points", "player_rebounds", "player_assists"):
                if _side.lower() in ("over", "o"):
                    print(f"[SKIP-PROP-UNDER-BIAS] {_pprop} {_pmkt} OVER — overs hit <50% in NBA, skipping")
                    continue

        # Player rest gate — back-to-back players lose more (NBA back-to-back vs rested: 44.7% vs 51.5%)
        # Skip props on players who played last night (0 days rest)
        if c.get("sport") in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
            _pmkt = str(c.get("market", "")).lower()
            _pprop = str(c.get("prop_player") or c.get("player") or "")
            if _pmkt.startswith("player_") and _pprop:
                _player_rest = c.get("rest_days")
                if _player_rest is not None:
                    try:
                        _player_rest = int(_player_rest)
                    except (TypeError, ValueError):
                        _player_rest = 0
                    if _player_rest == 0:
                        print(f"[SKIP-PROP-REST] {_pprop} {_pmkt} back-to-back player — skipping")
                        continue

        # Prop CLV gate — props bet at worse price than closing line lose long-term.
        # CLV correlates with profit (SharpROI: picks beating close returned +10.38%
        # vs -9.70% for rest). Skip props with negative CLV.
        _clv_cfg = cfg.get("clv_pick_gate", {})
        _clv_gate_enabled = bool(_clv_cfg.get("enabled", True))
        if _clv_gate_enabled:
            _clv_delta = c.get("clv_delta")
            if _clv_delta is not None:
                try:
                    _clv_delta = float(_clv_delta)
                    if _clv_delta < 0.0:
                        print(f"[SKIP-PROP-CLV] {_pprop} {_pmkt} CLV={_clv_delta:+.2%} negative — skipping")
                        continue
                except (TypeError, ValueError):
                    pass  # fail-open
            _prop_ctx = c.get("ctx") or {}
            _proj_min = _prop_ctx.get("proj_min", c.get("proj_min", _prop_ctx.get("minutes")))
            if _proj_min is None:
                _pstats = c.get("pstats", {}) or {}
                _proj_min = _pstats.get("MIN", _pstats.get("minutes"))

        # League-specific prop gates — some prop markets behave differently by sport.
        # NBA player props (h2h/totals/spreads excluded) have different win rates by sport.
        _prop_mkt_l = str(c.get("market", "")).lower()
        _prop_sport = c.get("sport", "")
        if _prop_mkt_l.startswith("player_"):
            # NBA player props: assists win 56.5%, points 54.4%, rebounds 50.0%
            # Apply higher floor for lower-WR markets
            if _prop_sport == "basketball_nba":
                if _prop_mkt_l in ("player_threes", "player_blocks", "player_steals"):
                    # Low-WR prop markets: blocks ~34%, steals ~48%, threes ~47%
                    # Floor lowered to 0.0 to match general prop ship band (option B)
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.0)
                elif _prop_mkt_l == "player_points":
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.04)
                elif _prop_mkt_l == "player_rebounds":
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.04)
                elif _prop_mkt_l == "player_assists":
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.03)
            elif _prop_sport == "americanfootball_nfl":
                if _prop_mkt_l == "player_passing_yards":
                    # Floor lowered to 0.0 to match general prop ship band (option B)
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.0)
                elif _prop_mkt_l == "player_rushing_yards":
                    # Floor lowered to 0.0 to match general prop ship band (option B)
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.0)
                elif _prop_mkt_l == "player_receiving_yards":
                    # Floor lowered to 0.0 to match general prop ship band (option B)
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.0)
            elif _prop_sport == "icehockey_nhl":
                if _prop_mkt_l == "player_shots_on_goal":
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.04)
                elif _prop_mkt_l == "player_goals":
                    # Floor lowered to 0.0 to match general prop ship band (option B)
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.0)
                elif _prop_mkt_l == "player_assists":
                    _prop_edge_floor_eff = max(_prop_edge_floor_eff, 0.04)

        # Prop minutes floor — bench players on starter counting-stat lines lose.
        # Portis (4 MIN) and Caruso (21 MIN) losses show starter-line overs ship
        # bench players who never clear the line due to low minutes.
        _prop_minutes_cfg = cfg.get("props", {}).get("prop_minutes_floor")
        _prop_minutes_markets = cfg.get("props", {}).get("prop_minutes_floor_markets", [])
        if _prop_minutes_cfg is not None and _prop_mkt in _prop_minutes_markets:
            _prop_ctx = c.get("ctx") or {}
            _proj_min = _prop_ctx.get("proj_min", c.get("proj_min", _prop_ctx.get("minutes")))
            if _proj_min is None:
                _pstats = c.get("pstats", {}) or {}
                _proj_min = _pstats.get("MIN", _pstats.get("minutes"))
            try:
                _proj_min_f = float(_proj_min) if _proj_min is not None else None
            except (TypeError, ValueError):
                _proj_min_f = None
            if _proj_min_f is not None and _proj_min_f < float(_prop_minutes_cfg):
                _prop_edge_skipped += 1
                _c["prop_skip_reason"] = f"minutes floor: {_proj_min_f:.0f} MIN < {float(_prop_minutes_cfg):.0f}"
                continue
        # Attach live game state for live props so the context-aware Monte Carlo
        # re-anchors to the actual rest-of-game state.
        _live_state = None
        _live_score = None
        if c.get("live"):
            _espn_eid = c.get("espn_event_id") or c.get("event_id")
            if _espn_eid:
                try:
                    _ls = espn.live_game_state(c.get("sport", ""), _espn_eid)
                    if _ls:
                        _live_state = _ls.get("state")
                        _live_score = (_ls.get("home_score"), _ls.get("away_score")) if (
                            _ls.get("home_score") is not None and _ls.get("away_score") is not None
                        ) else None
                        c["live_state"] = _ls
                        # Live prop guard: skip overs where stat already clears line,
                        # unders where stat already below line (Koby Young Under 1.5 REC
                        # loss: 2 receptions early cleared the line). ESPN live stats keyed
                        # by player name lower -> {PTS/REB/AST, frac_left}.
                        _live_stats_map = _live_stats_by_sport.get(c.get("sport", ""), {})
                        _pname = (c.get("prop_player") or c.get("player") or "").strip().lower()
                        _ls_rec = _live_stats_map.get(_pname) if _live_stats_map else None
                        if _ls_rec and c.get("point") is not None:
                            try:
                                _pt = float(c["point"])
                            except (TypeError, ValueError):
                                _pt = None
                            if _pt is not None:
                                _side_key = str(c.get("side", c.get("outcome", ""))).lower()
                                if _side_key == "over":
                                    for _stat_k in ("PTS", "REB", "AST", "REC", "SHOTS"):
                                        if _stat_k in _ls_rec and float(_ls_rec[_stat_k]) >= _pt:
                                            _prop_edge_skipped += 1
                                            _c["prop_skip_reason"] = f"live stat already clears line ({_ls_rec[_stat_k]} >= {_pt})"
                                            continue
                                elif _side_key == "under":
                                    for _stat_k in ("PTS", "REB", "AST", "REC", "SHOTS"):
                                        if _stat_k in _ls_rec and float(_ls_rec[_stat_k]) <= _pt:
                                            _prop_edge_skipped += 1
                                            _c["prop_skip_reason"] = f"live stat already clears line ({_ls_rec[_stat_k]} <= {_pt})"
                                            continue
                except Exception:
                    pass

        # Item 8: Monte Carlo gate for props — context-aware (injuries, weather,
        # news, rest/travel; live re-anchor to actual score/time/period).
        # Runs identically for paid and fallback now that Pinnacle real-time lines exist.
        if _mc_enabled and prop_mp_for_gate is not None and price is not None:
            try:
                # Live odds sensitivity — skip if line moved against model since it fired.
                _live_check = _price_moved_against(
                    c.get("model_price", price),
                    price,
                    max_move_cents=float(_mc_cfg.get("max_move_cents", 10)),
                )
                if _live_check and _live_check["moved_against"]:
                    _mc_dropped += 1
                    _c["mc_reject_reason"] = f"live odds moved {_live_check['move_cents']:+.1f}c against model"
                    continue
                # Sharp-book lag detection for props. Pinnapi now feeds real-time
                # Pinnacle lines to odds_snapshots on fallback, so the gate runs
                # identically for paid and fallback props.
                _lag_check = _sharp_book_lag_gate(c)
                if _lag_check is not None and not _lag_check["pass"]:
                    _mc_dropped += 1
                    _c["mc_reject_reason"] = _lag_check["reason"]
                    continue
                print(f"[PROP-MC-BEFORE] player={c.get('prop_player','')} sport={c.get('sport','')} market={c.get('market','')} price={price} mp={prop_mp_for_gate:.3f} edge={prop_edge_for_gate:.3f}", flush=True)
                _mc_result = _mc_gate_ctx(
                    {**c, "model_prob": prop_mp_for_gate, "price": price},
                    c.get("ctx") or {},
                    min_edge=_prop_edge_floor_eff,
                    min_prob_profit=_prop_prob_floor_eff,
                    n_simulations=_mc_n_sims,
                    check_live_odds=True,
                    sport=c.get("sport", ""),
                    side_team=c.get("prop_player") or c.get("side_team"),
                    side=c.get("side", c.get("outcome", "")),
                    market=c.get("market", ""),
                    point=c.get("point"),
                    is_live=bool(c.get("live")),
                    live_state=_live_state,
                    live_score=_live_score,
                    venues=c.get("book_prices") or {},
                    db_conn=db,
                )
                _mc_n += 1
                if not _mc_result["pass"]:
                    _mc_dropped += 1
                    _prop_mc_dropped += 1
                    _c["mc_reject_reason"] = _mc_result["reason"]
                    print(f"[PROP-MC-DROP] player={c.get('prop_player','')} market={c.get('market','')} price={price} mp={prop_mp_for_gate:.3f} edge={prop_edge_for_gate:+.3f} reason={_mc_result['reason']}", flush=True)
                    continue
                _c["mc_sim"] = _mc_result["sim"]
                _c["mc_edge"] = _mc_result["sim"]["edge"]
                _c["mc_prob_profit"] = _mc_result["sim"]["prob_profit"]
                _c["mc_expected_value"] = _mc_result["sim"]["expected_value"]
                # Item 4: Kelly sizing from Monte Carlo variance — size smaller when uncertainty is high
                # Item 4b: High-variance NCAAB spreads size smaller — extreme spreads
                # (>10 pts) have higher margin prediction error, so cap kelly lower.
                _max_kelly = float(_mc_cfg.get("max_kelly", 0.05))
                _mkt = c.get("market", "")
                _sport = c.get("sport", "")
                _point = c.get("point")
                if _sport == "americanfootball_ncaaf" and _mkt == "spreads" and _point is not None:
                    try:
                        if abs(float(_point)) >= 10.0:
                            _max_kelly = min(_max_kelly, 0.025)  # half Kelly for large NCAAB spreads
                    except (TypeError, ValueError):
                        pass
                _kelly_result = _kelly_from_mc(
                    _mc_result["sim"],
                    price,
                    kelly_fraction=float(_mc_cfg.get("kelly_fraction", 0.25)),
                    max_kelly=_max_kelly,
                )
                _c["kelly_fraction"] = round(_kelly_result["kelly_fraction"], 4)
                _c["kelly_units"] = round(_kelly_result["kelly_units"], 4)
                _c["kelly_from_mc"] = True
            except Exception as _e:
                import sys as _sys
                print(f"WARN swallowed MC prop gate: {_e}", file=_sys.stderr)
        _dfs.append(c)
        _prop_survived += 1

    _prop_floor_skipped = _prop_edge_skipped + _prop_prob_skipped
    if _prop_floor_skipped:
        print(f"[DIAG] props: {prop_cands_before_filter} cands | edge/prob/minutes/live skipped {_prop_floor_skipped} | MC dropped {_prop_mc_dropped} | survived to dedup {_prop_survived}", flush=True)
    # One prop per player globally — dedup by player name regardless of matchup orientation
    # (e.g. "Seattle vs LA Rams" and "LA Rams @ Seattle" are the same game, different event_id)
    _best_prop_per_player = {}
    for p in _dfs:
        _pl = p.get("prop_player") or p.get("side") or p.get("player")
        if not _pl:
            continue
        _cur = _best_prop_per_player.get(_pl)
        if _cur is None or p.get("model_prob", 0) > _cur.get("model_prob", 0):
            _best_prop_per_player[_pl] = p
    # Item 4: Don't bet both sides — dedupe Over/Under for same player/market/event
    # If both Over and Under exist for the same player+market+event, keep only the
    # side with higher edge. Shipping both guarantees -vig loss.
    _seen_prop_key = set()
    _dfs1_deduped = []
    for p in _dfs:
        _pl = p.get("prop_player") or p.get("side") or p.get("player")
        _mk = p.get("market", "")
        _eid = p.get("event_id", "")
        _side_key = str((p.get("side", p.get("outcome", "")) or "")).strip().lower()
        if _side_key in ("over", "o"):
            _side_key = "over"
        elif _side_key in ("under", "u"):
            _side_key = "under"
        else:
            _side_key = None
        # Only dedupe within same market where over/under are mutually exclusive
        if _side_key and _mk.startswith("player_"):
            _pk = (_pl, _mk, _eid)
            if _pk in _seen_prop_key:
                continue  # already have this player+market — skip the other side
            _seen_prop_key.add(_pk)
        _dfs1_deduped.append(p)
    _dfs1 = _dfs1_deduped
    # Max 2 players per event, max 1 per team per event.
    # Teammates hit together (correlated exposure) — split across both teams
    # for natural hedging instead of same-team correlation.
    _per_event = {}
    for p in _dfs1:
        _eid = p.get("event_id")
        _per_event.setdefault(_eid, []).append(p)
    _dfs2 = []
    for _eid, _plist in _per_event.items():
        _plist.sort(key=lambda p: (p.get("edge", 0), p.get("model_prob", 0)), reverse=True)
        _selected = []
        _teams_seen = set()
        for p in _plist:
            _team = p.get("side_team") or p.get("prop_player") or ""
            if _team in _teams_seen:
                continue  # already have this team's player — avoid correlated exposure
            _teams_seen.add(_team)
            _selected.append(p)
            if len(_selected) >= 2:
                break
        _dfs2.extend(_selected)
    # WR floor enforcement: tighten prop gate if live WR below floor
    _pre_floor_p = _wr_floor_result.get("props_pregame", {})
    _inplay_floor_p = _wr_floor_result.get("props_inplay", {})
    _pre_status_p = _pre_floor_p.get("status", "insufficient_sample")
    _inplay_status_p = _inplay_floor_p.get("status", "insufficient_sample")
    _pre_n_p = _pre_floor_p.get("n", 0)
    _inplay_n_p = _inplay_floor_p.get("n", 0)
    _prop_edge_multiplier_pregame = 0.0
    _prop_edge_multiplier_inplay = 0.0
    if _pre_status_p == "fail":
        _prop_edge_multiplier_pregame = 0.05
        print(f"[WR FLOOR] props_pregame WR={_pre_floor_p.get('wr','n/a')} below floor={_pre_floor_p.get('floor','n/a')} (n={_pre_n_p}) — raising pregame prop edge floor to 0.05", flush=True)
    elif _pre_status_p == "insufficient_sample":
        print(f"[WR FLOOR] props_pregame insufficient sample (n={_pre_n_p} < min_n={_pre_floor_p.get('min_n',30)}) — shipping pregame props", flush=True)
    elif _pre_status_p == "pass":
        print(f"[WR FLOOR] props_pregame WR={_pre_floor_p.get('wr')} >= floor={_pre_floor_p.get('floor')} (n={_pre_n_p}) — shipping pregame props", flush=True)
    if _inplay_status_p == "fail":
        _prop_edge_multiplier_inplay = 0.05
        print(f"[WR FLOOR] props_inplay WR={_inplay_floor_p.get('wr','n/a')} below floor={_inplay_floor_p.get('floor','n/a')} (n={_inplay_n_p}) — raising inplay prop edge floor to 0.05", flush=True)
    elif _inplay_status_p == "insufficient_sample":
        print(f"[WR FLOOR] props_inplay insufficient sample (n={_inplay_n_p} < min_n={_pre_floor_p.get('min_n',30)}) — shipping inplay props", flush=True)
    elif _inplay_status_p == "pass":
        print(f"[WR FLOOR] props_inplay WR={_inplay_floor_p.get('wr')} >= floor={_inplay_floor_p.get('floor')} (n={_inplay_n_p}) — shipping inplay props", flush=True)

    # Apply props WR floor filtering
    _dfs2_filtered = []
    for p in _dfs2:
        p_live = bool(p.get("live"))
        _edge_sel_p = p.get("edge", 0)
        _p_edge_mult = _prop_edge_multiplier_inplay if p_live else _prop_edge_multiplier_pregame
        if _edge_sel_p < _p_edge_mult:
            continue
        _dfs2_filtered.append(p)
    dfs = _dfs2_filtered
    print(f"[DIAG] props: after per-player dedup {len(_dfs1)}, after per-event team caps {len(_dfs2)}, after WR floor {len(_dfs2_filtered)}, final shipped {len(dfs)}", flush=True)
    # Attach event context to props for dfs_digest
    # Data-driven plain-language summaries for props (LLM polish, deterministic fallback)
    for p in dfs:
        p.setdefault("event_label", p.get("opponent", ""))
        p.setdefault("implied", p.get("implied_prob", 0))
        _fb = picks_mod.pick_reasoning_summary(p)
        _llm_summary_total += 1
        try:
            from statscout.llm import summarize_facts as _llm_summarize
            _label = p.get("event_label") or p.get("prop_player") or ""
            _llm = _llm_summarize(_label, p, _fb)
            if _llm:
                _fb = _llm
                _llm_summary_count += 1
        except Exception:
            pass
        p["summary"] = _fb
    print(f"[LLM-SUMMARY] props: {_llm_summary_count}/{_llm_summary_total} used LLM", flush=True)
    _llm_summary_count = 0
    _llm_summary_total = 0

    # Build parlays from main picks (gated by max_parlay_legs; 0 = disabled per config)
    parlays = []
    _max_parlay_legs = int(cfg.get("max_parlay_legs", 0))
    if _max_parlay_legs >= 2 and (final_picks or dfs):
        try:
            # Combine main picks and player props into one parlay pool — legs can mix
            # h2h/spreads/totals with player props, across leagues/sports, but never two
            # legs from the same event (SGPs handle same-game combos).
            parlay_pool = list(final_picks) + [p for p in dfs if p.get("event_id")]
            # full candidates (not slim formatted_picks) so leg summaries carry ctx/_pp context
            parlays = picks_mod.build_parlays(
                parlay_pool,
                max_legs=_max_parlay_legs,
                min_prob=float(cfg.get("min_parlay_leg_prob", 0.60)),
                max_leg_edge=float(cfg.get("max_parlay_edge", 0.08)),
            )
            for p in parlays:
                _legs = p.get("legs", []) or []
                p["event_id"] = "parlay:" + "+".join(str(_l.get("event_id", "")) for _l in _legs)
                p["event_label"] = "Cross-game parlay"
                p["sports"] = list(set(leg.get("sport", "") for leg in p.get("legs", [])))
                # Persist leg identities in category_scores so the grader can
                # resolve each leg's settled result. Format matches what
                # calibrate.py:grade_unsettled_picks expects for _leg_meta.
                p["category_scores"] = json.dumps({
                    "legs": [
                        {
                            "event_id": _l.get("event_id", ""),
                            "market": _l.get("market", "h2h"),
                            "side": _l.get("side", ""),
                        }
                        for _l in _legs
                    ]
                })
                # Plain-language rationale for parlay using facts from all legs (LLM polish, fallback template)
                if not p.get("summary"):
                    _pfb = picks_mod.parlay_summary(p)
                    _llm_summary_total += 1
                    try:
                        from statscout.llm import summarize_facts as _sf2
                        _pfacts = []
                        for _leg in p.get("legs", [])[:3]:
                            _pfacts.extend(picks_mod.summary_facts(_leg, _leg.get("ctx", {}) or {}))
                        _llm = _sf2("Parlay: " + p.get("event_label", ""), p.get("legs", [])[:3], _pfb)
                        p["summary"] = _llm if _llm else _pfb
                        if _llm:
                            _llm_summary_count += 1
                    except Exception:
                        p["summary"] = _pfb
        except Exception as _e:
            print(f"[Main] parlay build failed: {_e}")
            parlays = []

    # Build SGPs from main picks grouped by event
    sgps = []
    if final_picks:
        from collections import defaultdict
        by_event = defaultdict(list)
        for c in final_picks:  # full candidates carry price/prop_player/ctx needed by SGPEngine
            by_event[c["event_id"]].append(c)
        try:
            from statscout.engine.sgp_engine import SGPEngine
            _sgp_eng = SGPEngine(db=db, min_legs=2, max_legs=3)
            _mc_cfg = cfg.get("monte_carlo", {})
            _mc_apply_corr = bool(_mc_cfg.get("apply_correlation", True))
            for _eid, legs in by_event.items():
                if len(legs) >= 2:
                    _event_sgps = _sgp_eng.build_sgps_for_event(_eid, legs[0].get("sport", ""), legs, max_sgps=5)
                    for s in _event_sgps:
                        _slegs = s.get("legs", []) or []
                        # SGPLeg has no event_id field — use parent event_id from
                        # by_event.items() loop (_eid). All legs share it.
                        s["event_id"] = "sgp:" + "+".join(str(_eid) for _l in _slegs)
                        s["event_label"] = legs[0].get("event_label", "")
                        s["same_game"] = True
                        # Persist leg identities in category_scores so the grader
                        # can resolve each leg's settled result.
                        s["category_scores"] = json.dumps({
                            "legs": [
                                {
                                    "event_id": str(_eid),
                                    "market": _l.get("market", "h2h"),
                                    "side": _l.get("side", ""),
                                }
                                for _l in _slegs
                            ]
                        })
                        # Plain-language rationale for SGP using event facts (LLM polish, fallback template)
                        if not s.get("summary"):
                            _sfb = picks_mod.sgp_summary(s)
                            _llm_summary_total += 1
                            try:
                                from statscout.llm import summarize_facts as _sf3
                                _sgfacts = []
                                for _l in s.get("legs", [])[:3]:
                                    _sgfacts.extend(picks_mod.summary_facts(_l, _l.get("ctx", {}) or {}))
                                # Build correlation context for SGP legs
                                _players = set()
                                _teams = set()
                                _has_qb = False
                                _has_wr = False
                                for _l in s.get("legs", [])[:3]:
                                    _p = _l.get("_pp_player") or _l.get("prop_player")
                                    if _p:
                                        _players.add(_p)
                                    _tm = _l.get("prop_team") or _l.get("_prop_team") or _l.get("team")
                                    if _tm:
                                        _teams.add(_tm)
                                    _sk = str(_l.get("_pp_stat_key", "")).lower()
                                    if "qb" in _sk or "pass" in _sk:
                                        _has_qb = True
                                    if "wr" in _sk or "rec" in _sk:
                                        _has_wr = True
                                _sgp_corr = []
                                if len(_players) >= 2:
                                    _sgp_corr.append(f"{len(_players)} same players across legs")
                                if len(_teams) >= 2 and len(s.get("legs", [])) >= 2:
                                    _sgp_corr.append(f"{len(_teams)} same teams across legs")
                                if _has_qb and _has_wr:
                                    _sgp_corr.append("QB+WR correlation — QB completion helps WR catch")
                                if _sgp_corr:
                                    _sgfacts.append(" | ".join(_sgp_corr))
                                _llm = _sf3("SGP: " + s.get("event_label", ""), _sgfacts or s.get("legs", [])[:3], _sfb)
                                s["summary"] = _llm if _llm else _sfb
                                if _llm:
                                    _llm_summary_count += 1
                            except Exception:
                                s["summary"] = _sfb
                        sgps.append(s)
            sgps.sort(key=lambda s: (s.get("edge") or 0, s.get("ev") or 0, s.get("joint_prob") or s.get("model_prob") or 0), reverse=True)
            print(f"[LLM-SUMMARY] parlays/sgps: {_llm_summary_count}/{_llm_summary_total} used LLM", flush=True)
            # Apply correlation matrix to SGP legs (QB+WR positive correlation)
            if _mc_apply_corr and len(legs) >= 2:
                correlated_legs = _mc_apply_corr_func([
                    {
                        "model_prob": l.get("model_prob", 0),
                        "price": l.get("price", -110),
                        "player": l.get("player", ""),
                        "team": l.get("team", ""),
                        "position": l.get("position", ""),
                        "market": l.get("market", ""),
                    }
                    for l in legs
                ])
                # Update model_probs in SGP legs after correlation adjustment
                for i, l in enumerate(s.get("legs", [])):
                    if i < len(correlated_legs):
                        l["model_prob_corr"] = correlated_legs[i]["model_prob"]
        except Exception as _e:
            print(f"[Main] SGP build failed: {_e}")
            sgps = []

    # Build SGPs from same-game player props (e.g. Brooks + Jacobs on Bears-Packers)
    # SGPEngine already handles player-prop correlations (QB+WR, teammates, same-player).
    prop_sgps = []
    if dfs:
        from collections import defaultdict
        _prop_by_event = defaultdict(list)
        for p in dfs:
            _prop_by_event[p.get("event_id")].append(p)
        try:
            _sgp_eng = SGPEngine(db=db, min_legs=2, max_legs=3)
            for _eid, _legs in _prop_by_event.items():
                if len(_legs) >= 2:
                    _ev_props = _sgp_eng.build_sgps_for_event(
                        _eid, _legs[0].get("sport", ""), _legs, max_sgps=5
                    )
                    for s in _ev_props:
                        _slegs = s.get("legs", []) or []
                        s["event_id"] = "prop-sgp:" + "+".join(str(_eid) for _l in _slegs)
                        s["event_label"] = _legs[0].get("event_label", "")
                        s["same_game"] = True
                        s["from_props"] = True
                        # Persist leg identities in category_scores so the grader
                        # can resolve each leg's settled result.
                        s["category_scores"] = json.dumps({
                            "legs": [
                                {
                                    "event_id": str(_eid),
                                    "market": _l.get("market", "h2h"),
                                    "side": _l.get("side", ""),
                                }
                                for _l in _slegs
                            ]
                        })
                        prop_sgps.append(s)
            prop_sgps.sort(
                key=lambda s: (s.get("edge") or 0, s.get("ev") or 0, s.get("joint_prob") or s.get("model_prob") or 0),
                reverse=True,
            )
        except Exception as _e:
            print(f"[Main] prop SGP build failed: {_e}")
            prop_sgps = []
    # Merge prop SGPs into the shared sgps list so they reach the parlay digest
    sgps.extend(prop_sgps)
    sgps.sort(
        key=lambda s: (s.get("edge") or 0, s.get("ev") or 0, s.get("joint_prob") or s.get("model_prob") or 0),
        reverse=True,
    )

    # Context-aware Monte Carlo gate for parlays and SGPs — simulate each leg
    _parlay_edge_floor = float(cfg.get("max_parlay_edge_floor", 0.10))
    _sgp_edge_floor = float(cfg.get("max_sgp_edge_floor", 0.12))

    # with full context (injuries, weather, news, rest/travel; live re-anchor to
    # actual score/time/period) and require P(profit) above threshold plus a
    # positive edge on the joint simulation. Exotics that don't clear the gate
    # are filtered out before they reach Telegram.
    _mc_ctx_cfg = cfg.get("monte_carlo", {})
    _mc_ctx_enabled = bool(_mc_ctx_cfg.get("enabled", True))
    _mc_ctx_n_sims = int(_mc_ctx_cfg.get("n_simulations", 5000))
    _mc_ctx_parlay_min_pp = float(_mc_ctx_cfg.get("min_prob_profit_parlay", 0.60))
    if _mc_ctx_enabled:
        _gated_parlays = []
        for _p in parlays:
            _legs = _p.get("legs", []) or []
            if not _legs:
                continue
            # Fallback picks use the same gate as paid — delayed free odds are
            # already degraded (model_prob capped at breakeven+0.05, edge -0.03),
            # so no additional loosening is needed.
            _p_is_fb = bool(
                any(
                    l.get("fallback_source") or l.get("stale_odds") or l.get("fallback_degraded")
                    for l in _legs
                )
            )
            _parlay_edge_floor_eff = float(_parlay_edge_floor)
            _parlay_min_pp_eff = _mc_ctx_parlay_min_pp
            _mc_res = _mc_gate_ctx_parlay(
                _legs,
                _p.get("ctx") or {},
                min_edge=_parlay_edge_floor_eff,
                min_prob_profit=_parlay_min_pp_eff,
                n_simulations=_mc_ctx_n_sims,
                sport=_p.get("sport", ""),
                is_live=bool(_p.get("live")),
            )
            if _mc_res["pass"]:
                _p["mc_sim"] = _mc_res["sim"]
                _p["mc_edge"] = _mc_res["sim"]["edge"]
                _p["mc_prob_profit"] = _mc_res["sim"]["prob_profit"]
                _p["mc_expected_value"] = _mc_res["sim"]["expected_value"]
                _p["joint_prob"] = _mc_res["sim"]["model_prob"]
                _p["edge"] = _mc_res["sim"]["edge"]
                _gated_parlays.append(_p)
            else:
                _p["mc_reject_reason"] = _mc_res["reason"]
        parlays = _gated_parlays

        _gated_sgps = []
        for _s in sgps:
            _legs = _s.get("legs", []) or []
            if not _legs:
                continue
            # Fallback SGPs use the same gate as paid — delayed free odds are
            # already degraded (model_prob capped at breakeven+0.05, edge -0.03).
            _s_is_fb = bool(
                any(
                    l.get("fallback_source") or l.get("stale_odds") or l.get("fallback_degraded")
                    for l in _legs
                )
            )
            _sgp_edge_floor_eff = float(_sgp_edge_floor)
            _sgp_min_pp_eff = _mc_ctx_parlay_min_pp
            _mc_res = _mc_gate_ctx_parlay(
                _legs,
                _s.get("ctx") or {},
                min_edge=_sgp_edge_floor_eff,
                min_prob_profit=_sgp_min_pp_eff,
                n_simulations=_mc_ctx_n_sims,
                sport=_s.get("sport", ""),
                is_live=bool(_s.get("live")),
            )
            if _mc_res["pass"]:
                _s["mc_sim"] = _mc_res["sim"]
                _s["mc_edge"] = _mc_res["sim"]["edge"]
                _s["mc_prob_profit"] = _mc_res["sim"]["prob_profit"]
                _s["mc_expected_value"] = _mc_res["sim"]["expected_value"]
                _s["joint_prob"] = _mc_res["sim"]["model_prob"]
                _s["edge"] = _mc_res["sim"]["edge"]
                _gated_sgps.append(_s)
            else:
                _s["mc_reject_reason"] = _mc_res["reason"]
        sgps = _gated_sgps

    # Cap parlays/SGPs — high-vig exotics, ship only the best few.
    # max 3 parlays + max 3 SGPs = max 6 exotics per digest.
    _max_parlays = 3
    _max_sgps = 3
    parlays = parlays[:_max_parlays]
    _sgp_only = [s for s in sgps if s.get("same_game")]
    sgps = _sgp_only[:_max_sgps]

    # Build Wong teasers from gated final picks (crosses key numbers 3 and 7)
    teasers = []
    if final_picks:
        try:
            teasers = picks_mod.build_teasers(
                final_picks,
                teaser_points=int(cfg.get("teaser_points", 6)),
                max_legs=int(cfg.get("max_teaser_legs", 3)),
                min_leg_prob=float(cfg.get("min_teaser_leg_prob", 0.60)),
                max_leg_prob=float(cfg.get("max_teaser_leg_prob", 0.75)),
                top_n=int(cfg.get("max_teasers", 3)),
            )
            for t in teasers:
                t["event_id"] = f"teaser_{uuid.uuid4().hex[:8]}"
                t["event_label"] = "Wong teaser"
                t["same_game"] = False
                # shape for telegram.parlay_digest(teaser=...): legs, payout, lines
                t["payout"] = t.get("payout_decimal", 2.400)
                t["lines"] = [float(c.get("point", 0)) for c in t.get("legs", [])]
        except Exception as _e:
            print(f"[Main] teaser build failed: {_e}")
            teasers = []
    _teaser = teasers[0] if teasers else None
    # event_notes placeholder (props carry their own summary lines)
    event_notes = {}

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

    # Kaggle CLV archived (dead code — returns 'No prop picks to grade').

    # Grade unsettled picks using final scores from free league APIs (MLB statsapi, NHL api-web)
    # Not an odds source — only used to mark pick results (win/loss) for calibration.
    # STATSCOUT_SKIP_GRADING=1 skips the backlog settle (12k+ rows, each an LLM call) — used for
    # manual pick-delivery runs where grading is not the point. Default: grade as before.
    if os.getenv("STATSCOUT_SKIP_GRADING") == "1":
        print("[Main] STATSCOUT_SKIP_GRADING=1 — skipping pick/prop grading backlog", flush=True)
        grading = {"graded": 0, "errors": []}
        prop_grading = {"graded": 0, "skipped": 0, "errors": 0}
    if os.getenv("STATSCOUT_SKIP_GRADING") != "1":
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

        # Auto-retrain ML model when enough new settled picks accumulate
        # Also retrain when any WR floor family fails (WR below floor → model may be stale)
        try:
            from statscout.engine.ml_retrain import load_model, train
            _ml_cfg = cfg.get("ml_retrain", {})
            if _ml_cfg.get("enabled", False):
                _retrain_min_new = int(_ml_cfg.get("retrain_min_new", 10))
                _last_retrain_n = int(dbmod.meta_get(db, "ml_retrain_n_at_train") or 0)
                _new_settled = int(dbmod.meta_get(db, "settled_picks_at_train") or 0)
                _current_settled = int(db.execute(
                    "SELECT COUNT(*) FROM picks WHERE result IN ('win','loss') AND paper=0"
                ).fetchone()[0]) + int(db.execute(
                    "SELECT COUNT(*) FROM prop_picks WHERE result IN ('win','loss')"
                ).fetchone()[0])
                # Recompute WR floor after grading just ran — previous _wr_floor_result
                # is from before this run's grading pass
                _wr_floor_result = calibrate.check_wr_floor(db, cfg)
                _wr_floor_failing = any(
                    fam.get("status") == "fail"
                    for fam in _wr_floor_result.values()
                    if isinstance(fam, dict)
                )
                _wr_floor_trigger = _ml_cfg.get("retrain_on_wr_floor_fail", True)
                _volume_trigger = _current_settled - _last_retrain_n >= _retrain_min_new
                _db_path = cfg.get("db_path", "statscout.db")
                _wr_cooldown_hours = int(_ml_cfg.get("retrain_wr_floor_cooldown_hours", 24))
                _last_wr_retrain = dbmod.meta_get(db, "ml_retrain_wr_floor_at_train") or 0
                import time as _time_mod
                _wr_cooldown_elapsed = (_time_mod.time() - float(_last_wr_retrain)) / 3600.0

                if _wr_floor_failing and _wr_floor_trigger and _wr_cooldown_elapsed >= _wr_cooldown_hours:
                    print(f"[ML-RETRAIN] WR floor failing — triggering retrain (effects next run)", flush=True)
                    _ret = train(_db_path, min_n=int(_ml_cfg.get("min_n", 30)),
                                 days_back=int(_ml_cfg.get("days_back", 180)))
                    if _ret.get("status") == "trained":
                        dbmod.meta_set(db, "ml_retrain_n_at_train", str(_current_settled))
                        dbmod.meta_set(db, "ml_retrain_wr_floor_at_train", str(_time_mod.time()))
                        print(f"ML retrained: n={_ret['n']}, "
                            f"ROC-AUC={_ret['metrics'].get('roc_auc', 0):.3f}, "
                            f"Brier={_ret['metrics'].get('brier', 0):.3f}", flush=True)
                    else:
                        failures.append(f"ML retrain skipped: {_ret.get('message')}")
                elif _volume_trigger:
                    print(f"[ML-RETRAIN] Volume threshold met — triggering retrain (effects next run)", flush=True)
                    _ret = train(_db_path, min_n=int(_ml_cfg.get("min_n", 30)),
                                 days_back=int(_ml_cfg.get("days_back", 180)))
                    if _ret.get("status") == "trained":
                        dbmod.meta_set(db, "ml_retrain_n_at_train", str(_current_settled))
                        print(f"ML retrained: n={_ret['n']}, "
                            f"ROC-AUC={_ret['metrics'].get('roc_auc', 0):.3f}, "
                            f"Brier={_ret['metrics'].get('brier', 0):.3f}", flush=True)
                    else:
                        failures.append(f"ML retrain skipped: {_ret.get('message')}")
                else:
                    _remaining = _retrain_min_new - (_current_settled - _last_retrain_n)
                    print(f"[ML-RETRAIN] need {_remaining} more settled picks before retrain", flush=True)

        except Exception as _e:
            failures.append(_redact(f"ML retrain error: {_e}"))

        # Auto backtest: retroactive ML sweep each run so edge is tracked automatically
        try:
            from statscout.backtest import run_sweep as backtest_sweep
            _bt_cfg = cfg.get("backtest", {})
            if _bt_cfg.get("enabled", True):
                _bt_result = backtest_sweep(db_path="statscout.db", days=int(_bt_cfg.get("days", 90)),
                                            retroactive=True)
                # run_sweep prints results; parse best from return
                if _bt_result and isinstance(_bt_result, tuple) and len(_bt_result) >= 6:
                    _edge_floor, _kelly, _n, _risked, _won, _roi = _bt_result[:6]
                    print(f"Backtest sweep: best edge_floor={_edge_floor} "
                        f"kelly={_kelly} n={_n} ROI={_roi:+.1%}", flush=True)
        except Exception as _e:
            failures.append(_redact(f"Backtest error: {_e}"))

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
                    print("Alert drain: telegram push failed", flush=True)
        except Exception as e:
            failures.append(_redact(f"alert drain: {e}"))
    # --- Stop-loss / drawdown circuit breaker ---
    # Halt the run if day or week realized loss exceeds configured units.
    # Halted runs skip Kelly sizing and shipping; the halted_until meta is
    # persisted so subsequent runs stay halted until the expiry passes.
    _sl_day = float(cfg.get("stop_loss_day_units", 0) or 0)
    _sl_week = float(cfg.get("stop_loss_week_units", 0) or 0)
    if (_sl_day > 0 or _sl_week > 0) and not halted:
        try:
            _now_ts = time.time()
            _today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            _week_ago = _now_ts - 7 * 86400
            _day_loss = 0.0
            _week_loss = 0.0
            for _r in db.execute(
                "SELECT units, ts FROM picks WHERE result IS NOT NULL AND result != 'void' AND units IS NOT NULL"
            ).fetchall():
                _u = float(_r["units"] or 0)
                if _u >= 0:
                    continue  # only losses count toward stop-loss
                _ts = float(_r["ts"] or 0)
                if _ts >= _week_ago:
                    _week_loss += _u
                    if datetime.datetime.fromtimestamp(_ts, datetime.timezone.utc).strftime("%Y-%m-%d") == _today:
                        _day_loss += _u
            if _sl_day > 0 and _day_loss <= -_sl_day:
                _halted = True
                _reason = f"day loss {abs(_day_loss):.1f}u >= stop_loss_day_units {_sl_day}u"
            elif _sl_week > 0 and _week_loss <= -_sl_week:
                _halted = True
                _reason = f"week loss {abs(_week_loss):.1f}u >= stop_loss_week_units {_sl_week}u"
            if _halted:
                _expiry = _now_ts + 24 * 86400  # halt for 24h
                dbmod.meta_set(db, "halted_until", _expiry)
                _halted_until = _expiry
                halted = True
                failures.append(f"stop-loss circuit breaker tripped: {_reason}; halted until {datetime.datetime.fromtimestamp(_expiry, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
                print(f"[Main] HALTED by stop-loss: {_reason}", flush=True)
        except Exception as _e:
            failures.append(_redact(f"stop-loss check error: {_e}"))
    # Clear expired halt
    if _halted_until > 0 and time.time() >= _halted_until:
        try:
            dbmod.meta_set(db, "halted_until", 0)
            _halted_until = 0
            halted = False
            print("[Main] Stop-loss expiry passed — run no longer halted", flush=True)
        except Exception as _e:
            failures.append(_redact(f"stop-loss expiry clear error: {_e}"))
    # 2026-12-20: fallback picks get a "FALLBACK" label in the digest header so the user
    # knows these came from the free odds source (TheRundown), not the paid Odds API.
    _fb_label = bool(_fallback_odds) and os.getenv("STATSCOUT_NO_FALLBACK") != "1"
    # Item 1: Kelly criterion bet sizing - size each pick by edge confidence
    _kelly_fraction = float(cfg.get("kelly_fraction", 0.25))
    _kelly_max = float(cfg.get("kelly_max_fraction", 0.05))
    # Per-family settled counts for edge-uncertainty-adjusted Kelly sizing:
    # thinner sample -> wider σ_e -> smaller stake when edge is uncertain.
    _fam_counts: Dict[str, int] = {}
    for _fam_name in ("h2h", "spreads", "totals", "props", "parlay"):
        try:
            _sc = prob_scores(db, "picks", family=_fam_name, limit=500)
            _fam_counts[_fam_name] = _sc.get("n", 0) if _sc else 0
        except Exception:
            _fam_counts[_fam_name] = 0
    for _c in formatted_picks:
        _price = _c.get("best_price") or _c.get("price", 0)
        _mp = _c.get("model_prob", 0)
        _edge = _c.get("edge", 0)
        _mkt = _c.get("market", "h2h")
        _fam = _mf(_mkt) if _mkt else "h2h"
        _certified = _fam not in _wf_fail_families and not _c.get("fallback_degraded")
        _n_settled = _fam_counts.get(_fam, 0)
        _kelly = size_bet_edge_uncertainty(
            _mp, _price, edge=_edge, n_settled=_n_settled,
            certified=_certified, kelly_frac=_kelly_fraction,
            max_fraction=_kelly_max)
        _c["kelly_fraction"] = round(_kelly, 4)
        _c["kelly_units"] = round(_kelly * 100, 1)  # percent of bankroll
        if not _c.get("best_price"):
            _c["best_price"] = _price
    # Correlation-aware Kelly sizing: positively correlated picks behave like fewer,
    # larger bets, so full one-bet stakes become an overbet. Scale each pick's Kelly
    # down by the sum of its pairwise correlations with other selected picks (same game
    # or correlated markets). Research: pairwise rho 0.10 across 10 games cuts card growth
    # materially; same-game legs are far more correlated.
    _kelly_corr_cfg = cfg.get("kelly_correlation", {})
    _kelly_corr_enabled = bool(_kelly_corr_cfg.get("enabled", True))
    _kelly_corr_scale = float(_kelly_corr_cfg.get("scale_factor", 1.0))  # multiplier on sum(rho)
    if _kelly_corr_enabled and formatted_picks:
        from statscout.engine.odds_math import market_pair_correlation as _mpc
        _db_for_corr = db
        for _i, _ci in enumerate(formatted_picks):
            _ei = _ci.get("event_id")
            _mi = _ci.get("market", "h2h")
            _si = _ci.get("side", "")
            _rho_sum = 0.0
            for _j, _cj in enumerate(formatted_picks):
                if _j == _i:
                    continue
                _ej = _cj.get("event_id")
                _mj = _cj.get("market", "h2h")
                _sj = _cj.get("side", "")
                _rho = 0.0
                if _ei and _ej and _ei == _ej:
                    # same game: market-pair correlation prior
                    _rho = _mpc(_mi, _mj, db=_db_for_corr, sport=_ci.get("sport", ""))
                elif _mi == _mj and _si == _sj and (_ci.get("prop_player") or _cj.get("prop_player")):
                    # same player prop across games: player-level correlation
                    _rho = 0.15
                _rho_sum += abs(_rho)
            _adj = 1.0 / (1.0 + _kelly_corr_scale * _rho_sum)
            _ci["kelly_fraction"] = round(max(0.0, _ci["kelly_fraction"] * _adj), 4)
            _ci["kelly_units"] = round(max(0.0, _ci["kelly_fraction"] * 100), 1)
            _ci["kelly_corr_rho_sum"] = round(_rho_sum, 3)
    # Correlation filter - prevent correlated picks from same game/player
    _corr_cfg = cfg.get("correlation", {})
    _max_props_per_game = int(_corr_cfg.get("max_props_per_game", 2))
    _max_props_per_player = int(_corr_cfg.get("max_props_per_player", 1))
    _max_exposure_per_team = float(_corr_cfg.get("max_exposure_per_team", 2.0))
    # Item 6: Maximum bet per event across multiple props - cumulative kelly cap per
    # (event_id, player). Prevents overexposure to a single game via multiple player props.
    _max_prop_exposure_per_event_player = float(_corr_cfg.get("max_prop_exposure_per_event_player", 1.0))
    _used_players = set()
    _used_games = set()
    _team_exposure = {}  # (event_id, team) -> cumulative kelly_units
    _event_player_exposure = {}  # (event_id, player) -> cumulative kelly_units
    _final_picks = []
    for _c in formatted_picks:
        _player = _c.get("player_id") or _c.get("player_name")
        _game = _c.get("event_id") or _c.get("game_id")
        _skip = False
        if _player and _player in _used_players:
            _skip = True
        if _game and _game in _used_games:
            _skip = True
        # Item 6: per-event-player exposure cap
        if _player and _game:
            _ep_key = (_game, _player)
            _cur_ep = _event_player_exposure.get(_ep_key, 0.0)
            _pick_units = float(_c.get("kelly_units", 0) or 0)
            if _cur_ep + _pick_units > _max_prop_exposure_per_event_player:
                _skip = True
                _c["_exposure_skip"] = f"player {_player} over {_max_prop_exposure_per_event_player}u event cap"
        # Team exposure cap: skip if this pick would push a team over max_exposure_per_team units
        if not _skip and _max_exposure_per_team > 0:
            _team = _c.get("side_team") or _c.get("team")
            if _team and _game:
                _exp_key = (_game, _team)
                _cur_exp = _team_exposure.get(_exp_key, 0.0)
                _pick_units = float(_c.get("kelly_units", 0) or 0)
                if _cur_exp + _pick_units > _max_exposure_per_team:
                    _skip = True
                    _c["_exposure_skip"] = f"team {_team} over {_max_exposure_per_team}u cap"
        if not _skip:
            _final_picks.append(_c)
            if _player:
                _used_players.add(_player)
                if _game:
                    _event_player_exposure[(_game, _player)] = _event_player_exposure.get((_game, _player), 0.0) + float(_c.get("kelly_units", 0) or 0)
            if _game:
                _used_games.add(_game)
            if _team and _game:
                _pick_units = float(_c.get("kelly_units", 0) or 0)
                _team_exposure[(_game, _team)] = _team_exposure.get((_game, _team), 0.0) + _pick_units
    # Item 5: Max exposure per sport across multiple props — cumulative kelly cap per
    # sport to prevent over-concentration in any single sport's props.
    _max_exposure_per_sport_units = float(_corr_cfg.get("max_exposure_per_sport_units", 4.0))
    _sport_exposure = {}  # sport -> cumulative kelly_units
    _final_picks2 = []
    for _c in _final_picks:
        _sport = _c.get("sport", "")
        _pick_units = float(_c.get("kelly_units", 0) or 0)
        _cur_sport = _sport_exposure.get(_sport, 0.0)
        if _cur_sport + _pick_units > _max_exposure_per_sport_units:
            _c["_exposure_skip"] = f"sport {_sport} over {_max_exposure_per_sport_units}u cap"
            continue
        _final_picks2.append(_c)
        _sport_exposure[_sport] = _cur_sport + _pick_units
    formatted_picks = _final_picks2
    # Item 9: Prop ↔ team total correlation haircut — a player prop Over and team total
    # Over on the same team/game are positively correlated (stars score more when the
    # team scores more). Reduce edge so correlated pairs don't double-count one signal.
    _ptc_cfg = cfg.get("prop_total_correlation", {})
    if _ptc_cfg.get("enabled", True) and formatted_picks:
        _ptc_haircut = float(_ptc_cfg.get("haircut_factor", 0.10))
        _total_over = set()
        _total_under = set()
        for _c in formatted_picks:
            _mkt = _c.get("market", "h2h")
            _side = str(_c.get("side", "")).lower()
            if _mkt in ("totals", "team_totals") and _c.get("event_id"):
                _tm = _c.get("side_team") or _c.get("team")
                if not _tm:
                    continue
                if _side in ("over", "o"):
                    _total_over.add((_c["event_id"], _tm))
                elif _side in ("under", "u"):
                    _total_under.add((_c["event_id"], _tm))
        _ptc_n = 0
        for _c in formatted_picks:
            _mkt = _c.get("market", "h2h") or ""
            if not _mkt.startswith("player_"):
                continue
            _tm = _c.get("side_team") or _c.get("team")
            if not (_c.get("event_id") and _tm):
                continue
            _side = str(_c.get("side", "")).lower()
            _correlated = False
            if _side in ("over", "o") and (_c["event_id"], _tm) in _total_over:
                _correlated = True
            elif _side in ("under", "u") and (_c["event_id"], _tm) in _total_under:
                _correlated = True
            if _correlated:
                _c["edge"] = round(max(0.0, _c.get("edge", 0) * (1.0 - _ptc_haircut)), 4)
                _c["prop_total_haircut"] = round(_ptc_haircut, 4)
                _ptc_n += 1
        if _ptc_n:
            print(f"[PROP-TOTAL-CORR] haircut {_ptc_n} player prop + team total pairs by {int(_ptc_haircut*100)}%", flush=True)
    # Item 7: Calibration-based market gating - Pause markets with poor calibration
    _cal_cfg = cfg.get("calibration_gating", {})
    if _cal_cfg.get("enabled", True):
        _cal_min_n = int(_cal_cfg.get("min_n", 15))
        _cal_max_brier = float(_cal_cfg.get("max_brier", 0.25))
        _cal_paused = set()
        try:
            from statscout.engine.calibrate import prob_scores
            for fam in ("h2h", "spreads", "totals", "props"):
                _tbl = "prop_picks" if fam == "props" else "picks"
                _sc = prob_scores(db, _tbl, family=fam, limit=200)
                if _sc.get("n", 0) >= _cal_min_n and _sc.get("brier", 1.0) > _cal_max_brier:
                    _cal_paused.add(fam)
        except Exception:
            pass
        if _cal_paused:
            print(f"[CALIBRATION-PAUSE] Markets paused: {_cal_paused}", flush=True)
        # Don't pause fallback picks for calibration — they can't build history
        # without shipping. Only pause paid-path markets.
        _fb_markets = set()
        for c in eligible:
            if c.get('fallback_source'):
                _fb_markets.add(c.get('market', 'h2h'))
        _cal_paused_for_filter = _cal_paused - _fb_markets
        eligible = [c for c in eligible if c.get("market", "h2h") not in _cal_paused_for_filter]
        formatted_picks = [c for c in formatted_picks if c.get("market", "h2h") not in _cal_paused_for_filter]
        # Don't pause fallback props for calibration — they can't build
        # history without shipping. Only pause paid-path picks.
        if "props" in _cal_paused and not any(c.get('fallback_source') for c in dfs):
            dfs = []
    # Item 8: Family CLV gating - Pause shipping entire sport+market family when recent CLV < 0
    _clv_fg_cfg = cfg.get("clv_family_gate", {})
    if _clv_fg_cfg.get("enabled", True):
        _fg_min_n = int(_clv_fg_cfg.get("min_n", 15))
        _fg_min_clv = float(_clv_fg_cfg.get("min_clv", 0.0))
        _fg_limit = int(_clv_fg_cfg.get("lookback", 100))
        _fg_paused = set()
        try:
            from statscout.engine.clv import rolling_clv
            _rc = rolling_clv(db, limit=_fg_limit) or {}
            _by_mkt = _rc.get("by_market") or {}  # {market: {n, avg_delta, vol, deltas}}
            for _mkt, _fam_stats in _by_mkt.items():
                if _fam_stats.get("n", 0) < _fg_min_n:
                    continue
                # avg_delta per market: spreads/totals in points, h2h in cents —
                # min_clv=0 means pause when family isn't beating break-even
                if _fam_stats.get("avg_delta", 0.0) <= _fg_min_clv:
                    _fg_paused.add(_mkt)  # pause by market name (shared across sports)
        except Exception:
            pass
        if _fg_paused:
            print(f"[CLV-FAMILY-PAUSE] Families paused: {_fg_paused}", flush=True)
            failures.append(f"CLV-family-paused markets: {', '.join(sorted(str(f) for f in _fg_paused))}")
        # Don't pause fallback picks for family CLV — they can't build history
        # without shipping. Only pause paid-path markets.
        _fb_pairs = set()
        for c in eligible:
            if c.get('fallback_source'):
                _fb_pairs.add((c.get('sport', ''), c.get('market', 'h2h')))
        _fg_paused_for_filter = _fg_paused - _fb_pairs
        eligible = [c for c in eligible if (c.get("sport", ""), c.get("market", "h2h")) not in _fg_paused_for_filter]
        formatted_picks = [c for c in formatted_picks if (c.get("sport", ""), c.get("market", "h2h")) not in _fg_paused_for_filter]
        # Don't pause fallback props for family CLV — they can't build history
        # without shipping. Only pause paid-path picks.
        if any(m == "props" for s, m in _fg_paused):
            dfs = []
    if halted:
        # stop-loss halt: picks are computed/sized but never shipped (comment at circuit breaker)
        failures.append("stop-loss halted — pick/prop/parlay digests suppressed")
        _ok_digest = _ok_dfs = True
    else:
        # --- Late injury re-check: re-fetch injuries right before pushing the digest ---
        # Sharp books react to injury news in ~21s; soft books lag ~3 minutes (betting-forum data).
        # Re-fetching here catches late scratches that occurred after the initial score pass.
        _ir_cfg = cfg.get("injury_recheck", {})
        if _ir_cfg.get("enabled", True):
            _inj_recheck_n = 0
            _inj_dropped = 0
            try:
                for _sport_key in todays:
                    _inj = espn.injuries(_sport_key) or []
                    if not _inj:
                        continue
                    _inj_recheck_n += len(_inj)
                    _scratch_names = set()
                    for _i in _inj:
                        try:
                            _ath = _i.get("athlete", {}) or {}
                        except AttributeError:
                            continue
                        _st = str(_i.get("status", "")).lower()
                        _nm = _ath.get("displayName") or _i.get("athlete") or ""
                        if any(w in _st for w in ("out", "ir", "injured reserve", "suspension")) and _nm:
                            _scratch_names.add(_nm.lower())
                    if _scratch_names:
                        before_n = len(formatted_picks)
                        formatted_picks = [
                            c for c in formatted_picks
                            if str(c.get("prop_player", c.get("side_team", ""))).lower() not in _scratch_names
                        ]
                        _inj_dropped += before_n - len(formatted_picks)
            except Exception as _e:
                import sys as _sys; print(f"WARN swallowed injury-recheck: {type(_e).__name__}: {_e}", file=_sys.stderr)
            if _inj_recheck_n or _inj_dropped:
                print(f"[INJURY-RECHECK] fetched {_inj_recheck_n} injuries, dropped {_inj_dropped} scratched-player picks", flush=True)
        # Item 5: Live odds re-check before shipping — re-fetch current prices for
        # shipped picks and drop any whose line moved against us (>5 cents).
        # Odds fetched at run start may be stale by the time we ship.
        _lo_cfg = cfg.get("live_odds", {})
        if _lo_cfg.get("enabled", True) and formatted_picks:
            _lo_recheck_n = 0
            _lo_dropped = 0
            _lo_spent = 0
            _lo_budget = int(_lo_cfg.get("max_credits_per_run", 25))
            try:
                from statscout.fetch import odds as _odds_api
                _lo_sports = set()
                for _c in formatted_picks:
                    _s = _c.get("sport")
                    if _s:
                        _lo_sports.add(_s)
                for _sport in _lo_sports:
                    if _lo_spent >= _lo_budget:
                        break
                    _live = _odds_api.live_odds(db, _sport, bookmakers=cfg.get("bookmakers"), markets=("h2h", "spreads", "totals"), budget=_lo_budget - _lo_spent, credits=3)
                    if not _live:
                        continue
                    _lo_spent += 3
                    _lo_recheck_n += 1
                    # Build lookup: (event_id, outcome_name) -> current price
                    _live_map = {}
                    for _ev in _live:
                        _eid = _ev.get("id")
                        for _bm in _ev.get("bookmakers", []) or []:
                            for _mk in _ev.get("markets", []) or []:
                                for _out in _mk.get("outcomes", []) or []:
                                    _live_map[(_eid, _out.get("name", ""))] = _out.get("price")
                    # Drop picks whose price moved against us by >5 cents
                    # Skip fallback picks: delayed free odds (TheRundown 10min) will always
                    # look like they moved against us against fresh live prices.
                    _before = len(formatted_picks)
                    _new_picks = []
                    for _c in formatted_picks:
                        if _c.get("sport") != _sport:
                            _new_picks.append(_c)
                            continue
                        _is_fb = bool(_c.get("fallback_source") or _c.get("stale_odds") or _c.get("fallback_degraded"))
                        if _is_fb:
                            _new_picks.append(_c)
                            continue
                        _cur_price = _live_map.get((_c.get("event_id"), _c.get("side", _c.get("outcome", ""))))
                        if _cur_price is not None:
                            _old_price = _c.get("best_price") or _c.get("price", 0)
                            # American odds: moved against us = price worsened for our side
                            # For negative odds: more negative = worse (e.g. -110 -> -120)
                            # For positive odds: less positive = worse (e.g. +110 -> +105)
                            _moved_against = False
                            if _old_price > 0 and _cur_price < _old_price - 5:
                                _moved_against = True
                            elif _old_price < 0 and _cur_price < _old_price - 5:
                                _moved_against = True
                            if _moved_against:
                                _lo_dropped += 1
                                continue
                        _new_picks.append(_c)
                    formatted_picks = _new_picks
                    if _before - len(formatted_picks) > 0:
                        print(f"[LIVE-ODDS-RECHECK] {_sport}: dropped {_before - len(formatted_picks)} picks due to line movement", flush=True)
            except Exception as _e:
                import sys as _sys
                print(f"WARN swallowed live-odds recheck: {type(_e).__name__}: {_e}", file=_sys.stderr)
            if _lo_recheck_n or _lo_dropped:
                print(f"[LIVE-ODDS-RECHECK] fetched {_lo_recheck_n} sport feeds, dropped {_lo_dropped} picks due to line movement", flush=True)
        _ok_digest = telegram.digest(formatted_picks, fallback=_fb_label, fb_reason=_fb_reason)
    print(f"[Telegram] picks digest: {'OK' if _ok_digest else 'FAILED'} ({len(formatted_picks)} picks)", flush=True)
    if not _ok_digest and _funded:
        failures.append("Telegram digest push failed")
    try:
        now_ts = time.time()
        for _c in formatted_picks:
            dbmod.log_pick(db, {
                "ts": _c.get("ts", now_ts),
                "event_id": _c.get("event_id"),
                "event_label": _c.get("event_label", _c.get("_teams", "")),
                "side_role": _c.get("side", ""),
                "market": _c.get("market", "h2h"),
                "outcome": _c.get("side", ""),
                "book": _c.get("book", ""),
                "entry_price": _c.get("best_price") or _c.get("price", 0),
                "entry_point": _c.get("point"),
                "commence_time": _c.get("commence_time", ""),
                "live": int(_c.get("live", 0)),
                "model_prob": _c.get("model_prob"),
                "win_prob": _c.get("model_prob"),
                "implied_prob": _c.get("implied") or _c.get("implied_prob", 0),
                "fallback_no_edge": int(_c.get("fallback_no_edge", 0)),
                "edge": _c.get("edge", 0),
                "ev_per_unit": _c.get("ev", 0),
                "venues": "{}",
                "confidence": _c.get("confidence", ""),
                "kelly_frac": _c.get("kelly_frac", 0),
                "stake": _c.get("stake", 0),
                "units": _c.get("units", 0),
                "pinnacle_close_price": None,
                "pinnacle_close_ts": None,
                "clv_delta": None,
                "result": None,
                "clv_excluded": 0,
                "model_version": _c.get("model_name", "1.0"),
                "sport": _c.get("sport", ""),
                "category_scores": str(_c.get("category_scores", "{}")),
                "paper": 0,
                "result_graded_ts": None,
                "model_price": _c.get("model_price"),
            })
    except Exception as _e:
        import sys as _sys
        print(f"WARN swallowed paper-pick log: {_e}", file=_sys.stderr)
    _ok_dfs = telegram.dfs_digest(dfs, event_notes, rank_by=cfg.get("rank_by", "win_prob"), fallback=_fb_label, fb_reason=_fb_reason) if not halted else True
    print(f"[Telegram] props digest: {'OK' if _ok_dfs else 'FAILED'} ({len(dfs)} props)", flush=True)
    if not _ok_dfs and _funded:
        failures.append("Telegram props digest push failed")
    try:
        now_ts = time.time()
        for _p in dfs:
            dbmod.log_prop_pick(db, {
                "ts": _p.get("ts", now_ts),
                "live": int(_p.get("live", 0)),
                "event_id": _p.get("event_id"),
                "sport": _p.get("sport", ""),
                "side": _p.get("side", ""),
                "market": _p.get("market", "player_unknown"),
                "price": _p.get("best_price") or _p.get("price", 0),
                "point": _p.get("point"),
                "model_prob": _p.get("model_prob"),
                "implied_prob": _p.get("implied") or _p.get("implied_prob", 0),
                "edge": _p.get("edge", 0),
                "confidence": _p.get("confidence", ""),
                "category_scores": str(_p.get("category_scores", "{}")),
                "stake": _p.get("stake", 0),
                "min_at_pick": _p.get("min_at_pick"),
                "player": _p.get("prop_player") or _p.get("player", ""),
                "espn_event_id": _p.get("espn_event_id") or _p.get("event_id", ""),
                "paper": 0,
            })
    except Exception as _e:
        import sys as _sys
        print(f"WARN swallowed prop paper-pick log: {_e}", file=_sys.stderr)
    if (parlays or sgps or _teaser) and not halted:
        _ok_parlay = telegram.parlay_digest(list(parlays) + list(sgps), teaser=_teaser, fallback=_fb_label, fb_reason=_fb_reason)
        print(f"[Telegram] parlay/sgp digest: {'OK' if _ok_parlay else 'FAILED'} ({len(parlays) + len(sgps)} parlay/sgp)", flush=True)
        if not _ok_parlay and _funded:
            failures.append("Telegram parlays digest push failed (see telegram: log line above for HTTP status/body)")
    try:
        now_ts = time.time()
        for _par in list(parlays) + list(sgps):
            _legs = _par.get("legs", [])
            _leg_ids = [str(_l.get("event_id", "")) for _l in _legs]
            # Skip parlays with missing leg event_ids — they can never be graded
            # (grading splits event_id on : then + and matches each leg).
            if any(not eid for eid in _leg_ids):
                print(f"[WARN] skipping parlay log: {len(_legs)} legs with missing event_id", flush=True)
                continue
            dbmod.log_pick(db, {
                "ts": now_ts,
                "event_id": _par.get("event_id") or "parlay:" + "+".join(_leg_ids),
                "event_label": _par.get("event_label", "parlay/sgp"),
                "side_role": "parlay",
                "market": "parlay",
                "outcome": "parlay",
                "book": "",
                "entry_price": _par.get("odds_decimal") or _par.get("payout") or 2.0,
                "entry_point": None,
                "commence_time": "",
                "live": int(_par.get("live", 0)),
                "model_prob": _par.get("joint_prob") or 0.5,
                "win_prob": _par.get("joint_prob") or 0.5,
                "implied_prob": 1.0 / max(_par.get("odds_decimal") or _par.get("payout") or 2.0, 1.0),
                "fallback_no_edge": 0,
                "edge": (_par.get("joint_prob") or 0.5) - (1.0 / max(_par.get("odds_decimal") or _par.get("payout") or 2.0, 1.0)),
                "ev_per_unit": (_par.get("joint_prob") or 0.5) * max(_par.get("odds_decimal") or _par.get("payout") or 2.0, 1.0) - 1.0,
                "venues": "{}",
                "confidence": "",
                "kelly_frac": 0,
                "stake": 0,
                "units": 0,
                "pinnacle_close_price": None,
                "pinnacle_close_ts": None,
                "clv_delta": None,
                "result": None,
                "clv_excluded": 0,
                "model_version": "1.0",
                "sport": ",".join(_par.get("sports", []) or ["mixed"]),
                "category_scores": str(_par.get("category_scores", "{}")),
                "paper": 0,
                "result_graded_ts": None,
                "model_price": _par.get("odds_decimal") or _par.get("payout") or 2.0,
            })
    except Exception as _e:
        import sys as _sys
        print(f"WARN swallowed parlay paper-pick log: {_e}", file=_sys.stderr)
    if not formatted_picks and not dfs and not quota_out and _funded:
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
    if formatted_picks == [] and dfs == [] and _funded and quota_out is False and cands:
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
        # Item 7: CLV tracking by prop market type
        prop_clv = clv_mod.rolling_clv(db, ledger="prop_picks")
        if prop_clv.get("n", 0) > 0:
            by_mkt = prop_clv.get("by_market") or {}
            pm_lines = []
            for m, st in sorted(by_mkt.items()):
                pm_lines.append(f"CLV {m}: {st['avg_delta']:+.2f}pt (n={st['n']})")
            if pm_lines:
                lines.append("prop CLV: " + "; ".join(pm_lines))
        if sgps:
            lines.append(f"SGPs built: {len(sgps)} (this run)")
        if parlays:
            lines.append(f"parlays: {len(parlays)} (this run)")
        if teasers:
            lines.append(f"teasers: {len(teasers)} (this run)")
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
            # WR floor check (live paper=0 rows only)
            try:
                _wr_floor = calibrate.check_wr_floor(db, cfg)
                if _wr_floor.get("enabled"):
                    _wr_lines = []
                    for _fam_name, _fam_res in _wr_floor.items():
                        if _fam_name == "enabled":
                            continue
                        _status = _fam_res.get("status", "unknown")
                        _wr = _fam_res.get("wr")
                        _n = _fam_res.get("n", 0)
                        _floor = _fam_res.get("floor")
                        _wr_str = f"{_wr:.1%}" if _wr is not None else "n/a"
                        _floor_str = f"{_floor:.1%}" if _floor is not None else "n/a"
                        _wr_lines.append(f"{_fam_name}: {_status} (WR={_wr_str}, n={_n}, floor={_floor_str})")
                    if _wr_lines:
                        lines.append("WR floor: " + " | ".join(_wr_lines))
            except Exception as _e:
                import sys as _sys
                print(f"WARN swallowed wr_floor check: {_e}", file=_sys.stderr)
        except Exception as e:
            import sys as _sys, traceback as _tb; print(f"WARN swallowed at main.py:2543: {type(e).__name__}", file=_sys.stderr)
            print(_tb.format_exc(), file=_sys.stderr)
        if not telegram.push("StatScout results", "\n".join(lines), priority=3):
            failures.append("Telegram results push failed (see telegram: log line above for HTTP status/body)")
    # deliver any failures that accumulated during digest delivery before the self-test
    # deliver any failures that accumulated during digest delivery before the self-test (funded runs only)
    if failures and notify and _funded:
        ok = telegram.push("StatScout push failures", "\n".join(failures), priority=4, tags="warning")
        if not ok:
            print("Telegram failures push failed", flush=True)
    if notify and _funded:
        ok = telegram.push("StatScout self-test", f"wired OK: {len(cands)} candidates, {len(formatted_picks)} picks, {len(dfs)} props, credits used today: {dbmod.daily_credits(db):.0f}, failures: {len(failures)}", priority=5, tags="white_check_mark")
        if not ok:
            print("Telegram self-test push failed", flush=True)
    print(f"STATSCOUT RESULT picks={len(formatted_picks)} props={len(dfs)} parlay/sgp={len(parlays) + len(sgps)} cands={len(cands)} credits_today={dbmod.daily_credits(db):.0f} credits_monthly={dbmod.monthly_credits(db):.0f}/{odds_api.MONTHLY_CAP()} failures={len(failures)} wl_credits={wl_credits}/{wl_cap} prop_cands={prop_cands_before_filter}->{len(prop_cands)} halted={halted} grading_err={grading.get('errors',0)} grading_graded={grading.get('graded',0)} player_stats={ {s: len(v) for s, v in _stats_by_sport.items()} } live_events={ {s: len(v) for s, v in _live_espn_by_sport.items()} }")
    for f in failures[:15]:
        print("  failure:", f)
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

    # zero-slot day alert: count consecutive funded slots that shipped nothing; ping once per UTC day at 3
    _day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    _zk = f"zero_slots:{_day}"
    if notify and _funded and not formatted_picks and not dfs and not halted:
        _n = int(float(dbmod.meta_get(db, _zk) or 0)) + 1
        dbmod.meta_set(db, _zk, str(_n))
        if _n == 3:
            telegram.push("StatScout: 3 slots shipped nothing today", f"All 3 slots on {_day} UTC were funded but produced 0 picks/props — check quota, slate emptiness, or filter floors.", priority=5, tags="warning")
    elif notify and (formatted_picks or dfs):
        dbmod.meta_set(db, _zk, "0")

    # Persist failures so they survive a crashed process or a down Telegram
    # endpoint — the end-of-run Telegram push is the only delivery path today.
    try:
        dbmod.meta_set(db, "last_run_failures", "\n".join(failures) if failures else "")
    except Exception:
        pass
    return len(failures)

# ESPN display names vs odds provider names — team alias map for live detection
_TEAM_ALIASES = {
    "usc": ["usc trojans", "southern california trojans"],
    "ole miss": ["mississippi rebels", "ole miss"],
    "alabama": ["alabama crimson tide"],
    "georgia": ["georgia bulldogs"],
    "ohio state": ["ohio state buckeyes"],
    "michigan": ["michigan wolverines"],
    "texas": ["texas longhorns"],
    "oklahoma": ["oklahoma sooners"],
    "florida": ["florida gators"],
    "lsu": ["lsu tigers"],
    "tennessee": ["tennessee volunteers"],
    "oregon": ["oregon ducks"],
    "washington": ["washington huskies"],
    "penn state": ["penn state nittany lions"],
    "notre dame": ["notre dame fighting irish"],
    "texas a&m": ["texas a&m aggies"],
    "nc state": ["nc state wolfpack"],
    "clemson": ["clemson tigers"],
    "florida state": ["florida state seminoles"],
    "miami": ["miami hurricanes"],
    "michigan state": ["michigan state spartans"],
    "penn state": ["penn state nittany lions"],
    "iowa": ["iowa hawkeyes"],
    "wisconsin": ["wisconsin badgers"],
    "illinois": ["illinois fighting illini"],
    "indiana": ["indiana hoosiers"],
    "maryland": ["maryland terrapins"],
    "minnesota": ["minnesota golden gophers"],
    "nebraska": ["nebraska cornhuskers"],
    "northwestern": ["northwestern wildcats"],
    "purdue": ["purdue boilermakers"],
    "rutgers": ["rutgers scarlet knights"],
    "illinois": ["illinois fighting illini"],
    "iowa state": ["iowa state cyclones"],
    "kansas": ["kansas jayhawks"],
    "kansas state": ["kansas state wildcats"],
    "missouri": ["missouri tigers"],
    "south carolina": ["south carolina gamecocks"],
    "vanderbilt": ["vanderbilt commodores"],
    "kentucky": ["kentucky wildcats"],
    "georgia tech": ["georgia tech yellow jackets"],
    "nc state": ["nc state wolfpack"],
    "pittsburgh": ["pittsburgh panthers"],
    "syracuse": ["syracuse orange"],
    "boston college": ["boston college eagles"],
    "wake forest": ["wake forest demon deacons"],
    "louisville": ["louisville cardinals"],
    "miami": ["miami hurricanes"],
    "nc state": ["nc state wolfpack"],
    "notre dame": ["notre dame fighting irish"],
    "stanford": ["stanford cardinal"],
    "california": ["california golden bears"],
    "uscla": ["ucla bruins"],
    "oregon state": ["oregon state beavers"],
    "washington state": ["washington state cougars"],
    "colorado": ["colorado buffaloes"],
    "arizona": ["arizona wildcats"],
    "arizona state": ["arizona state sun devils"],
    "utah": ["utah utes"],
    "colorado state": ["colorado state rams"],
    "boise state": ["boise state broncos"],
    "fresno state": ["fresno state bulldogs"],
    "san diego state": ["san diego state aztecs"],
    "san jose state": ["san jose state spartans"],
    "unlv": ["unlv rebels"],
    "hawaii": ["hawaii rainbow warriors"],
    "new mexico": ["new mexico lobos"],
    "north texas": ["north texas mean green"],
    "rice": ["rice owls"],
    "southern miss": ["southern miss golden eagles"],
    "tulsa": ["tulsa golden hurricane"],
    "ucf": ["ucf knights"],
    "ecu": ["ecu pirates"],
    "temple": ["temple owls"],
    "south florida": ["south florida bulls"],
    "memphis": ["memphis tigers"],
    "tulane": ["tulane green wave"],
    "smu": ["smu mustangs"],
    "navy": ["navy midshipmen"],
    "army": ["army black knights"],
    "air force": ["air force falcons"],
    "colorado state": ["colorado state rams"],
    "wyoming": ["wyoming cowboys"],
    "new mexico state": ["new mexico state aggies"],
    "utah state": ["utah state aggies"],
    "nevada": ["nevada wolf pack"],
    "san jose state": ["san jose state spartans"],
    "hawaii": ["hawaii rainbow warriors"],
}

def _norm_team_name(name):
    """Normalize team name for matching: lowercase, strip common words."""
    if not name:
        return ""
    name = name.lower().strip()
    # Check alias map first
    for alias, full_names in _TEAM_ALIASES.items():
        if name == alias or name in full_names:
            return alias  # Return canonical alias
    return name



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
        _n_failures = run(cfg, agent_pipeline=args.agent_pipeline, hybrid_enabled=args.hybrid)
        
        # Run auto-promote/demote after pipeline completes
        try:
            from statscout.research.agent import ResearchAgent
            agent = ResearchAgent(cfg)
            agent.run_scheduled_research()
        except Exception as e:
            import sys
            print(f"[AUTO-PROMOTE] Error: {e}", file=sys.stderr)
        
        # Exit non-zero on a funded run that accumulated failures — scheduler/CI
        # can gate on this instead of only seeing exit code 0 while degraded.
        if _n_failures and os.getenv("STATSCOUT_FAIL_ON_FAILURES") != "0":
            raise SystemExit(1)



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
