"""Regression (2026-12-07): pregame Odds-API /odds/ events carry no competitions/season/date keys,
so main.py's old reads of ev.get("competitions")/ev.get("season")/ev.get("date") were no-ops and
neutral_site/postseason/holiday were always unset on the paid path. The fix resolves each event to
its FREE ESPN scoreboard event via the _MATCH_ESPN_EV memo (populated inside match_espn_event, no
extra HTTP) and wires venue/neutral_site/postseason/date/espn_home_team from it. The ESPN-predictor
pairing at run() then matches the candidate's team against ESPN's own homeAway designation instead
of the Odds nominal home, so neutral/tournament games can't manufacture a false >10pt disagreement."""
import inspect

from statscout import main


def test_match_espn_event_memo_exists_and_is_populated():
    assert hasattr(main, "_MATCH_ESPN_EV"), "module-level _MATCH_ESPN_EV memo missing"
    assert isinstance(main._MATCH_ESPN_EV, dict)
    src = inspect.getsource(main.match_espn_event)
    assert "_MATCH_ESPN_EV[_k] = ev" in src, "match_espn_event must store the matched ESPN event dict"

def test_match_espn_event_reads_slate_first_no_extra_odds_calls():
    """match_espn_event must resolve home/away from _SLATE_EVENTS (already-fetched /odds/ payload)
    before falling back to a raw /events call — /events counts against x-requests-remaining."""
    src = inspect.getsource(main.match_espn_event)
    assert "_SLATE_EVENTS.get(sport, {}).get(odds_event_id)" in src, "slate-first lookup missing"
    # the raw /events fetch must be inside the fallback branch only
    assert src.index("_SLATE_EVENTS.get(sport") < src.index("/events?"), "slate lookup must precede the raw /events fallback"


def test_run_stashes_slate_events_and_resets_memos():
    src = inspect.getsource(main.run)
    assert "_SLATE_EVENTS[sport] = {e[\"id\"]: e for e in events" in src, "run() must stash slate events"
    assert "_MATCH_ESPN_MEMO.clear(); _MATCH_ESPN_EV.clear(); _SLATE_EVENTS.clear()" in src, "run() must reset all three memos per run"


def test_run_warms_memo_for_all_events():
    src = inspect.getsource(main.run)
    assert "match_espn_event(sport, ev[\"id\"])" in src, "run() must warm _MATCH_ESPN_EV for every event before the flag loop"


def test_flags_wired_from_espn_event_not_odds_keys():
    src = inspect.getsource(main.run)
    # the wired block must read the memo, not ev.get("competitions")/ev.get("season")/ev.get("date")
    assert '_MATCH_ESPN_EV.get((sport, ev.get("id") or ""))' in src
    assert '_comp0 = (_eev.get("competitions") or [{}])[0]' in src
    assert 'g["neutral_site"] = bool(_comp0.get("neutralSite"))' in src
    assert '_seas = _eev.get("season") or {}' in src
    # date falls back to the Odds commence_time (the key the API actually returns)
    assert '_eev.get("date") or ev.get("commence_time")' in src
    # ESPN home/away designation stored for the predictor pairing
    assert 'g["espn_home_team"]' in src and 'g["espn_away_team"]' in src


def test_predictor_pairs_by_espn_team_name():
    src = inspect.getsource(main.run)
    assert '_MATCH_ESPN_EV.get((_sp, c.get("event_id") or ""))' in src
    assert '_comp.get("homeAway") == "home"' in src  # 2026-12-10: loop var renamed x->_comp (was NameError _cc in prod)
    assert '_nrm(_cand_team) == _nrm(_espn_home)' in src


def test_candidate_side_role_not_blanked_on_neutral():
    """side_role is persisted (main.py pick rows) and read by grading/backfill; it must keep its
    real home/away value even on neutral floors — the predictor fix lives in run(), not here."""
    from statscout.engine import score
    src = inspect.getsource(score.score_slate)
    assert '"side_role": side.get("side_role", side["name"])' in src, "score_slate must not blank side_role on neutral_site"
