"""Fallback-path wiring regressions (2026-12-20).

The free-odds fallback (TheRundown slate + GetOdds props) shipped with two
AST-verifiable dead-code bugs that made it produce zero output end-to-end
while the fetchers themselves tested fine:

1. ESPN prefetch results were assigned inside an ``except`` handler after
   ``continue`` — ``_stats_by_sport`` etc. were always ``{}``.
2. ``prop_cands.extend(sc)`` for GetOdds props sat inside an ``except``
   handler that never fired — fallback props were scored then dropped.

These tests pin the structure plus the fetcher/probe behaviors the fixes
depend on. No network: every external call is monkeypatched.
"""
import ast
from pathlib import Path

import pytest

MAIN_PY = Path(__file__).parent.parent / "statscout" / "main.py"


def _main_tree():
    return ast.parse(MAIN_PY.read_text())


def _nodes_in_except_handlers(tree):
    """All nodes that live inside any ExceptHandler body (at any depth)."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            for sub in ast.walk(node):
                found.append(sub)
    return found


def test_prefetch_stats_assignments_not_in_except_handler():
    """Bug 1 regression: _stats_by_sport[...] assignments must run on success."""
    tree = _main_tree()
    in_except = _nodes_in_except_handlers(tree)
    stats_assigns = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Subscript) and ast.unparse(t.value) == "_stats_by_sport"
                for t in n.targets)
    ]
    assert stats_assigns, "prefetch _stats_by_sport assignment block not found"
    for n in stats_assigns:
        assert n not in in_except, f"_stats_by_sport assignment at line {n.lineno} is dead code inside except"


def test_prop_cands_extend_not_in_except_handler():
    """Bug 2 regression: fallback props must be appended unconditionally."""
    tree = _main_tree()
    in_except = _nodes_in_except_handlers(tree)
    extends = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "prop_cands.extend"
    ]
    assert extends, "prop_cands.extend call sites not found"
    for n in extends:
        assert n not in in_except, f"prop_cands.extend at line {n.lineno} only runs on exception"


def test_fallback_props_stamp_uses_defined_w_espn_id():
    """Regression (live run 2026-12-20): the GetOdds stamp referenced
    ``_w_espn_id`` (undefined) instead of ``w_espn_id`` — NameError killed
    the run at the first fallback prop. The watchlist loop defines it as
    ``w_espn_id, _ = match_espn_event(...)``."""
    src = MAIN_PY.read_text()
    assert '"espn_event_id"] = w_espn_id or ""' in src
    assert "_w_espn_id" not in src.replace('c["espn_event_id"] = w_espn_id or ""', "")


def test_fallback_props_skip_paid_event_odds():
    """In fallback mode the watchlist loop must not burn a paid event_odds call
    (which rotates through every exhausted key before raising)."""
    src = MAIN_PY.read_text()
    assert "elif _fallback_odds:" in src
    # The skip assigns data=None before the paid else-branch call.
    skip_idx = src.index("elif _fallback_odds:")
    call_idx = src.index("odds_api.event_odds(db, w[\"sport\"]", skip_idx)
    assert "data = None" in src[skip_idx:call_idx]


# ---------------------------------------------------------------- GetOdds matcher

PROPS = [
    {"player": "Jayson Tatum", "event": "Los Angeles Lakers @ Boston Celtics"},
    {"player": "LeBron James", "event": "Los Angeles Lakers @ Boston Celtics"},
    {"player": "Nikola Jokic", "event": "Denver Nuggets @ Phoenix Suns"},
]


def test_match_props_for_event_by_either_team():
    from statscout.fetch.getodds_props import match_props_for_event
    got = match_props_for_event(PROPS, "Boston Celtics", "Los Angeles Lakers")
    assert {p["player"] for p in got} == {"Jayson Tatum", "LeBron James"}


def test_match_props_for_event_one_team_and_no_teams():
    from statscout.fetch.getodds_props import match_props_for_event
    assert len(match_props_for_event(PROPS, "Denver Nuggets", "")) == 1
    assert match_props_for_event(PROPS, "", "") == []
    assert match_props_for_event(PROPS, "Miami Heat", "Chicago Bulls") == []


# ---------------------------------------------------------------- Therundown single fetch

FAKE_EVENT = {
    "event_id": "ev1",
    "event_date": "2026-12-21T00:00:00Z",
    "score": {"event_status": "STATUS_SCHEDULED"},
    "teams": [
        {"name": "Boston", "mascot": "Celtics", "is_home": True},
        {"name": "Los Angeles", "mascot": "Lakers", "is_away": True},
    ],
    "markets": [{
        "name": "moneyline",
        "participants": [
            {"type": "TYPE_TEAM", "name": "Boston Celtics",
             "lines": [{"value": None, "prices": {"19": {"price": -150}}}]},
            {"type": "TYPE_TEAM", "name": "Los Angeles Lakers",
             "lines": [{"value": None, "prices": {"19": {"price": 130}}}]},
        ],
    }],
}


def test_fetch_events_compatible_fetches_network_once(monkeypatch):
    """fetch_events_compatible must do ONE HTTP fetch (previously: fetch+write,
    then fetch+parse again), write snapshots from that parse, and return
    Odds-API-shaped events."""
    from statscout.fetch import therundown as tr

    calls = {"get": 0, "write": 0}

    def fake_get(url, timeout=20):
        calls["get"] += 1
        return {"events": [FAKE_EVENT]}

    def fake_write(db, sport, events):
        calls["write"] += 1
        assert len(events) == 1
        return 2

    tr._cache.clear()
    monkeypatch.setattr(tr, "_get", fake_get)
    monkeypatch.setattr(tr, "write_to_db", fake_write)

    out = tr.fetch_events_compatible(db=object(), sport="basketball_nba")

    assert calls == {"get": 1, "write": 1}
    assert len(out) == 1 and out[0]["id"] == "ev1"
    assert out[0]["bookmakers"][0]["key"] == "draftkings"


def test_live_fetch_uses_cache(monkeypatch):
    """Live fallback must reuse the cached slate payload instead of forcing a
    fresh GET per sport (the slate fetch already included in-play markets)."""
    from statscout.fetch import therundown as tr

    calls = {"get": 0}

    def fake_get(url, timeout=20):
        calls["get"] += 1
        ev = dict(FAKE_EVENT)
        ev["score"] = {"event_status": "STATUS_IN_PROGRESS"}
        return {"events": [ev]}

    monkeypatch.setattr(tr, "_get", fake_get)
    monkeypatch.setattr(tr, "write_to_db", lambda db, sport, events: len(events))
    tr._cache.clear()

    tr.fetch_sport_events("basketball_nba")  # slate fetch populates cache
    assert calls["get"] == 1
    live = tr.fetch_live_events_compatible(db=object(), sport="basketball_nba",
                                           markets=("spreads",))
    assert calls["get"] == 1, "live fetch bypassed the cache and re-fetched"


# ---------------------------------------------------------------- Quota probe

def test_quota_remaining_parallel_preserves_per_key_order(monkeypatch):
    """Parallel probe: summed remaining/used and index-aligned per-key list."""
    from statscout.fetch import odds as odds_api

    fake = {"k1": ("{}", "100", "400"), "k2": ("{}", "0", "500"),
            "k3": ("{}", "250", "250")}

    def fake_get_retry(url, timeout=30):
        for k, v in fake.items():
            if f"apiKey={k}" in url:
                return v
        raise RuntimeError("boom")

    monkeypatch.setattr(odds_api, "_get_retry", fake_get_retry)
    monkeypatch.delenv("STATSCOUT_DRY_RUN", raising=False)  # conftest sets =1 (synthetic pool)
    old_keys = odds_api._KEYS
    odds_api._KEYS = ["k1", "k2", "k3"]
    try:
        total = odds_api.quota_remaining()
        assert total == 350
        assert odds_api.per_key_remaining() == [100, 0, 250]
        assert odds_api.MONTHLY_CAP() == 1150
    finally:
        odds_api._KEYS = old_keys
        odds_api._REMAINING_POOL[0] = None
        odds_api._USED_POOL[0] = None
        odds_api._PER_KEY_REMAINING[:] = []


def test_quota_remaining_all_probes_fail_returns_none(monkeypatch):
    """All-probes-failed must stay None so the run treats the pool as unknown
    (and the automatic fallback triggers) instead of a hard zero."""
    from statscout.fetch import odds as odds_api

    def boom(url, timeout=30):
        raise RuntimeError("network down")

    monkeypatch.setattr(odds_api, "_get_retry", boom)
    monkeypatch.delenv("STATSCOUT_DRY_RUN", raising=False)  # conftest sets =1 (synthetic pool)
    old_keys = odds_api._KEYS
    odds_api._KEYS = ["k1"]
    try:
        assert odds_api.quota_remaining() is None
        assert odds_api.per_key_remaining() == [None]
    finally:
        odds_api._KEYS = old_keys
        odds_api._REMAINING_POOL[0] = None
        odds_api._USED_POOL[0] = None
        odds_api._PER_KEY_REMAINING[:] = []
