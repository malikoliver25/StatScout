"""Self-check for daily/monthly quota guards. Run: python tests/test_budget.py"""
import sys, os, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statscout import db as dbmod
from statscout.fetch import odds as odds_api


def test_monthly_vs_daily_credits():
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        dbmod.log_credit(db, "nfl", "h2h", 3)                                  # today
        dbmod.log_credit(db, "nfl", "h2h", 3, ts=time.time() - 45 * 86400)    # last month
        assert dbmod.daily_credits(db) == 3
        assert dbmod.monthly_credits(db) == 3                                  # only this month counts


def test_monthly_cap_raises_before_api_call():
    """Server-side monthly pool spent to the cap (x-requests-used = pool); further calls must
    skip without touching the API. MONTHLY_CAP is now server-used, so set _USED_POOL directly."""
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        called = []
        orig_retry = odds_api._get_retry
        orig_used = odds_api._USED_POOL[0]
        odds_api._get_retry = lambda *a, **k: called.append(True) or (_ for _ in ()).throw(AssertionError("API called over monthly cap"))
        odds_api._USED_POOL[0] = 500 * len(odds_api._KEYS)  # server says the whole pool is used
        try:
            try:
                odds_api.events(db, "americanfootball_nfl", ["fanduel"], budget=18)
                raise AssertionError("expected BudgetExceeded over monthly cap")
            except odds_api.BudgetExceeded:
                pass
            # over monthly cap: same skip even with default markets (1cr) — the monthly branch must fire first
            try:
                odds_api.events(db, "americanfootball_nfl", ["fanduel"], markets=("h2h",), budget=18)
                raise AssertionError("expected BudgetExceeded over monthly cap (1cr call)")
            except odds_api.BudgetExceeded:
                pass
        finally:
            odds_api._get_retry = orig_retry
            odds_api._USED_POOL[0] = orig_used
        assert not called


def test_monthly_cap_never_negative():
    """MONTHLY_CAP floors at 0 and the monthly branch stays out of the way pre-probe (used unknown)."""
    orig_used = odds_api._USED_POOL[0]
    try:
        odds_api._USED_POOL[0] = -500  # server quirk: used exceeds pool
        assert odds_api.MONTHLY_CAP() == 0
        odds_api._USED_POOL[0] = None   # pre-probe
        assert odds_api.MONTHLY_CAP() == 0
    finally:
        odds_api._USED_POOL[0] = orig_used


def test_event_odds_and_pinnacle_return_none_over_cap():
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        called = []
        orig_retry = odds_api._get_retry
        orig_used = odds_api._USED_POOL[0]
        odds_api._get_retry = lambda *a, **k: called.append(True) or (_ for _ in ()).throw(AssertionError("API called over monthly cap"))
        odds_api._USED_POOL[0] = 500 * len(odds_api._KEYS)  # server pool exhausted
        try:
            assert odds_api.event_odds(db, "americanfootball_nfl", "e1", ["fanduel"], ["player_points"], credits=1) is None
            assert odds_api.pinnacle_close(db, "americanfootball_nfl", credits=3) is None
        finally:
            odds_api._get_retry = orig_retry
            odds_api._USED_POOL[0] = orig_used
        assert not called


def test_under_cap_allows_call_structurally():
    """Guard passes when monthly pool has room (no network invoked here)."""
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        dbmod.log_credit(db, "nfl", "h2h", 1)
        dbmod.commit(db)
        assert odds_api._over_budget(db, 1, 18) is False


def test_events_encodes_bookmakers_as_csv():
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        captured = {}
        orig_get = odds_api._get
        orig_used = odds_api._USED_POOL[0]
        odds_api._USED_POOL[0] = 0
        def fake_get(path, params, timeout=30):
            captured.update(params)
            return "[]", "100"
        odds_api._get = fake_get
        try:
            assert odds_api.events(db, "americanfootball_nfl", ["fanduel", "draftkings"], budget=18) == []
        finally:
            odds_api._get = orig_get
            odds_api._USED_POOL[0] = orig_used
        assert captured["bookmakers"] == "fanduel,draftkings"


def test_feature_fetch_does_not_await_sync_odds_events():
    import asyncio
    from statscout.agents import feature_fetch
    orig_events = feature_fetch.odds_api.events
    feature_fetch.odds_api.events = lambda *a, **k: [{"id": "e1"}]
    try:
        results = asyncio.run(
            feature_fetch.FeatureFetcher(None).fetch_pre_game_odds(["americanfootball_nfl"], budget=18)
        )
    finally:
        feature_fetch.odds_api.events = orig_events
    assert len(results) == 1
    assert results[0].success is True
    assert results[0].data == [{"id": "e1"}]


if __name__ == "__main__":
    test_monthly_vs_daily_credits()
    test_monthly_cap_raises_before_api_call()
    test_monthly_cap_never_negative()
    test_event_odds_and_pinnacle_return_none_over_cap()
    test_under_cap_allows_call_structurally()
    test_events_encodes_bookmakers_as_csv()
    test_feature_fetch_does_not_await_sync_odds_events()
    print("budget: all self-checks passed")
