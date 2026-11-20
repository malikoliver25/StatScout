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
    """Spend the monthly pool to the cap; further calls must skip without touching the API."""
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        called = []
        orig_retry = odds_api._get_retry
        odds_api._get_retry = lambda *a, **k: called.append(True) or (_ for _ in ()).throw(AssertionError("API called over monthly cap"))
        try:
            dbmod.log_credit(db, "nfl", "h2h", odds_api.MONTHLY_CAP(), ts=time.time() - 10 * 86400)  # this month
            dbmod.commit(db)
            try:
                odds_api.events(db, "americanfootball_nfl", ["fanduel"], budget=18, cache_ok=False)
                raise AssertionError("expected BudgetExceeded over monthly cap")
            except odds_api.BudgetExceeded:
                pass
            # cache_ok path: still skips the API and returns whatever cached snapshots exist
            dbmod.log_snapshot(db, "e1", "americanfootball_nfl", "fanduel", "h2h", "Lakers", -150, None, "2026-11-16T00:00:00Z")
            dbmod.commit(db)
            events = odds_api.events(db, "americanfootball_nfl", ["fanduel"], budget=18)
            assert events[0]["id"] == "e1" and events[0]["cached"] is True
        finally:
            odds_api._get_retry = orig_retry
        assert not called


def test_event_odds_and_pinnacle_return_none_over_cap():
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        called = []
        orig_retry = odds_api._get_retry
        odds_api._get_retry = lambda *a, **k: called.append(True) or (_ for _ in ()).throw(AssertionError("API called over monthly cap"))
        try:
            dbmod.log_credit(db, "nfl", "h2h", odds_api.MONTHLY_CAP())
            dbmod.commit(db)
            assert odds_api.event_odds(db, "americanfootball_nfl", "e1", ["fanduel"], ["player_points"], credits=1) is None
            assert odds_api.pinnacle_close(db, "americanfootball_nfl", credits=3) is None
        finally:
            odds_api._get_retry = orig_retry
        assert not called


def test_under_cap_allows_call_structurally():
    """Guard passes when monthly pool has room (no network invoked here)."""
    with tempfile.TemporaryDirectory() as d:
        db = dbmod.connect(os.path.join(d, "t.db"))
        dbmod.log_credit(db, "nfl", "h2h", 1)
        dbmod.commit(db)
        assert odds_api._over_budget(db, 1, 18) is False


if __name__ == "__main__":
    test_monthly_vs_daily_credits()
    test_monthly_cap_raises_before_api_call()
    test_event_odds_and_pinnacle_return_none_over_cap()
    test_under_cap_allows_call_structurally()
    print("budget: all self-checks passed")
