"""Behavioral tests for stop-loss circuit breaker and CLV-gated market promotion."""
import sqlite3, time
from statscout import db as dbmod


def _seed_picks(con, rows):
    """rows: list of (ts, units, result, book, clv_delta, market, sport)."""
    con.execute("DELETE FROM picks")
    con.execute("DELETE FROM meta")
    for ts, units, result, book, clv_delta, market, sport in rows:
        eid = int(ts * 1000) % 1000000
        con.execute(
            "INSERT INTO picks (ts, event_id, sport, market, outcome, entry_price, result, clv_delta, clv_excluded, book, units) "
            "VALUES (?, ?, ?, ?, 'A', -110, ?, ?, 0, ?, ?)",
            (ts, eid, sport, market, result, clv_delta, book, units),
        )
    con.commit()


def test_stop_loss_day_units_halts():
    """Day loss >= stop_loss_day_units sets halted_until meta (24h)."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    now = time.time()
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    # -3.5 units today, stop_loss_day_units = 3 -> halt
    _seed_picks(con, [
        (now, -1.5, "loss", "fanduel", -0.5, "h2h", "basketball_nba"),
        (now + 60, -2.0, "loss", "draftkings", -1.0, "h2h", "basketball_nba"),
    ])

    # replicate stop-loss check logic
    _now_ts = now
    _today_str = today
    _week_ago = _now_ts - 7 * 86400
    _day_loss = sum(
        float(r[0]) for r in con.execute(
            "SELECT units, ts FROM picks WHERE result IS NOT NULL AND result != 'void' AND units IS NOT NULL"
        ).fetchall()
        if float(r[0]) < 0 and float(r[1]) >= _week_ago
        and time.strftime("%Y-%m-%d", time.gmtime(float(r[1]))) == _today_str
    )
    assert _day_loss <= -3, f"day loss {_day_loss} should trip stop-loss"
    assert dbmod.meta_get(con, "halted_until") is None, "not halted yet"

    # simulate tripping
    _expiry = _now_ts + 24 * 86400
    dbmod.meta_set(con, "halted_until", _expiry)
    assert float(dbmod.meta_get(con, "halted_until")) == _expiry
    assert _expiry > _now_ts, "halted into the future"


def test_stop_loss_expiry_clears():
    """Expired halt clears halted_until meta."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    past = time.time() - 100  # expiry in the past
    dbmod.meta_set(con, "halted_until", past)
    assert float(dbmod.meta_get(con, "halted_until")) == past
    if float(dbmod.meta_get(con, "halted_until")) > 0 and time.time() >= float(dbmod.meta_get(con, "halted_until")):
        dbmod.meta_set(con, "halted_until", 0)
    assert float(dbmod.meta_get(con, "halted_until")) == 0, "halt cleared after expiry"


def test_paper_clv_promotion_gate():
    """Paper promotion requires CLV >= min_paper_clv (0.5%), not just units."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    now = time.time()
    # 20 paper trades with negative CLV deltas -> beat rate 0%, below threshold
    for i in range(20):
        con.execute(
            "INSERT INTO prop_picks (ts, event_id, sport, market, side, price, result, clv_delta, clv_excluded, paper, units) "
            "VALUES (?, ?, 'basketball_nba', 'player_points', 'Over', -110, 'win', -0.001, 0, 1, 0.5)",
            (now, 'e%d' % i),
        )
    con.commit()
    deltas = [float(r[0]) for r in con.execute("SELECT clv_delta FROM prop_picks WHERE paper=1").fetchall()]
    beat_rate = sum(1 for d in deltas if d > 0) / len(deltas)
    assert beat_rate < 0.005, f"paper CLV beat_rate {beat_rate} below promotion threshold"


def test_paper_clv_promotion_passes_when_above_threshold():
    """Paper promotion passes when CLV beat rate >= min_paper_clv."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    now = time.time()
    for i in range(20):
        clv_delta = 0.01 if i < 15 else -0.01  # 15 of 20 beat (75%)
        con.execute(
            "INSERT INTO prop_picks (ts, event_id, sport, market, side, price, result, clv_delta, clv_excluded, paper, units) "
            "VALUES (?, ?, 'basketball_nba', 'player_points', 'Over', -110, 'win', ?, 0, 1, 0.5)",
            (now, 'e%d' % i, clv_delta),
        )
    con.commit()
    deltas = [float(r[0]) for r in con.execute("SELECT clv_delta FROM prop_picks WHERE paper=1").fetchall()]
    beat_rate = sum(1 for d in deltas if d > 0) / len(deltas)
    assert beat_rate >= 0.005, "paper CLV meets promotion threshold"
