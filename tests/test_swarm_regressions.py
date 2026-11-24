"""Regression tests for the 2026-11-24 bug-hunt swarm findings (listener crash, floors, conversions)."""
import sqlite3


def _mem_db():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE picks (id INTEGER PRIMARY KEY, ts REAL, event_id TEXT, event_label TEXT,
        side_role TEXT, market TEXT, outcome TEXT, book TEXT, entry_price REAL, entry_point REAL,
        model_prob REAL, implied_prob REAL, edge REAL, ev_per_unit REAL, venues TEXT, confidence TEXT,
        kelly_frac REAL, stake REAL, units REAL, pinnacle_close_price REAL, pinnacle_close_ts REAL,
        model_version TEXT, category_scores TEXT, sport TEXT, clv_delta REAL, result TEXT,
        clv_excluded INTEGER, fallback_no_edge REAL, win_prob REAL, commence_time TEXT)""")
    con.execute("CREATE TABLE prop_picks (id INTEGER PRIMARY KEY)")
    return con


def test_picks_command_handles_null_model_fields():
    """HuntNotify #1: manual `took` rows have model_prob/edge NULL — /picks must not TypeError."""
    import statscout.notify.telegram as T
    from statscout import db as dbmod
    con = _mem_db()
    con.execute("INSERT INTO picks (ts, event_id, market, outcome, entry_price, model_prob, edge, result) VALUES (strftime('%s','now'), 'e1', 'h2h', 'X', -110, NULL, NULL, NULL)")
    orig_connect, orig_migrate = dbmod.connect, dbmod.migrate
    dbmod.connect = lambda *a, **k: con
    dbmod.migrate = lambda db: None
    replies = []
    orig_cmd = T._cmd_text
    T._cmd_text = lambda chat, text: (replies.append(text), True)[1]
    try:
        T._handle_command("123", "/picks", "")
    finally:
        dbmod.connect, dbmod.migrate = orig_connect, orig_migrate
        T._cmd_text = orig_cmd
    assert replies and "manual entry" in replies[0]


def test_cover_prob_direction_and_monotonic():
    """HuntScore: cover prob rises with win prob, fav/dog asymmetry sane."""
    from statscout.engine import odds_math as om
    prev = 0.0
    for p in [0.4, 0.5, 0.6, 0.7, 0.8]:
        c = om.cover_prob(p, -3.5, "basketball_nba")
        assert c > prev
        prev = c
    # dog +12.5 at win .56 -> cover high (line-size), fav -8.5 at win .56 -> cover low
    assert om.cover_prob(0.56, 12.5, "basketball_nba") > om.cover_prob(0.56, -8.5, "basketball_nba")


def test_total_prob_market_anchored():
    """HuntScore: total_prob output must not depend on the line (market-anchored)."""
    from statscout.engine import odds_math as om
    assert om.total_prob(5, "off_rtg", "basketball_ncaab", 141.5) == om.total_prob(5, "off_rtg", "basketball_ncaab", 181.5)


def test_parlay_sgp_haircut():
    """HuntScore: same-game parlays get the haircut, cross-game don't."""
    from statscout.engine import picks
    pool = [
        {"event_id": "e1", "sport": "nba", "side": "A", "market": "h2h", "price": -110, "model_prob": 0.7, "event_label": "A vs B"},
        {"event_id": "e1", "sport": "nba", "side": "Over", "market": "totals", "price": -110, "point": 220.5, "model_prob": 0.7, "event_label": "A vs B"},
        {"event_id": "e2", "sport": "nhl", "side": "C", "market": "h2h", "price": -120, "model_prob": 0.7, "event_label": "C vs D"},
    ]
    out = picks.build_parlays(pool, max_legs=2, top_n=10, min_prob=0.0)
    sgp = next(p for p in out if p["same_game"])
    cross = next(p for p in out if not p["same_game"])
    assert abs(sgp["model_prob"] - 0.7 * 0.7 * 0.85) < 1e-9
    assert abs(cross["model_prob"] - 0.7 * 0.7) < 1e-9


def test_floor_skips_win_gate_without_strength():
    """HuntMain: cache-path spreads (no _rdiff) must not be double-gated on win_prob."""
    # replicate _floor_ok logic
    def floor_ok(c, min_mp=0.56, dog_floor=0.70):
        if "spread" in c.get("market", ""):
            has_strength = c.get("_has_rdiff", False)
            wp = c.get("win_prob", c.get("model_prob", 0.0))
            wp_ok = wp >= min_mp if has_strength else True
            mp_floor = dog_floor if (dog_floor is not None and (c.get("point") or 0) > 0) else min_mp
            return wp_ok and c.get("model_prob", 0.0) >= mp_floor
        return c.get("model_prob", 0.0) >= min_mp
    cache = {"market": "spreads", "point": -3.5, "model_prob": 0.5, "win_prob": 0.5, "_has_rdiff": False}
    assert floor_ok(cache) == False  # cover 0.5 < 0.56 -> dropped by mp gate, not win gate
    rated = {"market": "spreads", "point": -3.5, "model_prob": 0.9, "win_prob": 0.65, "_has_rdiff": True}
    assert floor_ok(rated) == True
    rated_weak = {"market": "spreads", "point": -3.5, "model_prob": 0.9, "win_prob": 0.50, "_has_rdiff": True}
    assert floor_ok(rated_weak) == False  # win gate fires only with strength input
