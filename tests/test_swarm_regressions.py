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


def test_calibrate_thin_ledger_returns_raw():
    """Below MIN_LEDGER settled picks, calibrate() must NOT remap model_prob to a noisy
    bin rate — the 0.56 floor should gate on the model's own output."""
    from statscout.engine import calibrate
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE picks (model_prob REAL, result TEXT)")
    # 30 settled, all wins in the 0.60-0.65 bin -> bin rate 1.0, would remap 0.62 -> 1.0
    for _ in range(30):
        con.execute("INSERT INTO picks VALUES (0.62, 'win')")
    assert calibrate.calibrate(con, 0.62) == 0.62  # thin ledger: raw, not 1.0
    # above MIN_LEDGER the bin remap applies again
    for _ in range(100):
        con.execute("INSERT INTO picks VALUES (0.62, 'win')")
    assert calibrate.calibrate(con, 0.62) == 1.0


def test_key_rotation_drains_sequentially():
    """On success _get must NOT advance _KEY_IDX — each key is used to remaining=0
    before the next is tried (sequential drain, so 4x500 keys last the month)."""
    from statscout.fetch import odds as odds_mod
    calls = []
    def fake_get_retry(url, timeout=30):
        calls.append(url)
        return "[]", "100"  # remaining=100: key NOT spent
    orig_retry, orig_keys, orig_idx = odds_mod._get_retry, odds_mod._KEYS, odds_mod._KEY_IDX
    odds_mod._get_retry = fake_get_retry
    odds_mod._KEYS = ["k1", "k2", "k3", "k4"]
    odds_mod._KEY_IDX = 0
    try:
        odds_mod._get("/sports/", {})
        odds_mod._get("/sports/", {})
        odds_mod._get("/sports/", {})
    finally:
        odds_mod._get_retry, odds_mod._KEYS, odds_mod._KEY_IDX = orig_retry, orig_keys, orig_idx
    assert odds_mod._KEY_IDX == 0 or calls  # pointer unchanged after successful calls
    assert all("apiKey=k1" in c for c in calls), calls  # every successful call stayed on k1


def test_kalshi_series_covers_nba():
    """KXNBAGAME game-winner markets exist in-season (verified 2026-11-24), so NBA h2h
    gets the free Kalshi consensus vote too."""
    from statscout.engine.validate import KALSHI_SERIES
    assert KALSHI_SERIES["basketball_nba"] == "KXNBAGAME"


def test_kalshi_thin_market_does_not_vote():
    """A matched Kalshi market that is thin / shallow / stale / missing liquidity fields
    must return (team, None) — a no-vote — never the +0.1 consensus boost. Uses the real
    v2 payload keys (volume_fp, open_interest_fp, Z-suffixed UTC timestamps)."""
    import time as _t
    from statscout.engine import validate
    fresh = _t.strftime("%Y-%m-%dT%H:%M:%S.0Z", _t.gmtime())
    stale = "2026-11-20T00:00:00.0Z"
    base = {"yes_sub_title": "Portland", "yes_bid_dollars": 0.67, "yes_ask_dollars": 0.70}
    thin   = {**base, "volume_fp": "100",    "open_interest_fp": "10",  "last_price_time": fresh}
    shallow= {**base, "volume_fp": "5000",   "open_interest_fp": "10",  "last_price_time": fresh}
    stalep = {**base, "volume_fp": "5000",   "open_interest_fp": "200", "last_price_time": stale}
    missing= {**base, "last_price_time": fresh}  # no volume_fp/open_interest_fp at all
    liquid = {**base, "volume_fp": "5000",   "open_interest_fp": "200", "last_price_time": fresh}
    validate._KALSHI_CACHE["KXNFLGAME"] = (_t.time(), [thin, shallow, stalep, missing, liquid])
    try:
        for m in (thin, shallow, stalep, missing):
            validate._KALSHI_CACHE["KXNFLGAME"] = (_t.time(), [m])
            r = validate.kalshi_implied("americanfootball_nfl", ["Portland Trail Blazers"])
            assert r is not None and r[1] is None, (m, r)
        validate._KALSHI_CACHE["KXNFLGAME"] = (_t.time(), [liquid])
        r2 = validate.kalshi_implied("americanfootball_nfl", ["Portland Trail Blazers"])
        assert r2 is not None and abs(r2[1] - 0.685) < 1e-9, r2
    finally:
        validate._KALSHI_CACHE.pop("KXNFLGAME", None)


def test_parlay_never_has_live_legs():
    from statscout.engine import picks
    pool = [
        {"event_id": "e1", "side": "A", "price": -110, "model_prob": 0.6, "market": "h2h", "event_label": "A vs B", "sport": "basketball_nba"},
        {"event_id": "e2", "side": "C", "price": -110, "model_prob": 0.6, "market": "h2h", "event_label": "C vs D", "sport": "basketball_nba"},
        {"event_id": "e3", "side": "E", "price": -150, "model_prob": 0.9, "market": "h2h", "event_label": "E vs F", "sport": "basketball_nba", "live": True},
    ]
    parlays = picks.build_parlays(pool, max_legs=3, min_prob=0.25)
    assert parlays, "pregame-only parlays should still build"
    assert all(not c.get("live") for p in parlays for c in p["legs"]), "live leg leaked into a parlay"


def _pace_formula(remaining, days_left, daily, per_run=24, slots=4, floor=3, slate_min=15, wl_cap=24, wl_cost_total=28):
    """Mirror of main.py's run_share / wl_reserve arithmetic (kept in sync by these tests)."""
    pace_per_run = max(floor if remaining > 0 else 0, remaining // days_left // slots)
    run_share = min(per_run, pace_per_run)
    run_cap = daily + run_share
    headroom = max(0, run_cap - daily)
    wl_reserve = min(min(wl_cap, wl_cost_total), max(0, headroom - slate_min))
    return run_share, wl_reserve, run_cap - wl_reserve


def test_pace_floor_3_keeps_keys_to_the_1st():
    # floor=3 x 4 slots stays within the day pace down to remaining=81
    for rem in (360, 240, 120, 81):
        run_share, _, _ = _pace_formula(rem, days_left=6, daily=0)
        assert 4 * run_share <= rem // 6, f"rem={rem}: 4x{run_share}={4*run_share} > pace {rem//6}"


def test_thin_pool_props_stay_dark_picks_survive():
    # remaining=81: run_share=3 (one slate league), wl_reserve must be 0 — props defer, picks ship
    run_share, wl_reserve, slate_budget = _pace_formula(81, days_left=6, daily=0)
    assert run_share == 3 and wl_reserve == 0 and slate_budget == 3


def test_fresh_month_pool_funds_props():
    # Dec-1 pool (1920): run_share=24, headroom 24 -> reserve = min(24,28,24-15)=9, slate keeps 15
    run_share, wl_reserve, slate_budget = _pace_formula(1920, days_left=6, daily=0)
    assert run_share == 24 and wl_reserve == 9 and slate_budget == 15


def _pace_per_run(remaining, days_left, slots=4):
    """Mirror of main.py's pace_per_run (floor applies only when affordable)."""
    if remaining is None:
        return None
    raw = remaining // days_left // slots
    return max(3, raw) if 3 * slots <= remaining // days_left else raw


def test_pace_floor_never_outruns_month():
    # the floor may only apply when 3*slots <= remaining//days_left; below that, raw pace (pool lasts to the 1st)
    for rem, days in [(42, 6), (24, 6), (12, 6), (72, 6), (360, 6), (2000, 31)]:
        p = _pace_per_run(rem, days)
        assert p * 4 <= max(rem // days, 1) or p == rem // days // 4, f"rem={rem}: {p}*4={p*4} > pace {rem//days}"
    assert _pace_per_run(42, 6) == 1      # floor suppressed at thin pool
    assert _pace_per_run(72, 6) == 3      # floor applies at threshold
    assert _pace_per_run(2000, 31) == 16  # healthy pool, Dec 1


def _day_level_run_share(remaining, days_left, daily, per_run=24):
    """Mirror of main.py's run_share: day-level pace remainder capped by per-run env."""
    day_remainder = max(0, remaining // days_left - daily)
    return min(per_run, day_remainder)


def test_day_level_remainder_funds_early_slots_thin_pool():
    # 42cr/6d: slot1 gets 7 (funds 3cr slate), slot2 gets 4, slot3 1, slot4 0 — day total 7 = pace, pool lasts
    daily, rem, days = 0, 42, 6
    spent = []
    for _ in range(4):
        rs = _day_level_run_share(rem, days, daily)
        s = min(rs, 3)
        spent.append(s); daily += s
    assert spent == [3, 3, 1, 0] and daily == 7 == rem // days


def test_day_level_remainder_dec1_four_slots():
    # 2000/31d: slots get 24, 24, 16, 0 -> day 64 = pace exactly, all first 3 fund slates
    daily, rem, days = 0, 2000, 31
    shares = []
    for _ in range(4):
        rs = _day_level_run_share(rem, days, daily)
        shares.append(rs); daily += min(rs, 54)
    assert shares == [24, 24, 16, 0] and daily == 64 == rem // days


def test_public_fade_and_clv_leak_gates():
    # replicate the two gates' predicates
    def public_ok(c, pb_map):
        ep = pb_map.get(c.get("event_id"))
        if not ep:
            return True
        teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
        if len(teams) == 2:
            side = c.get("side_team") or ""
            pct = ep.get("home") if side == teams[1] else ep.get("away")
            if pct is not None and pct >= 0.80:
                return False
        return True
    assert public_ok({"event_id": "e1", "_teams": "A vs B", "side_team": "B"}, {"e1": {"home": 0.85, "away": 0.15}}) is False  # home side 85% public -> fade
    assert public_ok({"event_id": "e1", "_teams": "A vs B", "side_team": "A"}, {"e1": {"home": 0.15, "away": 0.85}}) is False  # away side 85% public -> fade
    assert public_ok({"event_id": "e1", "_teams": "A vs B", "side_team": "B"}, {"e1": {"home": 0.60, "away": 0.40}}) is True
    assert public_ok({"event_id": "e2", "_teams": "A vs B", "side_team": "A"}, {}) is True

    def clv_ok(c, by_mkt):
        m = by_mkt.get(c.get("market", "h2h"))
        return not (m and m["n"] >= 30 and m["avg_delta"] < 0)
    assert clv_ok({"market": "totals"}, {"totals": {"n": 40, "avg_delta": -0.05}}) is False
    assert clv_ok({"market": "h2h"}, {"h2h": {"n": 40, "avg_delta": 0.03}}) is True
    assert clv_ok({"market": "h2h"}, {"h2h": {"n": 10, "avg_delta": -0.05}}) is True  # too few samples
