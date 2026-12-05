"""Regression: _pregame_baseline NameError killed every scheduled run reaching a totals side
(2026-12-05 15:30Z run 47536603200 crashed at main.py:400). _build_sides writes it via `global`,
run() resets it via `global`; without the module-level name the write raised NameError."""
import inspect

from statscout import main


def test_pregame_baseline_is_module_global():
    assert hasattr(main, "_pregame_baseline"), "module-level _pregame_baseline missing"
    assert isinstance(main._pregame_baseline, dict)


def test_build_sides_declares_global():
    src = inspect.getsource(main._build_sides)
    assert "global _pregame_baseline" in src, "_build_sides must declare `global _pregame_baseline`"


def test_run_declares_global_and_resets():
    src = inspect.getsource(main.run)
    assert "global _pregame_baseline" in src, "run() must declare `global _pregame_baseline`"
    assert "_pregame_baseline = {}" in src, "run() must reset the global each run"


def test_build_sides_writes_pregame_baseline():
    ev = {
        "id": "evt1",
        "home_team": "A",
        "away_team": "B",
        "bookmakers": [
            {"key": "fanduel", "markets": [
                {"key": "spreads", "outcomes": [{"name": "A", "point": -3.5, "price": -110}]},
                {"key": "totals", "outcomes": [{"name": "Over", "point": 220.5, "price": -110}]},
            ]}
        ],
    }
    cfg = {"my_books": ["fanduel"], "extra_markets": {}}
    main._pregame_baseline.clear()
    main._build_sides(ev, cfg)
    assert main._pregame_baseline.get("evt1", {}).get("game_spread") == -3.5
    assert main._pregame_baseline.get("evt1", {}).get("game_total") == 220.5


def test_event_details_batch_imports_espn():
    """2026-12-05: the batch try block referenced _e with no local import -> NameError swallowed, batch empty."""
    src = inspect.getsource(main.run)
    assert "from statscout.fetch import espn as _e" in src, "run() must import espn as _e before the event_details batch"


def test_travel_block_binds_lat_lon_without_coords():
    """2026-12-05: lat/lon were bound only inside `if coords:` -> UnboundLocalError swallowed the rest/travel pass."""
    src = inspect.getsource(main.run)
    assert "lat, lon = 0.0, 0.0" in src, "run() must bind lat/lon when coords is missing"


def test_next_game_record_guarded():
    """2026-12-05: ng[2] IndexError on a short next-game record swallowed the travel loop tail."""
    src = inspect.getsource(main.run)
    assert "len(ng) >= 3" in src, "run() must guard next-game record length before indexing"


# --- 2026-12-05 feature tests ---

def test_bullpen_fatigue_attached_and_scored():
    """MLB bullpen fatigue: espn helper exists, main attaches per-side flags, score.py drags totals."""
    from statscout.fetch import espn
    assert callable(getattr(espn, "yesterday_bullpen_usage", None)), "espn.yesterday_bullpen_usage missing"
    src = inspect.getsource(main.run)
    assert 'bullpen_fatigue_{side_key}' in src and 'yesterday_bullpen_usage' in src, 'run() must attach bullpen fatigue'
    ssrc = inspect.getsource(__import__("statscout.engine.score", fromlist=["category_scores"]))
    assert 'game.get("bullpen_fatigue")' in ssrc, "score.py must consume bullpen_fatigue"


def test_mma_physical_matchup_nudge():
    """MMA southpaw/reach nudge present in the matchup category."""
    from statscout.engine import score as _s
    src = inspect.getsource(_s)
    assert 'sport.startswith("mma")' in src and '"southpaw"' in src and "reach_in" in src, "score.py must have the MMA stance/reach nudge"
    from statscout.fetch import league_apis
    assert callable(getattr(league_apis, "ufcstats_fighter_meta", None)), "league_apis.ufcstats_fighter_meta missing"
    assert '"ufc_meta"' in inspect.getsource(main.run), "run() must copy ufc_meta into game payloads"


def test_letdown_sandwich_flags_and_nudge():
    """NFL letdown/sandwich: prev-margin helper + flags + context penalty."""
    assert callable(getattr(main, "_prev_game_margin", None)), "main._prev_game_margin missing"
    src = inspect.getsource(main.run)
    assert 'letdown_{side_key}' in src and 'sandwich_{side_key}' in src, 'run() must attach letdown/sandwich flags'
    from statscout.engine import score as _s
    ssrc = inspect.getsource(_s)
    assert 'game.get("letdown")' in ssrc and 'game.get("sandwich")' in ssrc, "score.py must consume letdown/sandwich"
