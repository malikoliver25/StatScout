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
