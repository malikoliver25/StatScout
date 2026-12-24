"""Behavioral tests for line-shopping (best price across books) and break-even display."""
from statscout.engine import score
from statscout.notify import telegram


def test_score_slate_uses_best_price_across_books():
    """score_slate should pick the best price per outcome across books (line shopping),
    not just the first book's price."""
    ev = [
        {
            "id": "e1",
            "sport": "basketball_nba",
            "side": "Lakers",
            "game": {"matchup": 0.9, "teams": "Lakers vs Bulls"},
            "sides": [
                # Fanduel: -200 (worse price for a favorite - higher magnitude)
                {"name": "Lakers", "price": -200, "market": "h2h", "book": "fanduel"},
                # DraftKings: -180 (better price for favorite - closer to 0)
                {"name": "Lakers", "price": -180, "market": "h2h", "book": "draftkings"},
            ],
        }
    ]
    out = score.score_slate(ev, {"trend_checks": [True] * 8}, {"matchup": 1.0})
    assert len(out) == 1
    assert out[0]["best_price"] == -180, "should pick best price (-180 over -200 for favorite)"
    assert out[0]["best_price_book"] == "draftkings", "should track book that offered best price"


def test_fmt_pick_shows_break_even():
    """fmt_pick header is plain: 'win 55% vs 52% in the odds' (no (be XX%) shorthand)."""
    p = {
        "side": "Lakers",
        "market": "h2h",
        "price": -110,
        "best_price": -110,
        "best_price_book": "draftkings",
        "model_prob": 0.55,
        "edge": 0.02,
        "implied": 0.5238,
        "implied_raw": False,
        "edge": 0.02,
        "event_label": "",
        "side": "Lakers",
    }
    out = telegram.fmt_pick(p)
    assert "win 55% vs 52% in the odds" in out, f"plain chance-vs-odds header missing in: {out}"
    assert "(be" not in out and "devigged" not in out, out


def test_fmt_pick_shows_book():
    """fmt_pick should show the book that offered the price."""
    p = {
        "side": "Lakers",
        "market": "h2h",
        "price": -110,
        "best_price": -110,
        "best_price_book": "draftkings",
        "model_prob": 0.55,
        "edge": 0.02,
        "implied": 0.5238,
        "implied_raw": False,
        "event_label": "",
        "side": "Lakers",
    }
    out = telegram.fmt_pick(p)
    assert "draftkings" in out, f"book not shown in: {out}"
