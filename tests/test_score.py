"""Self-check for scoring gates. Run: python tests/test_score.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from statscout.engine import score


def test_trend_gate():
    assert score.trend_gate_ok([True] * 8)
    # boundary: 6/8 with first two passing -> accepted; 5/8 -> rejected
    assert score.trend_gate_ok([True] * 6 + [False, False])
    assert not score.trend_gate_ok([True, True, True, True, False, False, False, False])  # 4/8 -> reject
    # first two checks (sample size, repeatability) are fatal on their own
    assert not score.trend_gate_ok([False] + [True] * 7)


def test_model_prob_weights():
    w = {"matchup": 0.25, "context": 0.20, "roster_news": 0.20, "market_clv": 0.20}
    s = {"matchup": 0.8, "context": 0.6, "roster_news": 0.5, "market_clv": 0.7}
    mp = score.model_prob(s, w)
    assert 0.5 < mp < 0.8


def test_slate_edge():
    w = {"matchup": 1.0, "context": 0.0, "roster_news": 0.0, "market_clv": 0.0}
    ev = [{"id": "e1", "sport": "basketball_nba", "side": "Lakers",
           "game": {"matchup": 0.9}, "sides": [{"name": "Lakers", "price": -200}]}]
    out = score.score_slate(ev, {"trend_checks": [True] * 8}, w)
    assert abs(out[0]["model_prob"] - 0.56) < 0.002  # matchup 0.9 calibrated down from raw 0.9 (no _me boost); edge negative vs 0.667 implied
    assert out[0]["edge"] < 0  # calibrated mp 0.56 < implied 0.667: correctly no edge, does not ship


if __name__ == "__main__":
    test_trend_gate()
    test_model_prob_weights()
    test_slate_edge()
    print("score: all self-checks passed")
