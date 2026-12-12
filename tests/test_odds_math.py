"""Self-check for the pure-math layer (no network, no keys). Run: python tests/test_odds_math.py"""
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from statscout.engine import odds_math as om


def approx(a, b, eps=1e-9):
    return abs(a - b) < eps


def test_conversions():
    assert approx(om.american_to_decimal(-110), 1.909090909, 1e-6)
    assert approx(om.american_to_decimal(200), 3.0)
    assert approx(om.breakeven_pct(-110), 0.5238095, 1e-6)
    assert approx(om.breakeven_pct(200), 1/3, 1e-9)


def test_devig():
    p1, p2 = om.devig_two_way(om.breakeven_pct(-110), om.breakeven_pct(-110))
    assert approx(p1, 0.5) and approx(p2, 0.5)
    assert approx(p1 + p2, 1.0)

    # Shin: symmetric market must match proportional (exactly 0.5/0.5)
    s1, s2 = om.devig_shin(om.breakeven_pct(-110), om.breakeven_pct(-110))
    assert approx(s1, 0.5) and approx(s2, 0.5)
    assert approx(s1 + s2, 1.0)

    # Heavy favorite -500/+400: Shin should shade favorite MORE than proportional
    # (reduces longshot bias: proportional overstates dog prob, understates favorite)
    # Proportional: 0.8333/1.0333=0.8065, 0.2/1.0333=0.1935
    # Shin reduces longshot bias -> favorite prob HIGHER, dog prob LOWER
    pf, pd = om.devig_two_way(om.breakeven_pct(-500), om.breakeven_pct(400))
    sf, sd = om.devig_shin(om.breakeven_pct(-500), om.breakeven_pct(400))
    # Shin shifts probability TO favorite, FROM dog vs proportional
    assert sf > pf, f"Shin favorite {sf:.4f} should be > proportional {pf:.4f}"
    assert sd < pd, f"Shin dog {sd:.4f} should be < proportional {pd:.4f}"
    assert approx(sf + sd, 1.0)

    # Moderate favorite -200/+170
    pf, pd = om.devig_two_way(om.breakeven_pct(-200), om.breakeven_pct(170))
    sf, sd = om.devig_shin(om.breakeven_pct(-200), om.breakeven_pct(170))
    assert sf > pf
    assert sd < pd
    assert approx(sf + sd, 1.0)


def test_ev_and_edge():
    # model 60% on a -110: edge = 0.60 - 0.5238 = +7.6%; EV = 0.6*0.909 - 0.4 = +0.145
    e = om.edge(0.60, -110)
    assert approx(e, 0.60 - 0.5238095, 1e-6)
    ev = om.ev_per_unit(0.60, -110)
    assert approx(ev, 0.60 * (1/1.1) - 0.40, 1e-9)


def test_wong_teaser():
    # favorites -7.5..-8.5 tease to -1.5..-2.5: crosses 7 and 3 downward, never 0 -> OK
    assert om.wong_tease_ok([-7.5, -8.0])
    # underdogs +1.5..+3 tease to +7.5..+9: crosses 3 and 7 upward, never 0 -> OK
    assert om.wong_tease_ok([+1.5, +2.5])  # +3.0 endpoint does not cross 3 interiorly -> excluded
    # -3 -> +3 crosses 0 (OT sudden death) -> rejected
    assert not om.wong_tease_ok([-3.0])
    # pick'em 0 -> +6 touches 0 -> rejected
    assert not om.wong_tease_ok([0.0])
    # dog +1.0 -> +7.0 crosses 3 but not 7 -> rejected
    assert not om.wong_tease_ok([+1.0])
    # favorite -9.5 -> -3.5 crosses 7 but not 3 -> rejected
    assert not om.wong_tease_ok([-9.5])


def test_round_robin():
    rr = om.round_robin([10, 20, 30, 40], 2)
    assert len(rr) == 6
    assert (0, 1) in rr


def test_parlay_odds():
    d = om.parlay_odds([-110, -110])
    assert approx(d, (1/1.1) ** 2 * 1, 1e-9) or approx(d, 1.909090909 ** 2, 1e-6)


if __name__ == "__main__":
    test_conversions()
    test_devig()
    test_ev_and_edge()
    test_wong_teaser()
    test_round_robin()
    test_parlay_odds()
    print("odds_math: all self-checks passed")
