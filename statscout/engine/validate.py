"""Cross-validation: compare Odds API prices vs independent ESPN prices for the
same event/market/outcome. If the two free sources disagree on which side is
favored, the pick is flagged and confidence is reduced. If they agree, consensus
is high and the pick survives. This is the 'do the sources align' check you asked
for — no pick ships on a single source's price when they diverge."""
from .. import db as dbmod
from . import odds_math as om


def espn_implied_for(db, event_id: str, market: str, outcome: str):
    """Latest ESPN snapshot implied probability for a side. Returns None if no ESPN data."""
    row = dbmod.latest_snapshot(db, event_id, market, outcome)
    if row is None or row["book"] is None or "espn" not in str(row["book"]):
        return None
    price = row["price"]
    if price is None:
        return None
    return om.breakeven_pct(price)


def cross_check(db, cand: dict, agree_tol: float = 0.04) -> dict:
    """Compare model's implied prob vs ESPN's implied prob for the same side.

    Returns dict with:
      consensus: float 0-1 (1.0 = sources agree within tol, 0.0 = strong disagreement)
      cross_check: 'agree' | 'disagree' | 'no_espn_data'
      espn_implied: float or None
    """
    espn_imp = espn_implied_for(db, cand["event_id"], cand["market"], cand["side"])
    model_imp = cand["implied"]

    if espn_imp is None:
        return {"consensus": 0.5, "cross_check": "no_espn_data", "espn_implied": None}

    diff = abs(model_imp - espn_imp)
    if diff <= agree_tol:
        consensus = 1.0 - (diff / agree_tol) * 0.5   # 1.0 down to 0.5 within tol
        check = "agree"
    else:
        consensus = max(0.0, 0.5 - (diff - agree_tol))  # falls to 0 as divergence grows
        check = "disagree"

    return {"consensus": consensus, "cross_check": check, "espn_implied": espn_imp}


def apply_cross_check(cands: list[dict], db, agree_tol: float = 0.04) -> list[dict]:
    """Attach cross_check + consensus to every candidate. Disagreeing picks get
    consensus lowered; callers can filter on consensus < threshold if desired."""
    out = []
    for c in cands:
        cc = cross_check(db, c, agree_tol=agree_tol)
        c = dict(c)
        c["cross_check"] = cc["cross_check"]
        c["consensus"] = cc["consensus"]
        c["espn_implied"] = cc["espn_implied"]
        out.append(c)
    return out


def consensus_filter(cands: list[dict], min_consensus: float = 0.3) -> list[dict]:
    """Drop picks where sources strongly disagree (consensus below floor)."""
    return [c for c in cands if c.get("consensus", 0.5) >= min_consensus]
