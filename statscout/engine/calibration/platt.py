"""
Platt scaling calibration.
"""
import time
import math
from .bins import MIN_LEDGER

_PLATT_CACHE = {}


def _platt_fit(db, ledger: str, family: str, _not_paper):
    """Platt scaling — fit logit(p_win) = a*logit(p_model) + b by gradient descent."""
    import time as _t
    import math as _m
    
    ck = (id(db), ledger, family)
    if ck in _PLATT_CACHE and _t.time() - _PLATT_CACHE[ck][0] < 60:
        return _PLATT_CACHE[ck][1]
    
    rows = db.execute(
        f"SELECT model_prob, result, market FROM {ledger} WHERE result IN ('win','loss') AND model_prob IS NOT NULL{_not_paper(db, ledger)}"
    ).fetchall()
    
    pts = []
    for r in rows:
        if family and _market_family(r["market"] or "") != family and family != "":
            continue
        p = max(1e-4, min(1 - 1e-4, float(r["model_prob"])))
        y = 1.0 if str(r["result"]).strip().lower() == "win" else 0.0
        pts.append((math.log(p / (1 - p)), y))
    
    if len(pts) < 30:  # MIN_LEDGER
        return None
    
    # degenerate ledger (all wins or all losses)
    _yw = sum(y for _, y in pts)
    if _yw == 0 or _yw == len(pts):
        return None
    
    a, b = 1.0, 0.0
    lr = 0.1
    for _ in range(500):
        ga = gb = 0.0
        for lp, y in pts:
            z = a * lp + b
            pr = 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))
            e = pr - y
            ga += e * lp
            gb += e
        a -= 0.1 * ga / len(pts)
        b -= 0.1 * gb / len(pts)
    
    return a, b


_PLATT_CACHE = {}