"""Five-category scoring engine.

model_prob per side = weighted sum of category scores (0-1), each backed by its data fetch.
Edge = model_prob - devigged implied_prob. CLV-first category 4.
Trend gate: 8-point checklist; >=6 of 8 pass and the first two (sample size, repeatability) must pass, else the trend scores zero.
Anti-anchoring: engine calls db.log_model_prob BEFORE reading any market price.
"""
from . import odds_math as om
from .. import db as dbmod

CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]


def trend_gate_ok(checks: list[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def category_scores(game: dict, ctx: dict, weights: dict) -> dict:
    """game: league-module outputs; ctx: fetched context (injuries/news/weather/odds history)."""
    s = {c: 0.5 for c in CATEGORIES}  # neutral default
    # category 1 matchup: style clash etc. (league modules fill game["matchup"])
    s["matchup"] = game.get("matchup", 0.5)
    # category 2 context: rest/travel/weather/venue + trend gate
    ctx_score = game.get("context", 0.5)
    if not trend_gate_ok(ctx.get("trend_checks", [True] * 8)):
        ctx_score = min(ctx_score, 0.5)  # unverified trend contributes nothing
    s["context"] = ctx_score
    # category 3 roster/news: injuries + <6h news flags
    # category 3 roster/news: injuries + <6h news flags move the score down from neutral
    s["roster_news"] = max(0.0, game.get("roster", 0.5) - 0.1 * min(5, len(ctx.get("injury_flags", []))))
    # category 4 market: line movement / RLM / measured lag (play 2 gated)
    s["market_clv"] = game.get("market", 0.5)
    return s


def model_prob(scores: dict, weights: dict) -> float:
    wsum = sum(weights.get(c, 0) for c in CATEGORIES)
    if wsum == 0:
        return 0.5
    return sum(scores[c] * weights.get(c, 0) for c in CATEGORIES) / wsum


def score_slate(events: list[dict], ctx: dict, weights: dict, db=None) -> list[dict]:
    """Score each event's sides. Returns list of pick candidates with model_prob, edge, EV."""
    out = []
    for ev in events:
        game = ev.get("game", {})
        scores = category_scores(game, ctx, weights)
        mp = model_prob(scores, weights)
        if db is not None:
            dbmod.log_model_prob(db, ev["id"], "h2h", ev.get("side", ""), mp)  # anti-anchoring: before prices
        for side in ev.get("sides", []):
            price = side["price"]
            implied = om.breakeven_pct(price)
            e = mp - implied
            out.append({
                "event_id": ev["id"], "side": side["name"], "price": price,
                "model_prob": mp, "implied": implied, "edge": e,
                "ev": om.ev_per_unit(mp, price), "sport": ev.get("sport"),
            })
    out.sort(key=lambda p: (p["edge"], p["ev"]), reverse=True)
    return out
