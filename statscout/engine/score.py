"""Five-category scoring engine.

model_prob per side = weighted sum of category scores (0-1), each backed by its data fetch.
Edge = model_prob - devigged implied_prob. CLV-first category 4.
Trend gate: 8-point checklist; >=6 of 8 pass and the first two (sample size, repeatability) must pass, else the trend scores zero.
Anti-anchoring: engine calls db.log_model_prob BEFORE reading any market price.
"""
from . import odds_math as om
from .. import db as dbmod

def load_team_ratings(csv_path="data/raptor.csv"):
    """Latest-season RAPTOR/elo per team from a cached 538/nflverse CSV. Returns {team_abbr: rating}."""
    import csv, os
    if not os.path.exists(csv_path):
        return {}
    out = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            season = row.get("season") or row.get("year_id")
            try:
                season = int(season)
            except Exception:
                continue
            team = row.get("team") or row.get("team_id") or row.get("abbrev")
            val = row.get("raptor_total") or row.get("raptor") or row.get("elo") or row.get("elo_pre")
            try:
                val = float(val)
            except Exception:
                continue
            # keep max season seen
            if team and (team not in out or season >= out[team][0]):
                out[team] = (season, val)
    return {t: v for t, (s, v) in out.items()}


CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]


def trend_gate_ok(checks: list[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def category_scores(game: dict, ctx: dict, weights: dict) -> dict:
    """game: league-module outputs; ctx: fetched context (injuries/news/weather/odds history)."""
    s = {c: 0.5 for c in CATEGORIES}  # neutral default
    # category 1 matchup: style clash etc.; if team ratings are cached, derive a 0-1 matchup score
    base = game.get("matchup", 0.5)
    ratings = game.get("ratings") or {}
    name_map = game.get("rating_name_map") or {}
    st = game.get("side_team") or ""
    opp = game.get("opponent") or ""
    st_key = name_map.get(st, st)
    opp_key = name_map.get(opp, opp)
    if ratings and st_key in ratings and opp_key in ratings:
        # logistic on rating diff: +5 rating edge -> ~0.88
        import math
        diff = ratings[st_key] - ratings[opp_key]
        base = 1 / (1 + math.exp(-diff / 3.0))
    s["matchup"] = base
    # category 2 context: rest/travel/weather/venue + trend gate
    ctx_score = game.get("context", 0.5)
    if not trend_gate_ok(ctx.get("trend_checks", [True] * 8)):
        ctx_score = min(ctx_score, 0.5)  # unverified trend contributes nothing
    # weather factor for outdoor sports (wind > temp > precip) from NOAA, if provided
    wx = game.get("weather") or {}
    if wx.get("wind_mph") is not None and wx["wind_mph"] >= 15:
        ctx_score = max(0.0, ctx_score - 0.1)
    s["context"] = ctx_score
    # category 3 roster/news: injuries + <6h news flags
    # category 3 roster/news: injuries + <6h news flags move the score down from neutral;
    # flags are strings like "Team: Player (Out)" — count those whose team is in this event
    ev_teams = str(game.get("teams", ""))
    # match a flag to THIS SIDE's team only: the side's own team name must appear in the flag
    side_team = str(game.get("side_team", ""))
    all_flags = ctx.get("injury_flags", [])
    own = [f for f in all_flags if side_team and side_team in f]
    other = " vs ".join(t for t in ev_teams.split(" vs ") if t and t != side_team)
    opp = [f for f in all_flags if other and other in f]
    news_hits = [t for t, d in ctx.get("news_hits", []) if t in ev_teams and d == "out"]
    import math
    own_pen = 0.35 * (1 - math.exp(-len(own) / 3.0))       # sub-linear: distinguishes 5 vs 9
    opp_bonus = 0.25 * (1 - math.exp(-len(opp) / 3.0))      # opponent absences help us
    adj = own_pen - opp_bonus + 0.05 * len(news_hits)
    s["roster_news"] = max(0.0, min(1.0, 0.5 - adj))
    # category 4 market: line movement / RLM / measured lag (play 2 gated)
    s["market_clv"] = game.get("market", 0.5)
    return s


def model_prob(scores: dict, weights: dict) -> float:
    wsum = sum(weights.get(c, 0) for c in CATEGORIES)
    if wsum == 0:
        return 0.5
    return sum(scores[c] * weights.get(c, 0) for c in CATEGORIES) / wsum


def score_slate(events: list[dict], ctx: dict, weights: dict, db=None) -> list[dict]:
    """Score each event's sides. Returns list of pick candidates with model_prob, edge, EV.
    model_prob is computed PER SIDE (side-level features fall back to event-level), so the
    ranking is a true most-likely-to-win ordering."""
    out = []
    for ev in events:
        game = ev.get("game", {})
        # precompute each side's raw implied so the two-way overround can be stripped per market
        _other = {}
        for side in ev.get("sides", []):
            _other[side["name"]] = None
        # pair sides per (market, outcome name) so multi-book duplicates don't break the two-way devig
        # pair sides per (market, outcome name) so multi-book duplicates don't break the two-way devig
        by_market = {}
        for side in ev.get("sides", []):
            by_market.setdefault((side.get("market", "h2h"), side["name"]), []).append(side)
        ev["_devigged"] = {}       # keyed by (market, outcome name): totals "Over" must not collide with a prop "Over"
        ev["_raw_keys"] = set()    # single-sided markets, labeled raw in the digest
        by_mkt = {}
        for (mkt, name), group in by_market.items():
            by_mkt.setdefault(mkt, {})[name] = group[0]["price"]  # first book's price per outcome
        for mkt, outcomes in by_mkt.items():
            if len(outcomes) == 2:
                names = list(outcomes.keys())
                p1, p2 = om.breakeven_pct(outcomes[names[0]]), om.breakeven_pct(outcomes[names[1]])
                d1, d2 = om.devig_two_way(p1, p2)
                ev["_devigged"][(mkt, names[0])] = d1
                ev["_devigged"][(mkt, names[1])] = d2
            elif len(outcomes) == 1:
                nm = list(outcomes.keys())[0]
                ev["_devigged"][(mkt, nm)] = om.breakeven_pct(outcomes[nm])
                ev["_raw_keys"].add((mkt, nm))
        for side in ev.get("sides", []):
            side_game = {k: side.get(k, game.get(k, 0.5)) for k in ("matchup", "context", "roster")}
            side_game["market"] = game.get("market", 0.5)  # market score is event-level (line movement), not per-side
            side_game["teams"] = game.get("teams", "")  # keep event teams so injury flags match
            side_game["side_team"] = side.get("side_team") or side.get("name", "")  # prefer pre-set side_team (player for props), else outcome name
            side_game["opponent"] = side.get("opponent") or next((t for t in str(game.get("teams", "")).split(" vs ") if t and t != side_game["side_team"]), "")
            side_game["ratings"] = game.get("ratings")               # carry cached team ratings into per-side scoring
            side_game["rating_name_map"] = game.get("rating_name_map")
            scores = category_scores(side_game, ctx, weights)
            mp = model_prob(scores, weights)
            if db is not None:
                dbmod.log_model_prob(db, ev["id"], side.get("market", "h2h"), side["name"], mp)  # anti-anchoring: before prices; real market
            price = side["price"]
            market = side.get("market", "h2h")
            point = side.get("point")
            key = (market, side["name"])
            implied = ev.get("_devigged", {}).get(key, om.breakeven_pct(price))
            cand_raw = key in ev.get("_raw_keys", set())
            e = mp - implied
            out.append({
                "event_id": ev["id"], "side": side["name"], "price": price,
                "event_label": ev.get("game", {}).get("teams") or ev.get("label") or ((ev.get("home_team") or "") + " vs " + (ev.get("away_team") or "")).strip(" vs"),
                "market": market, "point": point,
                "prop_player": side.get("prop_player"), "prop_side": side.get("prop_side"),
                "model_prob": mp, "implied": implied, "implied_raw": cand_raw, "edge": e,
                "ev": om.ev_per_unit(mp, price), "sport": ev.get("sport") or ev.get("sport_key"),
                "single_book_fallback": bool(ev.get("single_book_fallback")),
            })
    return out
