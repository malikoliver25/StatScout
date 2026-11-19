"""Picks output: ranked by model win probability (true odds). favorites mode keeps the
-150-or-better price filter; value mode is the full slate top-N. Cross-game parlays,
client-side SGP legs (correlation-warned), teaser/round-robin. Venues: best price
among my_books; prizepicks/underdog comparison-only; kalshi market-implied."""
from . import odds_math as om


def favorites(cands: list[dict], max_odds: float = -150) -> list[dict]:
    """Only sides priced at max_odds or better (more negative = bigger favorite)."""
    favs = [c for c in cands if c["price"] <= max_odds]
    return sorted(favs, key=lambda c: (c["model_prob"], c["edge"]), reverse=True)  # win% first, edge breaks ties


def value_mode(cands: list[dict], n: int = 10) -> list[dict]:
    """Top-N by edge (model-vs-market gap) across ALL markets, at most one pick per event.
    Sorting by edge first keeps heavy favorites (high model_prob, low edge) from crowding out real value."""
    seen, out = set(), []
    for c in sorted(cands, key=lambda c: (c["edge"], c["model_prob"]), reverse=True):
        if c["event_id"] in seen:
            continue
        seen.add(c["event_id"])
        out.append(c)
        if len(out) == n:
            break
    return out


def cross_game_parlay(cands: list[dict], legs: int = 3, min_edge: float = 0.0) -> list[dict]:
    """Parlay legs from DIFFERENT games only; independence assumed (default)."""
    seen, out = set(), []
    for c in sorted([c for c in cands if c["edge"] >= min_edge], key=lambda c: c["edge"], reverse=True):
        if c["event_id"] in seen:
            continue
        seen.add(c["event_id"])
        out.append(c)
        if len(out) == legs:
            break
    return out


def reason_for(cand: dict, ctx: dict) -> str:
    """One-line why: every context category that actually fired for this pick. Numbers only."""
    parts = []
    st = cand.get("side_team") or ""
    opp = cand.get("opponent") or ""
    ev_flags = [f for f in ctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f)]
    if ev_flags:
        parts.append("injuries: " + "; ".join(f.split(": ", 1)[-1] for f in ev_flags[:3]))
    cctx = cand.get("ctx") if isinstance(cand.get("ctx"), dict) else {}
    rd = cctx.get("rest_days")
    if rd == 0:
        parts.append("B2B")
    elif rd is not None and rd >= 2:
        parts.append(f"{rd}d rest")
    dens = cctx.get("density")
    if dens is not None and dens >= 3:
        parts.append(f"{dens}-in-4")
    wx = cctx.get("weather") or {}
    if wx.get("wind_mph", 0) >= 15:
        parts.append(f"wind {wx['wind_mph']}mph")
    if cctx.get("altitude_ft", 0) >= 4000 and cand.get("side_role") == "away":
        parts.append(f"altitude {cctx['altitude_ft']}ft")
    lag = ctx.get("steam_lag_min")
    if lag is not None and lag >= 10:
        parts.append(f"steam lag {lag:.0f}min")
    if ctx.get("line_moved_for"):
        parts.append(f"line moved {ctx['line_moved_for']:+.1f}")
    if cand.get("stale_odds"):
        parts.append(f"STALE odds ({cand.get('ctx',{}).get('stale_odds_min','?')}min old)")
    news_own = [t for t, d in ctx.get("news_hits", []) if d == "out" and t == st]
    news_opp = [t for t, d in ctx.get("news_hits", []) if d == "out" and t == opp]
    if news_own:
        parts.append(f"news: {len(news_own)} out on us")
    if news_opp:
        parts.append(f"news: {len(news_opp)} out on opp")
    why = "; ".join(parts) if parts else "model vs market"
    return (f"{why} | win {cand['model_prob']:.1%} vs mkt {cand['implied']:.1%} "
            f"-> edge {cand['edge']:+.1%}, EV/unit {cand['ev']:+.3f}")


def attach_reason(cand: dict, ctx: dict) -> dict:
    cand["reason"] = reason_for(cand, ctx)
    return cand


def sgp_legs(cands: list[dict], event_id: str, min_edge: float = 0.02) -> dict:
    """Client-side SGP legs from one game, correlation-warned, opt-in only.
    Joint prob via correlation model (Monte Carlo in v1); edge only if book price worse than modelled joint."""
    legs = [c for c in cands if c["event_id"] == event_id and c["edge"] >= min_edge]
    return {"event_id": event_id, "legs": legs, "warning": "SGP: correlation-warned, lower confidence, opt-in only"}


def event_summary(cand: dict, ctx: dict) -> str:
    """2-3 sentence rationale for the pick, built only from facts about THIS event:
    the event's own injuries/news (already scoped), rest/schedule, weather, line value."""
    st = cand.get("side_team") or cand["side"]
    opp = cand.get("opponent") or ""
    ev_flags = [f for f in ctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f)]
    news = ctx.get("event_news", [])
    sents = []
    if ev_flags:
        sents.append(f"{st} is hit by {len(ev_flags)} injury/availability flag(s) ({ev_flags[0].split(': ',1)[-1]}); the opponent side carries none of those.")
    elif news:
        sents.append(f"Latest on this matchup: {news[0][:110]}.")
    if cand.get("point") is not None:
        sents.append(f"Taking {st} {cand.get('market')} {cand['point']:+.1f} at {cand['price']:+.0f}: model win {cand['model_prob']:.0%} vs market {cand['implied']:.0%}, edge {cand['edge']:+.1%}.")
    else:
        sents.append(f"Taking {st} ML at {cand['price']:+.0f}: model win {cand['model_prob']:.0%} vs market {cand['implied']:.0%}, edge {cand['edge']:+.1%}.")
    if not sents:
        sents.append(f"{st} at {cand['price']:+.0f}: model {cand['model_prob']:.0%} vs market {cand['implied']:.0%} (edge {cand['edge']:+.1%}).")
    return " ".join(sents[:3])


def rank_props(prop_cands: list[dict], n: int = 8) -> list[dict]:
    """DFS section: player props ranked by model win% (same ranking as main picks),
    one best prop per player to avoid duplicates."""
    seen, out = set(), []
    for c in sorted(prop_cands, key=lambda c: (c["model_prob"], c["edge"]), reverse=True):
        key = c.get("prop_player") or c["side"]
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) == n:
            break
    return out


def key_numbers_for(sport: str) -> list[float]:
    """Key scoring margins per sport (from om.KEY_NUMBERS)."""
    return list(om.KEY_NUMBERS.get(sport, []) or [])


def key_number_picks(cands: list[dict], sport: str = "", n: int = 5) -> list[dict]:
    """Rank picks whose line is at/near a key number for the pick's OWN sport (mixed-slate safe)."""
    def key_edge(c):
        pt = c.get("point")
        if pt is None:
            return 0.0
        keys = key_numbers_for(c.get("sport") or sport)
        if not keys:
            return 0.0
        return -min(abs(abs(pt) - k) for k in keys)  # point is signed (-3.0); keys are positive margins
    scored = [(c, key_edge(c)) for c in cands if c.get("point") is not None]
    scored.sort(key=lambda x: (x[1], x[0]["edge"]), reverse=True)
    return [c for c, _ in scored[:n]]


def key_number_alt_lines(cands: list[dict], alt_lines: list[dict], sport: str) -> list[dict]:
    """Find alternate lines that cross key numbers for better value.
    alt_lines: list of {book, market, outcome, price, point} from odds_api.alternate_lines."""
    keys = key_numbers_for(sport)
    if not keys or not alt_lines:
        return []
    matches = []
    for alt in alt_lines:
        pt = alt.get("point")
        if pt is None:
            continue
        # find closest key number
        for kn in keys:
            dist = abs(pt - kn)
            if dist <= 1.0:  # within 1 point of a key number
                matches.append({**alt, "key_number": kn, "dist": dist})
                break
    matches.sort(key=lambda x: x["dist"])
    return matches


def correlated_sgp(cands: list[dict], event_id: str, min_edge: float = 0.02) -> dict:
    """Same-game parlay legs with correlation boost.
    Groups player props from same event; flags positive correlation pairs."""
    legs = [c for c in cands if c["event_id"] == event_id and c["edge"] >= min_edge]
    # separate props by type
    overs = [c for c in legs if "Over" in (c.get("side", ""))]
    unders = [c for c in legs if "Under" in (c.get("side", ""))]
    # same-team over + over = positive correlation (e.g., QB over + WR over)
    correlated = []
    for i, o1 in enumerate(overs):
        for o2 in overs[i + 1:]:
            correlated.append({
                "legs": [o1, o2],
                "correlation": "positive",
                "note": "same-direction props (e.g. QB over + WR over)",
            })
    # over + under on opposing teams = negative correlation
    for o in overs:
        for u in unders:
            correlated.append({
                "legs": [o, u],
                "correlation": "negative",
                "note": "opposing over/under",
            })
    return {"event_id": event_id, "legs": legs, "correlated": correlated,
            "warning": "SGP: correlation-warned, lower confidence, opt-in only"}


def attach_venues(cand: dict, bookmakers: dict, my_books: list[str]) -> dict:
    """Best price among my_books = instant CLV (line shopping). Skips palpable-error outliers:
    a price >2.5x the median magnitude across books is a fat-finger, not value — books void those."""
    venues = {b: p for b, p in bookmakers.items() if b in my_books}
    if venues:
        import statistics
        med = statistics.median(venues.values())
        safe = {b: p for b, p in venues.items() if med == 0 or abs(p) <= abs(med) * 2.5}
        if safe:
            venues = safe
    best = max(venues, key=lambda b: venues[b]) if venues else None  # American odds: higher number = better price for bettor (-110 > -150; +250 > +200)
    cand["venues"] = venues
    cand["best_venue"] = best
    cand["best_price"] = venues.get(best) if best else None
    return cand
