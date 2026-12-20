"""Picks output: ranked per config rank_by (win_prob = model win% first, edge = biggest model-vs-market gap).
Venues: best price among my_books (instant line-shop CLV); prizepicks/underdog comparison-only; kalshi market-implied."""
from . import odds_math as om


def reason_for(cand: dict, ctx: dict) -> str:
    """One-line why: every context category that actually fired for this pick. Numbers only."""
    parts = []
    st = cand.get("side_team") or ""
    opp = cand.get("opponent") or ""
    ev_flags = [f for f in ctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f)]
    opp_flags = [f for f in ctx.get("injury_flags", []) if opp and opp in f and not (st and st in f)]
    if opp_flags:
        parts.append("opp out: " + "; ".join(opp_flags[:3]))  # full "Team: Player (POS) Status"
    if ev_flags:
        parts.append("injuries: " + "; ".join(ev_flags[:4]))
    cctx = cand.get("ctx") if isinstance(cand.get("ctx"), dict) else {}
    rd = cctx.get("rest_days")
    if rd == 0:
        parts.append("B2B")
    elif rd is not None and rd >= 2:
        parts.append(f"{rd}d rest")
    dens = cctx.get("density")
    if dens is not None and dens >= 3:
        parts.append(f"{dens}-in-4")
    if cctx.get("form") is not None:
        parts.append(f"L10 {cctx['form']:.0%}")
    if cctx.get("streak"):
        parts.append(f"{'W' if cctx['streak'] > 0 else 'L'}{abs(cctx['streak'])}")
    wx = cctx.get("weather") or {}
    if wx.get("wind_mph", 0) >= 15:
        parts.append(f"wind {wx['wind_mph']}mph")
    if cctx.get("altitude_ft", 0) >= 4000 and cand.get("side_role") == "away":
        parts.append(f"altitude {cctx['altitude_ft']}ft")
    if "total" in str(cand.get("market", "")) and cand.get("sport") == "baseball_mlb":
        _ui = (cand.get("ctx") or {}).get("umpire_impact") or cand.get("umpire_impact")
        if _ui and abs(_ui.get("run_impact") or 0) >= 1.5:
            parts.append(f"ump run impact {_ui['run_impact']:+.1f}")
    lag = ctx.get("steam_lag_min")
    if lag is not None and lag > 0.5:
        parts.append(f"steam lag {lag:.0f}min")  # data-quality note only — the stale-drop gate uses steam_lag_min (config), not this threshold
    if ctx.get("line_moved_for"):
        parts.append(f"line moved {ctx['line_moved_for']:+.1f}")
    if cand.get("stale_odds"):
        stale = cand.get('ctx', {}).get('stale_odds_min', '?')
        parts.append(f"STALE odds ({stale} old)" if isinstance(stale, str) else f"STALE odds ({stale:.0f}min old)")
    news_own = [e[0] for e in ctx.get("news_hits", []) if len(e) >= 2 and e[1] == "out" and e[0] == st]
    news_opp = [e[0] for e in ctx.get("news_hits", []) if len(e) >= 2 and e[1] == "out" and e[0] == opp]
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


def event_summary(cand: dict, ctx: dict) -> str:
    """2-3 sentence rationale for the pick, built only from facts about THIS event:
    the event's own injuries/news (already scoped), rest/schedule, weather, line value."""
    st = cand.get("side_team") or cand["side"]
    opp = cand.get("opponent") or ""
    cctx = cand.get("ctx") if isinstance(cand.get("ctx"), dict) else ctx
    _own = [f for f in cctx.get("injury_flags", []) if st and st in f and (not opp or opp not in f)]
    _oppf = [f for f in cctx.get("injury_flags", []) if opp and opp in f and (not st or st not in f)]
    _both = [f for f in cctx.get("injury_flags", []) if st and st in f and opp and opp in f]
    ev_flags = _own + _both  # own-side flags (incl. flags naming both teams) count for us
    opp_flags = _oppf + _both
    news = cctx.get("event_news", [])
    if not news:
        # fall back to the sport news list scoped to this event's teams (loose word match:
        # headlines say "Boston College" or "Eagles", not the full "Boston College Eagles")
        _teams = [t for t in str(cand.get("event_label") or cand.get("_teams") or "").split(" vs ") if t]
        _words = {w for t in _teams for w in t.split() if len(w) >= 4}
        news = [n for n in (cctx.get("news_items") or [])
                if any(w in (n.get("headline") or n.get("title") or "") for w in _words)]
    sents = []
    _inj_bits = []
    if ev_flags:
        _inj_bits.append(f"our side has {len(ev_flags)} injury flag(s) ({ev_flags[0].split(': ',1)[-1]})")
    if opp_flags:
        _inj_bits.append(f"opponent has {len(opp_flags)} ({opp_flags[0].split(': ',1)[-1]})")
    elif ev_flags:
        _inj_bits.append("opponent is clean")
    if _inj_bits:
        sents.append("; ".join(_inj_bits) + ".")
    elif news:
        sents.append(f"Latest on this matchup: {news[0].get('headline') or news[0].get('title','')[:110]}.")
    _pt = cand.get("point")
    if _pt is not None:
        try:
            _pt = float(_pt)
        except (TypeError, ValueError):
            _pt = None
    if _pt is not None:
        sents.append(f"Taking {st} {cand.get('market')} {_pt:+.1f} at {cand['price']:+.0f}: model win {cand['model_prob']:.0%} vs market {cand['implied']:.0%}, edge {cand['edge']:+.1%}.")
    else:
        sents.append(f"Taking {st} ML at {cand['price']:+.0f}: model win {cand['model_prob']:.0%} vs market {cand['implied']:.0%}, edge {cand['edge']:+.1%}.")
    if not sents:
        sents.append(f"{st} at {cand['price']:+.0f}: model {cand['model_prob']:.0%} vs market {cand['implied']:.0%} (edge {cand['edge']:+.1%}).")
    # matchup context: opponent's external def rating and our form/streak — prefer the
    # candidate's own per-side ctx (totals sides carry side_team=Over, so team_history keyed
    # by team name misses; _side_form/_side_streak are computed per side in score_slate)
    _th = cand.get("team_history") or {}
    _sth = _th.get(st) or {}
    _bits = []
    _opp_dr = (_th.get(opp) or {}).get("def_rating")
    if _opp_dr is not None:
        _src = (_th.get(opp) or {}).get("def_rating_src", "")
        _bits.append(f"opp def {_opp_dr:.2f}" + (f" ({_src})" if _src else ""))
    _sk = _sth.get("streak") or cctx.get("streak")
    if _sk:
        _bits.append(f"{'W' if _sk > 0 else 'L'}{abs(_sk)} streak")
    _form = _sth.get("last10_win_pct")
    if _form is None:
        _form = cctx.get("form")
    if _form is not None:
        _bits.append(f"L10 {_form:.0%}")
    if _bits:
        sents.append("; ".join(_bits) + ".")
    return " ".join(sents[:3])


def key_numbers_for(sport: str) -> list[float]:
    """Key scoring margins per sport (from om.KEY_NUMBERS)."""
    return list(om.KEY_NUMBERS.get(sport, []) or [])


def key_number_picks(cands: list[dict], sport: str = "", n: int = 5) -> list[dict]:
    """Rank picks whose line is at/near a key number for the pick's OWN sport (mixed-slate safe)."""
    def key_edge(c):
        pt = c.get("point")
        if pt is None:
            return 0.0
        try:
            pt = float(pt)
        except (TypeError, ValueError):
            return 0.0  # non-numeric point (e.g. string from fallback source) — not key-number eligible
        # 2026-12-11: totals use the TOTALS_KEYS ladder (NFL 51/37..., soccer 2.5/3.5), NOT the
        # spread-margin KEY_NUMBERS — a total of 44.5 can never be near margin 3/7, so the old
        # code silently scored every totals candidate 0. Branch on market.
        _mkt = (c.get("market_key") or c.get("market") or "")
        keys = om.totals_keys_for(c.get("sport") or sport) if _mkt in ("totals", "team_totals", "alternate_totals") else key_numbers_for(c.get("sport") or sport)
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
    if not alt_lines:
        return []
    # 2026-12-10 (trap): alt-line juice trap — buying hooks is systematically overpriced.
    # Only keep alts on main lines / half-points that ALSO cross a key number (the one
    # exception with measured CLV value); everything else is dropped.
    def _pt_float(pt):
        try:
            return float(pt)
        except (TypeError, ValueError):
            return None
    base_pts = {abs(_pt_float(c.get("point"))) for c in cands if _pt_float(c.get("point")) is not None}
    def _main_or_half(pt):
        ap = _pt_float(pt)
        if ap is None:
            return False
        return any(abs(ap - b) < 0.01 for b in base_pts) or (ap * 2) == int(ap * 2)  # half-point grid
    alt_lines = [a for a in alt_lines if _pt_float(a.get("point")) is not None and _main_or_half(a["point"])]
    if not keys:
        return []
    matches = []
    for alt in alt_lines:
        pt = _pt_float(alt.get("point"))
        if pt is None:
            continue
        # find closest key number
        for kn in keys:
            dist = abs(abs(pt) - kn)  # point is signed (-3.0); keys are positive margins
            if dist <= 1.0:  # within 1 point of a key number
                matches.append({**alt, "key_number": kn, "dist": dist})
                break
    matches.sort(key=lambda x: x["dist"])
    return matches


def attach_venues(cand: dict, bookmakers: dict, my_books: list[str]) -> dict:
    """Best price among my_books = instant CLV (line shopping). Skips palpable-error outliers:
    a price >2.5x the median magnitude across books is a fat-finger, not value — books void those.
    Also filters stale lines (5+pp off my_books median in implied-prob space)."""
    from statscout.engine import odds_math as om
    
    # Filter to my_books first
    venues = {b: p for b, p in bookmakers.items() if b in my_books and p is not None}
    
    # Apply stale-line filter (5pp threshold in implied-prob space)
    if len(venues) >= 3:
        filtered, stale = om.filter_stale_lines(
            venues, my_books, 
            threshold_pp=om.STALE_LINE_THRESHOLD_PP,
            min_survivors=2
        )
        if stale:
            cand["stale_books"] = list(stale.keys())
        venues = filtered
    
    # Palpable-error guard: price >2.5x median magnitude = fat-finger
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
    cand["top3_books"] = sorted(venues.items(), key=lambda kv: kv[1], reverse=True)  # all my_books, best first (only ~7 books, stays one line)
    # 2026-12-10 (swarm wave-3 #1): best-book DISPERSION as a confidence weight — the gap between
    # the best price and the consensus (median) in implied-prob space is pure execution edge
    # (Gambeta 34,345 matches: worst->best price moves blind return -4.0% -> -0.6%; prop price
    # dispersion is widest — 69% of shared props priced differently across books). Larger gap =
    # softer consensus = more trustworthy that our model sees something the market doesn't.
    if venues and best is not None:
        import statistics as _st
        _med_p = _st.median(venues.values())
        cand["best_book_dispersion"] = round(abs(om.breakeven_pct(venues[best]) - om.breakeven_pct(_med_p)), 4)
    else:
        cand["best_book_dispersion"] = 0.0
    # 2026-12-09 (swarm arb filter): if the best prices across ALL books on both sides of this
    # market sum to < 1 in devigged space, an arb window exists — at least one book is mispriced and
    # any "edge" computed off it is suspect. Flag, don't silently ship. (cand carries the opp side's
    # best price via opp_prices when the caller passed a 2-way market.)
    _opp = cand.get("opp_prices") or {}
    if _opp and venues:
        try:
            _best_a = om.breakeven_pct(venues[best])           # our side, best across my books
            _best_b = min(om.breakeven_pct(p) for p in _opp.values())  # opp side, best across all books
            if _best_a + _best_b > 1.0:  # no-vig sum > 1 means raw sum < 1 => arb exists
                cand["arb_flag"] = True
        except Exception:
            pass
    return cand


def build_parlays(pool: list[dict], max_legs: int = 3, top_n: int = 5, min_prob: float = 0.25, max_leg_edge: float | None = None, max_parlay_edge: float | None = None, min_leg_prob: float | None = None, max_leg_prob: float | None = None) -> list[dict]:
    """Build same- and cross-game parlays from a pool of already-filtered picks/props.
    pool items need: event_id, sport, side, price, model_prob (the market's own probability),
    market, event_label, point. Cross-game legs: parlay win prob = product of leg probs.
    Same-game legs: SGP correlation haircut applies (probability AND payout). LIVE in-play
    legs are always skipped (in-play lines move between selection and placement) — the
    picks themselves still ship solo. Ranked by parlay model_prob (highest first), top_n."""
    import itertools
    legs_by_event = {}
    for c in pool:
        if c.get("live"):
            continue  # no live legs in parlays, from any caller
        mp = c.get("model_prob", 0.5)
        if min_leg_prob is not None and mp < min_leg_prob:
            continue  # weak leg — old parlays shipped 0.25-prob legs and went 0W-16L
        if max_leg_prob is not None and mp > max_leg_prob:
            continue  # overconfident leg (mp>0.85 tail = 0W-9L in ledger)
        legs_by_event.setdefault(c["event_id"], []).append(c)
    legs = []
    for ev, cs in legs_by_event.items():
        for c in sorted(cs, key=lambda x: x.get("model_prob", 0.0), reverse=True)[:2]:
            legs.append(c)
    legs = sorted(legs, key=lambda c: c.get("model_prob", 0.0), reverse=True)[:12]
    out = []
    for k in range(2, min(max_legs, len(legs)) + 1):
        for combo in itertools.combinations(legs, k):
            events = {c["event_id"] for c in combo}
            same_game = len(events) < len(combo)
            if same_game:
                continue  # duplicate-event (SGP) legs are never shipped as parlays — correlation too high to price
            # 2026-12-04: repeated (sport, market) legs are blocked — 22 of the 29 losing parlays
            # carried two same-sport totals legs (incl. Under+Over on different games), whose
            # outcomes share slate-wide pace/injury runs the 0.97 same-sport haircut doesn't price.
            # Cross-sport same-market pairs (e.g. nba h2h + nhl h2h) share nothing and still build.
            if len({(c.get("sport", ""), c.get("market", "")) for c in combo}) < len(combo):
                continue
            p = 1.0
            for c in combo:
                p *= max(0.01, min(0.99, c.get("model_prob", 0.5)))
            # (same_game combos are skipped above, so no SGP haircut branch is reachable here)
            # same-sport legs are correlated too (league-wide pace/injury runs) — mild haircut per extra same-sport leg
            from collections import Counter as _Counter
            _sport_counts = _Counter(c.get("sport", "") for c in combo)
            for _n in _sport_counts.values():
                if _n > 1:
                    p *= 0.97 ** (_n - 1)
            prices = [c.get("best_price") or c["price"] for c in combo]
            payout = om.parlay_odds(prices)  # same_game always False here — combos with duplicate event_id are skipped at :232-233
            out.append({
                "legs": list(combo),
                "events": events,
                "same_game": same_game,
                "model_prob": p,
                "payout_decimal": payout,
                "ev": p * payout - 1.0,  # expected value per unit — ranking key
                "label": " + ".join(f"{c['side']} ({c.get('market','')})" for c in combo),
                "sports": sorted({c.get("sport", "") for c in combo}),
            })
    out = [p for p in out if p["model_prob"] >= min_prob]  # combined-prob floor; short/empty list is fine — never padded
    if max_leg_edge is not None:
        # no overconfident legs: a leg with edge>max_leg_edge is the model misreading the line
        # (ledger: edge>=0.20 went 32-40% win), and its inflated prob poisons the parlay product
        out = [p for p in out if all(c.get("edge", 0.0) <= max_leg_edge for c in p["legs"])]
    if max_parlay_edge is not None:
        out = [p for p in out if (p["model_prob"] - (1.0 / p["payout_decimal"])) <= max_parlay_edge]
    out.sort(key=lambda x: (x["model_prob"], x["ev"]), reverse=True)  # rank by win% (model_prob), tie-break edge (EV)
    return out[:top_n]
