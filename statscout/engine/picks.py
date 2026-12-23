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


def _describe_edge(mp: float, implied: float) -> str:
    gap = mp - implied
    if gap >= 0.10:
        return "a big gap between what our model sees and what the market is pricing"
    if gap >= 0.05:
        return "a clear gap between our model and the market price"
    if gap >= 0.02:
        return "a modest edge versus the market"
    return "our model agrees with the market price"


def event_summary(cand: dict, ctx: dict) -> str:
    """2-3 sentences of plain-language rationale for the pick, using only facts
    about this event: injuries, rest, weather, opponent defense, player stats,
    public betting, line movement, and the model-vs-market gap. Written for
    someone who doesn't know betting shorthand."""
    st = cand.get("side_team") or cand.get("side") or ""
    opp = cand.get("opponent") or ""
    cctx = cand.get("ctx") if isinstance(cand.get("ctx"), dict) else ctx or {}
    _pp = str(cand.get("prop_player") or "")
    _pt = cand.get("point")
    try:
        _pt = float(_pt) if _pt is not None else None
    except (TypeError, ValueError):
        _pt = None
    market = cand.get("market", "")
    price = cand.get("price")
    mp = cand.get("model_prob", 0.5)
    implied = cand.get("implied", 0.5)
    edge = cand.get("edge", 0.0)
    sents = []
    _is_prop = bool(_pp) and market.startswith("player_")

    # --- 1. Player prop context: season avg vs line, usage, minutes, last-5 ---
    if _is_prop:
        _avg = cand.get("_pp_avg")
        _min = cand.get("_pp_min")
        _usg = cand.get("_pp_usage")
        _l5 = cand.get("_pp_last5") or {}
        _sk = cand.get("_pp_stat_key") or stat_key_for(market)
        _l5games = _l5.get("games") if isinstance(_l5, dict) else None
        _l5stat = _l5.get(_sk) if isinstance(_l5, dict) else None
        bits = []
        if _avg is not None and _pt is not None:
            bits.append(f"{_pp} averages {_avg:.1f} this season against a {_pt:g} line")
        if _l5games and _l5games >= 3 and _l5stat is not None:
            bits.append(f"he's at {_l5stat:.1f} per game over his last {_l5games}")
        if _usg is not None and _sk in ("PTS", "REB", "AST"):
            bits.append(f"with a {_usg:.0%} usage rate")
        if _min is not None and _sk in ("PTS", "REB", "AST", "REC", "SHOTS", "RUSH_YDS", "REC_YDS"):
            bits.append(f"and {_min:.0f} minutes per game")
        if bits:
            sents.append(_pp + ": " + "; ".join(bits) + ".")

    # --- 2. Opponent injuries / news (why this side looks good) ---
    _opp_flags = [
        f for f in cctx.get("injury_flags", [])
        if opp and opp in f and not (st and st in f)
    ]
    own_flags = [
        f for f in cctx.get("injury_flags", [])
        if st and st in f and not (opp and opp in f)
    ]
    if _opp_flags:
        _top = _opp_flags[0].split(": ", 1)[-1] if _opp_flags else ""
        sents.append(f"{opp} is missing {_top}, which opens the door for {st}.")
    if own_flags:
        _top = own_flags[0].split(": ", 1)[-1] if own_flags else ""
        sents.append(f"{st} is also dealing with {_top}, which tempers the upside.")

    # --- 3. Rest / schedule / fatigue ---
    rd = cctx.get("rest_days")
    if rd == 0:
        sents.append(f"{st} is playing on a back-to-back with no rest.")
    elif rd is not None and rd >= 3:
        sents.append(f"{st} has had {rd} days off — they should have fresher legs.")
    odens = cctx.get("opp_density")
    if odens is not None and odens >= 3:
        sents.append(f"{opp} is in the middle of a busy stretch ({odens} games in 4 days).")

    # --- 4. Weather ---
    wx = cctx.get("weather") or {}
    wind = wx.get("wind_mph")
    if wind is not None and wind >= 15:
        sents.append(f"Expect windy conditions ({wind:.0f} mph), which tends to suppress passing and kicking.")
    gust = wx.get("wind_gust")
    if gust is not None and wind is not None and (gust - wind) >= 8:
        sents.append(f"Wind gusts up to {gust:.0f} mph could make snaps and fumbles erratic.")
    temp = wx.get("temp")
    if temp is not None and temp < 32:
        sents.append(f"Temperatures below freezing ({temp:.0f}°F) usually shrink ball movement.")

    # --- 5. Matchup context ---
    _opp_dr = cand.get("_opp_def_rating")
    if _opp_dr is not None:
        if _opp_dr >= 1.05:
            sents.append(f"{opp} has a weak defense this season, which plays into {st}'s hands.")
        elif _opp_dr <= 0.95:
            sents.append(f"{opp} plays solid defense, so this won't be easy for {st}.")
    _form = cand.get("_side_form") or cctx.get("form")
    if _form is not None:
        sents.append(f"{st} has won {_form:.0%} of their last 10 games.")
    _sk = cand.get("_side_streak") or cctx.get("streak")
    if _sk:
        sents.append(f"They're on a {'winning' if _sk > 0 else 'losing'} streak of {abs(_sk)}.")

    # --- 6. Public betting / line movement ---
    tp = cand.get("_ticket_pct")
    hp = cand.get("_handle_pct")
    if tp is not None and hp is not None and abs(hp - tp) >= 15:
        if hp > tp:
            sents.append(f"Most of the money is on the other side even though {tp:.0f}% of bets are on {st} — sharp money disagrees with the crowd.")
        else:
            sents.append(f"Most bets are on {st} ({tp:.0f}%), but the bigger money is elsewhere ({hp:.0f}% of the handle).")
    lc = cand.get("_line_change")
    if lc is not None and abs(lc) >= 1:
        sents.append(f"The line has moved {lc:+.1f} since it opened.")

    # --- 7. Core model vs market line (always last so it lands) ---
    sents.append(f"Our model gives {st} a {mp:.0%} chance here versus {implied:.0%} implied by the odds — {_describe_edge(mp, implied)}, an edge of {edge:+.0%}.")

    return " ".join(sents[:3])

    # --- 5. Matchup context ---
    _opp_dr = cand.get("_opp_def_rating")
    if _opp_dr is not None:
        if _opp_dr >= 1.05:
            sents.append(f"{opp} has a weak defense this season, which plays into {st}'s hands.")
        elif _opp_dr <= 0.95:
            sents.append(f"{opp} plays solid defense, so this won't be easy for {st}.")
    _form = cand.get("_side_form") or cctx.get("form")
    if _form is not None:
        sents.append(f"{st} has won {_form:.0%} of their last 10 games.")
    _sk = cand.get("_side_streak") or cctx.get("streak")
    if _sk:
        sents.append(f"They're on a {'winning' if _sk > 0 else 'losing'} streak of {abs(_sk)}.")

    # --- 6. Public betting / line movement ---
    tp = cand.get("_ticket_pct")
    hp = cand.get("_handle_pct")
    if tp is not None and hp is not None and abs(hp - tp) >= 15:
        if hp > tp:
            sents.append(f"Most of the money is on the other side even though {tp:.0f}% of bets are on {st} — sharp money disagrees with the crowd.")
        else:
            sents.append(f"Most bets are on {st} ({tp:.0f}%), but the bigger money is elsewhere ({hp:.0f}% of the handle).")
    lc = cand.get("_line_change")
    if lc is not None and abs(lc) >= 1:
        sents.append(f"The line has moved {lc:+.1f} since it opened.")

    # --- 7. Core model vs market line (always last so it lands) ---
    sents.append(f"Our model gives {st} a {mp:.0%} chance here versus {implied:.0%} implied by the odds — {_describe_edge(mp, implied)}, an edge of {edge:+.0%}.")

    return " ".join(sents[:3])


def stat_key_for(market: str) -> str:
    """Map a player_* market key to its stat abbreviation for last5 lookup."""
    base = market.replace("prop_", "player_")
    return {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
            "player_total_points": "PTS", "player_total_rebounds": "REB", "player_total_assists": "AST",
            "player_receptions": "REC", "player_touchdowns": "TD", "player_anytime_td": "TD",
            "player_first_td": "TD", "player_rushing_yards": "RUSH_YDS", "player_receiving_yards": "REC_YDS",
            "player_passing_yards": "PASS_YDS", "player_passing_tds": "TD", "player_completions": "COMP",
            "player_rush_attempts": "RUSH_ATT", "player_shots_on_goal": "SHOTS", "player_goals": "GOALS",
            "player_saves": "SAVES", "player_threes_made": "3PM", "player_steals": "STL", "player_blocks": "BLK",
            "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR", "player_points_assists": "PA",
            "player_hits": "HITS", "player_total_bases": "TB", "player_home_runs": "HR",
            "player_runs_rbis": "RBI", "player_strikeouts": "K",
            "batter_hits_runs_rbis": "HITS", "pitcher_strikeouts": "K",
            "player_batting_average": "AVG", "batter_batting_average": "AVG",
            "player_goal_scorer_anytime": "SOCCER_GOALS", "player_first_goal_scorer": "SOCCER_GOALS",
            "player_shots": "SHOTS", "player_shots_on_target": "SOT",
            "player_fouls": "FOULS", "player_to_receive_card": "CARDS",
            "points": "PTS", "rebounds": "REB", "assists": "AST", "receptions": "REC"}.get(base, "")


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


def build_parlays(pool: list[dict], max_legs: int = 2, top_n: int = 3, min_prob: float = 0.40, max_leg_edge: float | None = None, max_parlay_edge: float | None = None, min_leg_prob: float | None = None, max_leg_prob: float | None = None) -> list[dict]:
    """Build cross-game parlays from distinct events only (replaces same-game SGPs here).
    
    Research: parlays are mathematically toxic — vig compounds multiplicatively. A 2-leg
    parlay at -110 each carries ~4.7% vig vs 4.5% for singles; a 3-leg SGP can carry
    10-15% effective vig. Shipped parlays:
    
    - Distinct events ONLY (no two legs from the same event — no same-game parlays here;
      SGPs are built by engine/sgp_engine.SGPEngine instead)
    - Max `max_legs` legs (default 2)
    - Joint edge > 15% after correlation haircut
    - Combined win prob >= min_prob
    
    pool items need: event_id, sport, side, price, model_prob, market, event_label.
    LIVE in-play legs are always skipped. Correlation haircut: 0.97 when all legs share
    one sport (positively-correlated same-sport exposure), 1.0 across sports (no haircut).
    """
    import itertools
    # Best leg per event (one leg per event keeps parlays distinct-event)
    best_per_event = {}
    for c in pool:
        if c.get("live"):
            continue  # no live legs in parlays
        mp = c.get("model_prob", 0.5)
        if min_leg_prob is not None and mp < min_leg_prob:
            continue
        if max_leg_prob is not None and mp > max_leg_prob:
            continue
        eid = c.get("event_id")
        cur = best_per_event.get(eid)
        if cur is None or mp > cur.get("model_prob", 0.5):
            best_per_event[eid] = c

    events = list(best_per_event.values())
    out = []
    for r in range(2, min(max_legs, len(events)) + 1):
        for combo in itertools.combinations(events, r):
            eids = {c.get("event_id") for c in combo}
            if len(eids) != r:  # guard: distinct events only
                continue
            prices = []
            same_sport = True
            sport0 = combo[0].get("sport")
            p_joint = 1.0
            for c in combo:
                p = max(0.01, min(0.99, c.get("model_prob", 0.5)))
                p_joint *= p
                prices.append(c.get("best_price") or c["price"])
                if c.get("sport") != sport0:
                    same_sport = False
            if same_sport:
                p_joint *= 0.97  # same-sport correlation haircut
            payout = om.parlay_odds(prices)
            parlay_edge = p_joint * payout - 1.0
            if parlay_edge <= 0.15:
                continue
            if p_joint < min_prob:
                continue
            out.append({
                "legs": list(combo),
                "events": eids,
                "same_game": False,
                "model_prob": p_joint,
                "payout_decimal": payout,
                "ev": parlay_edge,
                "label": " + ".join(f"{c['side']} ({c.get('market','')})" for c in combo),
                "sports": [c.get("sport", "") for c in combo],
                "correlation_type": "same_sport" if same_sport else "cross_sport",
            })
    out.sort(key=lambda x: x["ev"], reverse=True)
    return out[:top_n]


def _leg_facts(c: dict) -> tuple[str, str, str, float]:
    """Return (side, team, market_label, model_prob) for one leg, with safe defaults."""
    side = c.get("side") or c.get("side_team") or "this side"
    team = c.get("side_team") or side
    mkt = c.get("market", "h2h")
    mkt_label = "ML" if mkt == "h2h" else mkt
    pt = c.get("point")
    pt_txt = f" {pt:+.1f}" if pt is not None else ""
    mp = c.get("model_prob", 0.5)
    return f"{side}{pt_txt} ({mkt_label})", team, mkt_label, mp


def parlay_summary(parlay: dict) -> str:
    """Plain-language 2-3 sentence rationale for a cross-game parlay, using facts
    from every leg: injuries/rest, weather, opponent defense, form, public betting,
    line movement — plus combined win probability vs payout and correlation note."""
    legs = parlay.get("legs", [])
    if not legs:
        return ""
    mp = parlay.get("model_prob", 0.5)
    payout = parlay.get("payout_decimal", 0.0)
    edge = parlay.get("edge", 0.0)
    sports = {l.get("sport") for l in legs}
    same_sport = parlay.get("same_game") is False and len(sports) == 1
    sents = []

    # --- 1. Core: combined probability vs payout (always lands first) ---
    leg_list = "; ".join(_leg_facts(c)[0] for c in legs[:3])
    sents.append(
        f"Parlay: {leg_list}. Our model puts the combined chance at {mp:.0%}, "
        f"paying {payout:.2f}x — {edge:+.0%} edge versus the market price."
    )

    # --- 2. Per-leg context: injuries, rest, weather, opponent defense, form ---
    for c in legs[:3]:
        team = c.get("side_team") or c.get("side") or ""
        opp = c.get("opponent") or ""
        cctx = c.get("ctx") if isinstance(c.get("ctx"), dict) else {}
        _opp_flags = [f for f in cctx.get("injury_flags", [])
                      if opp and opp in f and not (team and team in f)]
        if _opp_flags:
            _top = _opp_flags[0].split(": ", 1)[-1]
            sents.append(f"{opp} is missing {_top}, which helps {team}.")
        rd = cctx.get("rest_days")
        if rd == 0:
            sents.append(f"{team} is on a back-to-back with no rest.")
        elif rd is not None and rd >= 3:
            sents.append(f"{team} has had {rd} days off — fresher legs.")
        wx = cctx.get("weather") or {}
        if wx.get("wind_mph", 0) >= 15:
            sents.append(f"Windy conditions ({wx['wind_mph']:.0f} mph) for {team}'s game — that suppresses passing and kicking.")
        _opp_dr = c.get("_opp_def_rating")
        if _opp_dr is not None and _opp_dr >= 1.05:
            sents.append(f"{opp} has a weak defense this season, which plays into {team}'s hands.")
        _form = c.get("_side_form") or cctx.get("form")
        if _form is not None:
            sents.append(f"{team} has won {_form:.0%} of their last 10 games.")

    # --- 3. Correlation / sport note ---
    if same_sport:
        sents.append("All legs are from the same sport, so they move together — we haircut the probability for that correlation.")
    elif len(sports) > 1:
        sents.append(f"Legs span {len(sports)} different sports, so they don't lean on each other.")

    return " ".join(sents[:3])


def sgp_summary(sgp: dict) -> str:
    """Plain-language 2-3 sentence rationale for a same-game parlay, using facts
    about the single event: player stats vs line, opponent defense, game total,
    injuries, rest — plus combined win probability vs payout."""
    legs = sgp.get("legs", [])
    if not legs:
        return ""
    mp = sgp.get("joint_prob") or sgp.get("model_prob", 0.5)
    payout = sgp.get("best_price") or sgp.get("payout_decimal") or 0.0
    edge = sgp.get("edge", 0.0)
    sents = []

    # --- 1. Core: combined probability vs payout (always lands) ---
    leg_list = "; ".join(
        f"{l.get('side') or l.get('player') or 'leg'} {l.get('market','')}"
        + (f" {l.get('point'):+.1f}" if l.get("point") is not None else "")
        for l in legs[:3]
    )
    sents.append(
        f"Same-game parlay: {leg_list}. Combined model probability {mp:.0%} "
        f"at a {payout:.2f}x payout — {edge:+.0%} edge."
    )

    # --- 2. Player prop legs: season avg vs line, usage, minutes (one fact max) ---
    for leg in legs[:2]:
        player = leg.get("player") or leg.get("side") or ""
        avg = leg.get("avg") or leg.get("_pp_avg")
        pt = leg.get("point")
        if player and pt is not None and avg is not None:
            usage = leg.get("usage") or leg.get("_pp_usage")
            mins = leg.get("mins") or leg.get("_pp_min")
            bits = [f"{player} averages {avg:.1f} this season against a {pt:g} line"]
            if usage is not None:
                bits.append(f"usage rate {usage:.0%}")
            if mins is not None:
                bits.append(f"{mins:.0f} minutes per game")
            sents.append("; ".join(bits) + ".")
            break  # one player fact is enough alongside the core line

    # --- 3. Matchup context: injuries, rest, game total ---
    cctx = sgp.get("ctx") if isinstance(sgp.get("ctx"), dict) else {}
    opp_flags = [f for f in cctx.get("injury_flags", [])]
    if opp_flags:
        _top = opp_flags[0].split(": ", 1)[-1]
        sents.append(f"Key injury note: {_top}.")
    rd = cctx.get("rest_days")
    if rd == 0:
        sents.append("Both sides are on a back-to-back with no rest — fatigue is a factor.")
    elif rd is not None and rd >= 3:
        sents.append(f"{rd} days off — should have fresher legs.")
    gt = cctx.get("game_total")
    if gt is not None:
        sents.append(f"The game total is set at {gt:g}.")

    return " ".join(sents[:3])