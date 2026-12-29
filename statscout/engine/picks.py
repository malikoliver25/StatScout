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
    # form/LAST-10 and streak removed: past results don't predict future outcomes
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


def _norm_name(s) -> str:
    return " ".join(str(s or "").lower().replace(".", "").replace(",", "").split())


def _same_team(a, b) -> bool:
    na, nb = _norm_name(a), _norm_name(b)
    return bool(na and nb and (na == nb or na in nb or nb in na))


def _fmt_num(v, nd=1):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


_STAT_LABELS = {
    "PTS": "points", "REB": "rebounds", "AST": "assists", "PRA": "points, rebounds and assists",
    "PR": "points and rebounds", "PA": "points and assists", "REC": "receptions",
    "RUSH_YDS": "rushing yards", "REC_YDS": "receiving yards", "PASS_YDS": "passing yards",
    "COMP": "completions", "TD": "touchdowns", "3PM": "three-pointers made",
    "STL": "steals", "BLK": "blocks", "SHOTS": "shots", "SOT": "shots on target",
    "GOALS": "goals", "SOCCER_GOALS": "goals", "SAVES": "saves", "HITS": "hits", "K": "strikeouts",
    "RUSH_ATT": "rushing attempts", "MIN": "minutes",
}


def _core_sentence(cand: dict) -> str:
    """Plain-language closing line: our estimate vs the odds, no betting shorthand."""
    mp = cand.get("model_prob", 0.5) or 0.5
    implied = cand.get("implied", 0.5) or 0.5
    market = str(cand.get("market", "") or "")
    player = str(cand.get("prop_player") or cand.get("_pp_player") or "")
    is_prop = bool(player) and (market.startswith("player_") or bool(cand.get("_pp_player")))
    pt = cand.get("point")
    try:
        pt = float(pt) if pt is not None else None
    except (TypeError, ValueError):
        pt = None
    if is_prop:
        side_word = str(cand.get("side") or cand.get("prop_side") or "").lower()
        direction = "under" if "under" in side_word else "over"
        who = player
        what = f"to go {direction} {pt:g}" if pt is not None else f"to go {direction}"
    elif "spread" in market:
        who = cand.get("side_team") or cand.get("side") or "this team"
        what = f"to cover {pt:+.1f}" if pt is not None else "to cover the spread"
    elif "total" in market:
        who = "the over" if str(cand.get("side", "")).lower().startswith("over") else "the under"
        what = f"to land" if pt is None else f"to land over {pt:g}" if who == "the over" else f"to land under {pt:g}"
    else:
        who = cand.get("side_team") or cand.get("side") or "this team"
        what = "to win"
    return (f"Our research puts {who} at {mp:.0%} {what}, while the odds price it "
            f"closer to {implied:.0%} — that gap is why we like this side.")


def summary_facts(cand: dict, ctx: dict) -> list[str]:
    """Ordered plain-language facts about ONE pick, strongest first.

    Categories: player season/last-5 stats, opponent + teammate injuries, fresh
    ESPN news, rest, weather, opponent defense, line movement, public betting,
    team form. Event-attributed facts are suppressed when the prop's team/event
    could not be verified (prop_team unknown or event_verified is False) rather
    than guessed. Numbers only — callers turn these into prose (deterministic
    template here, or llm.summarize_facts with this list as ground truth)."""
    cctx = cand.get("ctx") if isinstance(cand.get("ctx"), dict) else (ctx or {})
    market = str(cand.get("market", "") or "")
    sport = str(cand.get("sport", "") or "")
    player = str(cand.get("prop_player") or cand.get("_pp_player") or "")
    is_prop = bool(player) and market.startswith("player_")
    if not is_prop and cand.get("_pp_player"):
        is_prop = True
    player_team = str(cand.get("_prop_team") or cand.get("prop_team") or "")
    side_team = str(cand.get("side_team") or "")
    team_label = player_team if is_prop else side_team
    opponent = str(cand.get("opponent") or cand.get("_opponent_name") or "")
    if is_prop and not player_team:
        opponent = ""  # unverified identity: never attribute opponent facts
    event_ok = cand.get("event_verified", True) is not False
    subject = player if is_prop else (team_label or "this team")
    try:
        pt = float(cand.get("point")) if cand.get("point") is not None else None
    except (TypeError, ValueError):
        pt = None
    under = "under" in str(cand.get("side") or cand.get("prop_side") or "").lower()

    scored = []  # (priority, text)

    # --- 1. Player prop stats: season avg always; last-5 only when it diverges from
    # season (>=15%); hit-rate from whichever window (last-5 vs up-to-10 log) departs
    # furthest from a coin flip, larger sample wins ties. Windows beyond ~10 are the
    # season average itself — no 30/60-game boxscore walks in the daily run. ---
    if is_prop:
        _avg = cand.get("_pp_avg")
        _l5 = cand.get("_pp_last5") or {}
        _sk = cand.get("_pp_stat_key") or stat_key_for(market)
        _label = _STAT_LABELS.get(_sk, _sk.lower() if _sk else "that number")
        bits = []
        if _avg is not None and pt is not None:
            if under:
                bits.append(f"{player} averages {_fmt_num(_avg)} {_label} a game — under {pt:g} is the play if he trends below that.")
            else:
                bits.append(f"{player} averages {_fmt_num(_avg)} {_label} a game — over {pt:g} is the play if he keeps that pace.")
        _l5games = _l5.get("games") if isinstance(_l5, dict) else None
        _l5stat = _l5.get(_sk) if isinstance(_l5, dict) else None
        _show_l5 = bool(_l5games and _l5games >= 3 and _l5stat is not None and (
            _avg is None or not float(_avg) or abs(float(_l5stat) - float(_avg)) / max(abs(float(_avg)), 1e-9) >= 0.15))
        if _show_l5:
            if under:
                bits.append(f"he's at {_fmt_num(_l5stat)} a game over the last {_l5games}, trending under the line.")
            else:
                bits.append(f"he's at {_fmt_num(_l5stat)} a game over the last {_l5games}, trending over the line.")
        _log = [v for v in (cand.get("_pp_log") or []) if isinstance(v, (int, float))]
        if pt is not None and len(_log) >= 3:
            def _rate(_vals):
                return sum(1 for v in _vals if (v < pt if under else v >= pt)) / len(_vals)
            _cands = [(abs(_rate(_log) - 0.5), len(_log), _log)]
            if len(_log) >= 5:
                _cands.append((abs(_rate(_log[:5]) - 0.5), 5, _log[:5]))
            _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _best = _cands[0][2]
            _hits = sum(1 for v in _best if (v < pt if under else v >= pt))
            _word = "stayed under" if under else "cleared"
            bits.append(f"{player} has {_word} this line in {_hits} of the last {len(_best)} games")
        if bits:
            scored.append((1, "; ".join(bits) + "."))
        if sport.startswith("basketball"):
            _usg = cand.get("_pp_usage")
            if _usg is not None and _sk in ("PTS", "REB", "AST", "PRA", "PR", "PA"):
                scored.append((6, f"{player} handles {_usg:.0%} of the team's shots when on the floor."))
            _min = cand.get("_pp_min")
            if _min is not None:
                scored.append((7, f"{player} plays about {_min:.0f} minutes a game."))

    if event_ok:
        # --- 2. Injuries: opponent out helps us; own-team out tempers/matters ---
        _flags = cctx.get("injury_flags") or ctx.get("injury_flags") or []
        _rank = {"out": 3, "doubtful": 2, "questionable": 1, "day-to-day": 1, "day to day": 1, "game time decision": 1}
        _opp_best = _own_best = None  # (rank, who)
        import re as _re
        for _f in _flags:
            _fs = str(_f)
            _team_part, _, _rest = _fs.partition(": ")
            _low = _rest.lower()
            _r = next((v for k, v in _rank.items() if k in _low), 0)
            if not _r:
                continue
            _who = _re.sub(r"\s+(Out|Doubtful|Questionable|Day-To-Day|Day to Day|Game Time Decision|IR|Suspension).*$", "", _rest, flags=_re.I).strip()
            _who = _re.sub(r"\s*@.*$", "", _who).strip()
            if not _who:
                continue
            if opponent and _same_team(_team_part, opponent):
                if _opp_best is None or _r > _opp_best[0]:
                    _opp_best = (_r, _who)
            elif team_label and _same_team(_team_part, team_label):
                if _own_best is None or _r > _own_best[0]:
                    _own_best = (_r, _who)
        if _opp_best and opponent:
            if not under:
                scored.append((2, f"{opponent} will be without {_opp_best[1]}, which should open up chances for {subject}."))
            else:
                # Opponent injury for UNDER pick: frame directionally — missing player weakens their team,
                # which reduces scoring chances for our side.
                scored.append((2, f"{opponent} will be without {_opp_best[1]} — fewer scoring chances for them means less to work with for {subject}."))
        elif _own_best and team_label:
            if is_prop:
                if under:
                    scored.append((3, f"{team_label} are also without {_own_best[1]}, meaning fewer created looks — supports staying under {pt:g}."))
                else:
                    scored.append((3, f"{team_label} are also without {_own_best[1]}, so {player} could see more usage."))
            else:
                scored.append((3, f"{team_label} are dealing with {_own_best[1]} being out, which tempers the case a little."))

        # --- 3. Fresh ESPN/news hits not already covered by injury flags ---
        _nh = cctx.get("news_hits") or []
        _coach = next((e for e in _nh if len(e) >= 2 and e[1] == "coach_change"
                       and (team_label and _same_team(e[0], team_label))), None)
        if _coach:
            scored.append((5, f"{_coach[0]} recently changed coaches, which can make this game less predictable."))

        # --- 4. Rest / schedule differential ---
        _rd = cand.get("_side_rest_days")
        if _rd is None:
            _rd = cctx.get("rest_days")
        _ord = cand.get("_opp_rest_days")
        if team_label and _rd is not None:
            if _rd == 0 and _ord is not None and _ord >= 2:
                scored.append((3, f"{team_label} are on a back-to-back with no rest while {opponent or 'the other side'} have had {_ord} days off — tired legs are a concern."))
            elif _rd == 0:
                scored.append((3, f"{team_label} played yesterday and are on a back-to-back with no rest."))
            elif _rd >= 3:
                scored.append((4, f"{team_label} have had {_rd} days off, so they should be the fresher side here."))

        # --- 5. Opponent defense ---
        _dr = cand.get("_opp_def_rating")
        if opponent and _dr is not None:
            if _dr >= 1.05:
                scored.append((4, f"{opponent} defend poorly this season — they give up more than a typical team, a matchup {subject} can exploit."))
            elif _dr <= 0.95:
                scored.append((5, f"{opponent} defend well above average, so chances will be harder to earn."))
            elif sport.startswith("basketball") and cand.get("_opp_pts_against") is not None:
                scored.append((6, f"{opponent} allow about {float(cand['_opp_pts_against']):.0f} points a game."))

        # --- 6. Line movement ---
        _ep = cand.get("_espn_prob")
        if _ep is not None and abs(float(_ep) - 0.5) >= 0.04:
            if float(_ep) > 0.5:
                scored.append((5, f"Sharper books have moved this line toward {subject} since it opened."))
            else:
                scored.append((6, f"Sharper books have moved this line away from {subject} since it opened."))
        else:
            _op = cand.get("_opening_price")
            _price = cand.get("best_price") or cand.get("price")
            if _op is not None and _price is not None:
                try:
                    _diff = om.breakeven_pct(_price) - om.breakeven_pct(_op)
                except Exception:
                    _diff = 0.0
                if _diff >= 0.03:
                    scored.append((5, f"The odds shortened from {_op:+.0f} to {_price:+.0f} since opening — money has come for {subject}."))
                elif _diff <= -0.03:
                    scored.append((6, f"The odds drifted from {_op:+.0f} to {_price:+.0f} since opening — the market has cooled on {subject}."))

        # --- 7. Weather (outdoor games only — indoor leagues carry no weather dict) ---
        _wx = cand.get("_side_weather") or cctx.get("weather") or {}
        _wparts = []
        _wind = _wx.get("wind_mph")
        if _wind is not None and _wind >= 15:
            _wparts.append(f"wind around {_wind:.0f} mph at kickoff usually means more running and fewer deep passes")
        _gust = _wx.get("wind_gust")
        if _gust is not None and _wind is not None and (_gust - _wind) >= 8:
            _wparts.append(f"gusts to {_gust:.0f} mph can make handling the ball messy")
        _temp = _wx.get("temp")
        if _temp is not None and _temp < 32:
            _wparts.append(f"temperatures below freezing ({_temp:.0f} degrees) shrink ball movement")
        if _wparts:
            scored.append((6, "Expect " + "; ".join(_wparts) + "."))

        # --- 8. Public betting divergence (never for props: no prop-level data exists) ---
        if not is_prop:
            _tp, _hp = cand.get("_ticket_pct"), cand.get("_handle_pct")
            if _tp is not None and _hp is not None and abs(float(_hp) - float(_tp)) >= 15:
                if float(_hp) < float(_tp):
                    scored.append((7, f"Most bets ({float(_tp):.0f}%) are on {team_label or 'this side'}, but the bigger wagers are on the other side — professionals disagree with the crowd."))
                else:
                    scored.append((7, f"{float(_tp):.0f}% of bets are on {team_label or 'this side'}, but most of the money is elsewhere — the crowd and the pros are split."))

        # --- 9. Team form / streak (team markets only) ---
        if not is_prop and team_label:
            _form = cand.get("_side_form")
            if _form is None:
                _form = cctx.get("form")
            _streak = cand.get("_side_streak") or cctx.get("streak")
            _fparts = []
            _form30 = cand.get("_side_last30")
            if _form is not None:
                _fparts.append(f"{team_label} have won {_form:.0%} of their last 10 games")
            # longer window earns a mention only when it tells a different story than last-10
            if _form30 is not None and (_form is None or abs(float(_form30) - float(_form)) >= 0.20):
                _fparts.append(f"and {_form30:.0%} of their last 30 games")
            if _streak:
                _fparts.append(f"arrive on a {'winning' if _streak > 0 else 'losing'} streak of {abs(int(_streak))}")
            if _fparts:
                scored.append((8, "; ".join(_fparts) + "."))

    scored.sort(key=lambda x: x[0])
    out, _seen = [], set()
    for _, _t in scored:
        if _t not in _seen:
            _seen.add(_t)
            out.append(_t)
    return out


def event_summary(cand: dict, ctx: dict) -> str:
    """Up to 4 plain-language sentences: the strongest facts about this pick
    (player stats, injuries/news, rest, weather, opponent defense, public
    betting, line movement) followed by the core chance-vs-odds line, which
    is always included. Written for someone who knows sports but not betting
    shorthand. Event-attributed facts are omitted when identity is unverified."""
    facts = summary_facts(cand, ctx)
    sents = list(facts[:3])
    sents.append(_core_sentence(cand))
    return " ".join(sents[:4])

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
            # Vig compounds multiplicatively: 2-leg ~8.9% hold, 5-leg ~20.8%, 7-leg ~27.8%
            # (betbetter.world). Require higher edge for more legs to compensate.
            _leg_count = len(combo)
            if _leg_count >= 5:
                _min_parlay_edge = 0.22  # 5+ legs need >22% edge
            elif _leg_count >= 3:
                _min_parlay_edge = 0.18  # 3-4 legs need >18% edge
            else:
                _min_parlay_edge = 0.15  # 2 legs need >15% edge
            if parlay_edge <= _min_parlay_edge:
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
    out.sort(key=lambda x: (x["model_prob"], x["ev"]), reverse=True)  # strict win% first, EV tiebreak
    return out[:top_n]


def build_teasers(pool: list[dict], teaser_points: int = 6, max_legs: int = 3,
                  min_leg_prob: float = 0.60, max_leg_prob: float = 0.75,
                  top_n: int = 3) -> list[dict]:
    """Build Wong teasers from spread picks.

    Wong rule: 6-pt teaser must cross BOTH key numbers 3 and 7 on every leg,
    and never through 0 (OT is sudden death). Underdogs +1.5..+3 -> +7.5..+9;
    favorites -7.5..-8.5 -> -1.5..-2.5. Historical: these legs win ~77% (need
    ~74.7% at +140), so teasers are one of the few +EV exotic structures.

    pool items need: event_id, sport, side, point, price, model_prob, event_label.
    Returns list of teaser dicts with legs, joint probability, fair payout, edge.
    """
    import itertools

    # Qualifying spreads: Wong bands only
    def _wong_ok(pt: float) -> bool:
        a, b = pt, pt + teaser_points
        if pt == 0:
            return False
        crosses_0 = a == 0 or b == 0 or (a < 0 < b) or (b < 0 < a)
        if crosses_0:
            return False
        def _crosses(k: int) -> bool:
            return min(a, b) < k < max(a, b) or (abs(a) > k > abs(b))
        if pt > 0:
            return _crosses(3) and _crosses(7)
        return _crosses(3) and _crosses(7)

    eligible = []
    for c in pool:
        if c.get("market") != "spreads" or c.get("live"):
            continue
        pt = c.get("point")
        mp = c.get("model_prob", 0.5)
        if pt is None:
            continue
        try:
            ptf = float(pt)
        except (TypeError, ValueError):
            continue
        if not _wong_ok(ptf):
            continue
        if mp < min_leg_prob or mp > max_leg_prob:
            continue
        eligible.append(c)

    # One leg per event
    best_per_event = {}
    for c in eligible:
        eid = c.get("event_id")
        cur = best_per_event.get(eid)
        if cur is None or c.get("model_prob", 0.5) > cur.get("model_prob", 0.5):
            best_per_event[eid] = c
    events = list(best_per_event.values())

    # Teaser payout: 2-team ~ -120 (1.833), 3-team ~ +140 (2.4), 4-team ~ +300
    _TEASER_PAYOUT = {2: 1.833, 3: 2.400, 4: 3.000}

    out = []
    for r in range(2, min(max_legs, len(events)) + 1):
        for combo in itertools.combinations(events, r):
            eids = {c.get("event_id") for c in combo}
            if len(eids) != r:
                continue
            p_joint = 1.0
            for c in combo:
                p_joint *= max(0.01, min(0.99, c.get("model_prob", 0.5)))
            payout = _TEASER_PAYOUT.get(r, 2.400)
            teaser_edge = p_joint * payout - 1.0
            if teaser_edge <= 0:
                continue
            out.append({
                "legs": list(combo),
                "events": eids,
                "same_game": False,
                "market": "spreads_teaser",
                "teaser_points": teaser_points,
                "model_prob": p_joint,
                "payout_decimal": payout,
                "edge": teaser_edge,
                "ev": teaser_edge,
                "label": " + ".join(f"{c['side']} {c.get('point')}" for c in combo),
                "sports": [c.get("sport", "") for c in combo],
            })
    out.sort(key=lambda x: (x["model_prob"], x["edge"]), reverse=True)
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
    """Explain a cross-game parlay in plain English: what each leg is,
    what's backing each one individually, and why they go together."""
    legs = parlay.get("legs", [])
    if not legs:
        return ""
    sports = {l.get("sport") for l in legs}

    parts = []
    # Individual leg context first
    for l in legs[:3]:
        lctx = l.get("ctx") if isinstance(l.get("ctx"), dict) else {}
        leg_facts = list(summary_facts(l, lctx))
        side = l.get("side") or l.get("player") or "this leg"
        mkt = l.get("market", "")
        pt = l.get("point")
        pt_txt = f" {pt:+.1f}" if isinstance(pt, (int, float)) else ""
        leg_name = f"{side}{pt_txt} ({mkt})"
        if leg_facts:
            parts.append(f"{leg_name} — {leg_facts[0]}")
        else:
            parts.append(f"{leg_name} — a clean standalone play with no major red flags.")

    # Why these legs together
    if len(sports) == 1:
        parts.append("All legs are from the same sport, so they can move together — if one side of the game breaks open, the others tend to follow.")
    elif len(sports) > 1:
        parts.append("The legs come from different sports, so one result doesn't affect the others — they're independent plays bundled together.")

    seen = set()
    out = []
    for t in parts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return " ".join(out[:5])


def sgp_summary(sgp: dict) -> str:
    """Explain a same-game parlay in plain English: what each leg is,
    what's backing each one individually, and why they happen together."""
    legs = sgp.get("legs", [])
    if not legs:
        return ""
    payout = sgp.get("payout_decimal") or sgp.get("best_price") or 0.0
    try:
        _payout_val = float(payout)
        if _payout_val < 0 or _payout_val >= 20:
            _payout_val = om.american_to_decimal(_payout_val)
        payout_txt = f"{_payout_val:.2f} to 1"
    except (TypeError, ValueError):
        payout_txt = ""

    parts = []
    # Individual leg context first
    cctx = sgp.get("ctx") if isinstance(sgp.get("ctx"), dict) else {}
    for l in legs[:3]:
        leg_ctx = {**cctx, **{k: v for k, v in l.items() if k not in cctx}}
        probe = dict(l)
        probe["ctx"] = leg_ctx
        probe.setdefault("prop_player", l.get("player") or l.get("side") or "")
        probe.setdefault("_pp_avg", l.get("avg") or l.get("_pp_avg"))
        probe.setdefault("_pp_usage", l.get("usage") or l.get("_pp_usage"))
        probe.setdefault("_pp_min", l.get("mins") or l.get("_pp_min"))
        leg_facts = list(summary_facts(probe, leg_ctx))
        side = l.get("side") or l.get("player") or "this leg"
        mkt = l.get("market", "")
        pt = l.get("point")
        pt_txt = f" {pt:+.1f}" if isinstance(pt, (int, float)) else ""
        leg_name = f"{side}{pt_txt} ({mkt})"
        if leg_facts:
            parts.append(f"{leg_name} — {leg_facts[0]}")
        else:
            parts.append(f"{leg_name} — a clean standalone play with no major red flags.")

    if payout_txt:
        parts.append(f"paying {payout_txt}.")

    # Why same-game legs correlate
    parts.append("Because all legs happen in the same game, one result can ripple through the others — a big first half can set up big second-half stats for the same players.")

    seen = set()
    out = []
    for t in parts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return " ".join(out[:5])


def _plain_num(v):
    """Format a probability as a plain number a friend would understand."""
    try:
        return f"{float(v) * 100:.0f}%"
    except (TypeError, ValueError):
        return str(v)


def _fmt_minutes(v):
    try:
        return f"{float(v):.0f} minutes"
    except (TypeError, ValueError):
        return str(v)


def _live_event_color(cand: dict) -> list[str]:
    """Surface what's actually happening in a live event — pace, current stat vs line,
    fraction left, key moments. Pure game context, no betting talk."""
    parts = []
    live = cand.get("live_stats") or {}
    if not live:
        return parts
    prop_player = cand.get("prop_player") or cand.get("_pp_player") or ""
    player_key = prop_player.lower() if prop_player else ""
    stat_key = cand.get("_pp_stat_key") or ""
    pt = cand.get("point")
    cur = None
    frac_left = None
    if player_key:
        cur = live.get(player_key)
        frac_left = live.get("frac_left")
    if cur is not None and stat_key and pt is not None and frac_left is not None and frac_left > 0:
        need_rate = (float(pt) - cur) / frac_left
        cur_txt = _fmt_num(cur)
        pt_txt = f"{float(pt):g}"
        if need_rate <= 0:
            parts.append(f"{prop_player} already has {cur_txt} {stat_key} with only {frac_left:.0%} of the game left — this line is already taken care of.")
        else:
            parts.append(f"{prop_player} has {cur_txt} {stat_key} with {frac_left:.0%} of the game left — needs to average {need_rate:.1f} per minute of play to reach {pt_txt}.")
    # Pace / tempo
    _pace = cand.get("_opp_pace") or cand.get("pace")
    if _pace is not None:
        try:
            _pace_v = float(_pace)
            if _pace_v > 100:
                parts.append(f"This game is playing at a fast pace ({_pace_v:.0f} possessions per 48 minutes) — more chances for everyone.")
            elif _pace_v < 90:
                parts.append(f"This game is playing at a slow pace ({_pace_v:.0f} possessions per 48 minutes) — fewer chances overall.")
        except (TypeError, ValueError):
            pass
    # Quarter / clock
    _clock = cand.get("_live_clock") or cand.get("clock")
    _quarter = cand.get("_live_quarter") or cand.get("quarter")
    if _clock is not None and _quarter is not None:
        parts.append(f"{_quarter} quarter, {_clock} on the clock.")
    return parts


def pick_reasoning(cand: dict) -> list[str]:
    """Pure game context — what's happening around this game/player that backs up the pick.
    Injuries, rest, news, weather, venue, fatigue, player stats, team form. No betting jargon,
    no stake %, no win percentage, no market talk."""
    parts = []

    # Live event context first — what's happening right now
    parts.extend(_live_event_color(cand))

    # Injuries / news / rest / form come from summary_facts — they're already plain English.
    # We surface them here (deduped against summary_facts) so the reasoning is all game context.
    facts = list(summary_facts(cand, cand.get("ctx", {}) or {}))
    for f in facts[:4]:
        parts.append(f)

    # Fallback note — purely informational, no betting talk
    if cand.get("fallback_source") == "therundown":
        _delay = cand.get("fallback_delay_min") or 10
        parts.append(f"The price for this pick comes from a free backup source and is about {_delay} minutes old — it may have moved by game time.")

    return parts


def pick_reasoning_summary(cand: dict) -> str:
    """Explain what's happening around this game/player in plain English.

    Game context only — injuries, rest, news, weather, fatigue, player stats,
    team form. No betting jargon, no stake %, no win percentage, no 'research'
    claims. Just the surrounding story."""
    facts = list(summary_facts(cand, cand.get("ctx", {}) or {}))
    reasons = pick_reasoning(cand)

    ordered = []
    ordered.extend(reasons[:4])  # live context + top 4 facts
    ordered.extend(facts[:3])    # additional context
    seen = set()
    out = []
    for t in ordered:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return " ".join(out[:6])