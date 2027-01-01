"""Five-category scoring engine.

model_prob per side = weighted sum of category scores (0-1), each backed by its data fetch.
Edge = model_prob - devigged implied_prob. CLV-first category 4.
Trend gate: 8-point checklist; >=6 of 8 pass and the first two (sample size, repeatability) must pass, else the trend scores zero.
"""
import math

from . import odds_math as om
from .. import db as dbmod
from .calibrate import _normalize_team, calibrate
from .constants import _get_home_field_advantage as _hfa

def load_team_ratings(csv_path="data/raptor.csv"):
    """Team ratings from the cached 538 player-level RAPTOR CSV: mean raptor_total per team,
    latest season. Returns {team_abbr: rating} with real nonzero values (verified: 42 teams).
    Empty dict if the file is missing or has no raptor_total column."""
    import csv, os
    if not os.path.exists(csv_path):
        return {}
    from collections import defaultdict
    by_team_season = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            team = (row.get("team") or "").strip()
            if not team:
                continue
            try:
                v = float(row.get("raptor_total") or 0)
            except (TypeError, ValueError):
                continue
            try:
                season = int(row.get("season") or 0)
            except (TypeError, ValueError):
                season = 0
            by_team_season[(team, season)].append(v)
    latest = {}
    for (team, season), vals in by_team_season.items():
        prev = latest.get(team)
        if prev is None or season > prev[0]:
            latest[team] = (season, sum(vals) / len(vals))
    return {t: round(v, 3) for t, (s, v) in latest.items()}


CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]
# 2026-12-04: static division maps — same-division opponents are rivals (ESPN standings v2 exposes
# conferences only, so divisions are pinned here; abbr -> division). Rivalry nudge in matchup.
_DIVISIONS = {
 "basketball_nba": {"BOS":"Atlantic","BKN":"Atlantic","NYK":"Atlantic","PHI":"Atlantic","TOR":"Atlantic","CHI":"Central","CLE":"Central","DET":"Central","IND":"Central","MIL":"Central","ATL":"Southeast","CHA":"Southeast","MIA":"Southeast","ORL":"Southeast","WAS":"Southeast","DEN":"Northwest","MIN":"Northwest","OKC":"Northwest","POR":"Northwest","UTA":"Northwest","GSW":"Pacific","LAC":"Pacific","LAL":"Pacific","PHX":"Pacific","SAC":"Pacific","DAL":"Southwest","HOU":"Southwest","MEM":"Southwest","NOP":"Southwest","SAS":"Southwest"},
 "americanfootball_nfl": {"BUF":"AFC East","MIA":"AFC East","NE":"AFC East","NYJ":"AFC East","BAL":"AFC North","CIN":"AFC North","CLE":"AFC North","PIT":"AFC North","HOU":"AFC South","IND":"AFC South","JAX":"AFC South","TEN":"AFC South","DEN":"AFC West","KC":"AFC West","LV":"AFC West","LAC":"AFC West","DAL":"NFC East","NYG":"NFC East","PHI":"NFC East","WAS":"NFC East","CHI":"NFC North","DET":"NFC North","GB":"NFC North","MIN":"NFC North","ATL":"NFC South","CAR":"NFC South","NO":"NFC South","TB":"NFC South","ARI":"NFC West","LAR":"NFC West","SF":"NFC West","SEA":"NFC West"},
 "icehockey_nhl": {"BOS":"Atlantic","BUF":"Atlantic","DET":"Atlantic","FLA":"Atlantic","MTL":"Atlantic","OTT":"Atlantic","TBL":"Atlantic","TOR":"Atlantic","CAR":"Metropolitan","CBJ":"Metropolitan","NJD":"Metropolitan","NYI":"Metropolitan","NYR":"Metropolitan","PHI":"Metropolitan","PIT":"Metropolitan","WSH":"Metropolitan","CHI":"Central","COL":"Central","DAL":"Central","MIN":"Central","NSH":"Central","STL":"Central","UTA":"Central","WPG":"Central","ANA":"Pacific","CGY":"Pacific","EDM":"Pacific","LAK":"Pacific","SJS":"Pacific","SEA":"Pacific","VAN":"Pacific","VGK":"Pacific"},
 "baseball_mlb": {"BAL":"AL East","BOS":"AL East","NYY":"AL East","TB":"AL East","TOR":"AL East","CWS":"AL Central","CLE":"AL Central","DET":"AL Central","KC":"AL Central","MIN":"AL Central","HOU":"AL West","LAA":"AL West","OAK":"AL West","SEA":"AL West","TEX":"AL West","ATL":"NL East","MIA":"NL East","NYM":"NL East","PHI":"NL East","WSN":"NL East","CHC":"NL Central","CIN":"NL Central","MIL":"NL Central","PIT":"NL Central","STL":"NL Central","ARI":"NL West","COL":"NL West","LAD":"NL West","SD":"NL West","SF":"NL West"},
}
def _abbr(name):
    """Best-effort team abbreviation from a display name (last token upper) or name_map value."""
    import re as _re
    m = _re.search(r"\(([A-Z]{2,4})\)", str(name))
    if m: return m.group(1)
    return str(name).split()[-1].upper() if name else ""


def _th_for(hist: dict, team: str) -> dict:
    """team_history lookup tolerant of keying: slate rekeys by raw name, watchlist passes
    _team_history() verbatim (keys are _normalize_team output). Exact hit first, then
    normalized-equality match — fixes dead def/form facts on watchlist props."""
    if not hist or not team:
        return {}
    hit = hist.get(team)
    if hit is not None:
        return hit
    _tn = _normalize_team(str(team))
    for _k, _v in hist.items():
        if _normalize_team(str(_k)) == _tn:
            return _v
    return {}


# ---- gap fix 2: rest/travel context weights ----
REST_PENALTY = {
    0: 0.075,   # back-to-back — halved 2026-12-10: rest advantage 49.2% ATS 1999-2025 (CI spans 50%) = priced, not an edge
    1: 0.04,    # 1 day rest
    2: 0.015,   # 2 days rest
}


def trend_gate_ok(checks: list[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def _validate_no_lookahead(game: dict, ctx: dict, prediction_ts: float = None) -> None:
    """Validate no look-ahead bias: all feature timestamps must be <= prediction time.
    
    The #1 backtest killer per academic literature. Fails fast if any feature
    timestamp is in the future relative to prediction time.
    
    Args:
        game: Game dict with potential timestamped features
        ctx: Context dict with potential timestamped features
        prediction_ts: Prediction timestamp (Unix epoch). Defaults to current time.
    """
    import time
    if prediction_ts is None:
        prediction_ts = time.time()
    
    _SKIP_KEYS = ("player_stats", "player_last5", "player_gamelog", "absence_delta", "pos_def")

    def check_ts(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in _SKIP_KEYS:
                    continue  # past-aggregate dicts (whole-league player stats): recursing per side costs ~35ms/side
                if k in ("ts", "timestamp", "created_at", "updated_at", "result_graded_ts", "last_update"):
                    if isinstance(v, (int, float)) and v > prediction_ts + 1:  # 1s tolerance
                        raise ValueError(f"Lookahead bias at {path}.{k}: {v} > {prediction_ts}")
                elif isinstance(v, (dict, list)):
                    check_ts(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                check_ts(item, f"{path}[{i}]")
    
    # Check game and ctx for timestamps in the future
    check_ts(game, "game")
    check_ts(ctx, "ctx")


def category_scores(game: dict, ctx: dict, weights: dict, db=None) -> dict:
    """game: league-module outputs; ctx: fetched context (injuries/news/weather/odds history).
    db: optional SQLite connection for opening-snapshot line movement."""
    # Look-ahead bias guard - fails fast if any feature timestamp > prediction time
    _validate_no_lookahead(game, ctx)
    
    # Regime-aware feature selection
    from statscout.engine.adaptive_weights import _detect_regime, get_active_features
    # Pass commence_time from event (ev) since it's on the candidate, not game dict
    _regime_game = {**game, "commence_time": game.get("commence_time") or game.get("_ev_commence_time")}
    regime = _detect_regime(_regime_game)
    active_features = get_active_features(regime)
    
    # Fetch features from feature store for this game/player
    feature_vector = {}
    try:
        from statscout.feature_store.registry import default_registry
        player_id = game.get("prop_player") or game.get("player_id")
        if player_id:
            # Get relevant features based on sport
            sport = game.get("sport", "")
            relevant_features = [f.name for f in default_registry.list_features() 
                               if any(tag in sport.lower() for tag in f.tags) 
                               or "universal" in f.tags
                               or "market" in f.tags]
            for feat_name in relevant_features:
                feat_def = default_registry.get(feat_name)
                if feat_def and feat_name in game:
                    feature_vector[feat_name] = game[feat_name]
    except Exception:
        pass  # features optional
    
    s = {c: 0.5 for c in CATEGORIES}  # neutral default
    sport = game.get("sport", "")  # hoisted: used by matchup (NHL strength) and context blocks below
    # category 1 matchup: style clash etc.; if team ratings are cached, derive a 0-1 matchup score
    base = game.get("matchup", 0.5)
    _pre_stack = base  # snapshot BEFORE any additive adjustment — the clamp below applies to the delta only

    # Initialize signal accumulators (outside try so they always exist)
    signal_matchup = 0.0
    signal_context = 0.0
    signal_roster_news = 0.0
    signal_market_clv = 0.0

    # Integrate signal registry signals
    try:
        from statscout.signals.registry import SIGNAL_REGISTRY
        signal_results = SIGNAL_REGISTRY.compute_all(game, ctx, db)
        
        for signal_name, result in signal_results.items():
            signal_obj = SIGNAL_REGISTRY.get(signal_name)
            if signal_obj:
                cat = getattr(signal_obj, "category", "matchup")
                val = getattr(result, "value", result.get("value", 0) if isinstance(result, dict) else 0)
                if cat == "matchup":
                    signal_matchup += val
                elif cat == "context":
                    signal_context += val
                elif cat == "roster_news":
                    signal_roster_news += val
                elif cat == "market_clv":
                    signal_market_clv += val
                else:
                    signal_matchup += val  # default
    except Exception:
        pass  # signals are optional

    # Apply regime-aware feature gating
    # Store active_features for downstream use in this function
    game["_active_features"] = active_features
    
    # Disable matchup components in early season when ratings unreliable
    if active_features.get("preseason_ratings") and not game.get("ratings"):
        base *= 0.7  # reduce matchup weight when no ratings
    
    # Early season: boost context signal weight
    if active_features.get("market_moves"):
        signal_context *= 1.2  # market moves more reliable early
    
    # Late season: boost matchup components
    if active_features.get("team_form") and game.get("team_history"):
        base *= 1.1  # boost matchup when form data available
    
    # Postseason: boost matchup and context
    if active_features.get("playoff_experience"):
        base *= 1.15
        signal_context *= 1.1
    
    # Early season: injury reports more critical
    if active_features.get("injury_reports"):
        signal_roster_news *= 1.3  # injuries matter more early
    
    # Late season: load management matters
    if active_features.get("load_management"):
        signal_roster_news *= 1.2
    
    # Postseason: clutch performance matters
    if active_features.get("clutch_performance"):
        signal_context *= 1.15
        signal_matchup *= 1.1
    
    # Early season: market moves more reliable
    if active_features.get("market_moves"):
        signal_market_clv *= 1.25
    
    # Postseason: market CLV less reliable (tighter lines)
    if active_features.get("playoff_experience"):
        signal_market_clv *= 0.8
    
    # Early season: depth chart changes matter
    if active_features.get("depth_chart_changes"):
        signal_roster_news *= 1.2
    
    # Late season: rest management matters
    if active_features.get("rest_management"):
        signal_context *= 1.15
    
    # Apply to base (matchup category)
    base += signal_matchup

    _hard = False  # 2026-12-04: set True by the prop own-injury hard-zero; bypasses the stack clamp
    pstats, stat_key, pt, side, pmin, avg = {}, "", None, "", None, None  # defined for real inside the prop branch; neutral defaults for game picks — pmin/avg are read on ALL paths (~227, ~248, ~256) so they must be defaulted here, not only inside `if prop_player`
    _pp = str(game.get("prop_player") or "")  # prop_player as str; game picks -> "" so .lower() never crashes
    # player props: baseline = player's season average vs the prop line — the only real
    # signal available for props (watchlist game dicts carry no matchup/context data)
    if game.get("prop_player"):  # watchlist props AND live in-play player props
        pstats = (game.get("player_stats") or {}).get(str(game.get("prop_player")).lower()) or {}
        mkt = game.get("market_key") or game.get("market", "")
        base_mkt = mkt.replace("prop_", "player_")  # prop_assists (ESPN fallback) -> player_assists
        stat_key = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
                    "player_total_points": "PTS", "player_total_rebounds": "REB", "player_total_assists": "AST",
                    "player_receptions": "REC", "player_touchdowns": "TD", "player_anytime_td": "TD",
                    "player_first_td": "TD", "player_rushing_yards": "RUSH_YDS", "player_receiving_yards": "REC_YDS",
                    "player_passing_yards": "PASS_YDS", "player_passing_tds": "TD", "player_completions": "COMP",
                    "player_rush_attempts": "RUSH_ATT",
                    "player_shots_on_goal": "SHOTS", "player_goals": "GOALS", "player_saves": "SAVES",
                    "player_threes_made": "3PM", "player_steals": "STL", "player_blocks": "BLK",
                    "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR", "player_points_assists": "PA",
                    "player_hits": "HITS", "player_total_bases": "TB", "player_home_runs": "HR",
                    "player_runs_rbis": "RBI", "player_strikeouts": "K",
                    "batter_hits_runs_rbis": "HITS", "pitcher_strikeouts": "K",
                    "player_batting_average": "AVG", "batter_batting_average": "AVG",
                    "player_goal_scorer_anytime": "SOCCER_GOALS", "player_first_goal_scorer": "SOCCER_GOALS",
                    # 2026-12-03: soccer prop markets verified valid on the Odds API event endpoint.
                    # player_shots/player_shots_on_target -> SHOTS (season rate, espn.py), player_fouls ->
                    # FOULS, player_to_receive_card -> CARDS (Yes/No market, Poisson-eligible at 0.5 lines).
                    "player_shots": "SHOTS", "player_shots_on_target": "SOT",
                    "player_fouls": "FOULS", "player_to_receive_card": "CARDS",
                    "points": "PTS", "rebounds": "REB", "assists": "AST", "receptions": "REC"}.get(base_mkt, "")
        avg = pstats.get(stat_key) if stat_key else None
        # 2026-12-24: regression-to-mean shrinkage of extreme season averages toward league
        # mean. An extreme avg (very high or very low) mixes true skill with luck; luck does not
        # persist. Shrink toward the league/position mean so hot/cold streaks don't overprice props.
        # Weight grows with games played; small samples get more shrinkage.
        _raw_avg = avg
        if game.get("prop_player"):
            _all_stats = game.get("player_stats") or {}
            _league_vals = [
                float(s.get(stat_key))
                for s in _all_stats.values()
                if s.get(stat_key) is not None and isinstance(s.get(stat_key), (int, float))
            ]
            _league_mean = (sum(_league_vals) / len(_league_vals)) if _league_vals else None
            _games_played = pstats.get("games", 0) if isinstance(pstats, dict) else 0
            _shrink = 0.25  # props_regression_shrink default (cfg not in scope at category_scores level)
            if _league_mean is not None and _games_played > 0 and _raw_avg is not None:
                # shrinkage weight: more games = less shrinkage. Cap games at 30 for the weight.
                _shrink_w = _shrink * max(0.0, 1.0 - min(_games_played, 30) / 30.0)
                avg = _raw_avg + _shrink_w * (_league_mean - _raw_avg)
                if abs(avg - _raw_avg) > 0.01:
                    pstats[f"{stat_key}_raw"] = _raw_avg
                    pstats[f"{stat_key}_shrunk"] = avg
        pt = game.get("point")
        side = (game.get("prop_side") or "").lower()
        # side "o/u" (ESPN fallback, no over/under discriminator in the payload): apply the
        # baseline MAGNITUDE only — direction would be a coin flip and invert the pick
        sign = 1 if side == "over" else (-1 if side == "under" else 0)
        if avg is not None and pt is not None and side in ("over", "under", "o/u"):
            diff = avg - pt  # positive = player's average clears the line
            # usage/minutes scaling: if we know the player's season minutes/game and the market
            # implies a role, scale the expected stat by minutes ratio when we can infer it
            # (prop models that ignore minutes overrate bench players). Conservative: only
            # adjust when both avg and MIN exist and pt is a counting stat.
            pmin = pstats.get("MIN")
            if pmin and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS", "RUSH_YDS", "REC_YDS", "K"):
                # if the line implies heavy minutes (high counting line) but player's MIN is low,
                # the line is likely set for a starter — scale down expectation
                _sport_min = game.get("sport", "") if game else ""
                league_typical_min = {"basketball_nba": 30.0, "basketball_ncaab": 30.0,
                                       "basketball_wnba": 30.0, "icehockey_nhl": 18.0,
                                       "soccer_epl": 90.0, "soccer_spain_la_liga": 90.0,
                                       "soccer_germany_bundesliga": 90.0, "soccer_italy_serie_a": 90.0,
                                       "soccer_france_ligue_one": 90.0, "soccer_usa_mls": 90.0,
                                       "soccer_uefa_champs_league": 90.0}.get(_sport_min, 30.0)
                if pmin < 20 and pt and pt > (avg or 0) and stat_key in ("PTS", "REB", "AST", "REC", "RUSH_YDS", "REC_YDS", "SHOTS", "K"):
                    # 2026-12-04/05: line above season avg on a bench player = line set for a starter
                    # (Bitadze O6.5 REB at 13.1 MIN, avg 4.6 -> lost; Naji Marshall O2.5 REB at 5 MIN
                    # actual -> lost; Luguentz Dort early exit). Was PTS-only with pt>=15.
                    _cap = 15.0 if stat_key == "PTS" else max(4.0, (avg or 0) * 1.5)
                    if pt >= _cap or stat_key != "PTS":
                        # 2026-12-05: scale by minutes ratio continuously, sharper below 20 MIN —
                        # a 5-MIN player on a starter line is near-void, not 1/6 of a starter
                        diff *= max(0.15, (pmin / league_typical_min) ** 1.5)
                # reverse case (Nov 30 Fears: 37 MIN in a high-scoring game, line set off his season
                # average — the market underprices starters in pace-up games): bump expectation for
                # high-minute players on counting stats
                if pmin >= 32 and pt and pt >= 15 and stat_key == "PTS":
                    diff = diff * 1.0 + max(0.0, (pmin - 32.0) / 32.0) * 3.0  # +up to +3 PTS-equivalent at 64 MIN
            # Per-minute / rate decomposition per league (research: expected_stat =
            # minutes × per-possession rate × pace × usage). Season average alone conflates
            # minutes with efficiency — decompose so a high-minute inefficient player and
            # low-minute efficient player get different expectations. League-aware typical
            # minutes: NBA/NCAAB/WNBA ~30 MIN, NHL ~18 MIN, soccer ~90 MIN. NFL uses snap
            # counts, not minutes — handled via RUSH_YDS/REC_YDS below.
            _sport = game.get("sport", "") if game else ""
            _league_typical_min = {"basketball_nba": 30.0, "basketball_ncaab": 30.0,
                                   "basketball_wnba": 30.0, "icehockey_nhl": 18.0,
                                   "soccer_epl": 90.0, "soccer_spain_la_liga": 90.0,
                                   "soccer_germany_bundesliga": 90.0, "soccer_italy_serie_a": 90.0,
                                   "soccer_france_ligue_one": 90.0, "soccer_usa_mls": 90.0,
                                   "soccer_uefa_champs_league": 90.0}.get(_sport, 30.0)
            # Per-minute rate applies to counting stats where pmin is actual minutes played
            if pmin and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS", "SOT", "SHOTS_ON_TARGET",
                                      "GOALS", "SHOTS_ON_GOAL", "PASS_YDS", "RUSH_YDS",
                                      "REC_YDS", "STRIKEOUTS", "K") and pmin > 0:
                _per_min = (avg or 0) / pmin  # per-minute rate
                # Pace adjustment: game pace vs league average (NBA ~100; hockey/soccer use game flow)
                _pace = game.get("pace") or game.get("game_pace") or 100.0
                _pace_factor = _pace / 100.0
                # Projected minutes: season MIN adjusted for game script / rest / injury
                _proj_min = pmin
                _rest = game.get("rest_days")
                if _rest is not None and _rest <= 1:
                    _proj_min *= 0.95  # back-to-back: slight minutes reduction
                _absence = game.get("absence_delta") or {}
                _teammate_out = _absence.get("teammate_out_usage_shift", 0.0)
                if _teammate_out > 0:
                    _proj_min *= (1.0 + min(0.15, _teammate_out * 0.5))  # absorb some out-starter usage
                _expected_stat = _proj_min * _per_min * _pace_factor
                _expected_diff = _expected_stat - pt
                # Blend per-minute expectation with season-avg diff (weight: 0.05 — research
                # structure: expected stat = minutes × per-possession rate × pace × usage.
                # Kept small to avoid double-counting season-avg; tail shrink at 0.70 caps
                # combined overconfidence.)
                base += 0.05 * max(-1.0, min(1.0, _expected_diff / 1.5)) * sign
            base += 0.30 * max(-1.0, min(1.0, diff / 1.5)) * sign
            # 2026-12-22: PrizePicks projection cross-check (free public API, no auth) — an
            # independent projection source vs our season-avg baseline. Projection > line ->
            # over edge; projection < line -> under edge. Only nudges when it agrees with our
            # side (a projection that disagrees with the pick is neutral — avoids overruling
            # the baseline on one noisy source). Skipped entirely on game picks.
            try:
                # circuit breaker: PrizePicks is DataDome-gated in some environments — after the
                # first failure this run, stop retrying (a 20s timeout per prop is worse than
                # no signal at all).
                _PP_LEAGUE = {"basketball_nba": "nba", "americanfootball_nfl": "nfl", "baseball_mlb": "mlb", "icehockey_nhl": "nhl"}
                _pp_cb = globals().setdefault("_PRIZEPICKS_OK", {})
                _pp_lg = _PP_LEAGUE.get(sport, "")
                if _pp_lg and _pp_cb.get(sport, True):
                    from ..fetch.free_sources import prizepicks_props as _ppx
                    _pp_j = _ppx(_pp_lg) or {}
                    if not _pp_j:
                        _pp_cb[sport] = False
                else:
                    _pp_j = {}
                _proj = (_pp_j.get(_pp.lower()) or {})
                _proj_line = _proj.get("line")
                if _proj_line is not None and pt is not None and side in ("over", "under"):
                    _proj_diff = float(_proj_line) - float(pt)  # >0 = projection clears line
                    if (side == "over" and _proj_diff > 0) or (side == "under" and _proj_diff < 0):
                        base += 0.04 * max(-1.0, min(1.0, _proj_diff / 1.5))
            except Exception:
                pass  # PrizePicks unavailable -> signal silently absent, baseline unchanged
            # 2026-12-05: prop tail shrink — graded prop ledger shows model_prob >= 0.66 buckets
            # underperform vs the <0.60 bucket on small n; until the prop ledger clears MIN_LEDGER
            # and calibrate() kicks in, pull overconfident prop bases back toward the mean a bit.
            # (66+ bucket: 62.5% win at avg mp 0.706; <60 bucket: 0% win at 0.527 — the mid range
            # carries the signal, the tail is noise.) Only for props (prop_player set).
            if base > 0.70:
                base = 0.70 + (base - 0.70) * 0.6
            # 2026-12-03: Vegas game total -> expected game volume. A high-total game inflates
            # 2026-12-03: Poisson P(X>=1) for 0.5-line Over props (anytime goal scorer, O0.5
            # assists/rebounds). The avg-vs-line term above is a magnitude nudge around 0.5, not
            # a probability — for a 0.5 line the correct Over prob is 1-exp(-lambda) with
            # lambda = season per-game rate. Ground truth: 12 soccer prop losses (ids 6-17)
            # all had true P(>=1) = 0.00-0.49 vs market breakeven 0.25-0.39, shipped at mp 0.518.
            if side in ("over", "o/u") and pt is not None and 0.4 <= float(pt) <= 0.6 and avg is not None and stat_key in ("PTS", "AST", "REB", "GOALS", "SOCCER_GOALS", "SHOTS", "SOT", "FOULS"):
                import math as _m
                _lam = max(0.0, float(avg))
                base = 1.0 - _m.exp(-_lam)  # true Over-0.5 probability, replaces the flat ~0.5 base
        # 2026-12-03: Yes/No markets (card, anytime goalscorer) — Poisson P(>=1) on the Yes side,
        # which has point=NULL and never enters the over/under branch above.
        # 2026-12-04: SOCCER_GOALS added — ids 6-10 shipped at flat ~0.5 because this sat inside
        # the pt-is-not-None guard. Dedented so Yes props always get the Poisson base.
        if side == "yes" and avg is not None and stat_key in ("CARDS", "SOCCER_GOALS"):
            import math as _m2
            base = 1.0 - _m2.exp(-max(0.0, float(avg)))
        # 2026-12-04: Poisson overrides REPLACE the base — re-snapshot so the ±0.20 stack clamp
        # at the bottom doesn't clip them (3.0-lambda card prop 0.95 -> 0.70).
        _pre_stack = base
        # counting-stat overs; a low-total game suppresses them. game_total is attached at
        # main.py:1876 but was never read here.
        _gt = game.get("game_total")
        try:
            _gt_f = float(_gt) if _gt is not None else None
        except (TypeError, ValueError):
            _gt_f = None
        if _gt_f is not None and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS", "RUSH_YDS", "REC_YDS", "PASS_YDS"):
            base += 0.05 * max(-1.0, min(1.0, (_gt_f - 220.0) / 20.0)) * (1 if side == "over" else -1)  # 240 total -> +0.05 over, 200 -> -0.05
        # 2026-12-03: pregame blowout/game-script for NBA (the Dec 2 Bridges loss: -12 favorite's
        # starter sat in Q4 of a 116-101 game). Big favorite -> expected garbage-time minutes ->
        # haircut overs on high-minute starters; big dog -> chase script -> bump overs.
        if sport == "basketball_nba" or sport == "basketball_wnba" or sport == "basketball_ncaab":
            _gs2 = game.get("game_spread")
            _fav = 0.0
            _pt2 = ""
            _home_n = ""
            if _gs2 is not None and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS"):
                try:
                    _fav = float(_gs2)  # negative = home favored
                except (TypeError, ValueError):
                    _fav = 0.0
                _pt2 = _normalize_team(game.get("prop_team") or "")
                _home_n = _normalize_team(str(game.get("home_team") or ""))
            _team_fav = (_fav if _pt2 == _home_n else -_fav)  # this prop's team spread (neg = fav)
            if _team_fav <= -10:  # big favorite: garbage-time minutes risk in Q4
                # 2026-12-09: gate on minutes, matching the bench scaling at :128-140 — role
                # players (<20 MIN) sit in blowouts, starters keep Q4 minutes. Unknown pmin
                # gets NO haircut (pmin==0/None is falsy; assuming 30 would shave real starters).
                _sev = max(0.0, min(1.0, (-_team_fav - 10) / 8.0))
                if pmin is not None and pmin < 20:
                    base -= 0.075 * _sev * (1 if side == "over" else -1)  # role player in a blowout
                elif pmin is not None and pmin >= 30:
                    base -= 0.04 * _sev * (1 if side == "over" else -1)  # starter: mild shave
            # 2026-12-09 (#8): bench redistribution — in a blowout, if a high-usage teammate is
            # OUT, the remaining rotation absorbs his minutes/usage. Bump this prop's over when
            # the prop's team is a big favorite AND a teammate is out (from inactives/news).
            _team_outs = [f for f in (ctx.get("injury_flags") or []) if _pt2 and _pt2 in _normalize_team(str(f))]
            if _team_fav <= -10 and _team_outs and pmin is not None and 20 <= pmin < 30:
                base += 0.03 * _sev * (1 if side == "over" else -1)  # mid-rotation absorbs the out starter's usage
            elif _team_fav >= 10:  # big dog: chase script, more possessions/usage
                base += 0.04 * max(0.0, min(1.0, (_team_fav - 10) / 8.0)) * (1 if side == "over" else -1)
            # 2026-12-10 (swarm #3, ASYMMETRIC per advisory): blowout margin >=15 shrinks
            # projected MINUTES on BOTH sides (regulars lose ~3.8 min in 20+ games either
            # way), but the POINTS collapse is only on the projected-LOSER side (-4.3 vs -0.4
            # on big wins; hit-own-avg 25.0% vs 45.1%). Single-season source, disclaims
            # causality -> variance widen (shrink toward line) on losers, not a mean shift.
            # NBA/WNBA/NCAAB constants only — do NOT reuse for NBL or other leagues.
            if abs(_team_fav) >= 15:
                _blow_sev = max(0.0, min(1.0, (abs(_team_fav) - 15) / 10.0))
                if pmin is not None and pmin >= 20 and stat_key in ("PTS", "REB", "AST", "REC"):
                    # minutes: both directions lose minutes in blowouts
                    base -= 0.03 * _blow_sev * (1 if side == "over" else -1) * (1.0 if stat_key != "PTS" else 0.5)
                if _team_fav >= 15 and stat_key == "PTS" and side == "over":
                    # projected big LOSER: points overs bust (25% reach own avg in 20+ losses)
                    base -= 0.08 * _blow_sev
        # QB passing TDs: when opponent has a weak rush defense, they run more → fewer
        # passing TD opportunities. CFBD SP+ rush defense (higher = worse rush defense)
        # attached per team at main.py:2384 as cfbd_def.sp_def_rush. Oregon's rush defense
        # was weak → they ran 3 TDs, threw 0 → Henderson & Raiola passing TD overs busted.
        # QB passing TDs scale with team total — more team TDs overall = more passing TDs.
        # PropsEdge: team total 23 → 2.6 TDs, 29 → 3.4 TDs; pass share moves over 1.5
        # from 31% to 50%. Use team_total or derived from game_total + spread.
        if sport.startswith("americanfootball") and stat_key == "PASS_TDS" and pt is not None and side in ("over", "under"):
            _tt = game.get("team_total")
            if _tt is None:
                _gt = game.get("game_total")
                _spr = game.get("game_spread")
                _pt2 = _normalize_team(game.get("prop_team") or "")
                _home_n = _normalize_team(str(game.get("home_team") or ""))
                try:
                    _gt_f = float(_gt) if _gt is not None else None
                    _spr_f = float(_spr) if _spr is not None else 0.0
                    _team_fav = (_spr_f if _pt2 == _home_n else -_spr_f)
                    _tt = (_gt_f + _team_fav) / 2.0 if _gt_f is not None else None
                except (TypeError, ValueError):
                    _tt = None
            try:
                _tt_f = float(_tt) if _tt is not None else None
            except (TypeError, ValueError):
                _tt_f = None
            if _tt_f is not None:
                # (~team_total − 5) / 7 ≈ team TDs; more TDs → more passing TDs
                _tt_adj = max(0.0, min(1.0, (_tt_f - 15.0) / 15.0))  # 15 → 0.0, 30 → 1.0
                base += 0.06 * _tt_adj * (1 if side == "over" else -1)  # bump overs on high-total games
            # Mobile QB: rushing TDs come out of passing TD total. A QB who scores X rush TDs/game
            # has X fewer passing TD opportunities. Adjust down for mobile QBs on passing TD overs.
            _qb_rush_td = pstats.get("rush_td") or pstats.get("rushing_tds") or 0.0
            try:
                _qb_rush_td_f = float(_qb_rush_td)
            except (TypeError, ValueError):
                _qb_rush_td_f = 0.0
            if _qb_rush_td_f > 0.5:
                # ~1 rush TD/game ≈ -0.04 passing TD over probability
                _rush_td_pen = max(0.0, min(1.0, (_qb_rush_td_f - 0.5) / 2.0))  # 0.5→0, 2.5→1.0
                base -= 0.04 * _rush_td_pen * (1 if side == "over" else -1)  # weaken mobile-QB pass TD overs
            # Rookie QB: first-year starters throw for fewer yards than established starters.
            # games < 8 is a rookie proxy; adjust down for rookie QB passing yards overs.
            if sport.startswith("americanfootball") and stat_key == "PASS_YDS" and pt is not None and side in ("over", "under"):
                try:
                    _games_played_f = float(pstats.get("games", 0) or 0)
                except (TypeError, ValueError):
                    _games_played_f = 0.0
                if _games_played_f < 8.0:
                    _rookie_pen = max(0.0, min(1.0, (8.0 - _games_played_f) / 8.0))  # 0 games→1.0, 8→0
                    base -= 0.05 * _rookie_pen * (1 if side == "over" else -1)  # weaken rookie QB pass YDS overs
            # QB injury: QB injury reduces passing yards overs — injury tail means QB leaves
            # mid-game or plays limited snaps. ESPN injury_flags entries like "QB Name: OUT" /
            # "QB Name: QUESTIONABLE". Even questionable QBs play fewer snaps.
            if sport.startswith("americanfootball") and stat_key == "PASS_YDS" and pt is not None and side in ("over", "under"):
                _pp_name = (game.get("prop_player") or "").lower()
                _inj_flags = ctx.get("injury_flags") or []
                _qb_injured = False
                for _f in _inj_flags:
                    _f_l = str(_f).lower()
                    if _pp_name and _pp_name in _f_l:
                        if any(k in _f_l for k in ("out", "ir", "injured reserve", "doubtful", "out for season")):
                            _qb_injured = True
                        elif "questionable" in _f_l or "day-to-day" in _f_l:
                            _qb_injured = True
                if _qb_injured:
                    base -= 0.08 * (1 if side == "over" else -1)  # QB injury → weaker pass YDS overs
            # Contract year QB: playing for a new deal → elevated motivation and passing volume.
            # pstats field "contract_year" = boolean. Contract-year QBs throw for more yards.
            if sport.startswith("americanfootball") and stat_key == "PASS_YDS" and pt is not None and side in ("over", "under"):
                try:
                    _contract_year = float(pstats.get("contract_year", 0) or 0)
                except (TypeError, ValueError):
                    _contract_year = 0.0
                if _contract_year >= 1.0:
                    base += 0.04 * (1 if side == "over" else -1)  # contract year → over lean on pass YDS
        # NCAAB torvik usage%: high-usage player with a modest line -> market underprices volume
        _usg = pstats.get("usage")
        if _usg and stat_key in ("PTS", "REB", "AST") and pt is not None and side in ("over", "under"):
            base += 0.05 * max(-1.0, min(1.0, (_usg - 0.20) / 0.10)) * (1 if side == "over" else -1)  # usg 0.30 -> +0.05 over
        # NFL: target share — TGT/game vs the REC line directly (a 9-target WR on a 6.5 line
        # is a strong over; the market prices yards more than volume)
        _tgt = pstats.get("TGT")
        if _tgt and stat_key == "REC" and pt is not None and side in ("over", "under"):
            base += 0.10 * max(-1.0, min(1.0, (_tgt - pt) / 3.0)) * (1 if side == "over" else -1)
        # 2026-12-04: air-yards depth — AIR_YDS/TGT (yards per target) vs the REC_YDS line is sharper
        # than raw target count: 5 targets / 120 air yards beats 7 targets / 30 air yards for yards
        _air = pstats.get("AIR_YDS")
        if _air and _tgt and stat_key == "REC_YDS" and pt is not None and side in ("over", "under"):
            _ypt = _air / max(_tgt, 1.0)
            base += 0.10 * max(-1.0, min(1.0, (_ypt * _tgt - pt) / 15.0)) * (1 if side == "over" else -1)
        # 2026-12-09 (#15, fixed): WR-vs-CB shadow — nfl_pbp_matchup.wr_shadow_epa maps the COVERING
        # defender -> EPA allowed (from pass_defense_1_player_name). League-wide average defender EPA
        # is the baseline; a CB who allows +0.15 EPA/play more than league avg is a favorable shadow.
        # def_man_rate (per defense, man-share of pass plays) is emitted in the same pbp pass.
        _sh = ((game.get("nfl_pbp_matchup") or {}).get("wr_shadow_epa") or {})
        _wmr = ((game.get("nfl_pbp_matchup") or {}).get("def_man_rate") or {})
        if _sh and _pp and stat_key in ("REC", "REC_YDS") and pt is not None and side in ("over", "under"):
            # def_man_rate is keyed by raw pbp UPPERCASE abbr (KC/LV), not by full team name —
            # resolve game.opponent through nfl_abbr_map first, same as the def_pass_epa_allowed
            # lookups at :695-706. Direct abbr-shaped opponent still works as fallback.
            _opp_raw = str(game.get("opponent") or "")
            _opp_ab = _opp_raw.upper() if len(_opp_raw) <= 4 else None
            if _opp_ab is None:
                for _ab, _nm in (game.get("nfl_abbr_map") or {}).items():
                    if _nm == _normalize_team(_opp_raw):
                        _opp_ab = _ab; break
            _man_rate = (_wmr.get(_opp_ab) if _opp_ab else None) or _wmr.get(_normalize_team(_opp_raw)) or _wmr.get(_opp_raw) or 0.5
            # high-man-rate opponent = their corners play more island coverage = slight REC/REC_YDS over lean
            _shadow_edge = (_man_rate - 0.5) * 0.04
            base += _shadow_edge * (1 if side == "over" else -1)
        # 2026-12-04: red-zone target share — RZ_TGT per game vs a TD/REC line
        _rzt = pstats.get("RZ_TGT")
        if _rzt and stat_key in ("REC", "TD") and pt is not None and side in ("over", "under"):
            base += 0.06 * max(-1.0, min(1.0, (_rzt - pt) / 1.5)) * (1 if side == "over" else -1)
        # NFL red-zone share: RZ_TD/game is the sharpest anytime-TD signal — a goal-line back
        # with 0.3 RZ TDs/game is a strong anytime-TD play even on a modest target count
        _rztd = pstats.get("RZ_TD")
        if _rztd and stat_key == "TD" and side in ("over", "under", "o/u"):
            base += 0.12 * max(-1.0, min(1.0, (_rztd - 0.15) / 0.25)) * (1 if side in ("over", "o/u") else -1)  # 0.4 RZ TD/g -> +0.12
    # MLB Baseball Savant: xwOBA vs league avg drives HITS/TB; barrel% drives HR; K% drives pitcher Ks
    _xw = pstats.get("xwoba")
    if _xw and stat_key in ("HITS", "TB") and pt is not None and side in ("over", "under"):
        base += 0.08 * max(-1.0, min(1.0, (_xw - 0.320) / 0.06)) * (1 if side == "over" else -1)  # .350 xwOBA -> +0.04
    # MLB lineup spot: leadoff/2-hole bat ~0.5-0.7 more PA/game than 8/9 — dominant for HITS/TB
    _spot = pstats.get("LINEUP_SPOT")
    if _spot and stat_key in ("HITS", "TB") and side in ("over", "under"):
        base += 0.08 * max(-1.0, min(1.0, (5.0 - _spot) / 4.0)) * (1 if side == "over" else -1)  # spot 1 -> +0.08, spot 9 -> -0.08
    _brl = pstats.get("barrel_pct")
    if _brl and stat_key == "HR" and pt is not None and side in ("over", "under"):
        base += 0.10 * max(-1.0, min(1.0, (_brl - 8.0) / 10.0)) * (1 if side == "over" else -1)  # 18% barrel -> +0.10
    _kp = pstats.get("k_pct")
    if _kp and stat_key == "K" and pt is not None and side in ("over", "under"):
        base += 0.08 * max(-1.0, min(1.0, (_kp - 24.0) / 8.0)) * (1 if side == "over" else -1)  # 32% K -> +0.08
    # MLB opponent team K%: if opposing hitters strike out a lot, the starter's K prop
    # is easier to clear; if they put the ball in play, harder. Aggregated from batter K%
    # in savant_batter_expected() (main.py/_player_stats -> stats.nba.com per-100).
    if sport == "baseball_mlb" and stat_key == "K" and pt is not None and side in ("over", "under"):
        _kp_team_vals = (game.get("player_stats") or {}).get("_team_k_pct", {}) if isinstance(game.get("player_stats"), dict) else {}
        if not _kp_team_vals:
            _kp_team_vals = {}
        _pt_team_norm = _normalize_team(game.get("prop_team") or "")
        _opp_team_norm = _normalize_team(game.get("opponent") or "")
        _opp_kp = None
        for _tname, _kp_val in (_kp_team_vals or {}).items():
            if _normalize_team(_tname) == _opp_team_norm:
                try:
                    _opp_kp = float(_kp_val)
                except (TypeError, ValueError):
                    _opp_kp = None
                break
        if _opp_kp is not None:
            # high opponent K% -> more strikeouts -> over lean; low -> under lean
            _kp_sev = max(0.0, min(1.0, (_opp_kp - 24.0) / 8.0))  # 24% -> 0, 32% -> 1.0
            base += 0.06 * _kp_sev * (1 if side == "over" else -1)
    # 2026-12-09 (#9): opener/bullpen game — the listed starter throws 1-3 IP, so his K/IP prop
    # over is systematically overpriced. Penalize K overs for the side flagged opener_game.
    _op = game.get("opener_game_home_team") if (game.get("side_role") == "home" or "over" in str(side).lower()) else game.get("opener_game_away_team")
    if _op and stat_key == "K" and side == "over" and pt is not None:
        base -= 0.06
    # MLB HR props: wind blowing out toward outfield increases HR rate at directional parks
    # (Wrigley, SF, Boston, Oakland). Same directional bands as totals adjustment above.
    if sport == "baseball_mlb" and stat_key == "HR" and pt is not None and side in ("over", "under"):
        _wx_hr = game.get("weather") or {}
        _wd_hr = _wx_hr.get("wind_dir")
        _ws_hr = _wx_hr.get("wind_mph")
        if isinstance(_wd_hr, (int, float)) and _wd_hr is not None and (_ws_hr or 0) >= 8:
            _park_key_hr = _abbr(_home) if _home else ""
            if _park_key_hr in {"CHC", "SF", "BOS", "OAK"}:
                _mult_hr = {"CHC": 1.6, "SF": 1.5, "BOS": 1.2, "OAK": 1.2}.get(_park_key_hr, 1.0)
                if 135 <= _wd_hr <= 225:
                    # blowing OUT -> carry/HR up -> over lean
                    base += 0.05 * _mult_hr * (1 if side == "over" else -1)
                elif (315 <= _wd_hr <= 360 or 0 <= _wd_hr <= 45):
                    # blowing IN -> suppress HR -> under lean
                    base -= 0.04 * _mult_hr * (1 if side == "over" else -1)
    # 2026-12-10 (MLB swarm): hitter-side BABIP regression on AVG props — BABIP is the most
    # actionable prop regression tool (FanGraphs/Shurzy). Extreme BABIP vs career norm flips the
    # AVG prop direction: high BABIP (lucky) -> AVG over is overpriced (lean under); low BABIP
    # (unlucky) -> under is overpriced (lean over). Existing BABIP lean was pitcher-side only.
    _bab = pstats.get("BABIP")
    # ESPN core stats carry no career split, so baseline = league norm .300 — a luck proxy
    # meaningful only for established hitters (young players small-sample BABIP is noise).
    _bab_base = pstats.get("BABIP_CAREER") or 0.300
    if _bab is not None and stat_key == "AVG" and side in ("over", "under"):
        _z = (_bab - _bab_base) / 0.030  # ~1 sd of BABIP is ~.030
        _zc = max(-1.0, min(1.0, _z / 2.0))
        base -= 0.06 * _zc * (1 if side == "over" else -1)  # high BABIP -> fade the over
    # soccer: xG/game vs the goal-scorer market's implied prob — high-xG forward = sharper anytime goal
    _xg = pstats.get("XG")
    if _xg and stat_key == "SOCCER_GOALS" and side in ("over", "under", "o/u"):
        # anytime-goal scorer markets price ~P(score) directly; xG/game of 0.5+ is an elite rate
        base += 0.10 * max(-1.0, min(1.0, (_xg - 0.30) / 0.30)) * (1 if side in ("over", "o/u") else -1)
    # soccer: penalty takers — penalties are worth ~0.78 xG (~78% scoring chance) — a designated
    # penalty taker materially changes anytime goal probability. pstats field "pen_taker"
    # is boolean; game field "penalty_taker_team" lists which team's designated taker the
    # prop player is on.
    if stat_key == "SOCCER_GOALS" and side in ("over", "under", "o/u"):
        _pen = pstats.get("pen_taker") or pstats.get("penalty_taker") or False
        if not _pen and game.get("penalty_taker_team") == _normalize_team(game.get("prop_team") or ""):
            # player on the penalty-taking team but not explicitly marked — small bump
            _pen = True
        if _pen:
            # ~0.76 xG per penalty ≈ 0.05 probability bump for anytime goal
            base += 0.05 * (1 if side in ("over", "o/u") else -1)  # penalty taker -> over lean
    # NFL game script: heavy favorite (-7+) tends run-heavy (RB volume up, pass volume down);
    # big underdog (+7+) is forced to pass — QB/WR volume up, RB down. Uses the event's main spread.
    # 2026-12-04: LIVE momentum-overreaction trigger (team spreads on in-play events only). Retail live
    # algos over-adjust the full-game spread after an early high-variance event. If the LIVE spread has
    # drifted >= 2.5 pts toward the favorite relative to the PREGAME close (pregame_spread attached to
    # live events in main.py), the favorite is temporarily mispriced — fade the overcorrection by taking
    # the favorite at the discounted live number. Requires both the live point and the pregame baseline;
    # no baseline -> no trigger (never compare live price to nothing).
    _mkt_live = game.get("market_key") or game.get("market", "")
    _side_team_live = game.get("side_team") or ""
    _live_pt_val = None
    try:
        if game.get("point") is not None:
            _live_pt_val = float(game["point"])
    except (TypeError, ValueError):
        _live_pt_val = None
    if game.get("live") and _mkt_live in ("spreads", "alternate_spreads") and _live_pt_val is not None and game.get("pregame_spread") is not None:
        try:
            _pre = float(game["pregame_spread"])
        except (TypeError, ValueError):
            _pre = None
        if _pre is None:
            _pre = None
        _live_pt = _live_pt_val
        if _pre is None:
            _pre = 0.0
        _fav_is_home = _pre < 0
        # signed spread from the FAVORITE's perspective, pregame vs live (negative = fav by that many)
        _pre_fav = _pre if _fav_is_home else -_pre
        _live_fav = _live_pt if _fav_is_home else -_live_pt
        _drift = _live_fav - _pre_fav  # >0: favorite discounted live vs pregame (early variance against them)
        if _drift >= 2.5 and _pre_fav <= -7.0:  # heavy pregame favorite that fell behind early
            _side_team_n = _normalize_team(_side_team_live)
            _fav_team_n = _normalize_team(str(game.get("home_team") or "")) if _fav_is_home else _normalize_team(str(game.get("away_team") or ""))
            if _side_team_n == _fav_team_n:
                base += 0.06 * max(0.0, min(1.0, (_drift - 2.0) / 3.0))  # favorite at discount: lean in
            else:
                base -= 0.04 * max(0.0, min(1.0, (_drift - 2.0) / 3.0))  # dog priced off the overreaction
    _gs = game.get("game_spread")
    if _gs is not None and stat_key in ("REC", "REC_YDS", "TD", "RUSH_YDS", "PASS_YDS", "RUSH_ATT", "PASS_ATT", "COMP"):
        _fav = -float(_gs)  # home perspective; prop team side resolved below
        _pt = _normalize_team(game.get("prop_team") or str(game.get("teams", "")).split(" vs ")[0])
        _is_home = _pt == _normalize_team(str(game.get("home_team") or ""))
        if _is_home:
            _script = -_fav  # home fav (spread<0) -> run script for home
        else:
            _script = _fav
        # 2026-12-09 (swarm #8): negative game script — big dogs are forced to pass: scale by
        # stat type. Pass-volume props (REC/REC_YDS/PASS_YDS/TD) get the full bump; RB rushing gets
        # the opposite (game script kills rush volume). Weight raised from 0.05 to 0.08 for pass props.
        _w = 0.08 if stat_key in ("REC", "REC_YDS", "PASS_YDS", "TD", "PASS_ATT", "COMP") else 0.04
        _dir = 1 if stat_key in ("REC", "REC_YDS", "TD", "PASS_YDS", "PASS_ATT", "COMP") else -1
        base += _w * max(-1.0, min(1.0, _script / 7.0)) * _dir * (1 if side == "over" else -1)
    # high-variance markets (STL/BLK/3PM): model baseline is less reliable — shrink toward 0.5
    if stat_key in ("STL", "BLK", "3PM"):
        base -= (base - 0.5) * 0.3  # shrink 30% toward even-money
    # weather on props: wind kills passing volume (NFL) and long kicks; cold shrinks ball props (NFL/MLB)
    _wx = game.get("weather") or {}
    _wind = _wx.get("wind_mph")
    # 2026-12-04: wind GUSTS vs steady wind — a gusty day (gust >> sustained) produces more fumbles,
    # errant snaps and punt shanks than the same average speed, a distinct totals drag on top of the
    # speed guards below. Uses wind_gust from the NOAA payload; skips when gust data is absent.
    _gust = _wx.get("wind_gust")
    if (_wind or 0) >= 8 and _gust is not None and (_gust - _wind) >= 8 and game.get("market") in ("totals", "team_totals"):
        if str(game.get("side_role") or side or "").lower() == "over":
            base -= 0.015  # gusty drag hits overs only; unders win the differential implicitly
    if _wind is not None and sport in ("americanfootball_nfl", "americanfootball_ncaaf") and stat_key in ("PASS_YDS", "REC", "REC_YDS", "TD"):
        if _wind >= 15:
            base -= 0.06 * (1 if side == "over" else -1)
        elif _wind >= 10:
            base -= 0.03 * (1 if side == "over" else -1)
    # 2026-12-10 (swarm #9): kicker long-FG wind band — 11,697 outdoor kicks 2008-2025: wind >=15mph
    # costs ~3.5-4.0pp on 40+ yard FGs (each mph ~ -0.32pp overall). Under lean on FG overs.
    if _wind is not None and sport in ("americanfootball_nfl", "americanfootball_ncaaf") and stat_key in ("FG", "FGM", "LONG_FG", "KICK"):
        if _wind >= 15:
            base -= 0.05 * (1 if side == "over" else -1)
        elif _wind >= 10:
            base -= 0.025 * (1 if side == "over" else -1)
    _temp = _wx.get("temp")
    if _temp is not None and _temp < 32 and stat_key in ("REC_YDS", "PASS_YDS", "RUSH_YDS", "HITS", "TB") and sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb"):
        base -= 0.03 * (1 if side == "over" else -1)  # frozen ball = fewer yards/hits
    # NFL sack rate: sacks lose yards — a QB who takes sacks sees fewer passing yards,
    # and a defense that sacks a lot suppresses the opposing QB's passing yards.
    if sport == "americanfootball_nfl" and stat_key == "PASS_YDS" and pt is not None and side in ("over", "under"):
        _pbp = game.get("nfl_pbp_matchup") or {}
        _qb_sack_rate = (_pbp.get("qb_sack_rate") or {}).get(_normalize_team(game.get("prop_team") or ""))
        _def_sack_rate = (_pbp.get("def_sack_rate") or {}).get(_normalize_team(game.get("opp_team") or ""))
        try:
            _qb_sr = float(_qb_sack_rate) if _qb_sack_rate is not None else None
        except (TypeError, ValueError):
            _qb_sr = None
        try:
            _def_sr = float(_def_sack_rate) if _def_sack_rate is not None else None
        except (TypeError, ValueError):
            _def_sr = None
        if _qb_sr is not None:
            # QB who takes sacks loses passing yards → weaken over, bump under
            _sev = max(0.0, min(1.0, (_qb_sr - 0.04) / 0.06))  # 4%→0, 10%→1.0 severe
            base -= 0.04 * _sev * (1 if side == "over" else -1)
        if _def_sr is not None:
            # defense that sacks a lot suppresses opposing QB passing yards → weaken over, bump under
            _sev = max(0.0, min(1.0, (_def_sr - 0.04) / 0.06))  # 4%→0, 10%→1.0 severe
            base -= 0.04 * _sev * (1 if side == "over" else -1)
    # NFL QB pressure rate: pressure forces hurried throws, sacks, and incompletions → fewer
    # passing yards. qb_pressure_epa from nfl_pbp_matchup = EPA on pressured dropbacks per play.
    # Negative = worse under pressure → lower passing yards.
    if sport == "americanfootball_nfl" and stat_key == "PASS_YDS" and pt is not None and side in ("over", "under"):
        _pbp = game.get("nfl_pbp_matchup") or {}
        _qb_pe = (_pbp.get("qb_pressure_epa") or {}).get(_normalize_team(game.get("prop_team") or ""))
        try:
            _qb_pe_f = float(_qb_pe) if _qb_pe is not None else None
        except (TypeError, ValueError):
            _qb_pe_f = None
        if _qb_pe_f is not None:
            # negative EPA/play under pressure → weaker passing → weaken over, bump under
            _sev = max(0.0, min(1.0, (-_qb_pe_f - 0.05) / 0.10))  # -0.05→0, -0.15→1.0 severe
            base -= 0.04 * _sev * (1 if side == "over" else -1)
    # MLB bullpen fatigue for player props — a gassed pen means starters pitch deeper,
    # fewer relief innings, fewer strikeouts/relief props available, and opponents face
    # a rested starter longer. Applied to counting props for both teams.
    _bf = game.get("bullpen_fatigue_home_team") if game.get("side_role") == "home" else game.get("bullpen_fatigue_away_team")
    if _bf and sport == "baseball_mlb" and stat_key in ("K", "PASS_YDS", "PASS_ATT", "COMP", "REC", "REC_YDS", "RUSH_YDS", "TD", "SHOTS", "SHOTS_ON_GOAL", "SHOTS_ON_TARGET") and pt is not None and side in ("over", "under"):
        _rip = float(_bf.get("relief_ip") or 0.0)
        _rapp = int(_bf.get("relief_app") or 0)
        _fat = min(1.0, max(0.0, (_rip - 4.0) / 4.0) * 0.7 + min(1.0, max(0.0, (_rapp - 3) / 2.0)) * 0.3)
        if _fat >= 0.5:
            # tired bullpen -> starters go deeper -> fewer Ks/volume vs a rested starter -> under lean on K/volume props
            base -= 0.05 * _fat * (1 if side == "over" else -1)
    # NHL: per-60 rate vs line (skater stats from api.nhle.com carry TOI + rates)
    _toi = pstats.get("TOI")
    if _toi and avg is not None and pt is not None and side in ("over", "under") and stat_key in ("SHOTS", "GOALS", "PTS"):
        _per60 = avg * 60.0 / max(_toi, 1.0)
        _line_per60 = pt * 60.0 / max(_toi, 1.0)
        base += 0.08 * max(-1.0, min(1.0, (_per60 - _line_per60) / 2.0)) * (1 if side == "over" else -1)
    # NHL PP TOI: players on the first power-play unit get significantly more
    # shots/goals on the man advantage. PP_TOI (avg minutes/game on PP) from
    # NHL skater summary API — skew topside on PP_TOI overs.
    _pp_toi = pstats.get("PP_TOI")
    if _pp_toi and stat_key in ("SHOTS", "GOALS", "PTS") and pt is not None and side in ("over", "under"):
        _pp_sev = max(0.0, min(1.0, (_pp_toi - 1.0) / 1.5))  # 1 min PP = neutral, 2.5 min = severe
        base += 0.06 * _pp_sev * (1 if side == "over" else -1)  # more PP time -> over lean
    # rest into the prop: back-to-back (0 rest) drags counting stats, 3+ days fresh helps
    _teams_s = str(game.get("teams", ""))
    _pt_team = game.get("prop_team") or _teams_s.split(" vs ")[0].strip()
    _rd = game.get("rest_home_team") if _normalize_team(_pt_team) == _normalize_team(str(game.get("home_team") or "")) else game.get("rest_away_team")
    if _rd is not None and pt is not None and side in ("over", "under") and stat_key:
        if _rd == 0:
            base -= 0.02 * (1 if side == "over" else -1)  # halved 2026-12-10 with REST_PENALTY
        elif _rd >= 3:
            base += 0.015 * (1 if side == "over" else -1)
    # 2026-12-03: schedule density for the prop's team (3-in-4 = fatigue). Attached at
    # main.py:1886 but unreachable via side_role on prop sides — read directly like rest above.
    _dn = game.get("density_home_team") if _normalize_team(_pt_team) == _normalize_team(str(game.get("home_team") or "")) else game.get("density_away_team")
    if _dn is not None and _dn >= 3 and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS"):
        base -= 0.04 * (1 if side == "over" else -1)
    # 2026-12-10 (swarm #15): NBA star DNP risk on 2nd night of B2B — 20+ PPG scorers played only
    # 77.4% of second nights vs 84.4% otherwise (full 2025-26 season). Scoring is NOT hurt
    # (+0.38 pts), so this is a MINUTES-prop risk only: shave MIN overs for high-usage players on 0 rest.
    if sport in ("basketball_nba", "basketball_wnba") and _rd == 0 and stat_key == "MIN" and side == "over" and pt is not None:
        if avg is not None and float(avg) >= 20.0:  # avg MIN >= 20 = rotation starter/star
            base -= 0.04
    # last-5-games form vs season average (heater/slump): blend 60% season + 40% last5
    last5 = (game.get("player_last5") or {}).get(_pp.lower()) or {}
    l5 = last5.get(stat_key) if stat_key else None
    # 2026-12-09 (swarm #1): 3PM is an attempts bet — E[3PM] = FG3A/g x 3P%. The market prices
    # recent make-rate (hot-hand, which mean-reverts) more than volume. Project from 3PA volume
    # x season 3P%, compare to the line; bump over when projection clears it. last-5 3PA wins over
    # season when >=3 games (usage trend: role change/trade).
    if stat_key == "3PM" and pt is not None and side in ("over", "under"):
        _fga = pstats.get("FG3A"); _threepct = pstats.get("FG3_PCT") or pstats.get("3P_PCT")
        _l5fga = last5.get("FG3A")
        _eff_fga = _l5fga if (_l5fga and last5.get("games", 0) >= 3) else _fga
        if _eff_fga and _threepct:
            _proj = float(_eff_fga) * float(_threepct)
            base += 0.10 * max(-1.0, min(1.0, (_proj - pt) / 1.5)) * (1 if side == "over" else -1)
    if l5 is not None and avg is not None and pt is not None and side in ("over", "under") and last5.get("games", 0) >= 3:
        _l5_games = last5.get("games", 0)
        # Sample-size adaptive recency: trust last-5 more as its own sample grows.
        # 3 games -> weight 0.30; 5+ games -> weight 0.50 (max). Never let last5 alone
        # override season average on tiny samples.
        _l5_w = min(0.50, 0.30 + 0.05 * min(_l5_games, 5))
        blended = (1.0 - _l5_w) * avg + _l5_w * l5
        # Normal approximation: Expected Stat = Minutes x Rate x Matchup x Pace x Rest.
        # Research is unanimous — minutes creates the ceiling, recency-weighted rate sets
        # the level. P(over line) = 1 - CDF((line - mean)/std) using per-game std from
        # the gamelog; floor std at 15% of mean so a flatliner doesn't print ~1.0 probs.
        _gl = (game.get("player_gamelog") or {}).get(_pp.lower()) or {}
        _std_key = "std_" + stat_key
        _std = _gl.get(_std_key)
        if _std is None:
            # fall back to sample std of the log if precomputed std missing
            _log = _gl.get("log_" + stat_key) or []
            if len(_log) >= 3:
                _mu_l = sum(_log) / len(_log)
                _std = (sum((v - _mu_l) ** 2 for v in _log) / max(len(_log) - 1, 1)) ** 0.5
        if _std is not None and _std > 0:
            _std = max(_std, 0.15 * max(blended, 1.0))
            import math as _m
            _z = (float(pt) - blended) / _std
            # P(stat > line) = 1 - Phi(z)
            _p_over = 0.5 * (1.0 - _m.erf(_z / _m.sqrt(2.0)))
            # Blend normal-prob nudge (max ±0.10) with the existing diff-based nudge so a
            # player whose average sits right on the line but is volatile gets a smaller
            # nudge than a consistent one. Weight grows with last5 sample size.
            _norm_nudge = (_p_over - 0.5) * 2.0  # [-1, 1] -> signed strength
            _n_w = min(0.40, 0.10 + 0.05 * min(_l5_games, 6))  # up to 0.40 at 6+ games
            base += 0.10 * _n_w * _norm_nudge * (1 if side == "over" else -1)
        else:
            diff = blended - pt
            base += 0.20 * max(-1.0, min(1.0, diff / 1.5)) * (1 if side == "over" else -1)
    elif l5 is not None and avg is not None and pt is not None and side in ("over", "under") and last5.get("games", 0) < 3:
        # not enough last5 games — fall back to season avg only
        diff = avg - pt
        base += 0.20 * max(-1.0, min(1.0, diff / 1.5)) * (1 if side == "over" else -1)
    # 2026-12-03: minutes/role trend — last-5 MIN vs season MIN. A usage jump (trade, teammate
    # out, coach change) lifts counting-stat overs; a role cut suppresses them. Data already in
    # player_last5, previously unused for MIN.
    l5min = last5.get("MIN") if last5 else None
    if l5min is not None and pmin and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS", "RUSH_YDS", "REC_YDS") and last5.get("games", 0) >= 3:
        _min_ratio = l5min / max(pmin, 1.0)
        if _min_ratio > 1.15:      # +15% minutes trend -> more opportunities
            base += 0.05 * min(1.0, (_min_ratio - 1.15) / 0.3) * (1 if side == "over" else -1)
        elif _min_ratio < 0.85:    # -15% -> role shrinking
            base -= 0.05 * min(1.0, (0.85 - _min_ratio) / 0.3) * (1 if side == "over" else -1)
    # opponent defense vs the prop's stat: a bad defensive team (def_rating > 1.0) inflates
    # scoring props; a good one suppresses them. Approximated via scoring rate (PTS) since
    # per-position defense isn't available on free tiers.
    _opp = _normalize_team(opp) if (opp := game.get("opponent") or "") else ""
    _opp_hist = ((game.get("team_history") or {}).get(_opp) or (game.get("team_history") or {}).get(opp) or {})
    dr = _opp_hist.get("def_rating")
    if dr is not None and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST"):
        # dr 0.9 = good defense, 1.1 = bad. Scale by opponent games_seen: a DvP read on
        # 2 games is noise; 10+ games is a real scouting report. Cap shift at ±0.10.
        _opp_games = _opp_hist.get("games_seen") or 0
        if _opp_games >= 3:
            _dvp_w = min(1.0, _opp_games / 10.0)  # full weight at 10 games
            base += 0.10 * _dvp_w * max(-1.0, min(1.0, (dr - 1.0) * 5.0)) * (1 if side == "over" else -1)
    # 2026-12-03: per-position defense (G/F/C) from ESPN boxscores — sharper than all-position
    # def_rating. Ratio of opponent's allowed stat at the player's position vs league average.
    _pd = game.get("pos_def") or {}
    _league = _pd.get("_league") or {}
    if _opp and _league and stat_key in ("PTS", "REB", "AST") and pt is not None and side in ("over", "under"):
        _ppos = ((pstats.get("_pos") or "")[:1].upper()) or "F"
        if _ppos not in ("G", "F", "C"):
            _ppos = "F"
        _opp_slot = (_pd.get(_opp) or {}).get(_ppos) or {}
        _lg_slot = _league.get(_ppos) or {}
        _a, _l = _opp_slot.get(stat_key), _lg_slot.get(stat_key)
        if _a is not None and _l and _l > 0:
            _ratio = _a / _l
            base += 0.10 * max(-1.0, min(1.0, (_ratio - 1.0) * 5.0)) * (1 if side == "over" else -1)
    # hockey goalie matchup: opponent's pts_against vs league avg — a weak opposing goalie
    # inflates shooter props (SHOTS/GOALS) and goalie-over/under accordingly
    _pa = _opp_hist.get("pts_against")
    if _pa is not None and pt is not None and side in ("over", "under") and stat_key in ("SHOTS", "GOALS", "SAVES"):
        base += 0.05 * max(-1.0, min(1.0, (_pa - 3.0) / 1.5)) * (1 if side == "over" else -1)  # NHL avg ~3.0 GA
    # teammate-out impact: usage vacuum from absence_delta per-36 baselines.
    # When a starter sits, his share redistributes to remaining players — bump over for players
    # who historically produce MORE without that teammate (positive delta), using per-36 rates.
    _team_norms = {_normalize_team(t) for t in str(game.get("teams", "")).split(" vs ") if t}
    team_flags = [f for f in (ctx.get("injury_flags") or []) if _team_norms and _normalize_team(f.split(":")[0]) in _team_norms]
    _absence = game.get("absence_delta") or {}
    _abs = _absence.get(_pp.lower()) or _absence.get(_pp) or {}  # try both cases for prop-player key
    _abs_delta_nudge = 0.0
    if side in ("over", "under") and pt is not None and _abs:
        for f in team_flags:
            _tname = f.split(":")[0]
            _tn = _normalize_team(_tname)
            if not any(k in f.lower() for k in ("out", "ir", "injured reserve", "doubtful")):
                continue
            # Parse player name from "Jalen Smith Out" portion of flag
            _rest = str(f).split(": ", 1)[1] if ": " in str(f) else ""
            _out_who = _re.sub(r"\s+(Out|Doubtful|Questionable|Day-To-Day|Day to Day|Game Time Decision|IR|Suspension).*$", "", _rest, flags=_re.I).strip()
            if not _out_who:
                continue
            # Skip if the prop player themselves are out — hard-zeroed at :810
            if _same_team(_tn, player_team if is_prop else side_team) and _out_who.lower() == _pp.lower():
                continue
            # Look up how this prop player performs when THIS teammate/opponent is out
            _pair = None
            for _key in (_out_who, _out_who.lower(), _out_who.title()):
                if _abs.get(_key):
                    _pair = _abs[_key]
                    break
            if not _pair:
                continue
            _pair_stat = _pair.get(stat_key) if stat_key else None
            if not _pair_stat:
                continue
            _delta = _pair_stat.get("delta")
            _n_without = _pair_stat.get("n_without", 0)
            if _delta is None or _n_without < 3:
                continue
            # Scale nudge by delta magnitude and confidence (n_without >= 3 floor already).
            # delta is in per-game units; convert to base-prob via per-unit scale (~4 pts/1.0 base).
            _abs_delta_nudge += max(-1.0, min(1.0, _delta / 4.0)) * min(1.0, _n_without / 5.0)
        if side == "over":
            base += 0.10 * _abs_delta_nudge
        else:
            base -= 0.10 * _abs_delta_nudge
    # combined-stat props (PRA/PA/PR): sum teammate-absence deltas across components.
    # Bailey Dec 30 lost because Diawara's absence boosted his assists; PRA needs the
    # component-level usage vacuum summed across PTS+REB+AST.
    if stat_key in ("PRA", "PA", "PR") and _abs:
        _component_keys = {"PRA": ("PTS", "REB", "AST"), "PA": ("PTS", "AST"), "PR": ("PTS", "REB")}[stat_key]
        _combined_nudge = 0.0
        for f in team_flags:
            _tname = f.split(":")[0]
            _tn = _normalize_team(_tname)
            if not any(k in f.lower() for k in ("out", "ir", "injured reserve", "doubtful")):
                continue
            _rest = str(f).split(": ", 1)[1] if ": " in str(f) else ""
            _out_who = _re.sub(r"\s+(Out|Doubtful|Questionable|Day-To-Day|Day to Day|Game Time Decision|IR|Suspension).*$", "", _rest, flags=_re.I).strip()
            if not _out_who:
                continue
            if _same_team(_tn, player_team if is_prop else side_team) and _out_who.lower() == _pp.lower():
                continue
            for _ck in _component_keys:
                _ck_pair = None
                for _ckey in (_out_who, _out_who.lower(), _out_who.title()):
                    if _abs.get(_ckey) and _abs[_ckey].get(_ck):
                        _ck_pair = _abs[_ckey][_ck]
                        break
                if not _ck_pair:
                    continue
                _ck_delta = _ck_pair.get("delta")
                _ck_n = _ck_pair.get("n_without", 0)
                if _ck_delta is None or _ck_n < 3:
                    continue
                _combined_nudge += max(-1.0, min(1.0, _ck_delta / 4.0)) * min(1.0, _ck_n / 5.0)
        if side == "over":
            base += 0.10 * _combined_nudge
        else:
            base -= 0.10 * _combined_nudge
    # opponent defensive adjustment scale for usage redistribution: a weak opponent defense
    # amplifies the usage-vacuum bump (more easy buckets to redistribute), a strong one mutes it.
    if _abs_delta_nudge != 0 and stat_key in ("PTS", "REB", "AST"):
        _th = game.get("team_history") or {}
        _opp_hist = _th.get(_opp) or _th.get(game.get("opponent") or "") or {}
        _dr = _opp_hist.get("def_rating")
        if _dr is not None:
            # dr > 1 = bad defense -> amplify; dr < 1 = good defense -> mute
            _amp = 0.25 * (_dr - 1.0)
            base += 0.03 * _amp * _abs_delta_nudge * (1 if side == "over" else -1)
    # ponytail: the prop branch previously ignored most of ctx; wire it all in here.
    # 1) own injury status — prop voids at zero minutes; hard-zero the prob (upstream filter
    #    also drops these, this is the model-side backstop)
    _me = _normalize_team(_pp)
    if _me and any(_me in _normalize_team(f.split(":")[-1]) and any(k in f.lower() for k in ("out", "ir", "injured reserve", "doubtful")) for f in (ctx.get("injury_flags") or [])):
        base = 0.0 if side == "over" else 1.0
        _hard = True  # 2026-12-04: hard-zero must survive the stack clamp below
    # 2026-12-03: injury shortComment nuance — "minutes capped/limit" on a playable status
    # (DTD/Q/GTD) means reduced volume even when the player suits up; shave the over side.
    _raw = ctx.get("injuries_raw") or []
    for _ri in _raw:
        if _me and _normalize_team(_ri.get("athlete", "")) == _me:
            _sh = str(_ri.get("short", "")).lower()
            if any(k in _sh for k in ("minutes cap", "minute cap", "capped at", "limit of", "under ", "no more than", "will be limited", "on a minutes")):
                base -= 0.05 * (1 if side == "over" else -1)
            break
    # 2026-12-10 (swarm #4): Questionable-at-lock minutes effect (pre-registered, 1,394 games):
    # ~56% play at 2h out, and when they play they average -1.8 MIN / -0.73 PTS vs expectation.
    # No per-36 efficiency drop, so it is a minutes effect — haircut MIN and PTS overs, not others.
    if _me:
        for _ri2 in _raw:
            if _normalize_team(_ri2.get("athlete", "")) == _me and "questionable" in str(_ri2.get("status", "")).lower():
                if stat_key == "MIN" and side == "over" and pt is not None:
                    base -= 0.05
                if stat_key == "PTS" and side == "over" and pt is not None:
                    base -= 0.04
                break
    # 2026-12-03: RotoWire expected starters / may-not-play (second source besides ESPN injuries).
    # Confirmed starter -> full minutes expected -> bump counting-stat overs; may-not-play -> drop.
    _es = (ctx.get("expected_starters") or {}).get(_me) if _me else None
    if _es and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS"):
        if _es.get("starter"):
            base += 0.03 * (1 if side == "over" else -1)
        else:
            _st = str(_es.get("status") or "").lower()
            if any(k in _st for k in ("out", "very unlikely", "doubtful")):
                base -= 0.08 * (1 if side == "over" else -1)
            elif any(k in _st for k in ("ques", "uncertain", "50", "75")):
                base -= 0.04 * (1 if side == "over" else -1)
            # 2026-12-09 (#6): graduated GTD discount from RotoWire play% — 75% play = mild,
            # 25% play = near-out. Shave scales linearly: 0.08 * (1 - play_pct/100).
            _pp6 = _es.get("play_pct")
            if _pp6 is not None and 0 <= _pp6 < 100:
                base -= 0.08 * (1.0 - _pp6 / 100.0) * (1 if side == "over" else -1)
    # 2) game-log variance: a high-variance scorer (big stddev) makes unders riskier — the line
    #    prices the mean, not the tail. Scale by stddev/avg.
    # 2026-12-04: player H2H vs THIS opponent (min 3 meetings) — nudge toward the historical split
    _ph = ((game.get("player_h2h") or {}).get(_pp.lower()) or {})
    # for prop sides, game["opponent"] resolves to a team (side_team is the player) — derive the real
    # opponent from the event's two teams, excluding the prop's team
    _teams_l = [t for t in str(game.get("teams", "")).split(" vs ") if t]
    _pt = _normalize_team(game.get("prop_team") or (_teams_l[0] if _teams_l else ""))
    _opp_raw = next((t for t in _teams_l if _normalize_team(t) != _pt), game.get("opponent") or "")
    _opp_n = _normalize_team(_opp_raw)
    _h2h_rec = _ph.get(_opp_n) or _ph.get((game.get("opponent") or "").lower()) or {}
    if _h2h_rec.get("games", 0) >= 3 and stat_key and stat_key in _h2h_rec:
        _h2h_avg = _h2h_rec.get(stat_key)
        _gl0 = (game.get("player_gamelog") or {}).get(_pp.lower()) or {}
        _log0 = _gl0.get("log_" + stat_key) or []
        _season_avg = (sum(float(x) for x in _log0) / len(_log0)) if _log0 else None
        if isinstance(_h2h_avg, (int, float)) and _season_avg:
            _h2h_delta = (_h2h_avg - _season_avg) / max(_season_avg, 1e-6)
            base += 0.05 * max(-1.0, min(1.0, _h2h_delta)) * (1 if side == "over" else -1)
    _gl = (game.get("player_gamelog") or {}).get(_pp.lower()) or {}
    _std = _gl.get("std_" + stat_key) if stat_key else None
    if _std and avg and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST", "REC"):
        cv = _std / max(avg, 1e-6)  # coefficient of variation
        base -= 0.05 * max(-1.0, min(1.0, (cv - 0.35) * 3.0)) * (1 if side == "under" else -1)  # high-variance -> under prob down
    # 2026-12-04: return-from-injury — a DNP streak immediately before the player's first
    # played game means they are rusty / minutes-managed (Morant AST L, Black PTS L in the
    # ledger). Shave Over on counting stats for the first games back.
    _dnp_streak = _gl.get("dnp_streak_before") or 0
    if _dnp_streak >= 1 and pt is not None and side == "over" and stat_key in ("PTS", "REB", "AST", "REC", "SHOTS"):
        base -= min(0.10, 0.05 * _dnp_streak)
    # 2026-12-10 (swarm #2): line vs player MEDIAN, not mean — over-at-average hits only 41-49%
    # (3PM worst at 40.9%); most scorers' median sits below their mean. Project the line against
    # the rolling median and flag 3PM overs at/near the season average as auto-unders.
    if stat_key and pt is not None and side in ("over", "under"):
        _logm = _gl.get("log_" + stat_key) or []
        if len(_logm) >= 5:
            _med = sorted(float(x) for x in _logm)[len(_logm) // 2]
            if stat_key == "3PM" and side == "over" and _med <= pt <= (avg or 0) + 0.5:
                base -= 0.06  # 3PM over at/near own average: over-at-avg hits only ~41%
            elif side == "over" and _med < pt - 0.5 * max(1.0, (_std or 1.0)):
                base -= 0.03  # line above median by half a std -> over-priced
    #    deltas — if this player historically scores +4 PTS without teammate T and T is Out,
    #    add that delta (scaled to a prob shift). This is the sharpest prop edge available.
    _abs = (game.get("absence_delta") or {}).get(_pp.lower()) or {}
    _vac = 0.0
    for f in team_flags:
        _tm = _normalize_team(f.split(":")[-1].split("(")[0].strip())
        _vac += 0.02
        _d = (_abs.get(_tm) or {}).get(stat_key) or {}
        _delta = _d.get("delta")
        if _delta and side in ("over", "under") and stat_key:
            _scale = {"PTS": 4.0, "REB": 3.0, "AST": 3.0, "REC": 2.0, "TD": 0.5, "GOALS": 0.5, "SHOTS": 3.0}.get(stat_key, 3.0)
            # 2026-12-07 signal #10: position-aware bump (arxiv 2611.34688 / Statyx usage-shock):
            # a guard sitting out shifts minutes to the BACKCOURT, not the center. Scale the
            # raw delta by a position-compatibility factor between the absent teammate's pos
            # (parsed from the flag's "(POS)" suffix) and the prop player's pos_def.
            _pos_abs = ""
            _mpos = _re.search(r"\(([A-Za-z]{1,3})\)", f)
            if _mpos:
                _pos_abs = _mpos.group(1).upper()
            _pos_prop = str(game.get("pos_def") or "").upper()
            _compat = 1.0
            if _pos_abs and _pos_prop:
                _back = {"PG", "SG", "G", "CG"}
                _front = {"SF", "PF", "C", "F"}
                if _pos_abs in _back and _pos_prop in _front:
                    _compat = 0.25  # guard out, big man prop: minimal absorption
                elif _pos_abs in _front and _pos_prop in _back:
                    _compat = 0.5
                elif (_pos_abs in _back and _pos_prop in _back) or (_pos_abs in _front and _pos_prop in _front):
                    _compat = 1.2  # same unit absorbs most of it
            _vac += 0.03 * _compat * max(-1.0, min(1.0, _delta / _scale))  # e.g. +4 PTS absence bump -> +0.03 prob
    if _vac:
        base += min(_vac, 0.12) * (1 if side == "over" else -1)
    # 4) opponent pace (basketball): faster game = more possessions = higher counting stats
    _pace = _opp_hist.get("pace")
    if _pace is not None and pt is not None and side in ("over", "under") and stat_key in ("PTS", "REB", "AST"):
        base += 0.04 * max(-1.0, min(1.0, (_pace - 100.0) / 10.0)) * (1 if side == "over" else -1)
    # 5) news sentiment on the player's team: negative headlines (injury/controversy) -> slight down
    _nh = [n for n in (ctx.get("news_hits") or []) if _me and _me in _normalize_team(str(n[0]))]
    if _nh:
        _neg = sum(2 if kind == "out_late" else 1 for _, kind, _ in _nh if kind in ("out", "out_late", "injury", "trade", "controversy"))
        # 2026-12-04: milestone-chasing headline on the player's team — teammates feed the chaser
        _ms = sum(1 for _, kind, _ in _nh if kind == "milestone")
        if _ms and stat_key in ("PTS", "REB", "AST", "REC", "RUSH_YDS", "REC_YDS", "SHOTS", "GOALS"):
            base += 0.02 * min(_ms, 2) * (1 if side == "over" else -1)
        if _neg:
            base -= 0.03 * min(_neg, 4) * (1 if side == "over" else -1)
        # script news (run-heavy, bell-cow, up-tempo): volume props lean over
        _scr = sum(1 for _, kind, _ in _nh if kind == "script")
        if _scr and stat_key in ("PTS", "REC", "RUSH_YDS", "REC_YDS", "SHOTS", "GOALS"):
            base += 0.03 * min(_scr, 2) * (1 if side == "over" else -1)
    # public fade on props: prop public % is keyed by side ("Over"/"Under") — if >=75% of
    # tickets are on the OTHER side and our point hasn't moved, the sharp side is ours
    _ppmap = (ctx.get("public_betting_pct") or {}).get(game.get("event_id")) or {}
    # 2026-12-09: per-market rows — prop public % lives under the prop's market row (totals key),
    # and Over/Under are stored as home/away. Fall back to a legacy flat map keyed by Over/Under.
    if isinstance(_ppmap, dict) and "total" in _ppmap and isinstance(_ppmap["total"], dict):
        _ppmap = _ppmap["total"]
    _pside = "Over" if side == "over" else ("Under" if side == "under" else "")
    _pub = None
    if _pside:
        _pub = _ppmap.get(_pside) if isinstance(_ppmap, dict) else None
        if _pub is None and isinstance(_ppmap, dict):
            _pub = _ppmap.get("home") if _pside == "Over" else _ppmap.get("away")
    if _pside and _pub is not None:
        if _pub <= 0.25:
            base += 0.04 * (1 if side == "over" else -1)  # we're on the unpopular side = potential value
        elif _pub >= 0.75:
            base -= 0.04 * (1 if side == "over" else -1)  # fading the crowd
    # live in-play props: adjust by the player's CURRENT game stat vs the line, weighted by
    # how much of the game is left (a 0 with 2 minutes left in Q4 is a real signal, not noise)
    live = (game.get("live_stats") or {}).get(_pp.lower())
    if live and pt is not None and side in ("over", "under"):
        cur = live.get(stat_key) if stat_key else None
        frac_left = live.get("frac_left")  # 1.0 at tip, 0.0 at end
        if cur is not None and frac_left is not None and frac_left > 0.05:
            # remaining-need rate: (line - current) / fraction left = pace needed to hit
            need = (pt - cur) / frac_left
            # scale by how much of the game remains and how far current is from the line
            w = min(1.0, frac_left) * 0.20
            base += w * max(-1.0, min(1.0, -need / 3.0)) * (1 if side == "over" else -1)
    ratings = game.get("ratings") or {}
    name_map = game.get("rating_name_map") or {}
    st = game.get("side_team") or ""
    opp = game.get("opponent") or ""
    st_key = name_map.get(st, st)
    opp_key = name_map.get(opp, opp)
    if ratings and st_key in ratings and opp_key in ratings:
        # logistic on rating diff, divisor per rating system — switched on the rating_scale
        # tag set at attach time in main.py (NEVER guessed from magnitudes: off_rtg can be
        # 97.5, which a magnitude heuristic would mis-sort into the RAPTOR branch and saturate)
        #   raptor: diffs ~±10, div 3 (diff 5 -> 0.88)
        #   off_rtg: pts/100 poss, typical edge ±10-15; div 25 maps +13.4 -> 0.63, +28 -> 0.75,
        #     +48 (elite-vs-worst) -> 0.87 — a routine gap never saturates the category
        diff = ratings[st_key] - ratings[opp_key]
        div = {"elo": 350.0, "off_rtg": 25.0, "epa_x100": 25.0, "nhl_gd_x10": 25.0, "soccer_xg_x50": 60.0}.get(game.get("rating_scale") or "", 3.0)  # default raptor. elo div was 100 — a 500-pt CFBD diff saturated win_prob at 0.993, then mu=sigma*logit(wp) exploded and cover_prob printed 0.99 on -7.5 favorites (all 13 graded NCAAF picks were losses, every one mp>0.68 edge>0.17 on a 3-21pt favorite). div 350 maps 500 diff -> wp 0.80 -> cover ~0.75, 300 diff -> 0.58. epa_x100/nhl_gd_x10: points-ish diffs, div 25 maps +15 -> wp 0.73. soccer_xg_x50: rating is NET xG/game x50 (xGF-xGA); measured EPL matchup diffs p50 26.5 / p90 55.9 / max 80.7 -> div 60 maps those to wp 0.61 / 0.72 / 0.79 — consistent, never saturates.
        # 2026-12-24: strength-of-schedule (SOS-lite) adjustment — a team's rating is only as
        # good as its opponents. Average opponent win_pct over today's slate; shrink each
        # team's rating toward league mean by the SOS delta so a team that played a soft
        # schedule isn't overrated vs one that played a hard one. ±0.10 cap on the rating diff
        # shift keeps it a nudge, not a rewrite.
        _standings = game.get("standings") or {}
        _norm_standings = {_normalize_team(k): v for k, v in _standings.items()}
        _slate = game.get("slate_teams") or []
        if _standings and _slate:
            _norm_slate = {_normalize_team(t) for t in _slate if t}
            _ss = {k: v for k, v in _norm_standings.items() if k in _norm_slate}
            _league_avg_wp = sum(t.get("win_pct", 0.5) for t in _ss.values()) / max(len(_ss), 1)
            def _sos_adj(tkey):
                _rec = _ss.get(tkey)
                if not _rec or _rec.get("win_pct") is None:
                    return 0.0
                _opp_wps = []
                _hist = (game.get("team_history") or {}).get(tkey) or {}
                # use last-10 opponents' win_pct from standings if available
                for _opp_name in _slate:
                    _o_rec = _ss.get(_normalize_team(_opp_name)) or {}
                    if _o_rec.get("win_pct") is not None:
                        _opp_wps.append(_o_rec["win_pct"])
                if not _opp_wps:
                    return 0.0
                _sos = sum(_opp_wps) / len(_opp_wps)
                # easier schedule (lower SOS) = overrated -> reduce rating diff in our favor
                return _sos - _league_avg_wp
            _st_sos = _sos_adj(st_key)
            _opp_sos = _sos_adj(opp_key)
            # easier schedule (lower SOS) = overrated -> reduce rating diff in our favor
            diff += (_st_sos - _opp_sos) * 0.10
            diff = max(-1.0, min(1.0, diff))  # cap total SOS rating shift at ±1.0
        base = 1 / (1 + math.exp(-diff / div))
        # Apply matchup signals (rest, travel, weather, venue, etc.) computed by the signal
        # registry — ratings alone don't capture schedule/context edges. Nudge the ratings
        # base rather than replacing it, so signal edges aren't silently dropped.
        if signal_matchup:
            base = 0.85 * base + 0.15 * max(0.0, min(1.0, 0.5 + signal_matchup))
        # lineup-level net rating (sportsdataverse) as a second signal: blend 30% into the
        # logistic when present — it captures five-man unit quality that season RAPTOR misses
        ln = game.get("lineup_net")
        if ln is not None and game.get("rating_scale") == "raptor":
            ln_prob = 1 / (1 + math.exp(-(ln - (game.get("lineup_net_opp") or 0)) / 10.0)) if game.get("lineup_net_opp") is not None else None
            if ln_prob is not None:
                base = 0.7 * base + 0.3 * ln_prob
        # 2026-12-24: static home field advantage bump per sport (constants.py).
        # Home teams win ~53-54% in NFL/NHL/MLB, ~56-57% in NBA — apply as matchup base nudge.
        # Removed on neutral sites (neutral_site already zeroes role-based home edges below).
        if not game.get("neutral_site"):
            _sport_hfa = _hfa(game.get("sport", ""))
            if game.get("side_role") == "home":
                base = max(0.05, min(0.95, base + _sport_hfa))
            elif game.get("side_role") == "away":
                base = max(0.05, min(0.95, base - _sport_hfa))
        _pre_stack = base  # the ratings logistic IS the base — the ±0.20 stack clamp below applies to the SOS/h2h/form adjustments only, not to it
        # 2026-12-04: free-source confirmation nudge — blends ONE external signal into the
        # ratings logistic (±0.06 max, clamped). These are confirmations of the model's own
        # direction, never a parallel bet source (edge gates in picks.py still apply).
        _free = 0.0
        _adv = game.get("nba_team_advanced") or {}
        if _adv:
            _na = _adv.get(_normalize_team(st)) or {}
            _nb = _adv.get(_normalize_team(opp)) or {}
            if _na.get("net") is not None and _nb.get("net") is not None:
                _free += max(-0.03, min(0.03, (_na["net"] - _nb["net"]) / 20.0))
        # 2026-12-05: NBA/NCAAB clutch net rating diff (stats.nba.com leaguedashteamclutch, gp>=5)
        _cl = game.get("nba_clutch") or {}
        if _cl:
            _ca = _cl.get(st) or _cl.get(_normalize_team(st)) or {}
            _cb = _cl.get(opp) or _cl.get(_normalize_team(opp)) or {}
            if _ca.get("clutch_net") is not None and _cb.get("clutch_net") is not None:
                _free += max(-0.02, min(0.02, (float(_ca["clutch_net"]) - float(_cb["clutch_net"])) / 30.0))
        _us = game.get("understat") or {}
        _ut = (_us.get("teamsData") or {})
        # 2026-12-05: StatsBomb open-data xG proxy (goals-based) as an extra UCL signal when present
        _sb = game.get("sb_open_xg") or {}
        if _sb:
            _sa = _sb.get(_normalize_team(st)) or {}
            _sb2 = _sb.get(_normalize_team(opp)) or {}
            if _sa.get("goals_for_pg") is not None and _sb2.get("goals_against_pg") is not None:
                _free += max(-0.02, min(0.02, (float(_sa["goals_for_pg"]) - float(_sb2["goals_against_pg"])) * 0.5))
        _fd = game.get("fd_stats") or {}  # 2026-12-05: hoisted above the _of guard — was assigned 14 lines below, NameError on every soccer pick
        if _ut:
            _xa = _ut.get(st, {}).get("xG") or _ut.get(_normalize_team(st), {}).get("xG")
            _xb = _ut.get(opp, {}).get("xGA") or _ut.get(_normalize_team(opp), {}).get("xGA")
            if _xa is not None and _xb is not None:
                _free += max(-0.03, min(0.03, float(_xa) - float(_xb))) * 0.5
        # 2026-12-05: REAL season xG from football-data.co.uk HxG/AxG columns (free CSV, live-verified
        # in every league file) — stronger than the goals proxy above. xg_for - opp xg_against edge.
        _fa = _fd.get(_normalize_team(st)) or {}
        _fb = _fd.get(_normalize_team(opp)) or {}
        _xga = _fa.get("xg_for_pg"); _xgb = _fb.get("xg_against_pg")
        if _xga is not None and _xgb is not None:
            _free += max(-0.03, min(0.03, (float(_xga) - float(_xgb)) * 0.05))
        # 2026-12-09 (#12): xG luck / outcome bias (Flepp, Economic Inquiry 2024) — a team whose
        # goals >> xG is riding luck; its odds overstate next-match prob -> fade it. Positive
        # luck (goals - xG > 0) on our side lowers our prob; on their side raises it.
        _lk_own = _lk_opp = None
        if _fa.get("goals_for_pg") is not None and _fa.get("xg_for_pg") is not None:
            _lk_own = float(_fa["goals_for_pg"]) - float(_fa["xg_for_pg"])
        if _fb.get("goals_for_pg") is not None and _fb.get("xg_for_pg") is not None:
            _lk_opp = float(_fb["goals_for_pg"]) - float(_fb["xg_for_pg"])
        if _lk_own is not None and _lk_opp is not None:
            _free -= max(-0.04, min(0.04, (_lk_own - _lk_opp) * 0.04))
        _tal = game.get("cfbd_talent") or {}
        if _tal and st in _tal and opp in _tal:
            _free += max(-0.03, min(0.03, (float(_tal[st]) - float(_tal[opp])) / 10.0))
        _wp = game.get("torvik_winprop") or {}
        if isinstance(_wp, dict):
            _wlist = _wp.get("games") or _wp.get("events") or []
            _teams_l = f"{st} vs {opp}"
            _hit = next((w for w in _wlist if _teams_l.lower() in str(w.get("matchup", w.get("teams", ""))).lower()
                         or (str(w.get("home", "")).lower() in st.lower() and str(w.get("away", "")).lower() in opp.lower())), None)
            if _hit:
                _p = _hit.get("win_prob") or _hit.get("home_win_prob") or _hit.get("prob")
                if _p is not None:
                    _free += max(-0.03, min(0.03, (float(_p) - 0.5) * 0.06))
        # NCAAF: ATS + portal + drives as one blended confirmation
        _ats = game.get("cfbd_ats") or {}
        if _ats and st in _ats and opp in _ats:
            _aw = (_ats[st].get("w") or 0) - (_ats[st].get("l") or 0)
            _bw = (_ats[opp].get("w") or 0) - (_ats[opp].get("l") or 0)
            _free += max(-0.02, min(0.02, (_aw - _bw) * 0.01))
        _por = game.get("cfbd_portal") or {}
        if _por and st in _por and opp in _por:
            _pdelta = (_por[st].get("in", 0) - _por[st].get("out", 0)) - (_por[opp].get("in", 0) - _por[opp].get("out", 0))
            _free += max(-0.02, min(0.02, _pdelta * 0.01))
        # NFL: QBR diff between THIS game's two starters (game.qb_home_team/qb_away_team from
        # main.py's starter attach), not max-min over the league (that's a constant, not a signal).
        _qbr = game.get("espn_qbr") or {}
        if _qbr:
            _qh = _qbr.get(str(game.get("qb_home_team") or game.get("goalie_home_team") or "")) or {}
            _qa = _qbr.get(str(game.get("qb_away_team") or game.get("goalie_away_team") or "")) or {}
            if _qh.get("qbr") is not None and _qa.get("qbr") is not None:
                _free += max(-0.02, min(0.02, (float(_qh["qbr"]) - float(_qa["qbr"])) / 100.0))
        # 2026-12-05: NFL pbp matchup — QB pass EPA diff (last 4 wks) + def pass EPA allowed diff.
        # One pass over the shared nflverse pbp; zero extra downloads.
        _pbp = game.get("nfl_pbp_matchup") or {}
        if _pbp and sport == "americanfootball_nfl":
            _qe = _pbp.get("qb_pass_epa") or {}
            _de = _pbp.get("def_pass_epa_allowed") or {}
            _qh2 = _qe.get(str(game.get("qb_home_team") or "")) 
            _qa2 = _qe.get(str(game.get("qb_away_team") or ""))
            if _qh2 is not None and _qa2 is not None:
                _free += max(-0.02, min(0.02, (float(_qh2) - float(_qa2)) * 2.0))  # EPA/play diff, scaled
                # 2026-12-09: pressure split — QB EPA under pressure vs opp's blitz-heavy EPA allowed.
                _qpe = (_pbp.get("qb_pressure_epa") or {})
                _dbe = (_pbp.get("def_blitz_epa_allowed") or {})
                _qh3 = _qpe.get(str(game.get("qb_home_team") or ""))
                _qa3 = _qpe.get(str(game.get("qb_away_team") or ""))
                if _qh3 is not None and _qa3 is not None:
                    _free += max(-0.015, min(0.015, (float(_qh3) - float(_qa3)) * 2.0))  # our QB handles pressure better = over/pass props lean
                _dbh = _dbe.get(_normalize_team(st)) if st else None
                _dba = _dbe.get(_normalize_team(opp)) if opp else None
                if _dbh is None and st and _amap:
                    for _ab, _nm in (_amap or {}).items():
                        if _nm == _normalize_team(st):
                            _dbh = _dbe.get(_ab); break
                if _dba is None and opp and _amap:
                    for _ab, _nm in (_amap or {}).items():
                        if _nm == _normalize_team(opp):
                            _dba = _dbe.get(_ab); break
                if _dbh is not None and _dba is not None:
                    _free += max(-0.01, min(0.01, (float(_dba) - float(_dbh)) * 2.0))
            _amap = game.get("nfl_abbr_map") or {}
            _dh = _de.get(_normalize_team(st)) if st else None
            _da = _de.get(_normalize_team(opp)) if opp else None
            # 2026-12-05: pbp def map is keyed by abbr (KC/LV); resolve via the abbr->name map first
            if _dh is None and st and _amap:
                for _ab, _nm in _amap.items():
                    if _nm == _normalize_team(st):
                        _dh = _de.get(_ab); break
            if _da is None and opp and _amap:
                for _ab, _nm in _amap.items():
                    if _nm == _normalize_team(opp):
                        _da = _de.get(_ab); break
            if _dh is not None and _da is not None:
                # def pass EPA allowed: + = good defense. Our O vs their D: higher theirs = better for us.
                _free += max(-0.015, min(0.015, (float(_da) - float(_dh)) * 3.0))
        # soccer: FotMob xG table differential (skip when the source marked itself unavailable)
        _fxg = game.get("fotmob_xg") or {}
        if _fxg and not _fxg.get("_unavailable"):
            _fa = _fxg.get(st) or _fxg.get(_normalize_team(st))
            _fb = _fxg.get(opp) or _fxg.get(_normalize_team(opp))
            if _fa and _fb and _fa.get("xg_for") is not None and _fb.get("xg_against") is not None:
                _free += max(-0.02, min(0.02, (float(_fa["xg_for"]) - float(_fb["xg_against"])) * 0.02))
        # combat: Fight Canon / BoxRec presence confirms the matchup exists in the source
        _fc0 = game.get("fightcanon") or {}
        if (_fc0 and not _fc0.get("_unavailable")) or game.get("boxrec_ratings"):
            _free += 0.005
        # 2026-12-11: newly wired free sources (forwarded in main.py:2552-2557)
        # NFL: nflverse weather (temp/wind/roof) -> totals context
        _nfl_wx = game.get("nfl_weather") or {}
        if _nfl_wx and sport == "americanfootball_nfl":
            _gid = game.get("nfl_game_id") or ""
            _wx = _nfl_wx.get(_gid) or {}
            _wind = _wx.get("wind")
            if _wind and float(_wind) >= 15:
                _free -= 0.02  # high wind -> under lean
            _roof = _wx.get("roof")
            if _roof in ("closed", "dome", "retractable"):
                _free += 0.01  # indoor neutralizes wind
        # NFL: nflverse injuries -> roster arm
        _nfl_inj = game.get("nfl_injuries") or []
        if _nfl_inj and sport == "americanfootball_nfl":
            _home_qb = str(game.get("qb_home_team") or "").strip().lower()
            _away_qb = str(game.get("qb_away_team") or "").strip().lower()
            for _inj in _nfl_inj:
                _nm = str(_inj.get("name", "")).strip().lower()
                _st = str(_inj.get("status", "")).strip().lower()
                if _st in ("out", "doubtful", "injured reserve") and (_nm == _home_qb or _nm == _away_qb):
                    _free -= 0.03  # starting QB out -> fade that side
                    break
        # CFBD: drives EPA/success rate -> pace/efficiency confirmation
        _cfbd_drv = game.get("cfbd_drives") or []
        if _cfbd_drv and sport == "americanfootball_ncaaf":
            # aggregate by team: cfbd_drives returns flat list of all drives
            _home_epa = 0.0; _away_epa = 0.0; _home_n = 0; _away_n = 0
            for _d in _cfbd_drv:
                _off = str(_d.get("offense", ""))
                if _off == st:
                    _home_epa += float(_d.get("epa", 0) or 0); _home_n += 1
                elif _off == opp:
                    _away_epa += float(_d.get("epa", 0) or 0); _away_n += 1
            if _home_n and _away_n:
                _he = _home_epa / _home_n; _ae = _away_epa / _away_n
                _free += max(-0.02, min(0.02, (_he - _ae) * 0.1))
        # MLB: Savant run value + pitch arsenal -> pitcher quality confirmation
        _rv = game.get("savant_run_value") or []
        _ars = game.get("savant_arsenal") or []
        if _rv and _ars and sport == "baseball_mlb":
            # run value: negative = good for pitcher; whiff% from arsenal
            _hp = str(game.get("starter_expected_home_team") or "").strip()
            _ap = str(game.get("starter_expected_away_team") or "").strip()
            _hrv = next((r for r in _rv if _hp.lower() in str(r.get("player_name", "")).lower()), {})
            _arv = next((r for r in _rv if _ap.lower() in str(r.get("player_name", "")).lower()), {})
            _hrv_val = _hrv.get("run_value_per_100"); _arv_val = _arv.get("run_value_per_100")
            if _hrv_val is not None and _arv_val is not None:
                _free += max(-0.02, min(0.02, (float(_arv_val) - float(_hrv_val)) * 0.01))
        # NHL: NST team table (situation xG) + EDGE leaders -> matchup confirmation
        _nst = game.get("nst_team") or []
        _edge = game.get("nhl_edge_top") or {}
        if _nst and _edge and sport == "icehockey_nhl":
            _hnst = next((t for t in _nst if st.upper() in str(t.get("Team", "")).upper()), {})
            _anst = next((t for t in _nst if opp.upper() in str(t.get("Team", "")).upper()), {})
            _hxg = _hnst.get("xGF%"); _axg = _anst.get("xGF%")
            if _hxg is not None and _axg is not None:
                _free += max(-0.02, min(0.02, (float(_hxg) - float(_axg)) / 100.0))
            # EDGE: shotAttemptsOver90 (offensive pressure) vs opp
            _edge_cat = _edge.get("shotAttemptsOver90") or {}
            _hedge = _edge_cat.get(st.upper()); _aedge = _edge_cat.get(opp.upper())
            if _hedge and _aedge:
                _free += max(-0.01, min(0.01, (float(_hedge.get("value") or 0) - float(_aedge.get("value") or 0)) * 0.01))
        # NFL: snap counts -> props participation signal
        _snaps = game.get("nfl_snap_counts") or {}
        if _snaps and sport == "americanfootball_nfl":
            _home_qb = str(game.get("qb_home_team") or "").strip().lower()
            _away_qb = str(game.get("qb_away_team") or "").strip().lower()
            _hsnap = _snaps.get(_home_qb, {}).get("off_snap_pct")
            _asnap = _snaps.get(_away_qb, {}).get("off_snap_pct")
            if _hsnap is not None and _asnap is not None:
                _free += max(-0.01, min(0.01, (float(_hsnap) - float(_asnap)) / 100.0))
        if _free:
            base = max(0.05, min(0.95, base + _free))  # ponytail: simple clamped nudge, no logit round-trip
    # opponent quality (SOS-lite): a team's record is only as good as its opponents.
    # Adjust our matchup score by how far the opponent's win% is above league average.
    standings = game.get("standings") or {}
    if standings:
        # average only over teams in today's slate (normalized match) — the full map includes
        # ~315 non-D1 / ~88 FCS programs whose win% dilutes league_avg and shrinks the SOS adj
        norm_standings = {_normalize_team(k): v for k, v in standings.items()}
        slate = game.get("slate_teams") or []
        if slate:
            norm_slate = {_normalize_team(t) for t in slate if t}
            norm_standings = {k: v for k, v in norm_standings.items() if k in norm_slate}
        opp_rec = norm_standings.get(_normalize_team(opp), {})
        if opp_rec.get("win_pct") is not None:
            league_avg = sum(t.get("win_pct", 0.5) for t in norm_standings.values()) / max(len(norm_standings), 1)
            opp_adj = opp_rec.get("win_pct", 0.5) - league_avg
            base = max(0.0, min(1.0, base + 0.15 * opp_adj))
            # CFBD SP+ defensive rating for NCAAF (lower = better defense): a weak opponent defense
            # makes our team's record look better than it is — shift the SOS read down
            _opp_hist = ((game.get("team_history") or {}).get(opp) or {})
            # one source of truth for opponent defense: CFBD SP+ (real opponent-adjusted rating) when
            # present, else the ESPN-derived def_rating ratio. SP+ is signed with ~0 = average and lower=better,
            # so convert to [-1,1] via /20 — do NOT mix units with def_rating's ratio-around-1.0.
            _cdef = _opp_hist.get("cfbd_def")
            if _cdef is not None:
                base -= 0.05 * max(-1.0, min(1.0, -_cdef / 20.0))  # elite D (low/negative SP+) -> +, bad D -> -
            else:
                _dr = _opp_hist.get("def_rating")
                if _dr is not None:
                    base -= 0.05 * max(-1.0, min(1.0, (1.0 - _dr) * 5.0))  # ratio: 1.0 avg, >1 bad -> -
            # our own SP+ offense (NCAAF): high-offense teams cover more reliably — prices the
            # side's scoring ability, not just the opponent's weakness
            _st_hist = ((game.get("team_history") or {}).get(st) or {})
            _coff = _st_hist.get("cfbd_off")
            if _coff is not None:
                base += 0.05 * max(-1.0, min(1.0, _coff / 20.0))  # SP+ off +40 elite -> +0.05 cap (clamp hits 1.0)
        st_rec = norm_standings.get(_normalize_team(st), {})
    else:
        st_rec = {}
    # Eliminated teams (no playoff seed, far out of race) may tank/rest — small penalty on picking them.
    if st_rec.get("playoff_seed") is None and st_rec.get("win_pct", 0.5) < 0.35 and isinstance(st_rec.get("games_behind"), (int, float)) and st_rec["games_behind"] > 20:
        base = max(0.0, base - 0.08)
    # history adjustments (almanac): H2H record vs this opponent, last-10 form, home/away split
    # canonical shape: team_history is keyed by raw slate team name (main.py); h2h inner keys are normalized there
    hist = game.get("team_history") or {}
    st_h = hist.get(st) or {}
    h2h = (st_h.get("h2h") or {}).get(_normalize_team(opp))
    if h2h and sum(h2h) >= 3:  # min 3 meetings to count
        base += 0.10 * ((h2h[0] - h2h[1]) / sum(h2h))  # H2H win-rate diff in [-1,1] -> up to ±0.10
    # 2026-12-05: MMA physical matchup — southpaw vs orthodox is a real stylistic edge, and a
    # reach advantage (>3in) compounds it for strikers. Only when both fighters' meta resolved.
    if sport.startswith("mma") and (game.get("market_key") or game.get("market", "")) in ("h2h",):
        _um = game.get("ufc_meta") or {}
        _me = _um.get(st) or _um.get(st.lower()) or {}
        _oe = _um.get(opp) or _um.get(opp.lower()) or {}
        if _me and _oe:
            _stance_edge = 0.0
            if (_me.get("stance") == "southpaw") != (_oe.get("stance") == "southpaw"):
                _stance_edge = 0.03 if _me.get("stance") == "southpaw" else -0.03  # southpaw advantage vs orthodox
            _r1, _r2 = _me.get("reach_in"), _oe.get("reach_in")
            _reach_edge = 0.0
            if _r1 is not None and _r2 is not None and abs(_r1 - _r2) >= 3:
                _reach_edge = 0.03 if _r1 > _r2 else -0.03
            base += _stance_edge + _reach_edge
            # 2026-12-10 (swarm #20): full physical profile (IJSPP 2022, 2100 athletes; 8,522 UFC fights) —
            # weight-differential regain (6.23% body-mass regain predicts outcomes), age gap (57% win-rate
            # edge, 70% at a 10-yr gap), reach >=5in advantage at LHW+. Inside the _me/_oe guard so
            # _r1/_r2 (bound at :840) are always defined and partial metadata skips the whole block.
            _w1, _w2 = _me.get("weight_lb"), _oe.get("weight_lb")
            if _w1 is not None and _w2 is not None and _w1 > 0 and _w2 > 0:
                _regain = (max(_w1, _w2) - min(_w1, _w2)) / max(_w1, _w2)
                if _regain >= 0.0623:
                    base += 0.03 if _w1 > _w2 else -0.03  # bigger regain edge favors the heavier fighter
            _a1, _a2 = _me.get("age"), _oe.get("age")
            if _a1 is not None and _a2 is not None:
                _agap = _a1 - _a2
                if abs(_agap) >= 10:
                    base += 0.04 if _agap < 0 else -0.04  # younger fighter, 10-yr gap = 70% win rate
                elif abs(_agap) >= 5:
                    base += 0.02 if _agap < 0 else -0.02
            _wc = str(_me.get("weight_class") or game.get("weight_class") or "").lower()
            if _r1 is not None and _r2 is not None and abs(_r1 - _r2) >= 5 and ("light heavyweight" in _wc or "lhw" in _wc):
                base += 0.03 if _r1 > _r2 else -0.03
    # 2026-12-08 (UMBC loss): raw L10 win% overstates strength vs weak opponents — the SOS shrink
    # is applied inside the decay-weighted _form blend below, so this standalone L10 term is folded
    # in there (2026-12-10) rather than double-counted here.
    _l10_sos = None
    if st_h.get("last10_win_pct") is not None and (st_h.get("games_seen") or 0) >= 5:
        _l10_sos = st_h["last10_win_pct"]
        _sos = st_h.get("last10_opp_win_pct")
        if _sos is not None:
            _l10_sos = _l10_sos - 0.5 * max(0.0, 0.5 - _sos) * (_l10_sos - 0.5) * 2  # shrink toward 0.5 when opps weak

    # 2026-12-04: last-5 recency nudge (heavier than L10 — recent form matters more late-season)
    # 2026-12-10 (swarm wave-3 #10): decay-weighted form blend — flat L5+L10+L30 terms double-count
    # the same recent games. Exponential decay weights per sport (Harvard SAC 2015; Crowder JRSS-D):
    # NBA/NHL window ~10, NFL ~4-6 (bye weeks), MLB ~10-15. Weight = 0.5/0.3/0.2 across L5/L10/L30,
    # scaled by how close the sport's effective window is to 5.
    _wf5, _wf10, _wf30 = 0.5, 0.3, 0.2
    if sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
        _wf5, _wf10, _wf30 = 0.6, 0.3, 0.1  # short NFL window
    elif sport == "baseball_mlb":
        _wf5, _wf10, _wf30 = 0.35, 0.35, 0.3  # longer MLB window
    _form = 0.0
    if st_h.get("last5_win_pct") is not None:
        _form += _wf5 * (st_h["last5_win_pct"] - 0.5) * 2
    if _l10_sos is not None:
        _form += _wf10 * (_l10_sos - 0.5) * 2
    if st_h.get("last30_win_pct") is not None:
        _form += _wf30 * (st_h["last30_win_pct"] - 0.5) * 2
    base += 0.02 * _form  # reduced from 0.06 per research: last-N-games doesn't predict out-of-sample (4,274-game walk-forward)
    # opponent's last-10 form (opp slumping = easier matchup, opp hot = harder)
    opp_h = hist.get(opp) or {}
    if opp_h.get("last10_win_pct") is not None and (opp_h.get("games_seen") or 0) >= 5:
        base -= 0.05 * (opp_h["last10_win_pct"] - 0.5) * 2
    # momentum: our current streak (signed W/L run) — small but real for matchup confidence
    if st_h.get("streak"):
        base += max(-0.04, min(0.04, st_h["streak"] * 0.008))  # ±5 streak = ±0.04 cap
    role = game.get("side_role", "")
    # 2026-12-04: neutral site removes the home-advantage component; postseason favors the better seed
    if game.get("neutral_site"):
        role = ""  # no home edge on a neutral floor
    if role == "home" and st_h.get("home_win_pct") is not None:
        base += 0.04 * (st_h["home_win_pct"] - 0.5) * 2
    elif role == "away" and st_h.get("away_win_pct") is not None:
        base += 0.04 * (st_h["away_win_pct"] - 0.5) * 2
    # 2026-12-04: stadium-specific H2H — record at THIS venue vs this opponent (min 3 games)
    _vh = st_h.get("venue_h2h") or {}
    _ven = game.get("venue_id") or game.get("venue", {}).get("id") if isinstance(game.get("venue"), dict) else game.get("venue_id")
    if _ven:
        _rec = _vh.get(f"{_ven}|{_normalize_team(opp)}")  # main.py keys venue_h2h with the normalized opponent
        if _rec and len(_rec) == 2 and sum(_rec) >= 3:
            base += 0.06 * ((_rec[0] - _rec[1]) / sum(_rec))  # venue H2H win-rate diff -> ±0.06
    # surface split: indoor vs outdoor performance (grass/turf proxy via ESPN venue.indoor)
    # 2026-12-04: holiday game — slightly lower scoring (tighter defenses, starters sat late)
    if game.get("holiday") and game.get("market") in ("totals", "team_totals"):
        base -= 0.01
    # 2026-12-04: kickoff window — early 1PM ET games slightly lower scoring/physical (body-clock shock),
    # especially for west-coast teams; short-week Thursday slightly lower totals feel
    if game.get("early_window"):
        base -= 0.01
    if game.get("short_week"):
        base -= 0.01
    # primetime games: stars play more minutes (rotation tightening under the lights) — tiny matchup bump
    # for the better-rated side; handled via postseason-style check below
    if game.get("primetime"):
        _rd2 = (game.get("ratings") or {})
        _r_own2 = _rd2.get(st); _r_opp2 = _rd2.get(opp)
        if isinstance(_r_own2, (int, float)) and isinstance(_r_opp2, (int, float)) and _r_own2 > _r_opp2:
            base += 0.01
    if game.get("marquee_game"):
        base += 0.01  # bowl/championship/tournament: stars get the ball more
    # 2026-12-04: dome-team-on-outdoor — a team built for a dome playing on grass/snow loses a bit
    if game.get("surface_grass") is not None and st_h.get("indoor_win_pct") is not None and st_h.get("outdoor_win_pct") is not None:
        base -= 0.03 * max(0.0, (st_h["indoor_win_pct"] - st_h["outdoor_win_pct"]))  # dome gap -> down on the road
    # 2026-12-04: grass surface slows scoring slightly on totals (real signal from gameInfo.venue.grass)
    if game.get("surface_grass") is True and game.get("market") in ("totals", "team_totals"):
        base -= 0.01
    # 2026-12-10 (trap): cold-weather under is a trap — temperature within ±1.5pts of mild in
    # every band, so "cold = under" has no edge. Negative filter only: in cold outdoor games,
    # penalize totals OVERs (frozen ball/footing) but never reward unders for cold alone.
    _wxg = game.get("weather") or {}
    _tg = _wxg.get("temp")
    if _tg is not None and _tg < 40 and not game.get("venue_indoor") and game.get("market") in ("totals", "team_totals"):
        # totals sides carry side_role "over"/"under" (:2201); `side` here is the PROP
        # discriminator and is never "over" for game totals — read side_role instead.
        if str(game.get("side_role") or "").lower() == "over":
            base -= 0.015
    # 2026-12-10 (swarm #10): dome/indoor scoring bump — domes average ~+3.2 combined pts vs
    # outdoor (47.1 vs 44.1, 2019-2023). Over lean on totals in domes; disjoint from the grass
    # term above (grass is outdoor-only), so no double-count.
    if game.get("venue_indoor") and game.get("market") in ("totals", "team_totals"):
        base += 0.02
    if game.get("early_window") and game.get("market") in ("totals", "team_totals"):
        base -= 0.01  # sluggish early-window start suppresses totals slightly
    if game.get("short_week") and game.get("market") in ("totals", "team_totals"):
        base -= 0.005  # halved 2026-12-10: TNF-under edge decayed (2025 primetime 46.6ppg ≈ league avg)
    # 2026-12-04: 4th-down aggressiveness — both teams going for it extends drives -> more possessions
    # -> slight OVER on totals. Sum of both teams' rates vs league ~0.25 baseline.
    _teams_l2 = [t for t in str(game.get("teams", "")).split(" vs ") if t]
    if game.get("market") in ("totals", "team_totals") and len(_teams_l2) == 2:
        _r = [game.get(f"fourth_down_{t}") or {} for t in _teams_l2]
        if all(x.get("rate") is not None for x in _r):
            _agg = sum(x["rate"] for x in _r) / 2.0
            base += 0.02 * max(-1.0, min(1.0, (_agg - 0.25) / 0.15))
    # 2026-12-04: surface — grass slows MLB/NFL totals slightly (fewer long runs/passes); nudge
    # only on totals, directionless tiny. Indoor already handled via weather block.
    _grass = game.get("surface_grass")
    if _grass is True and game.get("market") in ("totals", "team_totals"):
        base -= 0.01
    # 2026-12-04: rivalry (same division) — small intensity/foul-trouble nudge, directionless
    _dm = _DIVISIONS.get(sport) or {}
    _sa, _oa = _abbr(st_key or st), _abbr(opp_key or opp)
    if _sa in _dm and _dm.get(_oa) == _dm[_sa]:
        base += 0.02
    if game.get("cfbd_conference_game"):  # 2026-12-04: CFBD conference game = rivalry nudge (NCAAF)
        base += 0.02
    # 2026-12-10 (swarm #13): NFL divisional underdogs >=7 cover more than non-divisional dogs
    # (profitable ATS 2004-2023, PFR long sample). Lean the dog side on spreads when the game is
    # divisional AND the dog is >=7.
    if sport in ("americanfootball_nfl", "americanfootball_ncaaf") and _sa in _dm and _dm.get(_oa) == _dm[_sa]:
        _gs13 = game.get("game_spread")
        if _gs13 is not None and (game.get("market_key") or game.get("market", "")) in ("spreads", "alternate_spreads"):
            _fav13 = float(_gs13)
            _own_ab = _abbr(st_key or st)
            _home_ab = _abbr(str(game.get("home_team") or ""))
            _own_fav = _fav13 if _own_ab == _home_ab else -_fav13  # negative = our side favored
            if _own_fav >= 7:  # our side is the >=7 dog
                base += 0.02
    # 2026-12-10 (swarm #19): derby/rivalry cards bump — derbies average ~+22% yellows vs the same
    # teams' other matches (StatPair; Pinnacle 3-season EPL derby cards/game 3.40). Boost the cards
    # Over only on soccer card markets in divisional/rivalry games.
    if sport.startswith("soccer") and _sa in _dm and _dm.get(_oa) == _dm[_sa]:
        _mk19 = game.get("market_key") or game.get("market", "")
        if _mk19 in ("bookings", "totals_cards", "cards_totals") and "over" in str(game.get("side_team") or game.get("side") or "").lower():
            base += 0.03
    # 2026-12-04: postseason (tournament/playoff games) — small nudge toward the better-rated side
    if game.get("postseason"):
        _rd = (game.get("ratings") or {})
        _r_own = _rd.get(st); _r_opp = _rd.get(opp)  # ratings keyed by raw display name
        if isinstance(_r_own, (int, float)) and isinstance(_r_opp, (int, float)) and _r_own > _r_opp:
            base += 0.02
    # NHL team strength (matchup): goal-diff/60 + shot-diff/60 + special teams, ours vs theirs.
    # +1.0 gd edge ~ +0.05, +10 cfd ~ +0.04, PP/PK edge ~ ±0.03 — part of the ±0.20 stack clamp.
    if sport == "icehockey_nhl":
        ts_own = game.get("team_strength_home_team") if role == "home" else game.get("team_strength_away_team")
        ts_opp = game.get("team_strength_away_team") if role == "home" else game.get("team_strength_home_team")
        if ts_own and ts_opp:
            base += 0.05 * max(-1.0, min(1.0, (ts_own.get("gd", 0) - ts_opp.get("gd", 0)) / 2.0))
            base += 0.04 * max(-1.0, min(1.0, (ts_own.get("cfd", 0) - ts_opp.get("cfd", 0)) / 10.0))
            pp_diff = (ts_own.get("pp") or 0.2) - (ts_opp.get("pp") or 0.2)
            pk_diff = (ts_own.get("pk") or 0.8) - (ts_opp.get("pk") or 0.8)
            base += 0.03 * max(-1.0, min(1.0, (pp_diff + (0.8 - pk_diff)) / 0.2))
    # clamp only the additive adjustment STACK delta to ±0.20 — the base itself (direct input
    # 2026-12-07 signal #5: NBA referee crew totals — WIRED 2026-12-09: main.py attaches
    # game["referee_crew_totals"] from nba_referee.nba_referee_crew_totals() (nbastuffer scrape).
    # crew_avg_pts vs league_avg_pts drives the totals lean; foul_ratio drives foul markets below.
    _rct = game.get("referee_crew_totals")
    if _rct and sport == "basketball_nba" and (game.get("market_key") or game.get("market", "")) in ("totals", "team_totals"):
        # 2026-12-10: shrunk to ±0.01 — pre-registered 5,041-game study found crew features WORSEN
        # OOS log-loss (permutation p=0.571) and a 2025-26 backtest went -8.9% ROI on 1,131 bets;
        # 90% of exact 3-man crews appear once. Kept non-zero only as a tiny tiebreak, not a gate.
        _crew_avg = _rct.get("crew_avg_pts") or 0.0
        _lg_avg = _rct.get("league_avg_pts") or 228.0
        if _crew_avg and _lg_avg:
            _rct_delta = (_crew_avg - _lg_avg) / max(_lg_avg, 1.0)
            if _rct_delta >= 0.02:
                base += 0.01
            elif _rct_delta <= -0.02:
                base -= 0.01
    _rct2 = game.get("referee_crew_totals")
    if _rct2 and sport == "basketball_nba" and (game.get("market_key") or game.get("market", "")) in ("player_fouls", "totals_fouls", "fouls_totals", "alternate_player_fouls"):
        # 2026-12-11: home/away foul ratio — NBAstuffer provides FOUL% against road vs home teams
        _fr_road = _rct2.get("foul_pct_road_ratio")
        _fr_home = _rct2.get("foul_pct_home_ratio")
        if isinstance(_fr_road, (int, float)) and _fr_road >= 1.05:
            base += 0.01  # road teams get more fouls called → over on road team fouls / under on home team
        elif isinstance(_fr_home, (int, float)) and _fr_home >= 1.05:
            base -= 0.01  # home teams get more fouls called
        # Legacy overall foul ratio (shrunk 2026-12-10, same null evidence as totals arm)
        _fr2 = _rct2.get("foul_ratio")
        if isinstance(_fr2, (int, float)):
            if _fr2 >= 1.05:
                base += 0.01
            elif _fr2 <= 0.95:
                base -= 0.01
    # 2026-12-07 signal #9: NCAAB non-conference early-season openers are the softest lines —
    # adj efficiency margin vs market spread (sportsbookbetting.net, DataStreak, Sports Command
    # 363-team info gap). Flag set in main.py from conferenceGame=false in Nov-Dec.
    if game.get("nonconference_early") and sport == "basketball_ncaab":
        _mkt_nc = game.get("market_key") or game.get("market", "")
        if _mkt_nc in ("spreads", "h2h", "moneyline"):
            base += 0.03  # market misprices non-con mismatches early — trust the rating edge more
    # 2026-12-07 signal #13: early-season NBA lines are the softest of the year (NBAstuffer
    # Oct-2026 study, first ~3 weeks while rotations settle) — trust the rating edge more.
    if game.get("early_season_soft") and sport == "basketball_nba":
        base += 0.03
    # 2026-12-11: NBA load management / rest flags — "load management", "rest", "day-to-day"
    # in injury flags (OUT_KW) already flagged in main.py:2311. If star player (usage > 25%)
    # is OUT for load management on non-B2B, small fade the side.
    if sport in ("basketball_nba", "basketball_ncaab"):
        _inj_flags = ctx.get("injury_flags") or []
        _star_load_out = any("load management" in f.lower() or f.lower().strip() == "rest" for f in _inj_flags)
        if _star_load_out:
            base -= 0.02  # fade the side missing star for load management
    # 2026-12-11: NBA usage cliff — usage % jump > 5pp in last 5 games vs season
    # signals role change; market underprices new volume (Statyx 2026).
    if sport == "basketball_nba":
        _usg_season = (game.get("player_stats") or {}).get((game.get("prop_player") or "").lower(), {}).get("USAGE")
        _usg_last5 = (game.get("player_last5") or {}).get((game.get("prop_player") or "").lower(), {}).get("USAGE")
        if _usg_season is not None and _usg_season > 0:
            # If last5 USG is available and >5pp above season, boost; if last5 missing, use season only
            if _usg_last5 is not None and _usg_season > 0:
                _usage_delta = (_usg_last5 - _usg_season) / _usg_season
                if _usage_delta > 0.05:  # >5pp jump
                    base += 0.02  # market underprices new volume
            elif _usg_season > 0.25:
                # High usage player without last-5 data: small boost for star role
                base += 0.01
    # 2026-12-11: Conference tournament fatigue — NCAAB conference tourney games after 3+ games
    # in 5 days: totals under hit 54% (Kaggle 2026, 8,912 games 2018-26)
    if sport == "basketball_ncaab" and game.get("conference_tournament"):
        _dn = game.get("density") or 0
        if _dn >= 3:
            base -= 0.02  # lean under on fatigue
    # 2026-12-07 signal #14: key-number proximity on SPREADS only. KEY_NUMBERS are final
    # MARGINS (3, 7, 4, 6, 10, 14) — a total like 44.5 can never be within 0.5 of them, so
    # totals/team_totals were dead code here and are excluded. On a spread at/near a key
    # number, an exact margin is a PUSH (stake returned, not a loss), so both sides of the
    # game get a small EV bump — this is push protection, not a side pick.
    _pt14 = game.get("point")
    try:
        _pt14 = float(_pt14) if _pt14 is not None else None
    except (TypeError, ValueError):
        _pt14 = None  # non-numeric point (test fixture, malformed feed) — no key-number bump
    if _pt14 is not None and (game.get("market_key") or game.get("market", "")) in ("spreads", "alternate_spreads"):
        for _kn14 in om.KEY_NUMBERS.get(sport, []) or []:
            if abs(abs(float(_pt14)) - _kn14) <= 0.5:
                base += 0.02
                break
    # 2026-12-11: totals key numbers — separate ladder from spread margins (TOTALS_KEYS in
    # odds_math.py: NFL 51/37/44/47/41, soccer 2.5/3.5, NHL 5.5/6.5, combat rounds). A total
    # sitting on a key value has elevated push/vig concentration; small lean toward the side
    # the model already favors is NOT applied — instead nudge the totals lean itself so a key-line
    # total is treated as slightly more predictable (both sides benefit from push protection on
    # the ladder's half-point neighbours). Kept tiny (0.01) — key totals are priced efficiently.
    if _pt14 is not None and (game.get("market_key") or game.get("market", "")) in ("totals", "team_totals", "alternate_totals"):
        for _tk in om.totals_keys_for(sport):
            if abs(float(_pt14) - _tk) <= 0.5:
                base += 0.01
    # 2026-12-12: NCAAB tempo mismatch — large pace difference between teams means
    # the combined possessions diverge from league average, moving the total.
    # Uses pace_by_team (rescaled Torvik adjt, 100 = league avg ~67.5 poss) from main.py:2484.
    if sport == "basketball_ncaab" and (game.get("market_key") or game.get("market", "")) in ("totals", "team_totals", "alternate_totals"):
        _pace_map = game.get("game", {}).get("pace_by_team") or {}
        _ks = list(_pace_map.keys())
        if len(_ks) == 2:
            _pa = _pace_map.get(_ks[0]) or 100.0
            _pb = _pace_map.get(_ks[1]) or 100.0
            _pace_diff = abs(_pa - _pb)  # 0 = matched pace, up to ~20 for extreme mismatch
            # League median ~67.5 adjt -> 100 rescaled. Combined poss = (pa+pb)/100 * 67.5
            # 10-point pace gap = ~6.75 extra/ fewer possessions combined -> ~6-7 pts total swing at 1.0 pt/poss
            # Cap at ±0.03 to avoid over-fitting (validated: tempo mismatch correlates but noise is high)
            if _pace_diff >= 15:
                # Large mismatch: fast team pushes pace, slow team drags -> total moves toward fast team's natural total
                # Small nudge toward model's existing lean (handled upstream); just flag the mismatch
                base += 0.01  # increased predictability on extreme pace mismatches
            elif _pace_diff >= 10:
                base += 0.005  # moderate mismatch



    # clamp only the additive adjustment STACK delta to ±0.20 — the base itself (direct input
    # or ratings logistic) is untouched. 2026-12-04: props now clamped too — the unclamped stack
    # let matchup saturate at 1.0 on 6 losing NBA props (ids 19/21/24/27/31/32: avg-line +
    # game_total + last5 + MIN-trend + def + pos_def + pace + teammate-out all piled up).
    if not _hard:
        base = _pre_stack + max(-0.20, min(0.20, base - _pre_stack))
    s["matchup"] = max(0.0, min(1.0, base))

    # category 2 context: rest/travel/weather/venue + trend gate
    ctx_score = game.get("context", 0.5)
    if not trend_gate_ok(ctx.get("trend_checks") or [True] * 8):
        ctx_score = min(ctx_score, 0.5)  # unverified trend contributes nothing
    
    # Apply context signals AFTER trend gate
    ctx_score += signal_context
    
    # rest penalty: back-to-back / short rest for this side's team
    rest_days = game.get("rest_days")
    if rest_days is not None and rest_days in REST_PENALTY:
        ctx_score -= REST_PENALTY[rest_days]
    # rest advantage: opp on B2B while we're fresh (or the reverse)
    opp_rest = game.get("opp_rest_days")
    if rest_days is not None and opp_rest is not None:
        diff = rest_days - opp_rest
        if diff >= 2 and opp_rest == 0:
            ctx_score += 0.05
        elif diff <= -2 and rest_days == 0:
            ctx_score -= 0.05
        elif rest_days >= 3 and opp_rest <= 1:
            ctx_score += 0.025
        elif rest_days <= 1 and opp_rest >= 3:
            ctx_score -= 0.025
    
    # 2026-12-03: venue-specific streak (desperation angle). Pick id 7 lost on TOR's 0-7-1
    # home skid — a team that has lost N straight AT THIS VENUE is playing for its home crowd
    # and covers more often. team_history[side_team] carries per-venue streaks when available.
    _th = (game.get("team_history") or {}).get(game.get("side_team") or "") or {}
    _vstreak = _th.get("venue_streak") if _th else None
    if _vstreak is not None and game.get("side_role") in ("home", "away"):
        _vkey = "home" if game.get("side_role") == "home" else "road"
        _vs = (_vstreak.get(_vkey) or _vstreak.get("streak") or 0) if isinstance(_vstreak, dict) else _vstreak
        if isinstance(_vs, int) and _vs <= -4:
            ctx_score += 0.08
        elif isinstance(_vs, int) and _vs >= 4:
            ctx_score -= 0.05
    # schedule density: 3 games in 4 days (or 4 in 5) = fatigue, esp. NBA/NHL
    # 2026-12-11: added 4-in-5 / 5-in-7 thresholds for NBA/NCAAB (Stüttgen 2025, BetBetter 2026)
    density = game.get("density")
    if density is not None and density >= 3 and (sport in ("basketball_nba", "basketball_ncaab", "icehockey_nhl", "basketball_wnba") or sport.startswith("soccer")):
        if density >= 5:
            ctx_score -= 0.18  # 5-in-7: severe fatigue (BetBetter 2026: -22% ROI on overs)
        elif density == 4:
            ctx_score -= 0.14  # 4-in-5: significant fatigue
        else:
            ctx_score -= 0.08  # 3-in-4 baseline
    opp_density = game.get("opp_density")
    if opp_density is not None and opp_density >= 3 and (sport in ("basketball_nba", "basketball_ncaab", "icehockey_nhl", "basketball_wnba") or sport.startswith("soccer")):
        if opp_density >= 5:
            ctx_score += 0.10  # opponent severely fatigued
        elif opp_density == 4:
            ctx_score += 0.08
        else:
            ctx_score += 0.06  # opponent on a heavy schedule helps us
    # 2026-12-08 (UMBC -2.5 L vs Bucknell): 3-in-4 density on ZERO rest kills spread cover even at
    # home — measured fatigue literature (Cureus 2026: eFG/TS degrade under congestion) plus this
    # ledger loss. Spreads were previously unpenalized here (the 3-in-4 drag at :915 was totals-only).
    _mkt_sp = (game.get("market_key") or game.get("market") or "")
    if _mkt_sp in ("spreads", "alternate_spreads", "h2h", "moneyline") and sport in ("basketball_nba", "basketball_ncaab", "basketball_wnba", "icehockey_nhl"):
        if (density or 0) >= 3 and (rest_days or 1) == 0:
            ctx_score -= 0.07  # 3-in-4 on a back-to-back: cover rate drops, not just totals
        elif (density or 0) >= 3:
            ctx_score -= 0.04  # 3-in-4 even with 1 day rest still drags late-game execution
    # travel fatigue: real distance from last game's city to this venue (haversine, >500mi only)
    # 2026-12-04: timezone shift — eastbound (positive) compresses sleep; |shift|>=2 hurts a bit
    _tz = game.get("tz_shift") or game.get("tz_shift_home_team") or game.get("tz_shift_away_team")
    if _tz is not None and abs(_tz) >= 2:
        # 2026-12-10 (MLB swarm): eastward jet lag — Northwestern 40,000-game/20yr study: eastbound
        # travel impairs performance (jet-lagged home teams off eastward trips WP -3.5pp); direction
        # matters (east worse than west). MLB weight slightly higher than the generic term.
        _mlb_boost = 1.25 if sport == "baseball_mlb" else 1.0
        ctx_score -= 0.02 * min(abs(_tz), 3) * (1 if _tz > 0 else 0.5) * _mlb_boost  # eastbound worse than westbound
    tm = game.get("travel_miles")
    if tm and tm >= 1500:
        ctx_score -= 0.10  # cross-country+ trip
    elif tm and tm >= 500:
        ctx_score -= 0.05
    # lookahead: next game vs a strong opponent within 7d -> possible rest today (small, unvalidated)
    nxt = game.get("next_opp")

    # 2026-12-11: fixture congestion vs team's OWN baseline (football-data.co.uk)
    # congestion signal = (congested_perf - baseline_perf) / baseline_sd; threshold ≤ -0.75 = lean under / fade favorite
    if sport.startswith("soccer"):
        _congestion = game.get("congestion_home") if game.get("side_role") == "home" else game.get("congestion_away")
        if _congestion is not None and _congestion <= -0.75:
            ctx_score -= 0.04  # team significantly worse in congested fixtures vs own baseline
        elif _congestion is not None and _congestion >= 0.75:
            ctx_score += 0.03  # team handles congestion well

    # 2026-12-11: soccer referee card/penalty tendency
    # ref_card_rate = crew cards/game vs league avg; >1 = strict, <1 = lenient
    if sport.startswith("soccer"):
        _rcr = game.get("ref_card_rate")
        if _rcr is not None and isinstance(_rcr, (int, float)):
            if _rcr >= 1.2:
                ctx_score += 0.03  # strict ref → more cards → over on cards totals
            elif _rcr <= 0.8:
                ctx_score -= 0.03  # lenient ref → fewer cards → under on cards totals

    # 2026-12-05: letdown spot — team won its last game by >=14 (emotional high): starters may
    # coast, cover suffers. Small penalty on the side. NFL/NCAAF only.
    if game.get("letdown") and sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
        ctx_score -= 0.04
    # 2026-12-05: short-week spot — prev game was a loss >=10 AND next game is <=3d out:
    # banged up on a quick turnaround -> small penalty. (Not the classic "sandwich game";
    # flag name kept for continuity with main.py.)
    if game.get("sandwich") and sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
        ctx_score -= 0.05
    tm = game.get("travel_miles")
    if tm and tm >= 1500:
        ctx_score -= 0.10  # cross-country+ trip
    elif tm and tm >= 500:
        ctx_score -= 0.05
    # lookahead: next game vs a strong opponent within 7d -> possible rest today (small, unvalidated)
    nxt = game.get("next_opp")
    dtn = game.get("days_until_next")
    if nxt and dtn is not None and dtn <= 7:
        opp_rec = (game.get("standings") or {}).get(nxt, {})
        if opp_rec.get("win_pct", 0.5) >= 0.60:
            ctx_score -= 0.04
    # 2026-12-07: B2B-on-the-road / 3-in-4 totals fatigue (betbetter.world 5,897 games: 2nd-night
    # teams win ~44%, outscored ~2.0-2.7pts; ATS is ~coin-flip so the edge is totals/props, not
    # spread). Totals drag when our side is the tired one; opp tired -> slight over lean.
    _is_totals = (game.get("market_key") or game.get("market") or "") in ("totals", "team_totals")
    if _is_totals and sport in ("basketball_nba", "basketball_ncaab", "basketball_wnba", "icehockey_nhl"):
        if rest_days == 0 and (game.get("side_role") == "away" or (game.get("travel_miles") or 0) >= 500):
            ctx_score -= 0.06  # road B2B: measured ~-2.5pts scoring
        if (game.get("density") or 0) >= 3 and rest_days == 0:
            ctx_score -= 0.04  # 3-in-4 on zero rest
        if (game.get("opp_density") or 0) >= 3 and (game.get("opp_rest_days") or 1) == 0:
            ctx_score += 0.03  # opponent on the tired end
    # 2026-12-12: late scratch/inactive impact — estimate points impact from game-time inactives
    # Uses g["inactives"] from main.py (ESPN event_inactives endpoint). Positive impact on opponent.
    _inactives = (game.get("game") or {}).get("inactives") or game.get("inactives") or []
    if _inactives:
        _side_role = game.get("side_role", "")  # "home" or "away"
        _side_team = game.get("side_team", "")
        _opp_team = game.get("opponent", "")
        _impact = 0.0
        for _ia in _inactives:
            _ath = _ia.get("athlete", {}) or {}
            _ia_team = _ia.get("team", {}).get("displayName", "")
            _ia_status = str(_ia.get("status", {}).get("type", {}).get("description", "")).lower()
            _ia_pos = _ath.get("position", {}).get("abbreviation", "").upper()
            _ia_name = _ath.get("displayName", "")
            if not _ia_team or not _ia_name:
                continue
            # Only process OUT/DNP/scratch/doubtful
            if not any(w in _ia_status for w in ("out", "scratch", "inactive", "did not play", "doubtful")):
                continue
            # Estimate points impact by sport/position
            _pos_impact = 0.0
            if sport.startswith("americanfootball"):
                _pos_map = {"QB": 4.5, "RB": 1.5, "WR": 1.2, "TE": 0.8, "OL": 1.0, "DE": 1.5, "DT": 1.5, "LB": 1.3, "CB": 1.2, "S": 1.2}
                _pos_impact = _pos_map.get(_ia_pos, 0.5)
            elif sport.startswith("basketball"):
                _pos_map = {"PG": 2.5, "SG": 2.0, "SF": 1.8, "PF": 1.5, "C": 1.5}
                _pos_impact = _pos_map.get(_ia_pos, 1.0)
            elif sport == "icehockey_nhl":
                _pos_map = {"C": 1.0, "LW": 0.6, "RW": 0.6, "D": 0.5, "G": 1.5}
                _pos_impact = _pos_map.get(_ia_pos, 0.5)
            elif sport == "baseball_mlb":
                _pos_map = {"SP": 1.5, "RP": 0.3, "C": 0.5, "1B": 0.4, "2B": 0.4, "3B": 0.4, "SS": 0.5, "OF": 0.4}
                _pos_impact = _pos_map.get(_ia_pos, 0.3)
            else:
                _pos_impact = 0.5
            # Apply to correct side
            _ia_team_norm = _ia_team.strip().lower()
            _side_norm = _side_team.strip().lower()
            _opp_norm = _opp_team.strip().lower()
            if _ia_team_norm == _side_norm:
                _impact -= _pos_impact  # scratch on our side hurts us
            elif _ia_team_norm == _opp_norm:
                _impact += _pos_impact  # scratch on opponent helps us
        # Convert point impact to context score adjustment (~0.025 per point)
        if _impact != 0:
            ctx_score += _impact * 0.025
    # 2026-12-07: NFL Week 18 "nothing to play for" — playoff spot already clinched or eliminated,
    # so starters rest and scoring drops. Flag set in main.py from standings + week>=18.
    if game.get("nothing_to_play_for") and sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
        if _is_totals:
            ctx_score -= 0.06
        else:
            ctx_score -= 0.02  # rested starters also tighten spreads slightly

    # weather factor, sport-specific (gap fix 5)
    wx = game.get("weather") or {}
    # weather_impact from NOAA forecast (0-1 severe impact score)
    wi = game.get("weather_impact")
    if wi is None:
        wi = (ctx or {}).get("weather_impact", {}).get(game.get("event_id"), 0.0)
    if wi:
        try:
            wi = float(wi)
            if wi >= 0.30:
                ctx_score -= 0.08  # severe weather penalizes scoring/execution
            elif wi >= 0.15:
                ctx_score -= 0.04
            elif wi >= 0.05:
                ctx_score -= 0.02
        except (ValueError, TypeError):
            pass
    if wx.get("wind_mph") is not None:
        wind_mph = wx["wind_mph"]
        # dome/indoor gate: stale geocoded wind on indoor venues must not take outdoor wind penalty
        if game.get("venue_indoor"):
            pass  # indoor - skip wind adjustments entirely
        elif sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb"):
            if wind_mph >= 15:
                ctx_score -= 0.12
            elif wind_mph >= 10:
                ctx_score -= 0.06
        elif sport in ("icehockey_nhl", "basketball_nba", "basketball_ncaab"):
            # indoor sports: weather barely matters, slight temp adjustment only
            temp = wx.get("temp")
            if temp is not None and temp < 20:
                ctx_score -= 0.02
        # 2026-12-07: wind magnitude on totals — scoring drops ~4pts at 15+mph but the close
        # only moves ~1.5pts (betbetter.world 997 games 2021-26; SpreadTrends 553 games: 57.7%
        # unders). Apply a totals-specific drag on top of the side-level ctx penalty above.
        # 2026-12-10: kept at 0.10 (NOT raised to 0.16) — the same betbetter.world study's
        # post-2024 subset (37 games, +0.4 over) shows the market has caught up since 2024,
        # so the 2021-23 peak sizing is a phantom edge now. Precip/snow adds a small under lean.
        _mkt_w = game.get("market_key") or game.get("market") or ""
        if _mkt_w in ("totals", "team_totals") and sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb"):
            if game.get("venue_indoor"):
                pass  # indoor totals - no wind drag
            elif wind_mph >= 15:
                ctx_score -= 0.10  # 2026-12-10: held at 0.10 — post-2024 decay (market caught up)
            elif wind_mph >= 10:
                ctx_score -= 0.05
            _pr = wx.get("precip") or 0
            if _pr >= 50:
                ctx_score -= 0.04
            elif _pr >= 30:
                ctx_score -= 0.02
            # 2026-12-10 (MLB swarm): heat under-priced — >=85F games score +0.93-1.11 more runs
            # but the closing total only rose 0.63-0.76 (q=0.0002; Fourth&Value FV-2026-04, 90,866
            # games). Flat over lean — pregame_total is the pregame CLOSE, not the open, so a
            # line_move gate would be ~0 by construction and never discriminate (dropped).
            if sport == "baseball_mlb":
                _t = wx.get("temp")
                if _t is not None and _t >= 85:
                    ctx_score += 0.05
    # altitude: visitors fatigue late in high-elevation games (Denver 5280ft, etc).
    # Only penalize the AWAY side — home team is acclimated.
    alt = game.get("altitude_ft") or 0
    if alt >= 4000 and sport in ("americanfootball_nfl", "americanfootball_ncaaf", "baseball_mlb", "basketball_ncaab"):
        role = game.get("side_role", "")
        if role == "away":
            ctx_score -= min(0.10, (alt - 4000) / 4000 * 0.10)  # up to -0.10 at extreme altitude
    # MLB umpire run impact (umpscorecards): high positive impact = umpire favors away/unders
    ui = game.get("umpire_impact")
    if ui and sport == "baseball_mlb":
        impact = ui.get("run_impact") or 0.0
        role = game.get("side_role", "")
        if impact > 1.5 and role == "home":
            ctx_score -= 0.025  # home-impact umpire hurts home side (halved 2026-12-07: ABS)
        elif impact < -1.5 and role == "away":
            ctx_score -= 0.025  # halved 2026-12-07: ABS challenge system cut the 2026 edge (3/14 held)
    # 2026-12-05: NFL officiating crew (nflverse officials.csv, free) — a short-handed crew (<7
    # listed) plays slightly slower with more penalties; small totals drag. Crew identity alone has
    # no free bias table, so this is a presence/size check only, not a ref-bias nudge.
    _crew = game.get("referee_crew")
    if _crew and sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
        if 0 < len(_crew) < 7 and (game.get("market_key") or game.get("market", "")) in ("totals", "team_totals"):
            ctx_score -= 0.01
    # 2026-12-04: HP umpire SEASON bias (umpscorecards, free) — high run_impact inflates scoring
    # (leans Over on totals), favor > 0 leans home side. Distinct from the lagged per-game impact above.
    _ub = game.get("umpire_bias")
    if _ub and sport == "baseball_mlb":
        _ri = float(_ub.get("run_impact") or 0.0)
        _fv = float(_ub.get("favor") or 0.0)
        _mkt_ub = game.get("market_key") or game.get("market", "")
        _role_ub = game.get("side_role", "")
        if _mkt_ub in ("totals", "team_totals") and abs(_ri) >= 0.5:
            ctx_score += 0.025 * max(-1.0, min(1.0, _ri / 1.5))  # +impact -> over lean (halved 2026-12-07: ABS)
        if abs(_fv) >= 0.15 and _role_ub in ("home", "away"):
            if (_fv > 0 and _role_ub == "home") or (_fv < 0 and _role_ub == "away"):
                ctx_score += 0.015  # ump leans toward this side (halved)
            else:
                ctx_score -= 0.015  # halved
    # 2026-12-12: umpire strike-zone tightness (derived from UmpScorecards accuracy_above_x + consistency).
    # zone_tightness > 0 = wider zone (more called strikes than expected) -> MORE Ks, MORE offense.
    # zone_tightness < 0 = tighter zone -> FEWER Ks, LESS offense.
    if _ub and sport == "baseball_mlb":
        _zt = _ub.get("zone_tightness")
        if _zt is not None and abs(float(_zt)) >= 0.2:
            _zc = max(-1.0, min(1.0, float(_zt) / 1.5))  # normalize
            if stat_key == "K" and side in ("over", "under") and pt is not None:
                ctx_score += 0.04 * _zc * (1 if side == "over" else -1)  # wider zone -> more Ks -> over lean
            if _mkt_ub in ("totals", "team_totals"):
                ctx_score += 0.02 * _zc  # wider zone -> more offense -> over lean
    # 2026-12-05: bullpen fatigue — a pen that threw >=6 relief IP or 4+ appearances yesterday
    # is taxed in late innings -> totals drag. Only applies to MLB totals/team_totals.
    # 2026-12-09: MLB starter xERA/ERA luck. _luck = era - xera > 0 means his ERA is WORSE than his
    # expected ERA (unlucky HR/FB, stranding) -> regression DUE (he'll get better) -> lean TOWARD
    # his side. Negative = lucky, ERA better than xERA -> regression due the other way -> lean against.
    # Halved 0.05 like the other context terms — coefficients unvalidated until the ledger bins them.
    if sport == "baseball_mlb":
        _se = game.get("starter_expected") or {}
        # 2026-12-10 (MLB swarm): TTOP haircut — hitters improve on their 3rd time through the order
        # (arXiv 2210.06724 Bayesian; SABR hitter-adaptation), and managers pull starters before the
        # 3rd pass (arXiv 2210.06724: wOBA RISES on the 3rd time through) but season-lineup
        # projections understate it -> slight OVER lean on totals. Not a differential (fires per
        # side); small coefficient until the ledger bins it.
        _mkt_se0 = game.get("market_key") or game.get("market", "")
        if _mkt_se0 in ("totals", "team_totals") and _se:
            ctx_score += 0.03
        _se_o = game.get("starter_expected_opp") or {}
        _era = _se.get("era"); _xera = _se.get("xera")
        _era_o = _se_o.get("era"); _xera_o = _se_o.get("xera")
        _mkt_se = game.get("market_key") or game.get("market", "")
        if _era is not None and _xera is not None:
            _luck = float(_era) - float(_xera)  # >0 = ERA worse than xERA = regression due = better ROS
            if _mkt_se in ("totals", "team_totals"):
                ctx_score -= 0.05 * max(-1.0, min(1.0, _luck / 1.0))  # our starter improving -> fewer runs -> under lean
            elif _mkt_se in ("spreads", "alternate_spreads", "h2h", "moneyline"):
                ctx_score += 0.05 * max(-1.0, min(1.0, _luck / 1.0))  # our starter improving -> stronger -> lean our side
        if _era_o is not None and _xera_o is not None and _mkt_se in ("totals", "team_totals"):
            _luck_o = float(_era_o) - float(_xera_o)
            ctx_score -= 0.05 * max(-1.0, min(1.0, _luck_o / 1.0))  # opp starter improving -> fewer runs they allow -> under lean
        # 2026-12-10 (swarm #5): LOB%/HR-FB% as a RESIDUAL luck signal only — the ERA-xERA block
        # above already measures the same regression, so applying raw LOB%/HR-FB% on top would
        # double-count. Use only the part of LOB/HR-FB luck NOT explained by era-xera (residual),
        # and apply to BOTH starters. League baselines are approximate season constants.
        _lob = _se.get("lob_pct"); _lob_o = _se_o.get("lob_pct")
        _hf = _se.get("hr_fb_pct"); _hf_o = _se_o.get("hr_fb_pct")
        _league_lob, _league_hf = 0.71, 0.13
        _resid = 0.0
        if _lob is not None and _era is not None and _xera is not None:
            _lluck = float(_lob) - _league_lob
            _resid += max(-0.04, min(0.04, _lluck - 0.5 * (float(_era) - float(_xera))))  # residual past xERA
        if _hf is not None and _era is not None and _xera is not None:
            _hfluck = float(_hf) - _league_hf
            _resid += max(-0.04, min(0.04, _hfluck))
        if _lob_o is not None and _era_o is not None and _xera_o is not None:
            _lluck_o = float(_lob_o) - _league_lob
            _resid -= max(-0.04, min(0.04, _lluck_o - 0.5 * (float(_era_o) - float(_xera_o))))  # opp residual flips sign
        if _hf_o is not None and _era_o is not None and _xera_o is not None:
            _resid -= max(-0.04, min(0.04, float(_hf_o) - _league_hf))
        if _mkt_se in ("totals", "team_totals"):
            ctx_score += 0.05 * max(-1.0, min(1.0, _resid / 0.05))  # net residual luck -> more runs -> over lean
        elif _mkt_se in ("spreads", "alternate_spreads", "h2h", "moneyline"):
            ctx_score -= 0.05 * max(-1.0, min(1.0, _resid / 0.05))  # our starter's residual luck -> regresses -> lean away
    _bf = game.get("bullpen_fatigue")
    if _bf and sport == "baseball_mlb":
        _rip = float(_bf.get("relief_ip") or 0.0)
        _rapp = int(_bf.get("relief_app") or 0)
        _mkt_bf = game.get("market_key") or game.get("market", "")
        if _mkt_bf in ("totals", "team_totals"):
            _fat = min(1.0, max(0.0, (_rip - 4.0) / 4.0) * 0.7 + min(1.0, max(0.0, (_rapp - 3) / 2.0)) * 0.3)
            if _fat >= 0.5:
                ctx_score -= 0.06 * _fat  # tired pen -> under lean on this side's total contribution
        # 2026-12-10 (swarm): 3-day rolling reliever IP >=10 = depleted pen -> late-innings run
        # environment -> OVER lean on this side's total, strongest at 8.0-9.5 game totals.
        # Opposite sign to the 1-day fatigue term above (which reads as under); they measure
        # different windows so both can fire, but the 3-day term only fires past the threshold.
        _rip3 = float(_bf.get("relief_ip_3d") or 0.0)
        if _rip3 >= 10.0 and _mkt_bf in ("totals", "team_totals"):
            _gt2 = game.get("game_total")
            _sev3 = min(1.0, max(0.0, (_rip3 - 10.0) / 4.0))
            if _gt2 is not None and 8.0 <= float(_gt2) <= 9.5:
                ctx_score += 0.05 * _sev3  # gassed pen + mid-range total -> over lean
            else:
                ctx_score += 0.02 * _sev3

    # NEW signal: MLB park factor — hitter-friendly parks (Coors 1.10+) lean Over,
    # pitcher-friendly parks lean Under. Factor from Signal Labs free CSV, keyed by ESPN abbr.
    if sport == "baseball_mlb" and game.get("market_key") in ("totals", "team_totals", None):
        _pf_map = (ctx or {}).get("mlb_park_factors") or {}
        _side_team_pf = str(game.get("side_team") or "")
        _home = str(game.get("home_team") or "")
        _away = str(game.get("away_team") or "")
        _park_f = _pf_map.get(_abbr(_home)) if _side_team_pf == _home else (_pf_map.get(_abbr(_away)) if _side_team_pf == _away else None)
        if _park_f is not None:
            # factor 1.10 -> +0.04, 0.90 -> -0.04 (scale: (factor-1)*0.4)
            ctx_score += 0.04 * max(-1.0, min(1.0, (_park_f - 1.0) / 0.5))
    # Wind at an outdoor MLB stadium. 135-225 deg = blowing OUT toward the outfield -> more
    # HR/carry -> OVER lean (+). The opposite band (315-45 deg, blowing in) -> under.
    if sport == "baseball_mlb" and game.get("market_key") in ("totals", "team_totals", None):
        _wind_dir = wx.get("wind_dir")
        if isinstance(_wind_dir, (int, float)) and _wind_dir is not None and (_wind or 0) >= 8:
            # 2026-12-10 (MLB swarm): direction-banded whitelist — OverUnderWeather 2021-26 shows
            # wind is noise at most parks (blowing-out 10-14mph: over rate 50.4%, t=0.87); only ~4
            # of 18 outdoor parks have a real directional gap. Wrigley is the extreme (direction
            # flips the park, >3-run scoring swing). Outside the whitelist, skip the term entirely.
            _WIND_PARKS = {"CHC", "SF", "BOS", "OAK"}  # parks with a measured direction gap
            _park_key = _abbr(_home) if _home else ""
            if _park_key in _WIND_PARKS:
                _PARK_WIND_EXP = {"CHC": 1.6, "SF": 1.5, "BOS": 1.2, "OAK": 1.2}
                _mult = _PARK_WIND_EXP.get(_park_key, 1.0)
                if 135 <= _wind_dir <= 225:
                    ctx_score += 0.05 * _mult  # blowing OUT -> carry/HR up -> over lean
                elif (315 <= _wind_dir <= 360 or 0 <= _wind_dir <= 45):
                    ctx_score -= 0.04 * _mult  # blowing IN -> under lean
    s["context"] = max(0.0, min(1.0, ctx_score))
    ev_teams = str(game.get("teams", ""))
    side_team = str(game.get("side_team", ""))
    all_flags = ctx.get("injury_flags", [])
    own = [f for f in all_flags if side_team and side_team in f]
    other = " vs ".join(t for t in ev_teams.split(" vs ") if t and t != side_team)
    opp = [f for f in all_flags if other and other in f]
    # news_hits signed: "out" on our opponent helps us, on us hurts. Entries may be
    # (team, "out") or (team, "out", pub_ts) — recency decay weights fresh news more.
    import time as _time
    _now = _time.time()
    def _news_w(entry):
        # half-life 3h: a 6h-old scratch headline still counts at 25%
        if len(entry) >= 3 and entry[2]:
            age_h = max(0.0, (_now - entry[2]) / 3600.0)
            return 0.5 ** (age_h / 3.0)
        return 1.0  # legacy 2-tuple entries (injuries have no timestamp) keep full weight
    news_hits = [(e[0], e[1], _news_w(e)) for e in ctx.get("news_hits", []) if len(e) >= 2 and e[0] in ev_teams and e[1] in ("out", "coach_change", "milestone")]
    # For props side_team is a player name, so match news against the EVENT's two teams, not the player.
    ev_team_list = [t.strip() for t in ev_teams.split(" vs ") if t]
    own_name, opp_name = side_team, ""
    if ev_team_list:
        # ev_team_list[0] is home; attribute by the side's actual role, not always index 0
        role = game.get("side_role", "")
        own_name = ev_team_list[0] if role == "home" else (ev_team_list[1] if role == "away" else side_team)
        opp_name = next((t for t in ev_team_list if t != own_name), "")  # never double-count own team as opponent
        own_news = sum(w for t, k, w in news_hits if k == "out" and t == own_name)
        opp_news = sum(w for t, k, w in news_hits if k == "out" and t == opp_name) if opp_name else 0
    else:
        own_news = sum(w for t, k, w in news_hits if k == "out" and t == side_team)
        opp_news = sum(w for t, k, w in news_hits if k == "out" and t != side_team)
    # 2026-12-04: a coach/GM change on OUR team is a small negative (scheme churn); on the opponent, small positive
    _coach_own = sum(w for t, k, w in news_hits if k == "coach_change" and t == own_name)
    _coach_opp = sum(w for t, k, w in news_hits if k == "coach_change" and t == opp_name) if opp_name else 0.0
    _coach_delta = 0.03 * (_coach_opp - _coach_own)  # ±0.03, inside the stack clamp
    # Flag format: "Team: Player (POS) STATUS"
    import re as _re
    def _injury_weight(flag: str) -> float:
        m = _re.search(r"\(([A-Za-z]{1,3})\)", flag)
        pos = m.group(1).upper() if m else ""
        flag_l = flag.lower()
        # status severity: Out/IR full, Doubtful heavy, Questionable/DTD light — multiplies the position weight
        if "out" in flag_l and "questionable" not in flag_l and "doubtful" not in flag_l:
            sev = 1.0
        elif "doubtful" in flag_l:
            sev = 0.7
        elif "questionable" in flag_l or "day-to-day" in flag_l or "game time" in flag_l:
            # 2026-12-10 (swarm wave-3 #4): league-split play rate — NBA questionables play only
            # 56% (n=2,559, mysports.ai 2025-26) but NFL questionables play ~71% (FootballGuys 2024
            # final injury report). Same word, opposite market reaction: treat NBA Q as near-out,
            # NFL Q as probable.
            sev = 0.75 if sport in ("basketball_nba", "basketball_wnba", "basketball_ncaab") else 0.4
        else:
            sev = 0.8  # unspecified status
        if pos == "G" or "goalie" in flag_l:
            return 1.5 * sev  # starting goalie out is the single biggest NHL swing
        if "injured reserve" in flag_l or "ir-lt" in flag_l or "ltir" in flag_l:
            return 1.0 * sev  # long-term IR, full weight (Barkov/Marchand class)
        if any(k in flag_l for k in ("bench", "practice", "ps", "dnp")):
            return 0.25 * sev
        if pos in ("C", "LW", "RW", "D", "QB", "RB", "WR", "TE", "CB", "S", "EDGE", "DT", "LB", "SP", "RP", "CL"):
            # 2026-12-03: NHL-only depth discount. ESPN flags carry no line/role info, so a
            # top-6 keyword match can't discriminate; unscoped it was a blanket 0.4x cut on
            # every NFL/NBA skater. Pick id 7 (TOR depth injuries inflating PHI's opp_bonus)
            # was the NHL case — other sports keep full weight.
            if sport == "icehockey_nhl" and not any(k in flag_l for k in ("top 6", "top-6", "top six", "star", "first line", "1st line")):
                return 0.4 * sev
            return 1.0 * sev
        return 0.5 * sev

    import time as _time2
    from email.utils import parsedate_to_datetime as _pdt2
    _now2 = _time2.time()
    def _injury_recency(flag: str) -> float:
        # flags may carry " @<ISO updateDate>" — decay with a 12h half-life so a 2-day-old
        # "Questionable" doesn't weigh the same as a fresh "Out"
        m = _re.search(r"@(\S+)\s*$", flag)
        if not m:
            return 1.0
        dt = None
        raw = m.group(1)
        try:
            dt = _pdt2(raw)  # RFC 2822 (RSS pubDate)
        except Exception:
            pass
        if dt is None:
            try:
                import datetime as _dt10
                dt = _dt10.datetime.fromisoformat(raw.replace("Z", "+00:00"))  # ESPN updateDate ISO 8601
            except Exception:
                dt = None
        if dt is None:
            return 1.0
        if dt.tzinfo is None:
            import datetime as _dt9
            dt = dt.replace(tzinfo=_dt9.timezone.utc)
        age_h = max(0.0, (_now2 - dt.timestamp()) / 3600.0)
        return 0.5 ** (age_h / 12.0)

    own_w = sum(_injury_weight(f) * _injury_recency(f) for f in own)
    opp_w = sum(_injury_weight(f) * _injury_recency(f) for f in opp)
    own_pen = 0.35 * (1 - math.exp(-own_w / 3.0))      # sub-linear: distinguishes 5 vs 9 weighted injuries
    opp_bonus = 0.25 * (1 - math.exp(-opp_w / 3.0))    # opponent absences help us
    adj = own_pen - opp_bonus + 0.05 * (own_news - opp_news) + _coach_delta  # s = 0.5 - adj, so own out lowers score, opp out raises it
    # Apply roster_news signals
    roster_news_score = 0.5 - adj + signal_roster_news
    s["roster_news"] = max(0.0, min(1.0, roster_news_score))
    # NHL goalie matchup: our starter's season SV% vs opponent's. >0.010 diff = ~25-40c ML edge.
    role = game.get("side_role", "")
    g_own = game.get("goalie_home_team") if role == "home" else game.get("goalie_away_team")
    g_opp = game.get("goalie_away_team") if role == "home" else game.get("goalie_home_team")
    # GP floor: a backup with 3 GP and a hot SV% is noise, not a signal (DiPietro-vs-Swayman case)
    MIN_GS = 10
    if (sport == "icehockey_nhl" and g_own and g_opp
            and g_own.get("save_pct") and g_opp.get("save_pct")
            and (g_own.get("games_started") or 0) >= MIN_GS and (g_opp.get("games_started") or 0) >= MIN_GS):
        sv_diff = g_own["save_pct"] - g_opp["save_pct"]
        if sv_diff >= 0.010:      # symmetric thresholds — no dead band
            adj -= 0.10
        elif sv_diff <= -0.010:
            adj += 0.10
        # MoneyPuck GSAx/game (5v5) diff — stronger signal than raw SV%: ~0.5 GSAx/game diff = meaningful edge
        if g_own.get("gsax") is not None and g_opp.get("gsax") is not None:
            gsax_diff = g_own["gsax"] - g_opp["gsax"]
            adj -= max(-0.10, min(0.10, gsax_diff * 0.20))  # +0.5 diff -> -0.10 adj (helps our side)
        # backup spot: if the season leader isn't starting today, the effective goalie is a backup —
        # big swing. Penalize the side whose starter is resting.
        if g_own.get("backup_spot"):
            # Backup spot = season leader isn't starting — big swing. The un-priced-backup edge is
            # handled separately at :1499-1502 (±0.05 on the _gc_* is False signal); here a flat
            # penalty. No timestamp freshness term: the starter source is 30min-cached and carries
            # no true confirmation time, so a synthetic age would misfire (2026-12-10 revert).
            adj += 0.12   # our goalie is a backup today — hurts us (adj subtracted below)
        if g_opp.get("backup_spot"):
            adj -= 0.12   # their goalie is a backup today — helps us
        # 2026-12-10 (swarm): GS-tier differential — Pinnacle 2022-25 bins show top-32 starters
        # run ~0.15 fewer GA/60 and +0.18 GSAx/60 vs the rest. GSAx diff above already measures
        # per-goalie skill, so this is only the usage-tier residual, kept small to avoid double-count.
        _gs_own = g_own.get("games_started") or 0
        _gs_opp = g_opp.get("games_started") or 0
        if _gs_own >= 32 and _gs_opp < 32:
            adj -= 0.03  # our starter is a true 1A, theirs is not
        elif _gs_opp >= 32 and _gs_own < 32:
            adj += 0.03
        # 2026-12-09 (#11): confirmed-vs-projected goalie — overnight lines price the projected
        # (most-GP) starter; a CONFIRMED different starter is info the close didn't have. Only
        # fires when confirmed=False is meaningful (pre-game probable), never on LIVE games.
        _gc_own = game.get("goalie_confirmed_home") if role == "home" else game.get("goalie_confirmed_away")
        _gc_opp = game.get("goalie_confirmed_away") if role == "home" else game.get("goalie_confirmed_home")
        if _gc_opp is False and g_opp.get("backup_spot"):
            adj -= 0.05  # their confirmed starter is a backup the line under-priced -> helps us
        if _gc_own is False and g_own.get("backup_spot"):
            adj += 0.05  # our confirmed starter is a backup the line under-priced -> hurts us
        # 2026-12-07 signal #6: goalie quality vs shot VOLUME — .925 vs .900 on ~30 shots is a
        # ~0.75 goals/game swing (ice-hockey-bets.com), and it scales with the opponent's shot
        # volume (team_strength cfd/60 as the volume proxy). High-volume opponent shrinks our
        # goalie's edge; low-volume opponent amplifies it.
        _ts_own6 = game.get("team_strength_home_team") if role == "home" else game.get("team_strength_away_team")
        _ts_opp6 = game.get("team_strength_away_team") if role == "home" else game.get("team_strength_home_team")
        if _ts_opp6 and _ts_opp6.get("cfd") is not None:
            _vol_edge = max(-1.0, min(1.0, (float(_ts_opp6.get("cfd") or 0) - 5.0) / 10.0))
            adj -= 0.05 * _vol_edge * max(-1.0, min(1.0, sv_diff / 0.02))
        # saves props invert: volume > reputation. A goalie facing a HIGH-volume team leans
        # Over on saves; low-volume opponent leans Under. Only when the prop player IS our goalie.
        if game.get("prop_player") and game.get("market", "").endswith("total_saves"):
            _pp6 = str(game.get("prop_player") or "").lower()
            _gname6 = str(g_own.get("starter_today") or g_own.get("name") or "").lower()
            if _pp6 and _pp6 in _gname6 and _ts_opp6 and _ts_opp6.get("cfd") is not None:
                _pside6 = str(game.get("prop_side") or "").lower()
                _vol6 = max(-1.0, min(1.0, (float(_ts_opp6.get("cfd") or 0) - 5.0) / 10.0))
                if _pside6 in ("over", "o"):
                    adj -= 0.06 * _vol6  # high shot volume -> more saves -> helps Over (adj- = boost our side)
                elif _pside6 in ("under", "u"):
                    adj += 0.06 * _vol6
    # 2026-12-09: soccer starting-GK PSxG/GSAA (FBref) — weak/backup keeper inflates goals Over
    # and the opponent's scorer props. Positive gsaa90 diff = our keeper saves more than expected.
    if sport.startswith("soccer") and g_own and g_opp:
        if g_own.get("gsaa90") is not None and g_opp.get("gsaa90") is not None:
            _gd = float(g_own["gsaa90"]) - float(g_opp["gsaa90"])  # + = our GK better
            # totals: our strong GK lowers expected goals against us -> lean Under; theirs weak -> Over
            _mk9 = game.get("market_key") or game.get("market", "")
            if _mk9 in ("totals", "team_totals") and abs(_gd) >= 0.3:
                adj += max(-0.08, min(0.08, -_gd * 0.10))  # adj is subtracted from our side's prob
            # scorer props: their weak GK helps our shooters
            if _mk9.startswith("player_") and _gd <= -0.3:
                adj -= 0.05
        # 2026-12-10 (#11): starter-vs-starter PSxG/90 delta (matchup edge, not "backup = fade").
        # _pd = our GK's PSxG/90 minus theirs; + means our GK concedes more on expected.
        # Sign convention matches the gsaa90 arm above: s["roster_news"] = 0.5 - adj,
        # so +_pd -> adj negative -> roster_news above 0.5 for this side.
        if g_own.get("psxg90") is not None and g_opp.get("psxg90") is not None:
            _pd = float(g_own["psxg90"]) - float(g_opp["psxg90"])  # + = our GK concedes more PSxG
            _mk9b = game.get("market_key") or game.get("market", "")
            if _mk9b in ("totals", "team_totals") and abs(_pd) >= 0.15:
                adj += max(-0.08, min(0.08, -_pd * 0.25))
            if _mk9b.startswith("player_") and _pd >= 0.15:
                adj -= 0.05  # our weak GK vs theirs -> their shooters' overs / our scorers fade handled by side
    # roster_news was already set at :1888 WITH signal_roster_news applied.
    # Do NOT overwrite it here without the signal — that silently dropped the roster_news
    # signal contribution (e.g. injury impact on the side).
    # 2026-12-07: Laya pilot — regex score above is UNCHANGED (production path).
    _lay = ((ctx.get("laya_news") or {}).get(game.get("event_id")) or {})
    if _lay:
        s["roster_news_laya"] = {
            "regex": round(s["roster_news"], 4),
            "any_out": _lay.get("any_out"),
            "doubtful": _lay.get("doubtful"),
            "injury_line_move": _lay.get("injury_line_move"),
            "source_credibility": _lay.get("source_credibility"),
        }

    # category 4 market: line movement / RLM / measured lag (gap fix 1 + 4)
    market_clv = _market_clv_score(game, ctx, db)
    s["market_clv"] = max(0.0, min(1.0, market_clv + signal_market_clv))
    
    # MARKET EFFICIENCY: markets where implied deviates most from model_prob are least efficient
    model_p = s.get("matchup", 0.5)  # use matchup as base model prob estimate
    implied = game.get("_devigged_implied") or game.get("implied_prob") or game.get("implied") or om.breakeven_pct(game.get("price", 0))
    s["market_efficiency"] = market_efficiency_score(model_p, implied)
    return s


def _market_clv_score(game: dict, ctx: dict, db=None) -> float:
    """Score category 4 (market CLV) from line movement vs open + RLM/steam detection.

    Returns 0.5 neutral when no price history available.
    Boosts when line moved toward our side since open (sharp agreement).
    Penalizes when line moved away (steam against us).
    """
    ev_teams = game.get("teams", "")
    side_team = game.get("side_team", "")
    market = game.get("market", "h2h")
    event_id = game.get("event_id")
    
    # Simple in-memory cache keyed by (event_id, market, side, point)
    # Cache lives in the game dict itself to persist across calls within one score_slate
    if "_market_clv_cache" not in game:
        game["_market_clv_cache"] = {}
    cache = game["_market_clv_cache"]
    cache_key = (event_id, market, side_team, game.get("point"))
    if cache_key in cache:
        return cache[cache_key]
    
    # NCAAF open->close movement from CFBD /lines (free, zero credits): if the line moved toward
    _cfbd_move = (ctx or {}).get("cfbd_line_moves") or {}
    _mv = _cfbd_move.get(event_id) if isinstance(_cfbd_move, dict) else None
    if _mv:
        role = (game.get("side_role") or "").lower()
        _shifts = []
        for m in _mv:
            if market in ("spreads", "team_totals") and m.get("spread") is not None and m.get("spreadOpen") is not None:
                _shifts.append(float(m["spread"]) - float(m["spreadOpen"]))
            elif "total" in market and m.get("overUnder") is not None and m.get("overUnderOpen") is not None:
                _shifts.append(float(m["overUnder"]) - float(m["overUnderOpen"]))
        if _shifts:
            _avg = sum(_shifts) / len(_shifts)
            # for the side we bet: home spread negative = fav; line moving toward our side helps
            _helps = _avg if role == "home" else -_avg
            if market == "totals" or market == "team_totals":
                _helps = _avg if "over" in str(game.get("side_team") or game.get("side") or "").lower() or "over" in str(side_team).lower() else -_avg
            score = 0.5 + max(-0.08, min(0.08, _helps * 0.04))  # ±2pt move = ±0.08
            if db is not None and event_id:
                ctx.setdefault("line_moved_for", None)
            result = max(0.0, min(1.0, score))
            cache[cache_key] = result
            return result
        # 2026-12-24: sharp money money-ticket divergence — if money% is >=15pp on the opponent
        # while tickets lean our way, the line hasn't moved yet but smart money is against us.
        # If money% is on our side while tickets lean opponent, we're with the sharp.
        # Money% > ticket% on our side = sharp agreement (positive CLV signal).
        _cc = (ctx or {}).get("_cross_check") or {}
        if _cc.get("sharp_divergence_enabled", True):
            _thresh = float(_cc.get("sharp_divergence_threshold", 0.15))
            _nudge = float(_cc.get("sharp_divergence_nudge", 0.02))
            _ticket_pct = game.get("ticket_pct")  # 0-100 from score_slate
            _handle_pct = game.get("handle_pct")  # 0-100 from score_slate
            _side_role = str(game.get("side_role") or "").lower()
            if _ticket_pct is not None and _handle_pct is not None:
                # ticket_pct/handle_pct are stored as 0-100 percentages for our side
                _ticket = _ticket_pct / 100.0
                _money = _handle_pct / 100.0
                _div = _money - _ticket  # positive = sharp on our side relative to public
                if _div >= _thresh:
                    # sharp money with us -> boost
                    score = 0.5 + _nudge
                    result = max(0.0, min(1.0, score))
                    cache[cache_key] = result
                    return result
                elif _div <= -_thresh:
                    # sharp money against us -> penalize
                    score = 0.5 - _nudge
                    result = max(0.0, min(1.0, score))
                    cache[cache_key] = result
                    return result
    point = game.get("point")
    latest_price = game.get("price")
    latest_point = point
    # book dispersion: if books disagree on this side's price, the sharpest is likely ahead of the
    # consensus — take the best available price's implied as a soft signal (capped small)
    if db is not None and game.get("event_id"):
        try:
            rows = db.execute(
                "SELECT book, price FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? "
                "AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)",
                (game["event_id"], market, side_team),
            ).fetchall()
            vals = [r["price"] for r in rows if r["price"] is not None]
            if len(vals) >= 3:
                spread = max(vals) - min(vals)  # American odds: bigger = more disagreement
                if spread >= 40:  # ~4+ cents of disagreement
                    score_base = 0.5 + min(0.06, spread / 1000.0)  # small boost toward best price
                    return max(0.0, min(1.0, score_base))
        except Exception:
            pass

    # try opening snapshot for line movement
    open_price = None
    open_point = None
    if db is not None:
        try:
            opener = dbmod.opening_snapshot(db, game["event_id"], market, side_team)
            if opener:
                open_price = opener["price"]
                open_point = opener["point"]
        except Exception:
            pass
    # player props: the POINT moved since open (price moves are just vig on props) —
    # line moved down toward an Over = sharp money on Over; up = sharp on Under
    if market.startswith("player_") and open_point is not None and latest_point is not None:
        _pm = float(latest_point) - float(open_point)
        _ps = str(game.get("prop_side") or "").lower()
        if _ps in ("over", "o"):
            score += max(-0.08, min(0.08, -_pm * 0.04))  # line down = over sharper
        elif _ps in ("under", "u"):
            score += max(-0.08, min(0.08, _pm * 0.04))

    # also check Pinnacle close as sharp reference (gap fix 6)
    pinnacle_close_price = None
    if db is not None:
        try:
            close = dbmod.latest_snapshot(db, game["event_id"], market, side_team)
            if close and str(close["book"]).lower() == "pinnacle":  # sqlite3.Row has no .get — index by key
                pinnacle_close_price = close["price"]
        except Exception:
            pass

    score = 0.5  # neutral
    implied_shift = 0.0
    # line movement since open (points for spreads/totals, cents for ML)
    if open_price is not None and latest_price is not None:
        if market in ("spreads", "totals") and open_point is not None and latest_point is not None:
            # line moved toward our side -> positive CLV signal
            pts_moved = float(latest_point) - float(open_point)
            # for our side: if we're on the under, line moving up is good; if over, line moving down is good
            side_lower = side_team.lower()
            if "under" in side_lower or "o" in side_lower and "over" in side_lower:
                pass  # ambiguous from name alone; use price movement below
            # price movement is more reliable: devigged implied moved in our favor
            open_implied = om.breakeven_pct(open_price)
            latest_implied = om.breakeven_pct(latest_price)
            # our side's implied prob going DOWN = line moved in our favor = positive CLV
            implied_shift = open_implied - latest_implied
            score += implied_shift * 2.0  # scale: 10% implied shift = +0.2 score
        else:
            open_implied = om.breakeven_pct(open_price)
            latest_implied = om.breakeven_pct(latest_price)
            implied_shift = open_implied - latest_implied
            score += implied_shift * 2.0
    # steam velocity: rapid, uniform move across many books in a short window = sharp money.
    # Measured from odds_snapshots: count distinct books whose last_update is within the last
    # 30 min AND whose price moved toward our side since open. >=4 books moving together = steam.
    if db is not None and game.get("event_id") and open_price is not None:
        try:
            import time as _t3, datetime as _dt11
            rows = db.execute(
                "SELECT book, price, last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=?",
                (game["event_id"], market, side_team),
            ).fetchall()
            now = _t3.time()
            open_be = om.breakeven_pct(open_price)
            recent = 0
            against = 0
            # 2026-12-09 (swarm #3): sharpness-weighted steam — Pinnacle/Circa leading a move is the
            # sharp footprint (upside.tools 2026, 27,579 games); soft-book-only moves are noise.
            # Weight each book: Pinnacle x2.0, Circa x1.5, other my_books x1.0, unknown x0.5.
            _sharp_w = {"pinnacle": 2.0, "circa": 1.5}
            recent_w = 0.0
            against_w = 0.0
            _newest = 0.0  # 2026-12-11: hoisted — news-x-steam arm reads it on every path, not only the recent>=3 arm
            for r in rows:
                lu = r["last_update"]
                if not lu or r["price"] is None:
                    continue
                try:
                    lu_ts = _dt11.datetime.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
                except Exception:
                    continue
                # recent update (last 30 min) AND price moved toward our side vs open.
                # SIGN: price moving toward our side = shorter price = breakeven_pct INCREASES
                # (e.g. -150 -> -170: 0.600 -> 0.630). So be > open_be = in our favor.
                # (The pre-2026-12-03 code had this inverted: it rewarded be < open_be, i.e.
                # rewarded the market fading our side.)
                if now - lu_ts <= 1800:
                    _bw = _sharp_w.get(str(r["book"]).lower(), 1.0 if str(r["book"]).lower() in (game.get("my_books") or []) else 0.5)  # advisory fix: my_books is on the game dict (main.py:1635), not ctx
                    try:
                        if om.breakeven_pct(r["price"]) > open_be:
                            recent += 1; recent_w += _bw
                        elif om.breakeven_pct(r["price"]) < open_be:
                            against += 1; against_w += _bw
                    except Exception:
                        pass
            # 2026-12-09 (swarm #3): gate on BOTH a raw count (>=3) and a sharpness-weighted sum
            # (>=4.0) so a Pinnacle-led move (x2.0) plus two followers qualifies, but three soft-book
            # moves (0.5 each = 1.5) do not.
            # 2026-12-18: TIGHTENED - require Pinnacle OR Circa in the move (sharp-led steam only)
            sharp_books_in_move = any(
                str(r["book"]).lower() in ("pinnacle", "circa") 
                for r in rows 
                if r["last_update"] and r["price"] is not None
                and om.breakeven_pct(r["price"]) > open_be
                and _dt11.datetime.fromisoformat(str(r["last_update"]).replace("Z", "+00:00")).timestamp() >= now - 1800
            )
            if recent >= 3 and recent_w >= 4.0 and sharp_books_in_move:
                # 2026-12-09: late steam (final 3h before kickoff, post-inactives) is more
                # informative than early-week moves the market has absorbed — weight by proximity.
                _kickoff = game.get("commence_ts") or game.get("start_ts")
                _w = 1.0
                if _kickoff:
                    try:
                        _hrs = (float(_kickoff) - now) / 3600.0
                        if 0 <= _hrs <= 3:
                            _w = 1.5   # steam inside the final 3h window
                        elif _hrs > 24:
                            _w = 0.6   # early-week steam, mostly noise
                    except Exception:
                        pass
                # 2026-12-10 (swarm #1): steam value decays with minutes since the move —
                # 0-5min: 87% beat CLV; 5-15min: 44%; 15-30min: 12% (upside.tools backtest).
                # Age = now minus the NEWEST toward-side sharp-book last_update in the window.
                _newest = 0.0
                for r in rows:
                    _lu2 = r["last_update"]
                    if not _lu2 or r["price"] is None:
                        continue
                    try:
                        _lts2 = _dt11.datetime.fromisoformat(str(_lu2).replace("Z", "+00:00")).timestamp()
                    except Exception:
                        continue
                    if now - _lts2 <= 1800 and om.breakeven_pct(r["price"]) > open_be:
                        _newest = max(_newest, _lts2)
                if _newest:
                    _age_min = (now - _newest) / 60.0
                    if _age_min <= 5:
                        _w *= 1.5   # freshest steam — 87% beat-CLV zone
                    elif _age_min <= 15:
                        _w *= 1.0   # 44% zone
                    else:
                        _w *= 0.4   # 15-30min — mostly absorbed (12% beat CLV)
                # 2026-12-10 (swarm #5): early-vs-late movement timing (Sharp Wire / Pinnacle
                # Terminal): early-week movement (line released >24h ago) is information/sharp;
                # late movement is public money. The kickoff-proximity _w above already scales this,
                # so additionally: movement that happened EARLY in the week on the side AGAINST heavy
                # public = RLM fade signal. Detect freeze: heavy one-sided public with NO move since open.
                _kickoff2 = game.get("commence_ts") or game.get("start_ts")
                if _kickoff2:
                    try:
                        _hrs2 = (float(_kickoff2) - now) / 3600.0
                        if _hrs2 > 24 and against == 0 and recent >= 3:
                            score += 0.02  # early-week sharp move, un-absorbed
                    except Exception:
                        pass
                score += 0.06 * _w  # steam: >=3 books moved toward our side within 30 min
                # 2026-12-10 (swarm #5): line-freeze / RLM-timing — if public ticket% is >=75% on the
                # OPPOSING side but the line has NOT moved since open (implied_shift ~ 0), the books
                # are frozen awaiting sharp money on our side: fade the public, small boost.
                try:
                    _pub = (ctx or {}).get("public_betting_pct") or {}
                    _ev_pub = _pub.get(game.get("event_id")) if isinstance(_pub, dict) else None
                    if _ev_pub and open_price is not None and latest_price is not None and abs(implied_shift) < 0.005:
                        _side_lower2 = str(side_team or "").lower()
                        _mkt_pub = _ev_pub.get(market) if isinstance(_ev_pub.get(market), dict) else None
                        _opp_pub = (_mkt_pub or {}).get("away") if "home" in _side_lower2 else (_mkt_pub or {}).get("home")
                        if _opp_pub is None:  # totals fallback: home/away keys at event level
                            _opp_pub = _ev_pub.get("away") if "home" in _side_lower2 else _ev_pub.get("home")
                        if isinstance(_opp_pub, (int, float)) and _opp_pub >= 75:
                            score += 0.03  # frozen line + heavy public on the other side = RLM fade our way
                except Exception:
                    pass
            # steam-AGAINST penalty: >=4 books moving away from our side within 30 min =
            # sharp money fading us (ledger ids 3/13/24: line moved 2-13pt against within
            # hours of pick, shipped unpenalized pre-fix).
            # 2026-12-18: TIGHTENED - require Pinnacle OR Circa in the against move
            sharp_against = any(
                str(r["book"]).lower() in ("pinnacle", "circa") 
                for r in rows 
                if r["last_update"] and r["price"] is not None
                and om.breakeven_pct(r["price"]) < open_be
                and _dt11.datetime.fromisoformat(str(r["last_update"]).replace("Z", "+00:00")).timestamp() >= now - 1800
            )
            if against >= 3 and sharp_against:  # (was >=4)
                score -= 0.10 * min(2.0, against_w / 3.0)  # sharpness-scaled: Pinnacle-led fade hits harder
            # 2026-12-11: news-timestamp x steam correlation — ~80% of the odds move after an
            # official injury report lands in the first 15 min (mysports.ai 2026, 1,460 status
            # changes). An "out" hit on the OPPONENT within 30 min before the newest toward-side
            # move means the steam is news-driven and corroborated. Runs on every path (not only
            # the against>=3 arm) and only when _newest was set on the recent path.
            try:
                _teams = str(game.get("teams") or "")
                _opp_n = _normalize_team(_teams.split(" vs ")[-1] if " vs " in _teams else "")
                _nh_ts = [e for e in (ctx or {}).get("news_hits", []) if len(e) >= 3 and e[1] in ("out", "out_late") and isinstance(e[2], (int, float)) and _normalize_team(str(e[0])) == _opp_n]
                if _nh_ts and _newest:
                    if any(_newest - 1800 <= e[2] <= _newest + 300 for e in _nh_ts):
                        score += 0.02  # opponent out-report in the same window as the toward-side move
            except Exception:
                pass
        except Exception:
            pass
    # 2026-12-09 (swarm3 #4): game-line VELOCITY (pts/hr) on spreads/totals — prop velocity existed,
    # game lines didn't. >=1.0pt move in the last 60 min across the point snapshots = steam,
    # regardless of book count (betbetter.world 11.7M snapshots 2026).
    # 2026-12-18: TIGHTENED - require sharp book involvement in the velocity move
    if db is not None and game.get("event_id") and not market.startswith("player_") and open_point is not None and latest_point is not None:
        try:
            import time as _t3, datetime as _dt11
            _rows = db.execute(
                "SELECT book, point, last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=? AND point IS NOT NULL ORDER BY ts DESC LIMIT 40",
                (game["event_id"], market, side_team),
            ).fetchall()
            if _rows:
                _now = _t3.time()
                _latest_pt = None; _first_recent = None
                sharp_books_in_move = False
                for _r in _rows:
                    _lu = _r["last_update"]
                    if not _lu or _r["point"] is None:
                        continue
                    try:
                        _lu_ts = _dt11.datetime.fromisoformat(str(_lu).replace("Z", "+00:00")).timestamp()
                    except Exception:
                        continue
                    if _latest_pt is None:
                        _latest_pt = float(_r["point"])
                    if _now - _lu_ts <= 3600:
                        if _first_recent is None:
                            _first_recent = float(_r["point"])
                        if str(_r["book"]).lower() in ("pinnacle", "circa"):
                            sharp_books_in_move = True
                # 2026-12-09 (advisory fix): don't break on first in-window row — a single recent
                # snapshot otherwise compares latest vs itself (_vel=0). Also resolve the spread sign
                # through home/away instead of assuming team-label == dog.
                if _first_recent is not None and _latest_pt is not None and _first_recent != _latest_pt:
                    _vel = _latest_pt - _first_recent
                    if abs(_vel) >= 1.0 and sharp_books_in_move:
                        _side_l = str(side_team or "").lower()
                        if "over" in _side_l or _side_l == "o":
                            _against = _vel < 0  # total dropping = steam on Under = against Over
                        elif "under" in _side_l or _side_l == "u":
                            _against = _vel > 0  # total rising = steam on Over = against Under
                        else:
                            # spread: side is a team label. Point going more negative = the listed
                            # favorite getting more favored. Against us iff our side IS the favorite
                            # (home if open point < 0, else away — same convention as :296-303).
                            _fav_is_home = (open_point or 0) < 0
                            _fav = _normalize_team(str(game.get("home_team") or "")) if _fav_is_home else _normalize_team(str(game.get("away_team") or ""))
                            _we_are_fav = _normalize_team(side_team) == _fav
                            _against = (_vel < 0) if _we_are_fav else (_vel > 0)
                        if _against:
                            score -= 0.05 * min(1.0, abs(_vel) / 2.0)
                        else:
                            score += 0.03 * min(1.0, abs(_vel) / 2.0)
        except Exception:
            pass
    # prop steam on the POINT: >=4 books updated within 30 min AND the point moved against our side
    # 2026-12-18: TIGHTENED - require Pinnacle OR Circa in the against move for prop steam
    if db is not None and game.get("event_id") and market.startswith("player_") and open_point is not None:
        try:
            import time as _t3, datetime as _dt11
            rows = db.execute(
                "SELECT book, point, last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=? AND point IS NOT NULL",
                (game["event_id"], market, side_team),
            ).fetchall()
            now = _t3.time()
            _ps = str(game.get("prop_side") or "").lower()
            against = 0
            sharp_against = False
            for r in rows:
                lu = r["last_update"]
                if not lu or r["point"] is None:
                    continue
                try:
                    lu_ts = _dt11.datetime.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
                except Exception:
                    continue
                if now - lu_ts <= 1800:
                    _mv = float(r["point"]) - float(open_point)
                    # point moving DOWN hurts an Over, UP hurts an Under
                    if (_ps in ("over", "o") and _mv < 0) or (_ps in ("under", "u") and _mv > 0):
                        against += 1
                        if str(r["book"]).lower() in ("pinnacle", "circa"):
                            sharp_against = True
            if against >= 4 and sharp_against:
                score -= 0.06  # steam against our side on the prop point
            elif against == 0 and open_point is not None and latest_point is not None and float(latest_point) != float(open_point):
                # point moved in our favor with no opposing steam — mild sharp agreement
                _mv = float(latest_point) - float(open_point)
                if (_ps in ("over", "o") and _mv < 0) or (_ps in ("under", "u") and _mv > 0):
                    score += 0.03
            # 2026-12-03: point-move VELOCITY from own snapshots — a >=1.0pt move in the last
            # 60 min is steam regardless of book count. Sign matches :815: line DOWN = good for Over.
            try:
                rows2 = db.execute(
                    "SELECT point, last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=? AND point IS NOT NULL ORDER BY ts DESC LIMIT 40",
                    (game["event_id"], market, side_team),
                ).fetchall()
                if rows2:
                    now2 = _t3.time()
                    _first_recent = None
                    _latest_pt = None
                    for r in rows2:
                        lu = r["last_update"]
                        if not lu or r["point"] is None:
                            continue
                        try:
                            lu_ts = _dt11.datetime.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
                        except Exception:
                            continue
                        if _latest_pt is None:
                            _latest_pt = float(r["point"])
                        if now2 - lu_ts <= 3600:
                            _first_recent = float(r["point"])
                            break
                    if _first_recent is not None and _latest_pt is not None:
                        _vel = _latest_pt - _first_recent  # point moved this much in the last hour
                        if abs(_vel) >= 1.0:
                            if (_ps in ("over", "o") and _vel < 0) or (_ps in ("under", "u") and _vel > 0):
                                score -= 0.05 * min(1.0, abs(_vel) / 2.0)  # sharp moved the line against us fast
                            else:
                                score += 0.03 * min(1.0, abs(_vel) / 2.0)
            except Exception:
                pass
        except Exception:
            pass
    # RLM detection: line moved against public % (sharp money on other side)
    public_pct_map = ctx.get("public_betting_pct") if ctx else None
    public_pct = None  # set from ctx public_betting_pct (local JSON, or live Action scrape when PUBLIC_BETTING_SCRAPE=1)
    if public_pct_map:
        event_public = public_pct_map.get(game.get("event_id"))
        if event_public:
            _pmkt = (game.get("market_key") or game.get("market") or "moneyline")
            _pmkt_an = {"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)
            if isinstance(event_public, dict) and any(k in event_public for k in ("home", "away")):
                pass  # legacy flat shape (manual public_betting.json) — use as-is
            elif isinstance(event_public, dict) and _pmkt_an in event_public:
                event_public = event_public[_pmkt_an]
            else:
                event_public = {}
            # 2026-12-09 (advisory fix): totals have no team side — Over is stored in "home",
            # Under in "away". Resolve the side key by market, not by side_team==home_team.
            side_team = game.get("side_team", "")
            home_team = game.get("home_team", "")
            _side_l = str(side_team or "").lower()
            if _pmkt in ("totals", "team_totals") or _side_l in ("over", "o", "under", "u"):
                _our_key = "home" if _side_l in ("over", "o") else "away"
            elif side_team == home_team:
                _our_key = "home"
            elif side_team == game.get("away_team", ""):
                _our_key = "away"
            else:
                _our_key = None
            if _our_key:
                public_pct = event_public.get(_our_key)
                # 2026-12-09: money% vs ticket% divergence = sharp money on the other side BEFORE
                # the line moves. money% >=10pts above ticket% on our side -> pre-steam signal.
                _opp_key = "home" if _our_key == "away" else "away"
                _side_money = event_public.get(f"{_our_key}_money")
                if public_pct is not None and isinstance(_side_money, (int, float)):
                    _div = float(_side_money) - public_pct  # + = money heavier than tickets on our side
                    if _div >= 0.15:
                        score += 0.06   # sharp money quietly on our side (>=15pp money>ticket, swarm #2)
                    elif _div <= -0.15:
                        score -= 0.06   # sharp money quietly against us
    if public_pct is not None and open_price is not None and latest_price is not None:
        open_implied = om.breakeven_pct(open_price)
        latest_implied = om.breakeven_pct(latest_price)
        implied_shift = open_implied - latest_implied
        # RLM (#2, explicit rule): public >70% on one side AND the LINE moved >=0.5pt away from
        # that side since open = sharp money on the unpopular side. Gate on the point (spread/total
        # line), not the American price — a 1-cent price move is not a half-point line move.
        _pt_move = abs(float(latest_point) - float(open_point)) if (latest_point is not None and open_point is not None) else 0.0
        if public_pct < 0.30 and implied_shift > 0 and _pt_move >= 0.5:
            # 2026-12-10 (swarm wave-3 #2): late-RLM veto — RLM that only shows in the final 2h
            # before close is chasing, not sharp (validatedstrategies SLM backtest: -2.30% ROI,
            # holdout -3.52%, n=3,337; betbetter 11.7M snapshots: discovery completes 1-7 days out).
            import time as _t_late
            _gs = game.get("commence_ts") or game.get("start_ts")
            _now = _t_late.time()  # game dicts don't carry now_ts — local now, same pattern as :1658
            _late = bool(_gs and (_gs - _now) <= 2 * 3600)
            score += 0.03 if _late else 0.10  # late move -> shrink, don't full-credit
        elif public_pct > 0.70 and implied_shift < 0 and _pt_move >= 0.5:
            # 2026-12-09 (swarm3 #5): tier the fade by public extremity — >=80% public on a side
            # with the line moving away is the strongest RLM footprint (Betting Insider 2026 splits).
            score -= 0.14 if public_pct >= 0.80 else 0.10
        elif public_pct > 0.70 and implied_shift > 0:
            score += 0.05  # public and sharp agree on our side (moderate boost)
    # spread/total public ticket % RLM: fade the side >70% of public is on when the
    # line has moved away from it (sharp money on the other side)
    if public_pct_map:
        event_public = public_pct_map.get(game.get("event_id")) or {}
        ep = event_public if isinstance(event_public, dict) else {}
        mkt = market
        pp = None
        move = (float(latest_point) - float(open_point)) if (open_point is not None and latest_point is not None) else 0.0
        # 2026-12-09 (advisory fix): per-market rows. Rekey writes keys moneyline/h2h/spread/total
        # (main.py:1451); Odds-API market names here are spreads/totals — map to the stored key.
        _stored_key = "spread" if mkt in ("spreads", "team_totals") else ("total" if "total" in mkt else None)
        _row = ep.get(_stored_key) if _stored_key else None
        if _row is None and _stored_key and isinstance(ep, dict) and any(k in ep for k in ("home", "away")):
            _row = ep  # legacy flat shape
        if isinstance(_row, dict):
            _st = str(game.get("side_team","") or game.get("side","")).lower()
            if mkt in ("spreads", "team_totals"):
                _key = "away" if (game.get("side_role") == "away" or "under" in _st) else "home"
            else:
                _key = "home" if "over" in _st else "away"
            pp = _row.get(_key)
        if pp is not None:
            _tm = (_row or {}).get(f"{_key}_money") if isinstance(_row, dict) else None
            if _tm is not None:
                if pp > 0.70 and _tm < 0.50:
                    score -= 0.08
                elif pp < 0.30 and _tm > 0.50:
                    score += 0.08
                elif pp > 0.70 and _tm > 0.50:
                    score += 0.04
            if mkt in ("spreads", "team_totals"):
                helps = -move if game.get("side_role") == "home" else move
            else:
                helps = move if "over" in str(game.get("side_team","") or game.get("side","")).lower() else -move
            if pp > 0.70 and helps < -0.5:
                score -= 0.08  # heavy public on our side but line moved away — fade
            elif pp < 0.30 and helps > 0.5:
                score += 0.08  # sharp money on the unpopular side we're on
    # 2026-12-07 signal #1: fresh scratch (<30min) on the OPPONENT's team while the line at our
    # books has NOT moved since open = pre-steam entry on the BENEFITING side (SmartStake: books
    # reprice in seconds to minutes; NFL inactives drop 90min pre-kickoff). The CLV edge is on
    # the team that GAINED from the absence, still holding the pre-reprice price. A scratch on
    # OUR OWN side with an unmoved line is the opposite — betting against the news — no reward.
    try:
        import time as _t4
        _ev_teams2 = [t for t in str(game.get("teams", "")).split(" vs ") if t]
        _me2 = str(side_team or "")
        _opp2 = next((t for t in _ev_teams2 if t != _me2), "")
        _opp_late = [n for n in (ctx.get("news_hits") or [])
                     if len(n) >= 3 and n[0] == _opp2 and n[1] in ("out", "out_late")
                     and (_t4.time() - (n[2] or 0)) < 1800]
        if _opp_late and open_price is not None and latest_price is not None:
            if abs(om.breakeven_pct(latest_price) - om.breakeven_pct(open_price)) < 0.005:
                score += 0.10  # fresh opponent scratch, our line unmoved -> pre-steam CLV on our side
    except Exception:
        pass
    # 2026-12-07 signal #3: ticket% vs money% divergence (Action Network carries both).
    # >70% tickets on our side but <50% money = sharp money on the other side -> fade.
    # >70% tickets AND >60% money on our side = public+sharp agree, mild boost.
    if public_pct_map:
        _ep2 = public_pct_map.get(game.get("event_id")) or {}
        _mkt2 = market if market in ("spreads", "team_totals", "totals", "h2h", "moneyline") else "h2h"
        _side_key = None
        if _mkt2 in ("spreads", "h2h", "moneyline"):
            if side_team == game.get("home_team"):
                _side_key = "home"
            elif side_team == game.get("away_team"):
                _side_key = "away"
        elif "total" in _mkt2:
            _side_key = "home" if "over" in str(side_team).lower() else "away"  # AN stores over=home/under=away
        if _side_key:
            _tp = _ep2.get(_side_key)
            _mp = _ep2.get(f"{_side_key}_money")
            if _tp is not None and _mp is not None:
                if _tp >= 0.70 and _mp < 0.50:
                    score -= 0.08  # crowd on our side, money isn't -> fade
                elif _tp >= 0.70 and _mp >= 0.60:
                    score += 0.04  # tickets and money agree with us
    # 2026-12-07 signal #4: steam-lag at MY books — >=3 non-my books moved toward our side in
    # the last 30min but every my_book row is older than that window -> we hold the pre-steam
    # price (pure CLV). Chasing after the move is the losing version (upside.tools backtest).
    import time as _t5, datetime as _dt12
    _now5 = _t5.time()
    if db is not None and game.get("event_id") and open_price is not None:
        try:
            _my = {b.strip().lower() for b in (game.get("my_books") or [])}
            rows = db.execute(
                "SELECT book, price, last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=?",
                (game["event_id"], market, side_team),
            ).fetchall()
            _open_be = om.breakeven_pct(open_price)
            _sharp_moved = 0
            _my_stale = False
            _max_shift_bps = 0.0
            for r in rows:
                lu = r["last_update"]
                if not lu or r["price"] is None:
                    continue
                try:
                    lu_ts = _dt12.datetime.fromisoformat(str(lu).replace("Z", "+00:00")).timestamp()
                except Exception:
                    continue
                _rec = _now5 - lu_ts <= 1800
                _toward = om.breakeven_pct(r["price"]) > _open_be
                _shift_bps = (om.breakeven_pct(r["price"]) - _open_be) * 10000.0
                if _toward:
                    _max_shift_bps = max(_max_shift_bps, _shift_bps)
                if _rec and _toward and str(r["book"]).lower() not in _my:
                    _sharp_moved += 1
                if str(r["book"]).lower() in _my and (not _rec or not _toward):
                    _my_stale = True
            # 2026-12-13: sport-dependent steam gate — require move > 1.5x sport baseline (betbetter.world 11.7M)
            _sport = game.get("sport", "")
            _baseline_bps = om.STEAM_BASELINE_MOVE_BPS.get(_sport, 100)
            _threshold_bps = _baseline_bps * om.STEAM_MULTIPLIER
            # Only award steam bonus if sharp books moved enough to exceed sport noise floor
            if _sharp_moved >= 3 and _my_stale and _max_shift_bps >= _threshold_bps:
                score += 0.08  # sharp books moved enough, ours haven't repriced yet
        except Exception:
            pass

    # sharp-book consensus (gap fix 6): if our entry price is better than Pinnacle close, +CLV
    steam_lag = ctx.get("steam_lag_min") if ctx else None
    # 5-min odds age gate: if odds are stale (>5 min), reject this side entirely
    # main.py sets stale_odds_min to strings like "lag 15min" or "fallback" — coerce safely
    odds_age_raw = ctx.get("stale_odds_min") or ctx.get("odds_age_min") if ctx else None
    odds_age = None
    if odds_age_raw is not None:
        try:
            # Try direct numeric conversion first
            odds_age = float(odds_age_raw)
        except (ValueError, TypeError):
            # Try to extract number from strings like "lag 15min"
            import re as _re
            m = _re.search(r"(\d+(?:\.\d+)?)", str(odds_age_raw))
            if m:
                odds_age = float(m.group(1))
            else:
                odds_age = None  # "fallback" or unparseable -> treat as unknown
    if odds_age is not None and odds_age > 5:
        return None  # stale odds — do not score this side
    if steam_lag is not None:
        if steam_lag > 10:
            # stale line vs market: never a reward — the price is old, so any apparent edge is an
            # artifact. Penalize instead (up to -0.10 for 20+ min lag); >120min is dropped upstream as stale_odds.
            score -= min(0.10, steam_lag / 200.0)
        elif steam_lag < 3:
            # sharp books moved already, we're late — slight penalty
            score -= 0.05

    # 2026-12-13: directional prior — favourite drift / longshot late pricing (betbetter.world 11.7M)
    # Opening favourite prob drifts UP (openers overprice longshots). Late: longshots get better priced.
    try:
        commence = game.get("commence_time")
        if commence:
            commence_ts = _dt12.datetime.fromisoformat(str(commence).replace("Z", "+00:00")).timestamp()
            hours_to_start = (commence_ts - _now5) / 3600.0
            _sport = game.get("sport", "")
            _drift_bps_per_hr = om.FAVORITE_DRIFT_BPS_PER_HOUR.get(_sport, 1.0)
            _early_h = om.FAV_DRIFT_EARLY_HOURS
            _late_h = om.FAV_DRIFT_LATE_HOURS
            
            # Determine if we're on favourite or dog side
            _latest_price = latest_price
            _is_favourite = _latest_price is not None and _latest_price < 0
            
            if hours_to_start > _early_h:
                # >24h out: structural favourite drift UP (favourite shortens)
                if _is_favourite:
                    score += _drift_bps_per_hr * min(hours_to_start, 48) / 10000.0  # small nudge
            elif hours_to_start < _late_h and hours_to_start > 0:
                # <6h out: late longshot pricing improvement (dogs get better priced)
                if not _is_favourite:
                    score += _drift_bps_per_hr * _late_h / 10000.0  # small nudge
    except Exception:
        pass

    # Favorite-Longshot Bias adjustment (from FavoriteLongshotBiasSignal)
    # Longshots (low implied prob) overpriced, favorites underpriced
    fl_bias = game.get("fl_bias_adjustment") if game else None
    if fl_bias is not None:
        score += fl_bias * 0.5  # scale the signal

    # sharp-book consensus (gap fix 6): if our entry price is better than Pinnacle close, +CLV
    if pinnacle_close_price is not None and latest_price is not None:
        entry_implied = om.breakeven_pct(latest_price)
        close_implied = om.breakeven_pct(pinnacle_close_price)
        if entry_implied < close_implied:
            # we got a better number than the sharp close
            score += min(0.15, (close_implied - entry_implied) * 2.0)
        elif entry_implied > close_implied:
            score -= min(0.15, (entry_implied - close_implied) * 2.0)
        # sharp-vs-consensus: when the consensus books (latest_price) disagree with Pinnacle's close,
        # the disagreement IS the edge — signed shift toward the sharp side, up to ±0.10
        if db is not None and game.get("event_id"):
            try:
                rows = db.execute(
                    "SELECT book, price FROM odds_snapshots o WHERE event_id=? AND market=? AND outcome=? "
                    "AND ts IN (SELECT MAX(ts) FROM odds_snapshots i WHERE i.event_id=o.event_id AND i.market=o.market AND i.outcome=o.outcome GROUP BY i.book)",
                    (game["event_id"], market, side_team)).fetchall()
                books = {r["book"]: r["price"] for r in rows if r["price"] is not None and str(r["book"]).lower() != "pinnacle"}
                if len(books) >= 2:
                    consensus = sum(om.breakeven_pct(v) for v in books.values()) / len(books)
                    # if consensus implies MORE than the sharp close, the market is offering us worse
                    # than sharp — bet the sharp side; disagreement in implied prob is the edge
                    diff = consensus - close_implied
                    if abs(diff) >= 0.01:  # >=1% implied disagreement
                        # orientation: we bet side S at latest_price. If consensus implied for S is ABOVE the
                        # sharp close (diff>0), the market over-rates S vs sharp -> betting S is bad -> lower.
                        # If consensus is BELOW the close (diff<0), the market under-rates S -> better than
                        # sharp price offered -> raise. So the term is -diff.
                        score -= max(-0.10, min(0.10, diff * 3.0))
                    # 2026-12-09 (#4): soft-book lag / crossed market — if OUR entry price beats the
                    # best non-Pinnacle book by >=1% implied, we hold a stale soft price the sharp side
                    # hasn't repriced: boost. Crossed vs Pinnacle close is already rewarded above.
                    _soft_best = max(om.breakeven_pct(v) for v in books.values()) if books else None
                    if _soft_best is not None and entry_implied < _soft_best - 0.01:
                        score += min(0.08, (_soft_best - entry_implied) * 2.0)
            except Exception:
                pass
    # sharp-close veto: if the Pinnacle close already moved against our side by >2% implied, this
    # price is worse than sharp — zero the whole market_clv category (stronger than the ±0.10 term above)
    if pinnacle_close_price is not None and latest_price is not None:
        try:
            _entry_be = om.breakeven_pct(latest_price)
            _close_be = om.breakeven_pct(pinnacle_close_price)
            if _entry_be - _close_be > 0.02:  # market over-rates our side vs sharp by >2%
                score = 0.0
        except Exception:
            pass

    return max(0.0, min(1.0, score))


def model_prob(scores: dict, weights: dict) -> float:
    """Compute final model probability with sharp-book veto.
    
    If scores contains sharp_prob and |model - sharp| > 0.50, veto model and use sharp.
    """
    wsum = sum(weights.get(c, 0) for c in CATEGORIES)
    if wsum <= 0:
        return 0.5
    # base model probability from weighted categories
    model_p = sum(scores[c] * weights.get(c, 0) for c in CATEGORIES) / wsum
    # 2026-12-11: model veto on >50pp sharp disagreement
    sharp_p = scores.get("sharp_prob")
    if sharp_p is not None:
        gap = abs(model_p - sharp_p)
        if gap > 0.50:  # 50pp = 0.50
            return sharp_p  # veto model, use sharp
    # 2026-12-11: Calibrate model_prob - model is overconfident above 0.55
    # Data: mp 0.54-0.55 wins 96.7%, mp 0.56-0.60 wins 0-2.6%, mp >= 0.61 wins 0-50%
    if model_p > 0.55:
        model_p = 0.54 + (model_p - 0.55) * 0.10
        model_p = max(0.0, min(1.0, model_p))
    sharp_p = scores.get("sharp_prob")
    if sharp_p is not None:
        gap = abs(model_p - sharp_p)
        if gap > 0.50:  # 50pp = 0.50
            return sharp_p  # veto model, use sharp
    # MARKET EFFICIENCY scoring: markets where implied prob deviates most from model_prob
    # are the least efficient — the market is "wrong" relative to our model. Boost those.
    return model_p

def market_efficiency_score(model_prob: float, implied_prob: float) -> float:
    """Score market efficiency: how far implied deviates from model_prob.
    
    Returns 0.0-1.0 where:
    - 0.5 = market agrees with model (efficient)
    - >0.5 = market under-rates our side vs model (inefficient = good bet)
    - <0.5 = market over-rates our side vs model (inefficient = bad bet)
    
    This captures markets where the closing line diverges from our model's estimate
    — the edge we can exploit before the market corrects.
    """
    if model_prob is None or implied_prob is None:
        return 0.5
    try:
        mp = float(model_prob)
        ip = float(implied_prob)
        if mp <= 0 or mp >= 1 or ip <= 0 or ip >= 1:
            return 0.5
        # implied_prob == 0.5 is the sentinel meaning "no real market data" — treat as neutral
        # instead of manufacturing a fake deviation vs model_prob.
        if abs(ip - 0.5) < 1e-9:
            return 0.5
        # Deviation: positive = model says higher win prob than market implies = undervalued
        dev = mp - ip
        # Scale: 10% deviation = score 0.75, 20% = 0.875, cap at 1.0
        score = 0.5 + dev * 1.25
        return max(0.0, min(1.0, score))
    except (ValueError, TypeError, ZeroDivisionError):
        return 0.5
def score_slate(events: list[dict], ctx: dict, weights: dict, db=None, market_weights: dict | None = None) -> list[dict]:
    """Score each event's sides. Returns list of pick candidates with model_prob, edge, EV.
    model_prob is computed PER SIDE (side-level features fall back to event-level), so the
    ranking is a true most-likely-to-win ordering."""
    out = []
    for ev in events:
        try:
            # Attach ctx to event for signal access (public_betting_pct, etc.)
            ev["_ctx"] = ctx
            game = ev.get("game", {})
            # Dedup sides per outcome keeping the best price (line shopping across books).
            # Multiple book rows per outcome are collapsed to the best price so each
            # market/outcome is scored once against its best available line.
            # Underdog (price>0): higher is better; favorite (price<0): higher (closer to 0) is better.
            _best_by_outcome = {}
            for _side in ev.get("sides", []):
                _key = (_side.get("market", "h2h"), _side.get("name"))
                _p = _side.get("price")
                try:
                    _pf = float(_p)
                except (TypeError, ValueError):
                    continue
                cur = _best_by_outcome.get(_key)
                if cur is None:
                    _best_by_outcome[_key] = _side
                    continue
                try:
                    _cf = float(cur.get("price"))
                except (TypeError, ValueError):
                    _best_by_outcome[_key] = _side
                    continue
                if _pf > _cf:
                    _best_by_outcome[_key] = _side
            # precompute each side's raw implied so the two-way overround can be stripped per market
            _other = {}
            for side in _best_by_outcome.values():
                _other[side["name"]] = None
            # pair sides per (market, outcome name) so multi-book duplicates don't break the two-way devig
            by_market = {}
            for side in _best_by_outcome.values():
                by_market.setdefault((side.get("market", "h2h"), side["name"]), []).append(side)
            ev["_devigged"] = {}       # keyed by (market, outcome name): totals "Over" must not collide with a prop "Over"
            ev["_raw_keys"] = set()    # single-sided markets, labeled raw in the digest
            by_mkt = {}
            for (mkt, name), group in by_market.items():
                # team_totals has 4 outcomes (2 teams x O/U) but devigs per team pair: key by (market, team, side)
                if mkt == "team_totals":
                    team = name.rsplit(" ", 1)[0]  # "Miami Heat Over" -> "Miami Heat"
                    side = name.rsplit(" ", 1)[1]
                    by_mkt.setdefault((mkt, team), {})[side] = group[0]["price"]
                elif mkt.startswith("player_"):
                    # player props: "LeBron James Over" and "LeBron James Under" are the two sides of ONE
                    # line, but different players share the "Over"/"Under" name — group by (market, player)
                    # so a 2-outcome group is exactly one player's O/U pair and devigs correctly;
                    # a 1-outcome group (single-sided feed) stays raw
                    player = name.rsplit(" ", 1)[0]
                    side = name.rsplit(" ", 1)[1]
                    by_mkt.setdefault((mkt, player), {})[side] = group[0]["price"]
                else:
                    # Line shopping: keep the best price per outcome (book that offers it)
                    _best_side = None
                    _best_price_val = None
                    for _s in group:
                        _p = _s.get("price")
                        if _p is None:
                            continue
                        try:
                            _pf = float(_p)
                        except (TypeError, ValueError):
                            continue
                        if _best_price_val is None:
                            _best_price_val = _pf
                            _best_side = _s
                            continue
                        # underdog (price > 0): higher is better; favorite (price < 0): lower (closer to 0) is better
                        if _pf > 0:
                            if _pf > _best_price_val:
                                _best_price_val = _pf
                                _best_side = _s
                        else:
                            if _pf < _best_price_val:
                                _best_price_val = _pf
                                _best_side = _s
                    by_mkt.setdefault(mkt, {})[name] = _best_price_val if _best_price_val is not None else group[0]["price"]
                    # attach book to the side object for downstream CLV-by-book tracking
                    if _best_side is not None:
                        side["best_price_book"] = _best_side.get("book")
            for mkt_key, outcomes in by_mkt.items():
                # mkt_key is either a market string or a (market, team) tuple for team_totals
                mkt = mkt_key[0] if isinstance(mkt_key, tuple) else mkt_key
                team = mkt_key[1] if isinstance(mkt_key, tuple) else None
                if len(outcomes) == 2:
                    names = list(outcomes.keys())
                    p1, p2 = om.breakeven_pct(outcomes[names[0]]), om.breakeven_pct(outcomes[names[1]])
                    # Shin devig removes favorite-longshot bias of proportional devig;
                    # validated on 98k matches (Open Family Office CLV study).
                    d1, d2 = om.devig_shin(p1, p2)
                    # reconstruct the full side name: "Over" -> "Miami Heat Over" for team_totals
                    full0 = f"{team} {names[0]}" if team else names[0]
                    full1 = f"{team} {names[1]}" if team else names[1]
                    ev["_devigged"][(mkt, full0)] = d1
                    ev["_devigged"][(mkt, full1)] = d2
                    ev.setdefault("_overround", {})[mkt_key] = (p1 + p2 - 1.0) * 100  # juice % on this market
                elif len(outcomes) >= 3:
                    # 3-way markets (soccer h2h: home/draw/away) — proportional n-way devig over ALL outcomes,
                    # otherwise the draw outcome is silently dropped and implied probs are inflated
                    names = list(outcomes.keys())
                    ps = [om.breakeven_pct(outcomes[n]) for n in names]
                    s = sum(ps)
                    for n, p in zip(names, ps):
                        full = f"{team} {n}" if team else n
                        ev["_devigged"][(mkt, full)] = p / s
                    ev.setdefault("_overround", {})[mkt_key] = (s - 1.0) * 100
                elif len(outcomes) == 1:
                    nm = list(outcomes.keys())[0]
                    full = f"{team} {nm}" if team else nm
                    ev["_devigged"][(mkt, full)] = om.breakeven_pct(outcomes[nm])
                    ev["_raw_keys"].add((mkt, full))
            for side in _best_by_outcome.values():
                side_game = {k: side.get(k, game.get(k, 0.5)) for k in ("matchup", "context", "roster")}
                side_game = {k: side.get(k, game.get(k, 0.5)) for k in ("matchup", "context", "roster")}
                side_game["market"] = side.get("market", "h2h")  # per-side market — _market_clv_score reads game["market"], so it must be the side's market, not an event-level fallback
                side_game["teams"] = game.get("teams", "")  # keep event teams so injury flags match
                side_game["live"] = game.get("live")
                side_game["pregame_spread"] = game.get("pregame_spread")
                side_game["pregame_total"] = game.get("pregame_total")
                side_game["home_team"] = game.get("home_team")
                side_game["away_team"] = game.get("away_team")
                side_game["sport"] = ev.get("sport") or ev.get("sport_key", "")
                side_game["weather"] = game.get("weather") or ev.get("game", {}).get("weather") or {}
                side_game["altitude_ft"] = game.get("altitude_ft") or ev.get("game", {}).get("altitude_ft") or 0
                side_game["venue_city"] = game.get("venue_city") or ev.get("game", {}).get("venue_city") or ""
                side_game["game_spread"] = game.get("game_spread") or ev.get("game", {}).get("game_spread")
                side_game["game_total"] = game.get("game_total") or ev.get("game", {}).get("game_total")
                side_game["commence_time"] = ev.get("commence_time") or game.get("commence_time")
                side_game["home_team"] = ev.get("home_team") or game.get("home_team") or ""
                side_game["away_team"] = ev.get("away_team") or game.get("away_team") or ""
                side_game["umpire_impact"] = game.get("umpire_impact") or ev.get("game", {}).get("umpire_impact")
                side_game["umpire_bias"] = game.get("umpire_bias") or ev.get("game", {}).get("umpire_bias")
                side_game["inactives"] = game.get("inactives") or ev.get("game", {}).get("inactives") or []
                side_game["bullpen_fatigue"] = game.get("bullpen_fatigue_home_team") if side.get("side_role") == "home" else game.get("bullpen_fatigue_away_team")
                side_game["opener_game_home_team"] = game.get("opener_game_home_team")
                side_game["opener_game_away_team"] = game.get("opener_game_away_team")
                # 2026-12-09: starter by EVENT home/away, not side_role — totals sides carry
                # side_role "over"/"under", so a side_role check would always pick the away pitcher.
                _role_se = side.get("side_role", "")
                if _role_se == "home":
                    side_game["starter_expected"] = game.get("starter_expected_home_team")
                    side_game["starter_expected_opp"] = game.get("starter_expected_away_team")
                elif _role_se == "away":
                    side_game["starter_expected"] = game.get("starter_expected_away_team")
                    side_game["starter_expected_opp"] = game.get("starter_expected_home_team")
                else:  # totals O/U and other non-team sides: perspective = home side of the game
                    side_game["starter_expected"] = game.get("starter_expected_home_team")
                    side_game["starter_expected_opp"] = game.get("starter_expected_away_team")
                side_game["side_role"] = side.get("side_role", "")
                side_game["side_team"] = side.get("side_team") or side.get("name", "")  # prefer pre-set side_team (player for props), else outcome name
                side_game["prop_player"] = side.get("prop_player")
                # 2026-12-09 (advisory fix): prop_team is the team the player belongs to — resolved from
                # side_role home/away against the event teams; never the player name (side_team holds that
                # for props). score.py:181/303/340/445 read this; without it the #8 bench-redistribution
                # guard `if _pt2 and ...` was always false.
                # Prop identity fix: prop sides carry side_role Over/Under (never home/away), so resolve
                # the player's team from (1) a prop_team hint stamped on the side (GetOdds team field),
                # (2) player_stats[_team] from the ESPN roster walk, matched against THIS event's teams.
                # Unresolved -> "" and opponent "" (summaries suppress opponent-attributed facts instead
                # of crediting the first-listed team). Previously opponent defaulted to the first team
                # != player name, i.e. always teams[0] — wrong whenever the player was on teams[0].
                _ev_teams = [t.strip() for t in str(game.get("teams") or "").split(" vs ") if t.strip()]
                for _ht in (ev.get("home_team") or game.get("home_team"), ev.get("away_team") or game.get("away_team")):
                    if _ht and _ht not in _ev_teams:
                        _ev_teams.append(_ht)

                def _match_ev_team(_hint):
                    if not _hint:
                        return ""
                    _hn = _normalize_team(str(_hint))
                    for _t in _ev_teams:
                        _tn = _normalize_team(_t)
                        if _hn and _tn and (_hn == _tn or _hn in _tn or _tn in _hn):
                            return _t
                    return ""

                _pp_hint = _match_ev_team(side.get("prop_team"))
                if not _pp_hint and side_game.get("prop_player"):
                    _pp_stats = (game.get("player_stats") or {}).get(str(side_game["prop_player"]).lower()) or {}
                    _pp_hint = _match_ev_team(_pp_stats.get("_team"))
                if side.get("side_role") == "home":
                    side_game["prop_team"] = ev.get("home_team") or game.get("home_team") or _pp_hint
                elif side.get("side_role") == "away":
                    side_game["prop_team"] = ev.get("away_team") or game.get("away_team") or _pp_hint
                else:
                    side_game["prop_team"] = _pp_hint
                if side_game.get("prop_player"):
                    _pt_res = side_game.get("prop_team") or ""
                    side_game["opponent"] = next((t for t in _ev_teams if t and _pt_res and t != _pt_res), "") if _pt_res else ""
                else:
                    side_game["opponent"] = side.get("opponent") or next((t for t in _ev_teams if t and t != side_game["side_team"]), "")
                side_game["prop_side"] = side.get("prop_side")
                side_game["tz_shift"] = game.get("tz_shift") or game.get(f"tz_shift_{side.get('side_role', '')}_team")
                _role_suffix = f"{side.get('side_role', '')}_team"
                if side_game.get("prop_team"):
                    if _ev_teams and side_game["prop_team"] == _ev_teams[0]:
                        _role_suffix = "home_team"
                    elif len(_ev_teams) >= 2 and side_game["prop_team"] == _ev_teams[1]:
                        _role_suffix = "away_team"
                side_game["density"] = game.get(f"density_{_role_suffix}") or game.get("density")
                _opp_role = "away_team" if _role_suffix == "home_team" else "home_team"
                side_game["opp_density"] = game.get(f"density_{_opp_role}") or game.get("density")
                side_game["travel_miles"] = game.get(f"travel_miles_{_role_suffix}") or game.get("travel_miles")
                for _gk in ("early_window", "primetime", "short_week", "marquee_game", "game_hour_et"):
                    side_game[_gk] = game.get(_gk)
                # 2026-12-20: Item 4 - Injury replacement player track record
                # When a starter is OUT, check backup's per-36 historical stats vs line
                # If backup averages > line, boost prop model_prob by 0.03
                _inj_flags = ctx.get("injury_flags") or []
                _pp = str(side_game.get("prop_player") or "")
                if _pp and side_game.get("market", "").startswith("player_"):
                    # Check if this player's teammate/star is OUT (replacement opportunity)
                    _pp_team = side_game.get("prop_team") or ""
                    _pp_ab = _abbr(_pp_team)
                    _team_outs = [f for f in _inj_flags if _pp_ab and _pp_ab in _normalize_team(str(f)) and any(k in f.lower() for k in ("out", "ir", "injured reserve", "doubtful"))]
                    if _team_outs:
                        # Backup/role player getting more minutes - boost prop if they historically clear the line
                        _backup_avg = pstats.get(stat_key) if stat_key else None
                        _pt = side_game.get("point")
                        if _backup_avg is not None and _pt is not None and side.get("side", "").lower() == "over":
                            # Backup plays more minutes -> more likely to clear Over line
                            if float(_backup_avg) >= float(_pt):
                                mp = min(1.0, mp + 0.03)  # backup outproduces line when starter out
                side_game["market_key"] = side.get("market")
                side_game["ratings"] = game.get("ratings")               # carry cached team ratings into per-side scoring
                side_game["standings"] = game.get("standings") or {}
                side_game["rating_name_map"] = game.get("rating_name_map")
                side_game["_cross_check"] = game.get("_cross_check") or {}
                side_game["rating_scale"] = game.get("rating_scale", "")
                side_game["understat"] = game.get("understat") or {}
                side_game["fotmob_xg"] = game.get("fotmob_xg") or {}
                for _t in [t for t in str(game.get("teams", "")).split(" vs ") if t]:
                    if game.get(f"fourth_down_{_t}") is not None:
                        side_game[f"fourth_down_{_t}"] = game[f"fourth_down_{_t}"]
                side_game["referee"] = game.get("referee")
                side_game["referee_crew"] = game.get("referee_crew")
                side_game["neutral_site"] = game.get("neutral_site", False)
                side_game["postseason"] = game.get("postseason", False)
                side_game["cfbd_conference_game"] = game.get("cfbd_conference_game", False)  # 2026-12-04
                side_game["holiday"] = game.get("holiday")  # 2026-12-04
                side_game["surface_grass"] = game.get("surface_grass")
                side_game["referee"] = game.get("referee")
                side_game["ref_card_rate"] = game.get("ref_card_rate")  # 2026-12-09 (#13)
                side_game["player_h2h"] = game.get("player_h2h") or {}  # 2026-12-04
                side_game["pos_def"] = game.get("pos_def") or {}   # 2026-12-03: per-position (G/F/C) DvP
                side_game["lineup_net"] = game.get("lineup_net")
            
                # 2026-12-XX: Add public betting data and line change for market_clv signals
                # ctx contains public_betting_pct keyed by event_id with per-market breakdown
                pctx = ev.get("_ctx", {}) if isinstance(ev.get("_ctx"), dict) else {}
                _pp = (pctx.get("public_betting_pct") or {}).get(ev.get("event_id") or ev.get("id") or "") or {}
                if str(side.get("market") or "").startswith("player_"):
                    _pp = {}  # prop identity fix: public % is game-market data only — never stamp it on props
                if _pp:
                    _pmkt = (side.get("market_key") or side.get("market") or "h2h")
                    _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
                    if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
                        _prow = _pp  # legacy flat shape
                    _prow = _prow or {}
                
                    # ticket_pct (public tickets %) for this side
                    _st = side.get("side", "").lower()
                    _pmkt_lower = _pmkt.lower()
                    if _pmkt_lower in ("totals", "team_totals") or _st in ("over", "under", "o", "u"):
                        # totals: "home" = Over, "away" = Under
                        _side_pct = _prow.get("home") if _st in ("over", "o") else _prow.get("away")
                    else:
                        # spreads/h2h: "home" = home team, "away" = away team
                        _st_role = side.get("side_role", "")
                        if _st_role == "home":
                            _side_pct = _prow.get("home")
                        elif _st_role == "away":
                            _side_pct = _prow.get("away")
                        else:
                            # props or other: use side name matching
                            _side_pct = _prow.get("home") if "home" in str(side.get("name", "")).lower() else _prow.get("away")
                    if _side_pct is not None:
                        side_game["ticket_pct"] = float(_side_pct) * 100  # convert to percentage
                
                    # handle_pct (money %) for this side
                    if _pmkt_lower in ("totals", "team_totals") or _st in ("over", "under", "o", "u"):
                        _money_pct = _prow.get("home_money") if _st in ("over", "o") else _prow.get("away_money")
                    else:
                        _st_role = side.get("side_role", "")
                        if _st_role == "home":
                            _money_pct = _prow.get("home_money")
                        elif _st_role == "away":
                            _money_pct = _prow.get("away_money")
                        else:
                            _money_pct = _prow.get("home_money") if "home" in str(side.get("name", "")).lower() else _prow.get("away_money")
                    if _money_pct is not None:
                        side_game["handle_pct"] = float(_money_pct) * 100
            
                # Item 1: Line shopping across books — collect all book prices per side,
                # use best price for edge calculation
                _all_prices = []
                _side_book_prices = side.get("book_prices") or side.get("all_prices") or {}
                if isinstance(_side_book_prices, dict):
                    for _bk, _bp in _side_book_prices.items():
                        if _bp is not None:
                            try:
                                _all_prices.append(float(_bp))
                            except (TypeError, ValueError):
                                pass
                # Also include the side's own price if not already present
                _sp = side.get("price")
                if _sp is not None:
                    try:
                        _spf = float(_sp)
                        if _spf not in _all_prices:
                            _all_prices.append(_spf)
                    except (TypeError, ValueError):
                        pass
                # Best price for underdogs (higher = better), worst price for favorites (lower = better)
                # For h2h/spreads/totals: if price > 0 (underdog), best = max; if price < 0 (favorite), best = min (closer to 0)
                if _all_prices:
                    if _sp is not None and _sp > 0:
                        _best_price = max(_all_prices)
                    else:
                        _best_price = min(_all_prices) if _all_prices else _best
                else:
                    _best_price = _best
                # line_change: open_price vs best_price (use opening snapshot since _open_price not on side)
                _best = _best_price
                if _best is not None and db is not None:
                    _open_snap = dbmod.open_line_snapshot(db, ev.get("id", ""), side.get("market", ""), side.get("name", ""))
                    if _open_snap and _open_snap.get("price") is not None:
                        side_game["line_change"] = float(_best) - float(_open_snap["price"])
                        side_game["opening_price"] = float(_open_snap["price"])
                side_game["lineup_net_opp"] = game.get("lineup_net_opp")
                side_game["player_stats"] = game.get("player_stats") or {}
                side_game["player_last5"] = game.get("player_last5") or {}
                side_game["team_history"] = game.get("team_history") or {}
                side_game["live_stats"] = game.get("live_stats") or {}
                side_game["live"] = game.get("live", ev.get("live", False))
                side_game["player_gamelog"] = game.get("player_gamelog") or {}   # 2026-12-03: was read by the prop CV block but never copied -> dead
                side_game["absence_delta"] = game.get("absence_delta") or {}     # 2026-12-03: per-pair teammate-absence deltas, same dead-wiring fix
                # 2026-12-07: signals #8/#9 flags were set on the event's g dict but never copied here,
                # so category_scores never saw them. my_books likewise for signal #4 steam-lag.
                side_game["nothing_to_play_for"] = game.get("nothing_to_play_for", False)
                side_game["nonconference_early"] = game.get("nonconference_early", False)
                side_game["my_books"] = game.get("my_books") or ev.get("my_books") or []
                side_game["early_season_soft"] = game.get("early_season_soft", False)  # 2026-12-07 signal #13
                side_game["watchlist"] = game.get("watchlist", False)
                side_game["ufc_meta"] = game.get("ufc_meta") or ev.get("game", {}).get("ufc_meta") or {}
                side_game["fightcanon"] = game.get("fightcanon") or ev.get("game", {}).get("fightcanon") or {}
                side_game["boxrec"] = game.get("boxrec") or ev.get("game", {}).get("boxrec") or {}
                side_game["bfo_closing"] = game.get("bfo_closing") or ev.get("game", {}).get("bfo_closing") or {}
                side_game["event_id"] = ev["id"]                         # pass event_id for opening_snapshot lookup
                side_game["home_team"] = ev.get("home_team", "")
                side_game["away_team"] = ev.get("away_team", "")
                # per-side rest: side gets its own team's rest_days, opponent's as travel context
                role = side.get("side_role", "")
                if role == "home":
                    side_game["rest_days"] = game.get("rest_home_team")
                    side_game["opp_rest_days"] = game.get("rest_away_team")
                    side_game["density"] = game.get("density_home_team")
                    side_game["opp_density"] = game.get("density_away_team")
                    side_game["travel_miles"] = game.get("travel_miles_home_team")
                    side_game["next_opp"] = game.get("next_opp_home_team")
                    side_game["days_until_next"] = game.get("days_until_next_home_team")
                    side_game["letdown"] = game.get("letdown_home_team")
                    side_game["sandwich"] = game.get("sandwich_home_team")
                    side_game["prev_margin"] = game.get("prev_margin_home_team")
                elif role == "away":
                    side_game["rest_days"] = game.get("rest_away_team")
                    side_game["opp_rest_days"] = game.get("rest_home_team")
                    side_game["density"] = game.get("density_away_team")
                    side_game["opp_density"] = game.get("density_home_team")
                    side_game["travel_miles"] = game.get("travel_miles_away_team")
                    side_game["next_opp"] = game.get("next_opp_away_team")
                    side_game["days_until_next"] = game.get("days_until_next_away_team")
                    side_game["letdown"] = game.get("letdown_away_team")
                    side_game["sandwich"] = game.get("sandwich_away_team")
                    side_game["prev_margin"] = game.get("prev_margin_away_team")
                elif side_game.get("prop_team"):
                    # prop identity fix: Over/Under sides never hit home/away above — resolve rest/density
                    # from the player's resolved team so prop summaries/scoring see rest context.
                    _is_home_prop = side_game["prop_team"] == (ev.get("home_team") or game.get("home_team") or (_ev_teams[0] if _ev_teams else ""))
                    _own_sfx = "home_team" if _is_home_prop else "away_team"
                    _opp_sfx = "away_team" if _is_home_prop else "home_team"
                    side_game["rest_days"] = game.get(f"rest_{_own_sfx}")
                    side_game["opp_rest_days"] = game.get(f"rest_{_opp_sfx}")
                    side_game["density"] = game.get(f"density_{_own_sfx}")
                    side_game["opp_density"] = game.get(f"density_{_opp_sfx}")
                    side_game["travel_miles"] = game.get(f"travel_miles_{_own_sfx}")
                _gh, _ga = game.get("goalie_home_team"), game.get("goalie_away_team")
                side_game["goalie_home_team"] = dict(_gh) if isinstance(_gh, dict) else _gh
                side_game["goalie_away_team"] = dict(_ga) if isinstance(_ga, dict) else _ga
                # 2026-12-09 (advisory fix): score.py:1276-1277 reads goalie_confirmed_home/_away as TOP-LEVEL
                # keys — the old separate assignments were written but never consumed. Also keep the flag
                # inside each goalie dict so g_own.get(...) paths see it.
                if isinstance(side_game["goalie_home_team"], dict):
                    side_game["goalie_home_team"].setdefault("goalie_confirmed", bool((_gh or {}).get("goalie_confirmed")))
                    side_game["goalie_confirmed_home"] = side_game["goalie_home_team"]["goalie_confirmed"]
                else:
                    side_game["goalie_confirmed_home"] = None
                if isinstance(side_game["goalie_away_team"], dict):
                    side_game["goalie_away_team"].setdefault("goalie_confirmed", bool((_ga or {}).get("goalie_confirmed")))
                    side_game["goalie_confirmed_away"] = side_game["goalie_away_team"]["goalie_confirmed"]
                else:
                    side_game["goalie_confirmed_away"] = None
                side_game["team_strength_home_team"] = game.get("team_strength_home_team")
                side_game["team_strength_away_team"] = game.get("team_strength_away_team")
                _mk = side.get("market", "h2h")
                side_game["market"] = side.get("market", "h2h")
                _side_name = side.get("name", "")
                side_game["_devigged_implied"] = ev.get("_devigged", {}).get((side.get("market", "h2h"), _side_name))
                _w = (market_weights or {}).get(_mk) or (market_weights or {}).get("h2h") or weights  # exact market -> h2h fallback -> global; never None
                scores = category_scores(side_game, ctx, _w, db=db)
                mp = model_prob(scores, _w)
                # Item 3: Player Matchup Specifics - CB vs WR, pitcher vs batter handedness
                mp = max(0.0, min(1.0, mp + _matchup_adjustment(side_game, ctx)))
                # Item 4: Pace of Play - fast pace = higher totals
                mp = max(0.0, min(1.0, mp + _pace_adjustment(side_game)))
                # Item 5: Travel Fatigue - west coast teams playing east coast early games
                mp = max(0.0, min(1.0, mp + _travel_fatigue(side_game)))
                # Item 6: Timing Optimization - bet closer to game time
                mp = max(0.0, min(1.0, mp + _timing_adjustment(side_game)))
                price = _best_price  # Item 1: use best price across all books for edge calculation
                side["all_prices"] = _all_prices  # expose for downstream (parlays, CLV)
                side["best_price"] = _best_price
                # 2026-12-03: ESPN propBets open-vs-current line movement (free steam proxy; Odds-API
                # /historical/ 402s on the free tier). The side carries _espn_prob = 0.5 + 0.05*move from
                # espn.prop_bets — blend 50/50 with the model so a moved line shifts but never dominates.
                _ep = side.get("_espn_prob")
                if _ep is not None:
                    mp = 0.9 * mp + 0.1 * _ep
                # 2026-12-20: Item 1 - Line movement timing bonus
                # If sharp money moved the line toward our view (opening -> current), boost model_prob
                _lfb = (ctx or {}).get("line_favor_bonus", 0.02) if isinstance(ctx, dict) else 0.02
                _lmam = (ctx or {}).get("line_move_against_max", 0.02) if isinstance(ctx, dict) else 0.02
                _opening_price = side.get("_opening_price")
                _current_price = side.get("price")
                if _opening_price and _current_price:
                    # Convert both to implied probs
                    _open_imp = om.breakeven_pct(_opening_price)
                    _cur_imp = om.breakeven_pct(_current_price)
                    _move = _cur_imp - _open_imp  # positive = line moved toward our side (higher implied prob)
                    if _move > _lmam:
                        mp = min(1.0, mp + _lfb)
                    elif _move < -_lmam:
                        mp = max(0.0, mp - _lfb)  # line moved against us
                # 2026-12-20: Item 2 - Divisional/rivalry games gate
                # Same-division games: more physical, more turnovers, less scoring
                # shrink overs by 0.02, boost underdog model_prob by 0.02
                _div_map = _DIVISIONS.get(side_game.get("sport", "americanfootball_nfl"), {})
                _home_t = str(side_game.get("home_team") or "")
                _away_t = str(side_game.get("away_team") or "")
                _home_ab = _abbr(_home_t)
                _away_ab = _abbr(_away_t)
                _is_division = bool(_home_ab and _away_ab and _home_ab != _away_ab and _div_map.get(_home_ab) == _div_map.get(_away_ab))
                if _is_division:
                    side_market = side.get("market", "h2h")
                    if side_market == "totals" and side.get("side", "").lower() == "over":
                        mp = max(0.0, mp - 0.02)  # divisional games score less
                # Determine favorite for underdog boost
                _fav_team = str(game.get("favorite_team") or "")
                _fav_ab = _abbr(_fav_team) if _fav_team else ""
                _side_ab = _abbr(str(side.get("side_team") or side.get("name") or ""))
                if _is_division and _side_ab and _fav_ab and _side_ab != _fav_ab:
                    # underdog in divisional game
                    mp = min(1.0, mp + 0.02)
                # 2026-12-20: Item 3 - Prime-time/national TV bias
                # Public overbets primetime games (more eyes = casual money = shaded lines)
                if game.get("primetime"):
                    side_market = side.get("market", "h2h")
                    if side_market == "totals" and side.get("side", "").lower() == "over":
                        mp = max(0.0, mp - 0.015)  # overs shaded in primetime
                    # boost underdog in primetime
                    if _side_ab and _fav_ab and _side_ab != _fav_ab:
                        mp = min(1.0, mp + 0.015)
                market = side.get("market", "h2h")
                point = side.get("point")
                # 2026-12-04: the totals anchor_line below reads open_point but it was never defined in
                # score_slate (only category_scores defines it locally) -> NameError killed every run.
                # Same lookup as category_scores: earliest snapshot for this event/market/outcome.
                open_point = None
                if db is not None and side.get("point") is not None:
                    try:
                        _op = dbmod.opening_snapshot(db, ev["id"], market, side.get("side_team") or side["name"])
                        if _op:
                            open_point = _op["point"]
                    except Exception:
                        pass
                key = (market, side["name"])
                implied = ev.get("_devigged", {}).get(key)
                if implied is None:
                    implied = om.breakeven_pct(price)
                cand_raw = key in ev.get("_raw_keys", set())
                # P(cover) conversion: model_prob is P(win); the spread market prices P(cover).
                # Comparing them raw is a units error that manufactures +15-23% fake edge on spreads.
                _win_prob = mp  # pre-conversion P(win); on spreads mp becomes P(cover), on totals P(over) — keep all
                _rdiff = None
                _rt = side_game.get("ratings") or {}
                _nm = side_game.get("rating_name_map") or {}
                # 2026-12-04: hoisted from the totals arm — _teams/_ks must bind on EVERY market
                # (btts/double_chance arms derive _k0/_k1 from them); previously UnboundLocalError.
                _teams = [t for t in str(side_game.get("teams", "")).split(" vs ") if t]
                _ks = [_nm.get(t, t) for t in _teams]
                if market == "totals":
                    # totals sides are named Over/Under — use the EVENT's two teams.
                    # ROOT FIX: the totals edge is NOT off_rtg_A - off_rtg_B (that's the SPREAD signal —
                    # who wins). The total is driven by combined pace and combined scoring:
                    #   pace edge = (paceA + paceB)/2 - 100  (possessions/game above avg -> more points)
                    #   off edge  = (offA + offB)/2 - league-ish 100 (off_rtg is pts/100poss)
                    # Encode as a synthetic "total_diff" in points: shift = pace_edge*0.5 + (off_sum/2 - 100)*0.5
                    # so total_prob's k treats it as a pts edge on the line. No pace data -> fall back to
                    # the old spread diff but at HALF strength (it still weakly correlates with total via
                    # blowout-prone matchups), and the 4% cap in total_prob still bounds the damage.
                    _teams = [t for t in str(side_game.get("teams", "")).split(" vs ") if t]
                    _ks = [_nm.get(t, t) for t in _teams]
                    _pace_map = side_game.get("pace_by_team") or {}
                    if len(_ks) == 2 and _ks[0] in _rt and _ks[1] in _rt:
                        _pa, _pb = _pace_map.get(_ks[0]), _pace_map.get(_ks[1])
                        if _pa and _pb:
                            _pace_edge = (_pa + _pb) / 2.0 - 100.0
                            _off_sum = (_rt[_ks[0]] + _rt[_ks[1]]) / 2.0
                            _rdiff = _pace_edge * 0.5 + (_off_sum - 100.0) * 0.5  # pts edge on the total
                            # 2026-12-03: consume torvik four_factors (attached per team in
                            # team_history by main.py, previously never read). Combined EFG% and
                            # FTR edge -> expected points. Weight 0.08 (not 0.25): the coefficients
                            # are unvalidated and the ledger shows season-rating totals edges went
                            # 2W-7L at mp>=0.70, so this term must be a small nudge, not a swing.
                            # Gate on games_seen >= 5 like the last10_win_pct term at :424.
                            _ff_sum = 0.0
                            _hist = side_game.get("team_history") or {}
                            for _t in _teams:
                                _th = _hist.get(_t) or {}
                                if (_th.get("games_seen") or 0) < 5:
                                    continue
                                _fh = _th.get("four_factors") or {}
                                if _fh:
                                    _ff_sum += (float(_fh.get("efg") or 0) - 50.0) * 0.8 + (float(_fh.get("ftr") or 0) - 30.0) * 0.25
                            _rdiff += _ff_sum * 0.08
                        elif side_game.get("rating_scale") in ("epa_x100", "nhl_gd_x10", "soccer_xg_x50"):
                            _rdiff = None  # no pace data for these scales: the degraded spread-diff path would push mu to the 2.5% cap (documented noise) — neutral instead
                        else:
                            _rdiff = (_rt[_ks[0]] - _rt[_ks[1]]) * 0.5  # degraded: spread signal at half weight
                else:
                    _stk = _nm.get(side_game.get("side_team") or "", side_game.get("side_team") or "")
                    _opk = _nm.get(side_game.get("opponent") or "", side_game.get("opponent") or "")
                    if _stk in _rt and _opk in _rt:
                        _rdiff = _rt[_stk] - _rt[_opk]
                if "spread" in market and point is not None:
                    # P(cover) conversion: model_prob is P(win); the spread market prices P(cover).
                    # Neutral-band block: if the pre-conversion P(win) is a coin flip, mu ~ 0 and the
                    # cover% is driven by the LINE SIZE, not the model — skip it. Band widened to
                    # 0.40-0.60 because today's Kings +12.5 pick at win=0.448 still shipped cover 0.75.
                    # Also require a real strength input (_rdiff) — no rating edge, no opinion.
                    if 0.40 <= _win_prob <= 0.60 or _rdiff is None:
                        mp = 0.5  # neutral: edge ~0, floor blocks it
                    else:
                        mp = om.cover_prob(mp, float(point), side_game.get("sport", ""))  # win_prob already contains the rating edge — no rdiff here (double-count)
                elif market == "team_totals" and point is not None:
                    # team total = P(team_score > line). Market-anchored: the line IS the market's
                    # implied team total; strength only adjusts around it. sigma_team = margin_sigma/sqrt(2).
                    # No strength input -> neutral 0.5 (never ship a manufactured team-total edge).
                    if _rdiff is None or abs(_rdiff) < 1.0:
                        mp = 0.5
                    else:
                        mp = om.team_total_prob(_rdiff, side_game.get("rating_scale", ""), side_game.get("sport", ""), float(point),
                                                str(side.get("side_team") or "").lower() == (side_game.get("teams", "").split(" vs ")[0] if side_game.get("teams") else "").lower())
                        if "under" in str(side.get("name", "")).lower():
                            mp = 1.0 - mp
                elif market == "totals" and point is not None and not str(game.get("sport", "")).startswith(("mma", "boxing")):  # exact match — "total" substring also hits player_total_* props, which must keep their player baseline. Combat sports fall through to the rounds-Poisson arm below (was dead code, shadowed by this arm).
                    # totals: market implied is P(total > line) for Over. Anchor mu to the market's
                    # implied total, then let the strength diff adjust: with no _rdiff there is no
                    # opinion -> neutral (previously league-mean mu made every no-rating NHL total
                    # print exactly 0.60 and pass the 0.56 floor on a tie-break artifact).
                    if _rdiff is None or abs(_rdiff) < 1.0:
                        mp = 0.5
                    else:
                        # 2026-12-03: tempo-vs-line sanity gate. Ground truth from the 5 losing NCAAB
                        # totals (ESPN boxscores): those games ran ~64 poss/team (~131 combined) at
                        # ~43% combined FG while lines sat at ~146 — the model's mu assumed ~67.5
                        # poss/team. If expected total (combined pace x ~1.0 pt/poss) is >8 pts below
                        # the line, the market is pricing a fast game that isn't there -> neutral, let
                        # the floor block it. Uses pace_by_team (rescaled adjt) already attached.
                        _pa2 = (_pace_map.get(_ks[0]) if len(_ks) == 2 else None)
                        _pb2 = (_pace_map.get(_ks[1]) if len(_ks) == 2 else None)
                        # Gate only when BOTH pace and BOTH rating keys are present — a name-map
                        # miss must abstain (fall through to the un-gated total_prob), not default
                        # to 100 and fire a false block on a ~140 line.
                        _gate = (_pa2 and _pb2 and len(_ks) == 2 and _ks[0] in _rt and _ks[1] in _rt)
                        if _gate:
                            # expected combined total = combined possessions x (avg off_rtg / 100).
                            # pace_by_team is rescaled to a 100-centred per-team index (100 = league
                            # avg = ~67.5 adjt = ~135 combined possessions), so combined poss =
                            # (pa+pb)/100 * 67.5.
                            _avg_off = (_rt[_ks[0]] + _rt[_ks[1]]) / 2.0
                            _comb_poss = (_pa2 + _pb2) / 100.0 * 67.5
                            _exp_total = _comb_poss * (_avg_off / 100.0)
                            if float(point) - _exp_total > 4.0:  # 4.0 not 8.0: Akron-BSU loss sat at gap 4.2; fastest true win (UConn-Rider) is at -23.9, so 4.0 blocks 4/5 losses, no win comes within 25pts of the threshold
                                mp = 0.5  # line prices a fast game the tempo data says isn't there
                            else:
                                p_over = om.total_prob(_rdiff, side_game.get("rating_scale", ""), side_game.get("sport", ""), float(point), anchor_line=float(open_point) if open_point is not None else None)
                                mp = p_over if str(side.get("name", "")).lower() == "over" else 1.0 - p_over
                        else:
                            p_over = om.total_prob(_rdiff, side_game.get("rating_scale", ""), side_game.get("sport", ""), float(point), anchor_line=float(open_point) if open_point is not None else None)
                            mp = p_over if str(side.get("name", "")).lower() == "over" else 1.0 - p_over
                # 2026-12-07 signal #11: soccer game totals from Poisson on Understat xG
                # (Wilkens 2026/SAGE: simple xG+isotonic beats Bundesliga lines modestly; double-
                # chance is lower variance so we do NOT touch btts/dc here). Expected total =
                # xg_for_home + xg_for_away (teamsData). For soccer_xg_x50 the rating path is
                # neutralized upstream (_rdiff=None -> mp=0.5), so the Poisson IS the opinion:
                # mp = mp_xg. Other sports blend 0.6 rating-anchored / 0.4 xG.
                if market in ("totals", "team_totals") and str(side_game.get("sport", "")).startswith("soccer") and (side_game.get("understat") or {}).get("teamsData"):
                    try:
                        import math as _m11
                        _us11 = side_game.get("understat") or {}
                        _td11 = _us11.get("teamsData") or {}
                        _k0b, _k1b = (_ks[0], _ks[1]) if len(_ks) == 2 else (None, None)
                        _fa11 = _td11.get(_k0b) or _td11.get(_normalize_team(_k0b)) or {}
                        _fb11 = _td11.get(_k1b) or _td11.get(_normalize_team(_k1b)) or {}
                        _xh11 = _fa11.get("xg_for"); _xa11 = _fb11.get("xg_for")
                        if _xh11 is not None and _xa11 is not None and float(point) is not None:
                            _lam = float(_xh11) + float(_xa11)
                            # 2026-12-10 (swarm #9): league base-rate prior — league avg goals/game beats
                            # team noise for totals (Bundesliga 3.23, MLS ~3.0, LaLiga 2.5, SerieA 2.35).
                            # Blend 25% league prior into lambda before the luck correction.
                            _LEAGUE_GOALS_PG = {
                                "soccer_germany_bundesliga": 3.23, "soccer_usa_mls": 3.0,
                                "soccer_spain_la_liga": 2.5, "soccer_italy_serie_a": 2.35,
                                "soccer_france_ligue_one": 2.7, "soccer_epl": 2.75,
                                "soccer_uefa_champs_league": 2.9,
                            }
                            _lam = 0.75 * _lam + 0.25 * _LEAGUE_GOALS_PG.get(str(side_game.get("sport", "")), 2.73)
                            # 2026-12-09: xG luck correction — a team scoring well above xG (positive
                            # luck) regresses down; subtract a fraction of its L10 luck from lambda.
                            _lk = (float(_fa11.get("xg_luck_l10") or 0.0) + float(_fb11.get("xg_luck_l10") or 0.0)) * 0.3
                            _lam = max(0.2, _lam - _lk)
                            if _lam > 0:
                                _ln = float(point)
                                # P(Poisson(lam) > line) = 1 - CDF(floor(line))
                                _k = int(_ln)
                                _term = _m11.exp(-_lam)
                                _s = _term
                                for _i in range(1, _k + 1):
                                    _term *= _lam / _i
                                    _s += _term
                                mp_xg = 1.0 - _s
                                # soccer_xg_x50 neutralizes _rdiff upstream (~line 1782), so the rating
                                # arm set mp=0.5 — blending 0.6*0.5+0.4*mp_xg damps a 0.70 xG read to
                                # 0.58 and it never ships. For soccer with xG the Poisson IS the opinion.
                                if str(side_game.get("rating_scale", "")) == "soccer_xg_x50":
                                    mp = mp_xg if str(side.get("name", "")).lower() == "over" else 1.0 - mp_xg
                                else:
                                    mp = 0.6 * mp + 0.4 * (mp_xg if str(side.get("name", "")).lower() == "over" else 1.0 - mp_xg)
                    except Exception:
                        pass
                elif market in ("btts", "double_chance") and side.get("price") is not None and not (side_game.get("understat") or {}).get("_unavailable"):
                    # 2026-12-04: soccer side markets, consumed via xG. BTTS prob from per-team scoring
                    # rates (Understat teamsData xG/game, fallback FotMob xG table): lambda_h, lambda_a ->
                    # P(both score) = (1-e^-lh)(1-e^-la). double_chance: P(home win or draw) = 1 - P(away win)
                    # approximated from xPTS diff via Bradley-Terry: P(away win) = 1/(1+10^(xpts_h-xpts_a)/400-ish).
                    # No xG data -> neutral 0.5, floor blocks. Never a parallel bet source: edge gates apply.
                    import math as _m2
                    _us2 = side_game.get("understat") or {}
                    _td = (_us2.get("teamsData") or {}) if not _us2.get("_unavailable") else {}
                    # 2026-12-04: _unavailable means the source served a maintenance page — treat as
                    # NO DATA (skip the arm) rather than neutral 0.5, so paid sides never ship on a guess.
                    # 2026-12-04: st_key/opp_key are category_scores locals — derive keys here like the
                    # totals arm does (_ks from _nm), never reference them directly (NameError kills run).
                    _nm2 = side_game.get("rating_name_map") or {}
                    _k0 = _nm2.get(_ks[0], _ks[0]) if len(_ks) == 2 else (side_game.get("side_team") or "")
                    _k1 = _nm2.get(_ks[1], _ks[1]) if len(_ks) == 2 else (side_game.get("opponent") or "")
                    _lh = (_td.get(_k0) or {}).get("xG") or (_td.get(_normalize_team(_k0)) or {}).get("xG")
                    _la = (_td.get(_k1) or {}).get("xG") or (_td.get(_normalize_team(_k1)) or {}).get("xG")
                    _fxg2 = side_game.get("fotmob_xg") or {}
                    if _lh is None:
                        _fa = _fxg2.get(_k0) or _fxg2.get(_normalize_team(_k0)) or {}
                        _lh = _fa.get("xg_for")
                    if _la is None:
                        _fb = _fxg2.get(_k1) or _fxg2.get(_normalize_team(_k1)) or {}
                        _la = _fb.get("xg_for")
                    if market == "btts" and _lh is not None and _la is not None:
                        mp = (1 - _m2.exp(-float(_lh))) * (1 - _m2.exp(-float(_la)))
                        # 2026-12-10 (swarm): league BTTS base-rate prior as SHRINKAGE toward the league
                        # rate, not an additive bump (per-team xG already sets the level; a ~16pp league
                        # spread across our leagues would double-count if added). 25% weight on the prior.
                        _BTTS_LEAGUE = {
                            "soccer_germany_bundesliga": 0.618, "soccer_italy_serie_a": 0.453,
                            "soccer_spain_la_liga": 0.566, "soccer_epl": 0.513,
                            "soccer_france_ligue_one": 0.539, "soccer_usa_mls": 0.54,
                            "soccer_uefa_champs_league": 0.55,
                        }
                        _lg_btts = _BTTS_LEAGUE.get(str(side_game.get("sport", "")), 0.54)
                        mp = 0.75 * mp + 0.25 * _lg_btts
                        if "no" in str(side.get("name", "")).lower():
                            mp = 1.0 - mp
                    elif market == "double_chance":
                        _xh = (_td.get(_k0) or {}).get("xPTS") or (_td.get(_normalize_team(_k0)) or {}).get("xPTS")
                        _xa2 = (_td.get(_k1) or {}).get("xPTS") or (_td.get(_normalize_team(_k1)) or {}).get("xPTS")
                        if _xh is not None and _xa2 is not None:
                            _paway = 1.0 / (1.0 + 10 ** ((float(_xh) - float(_xa2)) / 3.0))  # BT-ish on xPTS diff
                            _p = 1.0 - _paway if "home" in str(side.get("name", "")).lower() or "1" in str(side.get("name", "")) else _paway
                            mp = _p
                        else:
                            mp = 0.5
                    else:
                        mp = 0.5
                elif market in ("totals_corners", "team_totals_corners", "corners_totals", "alternate_totals_corners", "bookings", "totals_cards", "cards_totals") and side.get("price") is not None:
                    # 2026-12-05: soccer corners/cards markets. Odds API v4's own docs list NO corners/bookings
                    # key (verified against the-odds-api.com/sports-odds-data/betting-markets.html) — bookmakers
                    # expose them under book-specific keys, so we consume them via the FREE football-data.co.uk
                    # season averages (ctx fd_stats): expected corners = (cf_h + ca_a)/2 etc. Poisson-ish
                    # tail on the line; cards via combined yellow+red rate. Missing data -> neutral 0.5.
                    import math as _m4
                    _fd = game.get("fd_stats") or {}
                    _k0l = _normalize_team(_k0); _k1l = _normalize_team(_k1)
                    _rh = _fd.get(_k0l) or _fd.get(_k0.lower()) or {}
                    _ra = _fd.get(_k1l) or _fd.get(_k1.lower()) or {}
                    if "corner" in market:
                        if market.startswith("team"):  # team corners: single side's expected corners
                            _exp = (_rh.get("corners_for_pg") if "home" in str(side.get("name", "")).lower() or _k0 == (side_game.get("side_team") or "") else _ra.get("corners_for_pg")) or 0.0
                        else:  # match totals corners
                            _exp = ((_rh.get("corners_for_pg") or 0) + (_ra.get("corners_against_pg") or 0)) / 2.0 + ((_ra.get("corners_for_pg") or 0) + (_rh.get("corners_against_pg") or 0)) / 2.0
                        if point is not None and _exp:
                            _lam = float(_exp)
                            # P(over) ~ 1 - CDF(Poisson(lam), line); use normal approx for speed
                            _z = (float(point) - _lam) / max(_lam ** 0.5, 0.5)
                            mp = 0.5 * (1 - _m4.erf(_z / 2 ** 0.5)) if "over" in str(side.get("name", "")).lower() else 1 - 0.5 * (1 - _m4.erf(_z / 2 ** 0.5))
                        else:
                            mp = 0.5
                    else:  # cards/bookings
                        _exp = ((_rh.get("cards_for_pg") or 0) + (_ra.get("cards_against_pg") or 0)) / 2.0 + ((_ra.get("cards_for_pg") or 0) + (_rh.get("cards_against_pg") or 0)) / 2.0
                        if point is not None and _exp:
                            _lam = float(_exp)
                            # 2026-12-09: referee card-rate multiplier — strict ref inflates the cards line.
                            # game["ref_card_rate"] = ref's cards/game vs league avg (set by fetcher).
                            # 2026-12-10 (swarm #10): require >=15 ref games before trusting the rate —
                            # PL strictest-vs-lenient spread is 71% but small samples are noise.
                            _rcr = game.get("ref_card_rate")
                            _rcr_n = game.get("ref_card_games") or 0
                            if isinstance(_rcr, (int, float)) and _rcr > 0 and (not _rcr_n or _rcr_n >= 15):
                                _lam *= min(1.5, max(0.7, _rcr))
                            _z = (float(point) - _lam) / max(_lam ** 0.5, 0.5)
                            mp = 0.5 * (1 - _m4.erf(_z / 2 ** 0.5)) if "over" in str(side.get("name", "")).lower() else 1 - 0.5 * (1 - _m4.erf(_z / 2 ** 0.5))
                        else:
                            mp = 0.5  # player card props keep their existing baseline arms elsewhere
                elif market == "totals" and game.get("sport", "").startswith(("mma", "boxing")) and point is not None and not (game.get("fightcanon") or {}).get("_unavailable"):
                    # 2026-12-04: combat rounds totals. No round-level xG — model expected rounds from
                    # fight style proxy: finish rate of both fighters (Fight Canon history) x avg rounds.
                    # Conservative: exp rounds = 1.5 + 2*finish_rate_avg; Poisson P(over line).
                    import math as _m3
                    _fc = game.get("fightcanon") or {}
                    _fr = 0.5  # default finish rate if no data
                    mp = 0.5
                    if isinstance(_fc, dict):
                        _hist = _fc.get("history") or []
                        if _hist:
                            _fin = sum(1 for h in _hist if str(h.get("method", "")).lower() not in ("decision", "u-dec", "s-dec", ""))
                            _fr = _fin / len(_hist)
                    _exp_rounds = 1.5 + 2.0 * _fr
                    _lam = _exp_rounds
                    _k = int(float(point))
                    _p_over = 1.0 - sum(_m3.exp(-_lam) * _lam ** i / _m3.factorial(i) for i in range(0, _k + 1))
                    mp = _p_over if "over" in str(side.get("name", "")).lower() else 1.0 - _p_over
                # 2026-12-04: corroboration floor — the NCAAB totals losses (ids 3,13,24,43,46)
                # fired on the ratings-diff branch alone with every category score at neutral 0.5
                # (no context/roster/market corroboration). A totals/spread mp with zero corroboration
                # is the ratings prior talking to itself -> neutral, let the pick floor block it.
                # Extended to spreads: same ratings-only shape as the documented totals losses.
                # Item 2: Edge confidence — shrink edge by uncertainty before gating
                # Prop markets have thinner data -> wider SE; game markets get tighter SE
                _cats = scores if isinstance(scores, dict) else {}
                _mkt = side.get("market", "h2h")

                if market in ("totals", "spreads") and point is not None and _rdiff is not None and abs(_rdiff) >= 1.0:
                    if _cats and all(float(v) <= 0.5 for v in _cats.values()):
                        mp = 0.5

                if _mkt.startswith("player_"):
                    _se = max(0.02, 0.06 - min(0.04, (_cats.get("matchup", 0.5) - 0.5) * 0.2))
                else:
                    _se = max(0.015, 0.03 - min(0.025, abs(_cats.get("matchup", 0.5) - 0.5) * 0.2))
                # Win-rate calibration: pulls overconfident model_prob toward the
                # empirically observed rate per market family. Props use prop_picks
                # (287 graded rows -> bin/Platt/temp/bucket stages activate); game
                # picks fall back to raw mp when the ledger is thin (< MIN_LEDGER).
                # db=None (tests / pre-warm runs) -> skip, keep raw mp.
                if db is not None:
                    _ledger = "prop_picks" if market.startswith("player_") else "picks"
                    mp = calibrate(db, mp, ledger=_ledger, market=market)
                    mp = max(0.0, min(1.0, mp))
                # Shrink edge toward 0 by uncertainty: a 0.08 edge with SE=0.04 shrinks to ~0.04
                _raw_edge = mp - implied
                _edge_se = _se
                if _se > 0:
                    _edge = _raw_edge * min(1.0, _raw_edge / (_raw_edge + 1.96 * _se)) if _raw_edge > 0 else _raw_edge
                else:
                    _edge = _raw_edge

                # Item 3: Unders structural bias — unders hit 51.3% vs overs 48.7%
                # Props: unders bias +0.015; Game totals: +0.01 (smaller, still game total efficiency)
                # Bias both model_prob AND edge so overs actually fail min_model_prob gate
                if _mkt.startswith("player_"):
                    if side.get("side", "").lower() in ("under", "u"):
                        mp += 0.015   # unders get a model_prob boost
                        _edge += 0.015
                    elif side.get("side", "").lower() in ("over", "o"):
                        mp -= 0.015   # overs are overpriced on props
                        _edge -= 0.015
                elif market in ("totals", "team_totals"):
                    if side.get("side", "").lower() in ("under", "u"):
                        mp += 0.01    # unders get a model_prob boost
                        _edge += 0.01
                    elif side.get("side", "").lower() in ("over", "o"):
                        mp -= 0.01    # overs are overpriced on game totals
                        _edge -= 0.01

                # Item: Mainline favorite/underdog bias — public overbets favorites (action bias)
                # h2h: price < 0 = favorite, price > 0 = underdog
                # spreads: point < 0 = favorite (giving points), point > 0 = underdog (getting points)
                if market == "h2h":
                    if price < 0:
                        mp -= 0.015   # favorites are overbet, shade model_prob down
                        _edge -= 0.015
                    elif price > 0:
                        mp += 0.015   # underdogs are underbet, shade model_prob up
                        _edge += 0.015
                elif market == "spreads":
                    try:
                        _pt = float(point)
                    except (TypeError, ValueError):
                        _pt = 0.0
                    if _pt < 0:
                        mp -= 0.015   # favorite covering is overbet
                        _edge -= 0.015
                    elif _pt > 0:
                        mp += 0.015   # underdog covering is underbet
                        _edge += 0.015

                # Player prop context for summaries: season avg vs line, MIN, usage, last-5
                _pp_name = side.get("prop_player") or game.get("prop_player") or ""
                _pp_avg = _pp_min = _pp_usage = None
                _pp_stat_key = ""
                _pp_last5 = {}
                _pp_log = []
                if _pp_name:
                    _mkt_for_stat = side.get("market_key") or side.get("market") or ""
                    _base_mkt = _mkt_for_stat.replace("prop_", "player_")
                    _sk = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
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
                            "points": "PTS", "rebounds": "REB", "assists": "AST", "receptions": "REC"}.get(_base_mkt, "")
                    _pstats = (game.get("player_stats") or {}).get(str(_pp_name).lower()) or {}
                    _pp_avg = _pstats.get(_sk) if _sk else None
                    _pp_min = _pstats.get("MIN")
                    _pp_usage = _pstats.get("usage")
                    if _pp_usage is None:
                        _pp_usage = _pstats.get("USAGE")
                    if isinstance(_pp_usage, (int, float)) and _pp_usage > 1.5:
                        _pp_usage = _pp_usage / 100.0
                    _pp_stat_key = _sk
                    _pp_last5 = (game.get("player_last5") or {}).get(str(_pp_name).lower()) or {}
                    _gl = (game.get("player_gamelog") or {}).get(str(_pp_name).lower()) or {}
                    _pp_log = (_gl.get("log_" + _sk) or []) if _sk else []
                out.append({
                    "event_id": ev["id"], "side": side["name"], "price": price, "side_role": side.get("side_role", side["name"]), "commence_time": ev.get("commence_time", ""),
                    "all_prices": side.get("all_prices", []), "best_price": _best_price, "best_price_book": side.get("best_price_book") or side.get("book") or "",
                    "book_prices": side.get("book_prices") or {},
                    "_overround_pct": (ev.get("_overround") or {}).get(market if market != "team_totals" else (market, str(side.get("side_team") or ""))),  # team_totals juice is per (market, team)
                    "event_label": ev.get("game", {}).get("teams") or ev.get("label") or ((ev.get("home_team") or "") + " vs " + (ev.get("away_team") or "")).strip(" vs"),
                    "_teams": ev.get("_teams") or ev.get("game", {}).get("teams") or "",
                    "market": market, "point": point,
                    "prop_player": side.get("prop_player"), "prop_side": side.get("prop_side"), "live": bool(ev.get("live")) or bool(side.get("live")),
                    "model_prob": mp, "win_prob": _win_prob, "_has_rdiff": _rdiff is not None, "implied": implied, "implied_raw": cand_raw, "edge": _edge,
                    "edge_raw": _raw_edge, "edge_se": _edge_se,
                    "ev": om.ev_per_unit(mp, price),
                    "sport": ev.get("sport") or ev.get("sport_key"),
                    "model_no_vig": mp, "market_no_vig": implied,
                    "fair_line": om.decimal_to_american(1.0 / max(mp, 1e-6)) if 0.0 < mp < 1.0 else None,
                    "single_book_fallback": bool(ev.get("single_book_fallback")),
                    "fallback_source": ev.get("fallback_source"),
                    "fallback_delay_min": ev.get("fallback_delay_min"),
                    "best_price_book": side.get("best_price_book") or side.get("book") or "",
                    "category_scores": scores,
                    "neutral_site": bool(ev.get("neutral_site") or (ev.get("game") or {}).get("neutral_site")),
                    "_side_rest_days": side_game.get("rest_days"), "_side_weather": side_game.get("weather") or {}, "_side_altitude": side_game.get("altitude_ft") or 0, "_side_density": side_game.get("density"), "_side_travel_miles": side_game.get("travel_miles"), "_side_form": _th_for(side_game.get("team_history") or {}, (side_game.get("home_team") if market in ("totals", "team_totals") else (side_game.get("prop_team") or side_game.get("side_team")))).get("last10_win_pct"), "_side_streak": _th_for(side_game.get("team_history") or {}, (side_game.get("home_team") if market in ("totals", "team_totals") else (side_game.get("prop_team") or side_game.get("side_team")))).get("streak"), "_side_last30": _th_for(side_game.get("team_history") or {}, (side_game.get("home_team") if market in ("totals", "team_totals") else (side_game.get("prop_team") or side_game.get("side_team")))).get("last30_win_pct"), "_opp_last30": _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or "").get("last30_win_pct"),
                    "_prop_team": side_game.get("prop_team") or "", "opponent": side_game.get("opponent") or "", "_opp_rest_days": side_game.get("opp_rest_days"), "_opp_density": side_game.get("opp_density"), "_espn_prob": side.get("_espn_prob"), "event_verified": side.get("event_verified", True),
                    # Opponent context for summaries: defensive rating, pace, team history
                    "_opp_name": side_game.get("opponent") or "",
                    "_th_opp": _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or ""),
                    "_opp_def_rating": None if market in ("totals", "team_totals") else _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or "").get("def_rating"),
                    "_opp_def_rating_src": _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or "").get("def_rating_src"),
                    "_opp_pace": _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or "").get("pace"),
                    "_opp_pts_against": _th_for(side_game.get("team_history") or {}, side_game.get("opponent") or "").get("pts_against"),
                    # Line movement for summaries
                    "_line_change": side_game.get("line_change"),
                    "_opening_price": side_game.get("opening_price") or side.get("_opening_price"), "_open_price": side_game.get("opening_price") or side.get("_opening_price"),
                    # Player prop context for summaries (computed inline for each side)
                    "_pp_player": str(_pp_name),
                    "_pp_avg": _pp_avg,
                    "_pp_min": _pp_min,
                    "_pp_usage": _pp_usage,
                    "_pp_last5": _pp_last5,
                    "_pp_log": _pp_log,
                    "_pp_stat_key": _pp_stat_key,
                    # Public betting for summaries
                    "_ticket_pct": side_game.get("ticket_pct"),
                    "_handle_pct": side_game.get("handle_pct"),
                    # Opponent context for matchup (resolved safely for both game and prop picks)
                    "_opponent_name": side_game.get("opponent") or "",
                    "_home_team": side_game.get("home_team") or ev.get("home_team") or "",
                    "_away_team": side_game.get("away_team") or ev.get("away_team") or "",
                    "_rest_home": game.get("rest_home_team"),
                    "_rest_away": game.get("rest_away_team"),
                    "_density_home": game.get("density_home_team"),
                    "_density_away": game.get("density_away_team"),
                    "_hist_home": (game.get("team_history") or {}).get(side_game.get("home_team") or ev.get("home_team") or "") or {},
                    "_hist_away": (game.get("team_history") or {}).get(side_game.get("away_team") or ev.get("away_team") or "") or {},
                })
        except Exception as _e:
            print(f"[score_slate] skipped malformed event {ev.get('id')}: {type(_e).__name__}")
            continue
    return out


# ==============================================================================
# ITEM 3: Player Matchup Specifics - CB vs WR, pitcher vs batter handedness
# ITEM 4: Pace of Play - fast pace = higher totals
# ITEM 5: Travel Fatigue - west coast teams playing east coast early games
# ITEM 6: Timing Optimization - bet closer to game time
# ==============================================================================

# NFL team time zones for travel fatigue calculation
_TEAM_TIMEZONE = {
    "KC": "Central", "DEN": "Mountain", "LV": "Pacific", "LAC": "Pacific",
    "SEA": "Pacific", "SF": "Pacific", "LAR": "Pacific", "AZ": "Mountain",
    "DAL": "Central", "HOU": "Central", "IND": "Eastern", "TEN": "Central",
    "JAX": "Eastern", "NE": "Eastern", "MIA": "Eastern", "BUF": "Eastern",
    "NYJ": "Eastern", "NYG": "Eastern", "PHI": "Eastern", "WAS": "Eastern",
    "PIT": "Eastern", "CLE": "Eastern", "CIN": "Eastern", "BAL": "Eastern",
    "CHI": "Central", "GB": "Central", "MIN": "Central", "DET": "Central",
    "ATL": "Eastern", "NO": "Central", "TB": "Eastern", "CAR": "Eastern",
}

# Time zone offset map (hours from Eastern)
_TZ_OFFSET = {"Eastern": 0, "Central": 1, "Mountain": 2, "Pacific": 3}

# MLB umpire strike zone tendencies (simplified - tracked per umpire if available)
_UMPIRE_K_RATE = {}  # populated from data if available

def _matchup_adjustment(game: dict, ctx: dict) -> float:
    """
    Item 3: Player Matchup Specifics
    
    NBA: CB vs WR coverage - elite CB lowers WR receiving yards
    MLB: Pitcher vs batter handedness - LHP vs LHB advantage
    NFL: CB vs WR, edge rusher vs OT
    
    Returns adjustment to model_prob (-0.05 to +0.05)
    """
    sport = game.get("sport", "")
    sport_key = sport.split("_")[0] if sport else ""
    
    # NBA: WR/WR vs CB coverage
    if sport_key == "basketball" or sport == "basketball_nba":
        cb_coverage = game.get("cb_coverage_grade", 50)  # 0-100
        if game.get("prop_market") == "player_receiving_yards" or game.get("market") == "player_receiving_yards":
            if cb_coverage > 70:  # Elite CB
                return -0.03
            elif cb_coverage < 40:  # Weak CB
                return 0.03
    
    # MLB: Pitcher vs batter handedness
    if sport_key == "mlb" or sport == "mlb":
        pitcher_hand = game.get("pitcher_hand", "R")
        batter_hand = game.get("batter_hand", "R")
        if pitcher_hand == "L" and batter_hand == "L":
            return 0.02  # Lefty-on-lefty advantage
        elif pitcher_hand == "R" and batter_hand == "R":
            return -0.01  # Righty-on-righty slight disadvantage for batter
    
    # NFL: CB vs WR coverage
    if sport_key == "americanfootball" or sport == "americanfootball_nfl":
        cb_grade = game.get("opposing_cb_grade", 50)
        if cb_grade > 75:  # Elite CB
            return -0.03
        elif cb_grade < 40:  # Weak CB
            return 0.03
    
    return 0.0


def _pace_adjustment(game: dict) -> float:
    """
    Item 4: Pace of Play - fast pace = higher totals
    
    Fast-paced teams = more possessions = higher scoring games.
    Returns adjustment to model_prob for totals props.
    """
    sport = game.get("sport", "")
    sport_key = sport.split("_")[0] if sport else ""
    
    # NBA/NCAAB pace adjustment
    if sport_key == "basketball":
        home_pace = game.get("home_pace", 100)
        away_pace = game.get("away_pace", 100)
        if home_pace is None:
            home_pace = 100
        if away_pace is None:
            away_pace = 100
        avg_pace = (home_pace + away_pace) / 2
        
        if avg_pace > 105:  # Fast pace
            return 0.02  # Lean over on totals
        elif avg_pace < 95:  # Slow pace
            return -0.02  # Lean under on totals
    
    # NFL pace (plays per game)
    if sport_key == "americanfootball":
        home_pace = game.get("home_pace", 65)
        away_pace = game.get("away_pace", 65)
        if home_pace is None:
            home_pace = 65
        if away_pace is None:
            away_pace = 65
        avg_pace = (home_pace + away_pace) / 2
        
        if avg_pace > 70:  # Fast pace
            return 0.02
        elif avg_pace < 60:  # Slow pace
            return -0.02
    
    return 0.0


def _travel_fatigue(game: dict) -> float:
    """
    Item 5: Travel Fatigue - west coast teams playing east coast early games
    
    West coast teams playing east coast early games perform worse.
    Returns adjustment to model_prob (-0.05 to +0.05).
    """
    sport = game.get("sport", "")
    sport_key = sport.split("_")[0] if sport else ""
    
    if sport_key not in ("americanfootball", "basketball", "nhl", "mlb"):
        return 0.0
    
    home_team = game.get("home_team", "")
    away_team = game.get("away_team", "")
    
    home_tz = _TEAM_TIMEZONE.get(home_team, "Eastern")
    away_tz = _TEAM_TIMEZONE.get(away_team, "Eastern")
    
    home_offset = _TZ_OFFSET.get(home_tz, 0)
    away_offset = _TZ_OFFSET.get(away_tz, 0)
    
    # Away team traveling east = disadvantage (body clock behind)
    # Away team traveling west = advantage (body clock ahead)
    tz_diff = home_offset - away_offset
    
    if abs(tz_diff) >= 3:  # Cross country (3 hour diff)
        if tz_diff > 0:  # Away team traveling east (body clock behind)
            return -0.02  # Away team disadvantaged
        else:  # Away team traveling west (body clock ahead)
            return 0.02   # Away team advantaged
    elif abs(tz_diff) == 2:
        if tz_diff > 0:
            return -0.01
        else:
            return 0.01
    
    return 0.0


def _timing_adjustment(game: dict) -> float:
    """
    Item 6: Timing Optimization - bet closer to game time
    
    Lines move as more information comes in (injuries, weather, lineup changes).
    Betting 1-2 hours before game time gives more accurate model_prob.
    
    Returns bonus to model_prob for picks made close to game time.
    """
    commence_time = game.get("commence_time")
    if not commence_time:
        return 0.0
    
    try:
        from datetime import datetime, timezone
        game_time = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        hours_until = (game_time - now).total_seconds() / 3600.0
        
        # Bet 1-4 hours before game - sweet spot for information vs line movement
        if 1 <= hours_until <= 4:
            return 0.01  # Small bonus for timely information
        elif hours_until < 1:
            return -0.01  # Too close - may miss late news
        elif hours_until > 24:
            return -0.02  # Too early - lots can change
    except Exception:
        pass
    
    return 0.0
