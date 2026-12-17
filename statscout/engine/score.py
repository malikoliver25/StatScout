"""
Compatibility layer for old score.py API.
Delegates to SignalAttributionAgent's unified scoring logic.
"""
from typing import Dict, List, Optional, Any
from .. import db as dbmod
from ..engine import odds_math as om
from ..engine.adaptive_weights import _detect_regime, get_active_features


# Categories from original score.py
CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]


def category_scores(game: Dict, ctx: Dict, weights: Dict, db=None) -> Dict:
    """
    Compute category scores for a game using the unified signal-based approach.
    This replaces the old engine/score.py logic with SignalAttributionAgent's logic.
    """
    # Initialize scores
    scores = {c: 0.5 for c in CATEGORIES}  # neutral default
    
    # Regime detection
    _regime_game = {**game, "commence_time": game.get("commence_time") or game.get("_ev_commence_time")}
    regime = _detect_regime(_regime_game)
    active_features = get_active_features(regime)
    
    # Signal accumulators per category
    signal_sums = {c: 0.0 for c in CATEGORIES}
    
    # Run all signals
    try:
        from ..signals.registry import SIGNAL_REGISTRY
        signal_results = SIGNAL_REGISTRY.compute_all(game, ctx, db)
        for signal_name, result in signal_results.items():
            signal_obj = SIGNAL_REGISTRY.get(signal_name)
            if signal_obj and result:
                cat = getattr(signal_obj, "category", "matchup")
                val = getattr(result, "value", 0)
                if cat in signal_sums:
                    signal_sums[cat] += val * getattr(signal_obj, "weight", 1.0)
    except Exception as e:
        pass  # signals are optional
    
    # Apply regime-aware adjustments (from original score.py)
    if active_features.get("preseason_ratings") and not game.get("ratings"):
        scores["matchup"] *= 0.7
    if active_features.get("market_moves"):
        scores["context"] *= 1.2
        scores["market_clv"] *= 1.25
    if active_features.get("team_form") and game.get("team_history"):
        scores["matchup"] *= 1.1
    if active_features.get("playoff_experience"):
        scores["matchup"] *= 1.15
        scores["context"] *= 1.1
        scores["market_clv"] *= 0.8
    if active_features.get("injury_reports"):
        scores["roster_news"] *= 1.3
    if active_features.get("load_management"):
        scores["roster_news"] *= 1.2
    if active_features.get("clutch_performance"):
        scores["context"] *= 1.15
        scores["matchup"] *= 1.1
    if active_features.get("depth_chart_changes"):
        scores["roster_news"] *= 1.2
    if active_features.get("rest_management"):
        scores["context"] *= 1.15
    
    # Apply signal sums to base scores
    for cat in CATEGORIES:
        scores[cat] += signal_sums.get(cat, 0.0)
        scores[cat] = max(0.1, min(0.9, scores[cat]))
    
    # Add final_score for compatibility
    weights_dict = {
        "matchup": 0.25,
        "context": 0.25,
        "roster_news": 0.20,
        "market_clv": 0.30,
    }
    final_score = sum(scores[cat] * weights_dict[cat] for cat in weights_dict)
    scores["final_score"] = max(0.05, min(0.95, final_score))
    
    return scores


def trend_gate_ok(checks: List[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def load_team_ratings(csv_path="data/raptor.csv"):
    """Team ratings from the cached 538 player-level RAPTOR CSV."""
    import csv, os
    from collections import defaultdict
    if not os.path.exists(csv_path):
        return {}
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


# Division maps - same as original score.py
_DIVISIONS = {
    "basketball_nba": {"BOS":"Atlantic","BKN":"Atlantic","NYK":"Atlantic","PHI":"Atlantic","TOR":"Atlantic","CHI":"Central","CLE":"Central","DET":"Central","IND":"Central","MIL":"Central","ATL":"Southeast","CHA":"Southeast","MIA":"Southeast","ORL":"Southeast","WAS":"Southeast","DEN":"Northwest","MIN":"Northwest","OKC":"Northwest","POR":"Northwest","UTA":"Northwest","GSW":"Pacific","LAC":"Pacific","LAL":"Pacific","PHX":"Pacific","SAC":"Pacific","DAL":"Southwest","HOU":"Southwest","MEM":"Southwest","NOP":"Southwest","SAS":"Southwest"},
    "americanfootball_nfl": {"BUF":"AFC East","MIA":"AFC East","NE":"AFC East","NYJ":"AFC East","BAL":"AFC North","CIN":"AFC North","CLE":"AFC North","PIT":"AFC North","HOU":"AFC South","IND":"AFC South","JAX":"AFC South","TEN":"AFC South","DEN":"AFC West","KC":"AFC West","LV":"AFC West","LAC":"AFC West","DAL":"NFC East","NYG":"NFC East","PHI":"NFC East","WAS":"NFC East","CHI":"NFC North","DET":"NFC North","GB":"NFC North","MIN":"NFC North","ATL":"NFC South","CAR":"NFC South","NO":"NFC South","TB":"NFC South","ARI":"NFC West","LAR":"NFC West","SF":"NFC West","SEA":"NFC West"},
    "icehockey_nhl": {"BOS":"Atlantic","BUF":"Atlantic","DET":"Atlantic","FLA":"Atlantic","MTL":"Atlantic","OTT":"Atlantic","TBL":"Atlantic","TOR":"Atlantic","CAR":"Metropolitan","CBJ":"Metropolitan","NJD":"Metropolitan","NYI":"Metropolitan","NYR":"Metropolitan","PHI":"Metropolitan","PIT":"Metropolitan","WSH":"Metropolitan","CHI":"Central","COL":"Central","DAL":"Central","MIN":"Central","NSH":"Central","STL":"Central","UTA":"Central","WPG":"Central","ANA":"Pacific","CGY":"Pacific","EDM":"Pacific","LAK":"Pacific","SJS":"Pacific","SEA":"Pacific","VAN":"Pacific","VGK":"Pacific"},
    "baseball_mlb": {"BAL":"AL East","BOS":"AL East","NYY":"AL East","TB":"AL East","TOR":"AL East","CWS":"AL Central","CLE":"AL Central","DET":"AL Central","KC":"AL Central","MIN":"AL Central","HOU":"AL West","LAA":"AL West","OAK":"AL West","SEA":"AL West","TEX":"AL West","ATL":"NL East","MIA":"NL East","NYM":"NL East","PHI":"NL East","WSN":"NL East","CHC":"NL Central","CIN":"NL Central","MIL":"NL Central","PIT":"NL Central","STL":"NL Central","ARI":"NL West","COL":"NL West","LAD":"NL West","SD":"NL West","SF":"NL West"},
}

def _abbr(name):
    """Best-effort team abbreviation from a display name."""
    import re as _re
    m = _re.search(r"\(([A-Z]{2,4})\)", str(name))
    if m: return m.group(1)
    return str(name).split()[-1].upper() if name else ""


REST_PENALTY = {
    0: 0.075,   # back-to-back
    1: 0.04,    # 1 day rest
    2: 0.015,   # 2 days rest
}


def _validate_no_lookahead(game: dict, ctx: dict, prediction_ts: float = None) -> None:
    """Validate no look-ahead bias: all feature timestamps must be <= prediction time."""
    import time
    if prediction_ts is None:
        prediction_ts = time.time()
    
    def check_ts(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("ts", "timestamp", "created_at", "updated_at", "result_graded_ts", "last_update"):
                    if isinstance(v, (int, float)) and v > prediction_ts + 1:
                        raise ValueError(f"Lookahead bias at {path}.{k}: {v} > {prediction_ts}")
                elif isinstance(v, (dict, list)):
                    check_ts(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                check_ts(item, f"{path}[{i}]")
    
    check_ts(game, "game")
    check_ts(ctx, "ctx")