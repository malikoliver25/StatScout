"""
Trend feature computation (ATS trends, situational splits, historical patterns).
Pure functions with clear input/output contracts.
"""
from typing import Dict, Any, List, Optional


def trend_gate_ok(checks: List[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def compute_trend_features(game: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute trend category features.
    
    Args:
        game: Game dict with sport, home_team, away_team, etc.
        ctx: Context dict with historical trends
    
    Returns:
        Dict of feature names to values
    """
    features = {}
    
    # ATS trends
    home_ats = ctx.get("home_ats_trend", {})
    away_ats = ctx.get("away_ats_trend", {})
    
    features["home_ats_win_pct"] = home_ats.get("win_pct", 0.5)
    features["away_ats_win_pct"] = away_ats.get("win_pct", 0.5)
    features["ats_diff"] = features["home_ats_win_pct"] - features["away_ats_win_pct"]
    
    # Overs/Unders trends
    home_ou = ctx.get("home_ou_trend", {})
    away_ou = ctx.get("away_ou_trend", {})
    
    features["home_over_pct"] = home_ou.get("over_pct", 0.5)
    features["away_over_pct"] = away_ou.get("over_pct", 0.5)
    features["over_diff"] = features["home_over_pct"] - features["away_over_pct"]
    
    # Situational trends
    features.update(_get_situational_trends(game, ctx))
    
    # H2H trends
    h2h = ctx.get("h2h_trend", {})
    features["h2h_home_win_pct"] = h2h.get("home_win_pct", 0.5)
    features["h2h_over_pct"] = h2h.get("over_pct", 0.5)
    
    # Trend gate
    checks = _compute_trend_checks(game, ctx)
    features["trend_gate_pass"] = 1.0 if trend_gate_ok(checks) else 0.0
    features["trend_checks_passed"] = sum(checks)
    
    return features


def _compute_trend_checks(game: Dict, ctx: Dict) -> List[bool]:
    """Compute the 8 trend gate checks."""
    checks = []
    
    # 1. Sample size (at least 20 games)
    home_games = ctx.get("home_games", 0)
    away_games = ctx.get("away_games", 0)
    checks.append(home_games >= 20 and away_games >= 20)
    
    # 2. Repeatability (consistent direction over last 3 seasons)
    checks.append(ctx.get("repeatable", False))
    
    # 3. Winning trend
    home_trend = ctx.get("home_ats_trend", {}).get("direction", "neutral")
    away_trend = ctx.get("away_ats_trend", {}).get("direction", "neutral")
    checks.append(home_trend == "winning" or away_trend == "losing")
    
    # 4. Home/away split consistency
    checks.append(ctx.get("home_away_consistent", False))
    
    # 5. Market efficiency (edge persists)
    checks.append(ctx.get("edge_persists", False))
    
    # 6. Sample quality (no outlier games)
    checks.append(not ctx.get("has_outliers", True))
    
    # 7. Trend strength
    home_diff = ctx.get("home_ats_trend", {}).get("diff", 0)
    away_diff = ctx.get("away_ats_trend", {}).get("diff", 0)
    checks.append(abs(home_diff) > 0.1 or abs(away_diff) > 0.1)
    
    # 8. No data leakage
    checks.append(ctx.get("no_leakage", True))
    
    return checks


def _get_situational_trends(game: Dict, ctx: Dict) -> Dict[str, float]:
    """Get situational trend features."""
    features = {}
    
    sport = game.get("sport", "")
    home_abbr = game.get("home_abbr", "")
    away_abbr = game.get("away_abbr", "")
    
    # Rest days splits
    rest_splits = ctx.get("rest_splits", {})
    home_rest = game.get("home_rest_days", 7)
    away_rest = game.get("away_rest_days", 7)
    
    if home_rest in rest_splits:
        features["home_rest_win_pct"] = rest_splits[home_rest].get("win_pct", 0.5)
    if away_rest in rest_splits:
        features["away_rest_win_pct"] = rest_splits[away_rest].get("win_pct", 0.5)
    
    # After win/loss
    form_splits = ctx.get("form_splits", {})
    home_last = "W" if game.get("home_last_result") == "W" else "L"
    away_last = "W" if game.get("away_last_result") == "W" else "L"
    
    if f"after_{home_last.lower()}" in form_splits:
        features["home_after_win_pct"] = form_splits[f"after_{home_last.lower()}"].get("win_pct", 0.5)
    if f"after_{away_last.lower()}" in form_splits:
        features["away_after_win_pct"] = form_splits[f"after_{away_last.lower()}"].get("win_pct", 0.5)
    
    # Favorite/underdog splits
    fav_splits = ctx.get("fav_splits", {})
    if "favorite" in fav_splits:
        features["fav_win_pct"] = fav_splits["favorite"].get("win_pct", 0.5)
    if "underdog" in fav_splits:
        features["dog_win_pct"] = fav_splits["underdog"].get("win_pct", 0.5)
    
    # Revenge/lookahead/letdown
    features["revenge_game"] = 1.0 if game.get("revenge_game", False) else 0.0
    features["lookahead_game"] = 1.0 if game.get("lookahead_game", False) else 0.0
    features["letdown_game"] = 1.0 if game.get("letdown_game", False) else 0.0
    
    return features


def trend_gate_ok(checks: List[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])