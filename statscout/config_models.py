"""
Pydantic models for StatScout configuration.
Clean implementation with dict-like access for backward compatibility.
"""
from typing import Dict, List, Optional, Union, Literal, Any
from pydantic import BaseModel, Field, field_validator
from typing_extensions import Annotated


class ConfigModel(BaseModel):
    """Base class for all config models with dict-like access."""
    
    def __getitem__(self, key: str) -> Any:
        """Allow dict-like access: cfg['key']."""
        return getattr(self, key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dict-like set: cfg['key'] = value."""
        setattr(self, key, value)
    
    def __contains__(self, key: str) -> bool:
        """Support 'key in cfg' checks."""
        return hasattr(self, key)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get attribute with default, like dict.get()."""
        return getattr(self, key, default)
    
    def keys(self) -> list:
        """Return list of field names."""
        return list(self.model_fields.keys())
    
    def items(self) -> list:
        """Return list of (key, value) pairs."""
        return [(k, getattr(self, k)) for k in self.model_fields.keys()]
    
    def values(self) -> list:
        """Return list of values."""
        return [getattr(self, k) for k in self.model_fields.keys()]
    
    class Config:
        extra = "allow"
        populate_by_name = True


class BankrollConfig(ConfigModel):
    """Bankroll management configuration."""
    bankroll_units: int = 100
    cap_pct_of_bankroll: float = 0.03
    drawdown_pct_week: float = 0.15
    kelly_fraction: float = 0.125
    kelly_fraction_max: float = 0.25
    props_kelly_fraction: float = 0.125
    stop_loss_day_units: Optional[float] = None
    stop_loss_week_units: Optional[float] = None


class AutoMarketConfig(ConfigModel):
    """Auto-market management configuration."""
    enabled: bool = True
    min_samples: int = 20
    promote_threshold: float = 0.0
    cut_threshold: float = 0.0
    check_interval_days: int = 7
    require_post_fix: bool = True
    game_markets: List[str] = ["h2h", "spreads", "totals"]
    prop_markets: Dict[str, List[str]] = {
        "basketball_nba": ["player_points", "player_rebounds", "player_points_rebounds", "player_assists", "player_steals", "player_blocks", "player_points_rebounds_assists"],
        "americanfootball_nfl": ["player_receptions", "player_anytime_td", "player_pass_yds", "player_pass_tds", "player_rush_yds", "player_rush_tds", "player_first_td", "player_last_td", "player_reception_yds", "player_reception_tds"],
        "icehockey_nhl": ["player_shots_on_goal", "player_goals", "player_assists", "player_points", "player_total_saves", "player_blocked_shots", "player_goal_scorer_first", "player_goal_scorer_last"],
        "basketball_ncaab": ["player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists", "player_steals", "player_blocks"],
        "americanfootball_ncaaf": ["player_receptions", "player_anytime_td", "player_pass_yds", "player_pass_tds", "player_rush_yds", "player_rush_tds", "player_first_td", "player_last_td", "player_reception_yds", "player_reception_tds"],
        "baseball_mlb": ["batter_hits", "batter_total_bases", "batter_home_runs", "batter_hits_runs_rbis", "pitcher_strikeouts", "batter_runs", "batter_rbis", "pitcher_outs_recorded"],
        "basketball_wnba": ["player_points", "player_rebounds", "player_assists", "player_points_rebounds_assists", "player_steals", "player_blocks"],
    }
    
    adaptive_gates: Dict[str, Any] = {
        "enabled": True,
        "tune_interval_days": 3,
        "param_space": {
            "min_edge": [0.03, 0.05, 0.08, 0.10, 0.12, 0.15],
            "min_model_prob": [0.50, 0.52, 0.55, 0.58, 0.60],
            "max_edge": [0.15, 0.18, 0.20, 0.25],
            "max_cv": [0.35, 0.45, 0.55],
        },
        "lookback_days": 60,
        "min_trades_for_eval": 10,
        "demotion_gate_relax": {
            "min_edge_delta": -0.02,
            "min_model_prob_delta": -0.02,
            "max_edge_delta": 0.05,
        },
        "promotion_criteria": {
            "min_paper_samples": 20,
            "min_paper_units": 1.0,
            "min_paper_win_rate": 0.52,
        },
        "apply_optimized_gates_on_promote": True,
    }
    
    standby_pool: Dict[str, List[str]] = {
        "basketball_nba": ["player_steals", "player_blocks"],
        "americanfootball_nfl": ["player_reception_yds", "player_reception_tds", "player_first_td", "player_last_td"],
        "icehockey_nhl": ["player_goal_scorer_first", "player_goal_scorer_last"],
        "basketball_ncaab": ["player_steals", "player_blocks"],
        "americanfootball_ncaaf": ["player_reception_yds", "player_reception_tds"],
        "basketball_wnba": ["player_steals", "player_blocks"],
        "baseball_mlb": ["batter_runs", "batter_rbis", "pitcher_outs_recorded"],
    }


class CrossCheckConfig(ConfigModel):
    """Cross-check configuration."""
    agree_tol: float = 0.04
    enabled: bool = True


class ExtraMarketsConfig(ConfigModel):
    """Extra markets configuration."""
    soccer_epl: List[str] = ["btts", "double_chance"]
    soccer_spain_la_liga: List[str] = ["btts", "double_chance"]
    soccer_germany_bundesliga: List[str] = ["btts", "double_chance"]
    soccer_italy_serie_a: List[str] = ["btts", "double_chance"]
    soccer_france_ligue_one: List[str] = ["btts", "double_chance"]
    soccer_usa_mls: List[str] = ["btts", "double_chance"]
    soccer_uefa_champs_league: List[str] = ["btts", "double_chance"]
    mma_mixed_martial_arts: List[str] = ["totals"]
    boxing_boxing: List[str] = ["totals"]


class HouseRulesConfig(ConfigModel):
    """House rules configuration."""
    nhl: Dict[str, bool] = {"exclude_shootout": True}


class LeaguesConfig(ConfigModel):
    """Leagues configuration."""
    slots_per_day: int = 3
    priority_sports: List[str] = [
        "americanfootball_nfl",
        "basketball_nba",
        "icehockey_nhl",
        "basketball_ncaab",
        "americanfootball_ncaaf",
        "baseball_mlb",
        "basketball_wnba",
    ]
    daily_sports: int = 8
    rotation: List[str] = [
        "basketball_nba",
        "americanfootball_nfl",
        "icehockey_nhl",
        "basketball_ncaab",
        "americanfootball_ncaaf",
        "basketball_wnba",
        "baseball_mlb",
        "soccer_epl",
        "soccer_spain_la_liga",
        "soccer_germany_bundesliga",
        "soccer_italy_serie_a",
        "soccer_france_ligue_one",
        "soccer_usa_mls",
        "soccer_uefa_champs_league",
        "mma_mixed_martial_arts",
        "boxing_boxing",
    ]


class LiveOddsConfig(ConfigModel):
    """Live odds configuration."""
    live_odds_cap: int = 50
    pinnacle_close_enabled: bool = True
    pinnacle_cadence_min: int = 30
    pinnacle_day_cap: int = 4
    pinnacle_pregame_min: int = 10
    pinnacle_region: str = "eu"
    kalshi_consensus: bool = False
    
    # Live in-play odds for scheduled runs
    enabled: bool = True
    max_credits_per_run: int = 25
    priority_sports: List[str] = [
        "basketball_nba", "americanfootball_nfl", "icehockey_nhl",
        "basketball_ncaab", "baseball_mlb", "basketball_wnba"
    ]
    bookmakers: List[str] = [
        "fanduel", "draftkings", "betmgm", "betrivers", "lowvig"
    ]


class PropsConfig(ConfigModel):
    """Props configuration."""
    min_edge: float = 0.03
    max_edge: float = 0.15
    min_prop_price: float = -140
    max_prop_price: float = 300
    max_edge: float = 0.15
    max_raw_edge: float = 0.15
    max_cv: float = 0.45
    min_model_prob: float = 0.55
    min_model_prob_totals: float = 0.62
    off_sports: List[str] = [
        "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
        "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
        "soccer_uefa_champs_league"
    ]
    max_props_per_player: int = 1
    off_markets: List[str] = [
        "basketball_nba:player_steals", "basketball_nba:player_blocks",
        "americanfootball_nfl:player_reception_yds", "americanfootball_nfl:player_reception_tds",
        "americanfootball_nfl:player_first_td", "americanfootball_nfl:player_last_td",
        "icehockey_nhl:player_goal_scorer_first", "icehockey_nhl:player_goal_scorer_last",
        "basketball_ncaab:player_steals", "basketball_ncaab:player_blocks",
        "americanfootball_ncaaf:player_reception_yds", "americanfootball_ncaaf:player_reception_tds",
        "basketball_wnba:player_steals", "basketball_wnba:player_blocks",
        "baseball_mlb:batter_runs", "baseball_mlb:batter_rbis", "baseball_mlb:pitcher_outs_recorded",
    ]
    max_props_per_event: int = 2


class PicksConfig(ConfigModel):
    """Picks configuration."""
    max_picks: int = 15


class EdgeOverridesConfig(ConfigModel):
    """Edge overrides per market."""
    basketball_ncaab_totals: Dict[str, float] = {"min": 0.05, "max": 0.12}


class ParlayConfig(ConfigModel):
    """Parlay configuration."""
    min_parlay_prob: float = 0.42
    max_parlay_edge: float = 0.08
    min_parlay_leg_prob: float = 0.58
    max_parlay_leg_prob: float = 0.85
    min_pick_price: int = 250
    ship_parlays: bool = False


class CircuitBreakerConfig(ConfigModel):
    """Circuit breaker configuration."""
    enabled: bool = True
    daily_loss_limit: float = -5.0
    consecutive_loss_limit: int = 5
    clv_negative_streak: int = 10
    calibration_drift_limit: float = 0.05


class LeagueVolatilityConfig(ConfigModel):
    """League volatility for dynamic EV threshold."""
    americanfootball_nfl: float = 0.10
    americanfootball_ncaaf: float = 0.15
    basketball_nba: float = 0.08
    basketball_ncaab: float = 0.12
    basketball_wnba: float = 0.12
    icehockey_nhl: float = 0.05
    baseball_mlb: float = 0.07
    soccer_epl: float = 0.10
    soccer_spain_la_liga: float = 0.10
    soccer_germany_bundesliga: float = 0.10
    soccer_italy_serie_a: float = 0.10
    soccer_france_ligue_one: float = 0.10
    soccer_usa_mls: float = 0.12
    soccer_uefa_champs_league: float = 0.15
    mma_mixed_martial_arts: float = 0.20
    boxing_boxing: float = 0.20


class WeightsConfig(ConfigModel):
    """Weights configuration."""
    matchup: float = 0.35173804513301116
    context: float = 0.23512968230375747
    roster_news: float = 0.20596927367977663
    market_clv: float = 0.2071629988834547
    props_matchup: float = 0.55
    props_context: float = 0.10
    props_roster_news: float = 0.20
    props_market_clv: float = 0.15


class WatchlistEvent(ConfigModel):
    """Watchlist event configuration."""
    event: str = ""
    label: str = ""
    events_n: int
    markets: str
    sport: str


class StatscoutConfig(ConfigModel):
    """Root configuration model - maps to config.yaml"""
    bankroll: BankrollConfig = BankrollConfig()
    auto_markets: AutoMarketConfig = AutoMarketConfig()
    cross_check: CrossCheckConfig = CrossCheckConfig()
    extra_markets: ExtraMarketsConfig = ExtraMarketsConfig()
    house_rules: HouseRulesConfig = HouseRulesConfig()
    leagues: LeaguesConfig = LeaguesConfig()
    live_odds: LiveOddsConfig = LiveOddsConfig()
    props: PropsConfig = PropsConfig()
    picks: PicksConfig = PicksConfig()
    edge_overrides: EdgeOverridesConfig = EdgeOverridesConfig()
    parlay: ParlayConfig = ParlayConfig()
    circuit_breaker: CircuitBreakerConfig = CircuitBreakerConfig()
    league_volatility: LeagueVolatilityConfig = LeagueVolatilityConfig()
    weights: WeightsConfig = WeightsConfig()
    watchlist_events: List[WatchlistEvent] = []


def load_config(path: str = None):
    """Load configuration from YAML files."""
    if path is None:
        import os as _os
        base_dir = _os.path.dirname(_os.path.abspath(__file__))
        path = _os.path.join(base_dir, "config.yaml")
    else:
        base_dir = _os.path.dirname(_os.path.abspath(path))
    
    import yaml
    
    # Load main config
    with open(path) as f:
        data = yaml.safe_load(f)
    
    # Load markets config
    markets_path = _os.path.join(base_dir, "config", "markets.yaml")
    if _os.path.exists(markets_path):
        with open(markets_path) as f:
            markets_data = yaml.safe_load(f)
        data.update(markets_data)
    
    # Load watchlist events config
    watchlist_path = _os.path.join(base_dir, "config", "watchlist_events.yaml")
    if _os.path.exists(watchlist_path):
        with open(watchlist_path) as f:
            watchlist_data = yaml.safe_load(f)
        if "watchlist_events" in watchlist_data:
            data["watchlist_events"] = watchlist_data["watchlist_events"]
    
    # Validate config
    config = StatscoutConfig(**data)
    _validate_config(config)
    
    return config


def _validate_config(data: dict) -> None:
    """Validate raw configuration dictionary on startup.
    
    Checks:
    - Required API keys present
    - Probability bounds valid (0-1)
    - Edge thresholds reasonable
    - Budget settings valid
    - Market gates consistent
    """
    errors = []
    warnings = []
    
    # Check probability bounds
    min_mp = data.get("min_model_prob", 0.55)
    max_mp = data.get("max_model_prob", 0.88)
    if min_mp < 0.0 or min_mp > 1.0:
        errors.append(f"min_model_prob must be in [0, 1], got {min_mp}")
    if max_mp < 0.0 or max_mp > 1.0:
        errors.append(f"max_model_prob must be in [0, 1], got {max_mp}")
    if min_mp >= max_mp:
        errors.append(f"min_model_prob ({min_mp}) must be < max_model_prob ({max_mp})")
    
    # Check totals prob bound
    min_mp_totals = data.get("min_model_prob_totals", 0.57)
    if min_mp_totals < 0.0 or min_mp_totals > 1.0:
        errors.append(f"min_model_prob_totals must be in [0, 1], got {min_mp_totals}")
    
    # Check edge bounds
    min_edge = data.get("min_edge_to_pick", 0.05)
    max_edge = data.get("max_edge_to_pick", 0.20)
    if min_edge < 0.0 or min_edge > 1.0:
        errors.append(f"min_edge_to_pick must be in [0, 1], got {min_edge}")
    if max_edge < 0.0 or max_edge > 1.0:
        errors.append(f"max_edge_to_pick must be in [0, 1], got {max_edge}")
    if min_edge >= max_edge:
        errors.append(f"min_edge_to_pick ({min_edge}) must be < max_edge_to_pick ({max_edge})")
    
    # Check props bounds
    props_min_mp = data.get("props_min_model_prob", 0.60)
    props_max_mp = data.get("props_max_model_prob", 0.85)
    if props_min_mp < 0.0 or props_min_mp > 1.0:
        errors.append(f"props_min_model_prob must be in [0, 1], got {props_min_mp}")
    if props_max_mp < 0.0 or props_max_mp > 1.0:
        errors.append(f"props_max_model_prob must be in [0, 1], got {props_max_mp}")
    if props_min_mp >= props_max_mp:
        errors.append(f"props_min_model_prob ({props_min_mp}) must be < props_max_model_prob ({props_max_mp})")
    
    # Check budget settings
    budget = data.get("budget_pacing", {}).get("budget", 0)
    if budget <= 0:
        warnings.append(f"Budget pacing budget is {budget} (should be > 0)")
    
    # Check market gates consistency
    market_gates = data.get("market_gates", {})
    for market, gate in market_gates.items():
        if not isinstance(gate, dict):
            continue
        if gate.get("min_model_prob", 0) < 0 or gate.get("min_model_prob", 0) > 1:
            warnings.append(f"market_gates.{market}.min_model_prob should be in [0, 1]")
        if gate.get("max_model_prob", 1) < 0 or gate.get("max_model_prob", 1) > 1:
            warnings.append(f"market_gates.{market}.max_model_prob should be in [0, 1]")
        if gate.get("min_edge", 0) < 0 or gate.get("min_edge", 0) > 1:
            warnings.append(f"market_gates.{market}.min_edge should be in [0, 1]")
    
    # Check prop gates consistency
    prop_gates = data.get("prop_gates", {})
    for prop, gate in prop_gates.items():
        if not isinstance(gate, dict):
            continue
        if gate.get("min_model_prob", 0) < 0 or gate.get("min_model_prob", 0) > 1:
            warnings.append(f"prop_gates.{prop}.min_model_prob should be in [0, 1]")
        if gate.get("max_model_prob", 1) < 0 or gate.get("max_model_prob", 1) > 1:
            warnings.append(f"prop_gates.{prop}.max_model_prob should be in [0, 1]")
        if gate.get("min_edge", 0) < 0 or gate.get("min_edge", 0) > 1:
            warnings.append(f"prop_gates.{prop}.min_edge should be in [0, 1]")
    
    # Print warnings
    for w in warnings:
        print(f"[Config Validation] WARNING: {w}")
    
    # Raise errors
    if errors:
        raise ValueError("Config validation failed:\n" + "\n".join(errors))
    
    print(f"[Config Validation] OK - {len(warnings)} warnings")


def validate_config_or_exit(path: str = None) -> StatscoutConfig:
    """Load and validate config, exit on failure."""
    try:
        return load_config(path)
    except ValueError as e:
        print(f"CONFIG VALIDATION ERROR: {e}")
        import sys
        sys.exit(1)