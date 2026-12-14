"""
Transfer Learning Agent
=======================

Cross-league/sport transfer learning for sports betting.
Based on Systematic Review 2024: "transfer learning across leagues" - 
leveraging patterns from data-rich leagues (NFL, NBA) to data-poor ones (NCAAF, EuroLeague).

Key features:
- Feature alignment across leagues (domain adaptation)
- Multi-task learning: shared representations + league-specific heads
- Fine-tuning: pre-train on source league, fine-tune on target league
- Few-shot adaptation: rapid adaptation with minimal target data
- Regime-aware transfer: transfer only in compatible regimes
"""

from __future__ import annotations

import asyncio
import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Domain/League Definitions
# ============================================================

@dataclass
class LeagueProfile:
    """Profile of a league for transfer learning."""
    name: str
    sport: str
    tier: str  # "pro", "college", "international"
    data_volume: str  # "high", "medium", "low"
    season_length: int
    games_per_week: float
    key_features: List[str]
    market_types: List[str]
    regime_patterns: List[str]
    source_leagues: List[str] = field(default_factory=list)  # Leagues to transfer FROM
    target_leagues: List[str] = field(default_factory=list)  # Leagues to transfer TO


# Pre-defined league profiles
LEAGUE_PROFILES = {
    "americanfootball_nfl": LeagueProfile(
        name="americanfootball_nfl", sport="football", tier="pro",
        data_volume="high", season_length=18, games_per_week=1.0,
        key_features=["epa", "success_rate", "pressure_rate", "separation"],
        market_types=["h2h", "spread", "total", "props"],
        regime_patterns=["normal", "trending", "high_vol"],
        target_leagues=["americanfootball_ncaaf"]
    ),
    "americanfootball_ncaaf": LeagueProfile(
        name="americanfootball_ncaaf", sport="football", tier="college",
        data_volume="medium", season_length=12, games_per_week=1.0,
        key_features=["epa", "success_rate", "explosiveness", "field_position"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "high_vol", "mean_reverting"],
        source_leagues=["americanfootball_nfl"]
    ),
    "basketball_nba": LeagueProfile(
        name="basketball_nba", sport="basketball", tier="pro",
        data_volume="high", season_length=82, games_per_week=3.5,
        key_features=["ortg", "drtg", "pace", "eFG%", "TOV%", "ORB%"],
        market_types=["h2h", "spread", "total", "props"],
        regime_patterns=["normal", "trending", "low_vol"],
        target_leagues=["basketball_ncaab", "basketball_euroleague", "basketball_wnba"]
    ),
    "basketball_ncaab": LeagueProfile(
        name="basketball_ncaab", sport="basketball", tier="college",
        data_volume="medium", season_length=30, games_per_week=2.0,
        key_features=["adjEM", "adjO", "adjD", "adjT", "luck"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "high_vol", "crisis"],
        source_leagues=["basketball_nba"]
    ),
    "basketball_euroleague": LeagueProfile(
        name="basketball_euroleague", sport="basketball", tier="pro",
        data_volume="medium", season_length=34, games_per_week=2.0,
        key_features=["ortg", "drtg", "pace", "eFG%"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "trending"],
        source_leagues=["basketball_nba"]
    ),
    "basketball_wnba": LeagueProfile(
        name="basketball_wnba", sport="basketball", tier="pro",
        data_volume="low", season_length=40, games_per_week=2.0,
        key_features=["ortg", "drtg", "pace"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "low_vol"],
        source_leagues=["basketball_nba"]
    ),
    "icehockey_nhl": LeagueProfile(
        name="icehockey_nhl", sport="hockey", tier="pro",
        data_volume="high", season_length=82, games_per_week=3.5,
        key_features=["xG", "CF%", "PDO", "PP%", "PK%"],
        market_types=["h2h", "spread", "total", "props"],
        regime_patterns=["normal", "mean_reverting", "low_vol"],
    ),
    "baseball_mlb": LeagueProfile(
        name="baseball_mlb", sport="baseball", tier="pro",
        data_volume="high", season_length=162, games_per_week=6.0,
        key_features=["wOBA", "FIP", "xFIP", "wRC+", "DRS"],
        market_types=["h2h", "spread", "total", "props"],
        regime_patterns=["normal", "trending", "mean_reverting"],
    ),
    "soccer_epl": LeagueProfile(
        name="soccer_epl", sport="soccer", tier="pro",
        data_volume="high", season_length=38, games_per_week=1.5,
        key_features=["xG", "xGA", "PPDA", "possession", "progressive_carries"],
        market_types=["h2h", "spread", "total", "props"],
        regime_patterns=["normal", "trending", "mean_reverting"],
        target_leagues=["soccer_la_liga", "soccer_bundesliga", "soccer_serie_a", "soccer_ligue_1"]
    ),
    "soccer_la_liga": LeagueProfile(
        name="soccer_la_liga", sport="soccer", tier="pro",
        data_volume="high", season_length=38, games_per_week=1.5,
        key_features=["xG", "xGA", "PPDA"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "trending"],
        source_leagues=["soccer_epl"]
    ),
    "soccer_bundesliga": LeagueProfile(
        name="soccer_bundesliga", sport="soccer", tier="pro",
        data_volume="high", season_length=34, games_per_week=1.5,
        key_features=["xG", "xGA", "PPDA"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "trending"],
        source_leagues=["soccer_epl"]
    ),
    "soccer_serie_a": LeagueProfile(
        name="soccer_serie_a", sport="soccer", tier="pro",
        data_volume="medium", season_length=38, games_per_week=1.5,
        key_features=["xG", "xGA"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "mean_reverting"],
        source_leagues=["soccer_epl"]
    ),
    "soccer_ligue_1": LeagueProfile(
        name="soccer_ligue_1", sport="soccer", tier="pro",
        data_volume="medium", season_length=34, games_per_week=1.5,
        key_features=["xG", "xGA"],
        market_types=["h2h", "spread", "total"],
        regime_patterns=["normal", "trending"],
        source_leagues=["soccer_epl"]
    ),
}


@dataclass
class TransferConfig:
    """Configuration for a transfer learning task."""
    source_league: str
    target_league: str
    sport: str
    market_type: str
    feature_mapping: Dict[str, str]  # target_feature -> source_feature
    adaptation_method: str  # "fine_tune", "feature_align", "multi_task", "few_shot"
    regime_filter: List[str] = field(default_factory=list)  # Only transfer in these regimes
    min_source_samples: int = 1000
    max_target_samples: int = 100


# ============================================================
# Feature Aligner (Domain Adaptation)
# ============================================================

class FeatureAligner:
    """Aligns feature distributions across leagues using CORAL or MMD."""
    
    def __init__(self, method: str = "coral"):
        self.method = method
        self.source_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # league -> (mean, cov)
        self.target_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    
    def fit_source(self, league: str, features: np.ndarray):
        """Compute source domain statistics."""
        self.source_stats[league] = (features.mean(axis=0), np.cov(features.T) + 1e-6 * np.eye(features.shape[1]))
    
    def fit_target(self, league: str, features: np.ndarray):
        """Compute target domain statistics."""
        self.target_stats[league] = (features.mean(axis=0), np.cov(features.T) + 1e-6 * np.eye(features.shape[1]))
    
    def transform(self, target_league: str, source_league: str, 
                  source_features: np.ndarray) -> np.ndarray:
        """Align source features to target domain (CORAL)."""
        if source_league not in self.source_stats or target_league not in self.target_stats:
            return source_features
        
        src_mean, src_cov = self.source_stats[source_league]
        tgt_mean, tgt_cov = self.target_stats[target_league]
        
        # CORAL: whiten source, color with target
        # X_aligned = (X - src_mean) @ src_cov^(-1/2) @ tgt_cov^(1/2) + tgt_mean
        from scipy.linalg import sqrtm, inv
        
        src_cov_sqrt = sqrtm(src_cov)
        tgt_cov_sqrt = sqrtm(tgt_cov)
        
        aligned = (source_features - src_mean) @ inv(src_cov_sqrt) @ tgt_cov_sqrt + tgt_mean
        return np.real(aligned)  # CORAL can produce small imaginary parts


# ============================================================
# Multi-Task Network (Shared backbone + league-specific heads)
# ============================================================

class MultiTaskNetwork:
    """
    Multi-task neural network with shared backbone and league-specific heads.
    Simplified - use PyTorch in production.
    """
    
    def __init__(self, input_dim: int, shared_dim: int = 128, 
                 head_dim: int = 64, n_leagues: int = 10):
        self.input_dim = input_dim
        self.shared_dim = shared_dim
        self.head_dim = head_dim
        self.n_leagues = n_leagues
        
        # Shared backbone
        self.W_shared1 = np.random.randn(input_dim, shared_dim) * np.sqrt(2.0 / input_dim)
        self.b_shared1 = np.zeros(shared_dim)
        self.W_shared2 = np.random.randn(shared_dim, shared_dim) * np.sqrt(2.0 / shared_dim)
        self.b_shared2 = np.zeros(shared_dim)
        
        # League-specific heads
        self.heads: Dict[str, Dict[str, np.ndarray]] = {}
        for i in range(n_leagues):
            league = f"league_{i}"
            self.heads[league] = {
                "W1": np.random.randn(shared_dim, head_dim) * np.sqrt(2.0 / shared_dim),
                "b1": np.zeros(head_dim),
                "W2": np.random.randn(head_dim, 1) * np.sqrt(2.0 / head_dim),
                "b2": np.zeros(1),
            }
    
    def forward(self, x: np.ndarray, league: str) -> np.ndarray:
        """Forward pass through shared backbone + league head."""
        # Shared backbone
        h1 = np.maximum(0, x @ self.W_shared1 + self.b_shared1)  # ReLU
        h2 = np.maximum(0, h1 @ self.W_shared2 + self.b_shared2)  # ReLU
        
        # League-specific head
        if league not in self.heads:
            league = list(self.heads.keys())[0]
        
        head = self.heads[league]
        h3 = np.maximum(0, h2 @ head["W1"] + head["b1"])
        out = h3 @ head["W2"] + head["b2"]
        return out
    
    def get_shared_features(self, x: np.ndarray) -> np.ndarray:
        """Extract shared representation."""
        h1 = np.maximum(0, x @ self.W_shared1 + self.b_shared1)
        h2 = np.maximum(0, h1 @ self.W_shared2 + self.b_shared2)
        return h2


# ============================================================
# Transfer Learning Agent
# ============================================================

class TransferLearningAgent(Agent):
    """
    Transfer learning across leagues/sports for sports betting.
    
    Methods:
    1. Fine-tuning: Pre-train on source league, fine-tune on target
    2. Feature Alignment (CORAL): Align feature distributions
    3. Multi-task Learning: Shared backbone + league-specific heads
    4. Few-shot Adaptation: Rapid adaptation with minimal data
    
    Automatically detects transfer opportunities and applies best method.
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("transfer_learning", event_bus, config)
        
        self.league_profiles = LEAGUE_PROFILES
        self.feature_aligner = FeatureAligner(method="coral")
        
        # Multi-task network (shared across all leagues)
        self.mt_network = MultiTaskNetwork(input_dim=50, shared_dim=128, head_dim=64, n_leagues=20)
        
        # League-specific models (fine-tuned)
        self.league_models: Dict[str, Any] = {}  # league -> model
        
        # Transfer configs (auto-generated)
        self.transfer_configs: Dict[str, TransferConfig] = {}
        self._build_transfer_configs()
        
        # Training data per league
        self.league_data: Dict[str, Dict[str, List]] = {}
        
        # Transfer performance tracking
        self.transfer_metrics: Dict[str, Dict] = {}
        
        # Active transfers
        self.active_transfers: Dict[str, Dict] = {}
    
    def _build_transfer_configs(self):
        """Auto-generate transfer configs from league profiles."""
        for target_name, target_profile in self.league_profiles.items():
            for source_name in target_profile.source_leagues:
                if source_name not in self.league_profiles:
                    continue
                
                source_profile = self.league_profiles[source_name]
                
                # Common market types
                common_markets = set(source_profile.market_types) & set(target_profile.market_types)
                
                for market in common_markets:
                    config = TransferConfig(
                        source_league=source_name,
                        target_league=target_name,
                        sport=target_profile.sport,
                        market_type=market,
                        feature_mapping=self._build_feature_mapping(source_name, target_name),
                        adaptation_method=self._select_adaptation_method(
                            source_name, target_name, target_profile.data_volume
                        ),
                        regime_filter=list(set(source_profile.regime_patterns) & set(target_profile.regime_patterns)),
                    )
                    
                    key = f"{source_name}->{target_name}:{market}"
                    self.transfer_configs[key] = config
    
    def _build_feature_mapping(self, source: str, target: str) -> Dict[str, str]:
        """Map features between leagues."""
        source_profile = self.league_profiles[source]
        target_profile = self.league_profiles[target]
        
        mapping = {}
        for s_feat in source_profile.key_features:
            for t_feat in target_profile.key_features:
                # Simple name matching
                if s_feat.lower() in t_feat.lower() or t_feat.lower() in s_feat.lower():
                    mapping[t_feat] = s_feat
                    break
            else:
                # No direct match - use generic mapping
                mapping[t_feat] = s_feat  # Will use aligner
        
        return mapping
    
    def _select_adaptation_method(self, source: str, target: str, target_volume: str) -> str:
        """Select best adaptation method based on data availability."""
        if target_volume == "high":
            return "multi_task"  # Enough data for multi-task
        elif target_volume == "medium":
            return "fine_tune"   # Fine-tune pre-trained model
        else:
            return "few_shot"    # Few-shot adaptation for low data
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Load models
        for league in self.league_profiles:
            try:
                self.league_models[league] = self._load_model(league)
                self.logger.info(f"Loaded model for {league}")
            except FileNotFoundError:
                pass
        
        # Load feature aligner stats
        try:
            with open("models/feature_aligner.pkl", "rb") as f:
                self.feature_aligner = pickle.load(f)
        except FileNotFoundError:
            pass
        
        # Subscribe to events
        self.event_bus.subscribe("model.training_data", self._on_training_data)
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("transfer.trigger", self._on_transfer_trigger)
        
        self.logger.info("Transfer Learning Agent started")
    
    def _load_model(self, league: str) -> Any:
        """Load league-specific model."""
        # Placeholder - in production load PyTorch/TensorFlow model
        return {"league": league, "loaded": True}
    
    def _save_model(self, league: str, model: Any):
        """Save league-specific model."""
        pass
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Stop and save models/aligner."""
        for league, model in self.league_models.items():
            self._save_model(league, model)
        
        with open("models/feature_aligner.pkl", "wb") as f:
            pickle.dump(self.feature_aligner, f)
        
        await super().stop(timeout)
        self.logger.info("Transfer Learning Agent stopped")
    
    async def _on_training_data(self, event: Event) -> None:
        """Receive training data for a league."""
        data = event.data
        league = data.get("league")
        features = data.get("features")
        targets = data.get("targets")
        market = data.get("market")
        
        if league not in self.league_data:
            self.league_data[league] = {}
        if market not in self.league_data[league]:
            self.league_data[league][market] = {"features": [], "targets": []}
        
        self.league_data[league][market]["features"].extend(features)
        self.league_data[league][market]["targets"].extend(targets)
        
        # Update feature aligner stats
        if features:
            self.feature_aligner.fit_source(league, np.array(features))
        
        # Check if we should trigger transfer
        await self._check_transfer_opportunity(league, market)
    
    async def _check_transfer_opportunity(self, target_league: str, market: str):
        """Check if we should initiate transfer for this league/market."""
        if target_league not in self.league_profiles:
            return
        
        target_profile = self.league_profiles[target_league]
        target_volume = target_profile.data_volume
        
        # Only transfer for medium/low volume targets
        if target_volume == "high":
            return
        
        for source_name in target_profile.source_leagues:
            key = f"{source_name}->{target_league}:{market}"
            if key not in self.transfer_configs:
                continue
            
            config = self.transfer_configs[key]
            
            # Check if source has enough data
            if source_name not in self.league_data or market not in self.league_data[source_name]:
                continue
            
            source_samples = len(self.league_data[source_name][market].get("features", []))
            if source_samples < config.min_source_samples:
                continue
            
            # Check regime compatibility
            current_regime = self._get_current_regime()
            if config.regime_filter and current_regime not in config.regime_filter:
                continue
            
            # Trigger transfer
            await self._execute_transfer(config)
    
    def _get_current_regime(self) -> str:
        """Get current market regime (placeholder)."""
        return "normal"
    
    async def _execute_transfer(self, config: TransferConfig):
        """Execute transfer learning based on config method."""
        key = f"{config.source_league}->{config.target_league}:{config.market_type}"
        
        if key in self.active_transfers:
            return  # Already in progress
        
        self.active_transfers[key] = {
            "config": config,
            "started_at": datetime.utcnow(),
            "status": "running",
        }
        
        self.logger.info(f"Starting transfer: {key} using {config.adaptation_method}")
        
        try:
            if config.adaptation_method == "fine_tune":
                await self._fine_tune_transfer(config)
            elif config.adaptation_method == "feature_align":
                await self._feature_align_transfer(config)
            elif config.adaptation_method == "multi_task":
                await self._multi_task_transfer(config)
            elif config.adaptation_method == "few_shot":
                await self._few_shot_transfer(config)
            
            self.active_transfers[key]["status"] = "completed"
            self.active_transfers[key]["completed_at"] = datetime.utcnow()
            
        except Exception as e:
            self.active_transfers[key]["status"] = "failed"
            self.active_transfers[key]["error"] = str(e)
            self.logger.error(f"Transfer {key} failed: {e}")
    
    async def _fine_tune_transfer(self, config: TransferConfig):
        """Fine-tune pre-trained source model on target data."""
        source = config.source_league
        target = config.target_league
        market = config.market_type
        
        # Get source model (or train if needed)
        source_model = self.league_models.get(source)
        if not source_model:
            await self._train_source_model(source, market)
            source_model = self.league_models.get(source)
        
        # Get target data
        target_data = self.league_data.get(target, {}).get(market, {})
        if not target_data.get("features"):
            return
        
        X_target = np.array(target_data["features"])
        y_target = np.array(target_data["targets"])
        
        # Fine-tune (placeholder - use actual fine-tuning)
        # In production: unfreeze last layers, train with low LR
        self.league_models[target] = {
            "base": source_model,
            "fine_tuned": True,
            "target_samples": len(X_target),
            "market": market,
        }
        
        self.transfer_metrics[f"{source}->{target}:{market}"] = {
            "method": "fine_tune",
            "source_samples": len(self.league_data[source][market]["features"]),
            "target_samples": len(X_target),
            "timestamp": datetime.utcnow().isoformat(),
        }
    
    async def _feature_align_transfer(self, config: TransferConfig):
        """Align features using CORAL, then train on aligned source + target."""
        source = config.source_league
        target = config.target_league
        market = config.market_type
        
        source_data = self.league_data.get(source, {}).get(market, {})
        target_data = self.league_data.get(target, {}).get(market, {})
        
        if not source_data.get("features") or not target_data.get("features"):
            return
        
        X_source = np.array(source_data["features"])
        X_target = np.array(target_data["features"])
        
        # Fit aligner
        self.feature_aligner.fit_source(source, X_source)
        self.feature_aligner.fit_target(target, X_target)
        
        # Align source to target
        X_source_aligned = self.feature_aligner.transform(target, source, X_source)
        
        # Combine aligned source + target
        X_combined = np.vstack([X_source_aligned, X_target])
        y_combined = np.concatenate([
            np.array(source_data["targets"]),
            np.array(target_data["targets"])
        ])
        
        # Train on combined
        self.league_models[target] = {
            "aligned": True,
            "source": source,
            "combined_samples": len(X_combined),
            "market": market,
        }
    
    async def _multi_task_transfer(self, config: TransferConfig):
        """Train multi-task network with shared backbone."""
        # Collect data from all leagues for this market/sport
        sport = config.sport
        market = config.market_type
        
        all_X = []
        all_y = []
        all_leagues = []
        
        for league_name, profile in self.league_profiles.items():
            if profile.sport != sport or market not in profile.market_types:
                continue
            
            data = self.league_data.get(league_name, {}).get(market, {})
            if not data.get("features"):
                continue
            
            X = np.array(data["features"])
            y = np.array(data["targets"])
            all_X.append(X)
            all_y.append(y)
            all_leagues.extend([league_name] * len(X))
        
        if not all_X:
            return
        
        # Train multi-task network (placeholder)
        self.mt_network = MultiTaskNetwork(input_dim=all_X[0].shape[1])
        
        # In production: train with league identifiers
        # For now, mark leagues as multi-task trained
        for league in set(all_leagues):
            self.league_models[league] = {
                "multi_task": True,
                "market": market,
                "shared_backbone": True,
            }
    
    async def _few_shot_transfer(self, config: TransferConfig):
        """Few-shot adaptation using prototype learning or meta-learning."""
        source = config.source_league
        target = config.target_league
        market = config.market_type
        
        target_data = self.league_data.get(target, {}).get(market, {})
        if not target_data.get("features"):
            return
        
        # Use source model as prior, adapt with few target samples
        source_model = self.league_models.get(source)
        if not source_model:
            return
        
        # Prototype-based few-shot (simplified)
        # Compute prototypes for each class in source
        # Adapt to target with few samples
        
        X_target = np.array(target_data["features"][:config.max_target_samples])
        y_target = np.array(target_data["targets"][:config.max_target_samples])
        
        self.league_models[target] = {
            "few_shot": True,
            "source": source,
            "target_samples": len(X_target),
            "market": market,
        }
    
    async def _train_source_model(self, source: str, market: str):
        """Train source model from scratch."""
        data = self.league_data.get(source, {}).get(market, {})
        if not data.get("features"):
            return
        
        # Placeholder training
        self.league_models[source] = {"trained": True, "market": market}
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Handle prediction request with transfer learning."""
        data = event.data
        league = data.get("league")
        market = data.get("market")
        features = data.get("features")
        request_id = data.get("request_id")
        
        if not league or not features:
            return
        
        # Check if we have transfer-enhanced model
        model = self.league_models.get(league)
        if not model:
            # Fall back to base model
            prediction = 0.5
        else:
            # Use transfer-enhanced model
            prediction = self._predict_with_transfer(league, market, np.array(features), model)
        
        await self.event_bus.publish("model.prediction_response", {
            "request_id": request_id,
            "prediction": float(prediction),
            "model_type": "transfer" if model else "base",
            "model_info": model,
        })
    
    def _predict_with_transfer(self, league: str, market: str, 
                               features: np.ndarray, model: Dict) -> float:
        """Make prediction using transfer-enhanced model."""
        # Placeholder - in production use actual model
        if model.get("multi_task"):
            # Use multi-task network
            # Find league index
            leagues = list(self.league_profiles.keys())
            if league in leagues:
                league_idx = f"league_{leagues.index(league)}"
                pred = self.mt_network.forward(features.reshape(1, -1), league_idx)
                return float(pred[0, 0])
        return 0.5
    
    async def _on_regime_change(self, event: Event) -> None:
        """Handle regime change - may affect transfer configs."""
        data = event.data
        regime = data.get("regime")
        
        # Could trigger re-evaluation of transfer configs for new regime
        self.logger.info(f"Regime changed to {regime}, re-evaluating transfer configs")
    
    async def _on_transfer_trigger(self, event: Event) -> None:
        """Manual transfer trigger."""
        data = event.data
        source = data.get("source_league")
        target = data.get("target_league")
        market = data.get("market")
        
        if source and target and market:
            key = f"{source}->{target}:{market}"
            if key in self.transfer_configs:
                await self._execute_transfer(self.transfer_configs[key])
    
    def get_metrics(self) -> Dict:
        """Get transfer learning metrics."""
        return {
            "transfer_configs": len(self.transfer_configs),
            "active_transfers": len(self.active_transfers),
            "league_models": len(self.league_models),
            "transfer_metrics": self.transfer_metrics,
            "league_data_sizes": {
                league: {m: len(d.get("features", [])) for m, d in markets.items()}
                for league, markets in self.league_data.items()
            },
        }


def create_transfer_learning_agent(event_bus: EventBus, config: Dict = None) -> TransferLearningAgent:
    return TransferLearningAgent(event_bus, config or {})