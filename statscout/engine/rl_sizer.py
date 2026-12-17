"""
RL-based stake sizing for StatScout.
Uses PPO/A2C from stable-baselines3 with custom Gym environment.
Optional dependency - only available when gym/gymnasium and torch are installed.
"""
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

# Optional imports with fallbacks
GYM_AVAILABLE = False
TORCH_AVAILABLE = False
SB3_AVAILABLE = False
gym = None
spaces = None

try:
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
    gym = _gym
    spaces = _spaces
    GYM_AVAILABLE = True
except ImportError:
    try:
        import gym as _gym
        from gym import spaces as _spaces
        GYM_AVAILABLE = True
    except ImportError:
        pass

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    pass

try:
    import stable_baselines3 as sb3
    from stable_baselines3 import PPO, A2C
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    SB3_AVAILABLE = True
except ImportError:
    pass

from .. import db as dbmod
from ..engine import calibrate
from ..models.registry import get_model_registry, ModelRegistry

logger = logging.getLogger(__name__)


class RLConfig:
    """Configuration for RL stake sizing."""
    # Environment
    observation_window: int = 50          # Historical steps in observation
    action_space_type: str = "continuous"  # "continuous" or "discrete"
    max_kelly_fraction: float = 0.25
    min_kelly_fraction: float = 0.01
    
    # Reward
    reward_type: str = "log_return"       # "log_return", "sharpe", "sortino", "calmar"
    drawdown_penalty: float = 2.0         # Penalty for drawdown
    variance_penalty: float = 0.5         # Penalty for variance
    
    # Training
    algorithm: str = "PPO"                # PPO, A2C, SAC
    total_timesteps: int = 100000
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    
    # Evaluation
    eval_freq: int = 5000
    eval_episodes: int = 10
    save_freq: int = 10000
    
    # Features
    use_clv_features: bool = True
    use_drawdown_features: bool = True
    use_correlation_features: bool = True
    use_regime_features: bool = True


@dataclass
class SizingState:
    """State representation for the RL agent."""
    # Market features
    edge: float = 0.0
    model_prob: float = 0.5
    implied_prob: float = 0.5
    price: float = 0.0
    point: float = 0.0
    
    # Portfolio state
    bankroll: float = 100.0
    current_drawdown: float = 0.0
    peak_bankroll: float = 100.0
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    monthly_pnl: float = 0.0
    
    # Risk metrics
    current_exposure: float = 0.0
    correlation_exposure: float = 0.0
    sector_exposure: float = 0.0
    league_exposure: float = 0.0
    event_exposure: float = 0.0
    
    # CLV metrics
    clv_pct: float = 0.5
    avg_clv_bps: float = 0.0
    clv_trend: float = 0.0
    
    # Calibration
    brier_score: float = 0.25
    calibration_error: float = 0.05
    
    # Regime
    regime_hot: bool = False
    regime_cold: bool = False
    regime_neutral: bool = True
    
    # Time
    time_of_day: float = 0.5  # 0-1
    day_of_week: float = 0.5  # 0-1
    season_progress: float = 0.5  # 0-1
    
    def to_array(self) -> np.ndarray:
        """Convert to observation array."""
        return np.array([
            self.edge,
            self.model_prob,
            self.implied_prob,
            self.price / 1000.0,  # Normalize
            self.point / 100.0,
            self.bankroll / 1000.0,
            self.current_drawdown,
            self.daily_pnl / 100.0,
            self.weekly_pnl / 100.0,
            self.monthly_pnl / 100.0,
            self.current_exposure,
            self.correlation_exposure,
            self.sector_exposure,
            self.league_exposure,
            self.event_exposure,
            self.clv_pct,
            self.avg_clv_bps / 1000.0,
            self.clv_trend,
            self.brier_score,
            self.calibration_error,
            float(self.regime_hot),
            float(self.regime_cold),
            float(self.regime_neutral),
            self.time_of_day,
            self.day_of_week,
            self.season_progress,
        ], dtype=np.float32)
    
    @classmethod
    def from_dict(cls, d: Dict) -> 'SizingState':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# Only define BettingEnvironment when gym is available
if GYM_AVAILABLE:
    class BettingEnvironment(gym.Env):
        """
        Gym environment for stake sizing RL.
        State: portfolio features, market conditions
        Action: Kelly fraction (0.01 - 0.25)
        Reward: Log return - drawdown penalty - variance penalty
        """
        
        def __init__(
            self,
            db,
            config: RLConfig = None,
            historical_data: List[Dict] = None,
            train_mode: bool = True,
        ):
            super().__init__()
            self.db = db
            self.config = config or RLConfig()
            self.historical_data = historical_data or []
            self.train_mode = train_mode
            
            # Action space: Kelly fraction (continuous)
            if self.config.action_space_type == "continuous":
                self.action_space = spaces.Box(
                    low=np.array([self.config.min_kelly_fraction], dtype=np.float32),
                    high=np.array([self.config.max_kelly_fraction], dtype=np.float32),
                    dtype=np.float32,
                )
            else:
                # Discrete: 10 bins from min to max
                self.action_space = spaces.Discrete(10)
            
            # Observation space
            n_features = len(SizingState().to_array())
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32
            )
            
            # State
            self._current_step = 0
            self._episode_picks = []
            self._episode_rewards = []
            self._bankroll = 100.0
            self._peak_bankroll = 100.0
            self._daily_pnl = 0.0
            self._weekly_pnl = 0.0
            self._monthly_pnl = 0.0
            self._peak_bankroll = 100.0
            self._positions = []
            self._daily_pnl_history = []
            
            # Historical data iterator
            self._data_index = 0
            
            # Reward components
            self._last_drawdown = 0.0
            self._returns_history = deque(maxlen=100)
            
        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self._current_step = 0
            self._episode_picks = []
            self._episode_rewards = []
            self._bankroll = 100.0
            self._peak_bankroll = 100.0
            self._daily_pnl = 0.0
            self._weekly_pnl = 0.0
            self._monthly_pnl = 0.0
            self._peak_bankroll = 100.0
            self._positions = []
            self._daily_pnl_history.clear()
            
            # Start from a random point in historical data
            if self.historical_data:
                self._data_index = np.random.randint(0, max(1, len(self.historical_data) - 1))
            
            return self._get_obs(), {}
        
        def _get_obs(self) -> np.ndarray:
            """Construct observation from current state."""
            if self._data_index < len(self.historical_data):
                pick = self.historical_data[self._data_index]
                state = SizingState(
                    edge=pick.get("edge", 0.0),
                    model_prob=pick.get("model_prob", 0.5),
                    implied_prob=pick.get("implied_prob", 0.5),
                    price=pick.get("price", 0.0),
                    point=pick.get("point", 0.0),
                    bankroll=self._bankroll,
                    current_drawdown=self._get_drawdown(),
                    daily_pnl=self._daily_pnl,
                    weekly_pnl=self._weekly_pnl,
                    monthly_pnl=self._monthly_pnl,
                    current_exposure=sum(p.get("units", 0) for p in self._positions),
                    clv_pct=pick.get("clv_pct", 0.5),
                    avg_clv_bps=pick.get("avg_clv_bps", 0.0),
                    clv_trend=pick.get("clv_trend", 0.0),
                    brier_score=pick.get("brier_score", 0.25),
                    calibration_error=pick.get("calibration_error", 0.05),
                    regime_hot=pick.get("regime_hot", False),
                    regime_cold=pick.get("regime_cold", False),
                    regime_neutral=pick.get("regime_neutral", True),
                    time_of_day=pick.get("time_of_day", 0.5),
                    day_of_week=pick.get("day_of_week", 0.5),
                    season_progress=pick.get("season_progress", 0.5),
                )
            else:
                state = SizingState(
                    bankroll=self._bankroll,
                    current_drawdown=self._get_drawdown(),
                    daily_pnl=self._daily_pnl,
                    weekly_pnl=self._weekly_pnl,
                    monthly_pnl=self._monthly_pnl,
                    current_exposure=sum(p.get("units", 0) for p in self._positions),
                )
            return state.to_array()
        
        def _get_drawdown(self) -> float:
            if self._peak_bankroll > 0:
                return (self._peak_bankroll - self._bankroll) / self._peak_bankroll
            return 0.0
        
        def step(self, action: np.ndarray) -> tuple:
            """Execute one step: place bet with given Kelly fraction."""
            if self._data_index >= len(self.historical_data):
                # End of episode
                return self._get_obs(), 0.0, True, False, {}
            
            pick = self.historical_data[self._data_index]
            self._data_index += 1
            
            # Convert action to Kelly fraction
            if self.config.action_space_type == "continuous":
                kelly_frac = float(np.clip(action[0], self.config.min_kelly_fraction, self.config.max_kelly_fraction))
            else:
                # Discrete: map 0-9 to min-max
                kelly_frac = self.config.min_kelly_fraction + (action / 9.0) * (self.config.max_kelly_fraction - self.config.min_kelly_fraction)
            
            # Calculate bet size
            bankroll = self._bankroll
            bet_units = bankroll * kelly_frac
            
            # Get outcome
            result = pick.get("result", "push")
            price = pick.get("price", 0)
            
            # Calculate P&L
            if result == "win":
                pnl = bet_units * (price - 1) if price > 0 else bet_units * 0.91  # approx -110
            elif result == "loss":
                pnl = -bet_units
            else:
                pnl = 0.0
            
            # Update state
            self._bankroll += pnl
            self._peak_bankroll = max(self._peak_bankroll, self._bankroll)
            self._daily_pnl += pnl
            self._weekly_pnl += pnl
            self._monthly_pnl += pnl
            self._positions.append({"units": bet_units, "result": result, "pnl": pnl})
            self._daily_pnl_history.append(pnl)
            
            # Calculate reward
            drawdown = self._get_drawdown()
            reward = 0.0
            
            if self.config.reward_type == "log_return":
                if self._bankroll > 0:
                    reward = np.log(self._bankroll / 100.0)
            elif self.config.reward_type == "sharpe":
                if len(self._returns_history) > 1:
                    returns = np.array(self._returns_history)
                    reward = np.mean(returns) / (np.std(returns) + 1e-8)
            elif self.config.reward_type == "sortino":
                if len(self._returns_history) > 1:
                    returns = np.array(self._returns_history)
                    downside = returns[returns < 0]
                    reward = np.mean(returns) / (np.std(downside) + 1e-8) if len(downside) > 0 else 0.0
            elif self.config.reward_type == "calmar":
                if drawdown > 0:
                    reward = (self._bankroll / 100.0 - 1) / drawdown
            
            # Penalties
            reward -= self.config.drawdown_penalty * drawdown
            if len(self._returns_history) > 1:
                reward -= self.config.variance_penalty * np.var(self._returns_history)
            
            self._returns_history.append(pnl / 100.0)
            self._last_drawdown = drawdown
            
            # Episode termination
            terminated = self._data_index >= len(self.historical_data) - 1
            truncated = drawdown > 0.5  # 50% drawdown stops episode
            
            info = {
                "bankroll": self._bankroll,
                "drawdown": drawdown,
                "kelly_frac": kelly_frac,
                "bet_units": bet_units,
                "pnl": pnl,
                "result": result,
            }
            
            return self._get_obs(), reward, terminated, truncated, info
        
        def render(self):
            pass
        
        def close(self):
            pass
else:
    # Placeholder when gym is not available
    class BettingEnvironment:
        def __init__(self, *args, **kwargs):
            raise ImportError("gym/gymnasium not installed - RL sizing requires gymnasium")
        
        def __getattr__(self, name):
            raise ImportError("gym/gymnasium not installed - RL sizing requires gymnasium")


class RLStakeSizer:
    """RL-based stake sizing agent."""
    
    def __init__(
        self,
        db,
        config: RLConfig = None,
        model_path: Optional[str] = None,
    ):
        if not TORCH_AVAILABLE or not SB3_AVAILABLE or not GYM_AVAILABLE:
            raise ImportError("RL stake sizing requires torch, stable-baselines3, and gymnasium")
        
        self.db = db
        self.config = config or RLConfig()
        self.model_path = model_path
        self.model = None
        self._model_registry = get_model_registry(db)
    
    def train(self, historical_data: List[Dict], total_timesteps: int = None) -> Dict:
        """Train the RL agent on historical data."""
        if not SB3_AVAILABLE or not GYM_AVAILABLE:
            raise ImportError("Training requires stable-baselines3 and gymnasium")
        
        total_timesteps = total_timesteps or self.config.total_timesteps
        
        # Create environment
        env = BettingEnvironment(
            self.db,
            self.config,
            historical_data,
            train_mode=True
        )
        
        # Vectorize
        vec_env = DummyVecEnv([lambda: env])
        
        # Create model
        if self.config.algorithm == "PPO":
            self.model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=self.config.learning_rate,
                batch_size=self.config.batch_size,
                n_epochs=self.config.n_epochs,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
                clip_range=self.config.clip_range,
                ent_coef=self.config.ent_coef,
                verbose=1,
            )
        elif self.config.algorithm == "A2C":
            self.model = A2C(
                "MlpPolicy",
                vec_env,
                learning_rate=self.config.learning_rate,
                gamma=self.config.gamma,
                verbose=1,
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.config.algorithm}")
        
        # Train
        self.model.learn(total_timesteps=total_timesteps)
        
        # Save if path provided
        if self.model_path:
            self.model.save(self.model_path)
        
        return {
            "total_timesteps": total_timesteps,
            "algorithm": self.config.algorithm,
        }
    
    def predict(self, state: SizingState, deterministic: bool = True) -> float:
        """Predict Kelly fraction for given state."""
        if self.model is None:
            if self.model_path:
                self.model = PPO.load(self.model_path)
            else:
                raise ValueError("No trained model available")
        
        obs = state.to_array()
        action, _ = self.model.predict(obs, deterministic=deterministic)
        
        if self.config.action_space_type == "continuous":
            return float(np.clip(action[0], self.config.min_kelly_fraction, self.config.max_kelly_fraction))
        else:
            return self.config.min_kelly_fraction + (action / 9.0) * (self.config.max_kelly_fraction - self.config.min_kelly_fraction)
    
    def evaluate(self, test_data: List[Dict], n_episodes: int = 10) -> Dict:
        """Evaluate trained agent on test data."""
        if self.model is None:
            raise ValueError("No trained model available")
        
        env = BettingEnvironment(self.db, self.config, test_data, train_mode=False)
        rewards = []
        
        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0.0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            rewards.append(episode_reward)
        
        return {
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "min_reward": np.min(rewards),
            "max_reward": np.max(rewards),
            "n_episodes": n_episodes,
        }