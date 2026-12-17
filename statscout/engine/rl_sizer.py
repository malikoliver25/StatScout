"""
Reinforcement Learning Stake Sizing.
Learns optimal Kelly fraction policy from historical outcomes.
"""

from __future__ import annotations
import asyncio
import logging
import pickle
import threading
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import deque
from pathlib import Path

import numpy as np

# Optional imports with fallbacks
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
else:
    # Placeholder when gym is not available
    class BettingEnvironment:
        def __init__(self, *args, **kwargs):
            raise ImportError("gym/gymnasium not installed - RL sizing requires gymnasium")
        
        def __getattr__(self, name):
            raise ImportError("gym/gymnasium not installed - RL sizing requires gymnasium")
        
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
        self._returns_history.clear()
        
        # Reset data index
        if self.train_mode and self.historical_data:
            self._data_index = np.random.randint(0, max(1, len(self.historical_data) - 100))
        else:
            self._data_index = 0
        
        return self._get_obs(), {}
    
    def step(self, action):
        """Execute one step: place bet, observe outcome, compute reward."""
        if isinstance(action, np.ndarray):
            kelly_fraction = float(action[0])
        else:
            # Discrete action
            kelly_fraction = self.config.min_kelly_fraction + \
                (action / 9.0) * (self.config.max_kelly_fraction - self.config.min_kelly_fraction)
        
        kelly_fraction = np.clip(
            kelly_fraction, 
            self.config.min_kelly_fraction, 
            self.config.max_kelly_fraction
        )
        
        # Get next pick from historical data
        if self._data_index >= len(self.historical_data) - 1:
            return self._get_obs(), 0.0, True, False, {"episode_end": True}
        
        pick = self.historical_data[self._data_index]
        self._data_index += 1
        
        # Compute stake
        stake = self._compute_stake(kelly_fraction, pick)
        
        # Simulate outcome (in training, use actual result; in prod, would be unknown)
        if self.train_mode:
            result = pick.get("result", "void")
            actual_outcome = 1 if result == "win" else (0 if result == "loss" else 0.5)
        else:
            # In production, outcome unknown - would use model probability
            actual_outcome = np.random.binomial(1, pick.get("model_prob", 0.5))
        
        # Calculate P&L
        if actual_outcome == 1:
            pnl = stake * (american_to_decimal(pick["price"]) - 1)
        elif actual_outcome == 0:
            pnl = -stake
        else:
            pnl = 0  # push
        
        # Update bankroll
        self._bankroll += pnl
        self._daily_pnl += pnl
        self._weekly_pnl += pnl
        self._monthly_pnl += pnl
        
        if self._bankroll > self._peak_bankroll:
            self._peak_bankroll = self._bankroll
        
        drawdown = (self._peak_bankroll - self._bankroll) / max(self._peak_bankroll, 1)
        
        # Track position
        self._positions.append({
            "event_id": pick.get("event_id"),
            "stake": stake,
            "pnl": pnl,
            "kelly": action[0] if isinstance(action, np.ndarray) else action,
        })
        
        # Compute reward
        reward = self._compute_reward(pnl, drawdown)
        self._episode_rewards.append(reward)
        
        # Track returns for Sharpe
        daily_return = pnl / max(self._bankroll, 1)
        self._returns_history.append(daily_return)
        
        # Check termination
        done = self._data_index >= len(self.historical_data) - 1
        truncated = self._bankroll < 10.0  # Bankruptcy
        
        # Track daily P&L for drawdown calc
        today = datetime.utcnow().date()
        if not self._daily_pnl_history or self._daily_pnl_history[-1][0] != datetime.utcnow().date():
            self._daily_pnl_history.append((datetime.utcnow().date(), self._daily_pnl))
        else:
            self._daily_pnl_history[-1] = (datetime.utcnow().date(), self._daily_pnl)
        
        return self._get_obs(), reward, done, truncated, {
            "pnl": pnl,
            "bankroll": self._bankroll,
            "drawdown": drawdown,
            "stake": stake,
            "edge": pick.get("edge", 0),
            "kelly": action[0] if isinstance(action, np.ndarray) else action,
        }
    
    def _compute_stake(self, kelly_fraction: float, pick: Dict) -> float:
        """Compute stake from Kelly fraction."""
        kelly_fraction = np.clip(kelly_fraction, 0.01, 0.25)
        stake = self._bankroll * kelly_fraction
        # Cap at max pick size
        max_stake = self._bankroll * 0.05
        return min(stake, max_stake)
    
    def _compute_reward(self, pnl: float, drawdown: float) -> float:
        """Compute reward based on config."""
        if self.config.reward_type == "log_return":
            # Log return
            ret = np.log(max(1 + self._bankroll / 100.0, 1e-6))
            reward = ret
        elif self.config.reward_type == "sharpe":
            # Sharpe ratio proxy
            if len(self._returns_history) > 10:
                mean_ret = np.mean(list(self._returns_history)[-100:])
                std_ret = np.std(list(self._returns_history)[-100:])
                reward = mean_ret / max(std_ret, 1e-6)
            else:
                reward = 0
        elif self.config.reward_type == "sortino":
            # Sortino ratio
            if len(self._returns_history) > 10:
                returns = list(self._returns_history)[-100:]
                downside = [r for r in returns if r < 0]
                if downside:
                    reward = np.mean(self._returns_history) / max(np.std(downside), 1e-6)
                else:
                    reward = 10.0
            else:
                reward = 0
        elif self.config.reward_type == "calmar":
            # Calmar ratio
            if self._peak_bankroll > 0:
                max_dd = (self._peak_bankroll - self._bankroll) / max(self._peak_bankroll, 1)
                if max_dd > 0:
                    reward = (self._bankroll - 100) / max(self._peak_bankroll, 1) / max_dd
                else:
                    reward = 10.0
            else:
                reward = 0
        else:
            reward = 0
        
        # Penalty for drawdown
        reward -= self.config.drawdown_penalty * self.current_drawdown
        
        # Penalty for variance
        if len(self._returns_history) > 10:
            reward -= self.config.variance_penalty * np.var(list(self._returns_history)[-50:])
        
        return reward
    
    def _get_obs(self) -> np.ndarray:
        """Get current observation."""
        state = SizingState(
            edge=0.0,  # Would be filled from current pick
            model_prob=0.5,
            implied_prob=0.5,
            price=0.0,
            point=0.0,
            bankroll=self._bankroll,
            current_drawdown=(self._peak_bankroll - self._bankroll) / max(self._peak_bankroll, 1),
            daily_pnl=self._daily_pnl,
            weekly_pnl=self._weekly_pnl,
            monthly_pnl=self._monthly_pnl,
            current_exposure=sum(p.get("units_at_risk", 0) for p in self._positions) / max(self._bankroll, 1),
            correlation_exposure=0.0,  # Would compute from positions
            sector_exposure=0.0,
            league_exposure=0.0,
            event_exposure=0.0,
            clv_pct=0.5,
            avg_clv_bps=0.0,
            clv_trend=0.0,
            brier_score=0.25,
            calibration_error=0.05,
            regime_hot=False,
            regime_cold=False,
            regime_neutral=True,
            time_of_day=datetime.utcnow().hour / 24.0,
            day_of_week=datetime.utcnow().weekday() / 6.0,
            season_progress=0.5,
        )
        return state.to_array()
    
    def _get_info(self) -> Dict:
        return {
            "bankroll": self._bankroll,
            "drawdown": (self._peak_bankroll - self._bankroll) / max(self._peak_bankroll, 1),
            "daily_pnl": self._daily_pnl,
            "n_positions": len(self._positions),
        }
    
    def render(self):
        pass
    
    def close(self):
        pass


# --- PPO Agent Wrapper ---

class RLSizer:
    """
    RL-based stake sizing agent.
    Uses PPO to learn optimal Kelly fraction policy.
    """
    
    def __init__(
        self,
        db,
        config: RLConfig = None,
        model_path: str = "models/rl_sizer",
    ):
        self.db = db
        self.config = config or RLConfig()
        self.model_path = Path(model_path)
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        self._model = None
        self._env = None
        self._training = False
    
    def _create_env(self, train_mode: bool = True) -> BettingEnvironment:
        """Create gym environment."""
        # Get historical data for training
        historical_data = self._get_training_data()
        
        return BettingEnvironment(
            db=None,  # Not needed in env
            config=self.config,
            historical_data=self._prepare_training_data(),
            train_mode=True,
        )
    
    def _prepare_training_data(self) -> List[Dict]:
        """Prepare historical data for training."""
        # Get settled picks with outcomes
        rows = self.db.execute("""
            SELECT event_id, sport, market, side, price, point, 
                   model_prob, implied_prob, edge, result, units, clv_delta,
                   category_scores, model_version
            FROM picks
            WHERE result IN ('win','loss','push','void')
            AND ts > ?
            ORDER BY ts ASC
        """, (time.time() - 86400 * 365,)).fetchall()  # Last year
        
        data = []
        for row in rows:
            if row["result"] in ("win", "loss"):
                data.append(dict(row))
        return data
    
    def train(self, timesteps: int = None) -> Dict:
        """Train the RL agent."""
        if not SB3_AVAILABLE:
            raise RuntimeError("stable_baselines3 not installed. pip install stable-baselines3")
        
        self._training = True
        timesteps = timesteps or self.config.total_timesteps
        
        # Create environment
        env = self._create_env(train_mode=True)
        vec_env = DummyVecEnv([lambda: self._make_env()])
        
        # Create model
        if self.config.algorithm == "PPO":
            model = PPO(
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
                tensorboard_log=str(self.model_path / "tb_logs"),
                policy_kwargs=dict(net_arch=[256, 256]),
            )
        elif self.config.algorithm == "A2C":
            model = A2C(
                "MlpPolicy",
                vec_env,
                learning_rate=self.config.learning_rate,
                gamma=0.99,
                verbose=1,
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.config.algorithm}")
        
        # Train
        model.learn(
            total_timesteps=timesteps,
            callback=self._make_callback(),
            progress_bar=True,
        )
        
        # Save
        model.save(str(self.model_path / "rl_sizer"))
        
        self._model = model
        self._training = False
        
        return {"status": "trained", "timesteps": timesteps}
    
    def _make_env(self) -> BettingEnvironment:
        def _init():
            return BettingEnvironment(
                db=None,
                config=self.config,
                historical_data=self._prepare_training_data(),
                train_mode=True,
            )
        return _init
    
    def _make_callback(self):
        if not SB3_AVAILABLE:
            return None
        from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
        
        eval_env = DummyVecEnv([lambda: self._make_env()])
        
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=str(self.model_path / "best"),
            log_path=str(self.model_path / "eval_logs"),
            eval_freq=self.config.eval_freq,
            n_eval_episodes=self.config.eval_episodes,
            deterministic=True,
            render=False,
        )
        
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config.save_freq,
            save_path=str(self.model_path / "checkpoints"),
            name_prefix="rl_sizer",
        )
        
        return [eval_callback, checkpoint_callback]
    
    def predict(self, state: Dict, deterministic: bool = True) -> float:
        """Get optimal Kelly fraction for current state."""
        if not self._model:
            self.load_model()
        
        if not self._model:
            return 0.1  # Default
        
        # Create observation
        obs = self._state_to_obs(state)
        action, _ = self._model.predict(obs, deterministic=deterministic)
        
        if isinstance(action, np.ndarray):
            return float(action[0])
        else:
            # Discrete
            return self.config.min_kelly_fraction + \
                (action / 9.0) * (self.config.max_kelly_fraction - self.config.min_kelly_fraction)
    
    def _state_to_obs(self, state: Dict) -> np.ndarray:
        """Convert state dict to observation array."""
        state_obj = SizingState(
            edge=state.get("edge", 0),
            model_prob=state.get("model_prob", 0.5),
            implied_prob=state.get("implied_prob", 0.5),
            price=state.get("price", 0),
            point=state.get("point", 0),
            bankroll=state.get("bankroll", 100),
            current_drawdown=state.get("drawdown", 0),
            daily_pnl=state.get("daily_pnl", 0),
            weekly_pnl=state.get("weekly_pnl", 0),
            monthly_pnl=state.get("monthly_pnl", 0),
            current_exposure=state.get("current_exposure", 0),
            correlation_exposure=state.get("correlation_exposure", 0),
            sector_exposure=state.get("sector_exposure", 0),
            league_exposure=state.get("league_exposure", 0),
            event_exposure=state.get("event_exposure", 0),
            clv_pct=state.get("clv_pct", 0.5),
            avg_clv_bps=state.get("avg_clv_bps", 0),
            clv_trend=state.get("clv_trend", 0),
            brier_score=state.get("brier_score", 0.25),
            calibration_error=state.get("calibration_error", 0.05),
            regime_hot=state.get("regime_hot", False),
            regime_cold=state.get("regime_cold", False),
            regime_neutral=state.get("regime_neutral", True),
            time_of_day=datetime.utcnow().hour / 24.0,
            day_of_week=datetime.utcnow().weekday() / 6.0,
            season_progress=0.5,
        )
        return state_obj.to_array().reshape(1, -1)
    
    def load_model(self, path: str = None) -> bool:
        """Load trained model."""
        if not SB3_AVAILABLE:
            return False
        
        path = path or str(self.model_path / "rl_sizer")
        try:
            self._model = PPO.load(str(self.model_path / "rl_sizer"))
            logger.info("Loaded RL sizer model")
            return True
        except Exception as e:
            logger.warning(f"Failed to load RL model: {e}")
            return False
    
    def save_model(self, path: str = None) -> None:
        if self._model:
            self._model.save(str(self.model_path / "rl_sizer"))
    
    def evaluate(self, n_episodes: int = 10) -> Dict:
        """Evaluate current policy."""
        if not self._model:
            self.load_model()
        
        if not self._model:
            return {"error": "No model loaded"}
        
        env = self._make_env()
        vec_env = DummyVecEnv([lambda: self._make_env()])
        
        episode_rewards = []
        episode_lengths = []
        
        for _ in range(n_episodes):
            obs = env.reset()
            done = False
            episode_reward = 0
            episode_len = 0
            
            while not done:
                action, _ = self._model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                episode_reward += reward
                episode_len += 1
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_len)
        
        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "min_reward": np.min(episode_rewards),
            "max_reward": np.max(episode_rewards),
        }
    
    def save_replay_buffer(self, path: str) -> None:
        """Save replay buffer for offline RL."""
        pass


# --- Kelly Sizing with RL Override ---

class HybridSizer:
    """
    Combines Kelly criterion with RL policy.
    Uses RL for adjustment, Kelly as baseline.
    """
    
    def __init__(
        self,
        db,
        rl_sizer: RLSizer = None,
        config: RLConfig = None,
    ):
        self.db = db
        self.rl_sizer = rl_sizer or RLSizer(db)
        self.config = config or RLConfig()
    
    def get_stake(
        self,
        pick: Dict,
        bankroll: float,
        portfolio_state: Dict,
    ) -> Tuple[float, Dict]:
        """
        Compute stake using hybrid Kelly + RL.
        Returns (stake, metadata).
        """
        # 1. Base Kelly
        model_prob = pick.get("model_prob", 0.5)
        implied = american_to_implied(pick.get("price", 0))
        edge = model_prob - implied
        
        if edge <= 0:
            return 0.0, {"method": "no_edge", "kelly": 0}
        
        price = pick.get("price", 0)
        decimal_odds = american_to_decimal(price)
        kelly = edge / (decimal_odds - 1)
        
        # Cap Kelly
        kelly = max(0.01, min(0.25, kelly))
        
        # 2. RL adjustment
        rl_adjustment = 1.0
        rl_kelly = 0.0
        
        state = {
            "edge": edge,
            "model_prob": model_prob,
            "implied_prob": 1 / decimal_odds,
            "price": price,
            "point": pick.get("point", 0),
            "bankroll": 100.0,  # Normalized
            "drawdown": 0,  # Would come from portfolio
            "daily_pnl": 0,
            "weekly_pnl": 0,
            "monthly_pnl": 0,
        }
        
        try:
            rl_kelly = rl_sizer.predict(sada=rl_sizer.predict(state))
            rl_adjustment = rl_kelly / max(kelly, 0.001)
            rl_adjustment = np.clip(rl_adjustment, 0.5, 2.0)  # Limit adjustment
        except Exception as e:
            logger.warning(f"RL sizing failed: {e}")
            rl_adjustment = 1.0
        
        # Apply adjustment
        final_kelly = kelly * rl_adjustment
        final_kelly = max(0.01, min(0.25, final_kelly))
        
        stake = bankroll * final_kelly
        
        # Cap at max single pick
        max_stake = bankroll * 0.05
        stake = min(stake, max_stake)
        
        metadata = {
            "kelly_base": kelly,
            "rl_kelly": rl_kelly,
            "adjustment": rl_adjustment,
            "final_kelly": final_kelly,
            "stake": stake,
            "edge": edge,
            "model_prob": model_prob,
            "implied_prob": implied,
        }
        
        return stake, metadata


# Helper functions
def american_to_decimal(price: float) -> float:
    if price > 0:
        return 1 + price / 100
    if price == 0:
        return 2.0
    return 1 + 100 / abs(price)


# Global instance
_rl_sizer: Optional[RLSizer] = None
_sizer_lock = threading.Lock()


def get_rl_sizer(config: RLConfig = None) -> RLSizer:
    global _rl_sizer
    with _sizer_lock:
        if _rl_sizer is None:
            _rl_sizer = RLSizer(config=config)
        return _rl_sizer


def get_hybrid_sizer(db) -> HybridSizer:
    rl_sizer = get_rl_sizer()
    return HybridSizer(db, rl_sizer)