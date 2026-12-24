"""
RL Live Wagering Agent
======================

Reinforcement Learning agent for in-play/live wagering decisions.
Based on Stanford CS224R 2025 DQN for NBA moneyline and MLB RL project (Aliço 2025).

Formulates live betting as a sequential decision process (MDP):
- State: Game context (score, time, momentum, injuries, odds, market signals)
- Action: Bet type (home/away/draw/over/under/none), stake fraction
- Reward: P&L with risk adjustment (CVaR-aware)
- Policy: DQN with experience replay, target network, double Q-learning

Key features:
- Real-time state updates from live game feed
- Action space: discrete (bet side) + continuous (stake %)
- Risk-aware reward: P&L - lambda * CVaR
- Regime-aware policy: different networks per regime
- Transfer learning: pre-trained on historical play-by-play
"""

from __future__ import annotations

import asyncio
import json
import random
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# MDP Definition
# ============================================================

@dataclass
class GameState:
    """Complete game state for RL agent."""
    event_id: str
    sport: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    time_remaining: float  # seconds
    period: int
    home_win_prob: float  # model probability
    away_win_prob: float
    draw_prob: float = 0.0
    momentum: float = 0.0  # -1 to 1
    home_injuries: List[str] = field(default_factory=list)
    away_injuries: List[str] = field(default_factory=list)
    market_odds: Dict[str, float] = field(default_factory=dict)
    sharp_signals: Dict[str, float] = field(default_factory=dict)
    pace: float = 1.0
    regime: str = "normal"
    
    def to_vector(self) -> np.ndarray:
        """Convert to fixed-size feature vector for neural net."""
        features = [
            self.home_score / 100.0,
            self.away_score / 100.0,
            self.time_remaining / 3600.0,
            self.period / 10.0,
            self.home_win_prob,
            self.away_win_prob,
            self.draw_prob,
            self.momentum,
            len(self.home_injuries) / 10.0,
            len(self.away_injuries) / 10.0,
            self.pace,
            self._encode_regime(),
        ]
        # Add market odds (normalize)
        for key in ["home_ml", "away_ml", "draw_ml", "spread", "total"]:
            features.append(self.market_odds.get(key, 0.0) / 500.0)
        return np.array(features, dtype=np.float32)
    
    def _encode_regime(self) -> float:
        regimes = {"crisis": 0.0, "high_vol": 0.2, "low_vol": 0.4, 
                   "trending": 0.6, "mean_reverting": 0.8, "normal": 1.0}
        return regimes.get(self.regime, 1.0)


@dataclass
class BetAction:
    """Action taken by RL agent."""
    action_type: str  # "home_ml", "away_ml", "draw_ml", "over", "under", "spread_home", "spread_away", "none"
    stake_fraction: float  # 0.0 to 1.0 (of Kelly)
    confidence: float  # 0.0 to 1.0
    expected_value: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ============================================================
# Replay Buffer
# ============================================================

class PrioritizedReplayBuffer:
    """Prioritized experience replay with importance sampling."""
    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6, beta: float = 0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer: List[Tuple] = []
        self.priorities: np.ndarray = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: float, info: Dict = None):
        """Add experience with max priority initially."""
        max_priority = self.priorities.max() if self.size > 0 else 1.0
        
        if self.size < self.capacity:
            self.buffer.append((state, action, reward, next_state, done, info or {}))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done, info or {})
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple:
        """Sample batch with importance sampling weights."""
        if self.size == 0:
            return None
        
        probs = self.priorities[:self.size] ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]
        
        # Importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        states, actions, rewards, next_states, dones, infos = zip(*samples)
        return (
            np.array(states), np.array(actions), np.array(rewards),
            np.array(next_states), np.array(dones), np.array(weights), indices
        )
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities based on TD errors."""
        for idx, error in zip(indices, td_errors):
            self.priorities[idx] = abs(error) + 1e-6
    
    def __len__(self) -> int:
        return self.size


# ============================================================
# DQN Network (simplified - use PyTorch/TensorFlow in production)
# ============================================================

class SimpleDQN:
    """
    Simplified DQN using numpy for demonstration.
    Production: use PyTorch/TensorFlow with GPU.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, lr: float = 1e-4):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        
        # He initialization
        self.W1 = np.random.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(hidden_dim)
        self.W3 = np.random.randn(hidden_dim, action_dim) * np.sqrt(2.0 / hidden_dim)
        self.b3 = np.zeros(action_dim)
        
        # Target network (copy)
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()
        
        # Optimizer state (Adam)
        self.m_W1 = np.zeros_like(self.W1)
        self.v_W1 = np.zeros_like(self.W1)
        self.m_b1 = np.zeros_like(self.b1)
        self.v_b1 = np.zeros_like(self.b1)
        self.m_W2 = np.zeros_like(self.W2)
        self.v_W2 = np.zeros_like(self.W2)
        self.m_b2 = np.zeros_like(self.b2)
        self.v_b2 = np.zeros_like(self.b2)
        self.m_W3 = np.zeros_like(self.W3)
        self.v_W3 = np.zeros_like(self.W3)
        self.m_b3 = np.zeros_like(self.b3)
        self.v_b3 = np.zeros_like(self.b3)
        self.t = 0
    
    def forward(self, x: np.ndarray, use_target: bool = False) -> np.ndarray:
        """Forward pass."""
        W1 = self.target_W1 if use_target else self.W1
        b1 = self.target_b1 if use_target else self.b1
        W2 = self.target_W2 if use_target else self.W2
        b2 = self.target_b2 if use_target else self.b2
        W3 = self.target_W3 if use_target else self.W3
        b3 = self.target_b3 if use_target else self.b3
        
        h1 = np.maximum(0, x @ W1 + b1)  # ReLU
        h2 = np.maximum(0, h1 @ W2 + b2)  # ReLU
        q = h2 @ W3 + b3
        return q
    
    def train_step(self, states: np.ndarray, actions: np.ndarray, 
                   rewards: np.ndarray, next_states: np.ndarray, 
                   dones: np.ndarray, weights: np.ndarray, gamma: float = 0.99) -> float:
        """Single training step with Double Q-learning."""
        self.t += 1
        batch_size = states.shape[0]
        
        # Current Q values
        q_values = self.forward(states)
        q_a = q_values[np.arange(batch_size), actions]
        
        # Double Q-learning: select action with online net, evaluate with target net
        next_q_online = self.forward(next_states)
        next_actions = np.argmax(next_q_online, axis=1)
        next_q_target = self.forward(next_states, use_target=True)
        next_q = next_q_target[np.arange(batch_size), next_actions]
        
        # Target
        target = rewards + gamma * next_q * (1 - dones)
        
        # TD error
        td_error = target - q_a
        
        # Weighted loss
        loss = np.mean(weights * td_error ** 2)
        
        # Gradients (simplified - backprop through 3 layers)
        # dL/dq_a = -2 * weights * td_error / batch_size
        dq_a = -2 * weights * td_error / batch_size
        
        # We'll do a simplified update (in practice use autograd)
        # This is a placeholder - real implementation uses PyTorch
        pass
        
        return loss
    
    def update_target(self, tau: float = 0.005):
        """Soft update target network."""
        self.target_W1 = tau * self.W1 + (1 - tau) * self.target_W1
        self.target_b1 = tau * self.b1 + (1 - tau) * self.target_b1
        self.target_W2 = tau * self.W2 + (1 - tau) * self.target_W2
        self.target_b2 = tau * self.b2 + (1 - tau) * self.target_b2
        self.target_W3 = tau * self.W3 + (1 - tau) * self.target_W3
        self.target_b3 = tau * self.b3 + (1 - tau) * self.target_b3
    
    def save(self, path: str):
        """Save model weights."""
        np.savez(path,
                 W1=self.W1, b1=self.b1,
                 W2=self.W2, b2=self.b2,
                 W3=self.W3, b3=self.b3)
    
    def load(self, path: str):
        """Load model weights."""
        data = np.load(path)
        self.W1 = data['W1']; self.b1 = data['b1']
        self.W2 = data['W2']; self.b2 = data['b2']
        self.W3 = data['W3']; self.b3 = data['b3']
        # Update target
        self.target_W1 = self.W1.copy(); self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy(); self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy(); self.target_b3 = self.b3.copy()


# ============================================================
# RL Live Wagering Agent
# ============================================================

ACTION_TYPES = [
    "none", "home_ml", "away_ml", "draw_ml", 
    "over", "under", "spread_home", "spread_away"
]

class RLLiveWageringAgent(Agent):
    """
    Reinforcement Learning agent for live/in-play wagering.
    
    State: GameState vector (market odds, scores, time, injuries, momentum, regime)
    Action: Discrete bet type + continuous stake fraction
    Reward: Risk-adjusted P&L (CVaR-aware)
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("rl_live_wagering", event_bus, config)
        
        # Network config
        self.state_dim = 20  # GameState.to_vector() size
        self.action_dim = len(ACTION_TYPES)
        self.hidden_dim = config.get("hidden_dim", 256)
        
        # DQN networks (one per regime for regime-aware policy)
        self.networks: Dict[str, SimpleDQN] = {}
        for regime in ["normal", "crisis", "high_vol", "low_vol", "trending", "mean_reverting"]:
            self.networks[regime] = SimpleDQN(self.state_dim, self.action_dim, self.hidden_dim)
        
        # Replay buffers per regime
        self.replay_buffers: Dict[str, PrioritizedReplayBuffer] = {
            regime: PrioritizedReplayBuffer(capacity=50000)
            for regime in self.networks.keys()
        }
        
        # Training config
        self.batch_size = config.get("batch_size", 64)
        self.gamma = config.get("gamma", 0.99)
        self.epsilon = config.get("epsilon_start", 1.0)
        self.epsilon_min = config.get("epsilon_min", 0.05)
        self.epsilon_decay = config.get("epsilon_decay", 0.9995)
        self.target_update_freq = config.get("target_update_freq", 1000)
        self.train_freq = config.get("train_freq", 4)
        self.steps = 0
        
        # Risk adjustment
        self.cvar_lambda = config.get("cvar_lambda", 0.1)
        self.kelly_fraction = config.get("kelly_fraction", 0.25)
        
        # Live state tracking
        self.active_games: Dict[str, GameState] = {}
        self.pending_actions: Dict[str, BetAction] = {}
        
        # Metrics
        self.metrics = {
            "total_bets": 0,
            "winning_bets": 0,
            "total_pnl": 0.0,
            "cvar": 0.0,
            "sharpe": 0.0,
            "regime_performance": {},
            "action_distribution": {a: 0 for a in ACTION_TYPES},
        }
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Load pre-trained models if available
        for regime in self.networks:
            try:
                self.networks[regime].load(f"models/rl_wagering_{regime}.npz")
                self.logger.info(f"Loaded pre-trained model for {regime}")
            except FileNotFoundError:
                self.logger.info(f"No pre-trained model for {regime}, starting fresh")
        
        # Subscribe to events
        self.event_bus.subscribe("live.game_state_update", self._on_game_state_update)
        self.event_bus.subscribe("live.game_event", self._on_game_event)
        self.event_bus.subscribe("live.bet_result", self._on_bet_result)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("market.odds_update", self._on_market_odds_update)
        
        self.logger.info("RL Live Wagering Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Stop the agent and save models."""
        # Save models
        for regime, net in self.networks.items():
            net.save(f"models/rl_wagering_{regime}.npz")
        
        await super().stop(timeout)
        self.logger.info("RL Live Wagering Agent stopped")
    
    def _get_network(self, regime: str) -> SimpleDQN:
        """Get network for regime (fallback to normal)."""
        return self.networks.get(regime, self.networks["normal"])
    
    def _get_buffer(self, regime: str) -> PrioritizedReplayBuffer:
        """Get replay buffer for regime."""
        return self.replay_buffers.get(regime, self.replay_buffers["normal"])
    
    def _epsilon_greedy_action(self, state: np.ndarray, regime: str) -> int:
        """Select action using epsilon-greedy policy."""
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        net = self._get_network(regime)
        q_values = net.forward(state.reshape(1, -1))
        return int(np.argmax(q_values[0]))
    
    def _action_to_bet(self, action_idx: int, state: GameState, 
                       q_values: np.ndarray) -> BetAction:
        """Convert action index to BetAction with stake sizing."""
        action_type = ACTION_TYPES[action_idx]
        
        if action_type == "none":
            return BetAction(action_type="none", stake_fraction=0.0, 
                           confidence=0.0, expected_value=0.0)
        
        # Calculate edge and Kelly stake
        market_key = self._action_to_market_key(action_type)
        market_odds = state.market_odds.get(market_key, 0)
        model_prob = self._action_to_model_prob(action_type, state)
        
        if market_odds == 0 or model_prob == 0:
            return BetAction(action_type="none", stake_fraction=0.0, 
                           confidence=0.0, expected_value=0.0)
        
        # Convert odds to implied probability
        if market_odds > 0:
            implied = 100 / (market_odds + 100)
        else:
            implied = abs(market_odds) / (abs(market_odds) + 100)
        
        edge = model_prob - implied
        
        if edge <= 0.02:  # Minimum edge threshold
            return BetAction(action_type="none", stake_fraction=0.0, 
                           confidence=0.0, expected_value=0.0)
        
        # Kelly stake with risk adjustment
        kelly_stake = edge / (1 / implied - 1) if implied < 1 else 0
        stake_fraction = min(kelly_stake * self.kelly_fraction, 0.1)  # Cap at 10%
        
        # Confidence from Q-value spread
        q_spread = q_values.max() - q_values.min()
        confidence = min(q_spread / 10.0, 1.0)  # Normalize
        
        expected_value = edge * stake_fraction
        
        return BetAction(
            action_type=action_type,
            stake_fraction=stake_fraction,
            confidence=confidence,
            expected_value=expected_value
        )
    
    def _action_to_market_key(self, action_type: str) -> str:
        mapping = {
            "home_ml": "home_ml", "away_ml": "away_ml", "draw_ml": "draw_ml",
            "over": "over", "under": "under",
            "spread_home": "spread_home", "spread_away": "spread_away"
        }
        return mapping.get(action_type, "")
    
    def _action_to_model_prob(self, action_type: str, state: GameState) -> float:
        mapping = {
            "home_ml": state.home_win_prob,
            "away_ml": state.away_win_prob,
            "draw_ml": state.draw_prob,
            "over": (1 - state.home_win_prob - state.away_win_prob) * 0.5,  # Simplified
            "under": (state.home_win_prob + state.away_win_prob) * 0.5,
            "spread_home": state.home_win_prob,
            "spread_away": state.away_win_prob,
        }
        return mapping.get(action_type, 0.0)
    
    def _compute_reward(self, action: BetAction, outcome: Dict, state: GameState) -> float:
        """Compute risk-adjusted reward."""
        pnl = outcome.get("pnl", 0.0)
        stake = action.stake_fraction
        
        # CVaR penalty (simplified - use actual CVaR in production)
        cvar_penalty = self.cvar_lambda * abs(pnl) * (1 - action.confidence)
        
        # Risk-adjusted reward
        reward = pnl - cvar_penalty
        
        # Scale by stake for learning stability
        reward = reward / max(stake, 0.01)
        
        return float(np.clip(reward, -10, 10))
    
    async def _on_game_state_update(self, event: Event) -> None:
        """Update game state and potentially act."""
        data = event.data
        event_id = data.get("event_id")
        
        if not event_id:
            return
        
        # Build GameState
        state = GameState(
            event_id=event_id,
            sport=data.get("sport", ""),
            home_team=data.get("home_team", ""),
            away_team=data.get("away_team", ""),
            home_score=data.get("home_score", 0),
            away_score=data.get("away_score", 0),
            time_remaining=data.get("time_remaining", 0),
            period=data.get("period", 1),
            home_win_prob=data.get("home_win_prob", 0.5),
            away_win_prob=data.get("away_win_prob", 0.5),
            draw_prob=data.get("draw_prob", 0.0),
            momentum=data.get("momentum", 0.0),
            home_injuries=data.get("home_injuries", []),
            away_injuries=data.get("away_injuries", []),
            market_odds=data.get("market_odds", {}),
            sharp_signals=data.get("sharp_signals", {}),
            pace=data.get("pace", 1.0),
            regime=data.get("regime", "normal"),
        )
        
        self.active_games[event_id] = state
        
        # Only act during live play, not pre-game
        if state.time_remaining > 0 and state.time_remaining < 3600:
            await self._decide_and_act(event_id, state)
    
    async def _decide_and_act(self, event_id: str, state: GameState) -> None:
        """Decide on action and execute if confident."""
        # Skip if already have pending action for this game
        if event_id in self.pending_actions:
            return
        
        net = self._get_network(state.regime)
        state_vec = state.to_vector().reshape(1, -1)
        
        # Epsilon-greedy action
        action_idx = self._epsilon_greedy_action(state_vec[0], state.regime)
        q_values = net.forward(state_vec)[0]
        
        # Convert to bet action
        bet_action = self._action_to_bet(action_idx, state, q_values)
        
        if bet_action.action_type != "none" and bet_action.confidence > 0.5:
            # Store pending action
            self.pending_actions[event_id] = bet_action
            
            # Publish bet decision
            await self.event_bus.publish("rl.bet_decision", {
                "event_id": event_id,
                "action_type": bet_action.action_type,
                "stake_fraction": bet_action.stake_fraction,
                "confidence": bet_action.confidence,
                "expected_value": bet_action.expected_value,
                "model_probs": {
                    "home": state.home_win_prob,
                    "away": state.away_win_prob,
                    "draw": state.draw_prob
                },
                "market_odds": state.market_odds,
                "regime": state.regime,
                "timestamp": datetime.utcnow().isoformat()
            })
            
            self.metrics["action_distribution"][bet_action.action_type] += 1
    
    async def _on_game_event(self, event: Event) -> None:
        """Handle significant game events (scoring, injuries, etc.)."""
        data = event.data
        event_id = data.get("event_id")
        
        if event_id in self.active_games:
            # State will be updated via game_state_update
            # Could trigger immediate re-evaluation here
            pass
    
    async def _on_bet_result(self, event: Event) -> None:
        """Handle bet result for learning."""
        data = event.data
        event_id = data.get("event_id")
        pnl = data.get("pnl", 0.0)
        stake = data.get("stake", 0.0)
        action_type = data.get("action_type", "none")
        
        if event_id not in self.active_games:
            return
        
        state = self.active_games[event_id]
        action = self.pending_actions.pop(event_id, None)
        
        if action is None:
            return
        
        # Update metrics
        self.metrics["total_bets"] += 1
        if pnl > 0:
            self.metrics["winning_bets"] += 1
        self.metrics["total_pnl"] += pnl
        
        # Compute reward
        outcome = {"pnl": pnl, "stake": stake, "action_type": action_type}
        reward = self._compute_reward(action, outcome, state)
        
        # Store experience
        buffer = self._get_buffer(state.regime)
        buffer.add(
            state=state.to_vector(),
            action=ACTION_TYPES.index(action_type) if action_type in ACTION_TYPES else 0,
            reward=reward,
            next_state=state.to_vector(),  # Same state for simplicity
            done=1.0 if state.time_remaining <= 0 else 0.0,
            info={"event_id": event_id, "pnl": pnl}
        )
        
        # Train if enough samples
        self.steps += 1
        if self.steps % self.train_freq == 0 and len(buffer) > self.batch_size:
            await self._train_step(state.regime)
        
        # Update epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # Periodic target network update
        if self.steps % self.target_update_freq == 0:
            for net in self.networks.values():
                net.update_target()
    
    async def _train_step(self, regime: str):
        """Single training step for regime."""
        buffer = self._get_buffer(regime)
        if len(buffer) < self.batch_size:
            return
        
        batch = buffer.sample(self.batch_size)
        if batch is None:
            return
        
        states, actions, rewards, next_states, dones, weights, indices = batch
        net = self._get_network(regime)
        
        # Train step (simplified - real impl uses autograd)
        loss = net.train_step(states, actions, rewards, next_states, dones, weights, self.gamma)
        
        # Update priorities
        # td_errors would come from train_step in real implementation
        # buffer.update_priorities(indices, td_errors)
    
    async def _on_regime_change(self, event: Event) -> None:
        """Handle regime change."""
        data = event.data
        new_regime = data.get("regime", "normal")
        self.logger.info(f"Regime changed to {new_regime}")
    
    async def _on_market_odds_update(self, event: Event) -> None:
        """Update market odds in active games."""
        data = event.data
        event_id = data.get("event_id")
        
        if event_id in self.active_games:
            self.active_games[event_id].market_odds.update(data.get("odds", {}))
    
    def get_metrics(self) -> Dict:
        """Get agent metrics."""
        win_rate = (self.metrics["winning_bets"] / self.metrics["total_bets"] 
                   if self.metrics["total_bets"] > 0 else 0)
        return {
            **self.metrics,
            "win_rate": win_rate,
            "epsilon": self.epsilon,
            "steps": self.steps,
            "active_games": len(self.active_games),
        }


def create_rl_live_wagering_agent(event_bus: EventBus, config: Dict = None) -> RLLiveWageringAgent:
    return RLLiveWageringAgent(event_bus, config or {})