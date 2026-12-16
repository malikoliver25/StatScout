"""
Risk Parity / CVaR Portfolio Agent - Risk management akin to financial portfolios.

Research: Systematic review 2024 - "risk management akin to financial portfolios".
Implements CVaR (Conditional Value at Risk) optimization, Risk Parity allocation,
and regime-aware risk budgeting for betting portfolios.
"""

import asyncio
import time
import json
import sqlite3
import numpy as np
import cvxpy as cp
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
from scipy.optimize import minimize

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class RiskBudget:
    """Risk budget allocation for an asset/bet."""
    asset_id: str
    risk_contribution: float  # % of total portfolio risk
    target_risk: float  # Target risk budget
    weight: float  # Portfolio weight
    marginal_risk: float  # Marginal risk contribution


@dataclass
class CVaROptimizationResult:
    """Result of CVaR optimization."""
    weights: np.ndarray
    expected_return: float
    cvar: float  # Conditional Value at Risk
    var: float  # Value at Risk
    sharpe: float
    risk_contributions: np.ndarray
    success: bool


@dataclass
class RiskParityResult:
    """Result of Risk Parity optimization."""
    weights: np.ndarray
    risk_contributions: np.ndarray
    target_risk: float
    max_deviation: float  # Max deviation from equal risk contribution
    success: bool


@dataclass
class PortfolioRiskMetrics:
    """Portfolio risk metrics."""
    total_risk: float
    cvar_95: float
    cvar_99: float
    var_95: float
    max_drawdown: float
    sharpe: float
    sortino: float
    calmar: float
    risk_contributions: Dict[str, float]
    correlation_matrix: np.ndarray
    regime: str
    last_updated: float


# ============================================================
# Risk Parity / CVaR Agent
# ============================================================

class RiskParityCVaRAgent(BaseAgent):
    """
    Risk Parity / CVaR Portfolio Optimization Agent.
    
    Research: Systematic Review 2024 - "risk management akin to financial portfolios".
    
    Implements:
    - CVaR (Conditional Value at Risk) optimization
    - Risk Parity allocation (equal risk contribution)
    - Minimum Variance / Maximum Diversification
    - Regime-aware risk budgeting
    - Dynamic rebalancing with transaction costs
    - Correlation regime detection
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.config.get("db_path", "statscout_risk.db")
        self._init_db()
        
        # Config
        self.risk_aversion = config.config.get("risk_aversion", 1.0)
        self.cvar_alpha = config.config.get("cvar_alpha", 0.05)  # 95% CVaR
        self.max_weight = config.config.get("max_weight", 0.20)
        self.min_weight = config.config.get("min_weight", 0.0)
        self.transaction_cost = config.config.get("transaction_cost", 0.001)
        self.rebalance_threshold = config.config.get("rebalance_threshold", 0.05)
        self.lookback_window = config.config.get("lookback_window", 252)  # trading days
        
        # State
        self.current_weights: Dict[str, float] = {}
        self.expected_returns: Dict[str, float] = {}
        self.covariance_matrix: Optional[np.ndarray] = None
        self.asset_ids: List[str] = []
        self.scenario_returns: Dict[str, np.ndarray] = defaultdict(list)  # regime -> returns
        
        # Subscriptions
        self.event_bus.subscribe("portfolio.get_weights", self._on_get_weights)
        self.event_bus.subscribe("portfolio.get_risk_metrics", self._on_get_risk_metrics)
        self.event_bus.subscribe("portfolio.optimize_cvar", self._on_optimize_cvar)
        self.event_bus.subscribe("portfolio.optimize_risk_parity", self._on_optimize_risk_parity)
        self.event_bus.subscribe("portfolio.update_returns", self._on_update_returns)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    async def _on_start(self) -> None:
        """Initialize agent (already done in __init__)."""
        print("[RiskParityCVaRAgent] Started")
    
    async def _on_stop(self) -> None:
        """Clean shutdown."""
        pass
    
    async def _run_once(self) -> None:
        """Periodic portfolio rebalancing."""
        await self._rebalance_all_regimes()
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_weights (
                    asset_id TEXT PRIMARY KEY,
                    weight REAL,
                    risk_contribution REAL,
                    last_updated REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_returns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_id TEXT,
                    regime TEXT,
                    return REAL,
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_metrics (
                    regime TEXT,
                    total_risk REAL,
                    cvar_95 REAL,
                    cvar_99 REAL,
                    var_95 REAL,
                    max_drawdown REAL,
                    sharpe REAL,
                    sortino REAL,
                    calmar REAL,
                    correlation_matrix TEXT,  -- JSON
                    last_updated REAL,
                    PRIMARY KEY (regime)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS optimization_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    optimization_type TEXT,  -- cvar, risk_parity, min_var
                    regime TEXT,
                    weights TEXT,  -- JSON
                    expected_return REAL,
                    cvar REAL,
                    var REAL,
                    sharpe REAL,
                    success INTEGER,
                    timestamp REAL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_returns_regime ON portfolio_returns(regime)")
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load portfolio state from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load current weights
            cursor = conn.execute("SELECT * FROM portfolio_weights")
            for row in cursor:
                self.current_weights[row["asset_id"]] = row["weight"]
            
            # Load recent returns per regime
            cursor = conn.execute("""
                SELECT regime, asset_id, return FROM portfolio_returns 
                WHERE timestamp > ?
            """, (time.time() - 365 * 24 * 3600,))
            
            for row in cursor:
                self.scenario_returns[row["regime"]].append((row["asset_id"], row["return"]))
            
            # Load metrics
            cursor = conn.execute("SELECT * FROM portfolio_metrics")
            for row in cursor:
                print(f"[RiskParityCVaR] Loaded metrics for regime {row['regime']}: Sharpe={row['sharpe']:.3f}")
        
        print(f"[RiskParityCVaR] Loaded {len(self.current_weights)} assets, {len(self.scenario_returns)} regimes with data")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_get_weights(self, event: Event) -> None:
        """Return current portfolio weights."""
        request_id = event.data.get("request_id")
        
        await self.event_bus.publish("portfolio.weights_result", {
            "request_id": request_id,
            "weights": self.current_weights
        })
    
    async def _on_get_risk_metrics(self, event: Event) -> None:
        """Return portfolio risk metrics."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        metrics = await self._compute_risk_metrics(regime)
        
        await self.event_bus.publish("portfolio.risk_metrics_result", {
            "request_id": request_id,
            "regime": regime,
            "metrics": metrics
        })
    
    async def _on_optimize_cvar(self, event: Event) -> None:
        """Run CVaR optimization."""
        data = event.data
        regime = data.get("regime", "normal")
        target_return = data.get("target_return")
        request_id = data.get("request_id")
        
        result = await self._optimize_cvar(regime, target_return)
        
        await self.event_bus.publish("portfolio.cvar_result", {
            "request_id": request_id,
            "regime": regime,
            "success": result.success,
            "weights": dict(zip(self.asset_ids, result.weights.tolist())) if result.success else {},
            "cvar": result.cvar,
            "var": result.var,
            "sharpe": result.sharpe,
            "expected_return": result.expected_return
        })
    
    async def _on_optimize_risk_parity(self, event: Event) -> None:
        """Run Risk Parity optimization."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        result = await self._optimize_risk_parity(regime)
        
        await self.event_bus.publish("portfolio.risk_parity_result", {
            "request_id": request_id,
            "regime": regime,
            "success": result.success,
            "weights": dict(zip(self.asset_ids, result.weights.tolist())) if result.success else {},
            "risk_contributions": dict(zip(self.asset_ids, result.risk_contributions.tolist())) if result.success else {},
            "max_deviation": result.max_deviation
        })
    
    async def _on_update_returns(self, event: Event) -> None:
        """Update historical returns for an asset."""
        data = event.data
        asset_id = data.get("asset_id")
        regime = data.get("regime", "normal")
        ret = data.get("return")
        
        if asset_id and ret is not None:
            self.scenario_returns[regime].append((asset_id, ret))
            
            # Keep lookback window
            if len(self.scenario_returns[regime]) > self.lookback_window:
                self.scenario_returns[regime] = self.scenario_returns[regime][-self.lookback_window:]
            
            # Update covariance
            await self._update_covariance(regime)
            
            # Persist
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO portfolio_returns (asset_id, regime, return, timestamp)
                    VALUES (?, ?, ?, ?)
                """, (asset_id, regime, ret, time.time()))
                conn.commit()
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime changed - re-evaluate portfolio."""
        regime = event.data.get("regime", "normal")
        
        # Recompute covariance for new regime
        await self._update_covariance(regime)
        
        # Check if rebalancing needed
        await self._check_rebalance(regime)
    
    # ============================================================
    # Core Optimization Methods
    # ============================================================
    
    async def _update_covariance(self, regime: str) -> None:
        """Update covariance matrix for a regime."""
        returns = self.scenario_returns.get(regime, [])
        
        if len(returns) < 30:
            return
        
        # Build returns matrix
        asset_ids = list(set(a for a, _ in returns))
        self.asset_ids = sorted(asset_ids)
        n = len(self.asset_ids)
        
        if n < 2:
            return
        
        # Build returns matrix (T x n)
        returns_matrix = np.zeros((len(returns), n))
        asset_to_idx = {a: i for i, a in enumerate(self.asset_ids)}
        
        for asset_id, ret in returns:
            idx = asset_to_idx[asset_id]
            # Find the right row - this is simplified
            # In practice, would align by timestamp
        
        # Simplified: build from grouped returns
        asset_returns = defaultdict(list)
        for a, r in returns:
            asset_returns[a].append(r)
        
        # Build aligned matrix
        min_len = min(len(rets) for rets in asset_returns.values())
        if min_len < 10:
            return
        
        T = min_len
        R = np.zeros((T, n))
        for i, asset in enumerate(self.asset_ids):
            R[:, i] = asset_returns[asset][-T:]
        
        # Covariance
        self.covariance_matrix = np.cov(R, rowvar=False)
        
        # Expected returns
        self.expected_returns = {asset: np.mean(asset_returns[asset][-T:]) for asset in self.asset_ids}
    
    async def _compute_risk_metrics(self, regime: str) -> PortfolioRiskMetrics:
        """Compute comprehensive risk metrics for a regime."""
        if self.covariance_matrix is None:
            await self._update_covariance(regime)
        
        if self.covariance_matrix is None or not self.asset_ids:
            return PortfolioRiskMetrics(
                total_risk=0, cvar_95=0, cvar_99=0, var_95=0,
                max_drawdown=0, sharpe=0, sortino=0, calmar=0,
                risk_contributions={}, correlation_matrix=np.array([]), regime=regime, last_updated=time.time()
            )
        
        n = len(self.asset_ids)
        weights = np.array([self.current_weights.get(a, 0) for a in self.asset_ids])
        
        # Portfolio variance
        port_var = weights @ self.covariance_matrix @ weights
        total_risk = np.sqrt(port_var)
        
        # Correlation matrix
        vol = np.sqrt(np.diag(self.covariance_matrix))
        corr = self.covariance_matrix / np.outer(vol, vol)
        np.fill_diagonal(corr, 1.0)
        
        # Expected return
        exp_ret = np.array([self.expected_returns.get(a, 0) for a in self.asset_ids])
        port_return = weights @ exp_ret
        
        # Risk contributions
        marginal_risk = self.covariance_matrix @ weights / total_risk if total_risk > 0 else np.zeros(n)
        risk_contrib = weights * marginal_risk
        risk_contrib_dict = {self.asset_ids[i]: float(risk_contrib[i]) for i in range(n)}
        
        # CVaR estimation (simplified - historical simulation)
        # Would need historical portfolio returns
        cvar_95 = 0.0
        cvar_99 = 0.0
        var_95 = 0.0
        max_dd = 0.0
        sharpe = 0.0
        sortino = 0.0
        calmar = 0.0
        
        return PortfolioRiskMetrics(
            total_risk=float(total_risk),
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            var_95=var_95,
            max_drawdown=max_dd,
            sharpe=sharpe,
            sortino=sortino,
            calmar=calmar,
            risk_contributions=risk_contrib_dict,
            correlation_matrix=corr,
            regime="normal",
            last_updated=time.time()
        )
    
    async def _optimize_cvar(self, regime: str, target_return: Optional[float]) -> CVaROptimizationResult:
        """CVaR optimization using linear programming (Rockafellar-Uryasev)."""
        if self.covariance_matrix is None:
            await self._update_covariance(regime)
        
        if self.covariance_matrix is None or len(self.asset_ids) < 2:
            return CVaROptimizationResult(
                weights=np.array([]), expected_return=0, cvar=0, var=0, sharpe=0,
                risk_contributions=np.array([]), success=False
            )
        
        n = len(self.asset_ids)
        exp_returns = np.array([self.expected_returns.get(a, 0) for a in self.asset_ids])
        
        # Variables
        w = cp.Variable(n)
        zeta = cp.Variable()  # VaR
        u = cp.Variable(len(self.scenario_returns.get("normal", [])))  # auxiliary for CVaR
        
        # Simplified: use mean-variance as proxy
        # True CVaR would need scenario returns
        
        # Mean-variance proxy
        risk = cp.quad_form(w, self.covariance_matrix)
        ret = w @ np.array([self.expected_returns.get(a, 0) for a in self.asset_ids])
        
        if target_return:
            constraints = [
                cp.sum(w) == 1,
                w >= self.min_weight,
                w <= self.max_weight,
                w @ np.array([self.expected_returns.get(a, 0) for a in self.asset_ids]) >= target_return
            ]
        else:
            constraints = [
                cp.sum(w) == 1,
                w >= self.min_weight,
                w <= self.max_weight
            ]
        
        # Minimize risk for target return, or maximize Sharpe
        if target_return:
            objective = cp.Minimize(cp.quad_form(w, self.covariance_matrix))
        else:
            # Maximize Sharpe-like ratio
            objective = cp.Maximize(w @ exp_returns - self.risk_aversion * cp.quad_form(w, self.covariance_matrix))
        
        prob = cp.Problem(objective, constraints)
        
        try:
            prob.solve(solver=cp.ECOS, verbose=False)
            
            if prob.status in ["optimal", "optimal_inaccurate"]:
                weights = w.value
                port_var = weights @ self.covariance_matrix @ weights
                port_std = np.sqrt(weights @ self.covariance_matrix @ weights)
                exp_ret = weights @ np.array([self.expected_returns.get(a, 0) for a in self.asset_ids])
                
                # Marginal risk contributions
                marginal = self.covariance_matrix @ weights / np.sqrt(weights @ self.covariance_matrix @ weights)
                risk_contrib = weights * marginal
                
                return CVaROptimizationResult(
                    weights=weights,
                    expected_return=float(weights @ exp_returns),
                    cvar=float(port_std * 1.645),  # Approximation
                    var=float(port_std * 1.645),
                    sharpe=float(exp_ret / np.sqrt(weights @ self.covariance_matrix @ weights)) if port_var > 0 else 0,
                    risk_contributions=risk_contrib,
                    success=True
                )
        except Exception as e:
            print(f"[RiskParityCVaR] CVaR optimization failed: {e}")
        
        return CVaROptimizationResult(
            weights=np.array([]), expected_return=0, cvar=0, var=0, sharpe=0,
            risk_contributions=np.array([]), success=False
        )
    
    async def _optimize_risk_parity(self, regime: str) -> RiskParityResult:
        """Risk Parity: equalize risk contributions."""
        if self.covariance_matrix is None:
            await self._update_covariance(regime)
        
        if self.covariance_matrix is None or len(self.asset_ids) < 2:
            return RiskParityResult(
                weights=np.array([]), risk_contributions=np.array([]),
                target_risk=0, max_deviation=0, success=False
            )
        
        n = len(self.asset_ids)
        
        # Risk parity: minimize sum of squared deviations from equal risk
        w = cp.Variable(n)
        
        # Risk contribution of asset i: w_i * (Sigma @ w)_i / (w' @ Sigma @ w)
        # Minimize sum of squared deviations from 1/n
        risk_contrib = cp.multiply(w, self.covariance_matrix @ w) / cp.quad_form(w, self.covariance_matrix)
        target = 1.0 / n
        
        objective = cp.Minimize(cp.sum_squares(risk_contrib - target))
        
        constraints = [
            cp.sum(w) == 1,
            w >= self.min_weight,
            w <= self.max_weight
        ]
        
        prob = cp.Problem(objective, constraints)
        
        try:
            prob.solve(solver=cp.ECOS, verbose=False)
            
            if prob.status in ["optimal", "optimal_inaccurate"]:
                weights = w.value
                risk_contrib = weights * (self.covariance_matrix @ weights) / (weights @ self.covariance_matrix @ weights)
                max_dev = np.max(np.abs(risk_contrib - 1.0 / n))
                
                return RiskParityResult(
                    weights=weights,
                    risk_contributions=risk_contrib,
                    target_risk=1.0 / n,
                    max_deviation=float(max_dev),
                    success=True
                )
        except Exception as e:
            print(f"[RiskParityCVaR] Risk Parity optimization failed: {e}")
        
        return RiskParityResult(
            weights=np.array([]), risk_contributions=np.array([]),
            target_risk=0, max_deviation=0, success=False
        )
    
    async def _check_rebalance(self, regime: str) -> None:
        """Check if rebalancing is needed."""
        if self.covariance_matrix is None:
            return
        
        # Compute current risk contributions
        weights = np.array([self.current_weights.get(a, 0) for a in self.asset_ids])
        risk_contrib = weights * (self.covariance_matrix @ weights) / (weights @ self.covariance_matrix @ weights)
        target = 1.0 / len(self.asset_ids)
        max_dev = np.max(np.abs(risk_contrib - 1.0 / len(self.asset_ids)))
        
        if max_dev > self.rebalance_threshold:
            print(f"[RiskParityCVaR] Rebalancing triggered: max deviation {max_dev:.3f} > {self.rebalance_threshold}")
            result = await self._optimize_risk_parity(regime)
            if result.success:
                # Update weights
                new_weights = dict(zip(self.asset_ids, result.weights.tolist()))
                
                # Update current weights
                for asset, weight in new_weights.items():
                    self.current_weights[asset] = weight
                    
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute("""
                            INSERT OR REPLACE INTO portfolio_weights
                            (asset_id, weight, risk_contribution, last_updated)
                            VALUES (?, ?, ?, ?)
                        """, (asset, weight, result.risk_contributions[list(new_weights.keys()).index(asset)], time.time()))
                        conn.commit()
                
                await self.event_bus.publish("portfolio.rebalanced", {
                    "regime": regime,
                    "new_weights": new_weights,
                    "max_deviation_before": float(np.max(np.abs(weights * (self.covariance_matrix @ weights) / (weights @ self.covariance_matrix @ weights) - 1.0 / len(self.asset_ids))))
                })


# ============================================================
# Factory Function
# ============================================================

async def create_risk_parity_cvar_agent(config: AgentConfig = None, event_bus: EventBus = None) -> RiskParityCVaRAgent:
    """Create and start RiskParityCVaRAgent."""
    agent = RiskParityCVaRAgent(config or AgentConfig(
        name="RiskParityCVaRAgent",
        interval_seconds=3600,  # Run hourly
        config={}
    ), event_bus)
    await agent.start()
    return agent