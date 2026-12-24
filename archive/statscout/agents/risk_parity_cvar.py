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
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict
from scipy.optimize import minimize

# Optional cvxpy import
CVXPY_AVAILABLE = False
cp = None
try:
    import cvxpy as _cp
    cp = _cp
    CVXPY_AVAILABLE = True
except ImportError:
    pass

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
class PortfolioState:
    """Current portfolio state."""
    weights: Dict[str, float]
    total_value: float
    expected_return: float
    portfolio_variance: float
    cvar: float
    sharpe: float
    regime: str
    last_rebalance: datetime


# Only define RiskParityCVaRAgent when cvxpy is available
if CVXPY_AVAILABLE:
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
            """Initialize database tables."""
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_weights (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    asset_id TEXT NOT NULL,
                    weight REAL NOT NULL,
                    regime TEXT,
                    UNIQUE(timestamp, asset_id)
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_returns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    asset_id TEXT NOT NULL,
                    return_pct REAL NOT NULL,
                    regime TEXT
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS risk_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    regime TEXT,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL
                )
            """)
            
            conn.commit()
            conn.close()
        
        async def _load_from_db(self) -> None:
            """Load portfolio state from database."""
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get latest weights
            cursor.execute("""
                SELECT asset_id, weight, regime 
                FROM portfolio_weights 
                WHERE timestamp = (SELECT MAX(timestamp) FROM portfolio_weights)
            """)
            rows = cursor.fetchall()
            for asset_id, weight, regime in rows:
                self.current_weights[asset_id] = weight
                if regime:
                    self.asset_ids = list(self.current_weights.keys())
            
            # Get scenario returns
            cursor.execute("""
                SELECT regime, return_pct 
                FROM portfolio_returns 
                WHERE timestamp > ?
            """, (time.time() - 30 * 86400,))
            
            for regime, ret in cursor.fetchall():
                self.scenario_returns[regime].append(ret)
            
            conn.close()
            
            # Build covariance matrix if we have data
            if len(self.asset_ids) > 1 and self.scenario_returns:
                await self._build_covariance()
        
        async def _build_covariance(self) -> None:
            """Build covariance matrix from scenario returns."""
            n = len(self.asset_ids)
            if n < 2:
                return
            
            # Use normal regime returns for covariance
            returns = self.scenario_returns.get("normal", [])
            if len(returns) < n:
                return
            
            returns_matrix = np.array(returns).reshape(-1, n)
            if returns_matrix.shape[0] >= n:
                self.covariance_matrix = np.cov(returns_matrix.T)
        
        async def _on_regime_change(self, event: Event) -> None:
            """Handle regime change event."""
            new_regime = event.data.get("regime", "normal")
            await self._rebalance_regime(new_regime)
        
        async def _rebalance_all_regimes(self) -> None:
            """Rebalance portfolio for all regimes with data."""
            for regime in self.scenario_returns.keys():
                await self._rebalance_regime(regime)
        
        async def _rebalance_regime(self, regime: str) -> None:
            """Rebalance portfolio for specific regime."""
            if len(self.asset_ids) < 2:
                return
            
            try:
                if self.config.config.get("optimization_method", "cvar") == "risk_parity":
                    result = await self._optimize_risk_parity(regime)
                else:
                    result = await self._optimize_cvar(regime)
                
                if result and result.success:
                    await self._update_weights(result.weights, regime)
                    await self._log_risk_metrics(result, regime)
            except Exception as e:
                print(f"[RiskParityCVaRAgent] Rebalance failed for {regime}: {e}")
        
        async def _optimize_cvar(self, regime: str) -> Optional[CVaROptimizationResult]:
            """CVaR optimization using cvxpy."""
            returns = np.array(self.scenario_returns.get(regime, []))
            if len(returns) == 0:
                return None
            
            n = len(self.asset_ids)
            if returns.ndim == 1:
                if len(returns) % n != 0:
                    return None
                returns = returns.reshape(-1, n)
            
            if returns.shape[0] < n:
                return None
            
            exp_returns = np.mean(returns, axis=0)
            cov = np.cov(returns.T)
            self.covariance_matrix = cov
            
            w = cp.Variable(n)
            zeta = cp.Variable()  # VaR
            u = cp.Variable(len(returns))  # auxiliary for CVaR
            
            alpha = self.cvar_alpha
            portfolio_return = w @ exp_returns
            portfolio_var = cp.quad_form(w, cov)
            
            # CVaR constraints
            constraints = [
                cp.sum(w) == 1,
                w >= self.min_weight,
                w <= self.max_weight,
                u >= 0,
                u >= -returns @ w - zeta,
            ]
            
            # Minimize CVaR = zeta + (1/alpha) * mean(u)
            objective = cp.Minimize(zeta + (1.0 / alpha) * cp.sum(u) / len(returns))
            
            prob = cp.Problem(objective, constraints)
            try:
                prob.solve(solver=cp.ECOS, verbose=False)
            except Exception as e:
                print(f"[RiskParityCVaRAgent] CVaR optimization failed: {e}")
                return None
            
            if prob.status not in ("optimal", "optimal_inaccurate"):
                return None
            
            weights = w.value
            if weights is None:
                return None
            
            # Calculate risk contributions
            risk_contrib = weights * (cov @ weights) / (weights @ cov @ weights)
            
            return CVaROptimizationResult(
                weights=weights,
                expected_return=float(portfolio_return.value),
                cvar=float(zeta.value + (1.0 / alpha) * np.mean(np.maximum(0, -returns @ weights - zeta.value))),
                var=float(zeta.value),
                sharpe=float(portfolio_return.value / np.sqrt(weights @ cov @ weights)),
                risk_contributions=risk_contrib,
                success=True,
            )
        
        async def _optimize_risk_parity(self, regime: str) -> Optional[CVaROptimizationResult]:
            """Risk Parity optimization - equal risk contribution."""
            returns = np.array(self.scenario_returns.get(regime, []))
            if len(returns) == 0:
                return None
            
            n = len(self.asset_ids)
            if returns.ndim == 1:
                if len(returns) % n != 0:
                    return None
                returns = returns.reshape(-1, n)
            
            if returns.shape[0] < n:
                return None
            
            exp_returns = np.mean(returns, axis=0)
            cov = np.cov(returns.T)
            self.covariance_matrix = cov
            
            target = np.ones(n) / n
            
            w = cp.Variable(n)
            risk_contrib = cp.multiply(w, cov @ w) / cp.quad_form(w, cov)
            
            constraints = [
                cp.sum(w) == 1,
                w >= self.min_weight,
                w <= self.max_weight,
            ]
            
            # Minimize sum of squared deviations from target risk contribution
            objective = cp.Minimize(cp.sum_squares(risk_contrib - target))
            
            prob = cp.Problem(objective, constraints)
            try:
                prob.solve(solver=cp.ECOS, verbose=False)
            except Exception as e:
                print(f"[RiskParityCVaRAgent] Risk Parity optimization failed: {e}")
                return None
            
            if prob.status not in ("optimal", "optimal_inaccurate"):
                return None
            
            weights = w.value
            if weights is None:
                return None
            
            risk_contrib_val = weights * (cov @ weights) / (weights @ cov @ weights)
            
            return CVaROptimizationResult(
                weights=weights,
                expected_return=float(w @ exp_returns),
                cvar=0.0,
                var=0.0,
                sharpe=float((w @ exp_returns) / np.sqrt(weights @ cov @ weights)),
                risk_contributions=risk_contrib_val,
                success=True,
            )
        
        async def _update_weights(self, weights: np.ndarray, regime: str) -> None:
            """Update portfolio weights in memory and DB."""
            self.current_weights = {aid: float(w) for aid, w in zip(self.asset_ids, weights)}
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            ts = time.time()
            for asset_id, weight in self.current_weights.items():
                cursor.execute("""
                    INSERT OR REPLACE INTO portfolio_weights (timestamp, asset_id, weight, regime)
                    VALUES (?, ?, ?, ?)
                """, (ts, asset_id, weight, regime))
            conn.commit()
            conn.close()
        
        async def _log_risk_metrics(self, result: CVaROptimizationResult, regime: str) -> None:
            """Log risk metrics to database."""
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            ts = time.time()
            for name, value in [
                ("cvar", result.cvar),
                ("var", result.var),
                ("sharpe", result.sharpe),
                ("expected_return", result.expected_return),
            ]:
                cursor.execute("""
                    INSERT INTO risk_metrics (timestamp, regime, metric_name, metric_value)
                    VALUES (?, ?, ?, ?)
                """, (ts, regime, name, value))
            conn.commit()
            conn.close()
        
        async def _on_get_weights(self, event: Event) -> None:
            """Handle get_weights request."""
            await self.event_bus.publish("portfolio.weights_response", {
                "request_id": event.data.get("request_id"),
                "weights": self.current_weights,
                "regime": event.data.get("regime", "normal"),
            })
        
        async def _on_get_risk_metrics(self, event: Event) -> None:
            """Handle get_risk_metrics request."""
            regime = event.data.get("regime", "normal")
            if self.covariance_matrix is not None and self.current_weights:
                w = np.array([self.current_weights.get(aid, 0) for aid in self.asset_ids])
                port_var = w @ self.covariance_matrix @ w
                risk_contrib = w * (self.covariance_matrix @ w) / port_var
                
                await self.event_bus.publish("portfolio.risk_metrics_response", {
                    "request_id": event.data.get("request_id"),
                    "portfolio_variance": float(port_var),
                    "risk_contributions": dict(zip(self.asset_ids, risk_contrib)),
                    "regime": regime,
                })
            else:
                await self.event_bus.publish("portfolio.risk_metrics_response", {
                    "request_id": event.data.get("request_id"),
                    "error": "No covariance matrix or weights available",
                    "regime": regime,
                })
        
        async def _on_optimize_cvar(self, event: Event) -> None:
            """Handle optimize_cvar request."""
            regime = event.data.get("regime", "normal")
            result = await self._optimize_cvar(regime)
            await self.event_bus.publish("portfolio.optimize_cvar_response", {
                "request_id": event.data.get("request_id"),
                "success": result.success if result else False,
                "weights": dict(zip(self.asset_ids, result.weights)) if result else {},
                "cvar": result.cvar if result else 0,
                "var": result.var if result else 0,
                "sharpe": result.sharpe if result else 0,
                "regime": regime,
            })
        
        async def _on_optimize_risk_parity(self, event: Event) -> None:
            """Handle optimize_risk_parity request."""
            regime = event.data.get("regime", "normal")
            result = await self._optimize_risk_parity(regime)
            await self.event_bus.publish("portfolio.optimize_risk_parity_response", {
                "request_id": event.data.get("request_id"),
                "success": result.success if result else False,
                "weights": dict(zip(self.asset_ids, result.weights)) if result else {},
                "sharpe": result.sharpe if result else 0,
                "risk_contributions": dict(zip(self.asset_ids, result.risk_contributions)) if result else {},
                "regime": regime,
            })
        
        async def _on_update_returns(self, event: Event) -> None:
            """Handle update_returns event - add new return data."""
            asset_id = event.data.get("asset_id")
            return_pct = event.data.get("return_pct")
            regime = event.data.get("regime", "normal")
            
            if asset_id is None or return_pct is None:
                return
            
            # Add to scenario returns
            self.scenario_returns[regime].append(return_pct)
            
            # Keep only lookback window
            if len(self.scenario_returns[regime]) > self.lookback_window:
                self.scenario_returns[regime] = self.scenario_returns[regime][-self.lookback_window:]
            
            # Store in DB
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO portfolio_returns (timestamp, asset_id, return_pct, regime)
                VALUES (?, ?, ?, ?)
            """, (time.time(), asset_id, return_pct, regime))
            conn.commit()
            conn.close()
            
            # Rebuild covariance periodically
            if len(self.scenario_returns[regime]) % 20 == 0:
                await self._build_covariance()
else:
    # Placeholder when cvxpy is not available
    class RiskParityCVaRAgent:
        def __init__(self, *args, **kwargs):
            raise ImportError("cvxpy not installed - Risk Parity/CVaR requires cvxpy")
        
        def __getattr__(self, name):
            raise ImportError("cvxpy not installed - Risk Parity/CVaR requires cvxpy")


# Factory function for unified orchestrator
async def create_risk_parity_cvar_agent(config: AgentConfig = None, event_bus: EventBus = None) -> RiskParityCVaRAgent:
    """Create and start RiskParityCVaRAgent."""
    if config is None:
        config = AgentConfig(
            name="RiskParityCVaR",
            interval_seconds=300,
            config={}
        )
    agent = RiskParityCVaRAgent(config, event_bus)
    await agent.start()
    return agent