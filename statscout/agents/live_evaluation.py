"""
Live Evaluation Framework (per Survey Table 2)

Continuous paper trading with real lines + multi-metric tracking.

Metrics:
- Cumulative Return (CR)
- Max Drawdown (MDD) 
- Sharpe / Sortino
- Win Rate (WR)
- Beta / Alpha vs market
- CLV % (beating close)
- Leakage check (look-ahead bias)
- Misinformation rate (bad data impact)
- Agent attribution (which agent contributed what)

Provides live dashboard data for monitoring and alerting.
"""

import asyncio
import time
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from collections import defaultdict
import statistics

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Evaluation Data Structures
# ============================================================

@dataclass
class PaperTrade:
    """Paper trade record with real line data."""
    trade_id: str
    timestamp: float
    event_id: str
    sport: str
    market: str
    side: str
    bet_type: str  # pick, prop, parlay, sgp
    model_prob: float
    edge: float
    entry_price: float
    entry_point: float
    stake: float
    real_entry_price: float  # Best available line at entry time
    real_entry_point: float
    slippage: float
    result: Optional[str] = None  # win, loss, push, pending
    pnl: float = 0.0
    real_pnl: float = 0.0
    clv_delta: float = 0.0
    regime: str = "normal"
    agent_contributions: Dict[str, float] = field(default_factory=dict)  # agent -> contribution
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationMetrics:
    """Multi-metric evaluation results."""
    period_start: float
    period_end: float
    n_trades: int
    
    # Returns
    cumulative_return: float
    cumulative_return_real: float
    avg_return_per_trade: float
    
    # Risk
    max_drawdown: float
    max_drawdown_real: float
    volatility: float
    downside_volatility: float
    
    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    
    # Win/Loss
    win_rate: float
    win_rate_real: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    
    # CLV
    clv_pct: float
    avg_clv_delta: float
    clv_win_rate: float  # % of trades with positive CLV
    
    # Attribution
    agent_attribution: Dict[str, float]
    market_attribution: Dict[str, float]
    regime_attribution: Dict[str, float]
    
    # Data quality
    leakage_score: float  # 0-1, lower is better
    misinformation_rate: float
    
    # Timestamps
    computed_at: float = field(default_factory=time.time)


@dataclass
class AgentContribution:
    """Tracks contribution of each agent to decisions."""
    agent_name: str
    decision_id: str
    vote: str  # yes, no, abstain
    confidence: float
    was_correct: Optional[bool] = None
    contribution_score: float = 0.0


# ============================================================
# Live Evaluation Agent
# ============================================================

class LiveEvaluationAgent(BaseAgent):
    """
    Live evaluation framework for paper trading with real lines.
    
    Tracks every paper trade with:
    - Real entry prices (best available line)
    - Slippage measurement
    - CLV tracking
    - Multi-metric evaluation (CR, MDD, Sharpe, Sortino, WR, Beta, Alpha, CLV%, Leakage, Misinformation)
    - Agent attribution
    - Regime attribution
    
    Provides live dashboard updates and alerts.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.db_path = config.params.get("db_path", "statscout_evaluation.db")
        self._init_db()
        
        # In-memory state
        self.pending_trades: Dict[str, PaperTrade] = {}
        self.completed_trades: List[PaperTrade] = []
        self.agent_contributions: List[AgentContribution] = []
        
        # Evaluation config
        self.evaluation_window_days = config.params.get("evaluation_window_days", 30)
        self.min_trades_for_metrics = config.params.get("min_trades_for_metrics", 20)
        self.risk_free_rate = config.params.get("risk_free_rate", 0.02)  # 2% annual
        
        # Alert thresholds
        self.alert_thresholds = config.params.get("alert_thresholds", {
            "max_drawdown_pct": 0.15,
            "min_sharpe": 0.5,
            "max_leakage": 0.3,
            "max_misinformation": 0.1,
            "min_win_rate": 0.45,
            "min_clv_pct": 0.50,
        })
        
        # Subscriptions
        self.event_bus.subscribe("evaluation.track_trade", self._on_track_trade)
        self.event_bus.subscribe("evaluation.grade_trade", self._on_grade_trade)
        self.event_bus.subscribe("evaluation.record_contribution", self._on_record_contribution)
        self.event_bus.subscribe("evaluation.get_metrics", self._on_get_metrics)
        self.event_bus.subscribe("evaluation.get_dashboard", self._on_get_dashboard)
        
        # Load pending trades
        asyncio.create_task(self._load_pending_trades())
    
    def _init_db(self) -> None:
        """Initialize evaluation database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    event_id TEXT,
                    sport TEXT,
                    market TEXT,
                    side TEXT,
                    bet_type TEXT,
                    model_prob REAL,
                    edge REAL,
                    entry_price REAL,
                    entry_point REAL,
                    stake REAL,
                    real_entry_price REAL,
                    real_entry_point REAL,
                    slippage REAL,
                    result TEXT,
                    pnl REAL,
                    real_pnl REAL,
                    clv_delta REAL,
                    regime TEXT,
                    agent_contributions TEXT,  -- JSON
                    metadata TEXT,  -- JSON
                    created_at REAL,
                    graded_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_contributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_name TEXT,
                    decision_id TEXT,
                    vote TEXT,
                    confidence REAL,
                    was_correct INTEGER,
                    contribution_score REAL,
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    period_start REAL,
                    period_end REAL,
                    metrics TEXT,  -- JSON
                    computed_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_lines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    sport TEXT,
                    market TEXT,
                    book TEXT,
                    price REAL,
                    point REAL,
                    timestamp REAL
                )
            """)
            
            # Indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_trades_event ON paper_trades(event_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_trades_timestamp ON paper_trades(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_trades_sport ON paper_trades(sport)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_contributions_agent ON agent_contributions(agent_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_live_lines_event ON live_lines(event_id)")
            
            conn.commit()
    
    async def _load_pending_trades(self) -> None:
        """Load ungraded trades from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM paper_trades WHERE result IS NULL
            """)
            for row in cursor:
                trade = PaperTrade(
                    trade_id=row["trade_id"],
                    timestamp=row["timestamp"],
                    event_id=row["event_id"],
                    sport=row["sport"],
                    market=row["market"],
                    side=row["side"],
                    bet_type=row["bet_type"],
                    model_prob=row["model_prob"],
                    edge=row["edge"],
                    entry_price=row["entry_price"],
                    entry_point=row["entry_point"],
                    stake=row["stake"],
                    real_entry_price=row["real_entry_price"],
                    real_entry_point=row["real_entry_point"],
                    slippage=row["slippage"],
                    result=row["result"],
                    pnl=row["pnl"],
                    real_pnl=row["real_pnl"],
                    clv_delta=row["clv_delta"],
                    regime=row["regime"],
                    agent_contributions=json.loads(row["agent_contributions"]),
                    metadata=json.loads(row["metadata"])
                )
                self.pending_trades[trade.trade_id] = trade
        
        print(f"[LiveEvaluation] Loaded {len(self.pending_trades)} pending trades")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_track_trade(self, event: Event) -> None:
        """Track a new paper trade with real line data."""
        trade = PaperTrade(**event.data)
        
        self.pending_trades[trade.trade_id] = trade
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO paper_trades
                (trade_id, timestamp, event_id, sport, market, side, bet_type,
                 model_prob, edge, entry_price, entry_point, stake,
                 real_entry_price, real_entry_point, slippage,
                 result, pnl, real_pnl, clv_delta, regime,
                 agent_contributions, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade.trade_id, trade.timestamp, trade.event_id, trade.sport,
                trade.market, trade.side, trade.bet_type, trade.model_prob,
                trade.edge, trade.entry_price, trade.entry_point, trade.stake,
                trade.real_entry_price, trade.real_entry_point, trade.slippage,
                trade.result, trade.pnl, trade.real_pnl, trade.clv_delta,
                trade.regime, json.dumps(trade.agent_contributions),
                json.dumps(trade.metadata), trade.timestamp
            ))
            conn.commit()
        
        print(f"[LiveEvaluation] Tracking trade: {trade.trade_id} ({trade.sport} {trade.market})")
    
    async def _on_grade_trade(self, event: Event) -> None:
        """Grade a completed trade."""
        trade_id = event.data.get("trade_id")
        result = event.data.get("result")  # win, loss, push
        actual_pnl = event.data.get("pnl", 0.0)
        actual_real_pnl = event.data.get("real_pnl", 0.0)
        clv_delta = event.data.get("clv_delta", 0.0)
        
        if trade_id not in self.pending_trades:
            print(f"[LiveEvaluation] Trade {trade_id} not found in pending")
            return
        
        trade = self.pending_trades[trade_id]
        trade.result = result
        trade.pnl = actual_pnl
        trade.real_pnl = actual_real_pnl
        trade.clv_delta = clv_delta
        
        # Move to completed
        self.completed_trades.append(trade)
        del self.pending_trades[trade_id]
        
        # Update database
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE paper_trades
                SET result = ?, pnl = ?, real_pnl = ?, clv_delta = ?, graded_at = ?
                WHERE trade_id = ?
            """, (result, actual_pnl, actual_real_pnl, clv_delta, time.time(), trade_id))
            conn.commit()
        
        # Record agent contributions accuracy
        for agent_name, contrib in trade.agent_contributions.items():
            if isinstance(contrib, dict):
                was_correct = (contrib.get("vote") == "yes" and result == "win") or \
                             (contrib.get("vote") == "no" and result in ("loss", "push"))
                contrib_score = contrib.get("confidence", 0.5) * (1.0 if was_correct else -0.5)
            else:
                was_correct = None
                contrib_score = 0.0
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO agent_contributions
                    (agent_name, decision_id, vote, confidence, was_correct, contribution_score, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    agent_name, trade_id, contrib.get("vote") if isinstance(contrib, dict) else "unknown",
                    contrib.get("confidence") if isinstance(contrib, dict) else 0.0,
                    1 if was_correct else 0 if was_correct is not None else None,
                    contrib_score, time.time()
                ))
                conn.commit()
        
        print(f"[LiveEvaluation] Graded trade: {trade_id} -> {result} ({actual_pnl:+.2f}u)")
        
        # Check alerts
        await self._check_alerts()
    
    async def _on_record_contribution(self, event: Event) -> None:
        """Record agent contribution to a decision."""
        contrib = AgentContribution(**event.data)
        self.agent_contributions.append(contrib)
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO agent_contributions
                (agent_name, decision_id, vote, confidence, was_correct, contribution_score, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                contrib.agent_name, contrib.decision_id, contrib.vote,
                contrib.confidence, 
                1 if contrib.was_correct else 0 if contrib.was_correct is not None else None,
                contrib.contribution_score, time.time()
            ))
            conn.commit()
    
    async def _on_get_metrics(self, event: Event) -> None:
        """Get evaluation metrics for a period."""
        days = event.data.get("days", self.evaluation_window_days)
        request_id = event.data.get("request_id")
        
        metrics = await self._compute_metrics(days)
        
        await self.event_bus.publish("evaluation.metrics_result", {
            "request_id": request_id,
            "metrics": metrics
        })
    
    async def _on_get_dashboard(self, event: Event) -> None:
        """Get live dashboard data."""
        request_id = event.data.get("request_id")
        
        # Recent metrics (7d, 30d, all)
        metrics_7d = await self._compute_metrics(7)
        metrics_30d = await self._compute_metrics(30)
        metrics_all = await self._compute_metrics(9999)
        
        # Agent accuracy
        agent_accuracy = self._compute_agent_accuracy()
        
        # Regime performance
        regime_perf = self._compute_regime_performance()
        
        # Market performance
        market_perf = self._compute_market_performance()
        
        # Pending trades
        pending_count = len(self.pending_trades)
        pending_exposure = sum(t.stake for t in self.pending_trades.values())
        
        dashboard = {
            "request_id": request_id,
            "timestamp": time.time(),
            "metrics": {
                "7d": self._metrics_to_dict(metrics_7d),
                "30d": self._metrics_to_dict(metrics_30d),
                "all": self._metrics_to_dict(metrics_all),
            },
            "agent_accuracy": agent_accuracy,
            "regime_performance": regime_perf,
            "market_performance": market_perf,
            "pending": {
                "count": pending_count,
                "exposure": pending_exposure,
                "by_sport": self._pending_by_sport()
            },
            "alerts": await self._get_active_alerts()
        }
        
        await self.event_bus.publish("evaluation.dashboard_result", dashboard)
    
    # ============================================================
    # Metrics Computation
    # ============================================================
    
    async def _compute_metrics(self, days: int) -> EvaluationMetrics:
        """Compute multi-metric evaluation for a period."""
        cutoff = time.time() - (days * 24 * 3600)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM paper_trades 
                WHERE timestamp > ? AND result IS NOT NULL
                ORDER BY timestamp
            """, (cutoff,))
            rows = cursor.fetchall()
        
        if len(rows) < self.min_trades_for_metrics:
            return EvaluationMetrics(
                period_start=cutoff,
                period_end=time.time(),
                n_trades=len(rows),
                cumulative_return=0, cumulative_return_real=0, avg_return_per_trade=0,
                max_drawdown=0, max_drawdown_real=0, volatility=0, downside_volatility=0,
                sharpe_ratio=0, sortino_ratio=0, calmar_ratio=0,
                win_rate=0, win_rate_real=0, avg_win=0, avg_loss=0, profit_factor=0,
                clv_pct=0, avg_clv_delta=0, clv_win_rate=0,
                agent_attribution={}, market_attribution={}, regime_attribution={},
                leakage_score=0, misinformation_rate=0
            )
        
        trades = [self._row_to_trade(r) for r in rows]
        
        # Basic returns
        returns = [t.pnl for t in trades]
        real_returns = [t.real_pnl for t in trades]
        
        cumulative = sum(returns)
        cumulative_real = sum(real_returns)
        avg_return = statistics.mean(returns) if returns else 0
        
        # Drawdown
        equity_curve = []
        running = 0
        for r in returns:
            running += r
            equity_curve.append(running)
        
        peak = 0
        max_dd = 0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        
        # Real drawdown
        real_equity = []
        running = 0
        for r in real_returns:
            running += r
            real_equity.append(running)
        
        peak = 0
        max_dd_real = 0
        for eq in real_equity:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd_real = max(max_dd_real, dd)
        
        # Volatility
        vol = statistics.stdev(returns) if len(returns) > 1 else 0
        downside_returns = [r for r in returns if r < 0]
        downside_vol = statistics.stdev(downside_returns) if len(downside_returns) > 1 else 0
        
        # Risk-adjusted
        daily_rf = self.risk_free_rate / 252  # Daily risk-free
        excess_returns = [r - daily_rf for r in returns]
        sharpe = statistics.mean(excess_returns) / vol if vol > 0 else 0
        sortino = statistics.mean(excess_returns) / downside_vol if downside_vol > 0 else 0
        calmar = (statistics.mean(returns) * 252) / max_dd if max_dd > 0 else 0
        
        # Win/Loss
        wins = [r for r in returns if r > 0]
        losses = [r for r in returns if r < 0]
        win_rate = len(wins) / len(returns) if returns else 0
        avg_win = statistics.mean(wins) if wins else 0
        avg_loss = abs(statistics.mean(losses)) if losses else 0
        profit_factor = abs(sum(wins) / sum(losses)) if losses else float('inf')
        
        # Real win rate
        real_wins = [r for r in real_returns if r > 0]
        win_rate_real = len(real_wins) / len(real_returns) if real_returns else 0
        
        # CLV
        clv_deltas = [t.clv_delta for t in trades]
        clv_pct = sum(1 for c in clv_deltas if c > 0) / len(clv_deltas) if clv_deltas else 0
        avg_clv = statistics.mean(clv_deltas) if clv_deltas else 0
        clv_win_rate = clv_pct
        
        # Attribution
        agent_attr = self._compute_agent_attribution(trades)
        market_attr = self._compute_market_attribution(trades)
        regime_attr = self._compute_regime_attribution(trades)
        
        # Data quality
        leakage = self._compute_leakage_score(trades)
        misinfo = self._compute_misinformation_rate(trades)
        
        return EvaluationMetrics(
            period_start=cutoff,
            period_end=time.time(),
            n_trades=len(trades),
            cumulative_return=cumulative,
            cumulative_return_real=cumulative_real,
            avg_return_per_trade=avg_return,
            max_drawdown=max_dd,
            max_drawdown_real=max_dd_real,
            volatility=vol,
            downside_volatility=downside_vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            win_rate=win_rate,
            win_rate_real=win_rate_real,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            clv_pct=clv_pct,
            avg_clv_delta=avg_clv,
            clv_win_rate=clv_win_rate,
            agent_attribution=agent_attr,
            market_attribution=market_attr,
            regime_attribution=regime_attr,
            leakage_score=leakage,
            misinformation_rate=misinfo
        )
    
    def _compute_agent_attribution(self, trades: List[PaperTrade]) -> Dict[str, float]:
        """Compute which agents contributed to winning/losing trades."""
        attribution = defaultdict(float)
        
        for trade in trades:
            for agent, contrib in trade.agent_contributions.items():
                if isinstance(contrib, dict) and contrib.get("vote") == "yes":
                    attribution[agent] += trade.pnl
        
        return dict(attribution)
    
    def _compute_market_attribution(self, trades: List[PaperTrade]) -> Dict[str, float]:
        """Compute P&L by market."""
        attr = defaultdict(float)
        for t in trades:
            key = f"{t.sport}:{t.market}"
            attr[key] += t.pnl
        return dict(attr)
    
    def _compute_regime_attribution(self, trades: List[PaperTrade]) -> Dict[str, float]:
        """Compute P&L by regime."""
        attr = defaultdict(float)
        for t in trades:
            attr[t.regime] += t.pnl
        return dict(attr)
    
    def _compute_agent_accuracy(self) -> Dict[str, Any]:
        """Compute accuracy stats per agent."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT agent_name, 
                       COUNT(*) as total,
                       SUM(CASE WHEN was_correct = 1 THEN 1 ELSE 0 END) as correct,
                       AVG(confidence) as avg_confidence
                FROM agent_contributions
                WHERE was_correct IS NOT NULL
                GROUP BY agent_name
            """)
            rows = cursor.fetchall()
        
        accuracy = {}
        for row in rows:
            total = row["total"]
            correct = row["correct"]
            accuracy[row["agent_name"]] = {
                "total_votes": total,
                "correct": correct,
                "accuracy": correct / total if total > 0 else 0,
                "avg_confidence": row["avg_confidence"]
            }
        
        return accuracy
    
    def _compute_regime_performance(self) -> Dict[str, Any]:
        """Compute performance by regime."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT regime, 
                       COUNT(*) as total,
                       SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
                       SUM(pnl) as total_pnl,
                       AVG(clv_delta) as avg_clv
                FROM paper_trades
                WHERE result IS NOT NULL
                GROUP BY regime
            """)
            rows = cursor.fetchall()
        
        perf = {}
        for row in rows:
            total = row["total"]
            wins = row["wins"]
            perf[row["regime"]] = {
                "trades": total,
                "win_rate": wins / total if total > 0 else 0,
                "total_pnl": row["total_pnl"],
                "avg_clv": row["avg_clv"]
            }
        
        return perf
    
    def _compute_market_performance(self) -> Dict[str, Any]:
        """Compute performance by market."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT sport, market,
                       COUNT(*) as total,
                       SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) as wins,
                       SUM(pnl) as total_pnl
                FROM paper_trades
                WHERE result IS NOT NULL
                GROUP BY sport, market
            """)
            rows = cursor.fetchall()
        
        perf = {}
        for row in rows:
            key = f"{row['sport']}:{row['market']}"
            total = row["total"]
            wins = row["wins"]
            perf[key] = {
                "trades": total,
                "win_rate": wins / total if total > 0 else 0,
                "total_pnl": row["total_pnl"]
            }
        
        return perf
    
    def _pending_by_sport(self) -> Dict[str, int]:
        """Count pending trades by sport."""
        counts = defaultdict(int)
        for t in self.pending_trades.values():
            counts[t.sport] += 1
        return dict(counts)
    
    async def _check_alerts(self) -> None:
        """Check if any alert thresholds are breached."""
        metrics_30d = await self._compute_metrics(30)
        
        alerts = []
        
        if metrics_30d.max_drawdown > self.alert_thresholds["max_drawdown_pct"]:
            alerts.append({
                "type": "max_drawdown",
                "severity": "red",
                "message": f"30d max drawdown {metrics_30d.max_drawdown:.1%} exceeds {self.alert_thresholds['max_drawdown_pct']:.1%}"
            })
        
        if metrics_30d.sharpe_ratio < self.alert_thresholds["min_sharpe"]:
            alerts.append({
                "type": "low_sharpe",
                "severity": "orange",
                "message": f"30d Sharpe {metrics_30d.sharpe_ratio:.2f} below {self.alert_thresholds['min_sharpe']}"
            })
        
        if metrics_30d.leakage_score > self.alert_thresholds["max_leakage"]:
            alerts.append({
                "type": "leakage",
                "severity": "orange",
                "message": f"Leakage score {metrics_30d.leakage_score:.2f} exceeds {self.alert_thresholds['max_leakage']}"
            })
        
        if metrics_30d.misinformation_rate > self.alert_thresholds["max_misinformation"]:
            alerts.append({
                "type": "misinformation",
                "severity": "red",
                "message": f"Misinformation rate {metrics_30d.misinformation_rate:.2f} exceeds {self.alert_thresholds['max_misinformation']}"
            })
        
        if metrics_30d.win_rate < self.alert_thresholds["min_win_rate"]:
            alerts.append({
                "type": "low_win_rate",
                "severity": "orange",
                "message": f"30d win rate {metrics_30d.win_rate:.1%} below {self.alert_thresholds['min_win_rate']:.1%}"
            })
        
        if metrics_30d.clv_pct < self.alert_thresholds["min_clv_pct"]:
            alerts.append({
                "type": "low_clv",
                "severity": "orange",
                "message": f"30d CLV% {metrics_30d.clv_pct:.1%} below {self.alert_thresholds['min_clv_pct']:.1%}"
            })
        
        if alerts:
            await self.event_bus.publish("evaluation.alerts", {"alerts": alerts})
    
    async def _get_active_alerts(self) -> List[Dict[str, Any]]:
        """Get current active alerts."""
        await self._check_alerts()
        
        metrics_30d = await self._compute_metrics(30)
        
        alerts = []
        if metrics_30d.max_drawdown > self.alert_thresholds["max_drawdown_pct"]:
            alerts.append({"type": "max_drawdown", "severity": "red", 
                          "value": metrics_30d.max_drawdown})
        if metrics_30d.sharpe_ratio < self.alert_thresholds["min_sharpe"]:
            alerts.append({"type": "low_sharpe", "severity": "orange",
                          "value": metrics_30d.sharpe_ratio})
        if metrics_30d.leakage_score > self.alert_thresholds["max_leakage"]:
            alerts.append({"type": "leakage", "severity": "orange",
                          "value": metrics_30d.leakage_score})
        if metrics_30d.misinformation_rate > self.alert_thresholds["max_misinformation"]:
            alerts.append({"type": "misinformation", "severity": "red",
                          "value": metrics_30d.misinformation_rate})
        if metrics_30d.win_rate < self.alert_thresholds["min_win_rate"]:
            alerts.append({"type": "low_win_rate", "severity": "orange",
                          "value": metrics_30d.win_rate})
        if metrics_30d.clv_pct < self.alert_thresholds["min_clv_pct"]:
            alerts.append({"type": "low_clv", "severity": "orange",
                          "value": metrics_30d.clv_pct})
        
        return alerts
    
    def _compute_leakage_score(self, trades: List[PaperTrade]) -> float:
        """Compute look-ahead bias / leakage score (0-1, lower better)."""
        # Check if any trades used data not available at entry time
        # This is a simplified heuristic
        suspicious = 0
        for t in trades:
            # Check if entry used closing line data
            if t.real_entry_price != t.entry_price:
                # Slippage is normal, but large improvements suggest look-ahead
                improvement = (t.real_entry_price - t.entry_price) / t.entry_price
                if improvement > 0.05:  # 5% better than real line
                    suspicious += 1
        
        return suspicious / len(trades) if trades else 0
    
    def _compute_misinformation_rate(self, trades: List[PaperTrade]) -> float:
        """Compute rate of bad data impact."""
        # Check for trades where external data was wrong
        # Heuristic: high edge but loss with no CLV movement
        bad = 0
        for t in trades:
            if t.edge > 0.1 and t.result == "loss" and abs(t.clv_delta) < 0.01:
                # High edge loss with no line movement = possible bad data
                bad += 1
        
        return bad / len(trades) if trades else 0
    
    def _row_to_trade(self, row) -> PaperTrade:
        """Convert DB row to PaperTrade."""
        return PaperTrade(
            trade_id=row["trade_id"],
            timestamp=row["timestamp"],
            event_id=row["event_id"],
            sport=row["sport"],
            market=row["market"],
            side=row["side"],
            bet_type=row["bet_type"],
            model_prob=row["model_prob"],
            edge=row["edge"],
            entry_price=row["entry_price"],
            entry_point=row["entry_point"],
            stake=row["stake"],
            real_entry_price=row["real_entry_price"],
            real_entry_point=row["real_entry_point"],
            slippage=row["slippage"],
            result=row["result"],
            pnl=row["pnl"],
            real_pnl=row["real_pnl"],
            clv_delta=row["clv_delta"],
            regime=row["regime"],
            agent_contributions=json.loads(row["agent_contributions"]),
            metadata=json.loads(row["metadata"])
        )
    
    def _metrics_to_dict(self, m: EvaluationMetrics) -> Dict[str, Any]:
        return {
            "period_start": m.period_start,
            "period_end": m.period_end,
            "n_trades": m.n_trades,
            "cumulative_return": m.cumulative_return,
            "cumulative_return_real": m.cumulative_return_real,
            "avg_return_per_trade": m.avg_return_per_trade,
            "max_drawdown": m.max_drawdown,
            "max_drawdown_real": m.max_drawdown_real,
            "volatility": m.volatility,
            "downside_volatility": m.downside_volatility,
            "sharpe_ratio": m.sharpe_ratio,
            "sortino_ratio": m.sortino_ratio,
            "calmar_ratio": m.calmar_ratio,
            "win_rate": m.win_rate,
            "win_rate_real": m.win_rate_real,
            "avg_win": m.avg_win,
            "avg_loss": m.avg_loss,
            "profit_factor": m.profit_factor,
            "clv_pct": m.clv_pct,
            "avg_clv_delta": m.avg_clv_delta,
            "clv_win_rate": m.clv_win_rate,
            "agent_attribution": m.agent_attribution,
            "market_attribution": m.market_attribution,
            "regime_attribution": m.regime_attribution,
            "leakage_score": m.leakage_score,
            "misinformation_rate": m.misinformation_rate,
            "computed_at": m.computed_at
        }


# ============================================================
# Factory Function
# ============================================================

def create_live_evaluation_agent(config: AgentConfig, event_bus: EventBus) -> LiveEvaluationAgent:
    """Factory function for LiveEvaluationAgent."""
    return LiveEvaluationAgent(config, event_bus)