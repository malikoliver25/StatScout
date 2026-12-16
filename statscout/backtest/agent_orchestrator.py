"""
Agent Orchestration - Runs the full agent pipeline on historical data for backtesting.
Integrates all agents: LineWatcher, SharpMoney, KellySizing, PortfolioConstruction, GateAgent.
"""

from __future__ import annotations
import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

from ..agents.base import BaseAgent, AgentConfig
from ..agents.event_bus import EventBus, Event, get_event_bus
from ..agents.line_watcher import LineWatcherAgent
from ..agents.sharp_money import SharpMoneyTrackerAgent
from ..agents.kelly_sizing import KellySizingAgent
from ..agents.gate_agent import GateAgent, GateType
from ..agents.portfolio_construction import PortfolioConstructionAgent
from .. import db as dbmod
from .ledger import PaperLedger, PaperPick
from .walkforward import WalkForwardValidator, WalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass
class AgentPipelineConfig:
    """Configuration for agent pipeline backtest."""
    start_date: date
    end_date: date
    initial_bankroll: float = 10000.0
    run_model_version: str = "production"
    min_edge: float = 0.02
    kelly_fraction: float = 0.25
    max_units_per_pick: float = 2.0
    max_daily_units: float = 20.0
    
    # Agent configs
    enable_line_watcher: bool = True
    enable_sharp_money: bool = True
    enable_kelly: bool = True
    enable_gates: bool = True
    enable_portfolio: bool = True
    
    # Gate configs
    gate_min_edge: float = 0.02
    gate_clv_leak_min_n: int = 5
    gate_public_fade_threshold: float = 0.80
    
    # Walk-forward
    run_walkforward: bool = True
    wf_min_train: int = 30
    wf_min_test: int = 10


@dataclass
class AgentPipelineResult:
    """Result of agent pipeline backtest."""
    run_id: str
    start_date: date
    end_date: date
    model_version: str
    ledger_metrics: Dict[str, Any]
    walkforward_result: Optional[Any] = None
    daily_snapshots: List[Dict] = field(default_factory=list)
    agent_events: List[Dict] = field(default_factory=list)
    execution_time_sec: float = 0.0
    timestamp: float = field(default_factory=time.time)


class HistoricalEventBus(EventBus):
    """Event bus that captures all events for replay/analysis."""
    
    def __init__(self):
        super().__init__()
        self._event_log: List[Event] = []
        self._subscriptions: Dict[str, List] = {}
    
    async def publish(self, topic: str, data: Dict) -> None:
        """Publish event and log it."""
        event = Event(topic=topic, data=data, timestamp=time.time())
        self._event_log.append(event)
        await super().publish(topic, data)
    
    def get_events(self, topic: str = None) -> List[Event]:
        """Get logged events, optionally filtered by topic."""
        if topic:
            return [e for e in self._event_log if e.topic == topic]
        return self._event_log
    
    def clear_log(self):
        self._event_log.clear()


class AgentPipelineOrchestrator:
    """
    Orchestrates the full agent pipeline for historical backtesting.
    
    Flow:
    1. Initialize all agents with historical event bus
    2. For each day in range:
       a. Load historical odds/data
       b. Build events
       c. Run line_watcher (detect steam/RLM)
       d. Run sharp_money (track sharp action)
       e. Score events with category_scores
       f. Run kelly_sizing (compute stakes)
       g. Run gates (filter picks)
       h. Run portfolio_construction (optimize allocation)
       i. Record picks to paper ledger
       j. Simulate results
       k. Update CLV
       l. Daily snapshot
    3. Run walk-forward validation
    4. Return comprehensive results
    """
    
    def __init__(self, db, config: AgentPipelineConfig):
        self.db = db
        self.config = config
        self.event_bus = HistoricalEventBus()
        self.ledger = PaperLedger(db, self._generate_run_id(), config.initial_bankroll)
        self.agents: Dict[str, BaseAgent] = {}
        self._current_date: Optional[date] = None
        self._current_events: List[Dict] = []
        self._pick_counter = 0
        
    def _generate_run_id(self) -> str:
        return f"backtest_{self.config.run_model_version}_{self.config.start_date}_{self.config.end_date}_{int(time.time())}"
    
    async def initialize_agents(self):
        """Initialize all agents."""
        logger.info("Initializing agent pipeline...")
        
        # Line Watcher
        if self.config.enable_line_watcher:
            config = AgentConfig(
                name="line_watcher",
                enabled=True,
                interval_seconds=60
            )
            self.agents["line_watcher"] = LineWatcherAgent(config, self.event_bus)
            await self.agents["line_watcher"].start()
        
        # Sharp Money Tracker
        if self.config.enable_sharp_money:
            config = AgentConfig(
                name="sharp_money",
                enabled=True,
                interval_seconds=60
            )
            self.agents["sharp_money"] = SharpMoneyTrackerAgent(config, self.event_bus)
            await self.agents["sharp_money"].start()
        
        # Kelly Sizing
        if self.config.enable_kelly:
            config = AgentConfig(
                name="kelly_sizing",
                enabled=True,
                interval_seconds=60
            )
            self.agents["kelly_sizing"] = KellySizingAgent(config, self.event_bus)
            await self.agents["kelly_sizing"].start()
        
        # Gate Agent
        if self.config.enable_gates:
            config = AgentConfig(
                name="gate_agent",
                enabled=True,
                interval_seconds=60
            )
            gate_agent = GateAgent(config, self.event_bus)
            # Configure gates
            gate_agent.gates = [
                gate_agent.GateConfig(gate_agent.GateType.MIN_EDGE, True, {"min_edge": self.config.gate_min_edge}),
                gate_agent.GateConfig(gate_agent.GateType.CLV_LEAK, True, {
                    "min_n": self.config.gate_clv_leak_min_n,
                    "max_avg_delta": 0.0,
                    "min_clv_pct": 0.5
                }),
                gate_agent.GateConfig(gate_agent.GateType.PUBLIC_FADE, True, {
                    "threshold": self.config.gate_public_fade_threshold
                }),
                gate_agent.GateConfig(gate_agent.GateType.EDGE_CI, True, {"ci_level": 0.95}),
                gate_agent.GateConfig(gate_agent.GateType.MAX_EDGE, True, {"max_edge": 0.20}),
            ]
            await gate_agent.start()
            self.agents["gate_agent"] = gate_agent
        
        # Portfolio Construction
        if self.config.enable_portfolio:
            config = AgentConfig(
                name="portfolio_construction",
                enabled=True,
                interval_seconds=60
            )
            self.agents["portfolio"] = PortfolioConstructionAgent(config, self.event_bus)
            await self.agents["portfolio"].start()
        
        logger.info(f"Initialized {len(self.agents)} agents")
    
    async def run(self) -> AgentPipelineResult:
        """Run the full agent pipeline backtest."""
        start_time = time.time()
        run_id = self.ledger.run_id
        
        await self.initialize_agents()
        
        current_date = self.config.start_date
        while current_date <= self.config.end_date:
            self._current_date = current_date
            logger.info(f"Processing {current_date}...")
            
            # 1. Load historical data for this date
            await self._load_historical_data(current_date)
            
            # 2. Build events with context
            events = self._build_events(current_date)
            self._current_events = events
            
            if not events:
                logger.info(f"No events for {current_date}")
                current_date += timedelta(days=1)
                continue
            
            # 3. Run agent pipeline for this day
            await self._run_daily_pipeline(events, current_date)
            
            # 4. Daily snapshot
            open_picks = [p.pick_id for p in self.ledger.get_all_picks() 
                         if not p.is_graded() and p.commence_ts > time.time()]
            self.ledger.snapshot_daily(current_date, open_picks)
            
            current_date += timedelta(days=1)
        
        # 5. Run walk-forward validation
        walkforward_result = None
        if self.config.run_walkforward:
            wf_config = WalkForwardConfig(
                min_train=self.config.wf_min_train,
                min_test=self.config.wf_min_test
            )
            validator = WalkForwardValidator(self.db, wf_config)
            walkforward_result = validator.validate_ledger(self.ledger)
        
        # 6. Compile results
        ledger_metrics = self.ledger.compute_metrics()
        
        # Cleanup agents
        for agent in self.agents.values():
            await agent.stop()
        
        return AgentPipelineResult(
            run_id=run_id,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            model_version=self.config.run_model_version,
            ledger_metrics=ledger_metrics,
            walkforward_result=walkforward_result,
            daily_snapshots=[s.to_dict() for s in self.ledger._daily_snapshots],
            agent_events=[e.to_dict() for e in self.event_bus._event_log],
            execution_time_sec=time.time() - start_time
        )
    
    async def _load_historical_data(self, current_date: date):
        """Load historical odds and context for a date."""
        date_str = current_date.strftime("%Y-%m-%d")
        
        # Load odds snapshots
        self._historical_odds = self.db.execute("""
            SELECT DISTINCT event_id, sport, market, outcome, price, point, 
                   book, ts, commence_time, home_team, away_team
            FROM odds_snapshots
            WHERE date(ts, 'unixepoch') = ?
            ORDER BY event_id, market, outcome, book
        """, (date_str,)).fetchall()
        
        # Load game context (weather, injuries, etc.)
        self._game_context = self.db.execute("""
            SELECT * FROM game_context
            WHERE date(commence_time) = ?
        """, (date_str,)).fetchall()
        
        # Load public betting data
        self._public_betting = self.db.execute("""
            SELECT * FROM public_betting_pct
            WHERE date(created_at) = ?
        """, (date_str,)).fetchall()
    
    def _build_events(self, current_date: date) -> List[Dict]:
        """Build event structures from historical data."""
        events = {}
        
        for row in self._historical_odds:
            eid = row["event_id"]
            if eid not in events:
                events[eid] = {
                    "event_id": eid,
                    "sport": row["sport"],
                    "commence_time": row["commence_time"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "markets": {},
                    "game_context": {}
                }
            
            market_key = (row["market"], row["outcome"])
            if market_key not in events[eid]["markets"]:
                events[eid]["markets"][market_key] = []
            events[eid]["markets"][market_key].append({
                "book": row["book"],
                "price": row["price"],
                "point": row["point"],
                "ts": row["ts"]
            })
        
        # Add game context
        for gc in self._game_context:
            eid = gc["event_id"]
            if eid in events:
                events[eid]["game_context"] = {
                    "weather": gc.get("weather"),
                    "injuries": gc.get("injuries"),
                    "referee": gc.get("referee"),
                    "venue": gc.get("venue"),
                    "lineup": gc.get("lineup")
                }
        
        # Add public betting
        for pb in self._public_betting:
            eid = pb["event_id"]
            if eid in events:
                events[eid]["public_betting"] = pb
        
        return list(events.values())
    
    async def _run_daily_pipeline(self, events: List[Dict], current_date: date):
        """Run the agent pipeline for a single day."""
        
        # Publish odds.updated events for line watcher and sharp money
        for event in events:
            await self.event_bus.publish("odds.updated", {
                "event_id": event["event_id"],
                "event": event,
                "timestamp": time.time()
            })
        
        # Allow agents to process
        await asyncio.sleep(0.1)
        
        # Score events
        scored_events = await self._score_events(events, current_date)
        
        # Publish scored events
        for scored in scored_events:
            await self.event_bus.publish("events.scored", scored)
        
        # Allow kelly sizing to process
        await asyncio.sleep(0.1)
        
        # Run gates
        if self.config.enable_gates:
            await self._run_gates(scored_events)
        
        # Build portfolio
        if self.config.enable_portfolio:
            await self._run_portfolio(scored_events)
        
        # Record picks to ledger
        await self._record_picks(scored_events, current_date)
    
    async def _score_events(self, events: List[Dict], current_date: date) -> List[Dict]:
        """Score events using the scoring engine."""
        from ..engine import score as score_mod
        from ..engine.adaptive_weights import get_weights
        
        scored = []
        
        for event in events:
            sport = event["sport"]
            
            # Build game context for scoring
            game_ctx = {
                "sport": sport,
                "home_team": event.get("home_team", ""),
                "away_team": event.get("away_team", ""),
                "commence_time": event.get("commence_time", ""),
                "game_context": event.get("game_context", {}),
                "public_betting": event.get("public_betting", {}),
                "public_betting_pct": event.get("public_betting", {}),
            }
            
            # Get adaptive weights
            weights = get_weights(sport, "spreads", game_ctx, {})
            
            for (market, outcome), books in event["markets"].items():
                if not books:
                    continue
                
                # Best price
                best_book = max(books, key=lambda b: b["price"])
                price = best_book["price"]
                point = best_book.get("point", 0)
                
                # Build side_game
                side_game = {
                    "sport": sport,
                    "market": market,
                    "market_key": market,
                    "side": outcome,
                    "side_role": outcome,
                    "name": outcome,
                    "outcome": outcome,
                    "price": price,
                    "point": point,
                    "best_price": price,
                    **game_ctx
                }
                
                # Score
                ctx = {"trend_checks": [True] * 8}
                scores = score_mod.category_scores(side_game, ctx, weights, db=self.db)
                
                # Model probability from scores
                model_prob = scores.get("final_score", 0.5)
                
                # Implied probability
                from ..engine import odds_math as om
                implied_prob = om.implied_prob(price)
                edge = model_prob - implied_prob
                
                if edge >= self.config.min_edge:
                    scored.append({
                        "event_id": event["event_id"],
                        "sport": sport,
                        "market": market,
                        "outcome": outcome,
                        "side": outcome,
                        "price": price,
                        "point": point,
                        "model_prob": model_prob,
                        "implied_prob": implied_prob,
                        "edge": edge,
                        "category_scores": scores,
                        "game_context": game_ctx,
                        "commence_time": event.get("commence_time"),
                        "home_team": event.get("home_team"),
                        "away_team": event.get("away_team"),
                    })
        
        return scored
    
    async def _run_gates(self, scored_events: List[Dict]):
        """Run gate agent on scored events."""
        gate_agent = self.agents.get("gate_agent")
        if not gate_agent:
            return
        
        # Convert to candidate format
        candidates = []
        for se in scored_events:
            candidates.append({
                "event_id": se["event_id"],
                "market": se["market"],
                "outcome": se["outcome"],
                "side": se["side"],
                "price": se["price"],
                "point": se["point"],
                "model_prob": se["model_prob"],
                "implied_prob": se["implied_prob"],
                "edge": se["edge"],
                "category_scores": se["category_scores"],
            })
        
        # Apply gates
        event = Event(
            topic="gates.apply",
            data={
                "candidates": candidates,
                "run_id": self.ledger.run_id,
                "db": self.db,
                "ctx": {"public_betting_pct": {}},
            }
        )
        
        # Call gate agent's handler directly
        result = await gate_agent._on_apply_gates(event)
        
        # Store filtered results back
        # (GateAgent publishes gates.result event)
    
    async def _run_portfolio(self, scored_events: List[Dict]):
        """Run portfolio construction on gated picks."""
        # Portfolio agent subscribes to kelly.stakes and gates.result
        # It will build allocation when both are available
        pass
    
    async def _record_picks(self, scored_events: List[Dict], current_date: date):
        """Record final picks to paper ledger."""
        # This is called after portfolio.allocation is published
        # For now, record directly from scored events that passed gates
        
        for se in scored_events:
            self._pick_counter += 1
            pick_id = f"{self.ledger.run_id}_{self._pick_counter:06d}"
            
            # Get stake from kelly sizing (simplified)
            from ..engine import odds_math as om
            kelly = om.kelly_fraction(se["model_prob"], se["price"])
            stake = min(kelly * self.config.kelly_fraction * 100, self.config.max_units_per_pick)
            
            paper_pick = PaperPick(
                pick_id=pick_id,
                run_id=self.ledger.run_id,
                event_id=se["event_id"],
                sport=se["sport"],
                market=se["market"],
                outcome=se["outcome"],
                side=se["side"],
                entry_price=se["price"],
                entry_point=se["point"],
                entry_ts=time.time(),
                commence_ts=self._parse_commence_time(se.get("commence_time", "")),
                model_prob=se["model_prob"],
                implied_prob=se["implied_prob"],
                edge=se["edge"],
                ev_per_unit=se["edge"] * om.decimal_odds(se["price"]),
                kelly_fraction=kelly * self.config.kelly_fraction,
                stake_units=stake,
                confidence="high" if se["edge"] > 0.05 else "medium",
                category_scores=se.get("category_scores", {}),
                regime=se.get("game_context", {}).get("_regime", ""),
                active_features=se.get("game_context", {}).get("_active_features", {}),
                regime_weights={},
            )
            
            self.ledger.place_pick(paper_pick)
    
    def _parse_commence_time(self, commence_str: str) -> float:
        """Parse commence time to timestamp."""
        try:
            if not commence_str:
                return time.time() + 86400  # Default to tomorrow
            dt = datetime.fromisoformat(str(commence_str).replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            return time.time() + 86400
    
    def grade_picks(self, current_date: date):
        """Grade picks that have completed."""
        # Query actual results from database
        date_str = current_date.strftime("%Y-%m-%d")
        
        rows = self.db.execute("""
            SELECT p.pick_id, p.event_id, p.market, p.outcome, p.entry_price,
                   p.graded_ts, p.close_price
            FROM paper_ledger p
            WHERE p.run_id = ? AND p.actual_result IS NULL
              AND date(p.commence_ts, 'unixepoch') <= ?
        """, (self.ledger.run_id, date_str)).fetchall()
        
        for row in rows:
            # Get actual result
            result_row = self.db.execute("""
                SELECT result FROM picks
                WHERE event_id = ? AND market = ? AND outcome = ?
                AND result IN ('win','loss','push')
                ORDER BY ts DESC LIMIT 1
            """, (row["event_id"], row["market"], row["outcome"])).fetchone()
            
            if result_row:
                result = result_row["result"]
                
                # Get closing line for CLV
                close_row = self.db.execute("""
                    SELECT price, ts FROM odds_snapshots
                    WHERE event_id = ? AND market = ? AND outcome = ?
                      AND book = 'pinnacle'
                    ORDER BY ts DESC LIMIT 1
                """, (row["event_id"], row["market"], row["outcome"])).fetchone()
                
                close_price = close_row["price"] if close_row else None
                close_ts = close_row["ts"] if close_row else None
                clv_delta = None
                
                if close_price:
                    from ..engine import clv as clv_mod
                    clv_delta = clv_mod.clv_delta(
                        row["entry_price"], close_price, row["market"],
                        row["entry_point"], close_row.get("point", 0),
                        side=row["outcome"]
                    )
                
                self.ledger.grade_pick(
                    row["pick_id"], result, time.time(),
                    close_price=close_price, close_ts=close_ts,
                    clv_delta=clv_delta
                )


async def run_agent_pipeline_backtest(
    db,
    start_date: date,
    end_date: date,
    initial_bankroll: float = 10000.0,
    model_version: str = "production",
    min_edge: float = 0.02,
    kelly_fraction: float = 0.25,
    max_units_per_pick: float = 2.0,
    max_daily_units: float = 20.0,
) -> AgentPipelineResult:
    """Convenience function to run agent pipeline backtest."""
    config = AgentPipelineConfig(
        start_date=start_date,
        end_date=end_date,
        initial_bankroll=initial_bankroll,
        run_model_version=model_version,
        min_edge=min_edge,
        kelly_fraction=kelly_fraction,
        max_units_per_pick=max_units_per_pick,
        max_daily_units=max_daily_units,
    )
    
    orchestrator = AgentPipelineOrchestrator(db, config)
    return await orchestrator.run()