"""
Agent Pipeline - Entry point for running the agent-based pick generation
as a sidecar to main.py production system.
"""
import asyncio
import datetime
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Awaitable
from enum import Enum

from .orchestrator import AgentOrchestrator, create_orchestrator
from .event_bus import EventBus, Event, get_event_bus, set_event_bus
from .registry import AgentRegistry, get_registry, set_registry
from .base import BaseAgent, AgentConfig, AgentState
from .. import db as dbmod
from .shadow import ShadowLedger, get_shadow_ledger


class PipelinePhase(str, Enum):
    """Pipeline execution phases."""
    INIT = "init"
    FETCH = "fetch"
    RESEARCH = "research"
    ALPHA = "alpha"
    GATES = "gates"
    PORTFOLIO = "portfolio"
    OUTPUT = "output"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class PipelineContext:
    """Context passed through the pipeline."""
    run_id: str
    db: Any
    cfg: Dict
    budget: float
    context: Dict
    start_time: float = field(default_factory=time.time)
    phase: PipelinePhase = PipelinePhase.INIT
    picks: List[Dict] = field(default_factory=list)
    props: List[Dict] = field(default_factory=list)
    parlays: List[Dict] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metrics: Dict = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Result of pipeline execution."""
    run_id: str
    success: bool
    picks: List[Dict]
    props: List[Dict]
    parlays: List[Dict]
    execution_time: float
    errors: List[str]
    metrics: Dict


class AgentPipeline:
    """
    Agent-based pick generation pipeline.
    
    Runs the full agent ecosystem to generate picks, props, and parlays
    with full observability, model registry, and feature store integration.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.orchestrator: Optional[AgentOrchestrator] = None
        self.event_bus: Optional[EventBus] = None
        self.registry: Optional[AgentRegistry] = None
        self._results: Dict[str, PipelineResult] = {}
        self._pending_results: Dict[str, asyncio.Future] = {}
        self._comparison_log: List[Dict] = []
    
    async def initialize(self) -> None:
        """Initialize the pipeline with orchestrator and agents."""
        print("[AgentPipeline] Initializing...")
        
        # Create orchestrator with all agents enabled
        orchestrator_config = type('OrchestratorConfig', (), {
            'enabled_agents': [
                "portfolio_manager",
                "market_maker",
                "line_watcher",
                "backtester",
                "sgp_builder",
                "live_betting",
                "prop_correlation",
                "regime_detection",
                "sharp_money",
                "feature_store",
                "ml_pipeline",
                "explainability",
                "news_sentiment",
                "weather_models",
                "referee_umpire",
                "market_microstructure",
                "player_tracking",
                "data_quality",
                "model_drift",
                "ab_testing",
                "performance_attribution",
                "circuit_breaker",
                "failover_ha",
                "disaster_recovery",
                "multi_portfolio",
                "gate_agent",
                "performance_dashboard",
            ],
            'agent_configs': self.config.get("agent_configs", {}),
            'shutdown_timeout': 30.0,
            'health_check_interval': 60,
        })()
        
        self.orchestrator = AgentOrchestrator(orchestrator_config)
        # Do NOT call orchestrator.start() — that blocks forever on shutdown_event.wait().
        # Only construct agents and wire the event bus; run() drives execution.
        await self.orchestrator._create_agents()
        self.orchestrator._wire_events()
        
        self.event_bus = self.orchestrator.event_bus
        self.registry = self.orchestrator.registry
        
        # Set DB on dashboard agent
        dashboard_agent = self.orchestrator.agents.get("performance_dashboard")
        if dashboard_agent:
            import statscout.db as dbmod
            db = dbmod.connect()
            dashboard_agent.set_db(db)
        
        # Set up result collection
        self.event_bus.subscribe("pipeline.result", self._on_pipeline_result)
        self.event_bus.subscribe("pipeline.error", self._on_pipeline_error)
        
        print(f"[AgentPipeline] Initialized with {len(self.orchestrator.agents)} agents")
    
    async def run(self, db: Any, cfg: Dict, budget: float, context: Dict) -> PipelineResult:
        """
        Run the full agent pipeline.
        
        Args:
            db: Database connection
            cfg: Configuration dict
            budget: Credit budget for this run
            context: Runtime context (slate, injuries, etc.)
        
        Returns:
            PipelineResult with picks, props, parlays
        """
        run_id = f"agent_run_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{id(self)}"
        start_time = time.time()
        
        print(f"[AgentPipeline] Starting run {run_id}")
        
        # Initialize shadow ledger for Phase 2
        shadow_ledger = get_shadow_ledger(db)
        
        # Create pipeline context
        pipeline_ctx = PipelineContext(
            run_id=run_id,
            db=db,
            cfg=cfg,
            budget=budget,
            context=context,
            start_time=start_time,
        )
        
        # Store future for result
        future = asyncio.Future()
        self._pending_results[run_id] = future
        
        try:
            # Phase 1: Research trigger
            pipeline_ctx.phase = PipelinePhase.RESEARCH
            await self.event_bus.publish("research.triggered", {
                "trigger": "scheduled",
                "run_id": run_id,
                "budget": budget,
                "config": cfg,
                "context": context,
                "db": db,
            })
            
            # Wait for completion with timeout
            result = await asyncio.wait_for(future, timeout=300)
            
            execution_time = time.time() - start_time
            print(f"[AgentPipeline] Run {run_id} completed in {execution_time:.1f}s")
            
            # Phase 2: Log all picks to shadow ledger (paper trading)
            agent_picks = result.get("picks", [])
            agent_props = result.get("props", [])
            agent_parlays = result.get("parlays", [])
            
            all_agent_picks = agent_picks + agent_props + agent_parlays
            for pick in all_agent_picks:
                pick["run_id"] = run_id
                pick["ts"] = time.time()
                shadow_ledger.log_pick(pick)
            
            # Auto-grade any pending shadow picks from previous runs
            shadow_ledger.auto_grade_from_results()
            
            # Persist performance snapshot
            shadow_ledger.persist_performance_snapshot(days_back=7)
            shadow_ledger.persist_performance_snapshot(days_back=30)
            
            return PipelineResult(
                run_id=run_id,
                success=True,
                picks=agent_picks,
                props=agent_props,
                parlays=agent_parlays,
                execution_time=execution_time,
                errors=result.get("errors", []),
                metrics=result.get("metrics", {}),
            )
            
        except asyncio.TimeoutError:
            execution_time = time.time() - start_time
            print(f"[AgentPipeline] Run {run_id} TIMEOUT after {execution_time:.1f}s")
            
            return PipelineResult(
                run_id=run_id,
                success=False,
                picks=[],
                props=[],
                parlays=[],
                execution_time=execution_time,
                errors=["Pipeline timeout (300s)"],
                metrics={},
            )
        except Exception as e:
            execution_time = time.time() - start_time
            print(f"[AgentPipeline] Run {run_id} ERROR: {e}")
            
            return PipelineResult(
                run_id=run_id,
                success=False,
                picks=[],
                props=[],
                parlays=[],
                execution_time=execution_time,
                errors=[str(e)],
                metrics={},
            )
        finally:
            self._pending_results.pop(run_id, None)
    
    async def _on_pipeline_result(self, event: Event) -> None:
        """Handle pipeline completion from agents."""
        run_id = event.data.get("run_id")
        if run_id in self._pending_results:
            future = self._pending_results[run_id]
            if not future.done():
                future.set_result(event.data)
    
    async def _on_pipeline_error(self, event: Event) -> None:
        """Handle pipeline error from agents."""
        run_id = event.data.get("run_id")
        if run_id in self._pending_results:
            future = self._pending_results[run_id]
            if not future.done():
                future.set_exception(Exception(event.data.get("error", "Unknown error")))
    
    async def log_pick_to_shadow(self, db: Any, pick: Dict, source: str = "agent") -> None:
        """Log agent pick to shadow table for comparison."""
        try:
            db.execute("""
                INSERT INTO agent_picks_shadow (
                    run_id, event_id, sport, market, side, line, price,
                    edge, model_prob, confidence, bet_type, kelly_units,
                    units, source, metadata, ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pick.get("run_id", ""),
                pick.get("event_id", ""),
                pick.get("sport", ""),
                pick.get("market", ""),
                pick.get("side", ""),
                pick.get("line", 0.0),
                pick.get("price", 0),
                pick.get("edge", 0.0),
                pick.get("model_prob", 0.0),
                pick.get("confidence", 0.0),
                pick.get("bet_type", "pick"),
                pick.get("kelly_units", 0.0),
                pick.get("units", 0.0),
                source,
                json.dumps(pick.get("metadata", {})),
                time.time(),
            ))
            dbmod.commit(db)
        except Exception as e:
            print(f"[AgentPipeline] Failed to log shadow pick: {e}")
    
    async def compare_with_production(self, db: Any, agent_result: PipelineResult, 
                                       production_picks: List[Dict], production_props: List[Dict],
                                       production_parlays: List[Dict]) -> Dict:
        """Compare agent output with production main.py output."""
        
        def pick_key(p):
            return (p.get("event_id"), p.get("market"), p.get("side"))
        
        agent_pick_keys = {pick_key(p) for p in agent_result.picks}
        prod_pick_keys = {pick_key(p) for p in production_picks}
        
        agent_prop_keys = {pick_key(p) for p in agent_result.props}
        prod_prop_keys = {pick_key(p) for p in production_props}
        
        agent_parlay_keys = {tuple(sorted(p.get("legs", []))) for p in agent_result.parlays}
        prod_parlay_keys = {tuple(sorted(p.get("legs", []))) for p in production_parlays}
        
        comparison = {
            "run_id": agent_result.run_id,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "picks": {
                "agent_count": len(agent_result.picks),
                "production_count": len(production_picks),
                "matching": len(agent_pick_keys & prod_pick_keys),
                "agent_only": len(agent_pick_keys - prod_pick_keys),
                "production_only": len(prod_pick_keys - agent_pick_keys),
                "overlap_pct": 0,
            },
            "props": {
                "agent_count": len(agent_result.props),
                "production_count": len(production_props),
                "matching": len(agent_prop_keys & prod_prop_keys),
                "agent_only": len(agent_prop_keys - prod_prop_keys),
                "production_only": len(prod_prop_keys - agent_prop_keys),
                "overlap_pct": 0,
            },
            "parlays": {
                "agent_count": len(agent_result.parlays),
                "production_count": len(production_parlays),
                "matching": len(agent_parlay_keys & prod_parlay_keys),
                "agent_only": len(agent_parlay_keys - prod_parlay_keys),
                "production_only": len(prod_parlay_keys - agent_parlay_keys),
                "overlap_pct": 0,
            },
        }
        
        # Calculate overlap percentages
        for cat in ["picks", "props", "parlays"]:
            total = comparison[cat]["agent_count"] + comparison[cat]["production_count"]
            if total > 0:
                comparison[cat]["overlap_pct"] = round(
                    2 * comparison[cat]["matching"] / total * 100, 1
                )
        
        # Log comparison
        self._comparison_log.append(comparison)
        
        # Persist comparison
        try:
            db.execute("""
                INSERT INTO pipeline_comparison (
                    run_id, ts, picks_agent, picks_prod, picks_match, picks_overlap_pct,
                    props_agent, props_prod, props_match, props_overlap_pct,
                    parlays_agent, parlays_prod, parlays_match, parlays_overlap_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                agent_result.run_id,
                time.time(),
                comparison["picks"]["agent_count"],
                comparison["picks"]["production_count"],
                comparison["picks"]["matching"],
                comparison["picks"]["overlap_pct"],
                comparison["props"]["agent_count"],
                comparison["props"]["production_count"],
                comparison["props"]["matching"],
                comparison["props"]["overlap_pct"],
                comparison["parlays"]["agent_count"],
                comparison["parlays"]["production_count"],
                comparison["parlays"]["matching"],
                comparison["parlays"]["overlap_pct"],
            ))
            dbmod.commit(db)
        except Exception as e:
            print(f"[AgentPipeline] Failed to persist comparison: {e}")
        
        return comparison
    
    def print_comparison(self, comparison: Dict) -> None:
        """Print formatted comparison to stdout."""
        print("\n" + "=" * 60)
        print(f"PIPELINE COMPARISON — {comparison['run_id']}")
        print("=" * 60)
        
        for cat in ["picks", "props", "parlays"]:
            c = comparison[cat]
            print(f"\n{cat.upper()}:")
            print(f"  Agent:       {c['agent_count']}")
            print(f"  Production:  {c['production_count']}")
            print(f"  Matching:    {c['matching']} ({c['overlap_pct']}% overlap)")
            print(f"  Agent only:  {c['agent_only']}")
            print(f"  Prod only:   {c['production_only']}")
        
        print("=" * 60 + "\n")
    
    async def shutdown(self) -> None:
        """Shutdown the pipeline."""
        if self.orchestrator:
            await self.orchestrator.shutdown()
        print("[AgentPipeline] Shutdown complete")


# Global pipeline instance
_pipeline: Optional[AgentPipeline] = None


async def get_pipeline(config: Dict = None) -> AgentPipeline:
    """Get or create global pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = AgentPipeline(config)
        await _pipeline.initialize()
    return _pipeline


async def run_agent_pipeline(db: Any, cfg: Dict, budget: float, context: Dict) -> PipelineResult:
    """Convenience function to run agent pipeline."""
    pipeline = await get_pipeline()
    return await pipeline.run(db, cfg, budget, context)


async def init_agent_pipeline() -> AgentPipeline:
    """Initialize agent pipeline (for sidecar mode)."""
    return await get_pipeline()


async def run_agent_pipeline_only(cfg: Dict) -> PipelineResult:
    """Run ONLY the agent pipeline (no production pipeline)."""
    db = dbmod.connect()
    dbmod.migrate(db)
    
    pipeline = await get_pipeline()
    
    # Build minimal context
    context = {"mode": "agent_only"}
    budget = cfg.get("credit_budget_per_day", 100)
    
    result = await pipeline.run(db, cfg, budget, context)
    
    # Print result
    print(f"\nAgent Pipeline Only Result:")
    print(f"  Success: {result.success}")
    print(f"  Picks: {len(result.picks)}")
    print(f"  Props: {len(result.props)}")
    print(f"  Parlays: {len(result.parlays)}")
    print(f"  Time: {result.execution_time:.1f}s")
    if result.errors:
        print(f"  Errors: {result.errors}")
    
    return result


# ============================================================
# Shadow Table Schema (run once at startup)
# ============================================================

SHADOW_TABLES_SQL = """
-- Agent picks shadow table (for sidecar comparison)
CREATE TABLE IF NOT EXISTS agent_picks_shadow (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    side TEXT NOT NULL,
    line REAL,
    price INTEGER,
    edge REAL,
    model_prob REAL,
    confidence REAL,
    bet_type TEXT,
    kelly_units REAL,
    units REAL,
    source TEXT,
    metadata TEXT,
    ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_picks_shadow_run ON agent_picks_shadow(run_id);
CREATE INDEX IF NOT EXISTS idx_agent_picks_shadow_event ON agent_picks_shadow(event_id, market, side);

-- Pipeline comparison log
CREATE TABLE IF NOT EXISTS pipeline_comparison (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts REAL NOT NULL,
    picks_agent INTEGER,
    picks_prod INTEGER,
    picks_match INTEGER,
    picks_overlap_pct REAL,
    props_agent INTEGER,
    props_prod INTEGER,
    props_match INTEGER,
    props_overlap_pct REAL,
    parlays_agent INTEGER,
    parlays_prod INTEGER,
    parlays_match INTEGER,
    parlays_overlap_pct REAL
);

CREATE INDEX IF NOT EXISTS idx_pipeline_comparison_run ON pipeline_comparison(run_id);
"""