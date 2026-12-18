#!/usr/bin/env python3
"""
Unified StatScout Orchestrator CLI

Modes:
  --mode scheduled   Run one pick generation cycle and exit (for GitHub Actions/cron)
  --mode live        Run 24/7 persistent with WebSocket connections
"""
import argparse
import asyncio
import os
import signal
import sys
from typing import Optional

from .orchestrator import AgentOrchestrator, OrchestratorConfig
from .base import AgentConfig
from ..config_models import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StatScout Unified Orchestrator")
    parser.add_argument(
        "--mode",
        choices=["scheduled", "live", "snapshot"],
        default="scheduled",
        help="Run mode: scheduled (one cycle), live (24/7 persistent), or snapshot (odds fetch only)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to orchestrator config YAML (optional)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in dry-run mode (no API calls, no bets placed)"
    )
    parser.add_argument(
        "--budget-per-run",
        type=float,
        default=260.0,
        help="Budget per run in dollars (for scheduled mode)"
    )
    parser.add_argument(
        "--pace-override",
        action="store_true",
        help="Ignore pace caps (for manual runs)"
    )
    parser.add_argument(
        "--enabled-agents",
        type=str,
        default=None,
        help="Comma-separated list of agents to enable (default: all)"
    )
    return parser.parse_args()


class UnifiedOrchestrator:
    """Wrapper that adds scheduled/live modes to AgentOrchestrator."""
    
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.orchestrator: Optional[AgentOrchestrator] = None
        self._shutdown_event = asyncio.Event()
        
    def _build_config(self) -> OrchestratorConfig:
        """Build orchestrator config from CLI args and environment."""
        # Parse enabled agents - default sets per mode
        if self.args.enabled_agents:
            enabled = [a.strip() for a in self.args.enabled_agents.split(",")]
        else:
            if self.args.mode == "scheduled":
                # Pre-game analysis only - uses Odds API tokens
                enabled = [
                    "feature_store",
                    "feature_computation", 
                    "signal_attribution",
                    "risk_engine",        # Unified risk engine
                    "data_quality",       # Data quality gates
                    "config_integration", # Hot-reload config
                    "regime_detection",
                    "prop_correlation",
                    "player_prop_transformer",
                    "model_selector",
                    "ab_testing",
                    "population_training",
                    "model_drift",
                    "online_calibration",     # Model calibration
                    "portfolio_construction", # Position sizing & correlation
                    "void_rules",
                    "late_swap",
                    "schedule",
                    "injury_impact",
                    "clv_attribution",
                    "alternative_data",  # Weather, injuries (no Odds API)
                    "news_sentiment",     # Twitter/RSS
                    "microstructure",     # VPIN, adverse selection
                    "budget_pacing",      # Budget/pace management
                    "picks_agent",        # Pick generation
                    "notification_agent", # Notifications
                    "retention_agent",    # Data retention cleanup
                ]
            elif self.args.mode == "snapshot":
                # Odds snapshot only - fetch and write, no scoring
                enabled = [
                    "feature_store",
                    "feature_computation",  # Stats + odds fetch
                    "signal_attribution",   # Light scoring for line move attribution
                ]
            else:  # live mode - same as scheduled but with live gates
                enabled = [
                    "feature_store",
                    "feature_computation",  # Stats + odds fetch
                    "signal_attribution",
                    "risk_engine",        # Unified risk (uses live_gates)
                    "regime_detection",
                    "prop_correlation",
                    "player_prop_transformer",
                    "model_selector",
                    "online_calibration",
                    "news_sentiment",      # Twitter/RSS
                    "microstructure",      # VPIN, adverse selection
                    "alternative_data",    # Weather, venue (no odds)
                    "void_rules",
                    "late_swap",
                    "schedule",
                    "injury_impact",
                    "clv_attribution",
                    "portfolio_construction",
                    "execution",
                    "broker_agent",
                    "broker_adapter",
                    "notification_agent",  # Live pick alerts
                ]
        
        # Build agent configs from environment
        cfg = load_config(self.args.config)
        # Always load live_gates - needed for scheduled runs with live games
        live_gates = cfg.get("live_gates", {})
        
        agent_configs = {
            "picks_agent": {
                "max_picks": cfg.picks.max_picks,
                "min_edge_to_pick": live_gates.get("min_edge_to_pick", 0.05),
                "max_edge_to_pick": live_gates.get("max_edge_to_pick", 0.15),
                "min_model_prob": live_gates.get("min_model_prob", 0.55),
                "max_model_prob": live_gates.get("max_model_prob", 0.90),
                "min_consensus": live_gates.get("min_consensus", 0.40),
            },
            "orchestrator": {"max_props_per_event": cfg.props.max_props_per_event},
        }
        
        # Budget/pace for scheduled mode (also used for live mode runs)
        if self.args.mode in ("scheduled", "live"):
            agent_configs["signal_attribution"] = {
                "budget_per_run": self.args.budget_per_run,
                "pace_override": self.args.pace_override,
            }
            agent_configs["player_prop_transformer"] = {
                "enabled": True,
            }
        
        # Risk engine config (shared, live mode overrides via live_gates)
        # live_gates already loaded above
        
        # Base risk engine config
        agent_configs["risk_engine"] = {
            "risk_budgets": {
                "daily_loss_units": 10.0,
                "weekly_loss_units": 20.0,
                "max_drawdown_pct": 0.15,
                "max_per_event_units": 2.0,
                "max_per_sport_units": 5.0,
                "max_correlated_units": 3.0,
                "kelly_fraction": 0.125,
                "props_kelly_fraction": 0.025,
                "parlay_kelly_fraction": 0.05,
                # Pre-game edge/prob bounds (used when not in live mode)
                "min_edge_to_pick": 0.05,
                "max_edge_to_pick": 0.15,
                "min_model_prob": 0.55,
                "max_model_prob": 0.95,
            },
        }
        
        # Live mode additions
        if self.args.mode == "live":
            cfg = load_config(self.args.config)
            live_gates = cfg.get("live_gates", {})
            agent_configs["risk_engine"]["risk_budgets"].update({
                "daily_loss_units": 5.0,        # Tighter for live
                "weekly_loss_units": 15.0,
                "max_drawdown_pct": 0.10,
                "max_per_event_units": 1.0,     # Lower for live
                "max_per_sport_units": 3.0,
                "max_correlated_units": 2.0,
                "kelly_fraction": 0.125,
                "props_kelly_fraction": 0.025,
                "parlay_kelly_fraction": 0.05,
            })
            agent_configs["risk_engine"]["live_gates"] = live_gates
            agent_configs["risk_engine"]["live_mode"] = True
            # Portfolio construction for live
            agent_configs["portfolio_construction"] = {
                "max_positions": 20,
                "correlation_limit": 0.7,
                "rebalance_threshold": 0.05,
            }
            # Execution config
            agent_configs["execution"] = {
                "default_broker": "pinnacle",
                "timeout_seconds": 5,
                "retry_attempts": 2,
            }
            # Broker agent config - only use available brokers with adapters
            agent_configs["broker_agent"] = {
                "brokers": ["pinnacle", "betfair", "prophetex"],
                "default_broker": "pinnacle",
            }
            # Broker adapter config (placeholder - actual creds from env)
            agent_configs["broker_adapter"] = {
                "dry_run": os.environ.get("STATSCOUT_DRY_RUN") == "1",
            }
        
        # Dry run mode
        if self.args.dry_run or os.environ.get("STATSCOUT_DRY_RUN") == "1":
            for agent in enabled:
                if agent not in agent_configs:
                    agent_configs[agent] = {}
                agent_configs[agent]["dry_run"] = True
        
        return OrchestratorConfig(
            enabled_agents=enabled,
            agent_configs=agent_configs
        )
    
    async def run_scheduled(self) -> int:
        """Run one pick generation cycle and exit."""
        print(f"[UnifiedOrchestrator] Starting SCHEDULED mode (dry_run={self.args.dry_run})")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config, live_mode=False)
        
        # Override start to run once and exit
        original_start = self.orchestrator.start
        
        async def scheduled_start():
            print("Starting StatScout Agent Orchestrator (scheduled mode)...")
            
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Initialize pending collections
            self.orchestrator._pending_picks = []
            self.orchestrator._pending_props = []
            self.orchestrator._pending_parlays = []
            
            # Run ONE daily picks cycle
            print("Running scheduled pick generation cycle...")
            await self.orchestrator._run_daily_picks_cycle()
            
            # Wait for picks to flow through pipeline
            await asyncio.sleep(5.0)
            
            # Flush pending picks
            await self.orchestrator._flush_pending_picks()
            
            # Print summary
            await self._print_cycle_summary()
            
            # Clean shutdown
            await self.orchestrator.stop()
            print("Scheduled cycle complete.")
        
        try:
            await scheduled_start()
            return 0
        except Exception as e:
            print(f"Scheduled run failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1
    
    async def run_live(self) -> int:
        """Run 24/7 persistent mode."""
        print(f"[UnifiedOrchestrator] Starting LIVE mode (dry_run={self.args.dry_run})")
        
        # Validate required credentials for live mode
        if not self.args.dry_run:
            missing_creds = []
            # Pinnacle (required for live betting)
            if not os.environ.get("PINNACLE_USERNAME") or not os.environ.get("PINNACLE_PASSWORD"):
                missing_creds.append("PINNACLE_USERNAME/PINNACLE_PASSWORD")
            # Betfair (optional but recommended)
            if not os.environ.get("BETFAIR_APP_KEY"):
                missing_creds.append("BETFAIR_APP_KEY (optional)")
            # DraftKings/FanDuel/BetMGM (US books)
            if not os.environ.get("DRAFTKINGS_CLIENT_ID") and not os.environ.get("FANDUEL_CLIENT_ID") and not os.environ.get("BETMGM_API_KEY"):
                missing_creds.append("At least one US book credential (DRAFTKINGS_CLIENT_ID, FANDUEL_CLIENT_ID, BETMGM_API_KEY)")
            
            if missing_creds:
                print(f"[UnifiedOrchestrator] WARNING: Missing credentials: {', '.join(missing_creds)}")
                print("[UnifiedOrchestrator] Live mode will run in degraded mode (dry-run only)")
                # Force dry_run mode if critical creds missing
                if "PINNACLE_USERNAME/PINNACLE_PASSWORD" in missing_creds:
                    os.environ["STATSCOUT_DRY_RUN"] = "1"
                    self.args.dry_run = True
                    print("[UnifiedOrchestrator] Forced dry_run=True due to missing Pinnacle credentials")
        
        # Run database migration first
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[UnifiedOrchestrator] Database migrated")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config, live_mode=True)
        
        # Set up signal handlers for graceful shutdown
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: self._shutdown_event.set())
        
        try:
            # Start the orchestrator (runs until shutdown_event)
            await self.orchestrator.start()
            return 0
        except asyncio.CancelledError:
            print("Live mode cancelled")
            return 0
        except Exception as e:
            print(f"Live run failed: {e}", file=sys.stderr)
            return 1
    
    async def run_snapshot(self) -> int:
        """Run odds snapshot - fetch and write, then exit."""
        print(f"[UnifiedOrchestrator] Starting SNAPSHOT mode (dry_run={self.args.dry_run})")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        async def snapshot_start():
            print("Starting StatScout Agent Orchestrator (snapshot mode)...")
            
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Run one feature fetch cycle (odds + stats)
            await self.orchestrator._run_daily_picks_cycle()
            
            # Wait for fetches to complete
            await asyncio.sleep(3.0)
            
            # Clean shutdown
            await self.orchestrator.stop()
            print("Snapshot cycle complete.")
        
        try:
            await snapshot_start()
            return 0
        except Exception as e:
            print(f"Snapshot run failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1
    
    async def _print_cycle_summary(self) -> None:
        """Print summary of picks generated in this cycle."""
        if not self.orchestrator:
            return
            
        try:
            from .. import db as dbmod
            db = dbmod.connect()
            # Get recent picks from this run
            rows = db.execute("""
                SELECT sport, market, outcome, entry_price, units, clv_delta, ts
                FROM picks 
                WHERE ts > (SELECT COALESCE(MAX(ts), 0) - 3600 FROM picks)
                ORDER BY ts DESC
                LIMIT 20
            """).fetchall()
            
            if rows:
                print(f"\n=== PICKS GENERATED THIS CYCLE ({len(rows)}) ===")
                for r in rows:
                    clv_str = f" CLV:{r['clv_delta']:+.1%}" if r['clv_delta'] else ""
                    print(f"  {r['sport']} | {r['market']} | {r['outcome']} @ {r['entry_price']} | {r['units']:.2f}u{clv_str}")
            else:
                print("\n=== NO PICKS GENERATED THIS CYCLE ===")
        except Exception as e:
            print(f"Summary error: {e}")


async def main() -> int:
    args = parse_args()
    
    # Set dry-run env var for agents
    if args.dry_run:
        os.environ["STATSCOUT_DRY_RUN"] = "1"
    
    orchestrator = UnifiedOrchestrator(args)
    
    if args.mode == "scheduled":
        return await orchestrator.run_scheduled()
    elif args.mode == "live":
        return await orchestrator.run_live()
    elif args.mode == "snapshot":
        return await orchestrator.run_snapshot()
    else:
        print(f"Unknown mode: {args.mode}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))