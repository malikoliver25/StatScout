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
        choices=["scheduled", "live"],
        default="scheduled",
        help="Run mode: scheduled (one cycle) or live (24/7 persistent)"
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
                    "kelly_sizing",
                    "regime_detection",
                    "prop_correlation",
                    "model_drift",
                    "online_calibration",
                    "risk_parity_cvar",
                    "void_rules",
                    "late_swap",
                    "schedule",
                    "injury_impact",
                    "clv_attribution",
                    "alternative_data",  # Weather, injuries (no Odds API)
                    "budget_pacing",      # Budget/pace management
                    "picks_agent",        # Pick generation
                    "notification_agent", # Notifications
                    "retention_agent",    # Data retention cleanup
                ]
            else:  # live mode
                # In-play only - uses WebSocket feeds, NO Odds API
                enabled = [
                    "feature_store",
                    "feature_computation",  # Stats only, no odds fetch
                    "signal_attribution",
                    "kelly_sizing",
                    "regime_detection",
                    "prop_correlation",
                    "online_calibration",
                    "risk_parity_cvar",
                    "live_betting",        # WebSocket to 5 books
                    "news_sentiment",      # Twitter/RSS
                    "microstructure",      # VPIN, adverse selection
                    "alternative_data",    # Weather, venue (no odds)
                    "void_rules",
                    "late_swap",
                    "schedule",
                    "injury_impact",
                    "clv_attribution",
                ]
        
        # Build agent configs from environment
        cfg = load_config(self.args.config)
        agent_configs = {
            "picks_agent": {"max_picks": cfg.picks.max_picks},
            "orchestrator": {"max_props_per_event": cfg.props.max_props_per_event},
        }
        
        # Budget/pace for scheduled mode
        if self.args.mode == "scheduled":
            agent_configs["signal_attribution"] = {
                "budget_per_run": self.args.budget_per_run,
                "pace_override": self.args.pace_override,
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
        self.orchestrator = AgentOrchestrator(config)
        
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
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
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
    else:
        return await orchestrator.run_live()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))