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
        choices=["scheduled", "live", "snapshot", "backtest"],
        default="scheduled",
        help="Run mode: scheduled (one cycle), live (24/7 persistent), snapshot (odds fetch only), or backtest (walk-forward validation)"
    )
    parser.add_argument(
        "--backtest-sport",
        type=str,
        default=None,
        help="Sport for backtest (e.g., basketball_nba, americanfootball_nfl)"
    )
    parser.add_argument(
        "--backtest-market",
        type=str,
        default=None,
        help="Market for backtest (e.g., spreads, totals, h2h, player_points)"
    )
    parser.add_argument(
        "--backtest-start",
        type=str,
        default=None,
        help="Backtest start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--backtest-end",
        type=str,
        default=None,
        help="Backtest end date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--backtest-mode",
        type=str,
        choices=["walk_forward", "expanding_window", "fixed_window", "monte_carlo"],
        default="walk_forward",
        help="Backtest mode"
    )
    parser.add_argument(
        "--backtest-report",
        action="store_true",
        help="Generate backtest report to Telegram"
    )
    parser.add_argument(
        "--export-model-cards",
        action="store_true",
        help="Export prop model cards with feature importance to JSON"
    )
    parser.add_argument(
        "--model-card-output",
        type=str,
        default="model_cards",
        help="Output directory for model cards"
    )
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Run signal ablation studies"
    )
    parser.add_argument(
        "--ablation-output",
        type=str,
        default="ablation_results.json",
        help="Output file for ablation results"
    )
    parser.add_argument(
        "--clean-dead-signals",
        action="store_true",
        help="Remove dead signals (hit pct near 50) from registry"
    )
    parser.add_argument(
        "--dead-signal-threshold",
        type=float,
        default=0.02,
        help="Hit pct correlation threshold for dead signal removal"
    )
    parser.add_argument(
        "--rotate-secrets",
        action="store_true",
        help="Rotate API keys and secrets in .env file"
    )
    parser.add_argument(
        "--secret-name",
        type=str,
        default=None,
        help="Specific secret to rotate (e.g., ODDS_API_KEY)"
    )
    parser.add_argument(
        "--dry-run-ci",
        action="store_true",
        help="Run dry-run mode for CI gate (exits 0 on success)"
    )
    parser.add_argument(
        "--migrate-schema",
        action="store_true",
        help="Run database schema migrations"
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

    async def run_backtest(self) -> int:
        """Run walk-forward backtest and optionally report to Telegram."""
        if not self.args.backtest_sport:
            print("ERROR: --backtest-sport required (e.g., basketball_nba)")
            return 1
        if not self.args.backtest_market:
            print("ERROR: --backtest-market required (e.g., spreads, totals, h2h, player_points)")
            return 1
        
        print(f"[UnifiedOrchestrator] Starting BACKTEST mode")
        print(f"  Sport: {self.args.backtest_sport}")
        print(f"  Market: {self.args.backtest_market}")
        print(f"  Mode: {self.args.backtest_mode}")
        print(f"  Start: {self.args.backtest_start or '1 year ago'}")
        print(f"  End: {self.args.backtest_end or 'today'}")
        print(f"  Report to Telegram: {self.args.backtest_report}")
        
        # Run database migration first
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[UnifiedOrchestrator] Database migrated")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        try:
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Get backtester agent
            backtester = self.orchestrator.agents.get("backtester")
            if not backtester:
                print("ERROR: BacktesterAgent not found in orchestrator")
                return 1
            
            # Run backtest
            result = await backtester.run_backtest(
                sport=self.args.backtest_sport,
                market=self.args.backtest_market,
                start_date=self.args.backtest_start,
                end_date=self.args.backtest_end,
                config_override={"mode": self.args.backtest_mode}
            )
            
            # Print results
            print(f"\n=== BACKTEST RESULT ===")
            print(f"Sport/Market: {result.config_name}")
            print(f"Passed: {result.passed}")
            print(f"Total Return: {result.total_return:+.2%}")
            print(f"Sharpe Ratio: {result.sharpe_ratio:+.2f}")
            print(f"Max Drawdown: {result.max_drawdown:.2%}")
            print(f"Hit Rate: {result.hit_rate:.1%}")
            print(f"Total Picks: {result.total_picks}")
            print(f"Avg Edge: {result.avg_edge:+.2%}")
            if result.failure_reasons:
                print(f"Failures: {', '.join(result.failure_reasons)}")
            if result.metadata:
                print(f"Param Stability: {result.metadata.get('parameter_stability', 'N/A')}")
            
            # Send to Telegram if requested
            if self.args.backtest_report:
                from ..notify import push
                msg = (
                    f"Backtest: {self.args.backtest_sport} {self.args.backtest_market} ({self.args.backtest_mode})\n"
                    f"Return: {result.total_return:+.2%} | Sharpe: {result.sharpe_ratio:+.2f} | DD: {result.max_drawdown:.2%}\n"
                    f"Hit: {result.hit_rate:.1%} | Picks: {result.total_picks} | Edge: {result.avg_edge:+.2%}\n"
                    f"Passed: {'✅' if result.passed else '❌'}"
                )
                push(f"StatScout Backtest", msg)
                print("[UnifiedOrchestrator] Backtest report sent to Telegram")
            
            await self.orchestrator.stop()
            return 0 if result.passed else 1
            
        except Exception as e:
            print(f"Backtest run failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1

    async def export_model_cards(self) -> int:
        """Export prop model cards with feature importance to JSON."""
        import os
        import json
        from pathlib import Path
        
        output_dir = Path(self.args.model_card_output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[UnifiedOrchestrator] Exporting model cards to {output_dir}")
        
        # Run database migration first
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[UnifiedOrchestrator] Database migrated")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        try:
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Get PlayerPropTransformerAgent (has the ensemble)
            prop_transformer = self.orchestrator.agents.get("player_prop_transformer")
            if not prop_transformer:
                print("ERROR: PlayerPropTransformerAgent not found in orchestrator")
                return 1
            
            # Get ensemble model
            ensemble = getattr(prop_transformer, 'ensemble', None)
            if not ensemble:
                print("ERROR: PropEnsembleModel not found in PlayerPropTransformerAgent")
                return 1
            
            # Get feature names from feature store
            feature_names = []
            feature_store = self.orchestrator.agents.get("feature_store")
            if feature_store:
                # Try to get feature names from feature store
                try:
                    feature_names = list(feature_store._feature_names) if hasattr(feature_store, '_feature_names') else []
                except:
                    pass
            
            # Default feature names for props
            if not feature_names:
                feature_names = [
                    "recent_form", "vs_defense", "game_total", "rest_days",
                    "density", "weather", "side", "injury_flags",
                    "home_away", "opponent_rank", "pace", "referee_ftr"
                ]
            
            # Sports and markets to export
            prop_sports_markets = [
                ("basketball_nba", "player_points"),
                ("basketball_nba", "player_rebounds"),
                ("basketball_nba", "player_assists"),
                ("americanfootball_nfl", "player_pass_yds"),
                ("americanfootball_nfl", "player_rush_yds"),
                ("americanfootball_nfl", "player_receptions"),
                ("icehockey_nhl", "player_shots_on_goal"),
                ("icehockey_nhl", "player_points"),
                ("baseball_mlb", "batter_hits"),
                ("baseball_mlb", "pitcher_strikeouts"),
            ]
            
            for sport, market in prop_sports_markets:
                try:
                    # Get validation metrics from DB if available
                    val_metrics = {}
                    try:
                        rows = dbmod.connect().execute("""
                            SELECT AVG(edge) as avg_edge, AVG(model_prob) as avg_model_prob,
                                   COUNT(*) as n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END)*1.0/COUNT(*) as hit_rate
                            FROM prop_picks
                            WHERE sport=? AND market=? AND paper=0 AND result IN ('win','loss')
                        """, (sport, market)).fetchone()
                        if rows and rows["n"] > 0:
                            val_metrics = {
                                "avg_edge": rows["avg_edge"],
                                "avg_model_prob": rows["avg_model_prob"],
                                "n": rows["n"],
                                "hit_rate": rows["hit_rate"],
                            }
                    except:
                        pass
                    
                    # Generate model card
                    card = ensemble.get_model_card(sport, market, val_metrics)
                    
                    # Export feature importance
                    fi = ensemble.export_feature_importance(feature_names)
                    card["feature_importance"] = fi
                    
                    # Save to file
                    filename = f"{sport}_{market}_model_card.json"
                    filepath = output_dir / filename
                    with open(filepath, 'w') as f:
                        json.dump(card, f, indent=2)
                    
                    print(f"  Exported: {filepath}")
                    
                except Exception as e:
                    print(f"  Failed {sport} {market}: {e}")
            
            # Also create a summary index
            index = {
                "exported_at": __import__('datetime').datetime.utcnow().isoformat() + "Z",
                "total_models": len(prop_sports_markets),
                "models": [f"{s}_{m}" for s, m in prop_sports_markets],
            }
            with open(output_dir / "index.json", 'w') as f:
                json.dump(index, f, indent=2)
            
            print(f"\n[UnifiedOrchestrator] Model cards exported to {output_dir}")
            print(f"  Index: {output_dir / 'index.json'}")
            
            await self.orchestrator.stop()
            return 0
            
        except Exception as e:
            print(f"Model card export failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1

    async def run_ablation(self) -> int:
        """Run signal ablation studies and save results."""
        import json
        from pathlib import Path
        
        output_path = Path(self.args.ablation_output)
        
        print(f"[UnifiedOrchestrator] Running signal ablation studies...")
        print(f"  Output: {output_path}")
        
        # Run database migration first
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[UnifiedOrchestrator] Database migrated")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        try:
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Get SignalAttributionAgent
            signal_attr = self.orchestrator.agents.get("signal_attribution")
            if not signal_attr:
                print("ERROR: SignalAttributionAgent not found in orchestrator")
                return 1
            
            # Run ablation studies manually
            print("[UnifiedOrchestrator] Running ablation studies...")
            await signal_attr._run_ablation_studies()
            
            # Get results
            results = signal_attr._ablation_results
            
            # Save to file
            output_data = {
                "computed_at": __import__('datetime').datetime.utcnow().isoformat() + "Z",
                "total_signals_studied": len(results),
                "results": results,
            }
            
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
            
            print(f"\n[UnifiedOrchestrator] Ablation results saved to {output_path}")
            print(f"  Signals studied: {len(results)}")
            
            # Print summary
            if results:
                print("\n=== ABLATION SUMMARY ===")
                for r in results:
                    print(f"  {r['signal_name']}: PnL Δ={r.get('pnl_delta', 0):+.4f} ({r.get('pnl_pct_change', 0):+.1%}) | "
                          f"Sharpe Δ={r.get('sharpe_delta', 0):+.3f} | Win% Δ={r.get('win_rate_delta', 0):+.1%} | "
                          f"Confidence={r.get('confidence', 0):.0%} | Affected={r.get('bets_affected', 0)}")
            
            await self.orchestrator.stop()
            return 0
            
        except Exception as e:
            print(f"Ablation run failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1

    async def clean_dead_signals(self) -> int:
        """Remove dead signals (|r|<threshold hit% correlation) from registry."""
        from .. import db as dbmod
        
        threshold = self.args.dead_signal_threshold
        print(f"[UnifiedOrchestrator] Cleaning dead signals (threshold={threshold})...")
        
        # Run database migration first
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[UnifiedOrchestrator] Database migrated")
        
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        try:
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Query dead signals from v_signal_hitrate
            db = dbmod.connect()
            
            # Get signals with low hit% correlation
            rows = db.execute("""
                SELECT signal_name, sport, market, hit_rate, bets_with_signal
                FROM v_signal_hitrate
                WHERE ABS(hit_rate - 0.5) < ?
                ORDER BY ABS(hit_rate - 0.5) ASC
            """, (threshold,)).fetchall()
            
            dead_signals = []
            for row in rows:
                dead_signals.append({
                    "signal_name": row["signal_name"],
                    "sport": row["sport"],
                    "market": row["market"],
                    "hit_rate": row["hit_rate"],
                    "bets_with_signal": row["bets_with_signal"],
                    "deviation": abs(row["hit_rate"] - 0.5),
                })
            
            if not dead_signals:
                print("No dead signals found below threshold")
                return 0
            
            print(f"\n=== DEAD SIGNALS (|hit_rate - 50%| < {threshold:.0%}) ===")
            for s in dead_signals:
                print(f"  {s['signal_name']} ({s['sport']}/{s['market']}): hit_rate={s['hit_rate']:.1%}, "
                      f"bets={s['bets_with_signal']}, deviation={s['deviation']:.3f}")
            
            # Remove from registry (SignalAttributionAgent has access to SIGNAL_REGISTRY)
            signal_attr = self.orchestrator.agents.get("signal_attribution")
            if signal_attr:
                from ..signals.registry import SIGNAL_REGISTRY
                removed = 0
                for s in dead_signals:
                    if SIGNAL_REGISTRY.unregister(s["signal_name"]):
                        print(f"  Removed: {s['signal_name']}")
                        removed += 1
                    else:
                        print(f"  Not in registry: {s['signal_name']}")
                
                print(f"\nRemoved {removed} dead signals from registry")
            else:
                print("\nSignalAttributionAgent not available for registry access")
            
            await self.orchestrator.stop()
            return 0
            
        except Exception as e:
            print(f"Dead signal cleanup failed: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1

    async def rotate_secrets(self) -> int:
        """Rotate API keys and secrets in .env file."""
        import os
        from pathlib import Path
        import secrets
        
        secret_name = self.args.secret_name
        env_path = Path(".env")
        
        if not env_path.exists():
            print("ERROR: .env file not found")
            return 1
        
        # Read current .env
        env_content = env_path.read_text()
        lines = env_content.splitlines()
        
        # Secrets that can be rotated
        rotatable_secrets = {
            "ODDS_API_KEY": "The Odds API key",
            "ODDS_API_KEYS": "The Odds API keys (comma-separated)",
            "CFBD_API_KEY": "College Football Data API key",
            "BALLDONTLIE_API_KEY": "BallDontLie API key",
            "TELEGRAM_BOT_TOKEN": "Telegram bot token",
            "GEMINI_API_KEY": "Google Gemini API key",
        }
        
        if secret_name and secret_name not in rotatable_secrets:
            print(f"ERROR: Unknown secret '{secret_name}'. Rotatable: {list(rotatable_secrets.keys())}")
            return 1
        
        # Generate new secret for the specified one (or all if none specified)
        new_secrets = {}
        if secret_name:
            new_secrets[secret_name] = secrets.token_urlsafe(32)
        else:
            # Don't auto-rotate all - require explicit selection for safety
            print("ERROR: --secret-name required for safety. Rotatable secrets:")
            for k, v in rotatable_secrets.items():
                print(f"  {k}: {v}")
            return 1
        
        # Update .env file
        new_lines = []
        for line in lines:
            key = line.split("=")[0].strip() if "=" in line else None
            if key in new_secrets:
                new_lines.append(f"{key}={new_secrets[key]}")
                print(f"  Rotated {key}")
            else:
                new_lines.append(line)
        
        env_path.write_text("\n".join(new_lines) + "\n")
        print(f"[UnifiedOrchestrator] Secrets rotated. Restart required.")
        return 0

    async def dry_run_ci(self) -> int:
        """Run dry-run mode for CI gate - exits 0 on success."""
        print("[UnifiedOrchestrator] Running CI dry-run gate...")
        
        # This will run the full pipeline in dry-run mode
        os.environ["STATSCOUT_DRY_RUN"] = "1"
        
        # Validate config
        from ..config_models import validate_config_or_exit
        validate_config_or_exit(self.args.config)
        
        # Run database migration
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[CI Gate] Database migration: OK")
        
        # Create orchestrator
        config = self._build_config()
        self.orchestrator = AgentOrchestrator(config)
        
        try:
            from .event_bus import set_event_bus
            from .registry import set_registry
            set_event_bus(self.orchestrator.event_bus)
            set_registry(self.orchestrator.registry)
            
            await self.orchestrator._create_agents()
            self.orchestrator._wire_events()
            await self.orchestrator._start_all_agents()
            
            # Run one cycle in dry-run
            print("[CI Gate] Running scheduled cycle (dry-run)...")
            await self.orchestrator._run_daily_picks_cycle()
            
            # Wait for completion
            await asyncio.sleep(5.0)
            
            # Flush pending
            await self.orchestrator._flush_pending_picks()
            
            print("[CI Gate] Dry-run completed successfully")
            await self.orchestrator.stop()
            return 0
            
        except Exception as e:
            print(f"[CI Gate] FAILED: {e}", file=sys.stderr)
            if self.orchestrator:
                await self.orchestrator.stop()
            return 1

    async def migrate_schema(self) -> int:
        """Run database schema migrations."""
        print("[UnifiedOrchestrator] Running database schema migrations...")
        
        from .. import db as dbmod
        db = dbmod.connect()
        try:
            dbmod.migrate(db)
            print("[UnifiedOrchestrator] Schema migrations completed")
            return 0
        except Exception as e:
            print(f"[UnifiedOrchestrator] Migration failed: {e}", file=sys.stderr)
            return 1
        finally:
            db.close()


async def main() -> int:
    args = parse_args()
    
    # Validate config on startup
    from ..config_models import validate_config_or_exit
    validate_config_or_exit(args.config)
    
    # Set dry-run env var for agents
    if args.dry_run:
        os.environ["STATSCOUT_DRY_RUN"] = "1"
    
    orchestrator = UnifiedOrchestrator(args)
    
    # Handle export-model-cards as standalone action (not a mode)
    if args.export_model_cards:
        return await orchestrator.export_model_cards()
    
    # Handle run-ablation as standalone action (not a mode)
    if args.run_ablation:
        return await orchestrator.run_ablation()
    
    # Handle clean-dead-signals as standalone action (not a mode)
    if args.clean_dead_signals:
        return await orchestrator.clean_dead_signals()
    
    # Handle rotate-secrets as standalone action
    if args.rotate_secrets:
        return await orchestrator.rotate_secrets()
    
    # Handle dry-run-ci as standalone action (CI gate)
    if args.dry_run_ci:
        return await orchestrator.dry_run_ci()
    
    # Handle migrate-schema as standalone action
    if args.migrate_schema:
        return await orchestrator.migrate_schema()
    
    if args.mode == "scheduled":
        return await orchestrator.run_scheduled()
    elif args.mode == "live":
        return await orchestrator.run_live()
    elif args.mode == "snapshot":
        return await orchestrator.run_snapshot()
    elif args.mode == "backtest":
        return await orchestrator.run_backtest()
    else:
        print(f"Unknown mode: {args.mode}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))