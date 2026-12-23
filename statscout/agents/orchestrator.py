"""
Agent Orchestrator - Wires all agents via EventBus and manages lifecycle.
"""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from typing import Set
import asyncio
import datetime
import os
import signal
import sys

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus, set_event_bus
from .registry import AgentRegistry, get_registry, set_registry
from .portfolio_manager import PortfolioManagerAgent, create_portfolio_manager
from .market_maker import MarketMakerAgent, create_market_maker
from .line_watcher import LineWatcherAgent, create_line_watcher
from .backtester import BacktesterAgent, create_backtester
from .sgp_builder import SGPBuilderAgent, create_sgp_builder
from .news_sentiment import NewsSentimentAgent, create_news_sentiment_agent
from .budget_pacing import BudgetPacingAgent, create_budget_pacing_agent
from .picks_agent import PicksAgent, create_picks_agent
from .notification_agent import NotificationAgent, create_notification_agent
from .retention_agent import RetentionAgent, create_retention_agent
from .prop_correlation import PropCorrelationEngineAgent, create_prop_correlation_engine
from .regime_detection import RegimeDetectionAgent, create_regime_detection
from .sharp_money import SharpMoneyTrackerAgent, create_sharp_money_tracker
from .kelly_sizing import KellySizingAgent, create_kelly_sizing_agent
from .portfolio_construction import PortfolioConstructionAgent, create_portfolio_construction_agent
from .execution import ExecutionAgent, create_execution_agent
from .live_risk import LiveRiskAgent, create_live_risk_agent
from .feature_store import FeatureStoreAgent, create_feature_store
from .ml_pipeline import MLPipelineAgent, create_ml_pipeline
from .explainability import ExplainabilityAgent, create_explainability_dashboard
from .graph_neural_network import GraphNeuralNetworkAgent, create_graph_neural_network_agent
from .convolutional_attention import ConvolutionalAttentionAgent, create_convolutional_attention_agent
from .match_comparison_transformer import MatchComparisonTransformerAgent, create_match_comparison_transformer_agent
from .void_rules import VoidRulesAgent, create_void_rules_agent, LateSwapAgent, create_late_swap_agent
from .schedule_agent import ScheduleAgent, create_schedule_agent
from .injury_impact import InjuryImpactAgent, create_injury_impact_agent
from .signal_attribution import SignalAttributionAgent, create_signal_attribution_agent
from .feature_computation import FeatureComputationAgent, create_feature_computation_agent
from .clv_attribution import CLVAttributionAgent, create_clv_attribution_agent
from .alternative_data import AlternativeDataAgent, create_alternative_data_agent
from .microstructure import MarketMicrostructureAgent, create_microstructure_agent
from .live_betting import LiveBettingAgent, create_live_betting_agent
from ..notify import send_agent_alert
from ..notification_hub import NotificationHub, NotificationTemplate, ChannelType, send_notification


@dataclass
class OrchestratorConfig:
    """Configuration for the agent orchestrator."""
    # Which agents to start
    enabled_agents: List[str] = field(default_factory=lambda: [
        "portfolio_manager",
        "market_maker", 
        "line_watcher",
        "backtester",
        "sgp_builder",
        "live_betting",
        "prop_correlation",
        "regime_detection",
        "sharp_money",
        "kelly_sizing",
        "portfolio_construction",
        "execution",
        "live_risk",
        "feature_store",
        "ml_pipeline",
        "explainability",
        "gate_agent",  # Tier 2.5: Gates & Filters (replaces inline main.py logic)
        "performance_dashboard",  # Phase 2/4: Comparison dashboard
        "alpha_coordinator",  # Tier 3: Alpha signal coordination (replaces inline scoring)
        "config_integration",  # ConfigService hot-reload for gates
        "model_selector",  # Tier 4: Model Registry selection & A/B testing
        "observability_integration",  # Full observability for all agents
        # Void rules and late swap handling
        "void_rules",
        "late_swap",
        "schedule",
        "injury_impact",
        "signal_attribution",
        "feature_computation",
        "clv_attribution",
        "alternative_data",
        # Research-Backed Big Wins (Tier 5)
        "rl_live_wagering",
        "dynamic_wager_placement",
        "transfer_learning",
        "social_intelligence",
        "profitability_optimization",
        # Bleeding-Edge Research (Tier 6 - Oct 2025)
        "graph_neural_network",
        "convolutional_attention",
        "match_comparison_transformer",
        # Additional Advanced Agents
        "ensemble_stacking",
        "active_learning",
        "bayesian_uncertainty",
        "player_prop_transformer",
        "quantum_portfolio",
        # Model Quality & Risk Agents
        "model_drift",
        "online_calibration",
        "risk_parity_cvar",
        # New Sharp/Market Agents
        "sharp_book_tracker",
        "closing_line_analyzer",
        "arbitrage_detector",
        "weather_impact",
        "injury_replacement",
    ])
    
    # Agent-specific configs
    agent_configs: Dict[str, Dict] = field(default_factory=dict)
    
    # Global settings
    shutdown_timeout: float = 30.0
    health_check_interval: int = 60


class AgentOrchestrator:
    """
    Orchestrates all StatScout agents.
    
    Responsibilities:
    - Initialize EventBus and AgentRegistry
    - Create and start all configured agents
    - Wire agents via EventBus subscriptions
    - Handle graceful shutdown
    - Health monitoring
    - Signal handling
    """
    
    def __init__(self, config: OrchestratorConfig = None, live_mode: bool = False):
        self.config = config or OrchestratorConfig()
        self.event_bus = EventBus()
        self.registry = AgentRegistry(self.event_bus)
        self.agents: Dict[str, Any] = {}
        self._shutdown_event = asyncio.Event()
        self._health_check_task: Optional[asyncio.Task] = None
        self._live_mode = live_mode
    
    async def start(self) -> None:
        """Start the orchestrator and all agents."""
        print("Starting StatScout Agent Orchestrator...")
        
        # Run database migration first
        from .. import db as dbmod
        db = dbmod.connect()
        dbmod.migrate(db)
        db.close()
        print("[Orchestrator] Database migrated")
        
        # Set global instances
        from .event_bus import set_event_bus
        from .registry import set_registry
        set_event_bus(self.event_bus)
        set_registry(self.registry)
        
        # Create agents
        await self._create_agents()
        
        # Wire event subscriptions
        self._wire_events()
        
        # Start all agents
        await self._start_all_agents()
        
        # Initialize pending collections
        self._pending_picks = []
        self._pending_props = []
        self._pending_parlays = []
        
        # Start health monitoring
        self._health_check_task = asyncio.create_task(self._health_monitor())
        
        # Start daily picks scheduler (3 runs/day)
        self._daily_scheduler_task = asyncio.create_task(self._daily_picks_scheduler())
        
        print(f"Orchestrator started with {len(self.agents)} agents")
        
        # Wait for shutdown signal
        await self._shutdown_event.wait()
    
    async def _daily_picks_scheduler(self) -> None:
        """Run pick generation cycle 3x per day at scheduled intervals."""
        # Run at: 14:00 UTC (morning US), 20:00 UTC (early afternoon US), 02:00 UTC (late night US)
        run_hours = [14, 20, 2]  # UTC hours
        
        while not self._shutdown_event.is_set():
            try:
                now = datetime.datetime.now(datetime.timezone.utc)
                current_hour = now.hour
                
                # Check if it's time for a run
                if current_hour in run_hours:
                    # Avoid duplicate runs within same hour
                    run_key = f"daily_run_{now.strftime('%Y%m%d')}_{current_hour}"
                    if not hasattr(self, '_completed_runs'):
                        self._completed_runs = set()
                    
                    if run_key not in self._completed_runs:
                        print(f"Starting scheduled pick generation run at {now.strftime('%H:%M UTC')}")
                        await self._run_daily_picks_cycle()
                        await self._flush_pending_picks()
                        self._completed_runs.add(run_key)
                        
                        # Clean old run keys (keep last 2 days)
                        cutoff = now - datetime.timedelta(days=2)
                        self._completed_runs = {
                            k for k in self._completed_runs 
                            if datetime.datetime.strptime(k.split('_')[2] + '_' + k.split('_')[3], '%Y%m%d_%H').replace(tzinfo=datetime.timezone.utc) > cutoff
                        }
                
                # Check every 5 minutes
                await asyncio.sleep(300)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Daily scheduler error: {e}")
                await asyncio.sleep(60)
        
        # Loop exited normally (shutdown event set)
        # Note: Do NOT call self.shutdown() here - that would stop the entire orchestrator
        # The scheduler task just ends when shutdown_event is set
    
    async def _create_agents(self) -> None:
        """Create all configured agents."""
        agent_factories = {
            "portfolio_manager": self._create_portfolio_manager,
            "market_maker": self._create_market_maker,
            "line_watcher": self._create_line_watcher,
            "backtester": self._create_backtester,
            "sgp_builder": self._create_sgp_builder,
            "prop_correlation": self._create_prop_correlation,
            "regime_detection": self._create_regime_detection,
            "sharp_money": self._create_sharp_money,
            "kelly_sizing": self._create_kelly_sizing,
            "feature_store": self._create_feature_store,
            "ml_pipeline": self._create_ml_pipeline,
            "explainability": self._create_explainability,
            # Tier 1: Execution & P&L
            "broker_adapter": self._create_broker_adapter,
            "order_manager": self._create_order_manager,
            "pnl_dashboard": self._create_pnl_dashboard,
            "audit_log": self._create_audit_log,
            "broker_agent": self._create_broker_agent,
            # Tier 2: Model Quality & Robustness
            "data_quality": self._create_data_quality,
            "model_drift": self._create_model_drift,
            "ab_testing": self._create_ab_testing,
            "performance_attribution": self._create_performance_attribution,
            # Tier 2.5: Gates & Filters (replaces inline main.py logic)
            # "gate_agent": self._create_gate_agent,  # DISABLED - replaced by GateCouncil
            "gate_council": self._create_gate_council,
            "layered_memory": self._create_layered_memory,
            "live_evaluation": self._create_live_evaluation,
            "config_manager": self._create_config_manager,
            "meta_learning": self._create_meta_learning,
            "causal_inference": self._create_causal_inference,
            "counterfactual": self._create_counterfactual,
            "typed_contracts": self._create_typed_contracts,
            "population_training": self._create_population_training,
            "adversarial": self._create_adversarial,
            "online_calibration": self._create_online_calibration,
            "online_pricing": self._create_online_pricing,
            "conformal_prediction": self._create_conformal_prediction,
            "risk_parity_cvar": self._create_risk_parity_cvar,
            "risk_engine": self._create_risk_engine,
            "multimodal_fusion": self._create_multimodal_fusion,
            "rl_live_wagering": self._create_rl_live_wagering,
            "dynamic_wager_placement": self._create_dynamic_wager_placement,
            "transfer_learning": self._create_transfer_learning,
            "social_intelligence": self._create_social_intelligence,
            "profitability_optimization": self._create_profitability_optimization,
            "graph_neural_network": self._create_graph_neural_network,
            "convolutional_attention": self._create_convolutional_attention,
            "match_comparison_transformer": self._create_match_comparison_transformer,
            "ensemble_stacking": self._create_ensemble_stacking,
            "active_learning": self._create_active_learning,
            "bayesian_uncertainty": self._create_bayesian_uncertainty,
            "player_prop_transformer": self._create_player_prop_transformer,
            "quantum_portfolio": self._create_quantum_portfolio,
            # Tier 2.5: Gates & Filters (replaces inline main.py logic)
            "performance_dashboard": self._create_dashboard_agent,
            # Tier 2.5: Gates & Filters (replaces inline main.py logic)
            "alpha_coordinator": self._create_alpha_coordinator,
            # Tier 2.5: Gates & Filters (replaces inline main.py logic)
            "config_integration": self._create_config_integration,
            # Tier 4: Model Selection & Registry
            "model_selector": self._create_model_selector,
            # Tier 4: Observability
            "observability_integration": self._create_observability_integration,
            # Tier 3: Advanced Alpha Sources
            "news_sentiment": self._create_news_sentiment,
            "weather_models": self._create_weather_models,
            "referee_umpire": self._create_referee_umpire,
            "market_microstructure": self._create_market_microstructure,
            "player_tracking": self._create_player_tracking,
            # New Sharp/Market Agents
            "sharp_book_tracker": self._create_sharp_book_tracker,
            "closing_line_analyzer": self._create_closing_line_analyzer,
            "arbitrage_detector": self._create_arbitrage_detector,
            "weather_impact": self._create_weather_impact,
            "injury_replacement": self._create_injury_replacement,
            # Tier 4: Infrastructure Hardening
            "circuit_breaker": self._create_circuit_breaker,
            "failover_ha": self._create_failover_ha,
            "disaster_recovery": self._create_disaster_recovery,
            "multi_portfolio": self._create_multi_portfolio,
            "void_rules": self._create_void_rules,
            "late_swap": self._create_late_swap,
            "schedule": self._create_schedule,
            "injury_impact": self._create_injury_impact,
            "signal_attribution": self._create_signal_attribution,
            "feature_computation": self._create_feature_computation,
            "clv_attribution": self._create_clv_attribution,
            "alternative_data": self._create_alternative_data,
            "microstructure": self._create_microstructure,
            "live_betting": self._create_live_betting,
            "budget_pacing": self._create_budget_pacing,
            "picks_agent": self._create_picks_agent,
            "notification_agent": self._create_notification_agent,
            "retention_agent": self._create_retention_agent,
        }
        
        for agent_name in self.config.enabled_agents:
            if agent_name in agent_factories:
                try:
                    agent = await agent_factories[agent_name]()
                    self.agents[agent_name] = agent
                    print(f"Created agent: {agent_name}")
                except Exception as e:
                    print(f"Failed to create agent {agent_name}: {e}")
            else:
                print(f"Unknown agent: {agent_name}")
    
    async def _create_portfolio_manager(self):
        from .portfolio_manager import create_portfolio_manager
        config = AgentConfig(
            name="PortfolioManager",
            interval_seconds=300,
            config=self.config.agent_configs.get("portfolio_manager", {})
        )
        return await create_portfolio_manager(config, self.event_bus)
    
    async def _create_market_maker(self):
        from .market_maker import create_market_maker
        config = AgentConfig(
            name="MarketMaker",
            interval_seconds=300,
            config=self.config.agent_configs.get("market_maker", {})
        )
        return await create_market_maker(config, self.event_bus)
    
    async def _create_line_watcher(self):
        from .line_watcher import create_line_watcher
        config = AgentConfig(
            name="LineWatcher",
            interval_seconds=60,
            config=self.config.agent_configs.get("line_watcher", {})
        )
        return await create_line_watcher(config, self.event_bus)
    
    async def _create_backtester(self):
        from .backtester import create_backtester
        config = AgentConfig(
            name="Backtester",
            interval_seconds=3600,
            config=self.config.agent_configs.get("backtester", {})
        )
        return await create_backtester(config, self.event_bus)
    
    async def _create_sgp_builder(self):
        from .sgp_builder import create_sgp_builder
        config = AgentConfig(
            name="SGPBuilder",
            interval_seconds=300,
            config=self.config.agent_configs.get("sgp_builder", {})
        )
        return await create_sgp_builder(config, self.event_bus)
    
    async def _create_prop_correlation(self):
        from .prop_correlation import create_prop_correlation_engine
        config = AgentConfig(
            name="PropCorrelationEngine",
            interval_seconds=300,
            config=self.config.agent_configs.get("prop_correlation", {})
        )
        return await create_prop_correlation_engine(config, self.event_bus)
    
    async def _create_regime_detection(self):
        from .regime_detection import create_regime_detection
        config = AgentConfig(
            name="RegimeDetection",
            interval_seconds=3600,
            config=self.config.agent_configs.get("regime_detection", {})
        )
        return await create_regime_detection(config, self.event_bus)
    
    async def _create_sharp_money(self):
        from .sharp_money import create_sharp_money_tracker
        config = AgentConfig(
            name="SharpMoneyTracker",
            interval_seconds=60,
            config=self.config.agent_configs.get("sharp_money", {})
        )
        return await create_sharp_money_tracker(config, self.event_bus)
    
    async def _create_feature_store(self):
        from .feature_store import create_feature_store
        config = AgentConfig(
            name="FeatureStore",
            interval_seconds=300,
            config=self.config.agent_configs.get("feature_store", {})
        )
        return await create_feature_store(config, self.event_bus)
    
    async def _create_ml_pipeline(self):
        from .ml_pipeline import create_ml_pipeline
        config = AgentConfig(
            name="MLPipeline",
            interval_seconds=3600,
            config=self.config.agent_configs.get("ml_pipeline", {})
        )
        return await create_ml_pipeline(config, self.event_bus)
    
    async def _create_explainability(self):
        from .explainability import create_explainability_dashboard
        config = AgentConfig(
            name="ExplainabilityDashboard",
            interval_seconds=300,
            config=self.config.agent_configs.get("explainability", {})
        )
        return await create_explainability_dashboard(config, self.event_bus)
    
    # Tier 3: Advanced Alpha Sources
    async def _create_news_sentiment(self):
        from .news_sentiment import create_news_sentiment_agent
        config = AgentConfig(
            name="NewsSentiment",
            interval_seconds=300,
            config=self.config.agent_configs.get("news_sentiment", {})
        )
        return await create_news_sentiment_agent(config, self.event_bus)
    
    async def _create_weather_models(self):
        from .weather_models import create_weather_models_agent
        config = AgentConfig(
            name="WeatherModels",
            interval_seconds=1800,
            config=self.config.agent_configs.get("weather_models", {})
        )
        return await create_weather_models_agent(config, self.event_bus)
    
    async def _create_referee_umpire(self):
        from .referee_umpire import create_referee_umpire_agent
        config = AgentConfig(
            name="RefereeUmpire",
            interval_seconds=3600,
            config=self.config.agent_configs.get("referee_umpire", {})
        )
        return await create_referee_umpire_agent(config, self.event_bus)
    
    async def _create_market_microstructure(self):
        from .market_microstructure import create_market_microstructure_agent
        config = AgentConfig(
            name="MarketMicrostructure",
            interval_seconds=60,
            config=self.config.agent_configs.get("market_microstructure", {})
        )
        return await create_market_microstructure_agent(config, self.event_bus)
    
    async def _create_player_tracking(self):
        from .player_tracking import create_player_tracking_agent
        config = AgentConfig(
            name="PlayerTracking",
            interval_seconds=3600,
            config=self.config.agent_configs.get("player_tracking", {})
        )
        return await create_player_tracking_agent(config, self.event_bus)
    
    # Tier 4: Infrastructure Hardening
    async def _create_circuit_breaker(self):
        from .circuit_breaker import create_circuit_breaker_agent
        config = AgentConfig(
            name="CircuitBreaker",
            interval_seconds=10,
            config=self.config.agent_configs.get("circuit_breaker", {})
        )
        return await create_circuit_breaker_agent(config, self.event_bus)
    
    # Tier 4: Infrastructure Hardening (cont.)
    async def _create_failover_ha(self):
        from .failover_ha import create_failover_ha_agent
        config = AgentConfig(
            name="FailoverHA",
            interval_seconds=30,
            config=self.config.agent_configs.get("failover_ha", {})
        )
        return await create_failover_ha_agent(config, self.event_bus)
    
    # Tier 4: Infrastructure Hardening (cont.)
    async def _create_disaster_recovery(self):
        from .disaster_recovery import create_disaster_recovery_agent
        config = AgentConfig(
            name="DisasterRecovery",
            interval_seconds=300,
            config=self.config.agent_configs.get("disaster_recovery", {})
        )
        return await create_disaster_recovery_agent(config, self.event_bus)
    
    # Tier 4: Infrastructure Hardening (cont.)
    async def _create_multi_portfolio(self):
        from .multi_portfolio import create_multi_portfolio_agent
        config = AgentConfig(
            name="MultiPortfolio",
            interval_seconds=300,
            config=self.config.agent_configs.get("multi_portfolio", {})
        )
        return await create_multi_portfolio_agent(config, self.event_bus)
    
    # Tier 2: Model Quality & Robustness
    async def _create_data_quality(self):
        from .data_quality import create_data_quality_agent
        return await create_data_quality_agent(
            self.config.agent_configs.get("data_quality", {}),
            self.event_bus
        )
    
    async def _create_model_drift(self):
        from .model_drift import create_model_drift_agent
        config = AgentConfig(
            name="ModelDrift",
            interval_seconds=21600,  # 6 hours
            config=self.config.agent_configs.get("model_drift", {})
        )
        return await create_model_drift_agent(config, self.event_bus)
    
    async def _create_ab_testing(self):
        from .ab_testing import create_ab_testing_agent
        return await create_ab_testing_agent(
            self.config.agent_configs.get("ab_testing", {}),
            self.event_bus
        )
    
    async def _create_performance_attribution(self):
        from .performance_attribution import create_performance_attribution_agent
        config = AgentConfig(
            name="PerformanceAttribution",
            interval_seconds=3600,
            config=self.config.agent_configs.get("performance_attribution", {})
        )
        return await create_performance_attribution_agent(config, self.event_bus)
    
    # Tier 2.5: Gates & Filters (replaces inline main.py logic)
    async def _create_gate_agent(self):
        from .gate_agent import create_gate_agent
        config = AgentConfig(
            name="GateAgent",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("gate_agent", {})
        )
        return await create_gate_agent(config, self.event_bus)
    
    async def _create_gate_council(self):
        from .gate_council import create_gate_council
        
        # Get base config
        base_config = self.config.agent_configs.get("gate_council", {})
        
        # Add live_gates if in live mode
        if hasattr(self, '_live_mode') and self._live_mode:
            # Load live_gates from config.yaml
            from ..config_models import load_config
            cfg = load_config()
            live_gates = cfg.get("live_gates", {})
            
            # Merge live_gates into config
            for key, value in live_gates.items():
                if key in ["min_edge_to_pick", "max_edge_to_pick", "min_model_prob", 
                          "max_model_prob", "min_consensus", "max_stale_seconds",
                          "max_total_exposure", "max_sport_exposure", "max_clv_leak",
                          "max_pick_price", "min_pick_price"]:
                    base_config[key] = value
        
        config = AgentConfig(
            name="GateCouncil",
            interval_seconds=0,  # Event-driven
            config=base_config
        )
        return await create_gate_council(config, self.event_bus)
    
    async def _create_layered_memory(self):
        from .layered_memory import create_layered_memory_agent
        config = AgentConfig(
            name="LayeredMemory",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("layered_memory", {
                "db_path": "statscout_memory.db",
                "episodic_ttl_days": 90,
                "max_episodic_size": 100000,
                "immediate_reflection": True,
                "delayed_reflection": True,
                "weekly_review_day": 0,
                "archive_enabled": True,
                "min_archive_performance": 0.0,
                "max_archive_per_market": 10,
            })
        )
        return await create_layered_memory_agent(config, self.event_bus)
    
    async def _create_live_evaluation(self):
        from .live_evaluation import create_live_evaluation_agent
        config = AgentConfig(
            name="LiveEvaluation",
            interval_seconds=300,  # Periodic evaluation every 5 minutes
            config=self.config.agent_configs.get("live_evaluation", {
                "db_path": "statscout_evaluation.db",
                "evaluation_window_days": 30,
                "min_trades_for_metrics": 20,
                "risk_free_rate": 0.02,
                "alert_thresholds": {
                    "max_drawdown_pct": 0.15,
                    "min_sharpe": 0.5,
                    "max_leakage": 0.3,
                    "max_misinformation": 0.1,
                    "min_win_rate": 0.45,
                    "min_clv_pct": 0.50,
                }
            })
        )
        return await create_live_evaluation_agent(config, self.event_bus)
    
    async def _create_config_manager(self):
        from .config_manager import create_config_manager
        config = AgentConfig(
            name="ConfigManager",
            interval_seconds=60,  # Process pending changes every minute
            config=self.config.agent_configs.get("config_manager", {
                "config_path": "statscout/config.yaml",
                "backup_dir": "statscout/config_backups",
            })
        )
        return await create_config_manager(config, self.event_bus)
    
    async def _create_meta_learning(self):
        from .meta_learning import create_meta_learning_agent
        config = AgentConfig(
            name="MetaLearning",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("meta_learning", {
                "db_path": "statscout_meta.db",
                "exploration_rate": 0.1,
                "min_confidence_threshold": 0.3,
                "exploration_bonus": 0.05,
            })
        )
        return await create_meta_learning_agent(config, self.event_bus)
    
    async def _create_causal_inference(self):
        from .causal_inference import create_causal_inference_agent
        config = AgentConfig(
            name="CausalInference",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("causal_inference", {
                "db_path": "statscout_causal.db",
                "min_sample_size": 30,
                "significance_level": 0.05,
                "max_hypotheses_per_run": 10,
            })
        )
        return await create_causal_inference_agent(config, self.event_bus)
    
    async def _create_counterfactual(self):
        from .counterfactual import create_counterfactual_agent
        config = AgentConfig(
            name="Counterfactual",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("counterfactual", {
                "db_path": "statscout_counterfactual.db",
                "lookback_days": 30,
                "min_candidates": 50,
                "cache_ttl_hours": 6,
                "deploy_threshold": 0.0,
            })
        )
        return await create_counterfactual_agent(config, self.event_bus)
    
    async def _create_typed_contracts(self):
        from .typed_contracts import create_typed_contracts_agent
        config = AgentConfig(
            name="TypedContracts",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("typed_contracts", {
                "strict_mode": True,
                "validate_on_subscribe": True,
                "auto_register": True,
            })
        )
        return await create_typed_contracts_agent(config, self.event_bus)
    
    async def _create_population_training(self):
        from .population_training import create_population_training_agent
        config = AgentConfig(
            name="PopulationTraining",
            interval_seconds=3600,  # Run evolution hourly
            config=self.config.agent_configs.get("population_training", {
                "db_path": "statscout_pbt.db",
                "population_size": 20,
                "elite_fraction": 0.2,
                "tournament_size": 3,
                "crossover_rate": 0.7,
                "mutation_rate": 0.3,
                "mutation_strength": 0.1,
                "min_fitness_improvement": 0.01,
                "eval_lookback_days": 30,
                "min_eval_candidates": 50,
                "auto_deploy": True,
                "deploy_threshold": 0.02,
            })
        )
        return await create_population_training_agent(config, self.event_bus)
    
    async def _create_adversarial(self):
        from .adversarial import create_adversarial_agent
        config = AgentConfig(
            name="Adversarial",
            interval_seconds=3600,  # Run adversarial tests hourly
            config=self.config.agent_configs.get("adversarial", {
                "db_path": "statscout_adversarial.db",
                "run_interval_minutes": 60,
                "max_concurrent_tests": 3,
                "fuzz_enabled": True,
                "fuzz_mutation_rate": 0.1,
            })
        )
        return await create_adversarial_agent(config, self.event_bus)
    
    async def _create_online_calibration(self):
        from .online_calibration import create_online_calibration_agent
        config = AgentConfig(
            name="OnlineCalibration",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("online_calibration", {
                "db_path": "statscout_calibration.db",
                "window_size": 1000,
                "min_samples_per_bin": 20,
                "calibration_method": "isotonic",  # isotonic, platt, beta
                "n_bins": 10,
                "auto_select": True,
            })
        )
        return await create_online_calibration_agent(config, self.event_bus)
    
    async def _create_online_pricing(self):
        from .online_pricing import create_online_pricing_agent
        config = AgentConfig(
            name="OnlinePricing",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("online_pricing", {
                "db_path": "statscout_pricing.db",
                "pricing_algorithm": "ogd",  # ftl, ogd, exp3
                "learning_rate": 0.01,
                "regret_window": 1000,
                "sharp_threshold": 0.7,
                "max_spread_bps": 500,
            })
        )
        return await create_online_pricing_agent(config, self.event_bus)
    
    async def _create_conformal_prediction(self):
        from .conformal_prediction import create_conformal_prediction_agent
        config = AgentConfig(
            name="ConformalPrediction",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("conformal_prediction", {
                "db_path": "statscout_conformal.db",
                "target_coverage": 0.9,
                "calibration_fraction": 0.2,
                "method": "split",  # split, cross, jackknife+
                "score_function": "absolute",
                "min_calibration_size": 50,
                "recalibrate_interval": 100,
            })
        )
        return await create_conformal_prediction_agent(config, self.event_bus)
    
    async def _create_risk_parity_cvar(self):
        from .risk_parity_cvar import create_risk_parity_cvar_agent
        config = AgentConfig(
            name="RiskParityCVaR",
            interval_seconds=300,  # Rebalance every 5 min
            config=self.config.agent_configs.get("risk_parity_cvar", {
                "db_path": "statscout_risk.db",
                "risk_aversion": 1.0,
                "cvar_alpha": 0.05,
                "max_weight": 0.20,
                "min_weight": 0.0,
                "transaction_cost": 0.001,
                "rebalance_threshold": 0.05,
                "lookback_window": 252,
            })
        )
        return await create_risk_parity_cvar_agent(config, self.event_bus)
    
    async def _create_multimodal_fusion(self):
        from .multimodal_fusion import create_multimodal_fusion_agent
        config = AgentConfig(
            name="MultiModalFusion",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("multimodal_fusion", {
                "db_path": "statscout_fusion.db",
                "modalities": ["injuries", "weather", "stats", "news", "line_movement", "referee", "pace", "rest"],
                "hidden_dim": 64,
                "fusion_method": "attention",
                "min_modalities": 2,
                "ablation_interval": 1000,
            })
        )
        return await create_multimodal_fusion_agent(config, self.event_bus)
    
    async def _create_rl_live_wagering(self):
        from .rl_live_wagering import create_rl_live_wagering_agent
        config = AgentConfig(
            name="RLLiveWagering",
            interval_seconds=5,
            config=self.config.agent_configs.get("rl_live_wagering", {
                "hidden_dim": 256,
                "batch_size": 64,
                "gamma": 0.99,
                "epsilon_start": 1.0,
                "epsilon_min": 0.05,
                "epsilon_decay": 0.9995,
                "target_update_freq": 1000,
                "train_freq": 4,
                "cvar_lambda": 0.1,
                "kelly_fraction": 0.25,
            })
        )
        return await create_rl_live_wagering_agent(self.event_bus, config.config)
    
    async def _create_dynamic_wager_placement(self):
        from .dynamic_wager_placement import create_dynamic_wager_placement_agent
        config = AgentConfig(
            name="DynamicWagerPlacement",
            interval_seconds=10,
            config=self.config.agent_configs.get("dynamic_wager_placement", {
                "n_estimators": 200,
                "max_depth": 6,
                "learning_rate": 0.05,
                "buffer_size": 10000,
                "min_samples_train": 100,
                "retrain_freq": 500,
            })
        )
        return await create_dynamic_wager_placement_agent(self.event_bus, config.config)
    
    async def _create_transfer_learning(self):
        from .transfer_learning import create_transfer_learning_agent
        config = AgentConfig(
            name="TransferLearning",
            interval_seconds=300,
            config=self.config.agent_configs.get("transfer_learning", {})
        )
        return await create_transfer_learning_agent(self.event_bus, config.config)
    
    async def _create_social_intelligence(self):
        from .social_intelligence import create_social_intelligence_agent
        config = AgentConfig(
            name="SocialIntelligence",
            interval_seconds=60,
            config=self.config.agent_configs.get("social_intelligence", {
                "expert_min_picks": 50,
            })
        )
        return await create_social_intelligence_agent(self.event_bus, config.config)
    
    async def _create_profitability_optimization(self):
        from .profitability_optimization import create_profitability_optimization_agent
        config = AgentConfig(
            name="ProfitabilityOptimization",
            interval_seconds=60,
            config=self.config.agent_configs.get("profitability_optimization", {
                "max_daily_loss": 0.05,
                "max_drawdown_limit": 0.15,
                "max_single_bet": 0.05,
                "min_edge_threshold": 0.02,
                "arb_threshold": 0.01,
                "use_ensemble": True,
            })
        )
        return await create_profitability_optimization_agent(self.event_bus, config.config)
    
    async def _create_graph_neural_network(self):
        from .graph_neural_network import create_graph_neural_network_agent
        config = AgentConfig(
            name="GraphNeuralNetwork",
            interval_seconds=30,
            config=self.config.agent_configs.get("graph_neural_network", {
                "hidden_dim": 128,
                "output_dim": 64,
                "num_layers": 3,
                "num_heads": 4,
            })
        )
        return await create_graph_neural_network_agent(self.event_bus, config.config)
    
    async def _create_convolutional_attention(self):
        from .convolutional_attention import create_convolutional_attention_agent
        config = AgentConfig(
            name="ConvolutionalAttention",
            interval_seconds=1,
            config=self.config.agent_configs.get("convolutional_attention", {
                "d_model": 64,
                "num_heads": 4,
                "sequence_length": 100,
                "num_blocks": 3,
            })
        )
        return await create_convolutional_attention_agent(self.event_bus, config.config)
    
    async def _create_match_comparison_transformer(self):
        from .match_comparison_transformer import create_match_comparison_transformer_agent
        config = AgentConfig(
            name="MatchComparisonTransformer",
            interval_seconds=60,
            config=self.config.agent_configs.get("match_comparison_transformer", {
                "d_model": 256,
                "num_layers": 4,
                "num_heads": 8,
            })
        )
        return await create_match_comparison_transformer_agent(self.event_bus, config.config)
    
    async def _create_ensemble_stacking(self):
        from .ensemble_stacking import create_ensemble_stacking_agent
        config = AgentConfig(
            name="EnsembleStacking",
            interval_seconds=300,
            config=self.config.agent_configs.get("ensemble_stacking", {
                "n_folds": 5,
            })
        )
        return await create_ensemble_stacking_agent(self.event_bus, config.config)
    
    async def _create_active_learning(self):
        from .active_learning import create_active_learning_agent
        config = AgentConfig(
            name="ActiveLearning",
            interval_seconds=300,
            config=self.config.agent_configs.get("active_learning", {
                "max_budget_per_day": 50,
                "min_confidence_threshold": 0.6,
                "retrain_threshold": 100,
            })
        )
        return await create_active_learning_agent(self.event_bus, config.config)
    
    async def _create_bayesian_uncertainty(self):
        from .bayesian_uncertainty import create_bayesian_uncertainty_agent
        config = AgentConfig(
            name="BayesianUncertainty",
            interval_seconds=60,
            config=self.config.agent_configs.get("bayesian_uncertainty", {
                "n_mc_samples": 100,
                "n_ensemble": 5,
                "hidden_dims": [128, 64],
            })
        )
        return await create_bayesian_uncertainty_agent(self.event_bus, config.config)
    
    async def _create_player_prop_transformer(self):
        from .player_prop_transformer import create_player_prop_transformer_agent
        config = AgentConfig(
            name="PlayerPropTransformer",
            interval_seconds=60,
            config=self.config.agent_configs.get("player_prop_transformer", {
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 3,
            })
        )
        return await create_player_prop_transformer_agent(config, self.event_bus)
    
    async def _create_quantum_portfolio(self):
        from .quantum_portfolio import create_quantum_portfolio_agent
        config = AgentConfig(
            name="QuantumPortfolio",
            interval_seconds=60,
            config=self.config.agent_configs.get("quantum_portfolio", {
                "default_method": "qaoa",
                "n_qubits": 20,
                "qaoa_layers": 3,
                "vqe_layers": 4,
                "annealing_sweeps": 1000,
                "max_weight": 0.15,
                "max_turnover": 0.2,
                "risk_budget": 0.15,
                "cardinality": 30,
            })
        )
        return await create_quantum_portfolio_agent(self.event_bus, config.config)
    
    async def _create_risk_engine(self):
        from .risk_engine import create_risk_engine_agent
        config = AgentConfig(
            name="RiskEngine",
            interval_seconds=60,
            config=self.config.agent_configs.get("risk_engine", {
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
                }
            })
        )
        return await create_risk_engine_agent(config, self.event_bus)
    
    async def _create_kelly_sizing(self):
        from .kelly_sizing import create_kelly_sizing_agent
        config = AgentConfig(
            name="KellySizing",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("kelly_sizing", {
                "base_fraction": 0.25,
                "max_fraction": 0.5,
            })
        )
        return await create_kelly_sizing_agent(config, self.event_bus)
    
    async def _create_void_rules(self):
        from .void_rules import create_void_rules_agent
        config = AgentConfig(
            name="VoidRulesAgent",
            interval_seconds=3600,  # Refresh rules hourly
            config=self.config.agent_configs.get("void_rules", {})
        )
        return await create_void_rules_agent(config, self.event_bus)
    
    async def _create_late_swap(self):
        from .void_rules import create_late_swap_agent
        config = AgentConfig(
            name="LateSwapAgent",
            interval_seconds=60,  # Check frequently for late swaps
            config=self.config.agent_configs.get("late_swap", {})
        )
        return await create_late_swap_agent(config, self.event_bus)
    
    async def _create_schedule(self):
        from .schedule_agent import create_schedule_agent
        config = AgentConfig(
            name="ScheduleAgent",
            interval_seconds=3600,  # Refresh hourly
            config=self.config.agent_configs.get("schedule", {})
        )
        return await create_schedule_agent(config, self.event_bus)
    
    async def _create_injury_impact(self):
        from .injury_impact import create_injury_impact_agent
        config = AgentConfig(
            name="InjuryImpactAgent",
            interval_seconds=1800,  # Refresh every 30 minutes
            config=self.config.agent_configs.get("injury_impact", {})
        )
        return await create_injury_impact_agent(config, self.event_bus)
    
    async def _create_signal_attribution(self):
        from .signal_attribution import create_signal_attribution_agent
        config = AgentConfig(
            name="SignalAttributionAgent",
            interval_seconds=3600,  # Run hourly
            config=self.config.agent_configs.get("signal_attribution", {})
        )
        return await create_signal_attribution_agent(config, self.event_bus)
    
    async def _create_feature_computation(self):
        from .feature_computation import create_feature_computation_agent
        config = AgentConfig(
            name="FeatureComputationAgent",
            interval_seconds=3600,  # Check hourly
            config=self.config.agent_configs.get("feature_computation", {
                "max_concurrent_computations": 3,
                "stale_threshold_days": 7
            })
        )
        return await create_feature_computation_agent(config, self.event_bus)
    
    async def _create_clv_attribution(self):
        from .clv_attribution import create_clv_attribution_agent
        config = AgentConfig(
            name="CLVAttributionAgent",
            interval_seconds=3600,  # Run hourly
            config=self.config.agent_configs.get("clv_attribution", {
                "lookback_days": 30,
                "min_bets_per_signal": 20,
                "decay_alert_bps_per_hour": 5.0,
                "min_capture_rate": 0.3,
                "kelly_multiplier_cap": 1.5,
                "kelly_multiplier_floor": 0.5
            })
        )
        return await create_clv_attribution_agent(config, self.event_bus)
    
    async def _create_alternative_data(self):
        from .alternative_data import create_alternative_data_agent
        config = AgentConfig(
            name="AlternativeDataAgent",
            interval_seconds=300,  # 5 minutes
            config=self.config.agent_configs.get("alternative_data", {
                "weather_update_minutes": 60,
                "injury_nlp_minutes": 30,
                "news_sentiment_minutes": 15,
                "social_sentiment_minutes": 5,
            })
        )
        return await create_alternative_data_agent(config, self.event_bus)
    
    async def _create_sharp_book_tracker(self):
        from .sharp_book_tracker import create_sharp_book_tracker
        config = AgentConfig(
            name="SharpBookTracker",
            interval_seconds=60,  # Check every minute
            config=self.config.agent_configs.get("sharp_book_tracker", {
                "sharp_books": ["pinnacle", "circa", "betonline", "bookmaker", "lowvig"],
                "divergence_threshold": 0.15,
                "steam_window_min": 5,
                "min_books_for_steam": 3,
            })
        )
        return await create_sharp_book_tracker(config, self.event_bus)
    
    async def _create_closing_line_analyzer(self):
        from .closing_line_analyzer import create_closing_line_analyzer
        config = AgentConfig(
            name="ClosingLineAnalyzer",
            interval_seconds=300,  # Every 5 minutes
            config=self.config.agent_configs.get("closing_line_analyzer", {})
        )
        return await create_closing_line_analyzer(config, self.event_bus)
    
    async def _create_arbitrage_detector(self):
        from .arbitrage_detector import create_arbitrage_detector
        config = AgentConfig(
            name="ArbitrageDetector",
            interval_seconds=60,  # Every minute
            config=self.config.agent_configs.get("arbitrage_detector", {
                "min_profit_pct": 0.01,
                "max_stake_pct": 0.05,
            })
        )
        return await create_arbitrage_detector(config, self.event_bus)
    
    async def _create_weather_impact(self):
        from .weather_impact import create_weather_impact_agent
        config = AgentConfig(
            name="WeatherImpact",
            interval_seconds=1800,  # Every 30 minutes
            config=self.config.agent_configs.get("weather_impact", {})
        )
        return await create_weather_impact_agent(config, self.event_bus)
    
    async def _create_injury_replacement(self):
        from .injury_replacement import create_injury_replacement_agent
        config = AgentConfig(
            name="InjuryReplacement",
            interval_seconds=1800,  # Every 30 minutes
            config=self.config.agent_configs.get("injury_replacement", {})
        )
        return await create_injury_replacement_agent(config, self.event_bus)
    
    async def _create_microstructure(self):
        from .microstructure import create_microstructure_agent
        config = AgentConfig(
            name="MarketMicrostructureAgent",
            interval_seconds=60,  # 1 minute
            config=self.config.agent_configs.get("microstructure", {
                "vpin_bucket_volume": 10000.0,
                "vpin_window": 50,
                "vpin_threshold": 0.6,
                "adverse_selection_threshold": 0.7,
                "min_volume_for_detection": 1000.0,
                "toxicity_window_hours": 24,
                "toxicity_spike_threshold": 0.3,
                "order_imbalance_threshold": 0.7,
                "min_orders_for_imbalance": 10
            })
        )
        return await create_microstructure_agent(config, self.event_bus)
    
    async def _create_live_betting(self):
        from .live_betting import create_live_betting_agent
        config = AgentConfig(
            name="LiveBettingAgent",
            interval_seconds=10,  # Frequent for live updates
            config=self.config.agent_configs.get("live_betting", {
                "ws_reconnect_delay": 5.0,
                "ws_max_retries": 10,
                "ws_heartbeat_interval": 30,
                "win_prob_update_interval_ms": 500,
                "min_prob_shift_for_signal": 0.03,
                "min_arb_profit_bps": 50.0,
                "arb_expiry_seconds": 5.0,
                "correlation_update_interval_seconds": 30,
                "min_correlation_shift": 0.15,
                "book_configs": {
                    "pinnacle": {"ws_url": "wss://api.pinnacle.com/v1/websocket"},
                    "draftkings": {"ws_url": "wss://api.draftkings.com/websocket"},
                    "fanduel": {"ws_url": "wss://api.fanduel.com/websocket"},
                    "betmgm": {"ws_url": "wss://api.betmgm.com/websocket"},
                    "caesars": {"ws_url": "wss://api.caesars.com/websocket"},
                },
                "enable_win_prob": True,
                "enable_micro_arb": True,
                "enable_correlation": True,
                "enable_momentum": True
            })
        )
        return await create_live_betting_agent(config, self.event_bus)
    
    async def _create_budget_pacing(self):
        from .budget_pacing import create_budget_pacing_agent
        config = AgentConfig(
            name="BudgetPacingAgent",
            interval_seconds=300,
            config=self.config.agent_configs.get("budget_pacing", {
                "budget": 260,
            })
        )
        return await create_budget_pacing_agent(config, self.event_bus)
    
    async def _create_picks_agent(self):
        from .picks_agent import create_picks_agent
        config = AgentConfig(
            name="PicksAgent",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("picks_agent", {
                "max_picks": 15,
                "rank_by": "win_prob",
                "min_model_prob": 0.55,
                "min_model_prob_totals": 0.62,
                "min_model_prob_spreads": 0.55,
                "max_model_prob": 0.90,
                "max_model_prob_spreads": 0.90,
                "min_edge_to_pick": 0.05,
                # Use global config.yaml settings (max_pick_price: -140, min_pick_price: 200/250/250)
            })
        )
        return await create_picks_agent(config, self.event_bus)
    
    async def _create_notification_agent(self):
        from .notification_agent import create_notification_agent
        config = AgentConfig(
            name="NotificationAgent",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("notification_agent", {})
        )
        return await create_notification_agent(config, self.event_bus)
    
    async def _create_retention_agent(self):
        from .retention_agent import create_retention_agent
        config = AgentConfig(
            name="RetentionAgent",
            interval_seconds=86400,  # Daily
            config=self.config.agent_configs.get("retention_agent", {})
        )
        return await create_retention_agent(config, self.event_bus)
    
    async def _create_portfolio_construction(self):
        from .portfolio_construction import create_portfolio_construction_agent
        config = AgentConfig(
            name="PortfolioConstruction",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("portfolio_construction", {
                "max_total_exposure_pct": 0.20,
                "max_per_bet_pct": 0.05,
            })
        )
        return await create_portfolio_construction_agent(config, self.event_bus)
    
    async def _create_execution(self):
        from .execution import create_execution_agent
        config = AgentConfig(
            name="Execution",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("execution", {
                "max_slippage_pct": 0.02,
                "preferred_books": ["fanduel", "draftkings", "betmgm", "caesars", "betrivers"],
            })
        )
        return await create_execution_agent(config, self.event_bus)
    
    async def _create_live_risk(self):
        from .live_risk import create_live_risk_agent
        config = AgentConfig(
            name="LiveRisk",
            interval_seconds=60,  # Monitor every minute
            config=self.config.agent_configs.get("live_risk", {
                "max_total_exposure_pct": 0.20,
                "max_single_bet_pct": 0.05,
                "max_sport_exposure_pct": 0.10,
                "max_correlated_exposure_pct": 0.08,
                "max_daily_loss_pct": 0.03,
                "max_weekly_loss_pct": 0.08,
                "max_drawdown_pct": 0.15,
                "max_open_positions": 50,
                "max_correlated_positions": 10,
            })
        )
        return await create_live_risk_agent(config, self.event_bus)
    
    async def _create_dashboard_agent(self):
        from .dashboard_agent import create_dashboard_agent
        config = AgentConfig(
            name="PerformanceDashboard",
            interval_seconds=300,  # Periodic comparison
            config=self.config.agent_configs.get("performance_dashboard", {})
        )
        return await create_dashboard_agent(config, self.event_bus)
    
    async def _create_alpha_coordinator(self):
        from .alpha_coordinator import AlphaCoordinator
        config = AgentConfig(
            name="AlphaCoordinator",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("alpha_coordinator", {})
        )
        agent = AlphaCoordinator(self.event_bus)
        await agent.initialize()
        return agent
    
    async def _create_config_integration(self):
        from .config_integration import create_config_integration_agent
        config = AgentConfig(
            name="ConfigIntegration",
            interval_seconds=0,  # Event-driven
            config=self.config.agent_configs.get("config_integration", {})
        )
        return await create_config_integration_agent(config, self.event_bus)
    
    async def _create_model_selector(self):
        from .model_selector import create_model_selector
        return await create_model_selector(self.event_bus)
    
    async def _create_observability_integration(self):
        from .observability_integration import create_observability_agent
        config = AgentConfig(
            name="ObservabilityIntegration",
            interval_seconds=60,
            config=self.config.agent_configs.get("observability_integration", {})
        )
        return await create_observability_agent(config, self.event_bus)
    
    # Tier 1: Execution & P&L
    async def _create_broker_adapter(self):
        from .broker_adapter import create_broker_adapter
        config = AgentConfig(
            name="BrokerAdapter",
            interval_seconds=0,  # Not a periodic agent
            config=self.config.agent_configs.get("broker_adapter", {})
        )
        # BrokerAdapter is not a BaseAgent, return wrapper
        from .broker_adapter import get_broker_adapter
        return await get_broker_adapter(config=self.config.agent_configs.get("broker_adapter", {}))
    
    async def _create_order_manager(self):
        from .order_manager import create_order_manager
        config = AgentConfig(
            name="OrderManager",
            interval_seconds=10,
            config=self.config.agent_configs.get("order_manager", {})
        )
        return await create_order_manager(config, self.event_bus)
    
    async def _create_pnl_dashboard(self):
        from .pnl_dashboard import create_pnl_dashboard
        config = AgentConfig(
            name="PnLDashboard",
            interval_seconds=30,
            config=self.config.agent_configs.get("pnl_dashboard", {})
        )
        return await create_pnl_dashboard(config, self.event_bus)
    
    async def _create_audit_log(self):
        from .audit_log import create_audit_log
        config = AgentConfig(
            name="AuditLog",
            interval_seconds=5,
            config=self.config.agent_configs.get("audit_log", {})
        )
        return await create_audit_log(config, self.event_bus)
    
    async def _create_broker_agent(self):
        from .broker_agent import create_broker_agent
        return await create_broker_agent(
            self.config.agent_configs.get("broker_agent", {}),
            self.event_bus
        )
    
    def _wire_events(self) -> None:
        """Wire inter-agent event subscriptions."""
        # Core event flows:
        
        # LineWatcher → Scout (steam/RLM alerts trigger research)
        self.event_bus.subscribe("steam_detected", self._on_steam_detected)
        self.event_bus.subscribe("rlm_detected", self._on_rlm_detected)
        self.event_bus.subscribe("line_move", self._on_line_move)
        self.event_bus.subscribe("injury_alert", self._on_injury_alert)
        
        # RegimeDetection → All agents (parameter adjustments)
        self.event_bus.subscribe("regime.changed", self._on_regime_changed)
        
        # SharpMoneyTracker → LineWatcher/Scout
        self.event_bus.subscribe("sharp.signal", self._on_sharp_signal)
        
        # Scout/Research → PortfolioManager (picks for sizing)
        self.event_bus.subscribe("picks.generated", self._on_picks_generated)
        
        # PortfolioManager → Execution (sized bets)
        self.event_bus.subscribe("bet.sized", self._on_bet_sized)
        self.event_bus.subscribe("bet.rejected", self._on_bet_rejected)
        
        # MarketMaker ↔ PortfolioManager
        self.event_bus.subscribe("market.posted", self._on_market_posted)
        self.event_bus.subscribe("bet.filled", self._on_bet_filled)
        
        # SGPBuilder ↔ PropCorrelation
        self.event_bus.subscribe("sgp.build_requested", self._on_sgp_build_requested)
        self.event_bus.subscribe("correlation.group_found", self._on_correlation_group_found)
        
        # LiveBetting → PortfolioManager
        self.event_bus.subscribe("live.bet_opportunity", self._on_live_bet_opportunity)
        
        # Live odds updates → Candidate generation
        self.event_bus.subscribe("live.odds_update", self._on_live_odds_update)
        
        # Backtester → All (gate optimization results)
        self.event_bus.subscribe("backtest.completed", self._on_backtest_completed)
        self.event_bus.subscribe("gates.optimization_completed", self._on_optimization_completed)
        
        # FeatureStore for all agents
        self.event_bus.subscribe("feature.get", self._on_feature_get)
        self.event_bus.subscribe("feature.set", self._on_feature_set)
        
        # Explainability
        self.event_bus.subscribe("explain.pick", self._on_explain_pick)
        self.event_bus.subscribe("explain.batch", self._on_explain_pick)
        
        # Kelly Sizing & Portfolio Construction
        self.event_bus.subscribe("kelly.stakes", self._on_kelly_stakes)
        self.event_bus.subscribe("portfolio.allocation", self._on_portfolio_allocation)
        self.event_bus.subscribe("regime.adjustments", self._on_regime_adjustments)
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        # Gate Council
        self.event_bus.subscribe("gates.results", self._on_gates_results)
        self.event_bus.subscribe("gates.single_result", self._on_gates_single_result)
        
        # Layered Memory
        self.event_bus.subscribe("memory.store_episode", self._on_memory_store_episode)
        self.event_bus.subscribe("memory.procedural_result", self._on_memory_procedural_result)
        self.event_bus.subscribe("memory.semantic_result", self._on_memory_semantic_result)
        self.event_bus.subscribe("memory.archive_result", self._on_memory_archive_result)
        self.event_bus.subscribe("memory.reflection_complete", self._on_memory_reflection_complete)
        
        # Live Evaluation
        self.event_bus.subscribe("evaluation.track_trade", self._on_evaluation_track_trade)
        self.event_bus.subscribe("evaluation.grade_trade", self._on_evaluation_grade_trade)
        self.event_bus.subscribe("evaluation.metrics_result", self._on_evaluation_metrics_result)
        self.event_bus.subscribe("evaluation.dashboard_result", self._on_evaluation_dashboard_result)
        self.event_bus.subscribe("evaluation.alerts", self._on_evaluation_alerts)
        
        # Config Manager
        self.event_bus.subscribe("config.request_change", self._on_config_request_change)
        self.event_bus.subscribe("config.changed", self._on_config_changed)
        self.event_bus.subscribe("config.loaded", self._on_config_loaded)
        
        # Meta-Learning
        self.event_bus.subscribe("meta.record_decision", self._on_meta_record_decision)
        self.event_bus.subscribe("meta.record_outcome", self._on_meta_record_outcome)
        self.event_bus.subscribe("meta.weights_result", self._on_meta_weights_result)
        self.event_bus.subscribe("meta.rankings_result", self._on_meta_rankings_result)
        
        # Causal Inference
        self.event_bus.subscribe("causal.hypotheses_generated", self._on_causal_hypotheses_generated)
        self.event_bus.subscribe("causal.experiment_result", self._on_causal_experiment_result)
        self.event_bus.subscribe("causal.pathways_result", self._on_causal_pathways_result)
        self.event_bus.subscribe("causal.counterfactual_result", self._on_causal_counterfactual_result)
        
        # Counterfactual
        self.event_bus.subscribe("counterfactual.simulate_result", self._on_counterfactual_simulate_result)
        self.event_bus.subscribe("counterfactual.report_result", self._on_counterfactual_report_result)
        self.event_bus.subscribe("counterfactual.completed", self._on_counterfactual_completed)
        
        # Typed Contracts
        self.event_bus.subscribe("contracts.validate_result", self._on_contracts_validate_result)
        self.event_bus.subscribe("contracts.schema_result", self._on_contracts_schema_result)
        self.event_bus.subscribe("contracts.schemas_result", self._on_contracts_schemas_result)
        self.event_bus.subscribe("contracts.stats_result", self._on_contracts_stats_result)
        
        # Population Training
        self.event_bus.subscribe("pbt.evolve_result", self._on_pbt_evolve_result)
        self.event_bus.subscribe("pbt.best_config_result", self._on_pbt_best_config_result)
        self.event_bus.subscribe("pbt.population_result", self._on_pbt_population_result)
        self.event_bus.subscribe("pbt.history_result", self._on_pbt_history_result)
        
        # Adversarial
        self.event_bus.subscribe("adversarial.scenario_result", self._on_adversarial_scenario_result)
        self.event_bus.subscribe("adversarial.all_result", self._on_adversarial_all_result)
        self.event_bus.subscribe("adversarial.fuzz_result", self._on_adversarial_fuzz_result)
        self.event_bus.subscribe("adversarial.results_result", self._on_adversarial_results_result)
        self.event_bus.subscribe("adversarial.scenarios_result", self._on_adversarial_scenarios_result)
        
        # Online Calibration
        self.event_bus.subscribe("calibration.raw_prediction", self._on_calibration_raw_prediction)
        self.event_bus.subscribe("calibration.outcome", self._on_calibration_outcome)
        self.event_bus.subscribe("calibration.calibrated_result", self._on_calibration_calibrated_result)
        self.event_bus.subscribe("calibration.metrics_result", self._on_calibration_metrics_result)
        self.event_bus.subscribe("calibration.best_model_result", self._on_calibration_best_model_result)
        
        # Online Pricing
        self.event_bus.subscribe("pricing.price_update", self._on_pricing_price_update)
        self.event_bus.subscribe("pricing.fair_odds_result", self._on_pricing_fair_odds_result)
        self.event_bus.subscribe("pricing.metrics_result", self._on_pricing_metrics_result)
        
        # Conformal Prediction
        self.event_bus.subscribe("conformal.raw_prediction", self._on_conformal_raw_prediction)
        self.event_bus.subscribe("conformal.outcome", self._on_conformal_outcome)
        self.event_bus.subscribe("conformal.predict_result", self._on_conformal_predict_result)
        self.event_bus.subscribe("conformal.metrics_result", self._on_conformal_metrics_result)
        
        # Risk Parity / CVaR
        self.event_bus.subscribe("portfolio.cvar_result", self._on_portfolio_cvar_result)
        self.event_bus.subscribe("portfolio.risk_parity_result", self._on_portfolio_risk_parity_result)
        self.event_bus.subscribe("portfolio.risk_metrics_result", self._on_portfolio_risk_metrics_result)
        
        # Multi-Modal Fusion
        self.event_bus.subscribe("fusion.modality_data", self._on_fusion_modality_data)
        self.event_bus.subscribe("fusion.predict_result", self._on_fusion_predict_result)
        self.event_bus.subscribe("fusion.outcome", self._on_fusion_outcome)
        self.event_bus.subscribe("fusion.metrics_result", self._on_fusion_metrics_result)
        
        # RL Live Wagering
        self.event_bus.subscribe("rl.raw_prediction", self._on_rl_raw_prediction)
        self.event_bus.subscribe("rl.bet_decision", self._on_rl_bet_decision)
        self.event_bus.subscribe("rl.outcome", self._on_rl_outcome)
        self.event_bus.subscribe("rl.metrics_result", self._on_rl_metrics_result)
        
        # Dynamic Wager Placement
        self.event_bus.subscribe("dwp.raw_prediction", self._on_dwp_raw_prediction)
        self.event_bus.subscribe("dwp.decision", self._on_dwp_decision)
        self.event_bus.subscribe("dwp.outcome", self._on_dwp_outcome)
        self.event_bus.subscribe("dwp.metrics_result", self._on_dwp_metrics_result)
        
        # Transfer Learning
        self.event_bus.subscribe("transfer.model_update", self._on_transfer_model_update)
        self.event_bus.subscribe("transfer.prediction", self._on_transfer_prediction)
        
        # Social Intelligence
        self.event_bus.subscribe("social.signal", self._on_social_signal)
        self.event_bus.subscribe("consensus.result", self._on_consensus_result)
        
        # Profitability Optimization
        self.event_bus.subscribe("profitability.bet_recommendation", self._on_profitability_bet_rec)
        self.event_bus.subscribe("profitability.optimize_response", self._on_profitability_optimize_response)
        
        # Graph Neural Network
        self.event_bus.subscribe("gnn.embeddings_updated", self._on_gnn_embeddings_updated)
        self.event_bus.subscribe("gnn.intransitive_cycles", self._on_gnn_intransitive_cycles)
        
        # Convolutional Attention
        self.event_bus.subscribe("conv_attn.result", self._on_conv_attn_result)
        
        # Match Comparison Transformer
        self.event_bus.subscribe("mct.response", self._on_mct_response)
        
        # Ensemble Stacking
        self.event_bus.subscribe("ensemble.prediction_response", self._on_ensemble_prediction_response)
        
        # Active Learning
        self.event_bus.subscribe("active_learning.task_created", self._on_active_learning_task_created)
        self.event_bus.subscribe("active_learning.label", self._on_active_learning_label)
        
        # Bayesian Uncertainty
        self.event_bus.subscribe("bayesian.prediction_response", self._on_bayesian_prediction_response)
        self.event_bus.subscribe("bayesian.calibrate_request", self._on_bayesian_calibrate_request)
        
        # Player Prop Transformer
        self.event_bus.subscribe("props.prediction_response", self._on_props_prediction_response)
        self.event_bus.subscribe("props.batch_response", self._on_props_batch_response)
        
        # Quantum Portfolio
        self.event_bus.subscribe("portfolio.optimize_response", self._on_portfolio_optimize_response)
        self.event_bus.subscribe("portfolio.rebalance_response", self._on_portfolio_rebalance_response)
        
        # Void Rules & Late Swap
        self.event_bus.subscribe("game_status", self._on_game_status)
        self.event_bus.subscribe("weather_update", self._on_weather_update)
        self.event_bus.subscribe("schedule_update", self._on_schedule_update)
        self.event_bus.subscribe("void_check_needed", self._on_void_check_needed)
        self.event_bus.subscribe("late_swap_alert", self._on_late_swap_alert)
        
        # Schedule Analysis
        self.event_bus.subscribe("schedule.analyze", self._on_schedule_analyze)
        self.event_bus.subscribe("schedule.analysis_complete", self._on_schedule_analysis_complete)
        
        # Injury Impact
        self.event_bus.subscribe("injury_report", self._on_injury_report)
        self.event_bus.subscribe("roster_change", self._on_roster_change)
        self.event_bus.subscribe("injury.impact_computed", self._on_injury_impact_computed)
        self.event_bus.subscribe("injury_impact.query", self._on_injury_impact_query)
        
        # Signal Attribution
        self.event_bus.subscribe("signal_attribution.run_ablation", self._on_signal_attribution_ablation)
        self.event_bus.subscribe("signal_attribution.run_attribution", self._on_signal_attribution_attribution)
        self.event_bus.subscribe("signal_attribution.get_weights", self._on_signal_attribution_weights)
        self.event_bus.subscribe("signal_attribution.get_correlations", self._on_signal_attribution_correlations)
        
        # Feature Computation
        self.event_bus.subscribe("game.final", self._on_game_final)
        self.event_bus.subscribe("weekly.refresh", self._on_weekly_refresh)
        self.event_bus.subscribe("seasonal.refresh", self._on_seasonal_refresh)
        self.event_bus.subscribe("feature.compute_request", self._on_feature_compute_request)
        self.event_bus.subscribe("feature.computation_complete", self._on_feature_computation_complete)
        
        # Feature Freshness Alerting
        self.event_bus.subscribe("feature.freshness.alert", self._on_feature_freshness_alert)
        self.event_bus.subscribe("feature.freshness.status", self._on_feature_freshness_status)
        
        # CLV Attribution
        self.event_bus.subscribe("clv.attribution_complete", self._on_clv_attribution_complete)
        self.event_bus.subscribe("clv.decay_alert", self._on_clv_decay_alert)
        
        # Auto-Retrain Triggers (log only - MLPipelineAgent subscribes directly to model.retrain_triggered/needed)
        self.event_bus.subscribe("model.retrain_triggered", self._on_model_retrain_triggered)
        self.event_bus.subscribe("model.retrain_needed", self._on_model_retrain_needed)
        
        # Model Rollback (response/ack only - direct producer->consumer for rollback requests)
        self.event_bus.subscribe("model.rollback_response", self._on_model_rollback_response)
        
        # New Sharp/Market Agents
        self.event_bus.subscribe("sharp.divergence_detected", self._on_sharp_divergence)
        self.event_bus.subscribe("sharp.steam_move", self._on_sharp_steam)
        self.event_bus.subscribe("clv.record", self._on_clv_record)
        self.event_bus.subscribe("clv.summary", self._on_clv_summary)
        self.event_bus.subscribe("arbitrage.opportunity", self._on_arbitrage_opportunity)
        self.event_bus.subscribe("arbitrage.middle", self._on_arbitrage_middle)
        self.event_bus.subscribe("weather.impact_updated", self._on_weather_impact)
        self.event_bus.subscribe("injury.replacement_projection", self._on_injury_replacement)
        
    # ============================================================
    # Event Handlers (wire agents together)
    # ============================================================
    
    async def _on_steam_detected(self, event: Event) -> None:
        """Steam detected → trigger Scout research."""
        await self.event_bus.publish("research.triggered", {
            "trigger": "steam",
            "sport": event.data.get("sport"),
            "market": event.data.get("market"),
            "team": event.data.get("team"),
            "line_before": event.data.get("line_before"),
            "line_after": event.data.get("line_after"),
        })
    
    async def _on_rlm_detected(self, event: Event) -> None:
        """RLM detected → trigger Scout research."""
        await self.event_bus.publish("research.triggered", {
            "trigger": "rlm",
            "sport": event.data.get("sport"),
            "market": event.data.get("market"),
            "team": event.data.get("team"),
            "public_pct": event.data.get("public_pct"),
        })
    
    async def _on_line_move(self, event: Event) -> None:
        """Line move → notify relevant agents."""
        pass
    
    async def _on_injury_alert(self, event: Event) -> None:
        """Injury alert → trigger research and live betting."""
        await self.event_bus.publish("research.triggered", {
            "trigger": "injury",
            "sport": event.data.get("sport"),
            "team": event.data.get("team"),
            "player": event.data.get("player"),
        })
        
        await self.event_bus.publish("live.injury_alert", event.data)
    
    async def _on_regime_changed(self, event: Event) -> None:
        """Regime change → broadcast to all agents."""
        # Already handled by RegimeDetection agent publishing to all
        pass
    
    async def _on_sharp_signal(self, event: Event) -> None:
        """Sharp money signal → trigger research."""
        await self.event_bus.publish("research.triggered", {
            "trigger": "sharp_money",
            "sharp_name": event.data.get("sharp_name"),
            "sport": event.data.get("sport"),
            "market": event.data.get("market"),
            "side": event.data.get("side"),
        })
    
    async def _on_picks_generated(self, event: Event) -> None:
        """Scout generated picks → log to shadow ledger → send to Portfolio Manager for sizing."""
        picks = event.data.get("picks", [])
        run_id = event.data.get("run_id", "")
        
        # Log picks to shadow ledger for paper trading / backtesting
        try:
            from .shadow import get_shadow_ledger
            shadow_ledger = get_shadow_ledger(self._db)
            for pick in picks:
                pick["run_id"] = run_id
                pick["source"] = "agent"
                shadow_ledger.log_pick(pick)
            print(f"[Orchestrator] Logged {len(picks)} picks to shadow ledger (run_id: {run_id})")
        except Exception as e:
            print(f"[Orchestrator] Shadow ledger logging error: {e}")
        
        # PortfolioManager subscribes to this
        pass
    
    async def _on_bet_sized(self, event: Event) -> None:
        """Bet sized → collect for daily batch summary (no immediate alert)."""
        pick_data = event.data.get("pick", {})
        units = event.data.get("units", 0)
        
        # Add sizing info to pick
        pick_data["_sized_units"] = units
        
        # Collect for batch summary (categorize by bet_type)
        bet_type = pick_data.get("bet_type", "pick")
        if bet_type == "parlay":
            self._pending_parlays.append(pick_data)
        elif bet_type in ("player_prop", "prop", "player_props"):
            self._pending_props.append(pick_data)
        else:
            self._pending_picks.append(pick_data)
        
        # Request explanation for the pick
        await self.event_bus.publish("explain.pick", {"pick": pick_data})
    
    # Initialize pending collections
    _pending_picks: List[Dict] = []
    _pending_props: List[Dict] = []
    _pending_parlays: List[Dict] = []
    
    # ============================================================
    # Void Rules & Late Swap Handlers
    # ============================================================
    
    async def _on_game_status(self, event: Event) -> None:
        """Game status update (postponed, suspended, final) → forward to VoidRulesAgent."""
        await self.event_bus.publish("void_rules.game_status", event.data)
        
    async def _on_injury_report(self, event: Event) -> None:
        """Injury report → forward to LateSwapAgent and trigger research."""
        await self.event_bus.publish("late_swap.injury_report", event.data)
        await self.event_bus.publish("research.triggered", {
            "trigger": "injury",
            "sport": event.data.get("sport"),
            "team": event.data.get("team"),
            "player": event.data.get("player"),
        })
        
    async def _on_weather_update(self, event: Event) -> None:
        """Weather update → forward to LateSwapAgent for delay handling."""
        await self.event_bus.publish("late_swap.weather_update", event.data)
        
    async def _on_schedule_update(self, event: Event) -> None:
        """Schedule update (postponed, rescheduled) → forward to both agents."""
        await self.event_bus.publish("schedule_update", event.data)
        await self.event_bus.publish("schedule_update", event.data)
        
    async def _on_void_check_needed(self, event: Event) -> None:
        """Void check needed → forward to VoidRulesAgent."""
        await self.event_bus.publish("void_rules.void_check", event.data)
        
    async def _on_late_swap_alert(self, event: Event) -> None:
        """Late swap alert → notify research and live betting."""
        await self.event_bus.publish("research.triggered", {
            "trigger": "late_swap",
            "player": event.data.get("player_name"),
            "team": event.data.get("team"),
            "sport": event.data.get("sport"),
            "market": event.data.get("market"),
            "severity": event.data.get("severity"),
        })
        await self.event_bus.publish("live.late_swap_alert", event.data)
    
    # ============================================================
    # Schedule Analysis Handlers
    # ============================================================
    
    async def _on_schedule_analyze(self, event: Event) -> None:
        """Schedule analysis request → forward to ScheduleAgent."""
        await self.event_bus.publish("schedule.analysis", event.data)
        
    async def _on_schedule_analysis_complete(self, event: Event) -> None:
        """Schedule analysis complete → forward to Kelly/Portfolio for sizing adjustments."""
        schedule = event.data.get("schedule", {})
        if schedule.get("net_impact", 0) != 0:
            # Adjust Kelly sizing based on schedule impact
            impact = schedule["net_impact"]
            await self.event_bus.publish("kelly.schedule_adjustment", {
                "team": event.data.get("team"),
                "sport": event.data.get("sport"),
                "game_id": event.data.get("game_id"),
                "schedule_impact": impact,
                "fatigue_score": schedule.get("fatigue_score", 0),
                "rest_days": schedule.get("rest_days"),
                "travel_miles": schedule.get("travel_miles"),
            })
        
    # ============================================================
    # Injury Impact Handlers
    # ============================================================
    
    async def _on_roster_change(self, event: Event) -> None:
        """Roster change (IR, activation, etc.) → forward to InjuryImpactAgent."""
        await self.event_bus.publish("injury_impact.roster_change", event.data)
        
    async def _on_injury_impact_computed(self, event: Event) -> None:
        """Injury impact computed → forward to Kelly/Portfolio for sizing adjustments."""
        impact = event.data.get("impact", {})
        if impact.get("team_epa_impact", 0) != 0 or impact.get("spread_impact", 0) != 0:
            await self.event_bus.publish("kelly.injury_adjustment", {
                "player": impact.get("player_name"),
                "team": impact.get("team"),
                "position": impact.get("position"),
                "severity": impact.get("severity"),
                "team_epa_impact": impact.get("team_epa_impact", 0),
                "spread_impact": impact.get("spread_impact", 0),
                "team_total_impact": impact.get("team_total_impact", 0),
                "player_prop_impacts": impact.get("player_prop_impacts", {}),
            })
        
    async def _on_injury_impact_query(self, event: Event) -> None:
        """Query injury impact for specific game/team."""
        game_id = event.data.get("game_id")
        team = event.data.get("team")
        if game_id:
            # Forward to InjuryImpactAgent
            await self.event_bus.publish("injury_impact.get_game_impact", {
                "game_id": game_id,
                "team": event.data.get("team")
            })
        
    # ============================================================
    # Signal Attribution Handlers
    # ============================================================
    
    async def _on_signal_attribution_ablation(self, event: Event) -> None:
        """Run signal ablation study."""
        signal_name = event.data.get("signal_name")
        if signal_name:
            await self.event_bus.publish("signal_attribution.ablation_result", {
                "signal_name": signal_name
            })
        
    async def _on_signal_attribution_attribution(self, event: Event) -> None:
        """Run signal attribution."""
        await self.event_bus.publish("signal_attribution.attribution_result", {})
        
    async def _on_signal_attribution_weights(self, event: Event) -> None:
        """Get signal weights."""
        await self.event_bus.publish("signal_attribution.weights_result", {})
        
    async def _on_signal_attribution_correlations(self, event: Event) -> None:
        """Get signal correlations."""
        await self.event_bus.publish("signal_attribution.correlations_result", {})
        
    
    # ============================================================
    # Feature Computation Handlers
    # ============================================================
    
    async def _on_game_final(self, event: Event) -> None:
        """Game final → trigger post-game feature computation."""
        # FeatureComputationAgent subscribes to this
        pass
    
    async def _on_weekly_refresh(self, event: Event) -> None:
        """Weekly refresh → trigger weekly feature computation."""
        pass
    
    async def _on_seasonal_refresh(self, event: Event) -> None:
        """Seasonal refresh → trigger seasonal feature computation."""
        pass
    
    async def _on_feature_compute_request(self, event: Event) -> None:
        """Manual feature computation request."""
        pass
    
    async def _on_feature_computation_complete(self, event: Event) -> None:
        """Feature computation complete → notify relevant agents."""
        # Could trigger signal recomputation, etc.
        pass
    
    # ============================================================
    # Feature Freshness Alert Handlers
    # ============================================================
    
    async def _on_feature_freshness_alert(self, event: Event) -> None:
        """Feature freshness alert → send notification to operators."""
        data = event.data
        stale_count = data.get("stale_count", 0)
        stale_features = data.get("stale_features", [])
        
        if stale_count > 0:
            # Send alert via notification hub
            await self.event_bus.publish("notification.send", {
                "channel": "telegram",
                "subject": f"⚠️ Feature Freshness Alert: {stale_count} Stale Features",
                "body": f"Detected {stale_count} stale/expired features requiring attention.",
                "priority": "high",
                "metadata": {
                    "alert_type": "feature_freshness",
                    "stale_count": stale_count,
                    "features": stale_features[:10]  # Limit to first 10
                }
            })
            
            # Could also trigger recomputation for critical features
            for feature in stale_features:
                if feature.get("severity") in ["expired", "critical"]:
                    await self.event_bus.publish("feature.compute_request", {
                        "entity_id": feature.get("entity_id"),
                        "entity_type": feature.get("entity_type"),
                        "sport": feature.get("sport"),
                        "schedule": "post_game",
                        "reason": "freshness_alert"
                    })
    
    async def _on_feature_freshness_status(self, event: Event) -> None:
        """Feature freshness status → log metrics."""
        data = event.data
        fresh = data.get("fresh_count", 0)
        stale = data.get("stale_count", 0)
        expiring = data.get("expiring_soon_count", 0)
        total = data.get("total_cached", 0)
        
        # Log freshness metrics
        print(f"[FeatureStore] Freshness: {fresh} fresh, {expiring} expiring soon, {stale} stale (total: {total})")
        
        # Could publish to metrics system
        await self.event_bus.publish("metrics.feature_freshness", {
            "fresh_count": fresh,
            "stale_count": stale,
            "expiring_soon_count": expiring,
            "total_cached": total,
            "freshness_pct": fresh / max(1, total) * 100
        }        )
    
    # ============================================================
    # CLV Attribution Handlers
    # ============================================================
    
    async def _on_clv_attribution_complete(self, event: Event) -> None:
        """CLV attribution analysis complete → log metrics."""
        data = event.data
        signal_metrics = data.get("signal_metrics", {})
        category_summaries = data.get("category_summaries", {})
        
        print(f"[CLVAttribution] Analysis complete: {len(signal_metrics)} signals, {len(category_summaries)} categories")
        
        # Publish metrics for monitoring
        await self.event_bus.publish("metrics.clv_attribution", {
            "signal_count": len(signal_metrics),
            "category_count": len(category_summaries),
            "timestamp": datetime.utcnow().isoformat()
        })
        
    async def _on_clv_decay_alert(self, event: Event) -> None:
        """CLV decay alert → notify operators."""
        data = event.data
        category = data.get("category")
        decay = data.get("decay_bps_per_hour")
        threshold = data.get("threshold")
        
        print(f"[CLVAttribution] DECAY ALERT: {category} decaying at {decay:.1f} bps/hr (threshold: {threshold:.1f})")
        
        # Send notification
        await self.event_bus.publish("notification.send", {
            "channel": "telegram",
            "subject": f"⚠️ CLV Decay Alert: {category}",
            "body": f"Signal category {category} decaying at {decay:.1f} bps/hr (threshold: {threshold:.1f} bps/hr)",
            "priority": "high",
            "metadata": {
                "alert_type": "clv_decay",
                "category": category,
                "decay_bps_per_hour": decay,
                "threshold": threshold
            }
        })
    
    # ============================================================
    # Auto-Retrain Handlers
    # ============================================================
    
    async def _on_model_retrain_triggered(self, event: Event) -> None:
        """Auto-retrain triggered by drift detection → log only (MLPipelineAgent subscribes directly)."""
        data = event.data
        print(f"[Orchestrator] Auto-retrain triggered: {data.get('trigger')} - {data.get('drift_type')} in {data.get('feature_name')}")
        
    async def _on_model_retrain_needed(self, event: Event) -> None:
        """Explicit retrain request for specific model → log only (MLPipelineAgent subscribes directly)."""
        data = event.data
        model_name = data.get("model_name")
        reason = data.get("reason")
        print(f"[Orchestrator] Explicit retrain needed: {model_name} - {reason}")
    
    # ============================================================
    # Model Rollback Handlers
    # ============================================================
    
    async def _on_model_rollback_response(self, event: Event) -> None:
        """Model rollback completed → log result."""
        data = event.data
        model_name = data.get("model_name")
        success = data.get("success", False)
        print(f"[Orchestrator] Model rollback response: {model_name} - {'success' if success else 'failed'}")
        if not success:
            await self.event_bus.publish("notification.send", {
                "channel": "telegram",
                "subject": f"⚠️ Model Rollback Failed: {model_name}",
                "body": f"Model rollback for {model_name} failed. Manual intervention required.",
                "priority": "high",
                "metadata": {
                    "alert_type": "model_rollback_failed",
                    "model_name": model_name
                }
            })
    
    
    _pending_parlays: List[Dict] = []
    
    async def _flush_pending_picks(self) -> None:
        """Send daily batch summary and clear pending."""
        if self._pending_picks or self._pending_props or self._pending_parlays:
            await self._send_daily_summary(
                self._pending_picks,
                self._pending_props,
                self._pending_parlays
            )
            self._pending_picks.clear()
            self._pending_props.clear()
            self._pending_parlays.clear()
    
    async def _on_bet_rejected(self, event: Event) -> None:
        """Bet rejected → log and notify."""
        pass
    
    async def _send_pick_alert(self, pick_data: Dict, units: float) -> None:
        """Send formatted pick alert to Telegram."""
        # Skip if live silent mode enabled (VM ingest-only)
        import os
        if os.getenv("STATSCOUT_LIVE_SILENT") == "1":
            return
            
        try:
            # Format pick for Telegram
            message = self._format_pick_message(pick_data, units)
            
            # Send via NotificationHub
            from ..notification_hub import Notification, ChannelType, NotificationPriority
            
            notification = Notification(
                channel=ChannelType.TELEGRAM,
                recipient="telegram_chat",  # Will be resolved by provider
                subject="Pick Alert",
                body=message,
                priority=NotificationPriority.HIGH,
                metadata={"pick_id": pick_data.get("event_id"), "type": "pick_alert"}
            )
            
            # Get notification hub from agents if available
            hub = self.agents.get("notification_hub")
            if hub:
                await hub.send_notification(notification)
            else:
                # Fallback: direct publish to notification queue
                await self.event_bus.publish("notification.send", {
                    "channel": "telegram",
                    "message": message,
                    "priority": "high"
                })
        except Exception as e:
            print(f"Failed to send pick alert: {e}")
    
    def _format_pick_message(self, pick: Dict, units: float) -> str:
        """Format single pick for immediate Telegram alert."""
        sport_emoji = {
            "NFL": "🏈", "NBA": "🏀", "MLB": "⚾", "NHL": "🏒",
            "NCAAF": "🏈", "NCAAB": "🏀", "SOCCER": "⚽",
            "UFC": "🥊", "BOXING": "🥊", "GOLF": "⛳", "TENNIS": "🎾"
        }.get(pick.get("sport", ""), "🏈")
        
        market = pick.get("market", "")
        side = pick.get("side", "")
        line = pick.get("line", 0)
        price = pick.get("price", 0)
        edge = pick.get("edge", 0)
        
        if line > 0:
            line_str = f"{side} {line:+.1f}"
        else:
            line_str = f"{side} {line:.1f}"
        
        price_str = f"{price:+d}" if price > 0 else str(price)
        consensus = pick.get("metadata", {}).get("consensus", "N/A")
        signals = pick.get("metadata", {}).get("agent_signals", {})
        
        lines = [
            "🎯 PICK ALERT",
            "━" * 25,
            f"{sport_emoji} {pick.get('event_id', 'Unknown Game')}",
            f"📊 Market: {line_str} @ {price_str}",
            f"⚡ Signal: {line_str} (Model edge: {edge:+.1%})",
            f"🧠 Consensus: {consensus}",
        ]
        
        signal_emoji = {"positive": "📈", "negative": "📉", "neutral": "➡️"}
        for agent, signal in signals.items():
            emoji = signal_emoji.get(signal.get("direction", "neutral"), "➡️")
            desc = signal.get("description", agent)
            lines.append(f"   • {agent}: {desc} {emoji}")
        
        if units > 0:
            lines.append(f"💰 Sizing: {units:.1%} bankroll (Kelly)")
        
        return "\n".join(lines)
    
    async def _send_daily_summary(self, picks: List[Dict], props: List[Dict], parlays: List[Dict]) -> None:
        """Send ranked daily summary of picks, props, and parlays to Telegram."""
        try:
            from ..notify.telegram import digest as tg_digest, dfs_digest as tg_dfs_digest, parlay_digest as tg_parlay_digest
            
            # Sort by model_prob first, then edge (win% then edge)
            picks_sorted = sorted(picks, key=lambda p: (p.get("model_prob", 0), p.get("edge", 0)), reverse=True)
            props_sorted = sorted(props, key=lambda p: (p.get("model_prob", 0), p.get("edge", 0)), reverse=True)
            parlays_sorted = sorted(parlays, key=lambda p: (p.get("win_prob", p.get("model_prob", 0)), p.get("edge", 0)), reverse=True)
            
            # Send picks digest
            if picks_sorted:
                await self._send_telegram_digest("picks", picks_sorted)
            
            if props_sorted:
                try:
                    max_per_event = int(self.config.agent_configs.get("orchestrator", {}).get("max_props_per_event", 2))
                except (TypeError, ValueError):
                    max_per_event = 2
                if max_per_event > 0:
                    seen_events: Dict[str, int] = {}
                    capped_props: List[Dict] = []
                    for prop in props_sorted:
                        event_key = str(prop.get("event_id") or prop.get("game_id") or prop.get("event") or prop.get("teams") or prop.get("sport") or "unknown")
                        if seen_events.get(event_key, 0) >= max_per_event:
                            continue
                        seen_events[event_key] = seen_events.get(event_key, 0) + 1
                        capped_props.append(prop)
                    if len(capped_props) != len(props_sorted):
                        print(f"[Orchestrator] Truncated props digest from {len(props_sorted)} to {len(capped_props)} (max_props_per_event={max_per_event})")
                    props_sorted = capped_props
                await self._send_telegram_digest("props", props_sorted)
            
            # Send parlays digest
            if parlays_sorted:
                await self._send_telegram_digest("parlays", parlays_sorted)
                
        except Exception as e:
            print(f"Failed to send daily summary: {e}")
    
    async def _send_telegram_digest(self, dtype: str, items: List[Dict]) -> None:
        """Send formatted digest to Telegram using existing notify functions."""
        try:
            from ..notify import telegram
            
            if dtype == "picks":
                # Use existing digest function
                telegram.digest(items)
            elif dtype == "props":
                telegram.dfs_digest(items)
            elif dtype == "parlays":
                telegram.parlay_digest(items)
        except Exception as e:
            print(f"Failed to send {dtype} digest: {e}")
    
    async def _run_daily_picks_cycle(self) -> None:
        """
        Run the full pick generation cycle (called 3x/day).
        Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
        """
        from ..scheduled_cycle import run_scheduled_cycle
        await run_scheduled_cycle(self)
        
        # Weekly backtest report (run on first cycle of Monday UTC)
        try:
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            if now.weekday() == 0 and now.hour < 12:  # Monday before noon
                await self._trigger_weekly_backtest_report()
        except Exception as e:
            print(f"[Orchestrator] Weekly backtest report check failed: {e}")

    async def _trigger_weekly_backtest_report(self) -> None:
        """Trigger weekly backtest report via NotificationAgent."""
        if self.event_bus:
            await self.event_bus.publish("backtest.report.request", {
                "sport": "all",
                "market": "all",
                "days_back": 7,
            })
    
    async def _on_explain_pick(self, event: Event) -> None:
        """Explain pick request → Explainability."""
        pass
    
    async def _on_explain_pick_response(self, event: Event) -> None:
        """Explanation returned → enhance notification if needed."""
        # Could update the Telegram message with explanation
        pass
    
    async def _on_market_posted(self, event: Event) -> None:
        """Market Maker posted lines."""
        pass
    
    async def _on_bet_filled(self, event: Event) -> None:
        """Bet filled on Market Maker."""
        pass
    
    async def _on_sgp_build_requested(self, event: Event) -> None:
        """SGP build requested → SGPBuilder + PropCorrelation."""
        pass
    
    async def _on_correlation_group_found(self, event: Event) -> None:
        """Correlation group found → notify SGPBuilder."""
        pass
    
    async def _on_live_signal(self, event: Event) -> None:
        """Live signal received (no-op: live pick bridge not yet implemented)."""
        pass

    async def _on_live_bet_opportunity(self, event: Event) -> None:
        """Live bet opportunity → PortfolioManager for sizing."""
        pass
    
    async def _on_live_odds_update(self, event: Event) -> None:
        """Live odds update (no-op: live pick bridge moved to LiveBettingAgent)."""
        pass

    async def _on_backtest_completed(self, event: Event) -> None:
        """Backtest completed → update gates."""
        pass
    
    async def _on_optimization_completed(self, event: Event) -> None:
        """Gate optimization completed → apply new gates."""
        pass
    
    async def _on_feature_get(self, event: Event) -> None:
        """Feature get request → FeatureStore."""
        pass
    
    async def _on_feature_set(self, event: Event) -> None:
        """Feature set request → FeatureStore."""
        pass
    
    async def _on_explain_pick(self, event: Event) -> None:
        """Explain pick request → Explainability."""
        pass
    
    async def _on_kelly_stakes(self, event: Event) -> None:
        """Kelly stakes calculated → forward to PortfolioConstruction."""
        pass  # PortfolioConstruction handles via event bus subscription
    
    async def _on_portfolio_allocation(self, event: Event) -> None:
        """Portfolio allocation ready → send to Telegram/execution."""
        data = event.data
        run_id = data.get("run_id")
        allocation = data.get("allocation", {})
        positions = allocation.get("positions", [])
        total_exposure = allocation.get("total_exposure", 0)
        
        print(f"[Orchestrator] Portfolio allocation ready: {len(positions)} positions, {total_exposure:.2f}u exposure")
        # Forward to Telegram via existing notification system
        # Forward to execution if live betting enabled
    
    async def _on_regime_adjustments(self, event: Event) -> None:
        """Regime adjustments → broadcast to all agents via event bus."""
        # Already handled by RegimeDetectionAgent publishing to all
        pass
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime change → notify all agents."""
        pass
    
    async def _on_gates_results(self, event: Event) -> None:
        """Gate Council results → forward to pipeline."""
        data = event.data
        run_id = data.get("run_id")
        passed = data.get("passed", [])
        rejected = data.get("rejected", [])
        summary = data.get("summary", {})
        
        print(f"[Orchestrator] GateCouncil results: {summary.get('passed', 0)} passed, {summary.get('rejected', 0)} rejected")
        
        # Forward to main pipeline via event bus
        await self.event_bus.publish("gates.result", {
            "run_id": run_id,
            "filtered": [d.get("candidate", {}) for d in passed],
            "paper_kills": [d.get("candidate", {}) for d in rejected],
            "gate_results": data.get("gate_results", [])
        })
    
    async def _on_gates_single_result(self, event: Event) -> None:
        """Gate Council single candidate result."""
        data = event.data
        decision = data.get("decision", {})
        
        print(f"[Orchestrator] GateCouncil single: {decision.get('candidate_id')} -> {'PASS' if decision.get('final_decision') else 'REJECT'}")
        
        # Forward to live/parlay pipeline
        await self.event_bus.publish("gates.single_result", {
            "candidate_id": data.get("candidate_id"),
            "decision": decision
        })
    
    async def _on_memory_store_episode(self, event: Event) -> None:
        """Episode stored → log."""
        data = event.data
        episode_id = data.get("episode_id", "unknown")
        result = data.get("result", "unknown")
        pnl = data.get("pnl", 0)
        print(f"[Orchestrator] Episode stored: {episode_id} - {result} ({pnl:+.2f}u)")
    
    async def _on_memory_procedural_result(self, event: Event) -> None:
        """Procedural config retrieved → forward to requesting agent."""
        pass  # Handled by requesting agent via event bus
    
    async def _on_memory_semantic_result(self, event: Event) -> None:
        """Semantic patterns retrieved → forward."""
        pass
    
    async def _on_memory_archive_result(self, event: Event) -> None:
        """Strategy archive retrieved → forward."""
        pass
    
    async def _on_memory_reflection_complete(self, event: Event) -> None:
        """Reflection completed → log and potentially trigger adjustments."""
        data = event.data
        reflection_id = data.get("reflection_id", "unknown")
        insights = data.get("insights", [])
        adjustments = data.get("adjustments", [])
        print(f"[Orchestrator] Reflection {reflection_id}: {len(insights)} insights, {len(adjustments)} adjustments")
    
    async def _on_evaluation_track_trade(self, event: Event) -> None:
        """Paper trade tracked → log."""
        data = event.data
        trade_id = data.get("trade_id", "unknown")
        sport = data.get("sport", "")
        market = data.get("market", "")
        print(f"[Orchestrator] Paper trade tracked: {trade_id} ({sport} {market})")
    
    async def _on_evaluation_grade_trade(self, event: Event) -> None:
        """Paper trade graded → log."""
        data = event.data
        trade_id = data.get("trade_id", "unknown")
        result = data.get("result", "unknown")
        pnl = data.get("pnl", 0)
        print(f"[Orchestrator] Paper trade graded: {trade_id} -> {result} ({pnl:+.2f}u)")
    
    async def _on_evaluation_metrics_result(self, event: Event) -> None:
        """Evaluation metrics computed → log key metrics."""
        data = event.data
        metrics = data.get("metrics", {})
        if metrics:
            cr = metrics.get("cumulative_return", 0)
            sharpe = metrics.get("sharpe_ratio", 0)
            wr = metrics.get("win_rate", 0)
            clv = metrics.get("clv_pct", 0)
            print(f"[Orchestrator] Evaluation: CR={cr:+.2f}u, Sharpe={sharpe:.2f}, WR={wr:.1%}, CLV%={clv:.1%}")
    
    async def _on_evaluation_dashboard_result(self, event: Event) -> None:
        """Dashboard data ready → could push to monitoring."""
        pass  # Could integrate with monitoring/alerting
    
    async def _on_evaluation_alerts(self, event: Event) -> None:
        """Evaluation alerts → log and potentially halt."""
        data = event.data
        alerts = data.get("alerts", [])
        for alert in alerts:
            severity = alert.get("severity", "unknown")
            msg = alert.get("message", "")
            print(f"[Orchestrator] EVALUATION ALERT [{severity.upper()}]: {msg}")
            if severity == "red":
                # Could trigger circuit breaker
                await self.event_bus.publish("risk.circuit_breaker", {
                    "source": "evaluation",
                    "alert": alert
                })
    
    async def _on_config_request_change(self, event: Event) -> None:
        """Config change request → forward to ConfigManager (auto-handled)."""
        pass  # ConfigManager handles directly
    
    async def _on_config_changed(self, event: Event) -> None:
        """Config changed → broadcast to all agents."""
        data = event.data
        path = data.get("path", [])
        new_value = data.get("new_value")
        agent = data.get("agent", "unknown")
        print(f"[Orchestrator] Config changed by {agent}: {'.'.join(path)} = {new_value}")
    
    async def _on_config_loaded(self, event: Event) -> None:
        """Config loaded → log."""
        print(f"[Orchestrator] Config loaded/updated")
    
    # Meta-Learning handlers
    async def _on_meta_record_decision(self, event: Event) -> None:
        """Meta-learning decision recorded."""
        pass  # MetaLearning handles directly
    
    async def _on_meta_record_outcome(self, event: Event) -> None:
        """Meta-learning outcome recorded."""
        pass
    
    async def _on_meta_weights_result(self, event: Event) -> None:
        """Meta-learning weights computed."""
        data = event.data
        regime = data.get("regime", "normal")
        weights = data.get("weights", {})
        print(f"[Orchestrator] Meta weights for {regime}: {len(weights)} agents")
    
    async def _on_meta_rankings_result(self, event: Event) -> None:
        """Meta-learning agent rankings."""
        data = event.data
        regime = data.get("regime", "normal")
        rankings = data.get("rankings", [])
        print(f"[Orchestrator] Meta rankings for {regime}: top {min(3, len(rankings))} agents")
    
    # Causal Inference handlers
    async def _on_causal_hypotheses_generated(self, event: Event) -> None:
        """Causal hypotheses generated from post-mortem."""
        data = event.data
        hypotheses = data.get("hypotheses", [])
        print(f"[Orchestrator] Causal hypotheses generated: {len(hypotheses)}")
    
    async def _on_causal_experiment_result(self, event: Event) -> None:
        """Causal experiment completed."""
        data = event.data
        success = data.get("success", False)
        print(f"[Orchestrator] Causal experiment: {'success' if success else 'failed'}")
    
    async def _on_causal_pathways_result(self, event: Event) -> None:
        """Causal pathways discovered."""
        data = event.data
        pathways = data.get("pathways", [])
        print(f"[Orchestrator] Causal pathways: {len(pathways)}")
    
    async def _on_causal_counterfactual_result(self, event: Event) -> None:
        """Causal counterfactual estimated."""
        data = event.data
        print(f"[Orchestrator] Counterfactual estimate: {data.get('estimate', {})}")
    
    # Counterfactual handlers
    async def _on_counterfactual_simulate_result(self, event: Event) -> None:
        """Counterfactual simulation started."""
        data = event.data
        exp_id = data.get("experiment_id")
        print(f"[Orchestrator] Counterfactual simulation started: {exp_id}")
    
    async def _on_counterfactual_report_result(self, event: Event) -> None:
        """Counterfactual report ready."""
        data = event.data
        rec = data.get("report", {}).get("recommendation", "unknown")
        print(f"[Orchestrator] Counterfactual recommendation: {rec}")
    
    async def _on_counterfactual_completed(self, event: Event) -> None:
        """Counterfactual experiment completed."""
        data = event.data
        print(f"[Orchestrator] Counterfactual experiment completed")
    
    # Typed Contracts handlers
    async def _on_contracts_validate_result(self, event: Event) -> None:
        """Schema validation result."""
        data = event.data
        valid = data.get("valid", True)
        if not valid:
            print(f"[Orchestrator] Schema validation FAILED: {data.get('errors', [])}")
    
    async def _on_contracts_schema_result(self, event: Event) -> None:
        """Schema retrieved."""
        pass
    
    async def _on_contracts_schemas_result(self, event: Event) -> None:
        """Schemas listed."""
        pass
    
    async def _on_contracts_stats_result(self, event: Event) -> None:
        """Validation stats."""
        data = event.data
        stats = data.get("stats", {})
        print(f"[Orchestrator] Contracts stats: {stats.get('passed', 0)} passed, {stats.get('failed', 0)} failed")
    
    # Population Training handlers
    async def _on_pbt_evolve_result(self, event: Event) -> None:
        """PBT evolution completed."""
        data = event.data
        regime = data.get("regime", "unknown")
        deployed = data.get("deployed", False)
        print(f"[Orchestrator] PBT evolution for {regime}: {'deployed' if deployed else 'no deploy'}")
    
    async def _on_pbt_best_config_result(self, event: Event) -> None:
        """Best PBT config retrieved."""
        pass
    
    async def _on_pbt_population_result(self, event: Event) -> None:
        """Population state retrieved."""
        pass
    
    async def _on_pbt_history_result(self, event: Event) -> None:
        """Evolution history retrieved."""
        pass
    
    # Adversarial handlers
    async def _on_adversarial_scenario_result(self, event: Event) -> None:
        """Adversarial scenario completed."""
        data = event.data
        status = data.get("result", {}).get("status", "unknown")
        scenario = data.get("result", {}).get("scenario_id", "unknown")
        print(f"[Orchestrator] Adversarial test {scenario}: {status}")
    
    async def _on_adversarial_all_result(self, event: Event) -> None:
        """All adversarial scenarios completed."""
        data = event.data
        results = data.get("results", [])
        failed = sum(1 for r in results if r.get("result", {}).get("status") == "failed")
        print(f"[Orchestrator] Adversarial batch: {len(results)} tests, {failed} failed")
    
    async def _on_adversarial_fuzz_result(self, event: Event) -> None:
        """Fuzzing completed."""
        data = event.data
        result = data.get("result", {})
        crashes = result.get("crashes", 0)
        print(f"[Orchestrator] Fuzzing: {result.get('mutations_tested', 0)} tests, {crashes} crashes")
    
    async def _on_adversarial_results_result(self, event: Event) -> None:
        """Adversarial results retrieved."""
        pass
    
    async def _on_adversarial_scenarios_result(self, event: Event) -> None:
        """Scenarios listed."""
        pass
    
    # Online Calibration handlers
    async def _on_calibration_raw_prediction(self, event: Event) -> None:
        """Raw prediction received for calibration."""
        pass  # OnlineCalibration handles directly
    
    async def _on_calibration_outcome(self, event: Event) -> None:
        """Outcome received for calibration."""
        pass
    
    async def _on_calibration_calibrated_result(self, event: Event) -> None:
        """Calibrated probability result."""
        data = event.data
        raw = data.get("raw_prob", 0)
        cal = data.get("calibrated_prob", 0)
        model = data.get("model_name", "unknown")
        print(f"[Orchestrator] Calibrated {model}: {raw:.3f} -> {cal:.3f}")
    
    async def _on_calibration_metrics_result(self, event: Event) -> None:
        """Calibration metrics updated."""
        data = event.data
        metrics = data.get("metrics", {})
        for key, m in metrics.items():
            ece = m.get("ece", 0)
            print(f"[Orchestrator] Calibration {key}: ECE={ece:.4f}")
    
    async def _on_calibration_best_model_result(self, event: Event) -> None:
        """Best calibrated model selected."""
        data = event.data
        model = data.get("model_name", "unknown")
        regime = data.get("regime", "normal")
        print(f"[Orchestrator] Best calibrated model for {regime}: {model}")
    
    # Online Pricing handlers
    async def _on_pricing_price_update(self, event: Event) -> None:
        """Price update received for pricing."""
        pass  # OnlinePricing handles directly
    
    async def _on_pricing_fair_odds_result(self, event: Event) -> None:
        """Fair odds computed."""
        data = event.data
        fair = data.get("fair_odds", {})
        price = fair.get("fair_price", 0)
        print(f"[Orchestrator] Fair odds update: {price}")
    
    async def _on_pricing_metrics_result(self, event: Event) -> None:
        """Pricing metrics updated."""
        pass
    
    # Conformal Prediction handlers
    async def _on_conformal_raw_prediction(self, event: Event) -> None:
        """Raw prediction for conformal."""
        pass
    
    async def _on_conformal_outcome(self, event: Event) -> None:
        """Outcome for conformal calibration."""
        pass
    
    async def _on_conformal_predict_result(self, event: Event) -> None:
        """Conformal prediction with interval."""
        data = event.data
        pred = data.get("point_prediction", 0)
        lower = data.get("interval_lower", 0)
        upper = data.get("interval_upper", 0)
        print(f"[Orchestrator] Conformal prediction: {pred:.3f} [{lower:.3f}, {upper:.3f}]")
    
    async def _on_conformal_metrics_result(self, event: Event) -> None:
        """Conformal metrics updated."""
        pass
    
    # Risk Parity / CVaR handlers
    async def _on_portfolio_cvar_result(self, event: Event) -> None:
        """CVaR optimization completed."""
        data = event.data
        success = data.get("success", False)
        print(f"[Orchestrator] CVaR optimization: {'success' if success else 'failed'}")
    
    async def _on_portfolio_risk_parity_result(self, event: Event) -> None:
        """Risk Parity optimization completed."""
        data = event.data
        success = data.get("success", False)
        print(f"[Orchestrator] Risk Parity: {'success' if success else 'failed'}")
    
    async def _on_portfolio_risk_metrics_result(self, event: Event) -> None:
        """Portfolio risk metrics updated."""
        data = event.data
        metrics = data.get("metrics", {})
        sharpe = metrics.get("sharpe", 0)
        print(f"[Orchestrator] Portfolio Sharpe: {sharpe:.3f}")
    
    # Multi-Modal Fusion handlers
    async def _on_fusion_modality_data(self, event: Event) -> None:
        """Modality data received for fusion."""
        pass
    
    async def _on_fusion_predict_result(self, event: Event) -> None:
        """Fused prediction generated."""
        data = event.data
        pred = data.get("prediction", 0)
        conf = data.get("confidence", 0)
        print(f"[Orchestrator] Fused prediction: {pred:.3f} (conf={conf:.2f})")
    
    async def _on_fusion_outcome(self, event: Event) -> None:
        """Outcome for fusion model."""
        pass
    
    async def _on_fusion_metrics_result(self, event: Event) -> None:
        """Fusion metrics updated."""
        pass
    
    # RL Live Wagering handlers
    async def _on_rl_raw_prediction(self, event: Event) -> None:
        """Raw RL prediction."""
        pass
    
    async def _on_rl_bet_decision(self, event: Event) -> None:
        """RL bet decision made."""
        data = event.data
        print(f"[Orchestrator] RL Bet Decision: {data.get('action_type')} @ {data.get('stake_fraction'):.3f}")
    
    async def _on_rl_outcome(self, event: Event) -> None:
        """RL bet outcome."""
        pass
    
    async def _on_rl_metrics_result(self, event: Event) -> None:
        """RL metrics updated."""
        pass
    
    # Dynamic Wager Placement handlers
    async def _on_dwp_raw_prediction(self, event: Event) -> None:
        """Raw DWP prediction."""
        pass
    
    async def _on_dwp_decision(self, event: Event) -> None:
        """DWP decision made."""
        data = event.data
        print(f"[Orchestrator] DWP Decision: {data.get('market')} {data.get('side')} @ {data.get('stake_fraction'):.3f}")
    
    async def _on_dwp_outcome(self, event: Event) -> None:
        """DWP outcome."""
        pass
    
    async def _on_dwp_metrics_result(self, event: Event) -> None:
        """DWP metrics updated."""
        pass
    
    # Transfer Learning handlers
    async def _on_transfer_model_update(self, event: Event) -> None:
        """Transfer model updated."""
        pass
    
    async def _on_transfer_prediction(self, event: Event) -> None:
        """Transfer prediction made."""
        pass
    
    # Social Intelligence handlers
    async def _on_social_signal(self, event: Event) -> None:
        """Social signal received."""
        pass
    
    async def _on_consensus_result(self, event: Event) -> None:
        """Consensus result."""
        data = event.data
        print(f"[Orchestrator] Consensus: {data.get('consensus_side')} ({data.get('consensus_strength'):.2f})")
    
    # Profitability Optimization handlers
    async def _on_profitability_bet_rec(self, event: Event) -> None:
        """Profitability bet recommendation."""
        data = event.data
        print(f"[Orchestrator] Profitability Rec: {data.get('market')} @ {data.get('stake_fraction'):.3f} via {data.get('strategy')}")
    
    async def _on_profitability_optimize_response(self, event: Event) -> None:
        """Profitability optimization response."""
        pass
    
    # Graph Neural Network handlers
    async def _on_gnn_embeddings_updated(self, event: Event) -> None:
        """GNN embeddings updated."""
        data = event.data
        sport = data.get("sport", "")
        num_embeddings = len(data.get("embeddings", {}))
        print(f"[Orchestrator] GNN Embeddings Updated: {sport} ({num_embeddings} nodes)")
    
    async def _on_gnn_intransitive_cycles(self, event: Event) -> None:
        """Intransitive dominance cycles detected."""
        data = event.data
        cycles = data.get("cycles", [])
        print(f"[Orchestrator] GNN Intransitive Cycles: {len(cycles)} cycles found")
    
    # Convolutional Attention handlers
    async def _on_conv_attn_result(self, event: Event) -> None:
        """Convolutional Attention result."""
        data = event.data
        market = data.get("market_id", "")
        preds = data.get("predictions", {})
        steam = preds.get("steam_probability", 0)
        liquidity = preds.get("liquidity_score", 0)
        print(f"[Orchestrator] ConvAttn {market}: steam={steam:.2f}, liq={liquidity:.2f}")
    
    # Match Comparison Transformer handlers
    async def _on_mct_response(self, event: Event) -> None:
        """Match Comparison Transformer response."""
        data = event.data
        similar = data.get("similar_matches", [])
        agg = data.get("aggregated_prediction", {})
        print(f"[Orchestrator] MCT: {len(similar)} similar matches, pred={agg}")
    
    # Ensemble Stacking handlers
    async def _on_ensemble_prediction_response(self, event: Event) -> None:
        """Ensemble Stacking prediction response."""
        data = event.data
        print(f"[Orchestrator] Ensemble Prediction: {data.get('prediction'):.4f} from {data.get('ensemble_key')}")
    
    # Active Learning handlers
    async def _on_active_learning_task_created(self, event: Event) -> None:
        """Active Learning task created."""
        data = event.data
        print(f"[Orchestrator] AL Task: {data.get('task_id')} ({len(data.get('features', []))} samples)")
    
    async def _on_active_learning_label(self, event: Event) -> None:
        """Active Learning label received."""
        pass
    
    # Bayesian Uncertainty handlers
    async def _on_bayesian_prediction_response(self, event: Event) -> None:
        """Bayesian prediction response."""
        data = event.data
        pred = data.get("prediction", {})
        print(f"[Orchestrator] Bayesian: mean={pred.get('mean'):.4f}, epistemic={pred.get('epistemic_std'):.4f}")
    
    async def _on_bayesian_calibrate_request(self, event: Event) -> None:
        """Bayesian calibration request."""
        pass
    
    # Player Prop Transformer handlers
    async def _on_props_prediction_response(self, event: Event) -> None:
        """Player Prop Transformer prediction response."""
        data = event.data
        print(f"[Orchestrator] Prop: {data.get('prop_type')} {data.get('line')} pred={data.get('predicted_value'):.1f} edge={data.get('edge_over'):.3f}")
    
    async def _on_props_batch_response(self, event: Event) -> None:
        """Player Prop batch response."""
        data = event.data
        print(f"[Orchestrator] Props Batch: {len(data.get('predictions', []))} predictions")
    
    # Quantum Portfolio handlers
    async def _on_portfolio_optimize_response(self, event: Event) -> None:
        """Quantum Portfolio optimization response."""
        data = event.data
        print(f"[Orchestrator] Quantum Portfolio ({data.get('method')}): Sharpe={data.get('sharpe_ratio'):.3f}, fidelity={data.get('quantum_fidelity'):.2f}")
    
    async def _on_portfolio_rebalance_response(self, event: Event) -> None:
        """Quantum Portfolio rebalance response."""
        pass
    
    async def _on_execution_order_filled(self, event: Event) -> None:
        """Execution order filled → update LiveRisk."""
        pass  # LiveRisk handles via event bus subscription
    
    async def _on_execution_fill(self, event: Event) -> None:
        """Execution partial fill → update LiveRisk."""
        pass  # LiveRisk handles via event bus subscription
    
    async def _on_execution_order_rejected(self, event: Event) -> None:
        """Execution order rejected → log and potentially retry."""
        pass
    
    async def _on_execution_order_expired(self, event: Event) -> None:
        """Execution order expired → log."""
        pass
    
    async def _on_risk_metrics(self, event: Event) -> None:
        """Risk metrics update → log and potentially alert."""
        data = event.data
        risk_level = data.get("risk_level", "green")
        if risk_level in ("orange", "red"):
            print(f"[Orchestrator] Risk level: {risk_level.upper()}")
    
    async def _on_risk_limit_breached(self, event: Event) -> None:
        """Risk limit breached → alert."""
        data = event.data
        breach = data.get("breach", "")
        print(f"[Orchestrator] Risk limit breached: {breach}")
    
    async def _on_risk_circuit_breaker(self, event: Event) -> None:
        """Circuit breaker triggered → halt all new bets."""
        print("[Orchestrator] CIRCUIT BREAKER TRIGGERED - Halting new bets")
        # Could publish halt command to all agents
    
    # ============================================================
    # New Sharp/Market Agent Handlers
    # ============================================================
    
    async def _on_sharp_divergence(self, event: Event) -> None:
        """Sharp divergence detected → trigger research and alert."""
        data = event.data
        print(f"[Orchestrator] Sharp divergence: {data.get('sport')} {data.get('market')} "
              f"divergence={data.get('divergence_pp'):.1%} direction={data.get('direction')}")
        
        # Trigger research
        await self.event_bus.publish("research.triggered", {
            "trigger": "sharp_divergence",
            "sport": data.get("sport"),
            "market": data.get("market"),
            "outcome": data.get("outcome"),
            "divergence_pp": data.get("divergence_pp"),
            "direction": data.get("direction"),
            "sharp_books": data.get("sharp_books"),
        })
        
        # Alert if significant
        if data.get("divergence_pp", 0) >= 0.20:
            await self.event_bus.publish("notification.send", {
                "channel": "telegram",
                "subject": f"🔍 Sharp Divergence Alert",
                "body": f"{data.get('sport')} {data.get('market')}: Sharp books diverge {data.get('divergence_pp'):.1%} from public",
                "priority": "high",
                "metadata": {"alert_type": "sharp_divergence", "data": data}
            })
    
    async def _on_sharp_steam(self, event: Event) -> None:
        """Sharp steam move → trigger research and alert."""
        data = event.data
        print(f"[Orchestrator] Sharp steam: {data.get('sport')} {data.get('market')} "
              f"move={data.get('move_size'):.2f} books={data.get('books')}")
        
        await self.event_bus.publish("research.triggered", {
            "trigger": "sharp_steam",
            "sport": data.get("sport"),
            "market": data.get("market"),
            "outcome": data.get("outcome"),
            "books": data.get("books"),
            "move_size": data.get("move_size"),
        })
        
        await self.event_bus.publish("notification.send", {
            "channel": "telegram",
            "subject": f"⚡ Sharp Steam Move",
            "body": f"{data.get('sport')} {data.get('market')}: {len(data.get('books', []))} sharp books moved {data.get('move_size'):.2f}",
            "priority": "high",
            "metadata": {"alert_type": "sharp_steam", "data": data}
        })
    
    async def _on_clv_record(self, event: Event) -> None:
        """CLV record created → log and check for leaks."""
        data = event.data
        clv_pp = data.get("clv_pp", 0)
        if clv_pp < -0.05:
            print(f"[Orchestrator] Negative CLV alert: {data.get('book')} {data.get('sport')} {data.get('market')} "
                  f"CLV={clv_pp:.1%}")
    
    async def _on_clv_summary(self, event: Event) -> None:
        """CLV summary updated → check for leaks."""
        data = event.data
        leaks = data.get("leaks", {})
        for key, summary in leaks.items():
            print(f"[Orchestrator] CLV LEAK: {key} avg_clv={summary.get('avg_clv_pp', 0):.1%} n={summary.get('n_picks', 0)}")
    
    async def _on_arbitrage_opportunity(self, event: Event) -> None:
        """Arbitrage opportunity detected → alert."""
        data = event.data
        print(f"[Orchestrator] ARBITRAGE: {data.get('sport')} {data.get('market')} "
              f"profit={data.get('profit_pct'):.2%} total_implied={data.get('total_implied'):.3f}")
        
        await self.event_bus.publish("notification.send", {
            "channel": "telegram",
            "subject": f"💰 Arbitrage Opportunity",
            "body": f"{data.get('sport')} {data.get('market')}: Risk-free {data.get('profit_pct'):.2%} profit",
            "priority": "high",
            "metadata": {"alert_type": "arbitrage", "data": data}
        })
    
    async def _on_arbitrage_middle(self, event: Event) -> None:
        """Middle opportunity detected → alert."""
        data = event.data
        print(f"[Orchestrator] MIDDLE: {data.get('sport')} {data.get('market')} "
              f"gap={data.get('gap'):.1f} points")
        
        await self.event_bus.publish("notification.send", {
            "channel": "telegram",
            "subject": f"🎯 Middle Opportunity",
            "body": f"{data.get('sport')} {data.get('market')}: {data.get('gap'):.1f}pt middle on {data.get('outcome')}",
            "priority": "high",
            "metadata": {"alert_type": "middle", "data": data}
        })
    
    async def _on_weather_impact(self, event: Event) -> None:
        """Weather impact updated → notify relevant agents."""
        data = event.data
        impact = data.get("impact", {})
        total_impact = impact.get("total_impact", 0)
        if abs(total_impact) >= 2.0:
            print(f"[Orchestrator] Significant weather impact: {data.get('event_id')} "
                  f"total={total_impact:+.1f} pts")
    
    async def _on_injury_replacement(self, event: Event) -> None:
        """Injury replacement projection → trigger prop research."""
        data = event.data
        print(f"[Orchestrator] Injury replacement: {data.get('starter')} → {data.get('replacement')} "
              f"({data.get('position')}) usage_bump={data.get('usage_bump_pct'):.0%}")
        
        await self.event_bus.publish("research.triggered", {
            "trigger": "injury_replacement",
            "sport": data.get("sport"),
            "team": data.get("team"),
            "starter": data.get("starter"),
            "replacement": data.get("replacement"),
            "position": data.get("position"),
            "usage_bump_pct": data.get("usage_bump_pct"),
            "projected_stats": data.get("projected_stats"),
        })
    
    # ============================================================
    # Lifecycle Management
    # ============================================================
    
    async def _start_all_agents(self) -> None:
        """Start all agents."""
        for name, agent in self.agents.items():
            try:
                await agent.start()
                print(f"Started agent: {name}")
            except Exception as e:
                print(f"Failed to start agent {name}: {e}")
    
    async def shutdown(self) -> None:
        """Graceful shutdown of all agents."""
        print("Shutting down orchestrator...")
        
        # Stop health monitor
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
        
        # Stop daily scheduler
        if hasattr(self, '_daily_scheduler_task') and self._daily_scheduler_task:
            self._daily_scheduler_task.cancel()
            try:
                await self._daily_scheduler_task
            except asyncio.CancelledError:
                pass
        
        # Stop all agents
        for name, agent in self.agents.items():
            try:
                await agent.stop(timeout=self.config.shutdown_timeout)
                print(f"Stopped agent: {name}")
            except Exception as e:
                print(f"Error stopping agent {name}: {e}")
        
        print("Orchestrator shutdown complete")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Alias for shutdown for CLI compatibility."""
        await self.shutdown()
    
    async def _health_monitor(self) -> None:
        """Monitor agent health."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.health_check_interval)
                
                for name, agent in self.agents.items():
                    status = agent.get_status()
                    if not agent.is_healthy:
                        print(f"WARNING: Agent {name} unhealthy: {status}")
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Health monitor error: {e}")
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        print(f"Received signal {signum}, initiating shutdown...")
        self._shutdown_event.set()
    
    def run(self) -> None:
        """Run the orchestrator (blocking)."""
        # Set up signal handlers
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda s=sig: self.signal_handler(s, None))
        
        try:
            loop.run_until_complete(self.start())
        except KeyboardInterrupt:
            print("Interrupted")
        finally:
            loop.run_until_complete(self.shutdown())


async def create_orchestrator(config: OrchestratorConfig = None) -> AgentOrchestrator:
    """Create and configure orchestrator."""
    return AgentOrchestrator(config or OrchestratorConfig())


async def main():
    """Main entry point for running all agents (DEPRECATED - use statscout.agents.cli)."""
    import warnings
    warnings.warn("Use 'python -m statscout.agents.cli --mode live' instead", DeprecationWarning)
    
    config = OrchestratorConfig(
        enabled_agents=[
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
            "alternative_data",
            "microstructure",
            "live_betting",
            "news_sentiment",
        ],
        agent_configs={}
    )
    
    orchestrator = AgentOrchestrator(config)
    await orchestrator.start()


if __name__ == "__main__":
    asyncio.run(main())