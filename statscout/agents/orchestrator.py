"""
Agent Orchestrator - Wires all agents via EventBus and manages lifecycle.
"""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from typing import Set
import asyncio
import signal
import sys

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, get_event_bus, set_event_bus
from .registry import AgentRegistry, get_registry, set_registry
from .portfolio_manager import PortfolioManagerAgent, create_portfolio_manager
from .market_maker import MarketMakerAgent, create_market_maker
from .line_watcher import LineWatcherAgent, create_line_watcher
from .backtester import BacktesterAgent, create_backtester
from .sgp_builder import SGPBuilderAgent, create_sgp_builder
from .live_betting import LiveBettingAgent, create_live_betting
from .prop_correlation import PropCorrelationEngineAgent, create_prop_correlation_engine
from .regime_detection import RegimeDetectionAgent, create_regime_detection
from .sharp_money import SharpMoneyTrackerAgent, create_sharp_money_tracker
from .feature_store import FeatureStoreAgent, create_feature_store
from .ml_pipeline import MLPipelineAgent, create_ml_pipeline
from .explainability import ExplainabilityAgent, create_explainability_dashboard
from ..notify import send_agent_alert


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
        "feature_store",
        "ml_pipeline",
        "explainability",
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
    
    def __init__(self, config: OrchestratorConfig = None):
        self.config = config or OrchestratorConfig()
        self.event_bus = EventBus()
        self.registry = AgentRegistry(self.event_bus)
        self.agents: Dict[str, Any] = {}
        self._shutdown_event = asyncio.Event()
        self._health_check_task: Optional[asyncio.Task] = None
    
    async def start(self) -> None:
        """Start the orchestrator and all agents."""
        print("Starting StatScout Agent Orchestrator...")
        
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
        
        # Start health monitoring
        self._health_check_task = asyncio.create_task(self._health_monitor())
        
        print(f"Orchestrator started with {len(self.agents)} agents")
        
        # Wait for shutdown signal
        await self._shutdown_event.wait()
        
        # Shutdown
        await self.shutdown()
    
    async def _create_agents(self) -> None:
        """Create all configured agents."""
        agent_factories = {
            "portfolio_manager": self._create_portfolio_manager,
            "market_maker": self._create_market_maker,
            "line_watcher": self._create_line_watcher,
            "backtester": self._create_backtester,
            "sgp_builder": self._create_sgp_builder,
            "live_betting": self._create_live_betting,
            "prop_correlation": self._create_prop_correlation,
            "regime_detection": self._create_regime_detection,
            "sharp_money": self._create_sharp_money,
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
            # Tier 3: Advanced Alpha Sources
            "news_sentiment": self._create_news_sentiment,
            "weather_models": self._create_weather_models,
            "referee_umpire": self._create_referee_umpire,
            "market_microstructure": self._create_market_microstructure,
            "player_tracking": self._create_player_tracking,
            # Tier 4: Infrastructure Hardening
            "circuit_breaker": self._create_circuit_breaker,
            "failover_ha": self._create_failover_ha,
            "disaster_recovery": self._create_disaster_recovery,
            "multi_portfolio": self._create_multi_portfolio,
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
    
    async def _create_live_betting(self):
        from .live_betting import create_live_betting
        config = AgentConfig(
            name="LiveBetting",
            interval_seconds=60,
            config=self.config.agent_configs.get("live_betting", {})
        )
        return await create_live_betting(config, self.event_bus)
    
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
        config = AgentConfig(
            name="DataQuality",
            interval_seconds=60,
            config=self.config.agent_configs.get("data_quality", {})
        )
        return await create_data_quality_agent(config, self.event_bus)
    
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
        config = AgentConfig(
            name="ABTesting",
            interval_seconds=300,
            config=self.config.agent_configs.get("ab_testing", {})
        )
        return await create_ab_testing_agent(config, self.event_bus)
    
    async def _create_performance_attribution(self):
        from .performance_attribution import create_performance_attribution_agent
        config = AgentConfig(
            name="PerformanceAttribution",
            interval_seconds=3600,
            config=self.config.agent_configs.get("performance_attribution", {})
        )
        return await create_performance_attribution_agent(config, self.event_bus)
    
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
        config = AgentConfig(
            name="BrokerAgent",
            interval_seconds=10,
            config=self.config.agent_configs.get("broker_agent", {})
        )
        return await create_broker_agent(config, self.event_bus)
    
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
        
        # Backtester → All (gate optimization results)
        self.event_bus.subscribe("backtest.completed", self._on_backtest_completed)
        self.event_bus.subscribe("gates.optimization_completed", self._on_optimization_completed)
        
        # FeatureStore for all agents
        self.event_bus.subscribe("feature.get", self._on_feature_get)
        self.event_bus.subscribe("feature.set", self._on_feature_set)
        
        # Explainability
        self.event_bus.subscribe("explain.pick", self._on_explain_pick)
        self.event_bus.subscribe("explain.batch", self._on_explain_pick)
    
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
        """Scout generated picks → send to Portfolio Manager for sizing."""
        # PortfolioManager subscribes to this
        pass
    
    async def _on_bet_sized(self, event: Event) -> None:
        """Bet sized → ready for execution."""
        # Would go to execution engine
        pass
    
    async def _on_bet_rejected(self, event: Event) -> None:
        """Bet rejected → log and notify."""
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
    
    async def _on_live_bet_opportunity(self, event: Event) -> None:
        """Live bet opportunity → PortfolioManager for sizing."""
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
        
        # Stop all agents
        for name, agent in self.agents.items():
            try:
                await agent.stop(timeout=self.config.shutdown_timeout)
                print(f"Stopped agent: {name}")
            except Exception as e:
                print(f"Error stopping agent {name}: {e}")
        
        print("Orchestrator shutdown complete")
    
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
    """Main entry point for running all agents."""
    config = OrchestratorConfig(
        enabled_agents=[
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
        ],
        agent_configs={
            "portfolio_manager": {"risk_limits": {"max_drawdown_pct": 0.25}},
            "line_watcher": {"line_watcher": {"poll_interval_seconds": 60}},
            "backtester": {"backtester": {"default_n_trials": 50}},
        }
    )
    
    orchestrator = AgentOrchestrator(config)
    await orchestrator.start()


if __name__ == "__main__":
    asyncio.run(main())