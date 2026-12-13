"""
Agents Package - Multi-agent system for StatScout.
"""
from .base import BaseAgent, AgentConfig, AgentState
from .event_bus import EventBus, Event, get_event_bus
from .registry import AgentRegistry, get_registry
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
from .orchestrator import AgentOrchestrator, OrchestratorConfig, create_orchestrator, main as run_orchestrator

__all__ = [
    "BaseAgent",
    "AgentConfig", 
    "AgentState",
    "EventBus",
    "Event",
    "get_event_bus",
    "AgentRegistry",
    "get_registry",
    "PortfolioManagerAgent",
    "create_portfolio_manager",
    "MarketMakerAgent",
    "create_market_maker",
    "LineWatcherAgent",
    "create_line_watcher",
    "BacktesterAgent",
    "create_backtester",
    "SGPBuilderAgent",
    "create_sgp_builder",
    "LiveBettingAgent",
    "create_live_betting",
    "PropCorrelationEngineAgent",
    "create_prop_correlation_engine",
    "RegimeDetectionAgent",
    "create_regime_detection",
    "SharpMoneyTrackerAgent",
    "create_sharp_money_tracker",
    "FeatureStoreAgent",
    "create_feature_store",
    "MLPipelineAgent",
    "create_ml_pipeline",
    "ExplainabilityAgent",
    "create_explainability_dashboard",
    "AgentOrchestrator",
    "OrchestratorConfig",
    "create_orchestrator",
    "run_orchestrator",
]