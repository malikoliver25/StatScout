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
from .live_betting import LiveBettingAgent, create_live_betting_agent as create_live_betting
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
from .gate_council import GateCouncil, create_gate_council
from .layered_memory import LayeredMemoryAgent, create_layered_memory_agent
from .live_evaluation import LiveEvaluationAgent, create_live_evaluation_agent
from .config_manager import ConfigManager, create_config_manager
from .meta_learning import MetaLearningAgent, create_meta_learning_agent
from .causal_inference import CausalInferenceAgent, create_causal_inference_agent
from .counterfactual import CounterfactualAnalysisAgent, create_counterfactual_agent
from .typed_contracts import TypedContractsAgent, create_typed_contracts_agent
from .population_training import PopulationTrainingAgent, create_population_training_agent
from .adversarial import AdversarialAgent, create_adversarial_agent
from .online_calibration import OnlineCalibrationAgent, create_online_calibration_agent
from .online_pricing import OnlinePricingAgent, create_online_pricing_agent
from .conformal_prediction import ConformalPredictionAgent, create_conformal_prediction_agent
from .risk_parity_cvar import RiskParityCVaRAgent, create_risk_parity_cvar_agent
from .multimodal_fusion import MultiModalFusionAgent, create_multimodal_fusion_agent
from .rl_live_wagering import RLLiveWageringAgent, create_rl_live_wagering_agent
from .dynamic_wager_placement import DynamicWagerPlacementAgent, create_dynamic_wager_placement_agent
from .transfer_learning import TransferLearningAgent, create_transfer_learning_agent
from .social_intelligence import SocialIntelligenceAgent, create_social_intelligence_agent
from .profitability_optimization import ProfitabilityOptimizationAgent, create_profitability_optimization_agent
from .graph_neural_network import GraphNeuralNetworkAgent, create_graph_neural_network_agent
from .convolutional_attention import ConvolutionalAttentionAgent, create_convolutional_attention_agent
from .match_comparison_transformer import MatchComparisonTransformerAgent, create_match_comparison_transformer_agent
from .feature_store import FeatureStoreAgent, create_feature_store
from .feature_computation import FeatureComputationAgent, create_feature_computation_agent
from .signal_attribution import SignalAttributionAgent, create_signal_attribution_agent
from .void_rules import VoidRulesAgent, create_void_rules_agent, LateSwapAgent, create_late_swap_agent
from .schedule_agent import ScheduleAgent, create_schedule_agent
from .injury_impact import InjuryImpactAgent, create_injury_impact_agent
from .clv_attribution import CLVAttributionAgent, create_clv_attribution_agent
from .alternative_data import AlternativeDataAgent, create_alternative_data_agent
from .microstructure import MarketMicrostructureAgent, create_microstructure_agent
from .ensemble_stacking import EnsembleStackingAgent, create_ensemble_stacking_agent
from .active_learning import ActiveLearningAgent, create_active_learning_agent
from .bayesian_uncertainty import BayesianUncertaintyAgent, create_bayesian_uncertainty_agent
from .player_prop_transformer import PlayerPropTransformerAgent, create_player_prop_transformer_agent
from .quantum_portfolio import QuantumPortfolioAgent, create_quantum_portfolio_agent
from .feature_store import FeatureStoreAgent, create_feature_store
from .ml_pipeline import MLPipelineAgent, create_ml_pipeline
from .explainability import ExplainabilityAgent, create_explainability_dashboard

# Ensure integration signals are registered
import statscout.signals.integration_signals
from .orchestrator import AgentOrchestrator, OrchestratorConfig, create_orchestrator, main as run_orchestrator
from .broker_adapter import (
    BrokerAdapter, PinnacleAdapter, BetfairAdapter, ProphetXAdapter,
    create_broker_adapter, get_broker_adapter
)
from .order_manager import (
    OrderManagerAgent, OrderRequest, OrderState, SmartRouter,
    OrderType, TimeInForce, OrderPriority,
    create_order_manager
)
from .pnl_dashboard import (
    PnLDashboardAgent, PortfolioSnapshot, Greeks, ScenarioResult,
    create_pnl_dashboard
)
from .audit_log import (
    AuditLogAgent, AuditEvent, AuditEventType,
    create_audit_log
)
from .broker_agent import BrokerAgent, create_broker_agent
# Tier 2: Model Quality & Robustness
from .data_quality import DataQualityAgent, QualityRule, QualityIssue, DataQualityMetrics, create_data_quality_agent
from .model_drift import ModelDriftAgent, DriftAlert, DriftType, DriftSeverity, create_model_drift_agent
from .ab_testing import ABTestingAgent, Experiment, ExperimentConfig, ExperimentVariant, create_ab_testing_agent
from .performance_attribution import PerformanceAttributionAgent, BetAttribution, AttributionResult, create_performance_attribution_agent
# Tier 3: Advanced Alpha Sources
from .news_sentiment import NewsSentimentAgent, NewsItem, NewsCategory, SignalDirection, create_news_sentiment_agent
from .weather_models import WeatherModelsAgent, StadiumWeatherConfig, WeatherImpact, create_weather_models_agent
from .referee_umpire import RefereeUmpireAgent, OfficialProfile, OfficiatingImpact, create_referee_umpire_agent
from .market_microstructure import MarketMicrostructureAgent, LiquidityMetrics, MarketMicrostructureAlert, create_market_microstructure_agent
from .player_tracking import PlayerTrackingAgent, PlayerTrackingProfile, TrackingAlert, create_player_tracking_agent
# Tier 4: Infrastructure Hardening
from .circuit_breaker import CircuitBreakerAgent, CircuitBreakerConfig, CircuitBreaker, CircuitBreakerEvent, CircuitState, CircuitBreakerType, CircuitBreakerOpenError, RateLimitExceededError, create_circuit_breaker_agent
from .failover_ha import FailoverHAAgent, ServiceEndpoint, ServiceInstance, FailoverEvent, FailoverMode, ServiceType, FailoverTrigger, create_failover_ha_agent
from .disaster_recovery import DisasterRecoveryAgent, BackupConfig, BackupRecord, BackupStatus, RecoveryPlan, RecoveryExecution, RecoveryType, ReplicationConfig, ReplicationStatusRecord, ReplicationStatus, create_disaster_recovery_agent
from .multi_portfolio import MultiPortfolioAgent, StrategyConfig, PortfolioSnapshot, StrategyAllocation, MultiPortfolioConfig, CrossPortfolioRisk, StrategyType, AllocationMethod, create_multi_portfolio_agent
# Tier 0: Foundation - Streaming
from statscout.streaming import (
    Stream, StreamConfig, StreamType, Message, MessageHeaders, MessagePriority,
    Producer, ProducerConfig, Consumer, ConsumerConfig, ConsumerGroupManager, ConsumerGroup,
    MessageProcessor, SchemaRegistry, InMemorySchemaRegistry, Schema, SchemaVersion,
    DeadLetterQueue, DLQConfig, DLQManager, ReplayManager, ReplayConfig, ReplayMode,
    StreamingSystem, StreamingSystemConfig, create_streaming_system,
    JsonSerializer, AvroSerializer, ProtobufSerializer,
)
# Feature Store v2
from statscout.feature_store import (
    FeatureStore,
    FeatureStoreConfig,
    FeatureRegistry,
    FeatureDefinition,
    OnlineStore,
    OfflineStore,
    FeaturePipeline,
    Transformation,
    PipelineStage,
    PipelineExecutor,
    TransformationType,
    TransformationFunction,
    MapFunction,
    FilterFunction,
    AggregateFunction,
    JoinFunction,
    WindowFunction,
    LineageTracker,
    LineageNode,
    LineageEdge,
    LineageEvent,
    LineageEventType,
    LineageGraphVisualizer,
    ServingMode,
    FeatureValueType,
    FeatureValue,
    FeatureVector,
    FeatureStoreConfig,
    FeatureStore,
    FeatureRegistry,
    FeatureDefinition,
    OnlineStore,
    OfflineStore,
    FeaturePipeline,
    Transformation,
    LineageTracker,
)
# Model Registry & Serving
from statscout.model_registry import (
    ModelRegistry,
    ModelMetadata,
    ModelVersion,
    ModelServer,
    ModelEndpoint,
    ServingConfig,
    DeploymentManager,
    DeploymentStrategy,
    DeploymentConfig,
    ABTestManager,
    ModelMonitor,
    DriftDetector,
    PerformanceTracker,
    ModelStorage,
    ArtifactStore,
)
# Tier 0: Foundation - Observability
from statscout.observability import (
    MetricCollector, Metric, Counter, Gauge, Histogram, Summary,
    MetricExporter, PrometheusExporter, PrometheusPullExporter,
    MetricType, MetricLabel, MetricSample,
    get_metric_collector, create_counter, create_gauge,
    create_histogram, create_summary, increment_counter,
    set_gauge, observe_histogram, observe_summary,
    Tracer, Span, TraceExporter, ConsoleExporter,
    get_tracer, init_tracing, trace,
    SLO, SLI,
    StructuredLogger, LogContext, get_logger, setup_logging,
    AlertRule, AlertManager,
)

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
    "KellySizingAgent",
    "create_kelly_sizing_agent",
    "PortfolioConstructionAgent",
    "create_portfolio_construction_agent",
    "ExecutionAgent",
    "create_execution_agent",
    "LiveRiskAgent",
    "create_live_risk_agent",
    "GateCouncil",
    "create_gate_council",
    "LayeredMemoryAgent",
    "create_layered_memory_agent",
    "LiveEvaluationAgent",
    "create_live_evaluation_agent",
    "ConfigManager",
    "create_config_manager",
    "MetaLearningAgent",
    "create_meta_learning_agent",
    "CausalInferenceAgent",
    "create_causal_inference_agent",
    "CounterfactualAnalysisAgent",
    "create_counterfactual_agent",
    "TypedContractsAgent",
    "create_typed_contracts_agent",
    "PopulationTrainingAgent",
    "create_population_training_agent",
    "AdversarialAgent",
    "create_adversarial_agent",
    "OnlineCalibrationAgent",
    "create_online_calibration_agent",
    "OnlinePricingAgent",
    "create_online_pricing_agent",
    "ConformalPredictionAgent",
    "create_conformal_prediction_agent",
    "RiskParityCVaRAgent",
    "create_risk_parity_cvar_agent",
    "MultiModalFusionAgent",
    "create_multimodal_fusion_agent",
    "RLLiveWageringAgent",
    "create_rl_live_wagering_agent",
    "DynamicWagerPlacementAgent",
    "create_dynamic_wager_placement_agent",
    "TransferLearningAgent",
    "create_transfer_learning_agent",
    "SocialIntelligenceAgent",
    "create_social_intelligence_agent",
    "ProfitabilityOptimizationAgent",
    "create_profitability_optimization_agent",
    "GraphNeuralNetworkAgent",
    "create_graph_neural_network_agent",
    "ConvolutionalAttentionAgent",
    "create_convolutional_attention_agent",
    "MatchComparisonTransformerAgent",
    "create_match_comparison_transformer_agent",
    "EnsembleStackingAgent",
    "create_ensemble_stacking_agent",
    "ActiveLearningAgent",
    "create_active_learning_agent",
    "BayesianUncertaintyAgent",
    "create_bayesian_uncertainty_agent",
    "PlayerPropTransformerAgent",
    "create_player_prop_transformer_agent",
    "QuantumPortfolioAgent",
    "create_quantum_portfolio_agent",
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
    # Tier 1: Execution
    "BrokerAdapter",
    "PinnacleAdapter",
    "BetfairAdapter",
    "ProphetXAdapter",
    "create_broker_adapter",
    "get_broker_adapter",
    "OrderManagerAgent",
    "OrderRequest",
    "OrderState",
    "SmartRouter",
    "OrderType",
    "TimeInForce",
    "OrderPriority",
    "create_order_manager",
    "PnLDashboardAgent",
    "PortfolioSnapshot",
    "Greeks",
    "ScenarioResult",
    "create_pnl_dashboard",
    "AuditLogAgent",
    "AuditEvent",
    "AuditEventType",
    "create_audit_log",
    "BrokerAgent",
    "create_broker_agent",
    # Tier 2: Model Quality & Robustness
    "DataQualityAgent",
    "QualityRule",
    "QualityIssue",
    "DataQualityMetrics",
    "create_data_quality_agent",
    "ModelDriftAgent",
    "DriftAlert",
    "DriftType",
    "DriftSeverity",
    "create_model_drift_agent",
    "ABTestingAgent",
    "Experiment",
    "ExperimentConfig",
    "ExperimentVariant",
    "create_ab_testing_agent",
    "PerformanceAttributionAgent",
    "BetAttribution",
    "AttributionResult",
    "create_performance_attribution_agent",
    # Tier 3: Advanced Alpha Sources
    "NewsSentimentAgent",
    "NewsItem",
    "SentimentAlert",
    "SourceCredibility",
    "create_news_sentiment_agent",
    "WeatherModelsAgent",
    "StadiumWeatherConfig",
    "WeatherImpact",
    "create_weather_models_agent",
    "RefereeUmpireAgent",
    "OfficialProfile",
    "OfficiatingImpact",
    "create_referee_umpire_agent",
    "MarketMicrostructureAgent",
    "LiquidityMetrics",
    "MarketMicrostructureAlert",
    "create_market_microstructure_agent",
    "PlayerTrackingAgent",
    "PlayerTrackingProfile",
    "TrackingAlert",
    "create_player_tracking_agent",
    # Tier 4: Infrastructure Hardening
    "CircuitBreakerAgent",
    "CircuitBreakerConfig",
    "CircuitBreaker",
    "CircuitBreakerEvent",
    "CircuitState",
    "CircuitBreakerType",
    "CircuitBreakerOpenError",
    "RateLimitExceededError",
    "create_circuit_breaker_agent",
    # Tier 4: Infrastructure Hardening (cont.)
    "FailoverHAAgent",
    "ServiceEndpoint",
    "ServiceInstance",
    "FailoverEvent",
    "FailoverMode",
    "ServiceType",
    "FailoverTrigger",
    "create_failover_ha_agent",
    # Tier 4: Infrastructure Hardening (cont.)
    "DisasterRecoveryAgent",
    "BackupConfig",
    "BackupRecord",
    "BackupStatus",
    "RecoveryPlan",
    "RecoveryExecution",
    "RecoveryType",
    "ReplicationConfig",
    "ReplicationStatusRecord",
    "ReplicationStatus",
    "create_disaster_recovery_agent",
    # Tier 4: Infrastructure Hardening (cont.)
    "MultiPortfolioAgent",
    "StrategyConfig",
    "PortfolioSnapshot",
    "StrategyAllocation",
    "MultiPortfolioConfig",
    "CrossPortfolioRisk",
    "StrategyType",
    "AllocationMethod",
    "create_multi_portfolio_agent",
    # Tier 0: Foundation - Streaming
    "Stream",
    "StreamConfig",
    "StreamType",
    "Message",
    "MessageHeaders",
    "MessagePriority",
    "Producer",
    "ProducerConfig",
    "Consumer",
    "ConsumerConfig",
    "ConsumerGroupManager",
    "ConsumerGroup",
    "MessageProcessor",
    "SchemaRegistry",
    "InMemorySchemaRegistry",
    "Schema",
    "SchemaVersion",
    "DeadLetterQueue",
    "DLQConfig",
    "DLQManager",
    "ReplayManager",
    "ReplayConfig",
    "ReplayMode",
    "StreamingSystem",
    "StreamingSystemConfig",
    "create_streaming_system",
    "JsonSerializer",
    "AvroSerializer",
    "ProtobufSerializer",
    # Feature Store v2
    "FeatureStore",
    "FeatureStoreConfig",
    "FeatureRegistry",
    "FeatureDefinition",
    "OnlineStore",
    "OfflineStore",
    "FeaturePipeline",
    "Transformation",
    "PipelineStage",
    "PipelineExecutor",
    "TransformationType",
    "TransformationFunction",
    "MapFunction",
    "FilterFunction",
    "AggregateFunction",
    "JoinFunction",
    "WindowFunction",
    "LineageTracker",
    "LineageNode",
    "LineageEdge",
    "LineageEvent",
    "LineageEventType",
    "LineageGraphVisualizer",
    "ServingMode",
    "FeatureValueType",
    "FeatureValue",
    "FeatureVector",
    "FeatureStoreConfig",
    "FeatureStore",
    "FeatureRegistry",
    "FeatureDefinition",
    "OnlineStore",
    "OfflineStore",
    "FeaturePipeline",
    "Transformation",
    "LineageTracker",
]