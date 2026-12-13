"""
Feature Store v2 - Versioned feature store with lineage and online/offline serving.

Features:
- Feature versioning and lineage tracking
- Online/offline serving (Redis + Parquet/Delta Lake)
- Feature discovery and documentation
- Point-in-time correctness
- Feature transformation pipelines
- Materialized feature views
"""
from .store import FeatureStore, FeatureStoreConfig
from .registry import FeatureRegistry, FeatureDefinition
from .serving import OnlineStore, OfflineStore, ServingMode, FeatureValueType, FeatureValue, FeatureVector
from .pipeline import FeaturePipeline, Transformation, PipelineStage, PipelineExecutor, TransformationType, TransformationFunction, MapFunction, FilterFunction, AggregateFunction, JoinFunction, WindowFunction
from .lineage import LineageTracker, LineageNode, LineageEdge, LineageEvent, LineageEventType, LineageGraphVisualizer, LineageEventType

__all__ = [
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

__version__ = "2.0.0"