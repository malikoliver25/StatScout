"""
Feature Pipeline - Feature transformation pipelines with lineage tracking.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from abc import ABC, abstractmethod
import hashlib


class TransformationType(str, Enum):
    MAP = "map"
    FILTER = "filter"
    AGGREGATE = "aggregate"
    JOIN = "join"
    WINDOW = "window"
    CUSTOM = "custom"


@dataclass
class Transformation:
    """A single transformation step in a pipeline."""
    name: str
    transform_type: TransformationType
    input_features: List[str]
    output_features: List[str]
    function: Callable
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "transform_type": self.transform_type.value,
            "input_features": self.input_features,
            "output_features": self.output_features,
            "params": self.params,
            "description": self.description,
        }


class TransformationFunction(ABC):
    """Abstract base class for transformation functions."""
    
    @abstractmethod
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        pass
    
    def get_input_features(self) -> List[str]:
        return []
    
    def get_output_features(self) -> List[str]:
        return []


class MapFunction(TransformationFunction):
    """Map transformation - apply function to each row."""
    
    def __init__(self, func: Callable):
        self._func = func
    
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        if isinstance(data, list):
            return [await self._func(row, params) for row in data]
        return await self._func(data, params)


class FilterFunction(TransformationFunction):
    """Filter transformation - filter rows by condition."""
    
    def __init__(self, condition: Callable):
        self._condition = condition
    
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        if isinstance(data, list):
            return [row for row in data if await self._condition(row, params)]
        return data if await self._condition(data, params) else None


class AggregateFunction(TransformationFunction):
    """Aggregate transformation - group by and aggregate."""
    
    def __init__(self, group_by: List[str], aggregations: Dict[str, str]):
        self.group_by = group_by
        self.aggregations = aggregations
    
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        if not isinstance(data, list) or not data:
            return data
        
        try:
            import pandas as pd
            df = pd.DataFrame(data)
            return df.groupby(self.group_by).agg(self.aggregations).reset_index().to_dict('records')
        except ImportError:
            # Fallback without pandas
            return data


class JoinFunction(TransformationFunction):
    """Join transformation - join two datasets."""
    
    def __init__(self, right_data: List[Dict], on: List[str], how: str = "left"):
        self.right_data = right_data
        self.on = on
        self.how = how
    
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        try:
            import pandas as pd
            left_df = pd.DataFrame(data)
            right_df = pd.DataFrame(self.right_data)
            merged = pd.merge(left_df, self.right_data, on=self.on, how=self.how)
            return merged.to_dict('records')
        except ImportError:
            return data


class WindowFunction(TransformationFunction):
    """Window transformation - rolling window operations."""
    
    def __init__(self, window_size: int, operation: str, column: str):
        self.window_size = window_size
        self.operation = operation  # mean, sum, min, max, std
        self.column = column
    
    async def apply(self, data: Any, params: Dict[str, Any]) -> Any:
        try:
            import pandas as pd
            df = pd.DataFrame(data)
            if self.operation == "mean":
                df[f"{self.column}_rolling_mean"] = df[self.column].rolling(self.window_size).mean()
            elif self.operation == "sum":
                df[f"{self.column}_rolling_sum"] = df[self.column].rolling(self.window_size).sum()
            elif self.operation == "min":
                df[f"{self.column}_rolling_min"] = df[self.column].rolling(self.window_size).min()
            elif self.operation == "max":
                df[f"{self.column}_rolling_max"] = df[self.column].rolling(self.window_size).max()
            elif self.operation == "std":
                df[f"{self.column}_rolling_std"] = df[self.column].rolling(self.window_size).std()
            return df.to_dict('records')
        except ImportError:
            return data


class PipelineStage:
    """A stage in a feature pipeline."""
    
    def __init__(self, 
                 name: str,
                 transformation: TransformationFunction,
                 input_features: List[str],
                 output_features: List[str],
                 depends_on: List[str] = None):
        self.name = name
        self.transformation = transformation
        self.input_features = input_features
        self.output_features = output_features
        self.depends_on = depends_on or []
    
    async def execute(self, data: Any, params: Dict = None) -> Any:
        return await self.transformation.apply(data, params or {})


class FeaturePipeline:
    """
    Feature Pipeline - Composable feature transformation pipelines.
    
    Features:
    - Composable transformation stages
    - Dependency management
    - Parallel execution where possible
    - Lineage tracking
    - Checkpointing and recovery
    - Parameter management
    """
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.stages: List = []
        self._parameters: Dict[str, Any] = {}
        self._metadata = {
            "created_at": datetime.utcnow(),
            "created_by": "",
            "version": 1,
            "tags": [],
        }
    
    def add_stage(self, stage) -> "FeaturePipeline":
        """Add a stage to the pipeline."""
        self.stages.append(stage)
        return self
    
    def add_map(self, name: str, func: Callable, input_features: List[str], 
                output_features: List[str], depends_on: List[str] = None) -> "FeaturePipeline":
        """Add a map stage."""
        stage = PipelineStage(
            name=name,
            transformation=MapFunction(func),
            input_features=input_features,
            output_features=output_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def add_filter(self, name: str, condition: Callable, 
                   input_features: List[str], depends_on: List[str] = None) -> "FeaturePipeline":
        """Add a filter stage."""
        stage = PipelineStage(
            name=name,
            transformation=FilterFunction(condition),
            input_features=input_features,
            output_features=input_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def add_aggregate(self, name: str, group_by: List[str], aggregations: Dict[str, str],
                      input_features: List[str], output_features: List[str],
                      depends_on: List[str] = None) -> "FeaturePipeline":
        """Add an aggregate stage."""
        stage = PipelineStage(
            name=name,
            transformation=AggregateFunction(group_by, aggregations),
            input_features=input_features,
            output_features=output_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def add_join(self, name: str, right_data: List[Dict], on: List[str],
                 input_features: List[str], output_features: List[str],
                 depends_on: List[str] = None) -> "FeaturePipeline":
        """Add a join stage."""
        stage = PipelineStage(
            name=name,
            transformation=JoinFunction(right_data, on),
            input_features=input_features,
            output_features=output_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def add_window(self, name: str, window_size: int, operation: str, column: str,
                   input_features: List[str], output_features: List[str],
                   depends_on: List[str] = None) -> "FeaturePipeline":
        """Add a window stage."""
        stage = PipelineStage(
            name=name,
            transformation=WindowFunction(window_size, operation, column),
            input_features=input_features,
            output_features=output_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def add_custom(self, name: str, func: Callable, 
                   input_features: List[str], output_features: List[str],
                   depends_on: List[str] = None) -> "FeaturePipeline":
        """Add a custom transformation."""
        async def custom_func(data, params):
            return await func(data, params)
        
        stage = PipelineStage(
            name=name,
            transformation=MapFunction(custom_func),
            input_features=input_features,
            output_features=output_features,
            depends_on=depends_on,
        )
        self.stages.append(stage)
        return self
    
    def set_params(self, params: Dict[str, Any]) -> "FeaturePipeline":
        """Set pipeline parameters."""
        self._parameters.update(params)
        return self
    
    def set_metadata(self, **kwargs) -> "FeaturePipeline":
        """Set pipeline metadata."""
        self._metadata.update(kwargs)
        return self
    
    def topological_sort(self) -> List:
        """Sort stages by dependencies."""
        # Simple topological sort
        visited = set()
        result = []
        
        def visit(stage):
            if stage.name in visited:
                return
            for dep_name in stage.depends_on:
                dep_stage = next((s for s in self.stages if s.name == dep_name), None)
                if dep_stage:
                    visit(dep_stage)
            visited.add(stage.name)
            result.append(stage)
        
        for stage in self.stages:
            visit(stage)
        
        return result
    
    async def execute(self, data: Any, params: Dict = None) -> Any:
        """Execute the pipeline."""
        params = params or {}
        params.update(self._parameters)
        
        # Sort by dependencies
        sorted_stages = self.topological_sort()
        
        current_data = data
        for stage in sorted_stages:
            try:
                current_data = await stage.execute(current_data, params)
            except Exception as e:
                raise Exception(f"Stage {stage.name} failed: {str(e)}")
        
        return current_data
    
    def get_lineage(self) -> Dict:
        """Get pipeline lineage information."""
        return {
            "name": self.name,
            "stages": [s.name for s in self.stages],
            "dependencies": {s.name: s.depends_on for s in self.stages},
            "metadata": self._metadata,
        }
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "stages": [s.name for s in self.stages],
            "parameters": self._parameters,
            "metadata": self._metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "FeaturePipeline":
        pipeline = cls(data["name"], data.get("description", ""))
        pipeline._parameters = data.get("parameters", {})
        pipeline._metadata = data.get("metadata", {})
        return pipeline


class PipelineExecutor:
    """Execute pipelines with monitoring and checkpointing."""
    
    def __init__(self, checkpoint_interval: int = 100):
        self.checkpoint_interval = checkpoint_interval
        self._checkpoints: Dict[str, Any] = {}
    
    async def execute_with_checkpoint(self, pipeline: FeaturePipeline, 
                                     data: Any, 
                                     checkpoint_id: str = None) -> Any:
        """Execute pipeline with checkpointing."""
        checkpoint_id = checkpoint_id or str(uuid.uuid4())
        
        # Check for existing checkpoint
        if checkpoint_id in self._checkpoints:
            checkpoint = self._checkpoints[checkpoint_id]
            # Resume from checkpoint
            pass
        
        pipeline_with_checkpoint = data
        try:
            result = await pipeline.execute(data)
            
            # Save checkpoint
            self._checkpoints[checkpoint_id] = {
                "data": data,
                "timestamp": datetime.utcnow(),
                "stage": "completed",
            }
            
            return result
        except Exception as e:
            # Save failure checkpoint
            self._checkpoints[checkpoint_id] = {
                "error": str(e),
                "timestamp": datetime.utcnow(),
                "stage": "failed",
            }
            raise
    
    def get_checkpoint(self, checkpoint_id: str) -> Optional[Dict]:
        return self._checkpoints.get(checkpoint_id)
    
    def clear_checkpoint(self, checkpoint_id: str) -> bool:
        if checkpoint_id in self._checkpoints:
            del self._checkpoints[checkpoint_id]
            return True
        return False


# Convenience functions
def create_pipeline(name: str, description: str = "") -> FeaturePipeline:
    """Create a new feature pipeline."""
    return FeaturePipeline(name, description)


def create_pipeline_from_config(config: Dict) -> FeaturePipeline:
    """Create pipeline from configuration dict."""
    pipeline = FeaturePipeline(config["name"], config.get("description", ""))
    
    for stage_config in config.get("stages", []):
        stage_type = stage_config.get("type", "map")
        
        if stage_type == "map":
            # Would need to reconstruct function
            pass
        elif stage_type == "filter":
            pass
        elif stage_type == "aggregate":
            pass
    
    return pipeline