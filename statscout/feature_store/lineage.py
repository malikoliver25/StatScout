"""
Lineage Tracker - Feature lineage tracking and data provenance.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
from collections import defaultdict
from enum import Enum
import json


class LineageEventType(str, Enum):
    FEATURE_CREATED = "feature_created"
    FEATURE_UPDATED = "feature_updated"
    FEATURE_DEPRECATED = "feature_deprecated"
    FEATURE_MATERIALIZED = "feature_materialized"
    FEATURE_CONSUMED = "feature_consumed"
    PIPELINE_EXECUTED = "pipeline_executed"
    DATA_SOURCE_ADDED = "data_source_added"
    TRANSFORMATION_APPLIED = "transformation_applied"


@dataclass
class LineageNode:
    """A node in the lineage graph."""
    id: str
    node_type: str  # feature, pipeline, data_source, model
    name: str
    metadata: Dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LineageEdge:
    """An edge in the lineage graph."""
    source_id: str
    target_id: str
    relationship: str  # depends_on, produces, consumes, derives_from
    metadata: Dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LineageEvent:
    """A lineage event for audit trail."""
    id: str
    event_type: LineageEventType
    entity_id: str
    entity_type: str
    details: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    user: str = ""
    correlation_id: str = ""


class LineageTracker:
    """
    Lineage Tracker - Tracks feature lineage and data provenance.
    
    Features:
    - Graph-based lineage tracking
    - Event sourcing for audit trail
    - Impact analysis (what breaks if X changes)
    - Root cause analysis (where did X come from)
    - Compliance reporting
    """
    
    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._nodes: Dict[str, LineageNode] = {}
        self._edges: Dict[str, List[LineageEdge]] = defaultdict(list)
        self._reverse_edges: Dict[str, List[LineageEdge]] = defaultdict(list)
        self._events: List[LineageEvent] = []
        self._max_events = 100000
    
    def add_node(self, node: LineageNode) -> LineageNode:
        """Add or update a node."""
        self._nodes[node.id] = node
        return node
    
    def add_edge(self, edge: LineageEdge) -> LineageEdge:
        """Add an edge between nodes."""
        self._edges[edge.source_id].append(edge)
        self._reverse_edges[edge.target_id].append(edge)
        return edge
    
    def remove_edge(self, source_id: str, target_id: str, relationship: str) -> bool:
        """Remove an edge."""
        edges = self._edges.get(edge.source_id, [])
        self._edges[edge.source_id] = [e for e in edges 
                                      if not (e.target_id == edge.target_id and e.relationship == edge.relationship)]
        
        rev_edges = self._reverse_edges.get(edge.target_id, [])
        self._reverse_edges[edge.target_id] = [e for e in rev_edges 
                                              if not (e.source_id == edge.source_id and e.relationship == edge.relationship)]
        return True
    
    def get_node(self, node_id: str) -> Optional[LineageNode]:
        """Get node by ID."""
        return self._nodes.get(node_id)
    
    def get_upstream(self, node_id: str, max_depth: int = 10) -> List[LineageNode]:
        """Get all upstream dependencies."""
        visited = set()
        result = []
        
        def traverse(node_id: str, depth: int):
            if depth > max_depth or node_id in visited:
                return
            visited.add(node_id)
            
            for edge in self._reverse_edges.get(node_id, []):
                source = self._nodes.get(edge.source_id)
                if source:
                    result.append(source)
                    traverse(edge.source_id, depth + 1)
        
        traverse(node_id, 0)
        return result
    
    def get_downstream(self, node_id: str, max_depth: int = 10) -> List[LineageNode]:
        """Get all downstream dependents."""
        visited = set()
        result = []
        
        def traverse(node_id: str, depth: int):
            if depth > max_depth or node_id in visited:
                return
            visited.add(node_id)
            
            for edge in self._edges.get(node_id, []):
                target = self._nodes.get(edge.target_id)
                if target:
                    result.append(target)
                    traverse(edge.target_id, depth + 1)
        
        traverse(node_id, 0)
        return result
    
    def get_impact_analysis(self, node_id: str) -> Dict:
        """Analyze impact of changing a node."""
        downstream = self.get_downstream(node_id)
        upstream = self.get_upstream(node_id)
        
        # Categorize by type
        by_type = defaultdict(list)
        for node in downstream:
            by_type[node.node_type].append(node.id)
        
        return {
            "node_id": node_id,
            "downstream_count": len(downstream),
            "upstream_count": len(upstream),
            "downstream_by_type": dict(by_type),
            "affected_features": [n.id for n in downstream if n.node_type == "feature"],
            "affected_pipelines": [n.id for n in downstream if n.node_type == "pipeline"],
            "affected_models": [n.id for n in downstream if n.node_type == "model"],
            "critical_path": self._find_critical_path(node_id),
        }
    
    def _find_critical_path(self, node_id: str) -> List[str]:
        """Find critical path from sources to this node."""
        # Simplified - would use proper graph algorithms
        upstream = self.get_upstream(node_id)
        return [n.id for n in upstream]
    
    def get_root_cause_analysis(self, node_id: str) -> Dict:
        """Analyze root cause of an issue."""
        upstream = self.get_upstream(node_id)
        
        # Find leaf nodes (sources with no upstream)
        sources = [n for n in upstream if not self._reverse_edges.get(n.id)]
        transformations = [n for n in upstream if n.node_type == "transformation"]
        pipelines = [n for n in upstream if n.node_type == "pipeline"]
        
        return {
            "node_id": node_id,
            "root_sources": [s.id for s in sources],
            "transformations": [t.id for t in transformations],
            "pipelines": [p.id for p in pipelines],
            "data_sources": [n.id for n in upstream if n.node_type == "data_source"],
        }
    
    def record_event(self, event: LineageEvent) -> LineageEvent:
        """Record a lineage event."""
        self._events.append(event)
        
        # Trim if over limit
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events:]
        
        return event
    
    def log_feature_created(self, feature_id: str, name: str, metadata: Dict = None) -> LineageEvent:
        """Log feature creation."""
        event = LineageEvent(
            id=str(uuid.uuid4()),
            event_type=LineageEventType.FEATURE_CREATED,
            entity_id=feature_id,
            entity_type="feature",
            details={"name": name, "metadata": metadata or {}},
        )
        return self.record_event(event)
    
    def log_feature_updated(self, feature_id: str, changes: Dict) -> LineageEvent:
        """Log feature update."""
        event = LineageEvent(
            id=str(uuid.uuid4()),
            event_type=LineageEventType.FEATURE_UPDATED,
            entity_id=feature_id,
            entity_type="feature",
            details={"changes": changes},
        )
        return self.record_event(event)
    
    def log_pipeline_executed(self, pipeline_id: str, output_features: List[str], 
                             input_features: List[str], metadata: Dict = None) -> LineageEvent:
        """Log pipeline execution."""
        event = LineageEvent(
            id=str(uuid.uuid4()),
            event_type=LineageEventType.PIPELINE_EXECUTED,
            entity_id=pipeline_id,
            entity_type="pipeline",
            details={
                "output_features": output_features,
                "input_features": input_features,
                "metadata": metadata or {},
            },
        )
        return self.record_event(event)
    
    def log_transformation_applied(self, transformation_id: str, 
                                  input_features: List[str],
                                  output_features: List[str],
                                  params: Dict = None) -> LineageEvent:
        """Log transformation application."""
        event = LineageEvent(
            id=str(uuid.uuid4()),
            event_type=LineageEventType.TRANSFORMATION_APPLIED,
            entity_id=transformation_id,
            entity_type="transformation",
            details={
                "input_features": input_features,
                "output_features": output_features,
                "params": params or {},
            },
        )
        return self.record_event(event)
    
    def get_event_history(self, entity_id: str = None, 
                         event_type: LineageEventType = None,
                         since: datetime = None,
                         limit: int = 1000) -> List[LineageEvent]:
        """Get event history with filters."""
        events = self._events
        
        if entity_id:
            events = [e for e in events if e.entity_id == entity_id]
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if since:
            events = [e for e in events if e.timestamp >= since]
        
        return events[-limit:]
    
    def export_graph(self, format: str = "json") -> str:
        """Export lineage graph."""
        nodes = {nid: {
            "id": n.id,
            "type": n.node_type,
            "name": n.name,
            "metadata": n.metadata,
        } for nid, n in self._nodes.items()}
        
        edges = []
        for source_id, edges in self._edges.items():
            for edge in edges:
                edges.append({
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "relationship": edge.relationship,
                    "metadata": edge.metadata,
                })
        
        graph = {
            "nodes": nodes,
            "edges": edges,
            "exported_at": datetime.utcnow().isoformat(),
        }
        
        if format == "json":
            return json.dumps(graph, indent=2, default=str)
        elif format == "graphml":
            # Would generate GraphML
            return ""
        elif format == "dot":
            # Would generate DOT format
            return ""
        return ""


class LineageGraphVisualizer:
    """Generate visualizations of lineage graph."""
    
    def __init__(self, tracker: LineageTracker):
        self.tracker = tracker
    
    def to_dot(self, focus_node: str = None, depth: int = 3) -> str:
        """Generate DOT format for Graphviz."""
        lines = ["digraph Lineage {"]
        lines.append("  rankdir=LR;")
        lines.append("  node [shape=box];")
        
        nodes_to_show = set()
        if focus_node:
            nodes_to_show.add(focus_node)
            # Add upstream and downstream
            for node in self.tracker.get_upstream(focus_node, depth):
                nodes_to_show.add(node.id)
            for node in self.tracker.get_downstream(focus_node, depth):
                nodes_to_show.add(node.id)
        else:
            nodes_to_show = set(self.tracker._nodes.keys())
        
        for node_id in nodes_to_show:
            node = self.tracker.get_node(node_id)
            if node:
                label = f"{node.name}\\n({node.node_type})"
                lines.append(f'  "{node.id}" [label="{label}"];')
        
        for source_id, edges in self.tracker._edges.items():
            if source_id not in nodes_to_show:
                continue
            for edge in edges:
                if edge.target_id not in nodes_to_show:
                    continue
                lines.append(f'  "{edge.source_id}" -> "{edge.target_id}" [label="{edge.relationship}"];')
        
        lines.append("}")
        return "\n".join(lines)
    
    def to_mermaid(self, focus_node: str = None, depth: int = 3) -> str:
        """Generate Mermaid diagram."""
        lines = ["graph LR"]
        
        nodes_to_show = set()
        if focus_node:
            nodes_to_show.add(focus_node)
            for node in self.tracker.get_upstream(focus_node, depth):
                nodes_to_show.add(node.id)
            for node in self.tracker.get_downstream(focus_node, depth):
                nodes_to_show.add(node.id)
        else:
            nodes_to_show = set(self.tracker._nodes.keys())
        
        for node_id in nodes_to_show:
            node = self.tracker.get_node(node_id)
            if node:
                lines.append(f'  {node_id}["{node.name}\\n({node.node_type})"]')
        
        for source_id, edges in self.tracker._edges.items():
            if source_id not in nodes_to_show:
                continue
            for edge in edges:
                if edge.target_id not in nodes_to_show:
                    continue
                lines.append(f'  {source_id} -->|{edge.relationship}| {edge.target_id}')
        
        return "\n".join(lines)


# Convenience functions
async def create_lineage_tracker(redis_client=None) -> LineageTracker:
    """Create and initialize lineage tracker."""
    return LineageTracker(redis_client)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .store import FeatureStore