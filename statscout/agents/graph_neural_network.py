"""
Graph Neural Network Agent
==========================

GNN for player/team interactions in sports.
Based on:
- KDD '25: Player-Team Heterogeneous Interaction Graph Transformer for Soccer
- arXiv:2510.20454: Intransitive Player Dominance in Tennis (adapted for team sports)
- arXiv:2507.10626: Player-Team Heterogeneous Graph Transformer

Key features:
- Heterogeneous graph: players, teams, matches as nodes; interactions as edges
- Message passing for player-player, player-team, team-team interactions
- Captures intransitive dominance (A beats B, B beats C, C beats A)
- Passing networks, defensive structures, offensive patterns
- Multi-sport: Soccer, Basketball, Football, Hockey, Baseball
- Attention-based aggregation for important interactions
"""

from __future__ import annotations

import asyncio
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np

from statscout.agents.base import Agent, Event, EventBus


# ============================================================
# Graph Structures
# ============================================================

@dataclass
class GraphNode:
    """Node in the sports interaction graph."""
    node_id: str
    node_type: str  # "player", "team", "match"
    sport: str
    features: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """Edge in the sports interaction graph."""
    source: str
    target: str
    edge_type: str  # "pass", "shot", "tackle", "possession", "lineup", "matchup", "h2h"
    weight: float
    timestamp: datetime
    match_id: str
    features: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class HeterogeneousGraph:
    """Heterogeneous graph for a sport/league."""
    sport: str
    league: str
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    edges: List[GraphEdge] = field(default_factory=list)
    node_types: Set[str] = field(default_factory=set)
    edge_types: Set[str] = field(default_factory=set)
    last_updated: datetime = field(default_factory=datetime.utcnow)
    
    def add_node(self, node: GraphNode):
        self.nodes[node.node_id] = node
        self.node_types.add(node.node_type)
    
    def add_edge(self, edge: GraphEdge):
        self.edges.append(edge)
        self.edge_types.add(edge.edge_type)
    
    def get_adjacency(self, edge_type: str = None) -> Tuple[np.ndarray, Dict[str, int]]:
        """Get adjacency matrix for specific edge type or all."""
        node_ids = list(self.nodes.keys())
        node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        n = len(node_ids)
        
        adj = np.zeros((n, n), dtype=np.float32)
        
        for edge in self.edges:
            if edge_type is None or edge.edge_type == edge_type:
                if edge.source in node_to_idx and edge.target in node_to_idx:
                    i, j = node_to_idx[edge.source], node_to_idx[edge.target]
                    adj[i, j] = edge.weight
        
        return adj, node_to_idx
    
    def get_node_features(self, node_type: str = None) -> Tuple[np.ndarray, List[str]]:
        """Get feature matrix for nodes of specific type."""
        filtered = [(nid, node) for nid, node in self.nodes.items() 
                   if node_type is None or node.node_type == node_type]
        if not filtered:
            return np.array([]), []
        
        node_ids = [nid for nid, _ in filtered]
        features = np.stack([node.features for _, node in filtered])
        return features, node_ids


# ============================================================
# GNN Layers (Simplified - use PyTorch Geometric in production)
# ============================================================

class GNNLayer:
    """Single Graph Convolutional Layer with Attention."""
    
    def __init__(self, input_dim: int, output_dim: int, num_heads: int = 4):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        
        # Linear projections for multi-head attention
        self.W_q = np.random.randn(num_heads, input_dim, self.head_dim) * 0.01
        self.W_k = np.random.randn(num_heads, input_dim, self.head_dim) * 0.01
        self.W_v = np.random.randn(num_heads, input_dim, self.head_dim) * 0.01
        self.W_o = np.random.randn(num_heads * self.head_dim, output_dim) * 0.01
        
        # Edge type embeddings
        self.edge_type_embeddings: Dict[str, np.ndarray] = {}
    
    def get_edge_embedding(self, edge_type: str, dim: int) -> np.ndarray:
        """Get or create edge type embedding."""
        if edge_type not in self.edge_type_embeddings:
            self.edge_type_embeddings[edge_type] = np.random.randn(dim) * 0.01
        return self.edge_type_embeddings[edge_type]
    
    def forward(self, node_features: np.ndarray, edges: List[GraphEdge], 
                node_to_idx: Dict[str, int]) -> np.ndarray:
        """Forward pass: message passing with attention."""
        n_nodes = node_features.shape[0]
        output = np.zeros((n_nodes, self.output_dim))
        
        # Group edges by source
        edges_by_source = defaultdict(list)
        for edge in edges:
            if edge.source in node_to_idx and edge.target in node_to_idx:
                edges_by_source[edge.source].append(edge)
        
        for source_id, src_edges in edges_by_source.items():
            if source_id not in node_to_idx:
                continue
            src_idx = node_to_idx[source_id]
            src_feat = node_features[src_idx]
            
            # Multi-head attention aggregation
            head_outputs = []
            
            for h in range(self.num_heads):
                q = src_feat @ self.W_q[h]
                head_agg = np.zeros(self.head_dim)
                total_weight = 0.0
                
                for edge in src_edges:
                    if edge.target not in node_to_idx:
                        continue
                    tgt_idx = node_to_idx[edge.target]
                    tgt_feat = node_features[tgt_idx]
                    
                    # Key with edge type
                    edge_emb = self.get_edge_embedding(edge.edge_type, self.input_dim)
                    k = (tgt_feat + edge_emb) @ self.W_k[h]
                    v = (tgt_feat + edge_emb) @ self.W_v[h]
                    
                    # Attention score
                    attn = np.dot(q, k) / np.sqrt(self.head_dim)
                    attn_weight = edge.weight * np.exp(attn)
                    
                    head_agg += attn_weight * v
                    total_weight += attn_weight
                
                if total_weight > 0:
                    head_outputs.append(head_agg / total_weight)
                else:
                    head_outputs.append(np.zeros(self.head_dim))
            
            # Combine heads
            combined = np.concatenate(head_outputs)
            output[src_idx] = combined @ self.W_o
        
        return output


class HeterogeneousGNN:
    """Multi-layer Heterogeneous GNN for sports."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, 
                 output_dim: int = 64, num_layers: int = 3, num_heads: int = 4):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = np.random.randn(input_dim, hidden_dim) * 0.01
        
        # GNN layers
        self.layers = [
            GNNLayer(hidden_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ]
        
        # Output projection
        self.output_proj = np.random.randn(hidden_dim, output_dim) * 0.01
        
        # Node type embeddings
        self.type_embeddings: Dict[str, np.ndarray] = {}
    
    def get_type_embedding(self, node_type: str, dim: int) -> np.ndarray:
        if node_type not in self.type_embeddings:
            self.type_embeddings[node_type] = np.random.randn(dim) * 0.01
        return self.type_embeddings[node_type]
    
    def forward(self, graph: HeterogeneousGraph) -> Dict[str, np.ndarray]:
        """Forward pass returning embeddings for all nodes."""
        # Get all node features with type embeddings
        all_features, node_ids = graph.get_node_features()
        if len(all_features) == 0:
            return {}
        
        # Add type embeddings
        for i, (nid, node) in enumerate(graph.nodes.items()):
            if nid in node_ids:
                idx = node_ids.index(nid)
                type_emb = self.get_type_embedding(node.node_type, self.input_dim)
                all_features[idx] += type_emb
        
        # Initial projection
        x = all_features @ self.input_proj
        
        # Get edges
        edges = graph.edges
        adj, node_to_idx = graph.get_adjacency()
        
        # Message passing layers
        for layer in self.layers:
            x_new = layer.forward(x, edges, node_to_idx)
            x = x + x_new  # Residual connection
            x = np.maximum(0, x)  # ReLU
        
        # Output projection
        embeddings = x @ self.output_proj
        
        # Return dict mapping node_id -> embedding
        return {nid: embeddings[node_to_idx[nid]] for nid in node_ids if nid in node_to_idx}
    
    def predict_matchup(self, graph: HeterogeneousGraph, 
                        home_team_id: str, away_team_id: str) -> Dict[str, float]:
        """Predict match outcome from team embeddings."""
        embeddings = self.forward(graph)
        
        if home_team_id not in embeddings or away_team_id not in embeddings:
            return {"home_win": 0.33, "draw": 0.34, "away_win": 0.33}
        
        home_emb = embeddings[home_team_id]
        away_emb = embeddings[away_team_id]
        
        # Simple classifier on embedding difference
        diff = home_emb - away_emb
        combined = np.concatenate([home_emb, away_emb, diff])
        
        # Simple linear classifier (in production: trained MLP)
        logits = np.dot(combined, np.random.randn(len(combined), 3) * 0.01)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        
        return {
            "home_win": float(probs[0]),
            "draw": float(probs[1]),
            "away_win": float(probs[2]),
        }
    
    def detect_intransitive_dominance(self, graph: HeterogeneousGraph, 
                                      team_ids: List[str]) -> List[Tuple[str, str, str]]:
        """Detect intransitive cycles (A>B>C>A)."""
        embeddings = self.forward(graph)
        
        cycles = []
        for i, a in enumerate(team_ids):
            for j, b in enumerate(team_ids):
                if i == j: continue
                for k, c in enumerate(team_ids):
                    if k == i or k == j: continue
                    
                    if a not in embeddings or b not in embeddings or c not in embeddings:
                        continue
                    
                    # Predict pairwise
                    ab = self.predict_matchup(graph, a, b)
                    bc = self.predict_matchup(graph, b, c)
                    ca = self.predict_matchup(graph, c, a)
                    
                    # Check intransitivity: A>B, B>C, C>A
                    if (ab["home_win"] > 0.5 and bc["home_win"] > 0.5 and ca["away_win"] > 0.5):
                        cycles.append((a, b, c))
        
        return cycles


# ============================================================
# Graph Neural Network Agent
# ============================================================

class GraphNeuralNetworkAgent(Agent):
    """
    Graph Neural Network Agent for player/team interactions.
    
    Builds and maintains heterogeneous graphs for each sport/league,
    runs GNN message passing to generate embeddings, and provides
    predictions for matchups, intransitive dominance detection,
    and passing/defensive network analysis.
    """
    
    def __init__(self, event_bus: EventBus, config: Dict[str, Any] = None):
        super().__init__("graph_neural_network", event_bus, config)
        
        self.config = config or {}
        self.hidden_dim = config.get("hidden_dim", 128)
        self.output_dim = config.get("output_dim", 64)
        self.num_layers = config.get("num_layers", 3)
        self.num_heads = config.get("num_heads", 4)
        
        # Graphs per sport/league
        self.graphs: Dict[str, HeterogeneousGraph] = {}
        
        # GNN models per sport
        self.models: Dict[str, HeterogeneousGNN] = {}
        
        # Sport configurations
        self.sport_configs = {
            "soccer": {
                "node_types": ["player", "team", "match"],
                "edge_types": ["pass", "shot", "tackle", "interception", "possession", "lineup", "h2h"],
                "key_features": ["xG", "xA", "progressive_passes", "pressures", "interceptions"],
            },
            "basketball": {
                "node_types": ["player", "team", "match"],
                "edge_types": ["pass", "shot", "assist", "rebound", "steal", "block", "lineup", "matchup"],
                "key_features": ["points", "assists", "rebounds", "steals", "blocks", "turnovers"],
            },
            "football": {
                "node_types": ["player", "team", "match"],
                "edge_types": ["pass", "rush", "sack", "interception", "tackle", "lineup", "matchup"],
                "key_features": ["epa", "success_rate", "yards", "tds", "pressure_rate"],
            },
            "hockey": {
                "node_types": ["player", "team", "match"],
                "edge_types": ["pass", "shot", "hit", "block", "takeaway", "giveaway", "lineup", "matchup"],
                "key_features": ["goals", "assists", "shots", "hits", "blocks", "cf%"],
            },
            "baseball": {
                "node_types": ["player", "team", "match"],
                "edge_types": ["at_bat", "pitch", "fielding", "baserunning", "lineup", "matchup"],
                "key_features": ["woba", "fip", "xwoba", "barrel%", "sprint_speed"],
            },
        }
        
        # Metrics
        self.metrics = {
            "graphs_built": 0,
            "predictions_made": 0,
            "intransitive_cycles_found": 0,
            "embedding_updates": 0,
        }
    
    async def start(self) -> None:
        """Start the agent."""
        await super().start()
        
        # Initialize models for each sport
        for sport in self.sport_configs:
            input_dim = 50  # Will be adjusted based on actual features
            self.models[sport] = HeterogeneousGNN(
                input_dim=input_dim,
                hidden_dim=self.hidden_dim,
                output_dim=self.output_dim,
                num_layers=self.num_layers,
                num_heads=self.num_heads,
            )
            
            # Load if exists
            try:
                with open(f"models/gnn_{sport}.pkl", "rb") as f:
                    self.models[sport] = pickle.load(f)
                self.logger.info(f"Loaded GNN model for {sport}")
            except FileNotFoundError:
                pass
        
        # Subscribe to events
        self.event_bus.subscribe("live.game_state_update", self._on_game_state)
        self.event_bus.subscribe("model.prediction_request", self._on_prediction_request)
        self.event_bus.subscribe("gnn.build_graph", self._on_build_graph)
        self.event_bus.subscribe("gnn.detect_intransitive", self._on_detect_intransitive)
        
        self.logger.info("Graph Neural Network Agent started")
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Save models and stop."""
        for sport, model in self.models.items():
            with open(f"models/gnn_{sport}.pkl", "wb") as f:
                pickle.dump(model, f)
        
        await super().stop(timeout)
        self.logger.info("Graph Neural Network Agent stopped")
    
    def _build_graph_from_game(self, data: Dict) -> HeterogeneousGraph:
        """Build or update graph from game data."""
        sport = data.get("sport", "soccer")
        league = data.get("league", "unknown")
        key = f"{sport}:{league}"
        
        if key not in self.graphs:
            self.graphs[key] = HeterogeneousGraph(sport=sport, league=league)
        
        graph = self.graphs[key]
        event_id = data.get("event_id", "")
        home_team = data.get("home_team", "")
        away_team = data.get("away_team", "")
        
        # Add team nodes
        for team_id, team_name in [(f"team:{home_team}", home_team), (f"team:{away_team}", away_team)]:
            if team_id not in graph.nodes:
                # Create features (simplified)
                features = np.random.randn(50) * 0.1  # Will be replaced with real features
                graph.add_node(GraphNode(
                    node_id=team_id,
                    node_type="team",
                    sport=sport,
                    features=features,
                    metadata={"name": team_name, "league": league}
                ))
        
        # Add match node
        match_id = f"match:{event_id}"
        if match_id not in graph.nodes:
            graph.add_node(GraphNode(
                node_id=match_id,
                node_type="match",
                sport=sport,
                features=np.random.randn(50) * 0.1,
                metadata={"event_id": event_id, "home": home_team, "away": away_team}
            ))
        
        # Add player nodes from lineups
        home_lineup = data.get("home_lineup", [])
        away_lineup = data.get("away_lineup", [])
        
        for player in home_lineup + away_lineup:
            player_id = f"player:{player.get('id', '')}"
            if player_id not in graph.nodes:
                graph.add_node(GraphNode(
                    node_id=player_id,
                    node_type="player",
                    sport=sport,
                    features=np.random.randn(50) * 0.1,
                    metadata={"name": player.get("name", ""), "team": player.get("team", "")}
                ))
            
            # Lineup edges (player -> team)
            team_id = f"team:{player.get('team', '')}"
            if team_id in graph.nodes:
                graph.add_edge(GraphEdge(
                    source=player_id,
                    target=team_id,
                    edge_type="lineup",
                    weight=1.0,
                    timestamp=datetime.utcnow(),
                    match_id=event_id,
                    features=np.array([1.0])
                ))
        
        # H2H edge between teams
        home_team_id = f"team:{home_team}"
        away_team_id = f"team:{away_team}"
        graph.add_edge(GraphEdge(
            source=home_team_id,
            target=away_team_id,
            edge_type="h2h",
            weight=1.0,
            timestamp=datetime.utcnow(),
            match_id=event_id,
            features=np.array([1.0])
        ))
        
        # In-game events (passes, shots, etc.) would be added here
        # from play-by-play data
        
        graph.last_updated = datetime.utcnow()
        self.metrics["graphs_built"] += 1
        
        return graph
    
    async def _on_game_state(self, event: Event) -> None:
        """Process live game state and update graph."""
        data = event.data
        sport = data.get("sport", "")
        
        if sport not in self.sport_configs:
            return
        
        # Build/update graph
        graph = self._build_graph_from_game(data)
        
        # Run GNN forward pass to update embeddings
        if sport in self.models:
            embeddings = self.models[sport].forward(graph)
            self.metrics["embedding_updates"] += 1
            
            # Could publish embeddings for other agents
            await self.event_bus.publish("gnn.embeddings_updated", {
                "sport": sport,
                "league": data.get("league", ""),
                "embeddings": {k: v.tolist() for k, v in embeddings.items()},
                "timestamp": datetime.utcnow().isoformat(),
            })
    
    async def _on_prediction_request(self, event: Event) -> None:
        """Handle matchup prediction request."""
        data = event.data
        sport = data.get("sport", "")
        home_team = data.get("home_team", "")
        away_team = data.get("away_team", "")
        request_id = data.get("request_id", "")
        
        if sport not in self.sport_configs:
            return
        
        league = data.get("league", "unknown")
        key = f"{sport}:{league}"
        
        if key not in self.graphs or sport not in self.models:
            return
        
        graph = self.graphs[key]
        model = self.models[sport]
        
        home_team_id = f"team:{home_team}"
        away_team_id = f"team:{away_team}"
        
        prediction = model.predict_matchup(graph, home_team_id, away_team_id)
        
        await self.event_bus.publish("model.prediction_response", {
            "request_id": request_id,
            "prediction": prediction,
            "model": "gnn",
            "sport": sport,
        })
        
        self.metrics["predictions_made"] += 1
    
    async def _on_build_graph(self, event: Event) -> None:
        """Manual graph build trigger."""
        data = event.data
        sport = data.get("sport", "")
        league = data.get("league", "")
        
        if sport in self.sport_configs:
            # Would fetch historical data and build comprehensive graph
            self.logger.info(f"Graph build requested for {sport}:{league}")
    
    async def _on_detect_intransitive(self, event: Event) -> None:
        """Detect intransitive dominance cycles."""
        data = event.data
        sport = data.get("sport", "")
        league = data.get("league", "")
        team_ids = data.get("team_ids", [])
        
        key = f"{sport}:{league}"
        
        if key not in self.graphs or sport not in self.models:
            return
        
        graph = self.graphs[key]
        model = self.models[sport]
        
        cycles = model.detect_intransitive_dominance(graph, team_ids)
        
        if cycles:
            self.metrics["intransitive_cycles_found"] += len(cycles)
            
            await self.event_bus.publish("gnn.intransitive_cycles", {
                "sport": sport,
                "league": league,
                "cycles": cycles,
                "timestamp": datetime.utcnow().isoformat(),
            })
    
    def get_metrics(self) -> Dict:
        return {
            **self.metrics,
            "active_graphs": len(self.graphs),
            "models_loaded": len(self.models),
        }


def create_graph_neural_network_agent(event_bus: EventBus, config: Dict = None) -> GraphNeuralNetworkAgent:
    return GraphNeuralNetworkAgent(event_bus, config or {})