"""
Layered Memory + Dual Reflection System (FinMem/FinAgent Pattern)

Three-layer memory architecture:
- Episodic: Raw outcomes (game_id, bet, result, P&L, context) - 90 day retention
- Semantic: Patterns distilled from episodes ("NFL wind >15mph reduces passing edge 0.08") - permanent
- Procedural: Working gate configs, model coefficients - active

Dual Reflection:
- Immediate (post-game): "What did I miss in THIS game?" -> GamePostMortemAgent
- Delayed (weekly): "What regime shift invalidated my assumptions?" -> ResearchAgent

Quality-Diversity Archive (QuantEvolve): Retains diverse profitable strategies per market
"""

import asyncio
import time
import json
import sqlite3
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from enum import Enum
from collections import defaultdict
import threading
from pathlib import Path

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Memory Data Structures
# ============================================================

class MemoryLayer(Enum):
    EPISODIC = "episodic"      # Raw outcomes, 90 days
    SEMANTIC = "semantic"      # Distilled patterns, permanent
    PROCEDURAL = "procedural"  # Working configs, active


class ReflectionType(Enum):
    IMMEDIATE = "immediate"    # Post-game: "What did I miss?"
    DELAYED = "delayed"        # Weekly: "What regime shift?"


@dataclass
class Episode:
    """Single raw outcome record."""
    episode_id: str
    timestamp: float
    event_id: str
    sport: str
    market: str
    side: str
    bet_type: str  # pick, prop, parlay, sgp
    model_prob: float
    edge: float
    entry_price: float
    stake: float
    result: str  # win, loss, push, pending
    pnl: float
    clv_delta: float
    context: Dict[str, Any]  # injuries, weather, pace, line movement, etc.
    regime: str  # market regime at time of bet
    gate_votes: Dict[str, Any] = field(default_factory=dict)  # per-agent votes
    created_at: float = field(default_factory=time.time)


@dataclass
class SemanticPattern:
    """Distilled pattern from multiple episodes."""
    pattern_id: str
    pattern_type: str  # "edge_decay", "weather_impact", "injury_impact", "regime_shift", "clv_leak", etc.
    condition: Dict[str, Any]  # When this pattern applies
    effect: Dict[str, float]   # Quantitative effect (edge change, prob change, etc.)
    confidence: float          # 0.0 - 1.0 based on sample size and consistency
    supporting_episodes: List[str]  # Episode IDs that support this pattern
    contradicting_episodes: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_updated: float = field(default_factory=time.time)
    sample_size: int = 0


@dataclass
class ProceduralConfig:
    """Active working configuration."""
    config_id: str
    config_type: str  # "gate_thresholds", "model_coefficients", "signal_weights", "kelly_fractions"
    parameters: Dict[str, float]
    source: str  # "manual", "postmortem", "research", "regime_adjustment"
    effective_from: float
    expires_at: Optional[float] = None
    active: bool = True
    created_at: float = field(default_factory=time.time)


@dataclass
class Reflection:
    """Reflection record for dual reflection system."""
    reflection_id: str
    reflection_type: ReflectionType
    trigger: str  # event_id, "weekly_review", "regime_change"
    questions_asked: List[str]
    insights: List[str]
    adjustments_generated: List[Dict[str, Any]]
    confidence: float
    timestamp: float = field(default_factory=time.time)


# ============================================================
# Quality-Diversity Archive (QuantEvolve)
# ============================================================

@dataclass
class StrategyArchiveEntry:
    """Entry in quality-diversity archive for a market."""
    market: str
    strategy_id: str
    config_snapshot: Dict[str, Any]  # Gate thresholds, model coeffs, etc.
    performance: Dict[str, float]    # edge, win_rate, sharpe, max_dd, clv_pct
    behavior_signature: Dict[str, float]  # Behavioral characteristics for diversity
    niche: Tuple[float, float]       # (performance, diversity) coordinates
    episodes_sampled: int
    created_at: float
    last_evaluated: float
    status: str = "active"  # active, archived, dominated


# ============================================================
# Layered Memory Agent
# ============================================================

class LayeredMemoryAgent(BaseAgent):
    """
    FinMem-inspired layered memory with dual reflection.
    
    Three layers:
    1. EPISODIC - Raw bets and outcomes (90 day TTL)
    2. SEMANTIC - Distilled patterns (permanent, versioned)
    3. PROCEDURAL - Active configurations (gate thresholds, model coeffs)
    
    Dual reflection:
    - IMMEDIATE: Post-game post-mortem -> episodic + semantic
    - DELAYED: Weekly review -> semantic pattern distillation
    
    Quality-Diversity Archive: Retains diverse profitable strategies per market
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        # DB for persistence
        self.db_path = config.params.get("db_path", "statscout_memory.db")
        self._init_db()
        
        # In-memory caches
        self._episodic_cache: Dict[str, Episode] = {}
        self._semantic_cache: Dict[str, SemanticPattern] = {}
        self._procedural_cache: Dict[str, ProceduralConfig] = {}
        self._archive: Dict[str, List[StrategyArchiveEntry]] = defaultdict(list)
        
        # Retention
        self.episodic_ttl_days = config.params.get("episodic_ttl_days", 90)
        self.max_episodic_size = config.params.get("max_episodic_size", 100000)
        
        # Reflection config
        self.immediate_reflection_enabled = config.params.get("immediate_reflection", True)
        self.delayed_reflection_enabled = config.params.get("delayed_reflection", True)
        self.weekly_review_day = config.params.get("weekly_review_day", 0)  # Monday=0
        
        # Archive config
        self.archive_enabled = config.params.get("archive_enabled", True)
        self.min_archive_performance = config.params.get("min_archive_performance", 0.0)  # minimum edge
        self.max_archive_per_market = config.params.get("max_archive_per_market", 10)
        
        # Subscriptions
        self.event_bus.subscribe("memory.store_episode", self._on_store_episode)
        self.event_bus.subscribe("memory.get_procedural", self._on_get_procedural)
        self.event_bus.subscribe("memory.get_semantic", self._on_get_semantic)
        self.event_bus.subscribe("memory.get_archive", self._on_get_archive)
        self.event_bus.subscribe("memory.trigger_reflection", self._on_trigger_reflection)
        self.event_bus.subscribe("memory.weekly_review", self._on_weekly_review)
        
        # Load caches
        asyncio.create_task(self._load_caches())
    
    def _init_db(self) -> None:
        """Initialize SQLite database for persistence."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    timestamp REAL,
                    event_id TEXT,
                    sport TEXT,
                    market TEXT,
                    side TEXT,
                    bet_type TEXT,
                    model_prob REAL,
                    edge REAL,
                    entry_price REAL,
                    stake REAL,
                    result TEXT,
                    pnl REAL,
                    clv_delta REAL,
                    context TEXT,  -- JSON
                    regime TEXT,
                    gate_votes TEXT,  -- JSON
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS semantic_patterns (
                    pattern_id TEXT PRIMARY KEY,
                    pattern_type TEXT,
                    condition TEXT,  -- JSON
                    effect TEXT,  -- JSON
                    confidence REAL,
                    supporting_episodes TEXT,  -- JSON array
                    contradicting_episodes TEXT,  -- JSON array
                    created_at REAL,
                    last_updated REAL,
                    sample_size INTEGER
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS procedural_configs (
                    config_id TEXT PRIMARY KEY,
                    config_type TEXT,
                    parameters TEXT,  -- JSON
                    source TEXT,
                    effective_from REAL,
                    expires_at REAL,
                    active INTEGER,
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS reflections (
                    reflection_id TEXT PRIMARY KEY,
                    reflection_type TEXT,
                    trigger TEXT,
                    questions_asked TEXT,  -- JSON array
                    insights TEXT,  -- JSON array
                    adjustments_generated TEXT,  -- JSON array
                    confidence REAL,
                    timestamp REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS strategy_archive (
                    market TEXT,
                    strategy_id TEXT,
                    config_snapshot TEXT,  -- JSON
                    performance TEXT,  -- JSON
                    behavior_signature TEXT,  -- JSON
                    niche_x REAL,
                    niche_y REAL,
                    episodes_sampled INTEGER,
                    created_at REAL,
                    last_evaluated REAL,
                    status TEXT,
                    PRIMARY KEY (market, strategy_id)
                )
            """)
            
            # Indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_sport_market ON episodes(sport, market)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_regime ON episodes(regime)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_patterns_type ON semantic_patterns(pattern_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_procedural_type ON procedural_configs(config_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_archive_market ON strategy_archive(market)")
            
            conn.commit()
    
    async def _load_caches(self) -> None:
        """Load recent data into memory caches."""
        # Load active procedural configs
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM procedural_configs WHERE active = 1
            """)
            for row in cursor:
                config = ProceduralConfig(
                    config_id=row["config_id"],
                    config_type=row["config_type"],
                    parameters=json.loads(row["parameters"]),
                    source=row["source"],
                    effective_from=row["effective_from"],
                    expires_at=row["expires_at"] if row["expires_at"] else None,
                    active=bool(row["active"]),
                    created_at=row["created_at"]
                )
                self._procedural_cache[config.config_id] = config
        
        # Load semantic patterns (high confidence only)
        cursor = conn.execute("""
            SELECT * FROM semantic_patterns WHERE confidence > 0.5
        """)
        for row in cursor:
            pattern = SemanticPattern(
                pattern_id=row["pattern_id"],
                pattern_type=row["pattern_type"],
                condition=json.loads(row["condition"]),
                effect=json.loads(row["effect"]),
                confidence=row["confidence"],
                supporting_episodes=json.loads(row["supporting_episodes"]),
                contradicting_episodes=json.loads(row["contradicting_episodes"]),
                created_at=row["created_at"],
                last_updated=row["last_updated"],
                sample_size=row["sample_size"]
            )
            self._semantic_cache[pattern.pattern_id] = pattern
        
        # Load strategy archive
        cursor = conn.execute("""
            SELECT * FROM strategy_archive WHERE status = 'active'
        """)
        for row in cursor:
            entry = StrategyArchiveEntry(
                market=row["market"],
                strategy_id=row["strategy_id"],
                config_snapshot=json.loads(row["config_snapshot"]),
                performance=json.loads(row["performance"]),
                behavior_signature=json.loads(row["behavior_signature"]),
                niche=(row["niche_x"], row["niche_y"]),
                episodes_sampled=row["episodes_sampled"],
                created_at=row["created_at"],
                last_evaluated=row["last_evaluated"],
                status=row["status"]
            )
            self._archive[entry.market].append(entry)
        
        print(f"[LayeredMemory] Loaded {len(self._procedural_cache)} procedural configs, "
              f"{len(self._semantic_cache)} semantic patterns, "
              f"{sum(len(v) for v in self._archive.values())} archive entries")
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_store_episode(self, event: Event) -> None:
        """Store a new episode from pipeline outcome."""
        episode = Episode(**event.data)
        
        # Add to cache
        self._episodic_cache[episode.episode_id] = episode
        
        # Persist to DB
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO episodes 
                (episode_id, timestamp, event_id, sport, market, side, bet_type,
                 model_prob, edge, entry_price, stake, result, pnl, clv_delta,
                 context, regime, gate_votes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                episode.episode_id, episode.timestamp, episode.event_id,
                episode.sport, episode.market, episode.side, episode.bet_type,
                episode.model_prob, episode.edge, episode.entry_price,
                episode.stake, episode.result, episode.pnl, episode.clv_delta,
                json.dumps(episode.context), episode.regime,
                json.dumps(episode.gate_votes), episode.created_at
            ))
            conn.commit()
        
        # Trigger immediate reflection if enabled
        if self.immediate_reflection_enabled and episode.result in ("win", "loss"):
            await self.event_bus.publish("memory.trigger_reflection", {
                "reflection_type": "immediate",
                "trigger": episode.event_id,
                "episode_id": episode.episode_id
            })
        
        # Update strategy archive if performance is good
        if self.archive_enabled and episode.result in ("win", "loss"):
            await self._update_strategy_archive(episode)
        
        # Enforce episodic cache size limit
        if len(self._episodic_cache) > self.max_episodic_size:
            await self._evict_old_episodes()
    
    async def _on_get_procedural(self, event: Event) -> None:
        """Get active procedural configuration."""
        config_type = event.data.get("config_type")
        
        configs = [
            c for c in self._procedural_cache.values()
            if c.config_type == config_type and c.active
        ]
        
        if configs:
            # Return most recent
            latest = max(configs, key=lambda c: c.effective_from)
            await self.event_bus.publish("memory.procedural_result", {
                "request_id": event.data.get("request_id"),
                "config": latest
            })
        else:
            await self.event_bus.publish("memory.procedural_result", {
                "request_id": event.data.get("request_id"),
                "config": None
            })
    
    async def _on_get_semantic(self, event: Event) -> None:
        """Get semantic patterns matching condition."""
        pattern_type = event.data.get("pattern_type")
        condition = event.data.get("condition", {})
        
        matches = []
        for pattern in self._semantic_cache.values():
            if pattern.pattern_type == pattern_type or pattern_type is None:
                if self._condition_matches(pattern.condition, condition):
                    matches.append(pattern)
        
        await self.event_bus.publish("memory.semantic_result", {
            "request_id": event.data.get("request_id"),
            "patterns": matches
        })
    
    async def _on_get_archive(self, event: Event) -> None:
        """Get strategy archive for a market."""
        market = event.data.get("market")
        
        entries = self._archive.get(market, [])
        
        await self.event_bus.publish("memory.archive_result", {
            "request_id": event.data.get("request_id"),
            "market": market,
            "entries": entries
        })
    
    async def _on_trigger_reflection(self, event: Event) -> None:
        """Trigger a reflection (immediate or delayed)."""
        reflection_type = event.data.get("reflection_type")
        trigger = event.data.get("trigger")
        episode_id = event.data.get("episode_id")
        
        if reflection_type == "immediate":
            await self._run_immediate_reflection(trigger, episode_id)
        elif reflection_type == "delayed":
            await self._run_delayed_reflection(trigger)
    
    async def _on_weekly_review(self, event: Event) -> None:
        """Run weekly delayed reflection."""
        await self._run_weekly_review()
    
    # ============================================================
    # Reflection Methods
    # ============================================================
    
    async def _run_immediate_reflection(self, event_id: str, episode_id: str) -> None:
        """Immediate post-game reflection: 'What did I miss in THIS game?'"""
        
        # Get the episode
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
            )
            row = cursor.fetchone()
        
        if not row:
            return
        
        episode = Episode(
            episode_id=row["episode_id"],
            timestamp=row["timestamp"],
            event_id=row["event_id"],
            sport=row["sport"],
            market=row["market"],
            side=row["side"],
            bet_type=row["bet_type"],
            model_prob=row["model_prob"],
            edge=row["edge"],
            entry_price=row["entry_price"],
            stake=row["stake"],
            result=row["result"],
            pnl=row["pnl"],
            clv_delta=row["clv_delta"],
            context=json.loads(row["context"]),
            regime=row["regime"],
            gate_votes=json.loads(row["gate_votes"]),
            created_at=row["created_at"]
        )
        
        # Generate reflection questions
        questions = self._generate_immediate_questions(episode)
        
        # Analyze for insights
        insights = await self._analyze_episode(episode)
        
        # Generate adjustments
        adjustments = self._generate_immediate_adjustments(episode, insights)
        
        # Store reflection
        reflection = Reflection(
            reflection_id=f"refl_immediate_{episode_id}_{int(time.time())}",
            reflection_type=ReflectionType.IMMEDIATE,
            trigger=event_id,
            questions_asked=questions,
            insights=insights,
            adjustments_generated=adjustments,
            confidence=0.7,
            timestamp=time.time()
        )
        
        await self._store_reflection(reflection)
        
        # Publish adjustments to research DB
        for adj in adjustments:
            await self.event_bus.publish("research.adjustment_generated", {
                "source": "immediate_reflection",
                "event_id": event_id,
                "adjustment": adj
            })
        
        print(f"[LayeredMemory] Immediate reflection for {event_id}: {len(insights)} insights, {len(adjustments)} adjustments")
    
    async def _run_delayed_reflection(self, trigger: str) -> None:
        """Delayed reflection: 'What regime shift invalidated my assumptions?'"""
        
        # Get recent episodes for analysis
        cutoff = time.time() - (7 * 24 * 3600)  # Last 7 days
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM episodes WHERE timestamp > ? AND result IN ('win', 'loss')",
                (cutoff,)
            )
            rows = cursor.fetchall()
        
        episodes = [self._row_to_episode(r) for r in rows]
        
        if len(episodes) < 10:
            return  # Not enough data
        
        # Analyze by regime
        regime_performance = defaultdict(lambda: {"wins": 0, "losses": 0, "pnl": 0.0, "clv": []})
        
        for ep in episodes:
            regime_performance[ep.regime]["wins" if ep.result == "win" else "losses"] += 1
            regime_performance[ep.regime]["pnl"] += ep.pnl
            regime_performance[ep.regime]["clv"].append(ep.clv_delta)
        
        # Detect regime shifts
        questions = [
            "Which regimes had negative P&L?",
            "Did any regime change its character (win rate, CLV)?",
            "Are gate thresholds appropriate for current regimes?",
            "What new patterns emerged this week?"
        ]
        
        insights = []
        adjustments = []
        
        for regime, perf in regime_performance.items():
            if perf["wins"] + perf["losses"] >= 5:
                win_rate = perf["wins"] / (perf["wins"] + perf["losses"])
                avg_clv = sum(perf["clv"]) / len(perf["clv"]) if perf["clv"] else 0
                
                if win_rate < 0.45:
                    insights.append(f"Regime {regime}: win rate {win_rate:.1%} below 45%")
                    adjustments.append({
                        "type": "GATE_ADJUSTMENT",
                        "target": "min_model_prob",
                        "delta": 0.02,
                        "condition": {"regime": regime},
                        "reason": f"Regime {regime} underperforming"
                    })
                
                if avg_clv < -0.02:
                    insights.append(f"Regime {regime}: negative CLV ({avg_clv:.3f})")
                    adjustments.append({
                        "type": "MODEL_COEFFICIENT",
                        "target": "regime_factor",
                        "delta": -0.05,
                        "condition": {"regime": regime},
                        "reason": f"Model overconfident in {regime}"
                    })
        
        reflection = Reflection(
            reflection_id=f"refl_delayed_{trigger}_{int(time.time())}",
            reflection_type=ReflectionType.DELAYED,
            trigger=trigger,
            questions_asked=questions,
            insights=insights,
            adjustments_generated=adjustments,
            confidence=0.6,
            timestamp=time.time()
        )
        
        await self._store_reflection(reflection)
        
        # Publish adjustments
        for adj in adjustments:
            await self.event_bus.publish("research.adjustment_generated", {
                "source": "delayed_reflection",
                "trigger": trigger,
                "adjustment": adj
            })
        
        print(f"[LayeredMemory] Delayed reflection ({trigger}): {len(insights)} insights, {len(adjustments)} adjustments")
    
    async def _run_weekly_review(self) -> None:
        """Weekly comprehensive review."""
        print("[LayeredMemory] Running weekly review...")
        
        await self._run_delayed_reflection("weekly_review")
        
        # Distill semantic patterns from recent episodes
        await self._distill_semantic_patterns()
        
        # Update quality-diversity archive
        await self._update_quality_diversity_archive()
        
        # Clean up old episodic memory
        await self._evict_old_episodes()
        
        print("[LayeredMemory] Weekly review complete")
    
    # ============================================================
    # Pattern Distillation (Semantic Layer)
    # ============================================================
    
    async def _distill_semantic_patterns(self) -> None:
        """Distill semantic patterns from episodic memory."""
        
        # Get episodes from last 30 days
        cutoff = time.time() - (30 * 24 * 3600)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM episodes WHERE timestamp > ? AND result IN ('win', 'loss')",
                (cutoff,)
            )
            rows = cursor.fetchall()
        
        if len(rows) < 20:
            return
        
        episodes = [self._row_to_episode(r) for r in rows]
        
        # Pattern types to detect
        patterns_found = []
        
        # 1. Weather impact patterns
        weather_patterns = self._detect_weather_patterns(episodes)
        patterns_found.extend(weather_patterns)
        
        # 2. Injury impact patterns
        injury_patterns = self._detect_injury_patterns(episodes)
        patterns_found.extend(injury_patterns)
        
        # 3. Edge decay patterns
        edge_decay_patterns = self._detect_edge_decay_patterns(episodes)
        patterns_found.extend(edge_decay_patterns)
        
        # 4. CLV leak patterns
        clv_leak_patterns = self._detect_clv_leak_patterns(episodes)
        patterns_found.extend(clv_leak_patterns)
        
        # 5. Regime-specific patterns
        regime_patterns = self._detect_regime_patterns(episodes)
        patterns_found.extend(regime_patterns)
        
        # Store new patterns
        for pattern in patterns_found:
            await self._store_semantic_pattern(pattern)
        
        print(f"[LayeredMemory] Distilled {len(patterns_found)} new semantic patterns")
    
    def _detect_weather_patterns(self, episodes: List[Episode]) -> List[SemanticPattern]:
        """Detect weather impact patterns."""
        patterns = []
        
        # Group by wind speed bins
        wind_bins = defaultdict(list)
        for ep in episodes:
            wind = ep.context.get("weather", {}).get("wind_mph", 0)
            if wind > 5:
                bin_key = int(wind / 5) * 5  # 5, 10, 15, 20, ...
                wind_bins[bin_key].append(ep)
        
        for wind_bin, eps in wind_bins.items():
            if len(eps) >= 5:
                wins = sum(1 for e in eps if e.result == "win")
                win_rate = wins / len(eps)
                avg_edge = sum(e.edge for e in eps) / len(eps)
                baseline_win_rate = sum(1 for e in episodes if e.result == "win") / len(episodes)
                
                if abs(win_rate - baseline_win_rate) > 0.1:  # 10% deviation
                    pattern = SemanticPattern(
                        pattern_id=f"weather_wind_{wind_bin}_{int(time.time())}",
                        pattern_type="weather_impact",
                        condition={"wind_mph_min": wind_bin, "wind_mph_max": wind_bin + 5},
                        effect={
                            "win_rate_delta": win_rate - baseline_win_rate,
                            "edge_delta": avg_edge - sum(e.edge for e in episodes) / len(episodes)
                        },
                        confidence=min(len(eps) / 20.0, 0.9),
                        supporting_episodes=[e.episode_id for e in eps],
                        sample_size=len(eps)
                    )
                    patterns.append(pattern)
        
        return patterns
    
    def _detect_injury_patterns(self, episodes: List[Episode]) -> List[SemanticPattern]:
        """Detect key player injury impact patterns."""
        patterns = []
        
        # Group by key injury status
        key_injury_groups = defaultdict(list)
        for ep in episodes:
            injuries = ep.context.get("injuries", {})
            key_out = [i for i in injuries.get("our_side", []) if i.get("status") == "Out"]
            if key_out:
                key_name = key_out[0].get("name", "unknown")
                key_injury_groups[key_name].append(ep)
        
        for player, eps in key_injury_groups.items():
            if len(eps) >= 3:
                wins = sum(1 for e in eps if e.result == "win")
                win_rate = wins / len(eps)
                baseline = sum(1 for e in episodes if e.result == "win") / len(episodes)
                
                if win_rate < baseline - 0.15:  # 15% worse
                    pattern = SemanticPattern(
                        pattern_id=f"injury_{player}_{int(time.time())}",
                        pattern_type="injury_impact",
                        condition={"key_player_out": player},
                        effect={
                            "win_rate_delta": win_rate - baseline,
                            "recommended_penalty": baseline - win_rate
                        },
                        confidence=min(len(eps) / 10.0, 0.8),
                        supporting_episodes=[e.episode_id for e in eps],
                        sample_size=len(eps)
                    )
                    patterns.append(pattern)
        
        return patterns
    
    def _detect_edge_decay_patterns(self, episodes: List[Episode]) -> List[SemanticPattern]:
        """Detect edge decay from entry to game time."""
        patterns = []
        
        decay_eps = [e for e in episodes if e.context.get("entry_edge") is not None]
        
        if len(decay_eps) >= 10:
            for ep in decay_eps:
                entry_edge = ep.context["entry_edge"]
                current_edge = ep.edge
                if entry_edge > 0:
                    decay = (entry_edge - current_edge) / entry_edge
                    ep.context["edge_decay"] = decay
            
            high_decay = [e for e in decay_eps if e.context.get("edge_decay", 0) > 0.3]
            if len(high_decay) >= 5:
                wins = sum(1 for e in high_decay if e.result == "win")
                win_rate = wins / len(high_decay)
                baseline = sum(1 for e in episodes if e.result == "win") / len(episodes)
                
                if win_rate < baseline - 0.1:
                    pattern = SemanticPattern(
                        pattern_id=f"edge_decay_{int(time.time())}",
                        pattern_type="edge_decay",
                        condition={"edge_decay_min": 0.3},
                        effect={
                            "win_rate_delta": win_rate - baseline,
                            "recommended_max_decay": 0.25
                        },
                        confidence=min(len(high_decay) / 15.0, 0.85),
                        supporting_episodes=[e.episode_id for e in high_decay],
                        sample_size=len(high_decay)
                    )
                    patterns.append(pattern)
        
        return patterns
    
    def _detect_clv_leak_patterns(self, episodes: List[Episode]) -> List[SemanticPattern]:
        """Detect CLV leak patterns by market."""
        patterns = []
        
        by_market = defaultdict(list)
        for ep in episodes:
            by_market[ep.market].append(ep)
        
        for market, eps in by_market.items():
            if len(eps) >= 10:
                avg_clv = sum(e.clv_delta for e in eps) / len(eps)
                if avg_clv < -0.03:  # Negative CLV leak
                    pattern = SemanticPattern(
                        pattern_id=f"clv_leak_{market}_{int(time.time())}",
                        pattern_type="clv_leak",
                        condition={"market": market},
                        effect={
                            "avg_clv_delta": avg_clv,
                            "recommended_adjustment": abs(avg_clv) * 0.5
                        },
                        confidence=min(len(eps) / 20.0, 0.9),
                        supporting_episodes=[e.episode_id for e in eps],
                        sample_size=len(eps)
                    )
                    patterns.append(pattern)
        
        return patterns
    
    def _detect_regime_patterns(self, episodes: List[Episode]) -> List[SemanticPattern]:
        """Detect regime-specific performance patterns."""
        patterns = []
        
        by_regime = defaultdict(list)
        for ep in episodes:
            by_regime[ep.regime].append(ep)
        
        for regime, eps in by_regime.items():
            if len(eps) >= 10:
                wins = sum(1 for e in eps if e.result == "win")
                win_rate = wins / len(eps)
                avg_edge = sum(e.edge for e in eps) / len(eps)
                avg_clv = sum(e.clv_delta for e in eps) / len(eps)
                
                baseline_win = sum(1 for e in episodes if e.result == "win") / len(episodes)
                
                if abs(win_rate - baseline_win) > 0.1 or avg_clv < -0.02:
                    pattern = SemanticPattern(
                        pattern_id=f"regime_{regime}_{int(time.time())}",
                        pattern_type="regime_performance",
                        condition={"regime": regime},
                        effect={
                            "win_rate_delta": win_rate - baseline_win,
                            "avg_edge": avg_edge,
                            "avg_clv": avg_clv,
                            "recommended_threshold_adjustment": 0.02 if win_rate < baseline_win else 0
                        },
                        confidence=min(len(eps) / 15.0, 0.85),
                        supporting_episodes=[e.episode_id for e in eps],
                        sample_size=len(eps)
                    )
                    patterns.append(pattern)
        
        return patterns
    
    # ============================================================
    # Quality-Diversity Archive (QuantEvolve)
    # ============================================================
    
    async def _update_strategy_archive(self, episode: Episode) -> None:
        """Update quality-diversity archive for episode's market."""
        if not self.archive_enabled:
            return
        
        market = f"{episode.sport}:{episode.market}"
        
        # Create strategy signature from current config
        strategy_id = f"strat_{market}_{int(time.time())}"
        
        # Get current procedural config
        configs = [c for c in self._procedural_cache.values() if c.active]
        config_snapshot = {c.config_type: c.parameters for c in configs}
        
        # Calculate behavior signature (for diversity)
        behavior_sig = {
            "avg_edge": episode.edge,
            "model_prob": episode.model_prob,
            "stake": episode.stake,
            "regime": episode.regime
        }
        
        # Performance metrics (simplified - would use rolling window)
        perf = {
            "edge": episode.edge,
            "win_rate": 1.0 if episode.result == "win" else 0.0,
            "pnl": episode.pnl,
            "clv_delta": episode.clv_delta
        }
        
        # Niche coordinates: (performance, diversity)
        niche_x = perf["edge"]
        niche_y = behavior_sig["avg_edge"]  # diversity measure
        
        entry = StrategyArchiveEntry(
            market=market,
            strategy_id=strategy_id,
            config_snapshot=config_snapshot,
            performance=perf,
            behavior_signature=behavior_sig,
            niche=(niche_x, niche_y),
            episodes_sampled=1,
            created_at=time.time(),
            last_evaluated=time.time(),
            status="active"
        )
        
        # Add to archive
        self._archive[market].append(entry)
        
        # Enforce max per market
        if len(self._archive[market]) > self.max_archive_per_market:
            # Remove worst by performance
            self._archive[market].sort(key=lambda e: e.performance.get("edge", 0))
            self._archive[market] = self._archive[market][-self.max_archive_per_market:]
        
        # Persist
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO strategy_archive
                (market, strategy_id, config_snapshot, performance, behavior_signature,
                 niche_x, niche_y, episodes_sampled, created_at, last_evaluated, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.market, entry.strategy_id,
                json.dumps(entry.config_snapshot),
                json.dumps(entry.performance),
                json.dumps(entry.behavior_signature),
                entry.niche[0], entry.niche[1],
                entry.episodes_sampled,
                entry.created_at, entry.last_evaluated, entry.status
            ))
            conn.commit()
    
    async def _update_quality_diversity_archive(self) -> None:
        """Weekly archive maintenance: remove dominated strategies."""
        
        for market, entries in self._archive.items():
            # Filter active
            active = [e for e in entries if e.status == "active"]
            
            # Pareto frontier: keep non-dominated (performance vs diversity)
            pareto = []
            for e1 in active:
                dominated = False
                for e2 in active:
                    if e1 == e2:
                        continue
                    # e2 dominates e1 if better performance AND better diversity
                    if (e2.performance.get("edge", 0) >= e1.performance.get("edge", 0) and
                        e2.niche[1] >= e1.niche[1] and
                        (e2.performance.get("edge", 0) > e1.performance.get("edge", 0) or
                         e2.niche[1] > e1.niche[1])):
                        dominated = True
                        break
                if not dominated:
                    pareto.append(e1)
            
            # Archive dominated
            for e in active:
                if e not in pareto:
                    e.status = "archived"
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute(
                            "UPDATE strategy_archive SET status = 'archived' WHERE market = ? AND strategy_id = ?",
                            (market, e.strategy_id)
                        )
                        conn.commit()
    
    # ============================================================
    # Utility Methods
    # ============================================================
    
    async def _store_reflection(self, reflection: Reflection) -> None:
        """Store reflection in DB."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO reflections
                (reflection_id, reflection_type, trigger, questions_asked, insights,
                 adjustments_generated, confidence, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                reflection.reflection_id, reflection.reflection_type.value,
                reflection.trigger, json.dumps(reflection.questions_asked),
                json.dumps(reflection.insights), json.dumps(reflection.adjustments_generated),
                reflection.confidence, reflection.timestamp
            ))
            conn.commit()
    
    async def _store_semantic_pattern(self, pattern: SemanticPattern) -> None:
        """Store or update semantic pattern."""
        # Check if similar pattern exists
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM semantic_patterns 
                WHERE pattern_type = ? AND condition = ?
            """, (pattern.pattern_type, json.dumps(pattern.condition)))
            existing = cursor.fetchone()
        
        if existing:
            # Update existing
            new_supporting = list(set(json.loads(existing["supporting_episodes"]) + pattern.supporting_episodes))
            new_sample = existing["sample_size"] + pattern.sample_size
            new_confidence = min((existing["confidence"] * existing["sample_size"] + pattern.confidence * pattern.sample_size) / new_sample, 0.95)
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    UPDATE semantic_patterns
                    SET supporting_episodes = ?, contradicting_episodes = ?,
                        confidence = ?, sample_size = ?, last_updated = ?
                    WHERE pattern_id = ?
                """, (
                    json.dumps(new_supporting), json.dumps(pattern.contradicting_episodes),
                    new_confidence, new_sample, time.time(), existing["pattern_id"]
                ))
                conn.commit()
        else:
            # Insert new
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO semantic_patterns
                    (pattern_id, pattern_type, condition, effect, confidence,
                     supporting_episodes, contradicting_episodes, created_at,
                     last_updated, sample_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    pattern.pattern_id, pattern.pattern_type,
                    json.dumps(pattern.condition), json.dumps(pattern.effect),
                    pattern.confidence, json.dumps(pattern.supporting_episodes),
                    json.dumps(pattern.contradicting_episodes),
                    pattern.created_at, pattern.last_updated, pattern.sample_size
                ))
                conn.commit()
            self._semantic_cache[pattern.pattern_id] = pattern
    
    def _condition_matches(self, pattern_cond: Dict, query_cond: Dict) -> bool:
        """Check if pattern condition matches query."""
        for key, value in query_cond.items():
            if key not in pattern_cond:
                return False
            if isinstance(value, (int, float)):
                if abs(pattern_cond[key] - value) > 1e-6:
                    return False
            elif pattern_cond[key] != value:
                return False
        return True
    
    def _generate_immediate_questions(self, episode: Episode) -> List[str]:
        """Generate reflection questions for a specific episode."""
        questions = [
            f"Did the model correctly weight {episode.sport} {episode.market} context?",
            f"Was the edge calculation accurate for {episode.side} at {episode.entry_price}?"
        ]
        
        if episode.clv_delta < -0.02:
            questions.append("Why did CLV move against us?")
        if episode.pnl < 0 and episode.edge > 0.1:
            questions.append("High edge but lost - was it variance or model error?")
        if episode.context.get("injuries", {}).get("our_side"):
            questions.append("Did we correctly price injury impact?")
        if episode.context.get("weather", {}).get("wind_mph", 0) > 10:
            questions.append("Was weather impact correctly modeled?")
        
        return questions
    
    async def _analyze_episode(self, episode: Episode) -> List[str]:
        """Analyze episode for insights."""
        insights = []
        
        if episode.result == "loss":
            if episode.edge > 0.1:
                insights.append("High edge loss - possible model overconfidence or variance")
            if episode.clv_delta < -0.03:
                insights.append("Significant CLV leak - market knew more than model")
            if episode.model_prob > 0.8:
                insights.append("Overconfident model prob (>80%) - known failure pattern")
        
        if episode.context.get("injuries", {}).get("our_side"):
            key_out = [i for i in episode.context["injuries"]["our_side"] if i.get("status") == "Out"]
            if key_out:
                insights.append(f"Key player out: {key_out[0].get('name')} - check snap share impact")
        
        wind = episode.context.get("weather", {}).get("wind_mph", 0)
        if wind > 15:
            insights.append(f"High wind ({wind}mph) - passing/kicking impact may be underweighted")
        
        return insights
    
    def _generate_immediate_adjustments(self, episode: Episode, insights: List[str]) -> List[Dict[str, Any]]:
        """Generate gate/model adjustments from immediate reflection."""
        adjustments = []
        
        for insight in insights:
            if "CLV leak" in insight:
                adjustments.append({
                    "type": "GATE_ADJUSTMENT",
                    "target": "min_consensus",
                    "delta": 0.05,
                    "condition": {"sport": episode.sport, "market": episode.market},
                    "reason": f"CLV leak detected in {episode.sport}:{episode.market}"
                })
            elif "overconfident" in insight.lower():
                adjustments.append({
                    "type": "GATE_ADJUSTMENT",
                    "target": "max_model_prob",
                    "delta": -0.05,
                    "condition": {"sport": episode.sport},
                    "reason": "Overconfident model prob pattern detected"
                })
            elif "wind" in insight.lower():
                adjustments.append({
                    "type": "MODEL_COEFFICIENT",
                    "target": "weather_wind_weight",
                    "delta": 0.1,
                    "condition": {"sport": episode.sport},
                    "reason": "Wind impact underweighted"
                })
            elif "injury" in insight.lower():
                adjustments.append({
                    "type": "SIGNAL_WEIGHT",
                    "target": "injury_impact_weight",
                    "delta": 0.15,
                    "condition": {"sport": episode.sport},
                    "reason": "Key injury impact underweighted"
                })
        
        return adjustments
    
    async def _evict_old_episodes(self) -> None:
        """Evict episodes older than TTL."""
        cutoff = time.time() - (self.episodic_ttl_days * 24 * 3600)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM episodes WHERE timestamp < ?", (cutoff,))
            deleted = cursor.rowcount
            conn.commit()
        
        # Also clean cache
        to_remove = [eid for eid, ep in self._episodic_cache.items() if ep.timestamp < cutoff]
        for eid in to_remove:
            del self._episodic_cache[eid]
        
        if deleted > 0:
            print(f"[LayeredMemory] Evicted {deleted} old episodes")
    
    def _row_to_episode(self, row) -> Episode:
        """Convert DB row to Episode."""
        return Episode(
            episode_id=row["episode_id"],
            timestamp=row["timestamp"],
            event_id=row["event_id"],
            sport=row["sport"],
            market=row["market"],
            side=row["side"],
            bet_type=row["bet_type"],
            model_prob=row["model_prob"],
            edge=row["edge"],
            entry_price=row["entry_price"],
            stake=row["stake"],
            result=row["result"],
            pnl=row["pnl"],
            clv_delta=row["clv_delta"],
            context=json.loads(row["context"]),
            regime=row["regime"],
            gate_votes=json.loads(row["gate_votes"]),
            created_at=row["created_at"]
        )


# ============================================================
# Factory Function
# ============================================================

def create_layered_memory_agent(config: AgentConfig, event_bus: EventBus) -> LayeredMemoryAgent:
    """Factory function for LayeredMemoryAgent."""
    return LayeredMemoryAgent(config, event_bus)