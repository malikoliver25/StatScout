"""
Player Prop Correlation Engine - Correlated legs (QB pass yds + WR rec yds).
"""
from typing import Dict, List, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..domain.services import calculate_kelly, calculate_edge
from ..notify import send_agent_alert
from .. import db as dbmod
from ..signals.registry import PropCorrelationSignal


class CorrelationType(str, Enum):
    """Types of prop correlations."""
    SAME_PLAYER = "same_player"           # Same player, different stats
    SAME_TEAM_OFFENSE = "same_team_offense"  # QB pass + WR rec
    SAME_TEAM_DEFENSE = "same_team_defense"  # Opposing defense props
    GAME_TOTAL = "game_total"              # Player props + game total
    PACE_RELATED = "pace_related"          # Props affected by pace
    WEATHER_RELATED = "weather_related"    # Weather-affected props


@dataclass
class PropCorrelation:
    """Correlation between two props."""
    prop_a: str  # Pick identifier
    prop_b: str
    correlation: float  # -1 to 1
    correlation_type: CorrelationType
    confidence: float  # 0-1, how confident we are
    sample_size: int  # Historical joint samples
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class CorrelatedPropGroup:
    """Group of correlated props for parlay building."""
    event_id: str
    sport: str
    props: List['Pick'] = field(default_factory=list)
    correlations: Dict[Tuple[str, str], float] = field(default_factory=dict)
    correlation_types: Dict[Tuple[str, str], CorrelationType] = field(default_factory=dict)
    avg_correlation: float = 0.0
    max_correlation: float = 0.0


@dataclass
class PropCorrelationConfig:
    """Configuration for Prop Correlation Engine."""
    # Correlation thresholds
    min_correlation: float = 0.15
    max_correlation: float = 0.85
    min_samples: int = 30
    
    # Same player
    same_player_correlation: float = 0.4
    
    # QB-WR correlation
    qb_wr_correlation: float = 0.35
    qb_te_correlation: float = 0.25
    qb_rb_correlation: float = 0.15
    
    # Team offense
    team_offense_correlation: float = 0.25
    
    # Game total correlations
    total_qb_pass_correlation: float = 0.4
    total_wr_rec_correlation: float = 0.35
    total_rb_rush_correlation: float = 0.3
    
    # Pace correlations
    fast_pace_boost: float = 0.1
    slow_pace_boost: float = -0.1
    
    # Weather
    wind_negative_correlation: float = -0.2
    dome_boost: float = 0.1
    
    # Minimum edge for correlated parlay
    min_correlated_edge: float = 0.04


class PropCorrelationEngineAgent(BaseAgent):
    """
    Prop Correlation Engine - Finds correlated player props.
    
    Detects:
    - QB pass yards + WR receiving yards (positive)
    - QB pass yards + RB rush yards (negative)
    - Player props + game total
    - Weather-affected props
    - Pace-affected props
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.pc_config = PropCorrelationConfig(**config.config.get("prop_correlation", {}))
        self._db = None
        self._correlation_cache: Dict[str, PropCorrelation] = {}
        self._correlation_groups: Dict[str, CorrelatedPropGroup] = {}
        self._current_regime = "normal"
    
    async def _on_start(self) -> None:
        """Initialize correlation engine."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("picks.generated", self._on_picks_generated)
            self.event_bus.subscribe("sgp.build_requested", self._on_sgp_build_requested)
            self.event_bus.subscribe("regime.change", self._on_regime_change)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Prop Correlation Engine started",
        #     priority=2
        # )
    
    async def _on_regime_change(self, event: Event) -> None:
        """Handle regime change event."""
        data = event.data
        # Support both HMM regime and legacy regime
        old_regime = self._current_regime
        self._current_regime = data.get("hmm_regime") or data.get("regime", "normal")
        print(f"[PropCorrelationEngine] Regime changed: {old_regime} -> {self._current_regime} (event: {data})")
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Prop Correlation Engine stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic correlation updates."""
        await self._update_correlations()
    
    async def _on_picks_generated(self, event: Event) -> None:
        """Analyze correlations for new picks."""
        picks_data = event.data.get("picks", [])
        if not picks_data:
            return
        
        # Convert to Pick objects
        picks = [self._dict_to_pick(d) for d in picks_data]
        
        # Find correlations
        groups = await self.analyze_correlations(picks)
        
        # Publish correlation groups
        for group in groups:
            await self.event_bus.publish("correlation.group_found", {
                "event_id": group.event_id,
                "sport": group.sport,
                "props": [self._pick_to_dict(p) for p in group.props],
                "correlations": {f"{k[0]}:{k[1]}": v for k, v in group.correlations.items()},
                "correlation_types": {f"{k[0]}:{k[1]}": v.value for k, v in group.correlation_types.items()},
                "avg_correlation": group.avg_correlation,
                "max_correlation": group.max_correlation,
            })
    
    async def _on_sgp_build_requested(self, event: Event) -> None:
        """Provide correlations for SGP building."""
        event_id = event.data.get("event_id")
        if not event_id:
            return
        
        # Get cached correlations for this event
        group = self._correlation_groups.get(event_id)
        if group:
            await self.event_bus.publish("correlation.for_sgp", {
                "request_id": event.correlation_id,
                "event_id": event_id,
                "correlations": {f"{k[0]}:{k[1]}": v for k, v in group.correlations.items()},
                "correlation_types": {f"{k[0]}:{k[1]}": v.value for k, v in group.correlation_types.items()},
            })
    
    # ============================================================
    # Core Correlation Logic
    # ============================================================
    
    async def analyze_correlations(self, picks: List['Pick']) -> List[CorrelatedPropGroup]:
        """Analyze correlations among a set of picks."""
        # Group by event
        picks_by_event = defaultdict(list)
        for pick in picks:
            picks_by_event[pick.event_id].append(pick)
        
        groups = []
        for event_id, event_picks in picks_by_event.items():
            if len(event_picks) < 2:
                continue
            
            group = await self._analyze_event_correlations(event_id, event_picks)
            if group:
                groups.append(group)
                self._correlation_groups[event_id] = group
        
        return groups
    
    async def _analyze_event_correlations(
        self,
        event_id: str,
        picks: List['Pick']
    ) -> Optional[CorrelatedPropGroup]:
        """Analyze correlations for picks in a single event."""
        if len(picks) < 2:
            return None
        
        sport = picks[0].sport
        regime = await self._get_regime()
        tracking_profiles = await self._get_tracking_profiles(sport)
        
        group = CorrelatedPropGroup(
            event_id=event_id,
            sport=sport,
            props=picks,
        )
        
        # Calculate pairwise correlations using dynamic method
        for i, pick_a in enumerate(picks):
            for j, pick_b in enumerate(picks):
                if i >= j:
                    continue
                
                prop_a_id = f"{pick_a.market.key}:{pick_a.side}"
                prop_b_id = f"{pick_b.market.key}:{pick_b.side}"
                
                corr, corr_type = await self._calculate_dynamic_correlation(
                    pick_a, pick_b, regime, tracking_profiles
                )
                
                if abs(corr) >= 0.05:  # Only store meaningful correlations
                    group.correlations[(prop_a_id, prop_b_id)] = corr
                    group.correlation_types[(prop_a_id, prop_b_id)] = corr_type
        
        # Calculate summary stats
        if group.correlations:
            group.avg_correlation = sum(abs(c) for c in group.correlations.values()) / len(group.correlations)
            group.max_correlation = max(abs(c) for c in group.correlations.values())
        
        return group if group.correlations else None
    
    async def _calculate_prop_correlation(
        self,
        pick_a: 'Pick',
        pick_b: 'Pick'
    ) -> Tuple[float, CorrelationType]:
        """Calculate correlation between two props with dynamic regime-conditional + tracking data."""
        # Check cache (include regime and tracking data in cache key)
        regime = await self._get_regime()
        sport = pick_a.sport
        cache_key = f"{self._get_cache_key(pick_a, pick_b)}:{regime}"
        
        if cache_key in self._correlation_cache:
            cached = self._correlation_cache[cache_key]
            return cached.correlation, cached.correlation_type
        
        # Get tracking profiles
        tracking_profiles = await self._get_tracking_profiles(sport)
        
        # Calculate correlation using dynamic method
        corr, corr_type = await self._calculate_dynamic_correlation(
            pick_a, pick_b, regime, tracking_profiles
        )
        
        # Cache result
        self._correlation_cache[cache_key] = PropCorrelation(
            prop_a=f"{pick_a.market.key}:{pick_a.side}",
            prop_b=f"{pick_b.market.key}:{pick_b.side}",
            correlation=corr,
            correlation_type=corr_type,
            confidence=0.8 if tracking_profiles else 0.7,
            sample_size=0,
        )
        
        return corr, corr_type
    
    async def _get_regime(self) -> str:
        """Get current regime from HMM or context."""
        # Try to get regime from context
        return getattr(self, '_current_regime', 'normal')
    
    async def _get_tracking_profiles(self, sport: str) -> Dict:
        """Load player tracking profiles from database."""
        profiles = {}
        if self._db:
            try:
                rows = self._db.execute("""
                    SELECT player_id, metrics_json
                    FROM player_tracking_profiles
                    WHERE sport = ?
                """, (sport,)).fetchall()
                for row in rows:
                    try:
                        profiles[row["player_id"]] = json.loads(row["metrics_json"])
                    except json.JSONDecodeError:
                        pass
            except Exception:
                pass
        return profiles
    
    def _heuristic_correlation(self, pick_a: 'Pick', pick_b: 'Pick') -> Tuple[float, CorrelationType]:
        """Heuristic correlation based on prop types and players (legacy fallback)."""
        market_a = pick_a.market.key
        market_b = pick_b.market.key
        
        # Get player/team info from metadata
        player_a = pick_a.metadata.get("player", "").lower()
        player_b = pick_b.metadata.get("player", "").lower()
        team_a = pick_a.metadata.get("team", "").lower()
        team_b = pick_b.metadata.get("team", "").lower()
        side_a = pick_a.side
        side_b = pick_b.side
        
        # Same player, different stats
        if player_a and player_a == player_b and player_a:
            return self.pc_config.same_player_correlation, CorrelationType.SAME_PLAYER
        
        # QB-WR correlation
        qb_markets = ["player_pass_yds", "player_pass_tds", "player_pass_completions", "player_pass_attempts"]
        wr_markets = ["player_receiving_yds", "player_receptions", "player_reception_tds", "player_reception_yds"]
        
        if (market_a in qb_markets and market_b in wr_markets) or \
           (market_b in qb_markets and market_a in wr_markets):
            # Check if same team
            if team_a and team_a == team_b:
                return self.pc_config.qb_wr_correlation, CorrelationType.SAME_TEAM_OFFENSE
            return 0.1, CorrelationType.SAME_TEAM_OFFENSE
        
        # QB-TE correlation
        te_markets = ["player_receiving_yds", "player_receptions", "player_reception_tds"]
        if (market_a in qb_markets and market_b in te_markets) or \
           (market_b in qb_markets and market_a in te_markets):
            if team_a and team_a == team_b:
                return self.pc_config.qb_te_correlation, CorrelationType.SAME_TEAM_OFFENSE
        
        # QB-RB correlation (negative)
        rb_markets = ["player_rush_yds", "player_rush_tds", "player_rush_attempts"]
        if (market_a in qb_markets and market_b in rb_markets) or \
           (market_b in qb_markets and market_a in rb_markets):
            if team_a and team_a == team_b:
                return self.pc_config.qb_rb_correlation, CorrelationType.SAME_TEAM_OFFENSE
        
        # Game total correlations
        if "total" in market_a.lower() or "total" in market_b.lower():
            total_market = market_a if "total" in market_a.lower() else market_b
            prop_market = market_b if "total" in market_a.lower() else market_a
            
            if prop_market in qb_markets:
                return self.pc_config.total_qb_pass_correlation, CorrelationType.GAME_TOTAL
            if prop_market in wr_markets:
                return self.pc_config.total_wr_rec_correlation, CorrelationType.GAME_TOTAL
            if prop_market in rb_markets:
                return self.pc_config.total_rb_rush_correlation, CorrelationType.GAME_TOTAL
        
        # Same team offense (general)
        if team_a and team_a == team_b and team_a:
            is_offense = market_a in qb_markets + wr_markets + te_markets + rb_markets + \
                        ["player_points", "player_rebounds", "player_assists"]
            if is_offense:
                return self.pc_config.team_offense_correlation, CorrelationType.SAME_TEAM_OFFENSE
        
        # Pace correlations
        pace_markets = ["player_pass_yds", "player_pass_attempts", "player_points", 
                       "player_rush_yds", "player_rush_attempts"]
        if market_a in pace_markets and market_b in pace_markets:
            return 0.15, CorrelationType.PACE_RELATED
        
        # Weather correlations
        weather_markets = ["player_pass_yds", "player_pass_attempts", "player_pass_completions",
                          "player_receiving_yds", "player_receptions"]
        if market_a in weather_markets and market_b in weather_markets:
            return -0.05, CorrelationType.WEATHER_RELATED  # Slight negative due to variance
        
        return 0.0, CorrelationType.PACE_RELATED
    
    async def _calculate_dynamic_correlation(self, pick_a: 'Pick', pick_b: 'Pick', 
                                              regime: str = None, 
                                              tracking_profiles: Dict = None) -> Tuple[float, CorrelationType]:
        """Calculate correlation using dynamic regime-conditional + tracking data."""
        sport = pick_a.sport
        market_a = pick_a.market.key
        market_b = pick_b.market.key
        
        player_a = pick_a.metadata.get("player", "")
        player_b = pick_b.metadata.get("player", "")
        team_a = pick_a.metadata.get("team", "")
        team_b = pick_b.metadata.get("team", "")
        
        # Use PropCorrelationSignal's dynamic methods
        
        # 1. Player-level correlation with tracking profiles
        if tracking_profiles and player_a and player_b:
            corr = PropCorrelationSignal.get_player_level_correlation(
                sport, player_a, player_b, market_a, market_b, tracking_profiles
            )
            if corr != 0.0:
                return corr, CorrelationType.SAME_TEAM_OFFENSE
        
        # 2. QB-WR-Team correlations for NFL
        if sport == "americanfootball_nfl" and tracking_profiles:
            # Identify QB and WRs
            qb_player = None
            wr_players = []
            
            # Check if pick_a is QB and pick_b is WR
            is_qb_a = "pass" in market_a
            is_wr_b = "receiv" in market_b
            is_qb_b = "pass" in market_b
            is_wr_a = "receiv" in market_a
            
            if is_qb_a and is_wr_b:
                qb_player = player_a
                wr_players = [player_b]
            elif is_qb_b and is_wr_a:
                qb_player = player_b
                wr_players = [player_a]
            
            if qb_player and wr_players:
                qb_wr_corrs = PropCorrelationSignal.get_qb_wr_team_correlation(
                    sport, qb_player, wr_players, regime, tracking_profiles
                )
                # Find the relevant correlation
                key1 = f"qb_pass_yds <-> {wr_players[0]}_rec_yards"
                key2 = f"qb_pass_yds <-> {wr_players[0]}_rec_yds"
                if key1 in qb_wr_corrs:
                    return qb_wr_corrs[key1], CorrelationType.SAME_TEAM_OFFENSE
                if key2 in qb_wr_corrs:
                    return qb_wr_corrs[key2], CorrelationType.SAME_TEAM_OFFENSE
        
        # 3. Game total correlations with regime
        if "total" in market_a.lower() or "total" in market_b.lower():
            total_market = market_a if "total" in market_a.lower() else market_b
            prop_market = market_b if "total" in market_a.lower() else market_a
            
            corr = PropCorrelationSignal.get_correlation(sport, prop_market, total_market, regime)
            if corr != 0.0:
                return corr, CorrelationType.GAME_TOTAL
        
        # 4. Base regime-conditional correlation
        corr = PropCorrelationSignal.get_correlation(sport, market_a, market_b, regime)
        if corr != 0.0:
            return corr, CorrelationType.PACE_RELATED
        
        # 5. Fallback to heuristic
        return self._heuristic_correlation(pick_a, pick_b)
    
    def _get_cache_key(self, pick_a: 'Pick', pick_b: 'Pick') -> str:
        """Generate cache key for correlation."""
        key_a = f"{pick_a.event_id}:{pick_a.market.key}:{pick_a.side}:{pick_a.metadata.get('player','')}"
        key_b = f"{pick_b.event_id}:{pick_b.market.key}:{pick_b.side}:{pick_b.metadata.get('player','')}"
        return f"{min(key_a, key_b)}:{max(key_a, key_b)}"
    
    async def _update_correlations(self) -> None:
        """Periodic correlation updates from historical data."""
        # In production: update from PBP data
        pass
    
    async def get_correlations_for_event(self, event_id: str) -> Optional[CorrelatedPropGroup]:
        """Get cached correlations for an event."""
        return self._correlation_groups.get(event_id)
    
    async def get_correlation(self, prop_a: str, prop_b: str, event_id: str) -> Optional[float]:
        """Get correlation between two specific props."""
        group = self._correlation_groups.get(event_id)
        if not group:
            return None
        
        return group.correlations.get((prop_a, prop_b)) or group.correlations.get((prop_b, prop_a))
    
    def _pick_to_dict(self, pick: 'Pick') -> Dict:
        return {
            "event_id": pick.event_id,
            "sport": pick.sport,
            "market": {
                "key": pick.market.key,
                "type": pick.market.type.value,
                "sport": pick.market.sport,
                "line": pick.market.line,
            },
            "side": pick.side,
            "line": pick.line,
            "price": pick.price,
            "book": pick.book,
            "edge": pick.edge,
            "confidence": pick.confidence,
            "kelly_units": pick.kelly_units,
            "bet_type": pick.bet_type.value,
            "metadata": pick.metadata,
        }
    
    def _dict_to_pick(self, data: Dict) -> 'Pick':
        from ..domain.models import Pick, Market, MarketType, BetType
        
        market_data = data.get("market", {})
        if isinstance(market_data, str):
            market_data = {"key": market_data}
        market = Market(
            key=market_data.get("key", ""),
            type=MarketType(market_data.get("type", "spreads")),
            sport=market_data.get("sport", ""),
            line=market_data.get("line"),
        )
        
        return Pick(
            event_id=data.get("event_id", ""),
            sport=data.get("sport", ""),
            market=market,
            side=data.get("side", ""),
            line=data.get("line", 0),
            price=data.get("price", -110),
            book=data.get("book", ""),
            edge=data.get("edge", 0),
            confidence=data.get("confidence", 0.55),
            kelly_units=data.get("kelly_units", 1.0),
            bet_type=BetType(data.get("bet_type", "spread")),
            metadata=data.get("metadata", {}),
        )


async def create_prop_correlation_engine(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    pc_config: Dict = None
) -> 'PropCorrelationEngineAgent':
    """Create and start Prop Correlation Engine."""
    if config is None:
        config = AgentConfig(
            name="PropCorrelationEngine",
            interval_seconds=300,
            config={"prop_correlation": pc_config or {}}
        )
    
    agent = PropCorrelationEngineAgent(config, event_bus)
    await agent.start()
    return agent