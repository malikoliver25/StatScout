"""
VoidRulesAgent & LateSwapAgent - Handle void/grading rules and late lineup changes.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import json

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class VoidConditionType(str, Enum):
    """Types of void conditions."""
    NO_PLAY = "no_play"           # Player didn't play at all
    NO_SNAP = "no_snap"           # Player took zero snaps
    DID_NOT_START = "did_not_start"  # Player was not in starting lineup
    DELAYED_48H = "delayed_48h"   # Game delayed > 48 hours
    DELAYED_36H = "delayed_36h"   # Game delayed > 36 hours
    SUSPENDED_36H = "suspended_36h"  # Game suspended > 36 hours
    POSTPONED = "postponed"       # Game postponed
    OVERTIME_RULE = "overtime_rule"  # Overtime-specific rules


class VoidType(str, Enum):
    """How the bet is resolved."""
    VOID = "void"      # Full refund, bet cancelled
    PUSH = "push"      # Refund, counts as push
    STAND = "stand"    # Bet stands as-is


class RescheduleStatus(str, Enum):
    """Game reschedule status."""
    WITHIN_WINDOW = "within_window"
    OUTSIDE_WINDOW = "outside_window"
    NOT_RESCHEDULED = "not_rescheduled"


@dataclass
class VoidRule:
    """A void/grading rule for a sport/market/book combination."""
    sport: str
    market: str
    book: str
    void_condition: str
    void_type: str
    reschedule_window_hours: Optional[int] = None
    notes: Optional[str] = None
    active: bool = True


@dataclass
class LateSwapAlert:
    """Alert for late lineup changes."""
    player_id: str
    player_name: str
    team: str
    sport: str
    market: str
    event_id: str
    change_type: str  # 'scratch', 'lineup_change', 'weather_delay', 'injury_update'
    severity: str     # 'low', 'medium', 'high', 'critical'
    old_line: Optional[float] = None
    new_line: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GameStatus:
    """Current game status for void/late-swap tracking."""
    event_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: datetime
    status: str  # 'scheduled', 'live', 'suspended', 'postponed', 'final'
    last_update: datetime
    weather_delay: bool = False
    delay_start: Optional[datetime] = None
    rescheduled_time: Optional[datetime] = None


class VoidRulesAgent(BaseAgent):
    """
    Manages sport/book-specific void and grading rules.
    
    Responsibilities:
    - Load and cache void rules from database
    - Determine void/push/stand resolution for bets based on conditions
    - Handle postponed/suspended game logic with reschedule windows
    - Provide void rules lookup for other agents
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._void_rules: Dict[str, List[VoidRule]] = {}  # sport -> rules
        self._cache_loaded = False
        self._last_refresh = None
        
    async def _on_start(self) -> None:
        """Initialize and load void rules."""
        await self._load_void_rules()
        self._cache_loaded = True
        self._last_refresh = datetime.utcnow()
        
        if self.event_bus:
            self.event_bus.subscribe("game_status", self._on_game_status)
            self.event_bus.subscribe("schedule_update", self._on_schedule_update)
            self.event_bus.subscribe("void_check_needed", self._on_void_check_needed)
        
        print("[VoidRulesAgent] Started with void rules loaded")
        
    async def _load_void_rules(self) -> None:
        """Load void rules from database."""
        db = dbmod.connect()
        try:
            rows = db.execute("""
                SELECT sport, market, book, void_condition, void_type,
                       reschedule_window_hours, notes
                FROM void_rules
                WHERE active = 1
            """).fetchall()
            
            self._void_rules = {}
            for row in rows:
                rule = VoidRule(
                    sport=row[0],
                    market=row[1],
                    book=row[2],
                    void_condition=row[3],
                    void_type=row[4],
                    reschedule_window_hours=row[5],
                    notes=row[6]
                )
                key = f"{row[0]}:{row[1]}:{row[2]}"
                if key not in self._void_rules:
                    self._void_rules[key] = []
                self._void_rules[key].append(rule)
                
            print(f"[VoidRulesAgent] Loaded {len(rows)} void rules")
        except Exception as e:
            print(f"[VoidRulesAgent] Error loading void rules: {e}")
            # Initialize with defaults if DB empty
            self._initialize_defaults()
        finally:
            db.close()
            
    def _initialize_defaults(self) -> None:
        """Initialize with default void rules if DB is empty."""
        defaults = [
            # NFL Player Props
            ("americanfootball_nfl", "player_props", "pinnacle", "no_play", "void"),
            ("americanfootball_nfl", "player_props", "draftkings", "no_play", "void"),
            ("americanfootball_nfl", "player_props", "fanduel", "no_snap", "void"),
            ("americanfootball_nfl", "player_props", "betmgm", "did_not_start", "void"),
            ("americanfootball_nfl", "player_props", "caesars", "no_play", "void"),
            
            # NFL Spread/Total
            ("americanfootball_nfl", "spread", "pinnacle", "postponed", "void"),
            ("americanfootball_nfl", "spread", "pinnacle", "delayed_48h", "void"),
            ("americanfootball_nfl", "total", "pinnacle", "postponed", "void"),
            ("americanfootball_nfl", "total", "pinnacle", "delayed_48h", "void"),
            
            # NBA Player Props
            ("basketball_nba", "player_props", "pinnacle", "no_play", "void"),
            ("basketball_nba", "player_props", "draftkings", "no_play", "void"),
            ("basketball_nba", "player_props", "fanduel", "did_not_start", "void"),
            
            # MLB Player Props
            ("baseball_mlb", "player_props", "pinnacle", "did_not_start", "void"),
            ("baseball_mlb", "player_props", "draftkings", "no_play", "void"),
            
            # NHL Player Props
            ("icehockey_nhl", "player_props", "pinnacle", "did_not_start", "void"),
            
            # Soccer
            ("soccer", "player_props", "pinnacle", "did_not_start", "void"),
            
            # Weather delays
            ("americanfootball_nfl", "spread", "pinnacle", "weather_delay", "void"),
            ("americanfootball_nfl", "total", "pinnacle", "weather_delay", "void"),
        ]
        
        self._void_rules = {}
        for sport, market, book, condition, vtype in defaults:
            rule = VoidRule(
                sport=sport,
                market=market,
                book=book,
                void_condition=condition,
                void_type=vtype
            )
            key = f"{sport}:{market}:{book}"
            if key not in self._void_rules:
                self._void_rules[key] = []
            self._void_rules[key].append(rule)
            
    def get_void_type(self, sport: str, market: str, book: str, 
                      void_condition: str) -> Optional[VoidType]:
        """Get void type for a specific condition."""
        key = f"{sport}:{market}:{book}"
        rules = self._void_rules.get(key, [])
        for rule in rules:
            if rule.void_condition == void_condition:
                return VoidType(rule.void_type)
        return None
        
    def get_reschedule_window(self, sport: str, market: str, book: str, 
                              void_condition: str) -> Optional[int]:
        """Get reschedule window in hours for a condition."""
        key = f"{sport}:{market}:{book}"
        rules = self._void_rules.get(key, [])
        for rule in rules:
            if rule.void_condition == void_condition:
                return rule.reschedule_window_hours
        return None
        
    def get_applicable_rules(self, sport: str, market: str, book: str) -> List[VoidRule]:
        """Get all applicable rules for a sport/market/book."""
        key = f"{sport}:{market}:{book}"
        return self._void_rules.get(key, [])
        
    def determine_void_type(self, sport: str, market: str, book: str,
                            conditions: List[str]) -> Tuple[Optional[VoidType], Optional[str]]:
        """Determine void type based on multiple conditions."""
        for condition in conditions:
            vt = self.get_void_type(sport, market, book, condition)
            if vt:
                return vt, condition
        return None, None
        
    async def _on_game_status(self, event: Event) -> None:
        """Handle game status updates (postponed, suspended, etc.)."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        status = data.get("status")
        
        if status in ["postponed", "suspended", "delayed"]:
            # Check if any bets need voiding
            await self._check_void_bets(event_id, sport, status)
            
    async def _check_void_bets(self, event_id: str, sport: str, status: str) -> None:
        """Check if bets on this event need to be voided."""
        # This would query picks/prop_picks for this event and apply void rules
        # For now, emit event for other agents to handle
        await self._emit_event("void_check_needed", {
            "event_id": event_id,
            "sport": sport,
            "status": status,
            "void_conditions": [status]
        })
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[VoidRulesAgent] Stopped")
        
    async def _run_once(self) -> None:
        """Periodic refresh of void rules."""
        await self._load_void_rules()
    
    async def _on_void_check_needed(self, event: Event) -> None:
        """Handle void check requests from other agents."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        status = data.get("status")
        void_conditions = data.get("void_conditions", [])
        
        if not event_id or not sport:
            return
            
        # Apply void rules and emit results
        # This would query picks/prop_picks and apply void rules
        # For now, emit result
        await self._emit_event("void_check_result", {
            "event_id": event_id,
            "sport": sport,
            "status": status,
            "void_conditions": void_conditions,
            "void_type": "void"  # would be determined by rules
        })
    
    async def _on_schedule_update(self, event: Event) -> None:
        """Handle schedule changes (postponed, rescheduled)."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        home_team = data.get("home_team")
        away_team = data.get("away_team")
        commence_time = data.get("commence_time")
        status = data.get("status")
        
        if not event_id or not sport:
            return
            
        if event_id not in self._game_status:
            self._game_status[event_id] = GameStatus(
                event_id=event_id,
                sport=sport,
                home_team=home_team or "",
                away_team=away_team or "",
                commence_time=datetime.fromisoformat(commence_time) if commence_time else datetime.utcnow(),
                status=status or "scheduled",
                last_update=datetime.utcnow()
            )
        else:
            gs = self._game_status[event_id]
            gs.status = status
            gs.last_update = datetime.utcnow()
            if commence_time:
                gs.commence_time = datetime.fromisoformat(commence_time)


class LateSwapAgent(BaseAgent):
    """
    Handles late lineup changes, scratches, weather delays, and injury updates.
    
    Responsibilities:
    - Monitor injury reports for late scratches
    - Detect late lineup changes
    - Handle weather delays with market repricing
    - Emit alerts for late-swap opportunities
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._game_status: Dict[str, GameStatus] = {}
        self._injury_cache: Dict[str, List[Dict]] = {}
        self._last_injury_check = {}
        
    async def _on_start(self) -> None:
        """Initialize late swap monitoring."""
        if self.event_bus:
            self.event_bus.subscribe("injury_report", self._on_injury_report)
            self.event_bus.subscribe("weather_update", self._on_weather_update)
            self.event_bus.subscribe("schedule_update", self._on_schedule_update)
            self.event_bus.subscribe("odds_update", self._on_odds_update)
        
        print("[LateSwapAgent] Started monitoring for late swaps")
        
    async def _on_injury_report(self, event: Event) -> None:
        """Handle incoming injury reports."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        injuries = data.get("injuries", [])
        
        if not injuries:
            return
            
        # Check for late scratches (Out status close to game time)
        now = datetime.utcnow()
        for injury in injuries:
            status = injury.get("status", "").lower()
            player_name = injury.get("player_name", "")
            player_id = injury.get("player_id", "")
            team = injury.get("team", "")
            
            if status in ["out", "inactive"]:
                # Check if this is a late scratch (within 4 hours of game)
                game_time = self._get_game_time(event_id)
                if game_time:
                    hours_to_game = (game_time - now).total_seconds() / 3600
                    if hours_to_game < 4:
                        severity = "critical" if hours_to_game < 1 else "high"
                        await self._emit_late_swap_alert(LateSwapAlert(
                            player_id=player_id,
                            player_name=player_name,
                            team=team,
                            sport=sport,
                            market="player_props",
                            event_id=event_id,
                            change_type="scratch",
                            severity=severity,
                            metadata={
                                "hours_to_game": round(hours_to_game, 1),
                                "status": status,
                                "injury_type": injury.get("injury_type", "")
                            }
                        ))
                        
    async def _on_weather_update(self, event: Event) -> None:
        """Handle weather updates that may cause delays."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        weather = data.get("weather", {})
        
        if not weather:
            return
            
        # Check for severe weather that could cause delays
        wind_mph = weather.get("wind_mph", 0)
        precip = weather.get("precipitation", 0)
        condition = weather.get("condition", "").lower()
        
        severe = (wind_mph > 30 or precip > 0.5 or 
                  condition in ["thunderstorm", "snowstorm", "blizzard"])
        
        if severe and event_id in self._game_status:
            game_status = self._game_status[event_id]
            if not game_status.weather_delay:
                game_status.weather_delay = True
                game_status.delay_start = datetime.utcnow()
                
                await self._emit_late_swap_alert(LateSwapAlert(
                    player_id="",
                    player_name="Weather Delay",
                    team="",
                    sport=sport,
                    market="all",
                    event_id=event_id,
                    change_type="weather_delay",
                    severity="high",
                    metadata={
                        "wind_mph": wind_mph,
                        "precipitation": precip,
                        "condition": condition
                    }
                ))
                
    def _get_game_time(self, event_id: str) -> Optional[datetime]:
        """Get scheduled game time for an event."""
        if event_id in self._game_status:
            return self._game_status[event_id].commence_time
        return None
        
    async def _emit_late_swap_alert(self, alert: LateSwapAlert) -> None:
        """Emit late swap alert event."""
        await self._emit_event("late_swap_alert", {
            "player_id": alert.player_id,
            "player_name": alert.player_name,
            "team": alert.team,
            "sport": alert.sport,
            "market": alert.market,
            "event_id": alert.event_id,
            "change_type": alert.change_type,
            "severity": alert.severity,
            "old_line": alert.old_line,
            "new_line": alert.new_line,
            "timestamp": alert.timestamp.isoformat(),
            "metadata": alert.metadata
        })
        
    async def _on_schedule_update(self, event: Event) -> None:
        """Handle schedule changes (postponed, rescheduled)."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        home_team = data.get("home_team")
        away_team = data.get("away_team")
        commence_time = data.get("commence_time")
        status = data.get("status")
        
        if not event_id or not sport:
            return
            
        if event_id not in self._game_status:
            self._game_status[event_id] = GameStatus(
                event_id=event_id,
                sport=sport,
                home_team=home_team or "",
                away_team=away_team or "",
                commence_time=datetime.fromisoformat(commence_time) if commence_time else datetime.utcnow(),
                status=status or "scheduled",
                last_update=datetime.utcnow()
            )
        else:
            gs = self._game_status[event_id]
            gs.status = status
            gs.last_update = datetime.utcnow()
            if commence_time:
                gs.commence_time = datetime.fromisoformat(commence_time)
                
    async def _on_odds_update(self, event: Event) -> None:
        """Monitor odds for significant late moves indicating late swaps."""
        data = event.data
        event_id = data.get("event_id")
        sport = data.get("sport")
        market = data.get("market")
        price = data.get("price")
        point = data.get("point")
        book = data.get("book")
        
        if not event_id or not sport or not market:
            return
            
        # Track significant line moves that could indicate late info
        # This is a simplified check - in production would track move history
        if event_id in self._game_status:
            # Could compare with opening line here
            pass
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[LateSwapAgent] Stopped")
        
    async def _run_once(self) -> None:
        """Periodic check for late swaps."""
        pass


async def create_void_rules_agent(config: AgentConfig = None, event_bus: EventBus = None) -> VoidRulesAgent:
    """Create and start VoidRulesAgent."""
    agent = VoidRulesAgent(config or AgentConfig(
        name="VoidRulesAgent",
        interval_seconds=3600,  # Refresh rules hourly
        config={}
    ), event_bus)
    await agent.start()
    return agent


async def create_late_swap_agent(config: AgentConfig = None, event_bus: EventBus = None) -> LateSwapAgent:
    """Create and start LateSwapAgent."""
    agent = LateSwapAgent(config or AgentConfig(
        name="LateSwapAgent",
        interval_seconds=60,  # Check frequently for late swaps
        config={}
    ), event_bus)
    await agent.start()
    return agent