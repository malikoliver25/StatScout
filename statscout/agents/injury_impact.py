"""
InjuryImpactAgent - Quantifies injury impact using EPA/delta and advanced metrics.
Uses nflverse EPA data, player tracking metrics, and position-specific models
to quantify the true impact of injuries on team and player performance.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import json
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class InjurySeverity(str, Enum):
    OUT = "out"
    QUESTIONABLE = "questionable"
    DOUBTFUL = "doubtful"
    LIMITED = "limited"
    FULL = "full"
    IR = "ir"  # Injured Reserve
    PUP = "pup"  # Physically Unable to Perform


class ImpactDirection(str, Enum):
    NEGATIVE = "negative"  # Team disadvantaged
    POSITIVE = "positive"  # Team advantaged (e.g., backup opportunity)
    NEUTRAL = "neutral"


@dataclass
class InjuryImpact:
    """Quantified impact of a single injury."""
    player_id: str
    player_name: str
    team: str
    sport: str
    position: str
    severity: InjurySeverity
    injury_type: Optional[str] = None
    body_part: Optional[str] = None
    expected_return: Optional[str] = None
    
    # Quantified impacts
    team_epa_impact: float = 0.0  # Expected EPA impact on team
    team_total_impact: float = 0.0  # Impact on team total
    team_spread_impact: float = 0.0  # Impact on spread
    player_prop_impacts: Dict[str, float] = field(default_factory=dict)  # market -> impact
    replacement_level_impact: float = 0.0  # Difference from replacement
    
    # Confidence
    confidence: float = 0.5
    model_version: str = "1.0"
    computed_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TeamInjuryReport:
    """Complete injury report for a team."""
    team: str
    sport: str
    injuries: List[InjuryImpact]
    net_team_epa_impact: float = 0.0
    net_team_total_impact: float = 0.0
    net_spread_impact: float = 0.0
    key_losses: List[str] = field(default_factory=list)
    position_groups_affected: List[str] = field(default_factory=list)


class InjuryImpactAgent(BaseAgent):
    """
    Quantifies injury impact using EPA/delta and advanced metrics.
    
    Responsibilities:
    - Parse injury reports and quantify impact using EPA models
    - Position-specific impact models (QB, RB, WR, OL, DB, etc.)
    - Replacement-level analysis (what does backup provide?)
    - Team-level aggregation of injury impacts
    - Integration with EPA data from nflverse
    - Real-time updates as injury reports change
    - Publish impacts for Kelly sizing and signal generation
    """
    
    # NFL Position-specific EPA impact models (based on nflverse research)
    NFL_POSITION_EPA_IMPACTS = {
        "QB": {
            "out": {
                "team_epa": -0.12,  # EPA per play impact
                "team_total": -4.5,
                "spread": -3.5,
                "pass_yards": -45,
                "pass_tds": -0.5,
                "replacement_drop": -0.45  # EPA drop vs replacement
            },
            "doubtful": {"team_epa": -0.08, "team_total": -3.0, "spread": -2.5, "replacement_drop": -0.30},
            "questionable": {"team_epa": -0.04, "team_total": -1.5, "spread": -1.0, "replacement_drop": -0.15},
            "limited": {"team_epa": -0.02, "team_total": -0.5, "spread": -0.5, "replacement_drop": -0.05},
        },
        "RB": {
            "out": {"team_epa": -0.03, "team_total": -1.5, "spread": -1.0, "replacement_drop": -0.12},
            "doubtful": {"team_epa": -0.02, "team_total": -1.0, "spread": -0.7, "replacement_drop": -0.08},
            "questionable": {"team_epa": -0.01, "team_total": -0.5, "spread": -0.3, "replacement_drop": -0.04},
        },
        "WR": {
            "out": {"team_epa": -0.025, "team_total": -1.2, "spread": -0.8, "replacement_drop": -0.10},
            "doubtful": {"team_epa": -0.015, "team_total": -0.8, "spread": -0.5, "replacement_drop": -0.06},
            "questionable": {"team_epa": -0.008, "team_total": -0.4, "spread": -0.2, "replacement_drop": -0.03},
        },
        "TE": {
            "out": {"team_epa": -0.015, "team_total": -0.8, "spread": -0.5, "replacement_drop": -0.07},
            "doubtful": {"team_epa": -0.01, "team_total": -0.5, "spread": -0.3, "replacement_drop": -0.04},
            "questionable": {"team_epa": -0.005, "team_total": -0.2, "spread": -0.1, "replacement_drop": -0.02},
        },
        "LT": {
            "out": {"team_epa": -0.04, "team_total": -2.0, "spread": -1.5, "replacement_drop": -0.18},
            "doubtful": {"team_epa": -0.025, "team_total": -1.2, "spread": -1.0, "replacement_drop": -0.10},
            "questionable": {"team_epa": -0.012, "team_total": -0.6, "spread": -0.5, "replacement_drop": -0.05},
        },
        "LG": {
            "out": {"team_epa": -0.02, "team_total": -1.0, "spread": -0.8, "replacement_drop": -0.10},
            "doubtful": {"team_epa": -0.012, "team_total": -0.6, "spread": -0.4, "replacement_drop": -0.06},
            "questionable": {"team_epa": -0.006, "team_total": -0.3, "spread": -0.2, "replacement_drop": -0.02},
        },
        "C": {
            "out": {"team_epa": -0.025, "team_total": -1.2, "spread": -1.0, "replacement_drop": -0.12},
            "doubtful": {"team_epa": -0.015, "team_total": -0.7, "spread": -0.6, "replacement_drop": -0.07},
            "questionable": {"team_epa": -0.008, "team_total": -0.4, "spread": -0.3, "replacement_drop": -0.03},
        },
        "RG": {
            "out": {"team_epa": -0.02, "team_total": -1.0, "spread": -0.8, "replacement_drop": -0.10},
            "doubtful": {"team_epa": -0.012, "team_total": -0.6, "spread": -0.4, "replacement_drop": -0.06},
            "questionable": {"team_epa": -0.006, "team_total": -0.3, "spread": -0.2, "replacement_drop": -0.02},
        },
        "RT": {
            "out": {"team_epa": -0.025, "team_total": -1.2, "spread": -1.0, "replacement_drop": -0.12},
            "doubtful": {"team_epa": -0.015, "team_total": -0.7, "spread": -0.6, "replacement_drop": -0.07},
            "questionable": {"team_epa": -0.008, "team_total": -0.4, "spread": -0.3, "replacement_drop": -0.03},
        },
        "EDGE": {
            "out": {"team_epa": -0.02, "team_total": -1.0, "spread": -0.8, "replacement_drop": -0.10},
            "doubtful": {"team_epa": -0.012, "team_total": -0.6, "spread": -0.5, "replacement_drop": -0.06},
            "questionable": {"team_epa": -0.006, "team_total": -0.3, "spread": -0.2, "replacement_drop": -0.02},
        },
        "DT": {
            "out": {"team_epa": -0.015, "team_total": -0.8, "spread": -0.6, "replacement_drop": -0.07},
            "doubtful": {"team_epa": -0.01, "team_total": -0.5, "spread": -0.4, "replacement_drop": -0.04},
            "questionable": {"team_epa": -0.005, "team_total": -0.2, "spread": -0.1, "replacement_drop": -0.02},
        },
        "LB": {
            "out": {"team_epa": -0.018, "team_total": -0.9, "spread": -0.7, "replacement_drop": -0.08},
            "doubtful": {"team_epa": -0.01, "team_total": -0.5, "spread": -0.4, "replacement_drop": -0.04},
            "questionable": {"team_epa": -0.005, "team_total": -0.2, "spread": -0.1, "replacement_drop": -0.02},
        },
        "CB": {
            "out": {"team_epa": -0.015, "team_total": -0.8, "spread": -0.6, "replacement_drop": -0.07},
            "doubtful": {"team_epa": -0.01, "team_total": -0.5, "spread": -0.3, "replacement_drop": -0.04},
            "questionable": {"team_epa": -0.005, "team_total": -0.2, "spread": -0.1, "replacement_drop": -0.02},
        },
        "S": {
            "out": {"team_epa": -0.012, "team_total": -0.7, "spread": -0.5, "replacement_drop": -0.06},
            "doubtful": {"team_epa": -0.008, "team_total": -0.4, "spread": -0.3, "replacement_drop": -0.03},
            "questionable": {"team_epa": -0.004, "team_total": -0.2, "spread": -0.1, "replacement_drop": -0.01},
        },
    }
    
    # NBA Position impacts (points per game)
    NBA_POSITION_IMPACTS = {
        "PG": {"out": {"points": -4.5, "assists": -2.5, "team_ortg": -2.0}},
        "SG": {"out": {"points": -4.0, "threes": -1.0}},
        "SF": {"out": {"points": -3.0, "rebounds": -1.0}},
        "PF": {"out": {"rebounds": -2.5, "points": -2.0}},
        "C": {"out": {"rebounds": -3.0, "blocks": -0.8, "def_rtg": +2.0}},
    }
    
    # MLB Position impacts
    MLB_POSITION_IMPACTS = {
        "SP": {"out": {"ip": -2.5, "era": +0.6, "whip": +0.15, "k_rate": -0.05}},
        "RP": {"out": {"era": +0.4, "saves": -0.4}},
        "C": {"out": {"framing_runs": +0.15, "cs_pct": -0.05}},
        "1B": {"out": {"woba": -0.025, "hr": -0.15}},
        "2B": {"out": {"woba": -0.02, "sb": -0.1}},
        "3B": {"out": {"woba": -0.02, "def_runs": -0.1}},
        "SS": {"out": {"woba": -0.02, "def_runs": -0.15}},
        "OF": {"out": {"woba": -0.015, "def_runs": -0.08}},
    }
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self._db = None
        self._epa_cache: Dict[str, float] = {}
        self._injury_cache: Dict[str, List[Dict]] = {}
        
    async def _on_start(self) -> None:
        """Initialize injury impact agent."""
        self._db = dbmod.connect()
        await self._load_epa_baselines()
        
        if self.event_bus:
            self.event_bus.subscribe("injury_report", self._on_injury_report)
            self.event_bus.subscribe("roster_change", self._on_roster_change)
            self.event_bus.subscribe("injury_impact.query", self._on_impact_query)
            
        print("[InjuryImpactAgent] Started with EPA-based injury quantification")
    
    async def _load_epa_baselines(self) -> None:
        """Load EPA baselines from database."""
        self._db = dbmod.connect()
        # Load team EPA baselines from player_tracking_profiles
        rows = self._db.execute("""
            SELECT team, json_extract(metrics_json, '$.epa_per_play') as epa
            FROM player_tracking_profiles
            WHERE sport = 'americanfootball_nfl' AND position = 'QB'
        """).fetchall()
        
        for row in rows:
            if row["epa"]:
                self._epa_cache[row["team"]] = row["epa"]
                
        print(f"[InjuryImpactAgent] Loaded EPA baselines for {len(self._epa_cache)} teams")
        
    async def _on_stop(self) -> None:
        pass
    
    async def _run_once(self) -> None:
        """Periodic refresh of injury data."""
        await self._refresh_injury_cache()
        
    async def _refresh_injury_cache(self) -> None:
        """Refresh injury data from database."""
        self._db = dbmod.connect()
        rows = self._db.execute("""
            SELECT player_name, team, sport, status, injury_type, body_part,
                   expected_return, updated_at
            FROM injuries
            WHERE updated_at >= date('now', '-7 days')
        """).fetchall()
        
        self._injury_cache = {}
        for row in rows:
            team = row["team"]
            if team not in self._injury_cache:
                self._injury_cache[team] = []
            self._injury_cache[team].append(dict(row))
            
    async def _on_injury_report(self, event: Event) -> None:
        """Process incoming injury report."""
        data = event.data
        injuries = data.get("injuries", [])
        
        if not injuries:
            return
            
        # Process each injury
        for injury in injuries:
            impact = await self._quantify_injury(injury)
            if impact:
                await self.event_bus.publish("injury.impact_computed", {
                    "impact": impact,
                    "event_id": injury.get("event_id"),
                    "game_id": injury.get("game_id")
                })
                
    async def _on_roster_change(self, event: Event) -> None:
        """Handle roster changes (IR moves, activations)."""
        data = event.data
        player_id = data.get("player_id")
        team = data.get("team")
        change_type = data.get("change_type")  # ir, activate, waive, sign
        
        if not player_id or not team:
            return
            
        # Re-quantify team impact
        await self._recompute_team_impact(team)
        
    async def _on_impact_query(self, event: Event) -> None:
        """Handle query for injury impact on specific game."""
        data = event.data
        game_id = data.get("game_id")
        team = data.get("team")
        
        if not game_id:
            return
            
        impact = await self.get_game_impact(game_id, team)
        
        await self.event_bus.publish("injury_impact.response", {
            "game_id": game_id,
            "team": team,
            "impact": impact
        })
        
    async def _quantify_injury(self, injury: Dict) -> Optional[Dict]:
        """Quantify a single injury's impact."""
        player_name = injury.get("player_name")
        team = injury.get("team")
        sport = injury.get("sport", "americanfootball_nfl")
        status = injury.get("status", "").lower()
        position = injury.get("position", "")
        injury_type = injury.get("injury_type", "")
        body_part = injury.get("body_part", "")
        expected_return = injury.get("expected_return")
        
        if not player_name or not team or not position:
            return None
            
        # Map status to severity
        severity_map = {
            "out": InjurySeverity.OUT,
            "ir": InjurySeverity.IR,
            "pup": InjurySeverity.PUP,
            "doubtful": InjurySeverity.DOUBTFUL,
            "questionable": InjurySeverity.QUESTIONABLE,
            "limited": InjurySeverity.LIMITED,
            "full": InjurySeverity.FULL,
        }
        
        severity = InjurySeverity.OUT
        for key, sev in severity_map.items():
            if key in status:
                severity = sev
                break
                
        # Get position-specific impact model
        if sport == "americanfootball_nfl":
            impacts = self.NFL_POSITION_IMPACTS.get(position, {})
        elif sport == "basketball_nba":
            impacts = self.NBA_POSITION_IMPACTS.get(position, {})
        elif sport == "baseball_mlb":
            impacts = self.MLB_POSITION_IMPACTS.get(position, {})
        else:
            impacts = {}
            
        severity_impacts = impacts.get(severity.value, {})
        
        # Get team EPA baseline
        team_epa = self._epa_cache.get(team, 0.0)
        
        # Calculate impacts
        team_epa_impact = severity_impacts.get("team_epa", 0.0)
        team_total_impact = severity_impacts.get("team_total", 0.0)
        spread_impact = severity_impacts.get("spread", 0.0)
        replacement_drop = severity_impacts.get("replacement_drop", 0.0)
        
        # Adjust for team strength (better teams have better backups)
        team_strength = self._get_team_strength_factor(team)
        adjusted_drop = replacement_drop * team_strength
        
        # Player prop impacts (simplified)
        player_prop_impacts = self._calculate_prop_impacts(position, severity)
        
        return {
            "player_name": player_name,
            "team": team,
            "position": position,
            "severity": severity.value,
            "injury_type": injury_type,
            "body_part": "",
            "team_epa_impact": team_epa_impact,
            "team_total_impact": team_total_impact,
            "spread_impact": spread_impact,
            "replacement_drop": adjusted_drop,
            "player_prop_impacts": player_prop_impacts,
            "confidence": self._calculate_confidence(severity, position),
            "expected_return": expected_return,
            "computed_at": datetime.utcnow().isoformat()
        }
        
    def _get_team_strength_factor(self, team: str) -> float:
        """Get team depth factor (0.8-1.2). Better teams have better backups."""
        # Simplified: could use win%, roster depth, cap space
        strong_teams = {"KC", "BUF", "BAL", "SF", "DAL", "PHI", "MIA", "DET"}
        weak_teams = {"CAR", "ARI", "NYG", "WAS", "TEN", "NE", "LV", "CIN"}
        
        if team in strong_teams:
            return 0.85  # Better backups, less drop
        elif team in weak_teams:
            return 1.15  # Worse backups, bigger drop
        return 1.0
        
    def _calculate_prop_impacts(self, position: str, severity: InjurySeverity) -> Dict[str, float]:
        """Calculate player prop market impacts."""
        impacts = {}
        
        if position == "QB":
            if severity == InjurySeverity.OUT:
                impacts = {"pass_yards": -45, "pass_tds": -0.5, "rush_yards": -10}
            elif severity == InjurySeverity.QUESTIONABLE:
                impacts = {"pass_yards": -15, "pass_tds": -0.15}
        elif position == "RB":
            if severity == InjurySeverity.OUT:
                impacts = {"rush_yards": -25, "rush_tds": -0.2, "rec_yards": -10}
            elif severity == InjurySeverity.QUESTIONABLE:
                impacts = {"rush_yards": -10, "rush_tds": -0.08}
        elif position in ["WR", "TE"]:
            if severity == InjurySeverity.OUT:
                impacts = {"rec_yards": -20, "rec_tds": -0.15, "receptions": -1.5}
            elif severity == InjurySeverity.QUESTIONABLE:
                impacts = {"rec_yards": -8, "rec_tds": -0.05}
                
        return impacts
        
    def _calculate_confidence(self, severity: InjurySeverity, position: str) -> float:
        """Calculate confidence in impact estimate."""
        base = {
            InjurySeverity.OUT: 0.85,
            InjurySeverity.IR: 0.95,
            InjurySeverity.DOUBTFUL: 0.75,
            InjurySeverity.QUESTIONABLE: 0.60,
            InjurySeverity.LIMITED: 0.45,
            InjurySeverity.FULL: 0.30,
        }.get(severity, 0.5)
        
        # Higher confidence for skill positions (more data)
        skill_positions = {"QB", "RB", "WR", "TE", "SP", "PG", "C"}
        if position in skill_positions:
            base += 0.05
            
        return min(0.95, base)
        
    async def _recompute_team_impact(self, team: str) -> None:
        """Recompute total injury impact for a team."""
        if team not in self._injury_cache:
            return
            
        injuries = self._injury_cache[team]
        total_epa = 0.0
        total_spread = 0.0
        total_total = 0.0
        
        for injury in injuries:
            impact = await self._quantify_injury(injury)
            if impact:
                total_epa += impact.get("team_epa_impact", 0)
                total_spread += impact.get("spread_impact", 0)
                total_total += impact.get("team_total_impact", 0)
                
        await self.event_bus.publish("team.injury_impact_updated", {
            "team": team,
            "net_epa_impact": total_epa,
            "net_spread_impact": total_spread,
            "net_total_impact": total_total,
            "injury_count": len(injuries)
        })
        
    async def get_game_impact(self, game_id: str, team: str = None) -> Optional[Dict]:
        """Get injury impact for a specific game."""
        if not self._db:
            self._db = dbmod.connect()
            
        # Get teams in game
        game = self._db.execute("""
            SELECT home_team, away_team, sport
            FROM games
            WHERE event_id = ?
        """, (game_id,)).fetchone()
        
        if not game:
            return None
            
        home_team = game["home_team"]
        away_team = game["away_team"]
        sport = game["sport"]
        
        teams = [home_team, away_team] if not team else [team]
        
        impacts = {}
        for t in teams:
            if t in self._injury_cache:
                injuries = self._injury_cache[t]
                total_epa = 0.0
                total_spread = 0.0
                total_total = 0.0
                prop_impacts = {}
                
                for injury in injuries:
                    impact = await self._quantify_injury(injury)
                    if impact:
                        total_epa += impact.get("team_epa_impact", 0)
                        total_spread += impact.get("spread_impact", 0)
                        total_total += impact.get("team_total_impact", 0)
                        for prop, val in impact.get("player_prop_impacts", {}).items():
                            if prop not in prop_impacts:
                                prop_impacts[prop] = 0
                            prop_impacts[prop] += val
                            
                impacts[t] = {
                    "team": t,
                    "epa_impact": total_epa,
                    "spread_impact": total_spread,
                    "total_impact": total_total,
                    "prop_impacts": prop_impacts,
                    "injury_count": len(injuries)
                }
                
        return impacts
        
async def create_injury_impact_agent(config: AgentConfig = None, event_bus: EventBus = None) -> InjuryImpactAgent:
    """Create and start InjuryImpactAgent."""
    agent = InjuryImpactAgent(config or AgentConfig(
        name="InjuryImpactAgent",
        interval_seconds=1800,  # Refresh every 30 minutes
        config={}
    ), event_bus)
    await agent.start()
    return agent