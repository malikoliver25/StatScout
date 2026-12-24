"""
InjuryReplacementAgent - Projects replacement player usage from depth charts.
Free data from ESPN depth charts + NFLverse/CFBD roster data.
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from .. import db as dbmod
from .base import BaseAgent, AgentConfig, Event, EventBus


# Position-specific usage bump when starter out
POSITION_BUMPS = {
    # NFL
    "QB": {"usage_pct": 0.95, "pass_yds": 1.0, "rush_yds": 0.3, "td": 0.9},
    "RB": {"usage_pct": 0.70, "rush_yds": 0.85, "rec_yds": 0.6, "td": 0.8},
    "WR": {"usage_pct": 0.65, "rec_yds": 0.80, "td": 0.75},
    "TE": {"usage_pct": 0.60, "rec_yds": 0.75, "td": 0.7},
    # NBA
    "PG": {"usage_pct": 0.85, "pts": 0.9, "ast": 0.95, "reb": 0.3},
    "SG": {"usage_pct": 0.70, "pts": 0.85, "ast": 0.4, "reb": 0.5},
    "SF": {"usage_pct": 0.70, "pts": 0.85, "reb": 0.8, "ast": 0.5},
    "PF": {"usage_pct": 0.65, "pts": 0.8, "reb": 0.9, "ast": 0.4},
    "C": {"usage_pct": 0.60, "pts": 0.75, "reb": 0.95, "blk": 0.9},
    # MLB
    "SP": {"ip": 0.9, "k": 0.85, "er": 1.1},
    "RP": {"ip": 0.5, "k": 0.8, "sv": 0.3},
    # NHL
    "C": {"toi": 0.85, "pts": 0.8, "sog": 0.8},
    "W": {"toi": 0.8, "pts": 0.75, "sog": 0.75},
    "D": {"toi": 0.85, "blk": 0.9, "sog": 0.6},
}


@dataclass
class ReplacementProjection:
    """Projected stats for replacement player."""
    starter_name: str
    replacement_name: str
    position: str
    sport: str
    team: str
    starter_stats: Dict[str, float]
    projected_stats: Dict[str, float]
    usage_bump_pct: float
    confidence: float  # 0-1 based on depth chart certainty


class InjuryReplacementAgent(BaseAgent):
    """Projects replacement player stats when starter is out."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._projections: Dict[str, List[ReplacementProjection]] = defaultdict(list)
        self._running = False
    
    async def _on_start(self) -> None:
        self._running = True
        await self._load_depth_charts()
        self.logger.info("InjuryReplacementAgent started")
    
    async def _on_stop(self) -> None:
        self._running = False
        self.logger.info("InjuryReplacementAgent stopped")
    
    async def _run_once(self) -> None:
        """Update projections for current injuries."""
        if not self._running:
            return
        
        try:
            await self._update_projections()
        except Exception as e:
            self.logger.error(f"Replacement projection update failed: {e}")
    
    async def _load_depth_charts(self) -> None:
        """Load depth charts from free sources."""
        # Would load from:
        # - ESPN depth charts (free)
        # - NFLverse depth charts (free)
        # - CFBD rosters (free)
        # - MLB rosters (free)
        pass
    
    async def _update_projections(self) -> None:
        """Generate projections for all currently injured starters."""
        db = dbmod.connect()
        
        # Get active injuries
        rows = db.execute("""
            SELECT i.player_name, i.team, i.status, i.position, i.injury_type, i.expected_return,
                   i.updated_at
            FROM injuries i
            WHERE i.status IN ('Out', 'Doubtful', 'IR', 'PUP')
            AND i.updated_at >= date('now', '-7 days')
        """).fetchall()
        
        for row in rows:
            await self._project_replacement(db, row)
        
        db.close()
    
    async def _project_replacement(self, db, injury_row: dict) -> None:
        """Project stats for replacement player."""
        starter = injury_row["player_name"]
        team = injury_row["team"]
        position = injury_row["position"]
        sport = injury_row.get("sport", self._infer_sport(position))
        
        # Find replacement from depth chart
        replacement = await self._get_replacement(db, team, position, starter)
        
        if not replacement:
            return
        
        # Get starter's season stats
        starter_stats = self._get_player_stats(db, starter, team, sport)
        
        if not starter_stats:
            return
        
        # Apply position-specific bump factors
        bumps = POSITION_BUMPS.get(position, {"usage_pct": 0.5})
        usage_bump = bumps.get("usage_pct", 0.5)
        
        # Project replacement stats
        projected = {}
        for stat, value in starter_stats.items():
            factor = bumps.get(stat, usage_bump)
            projected[stat] = round(value * factor, 2)
        
        # Confidence based on depth chart certainty
        confidence = 0.7 if replacement else 0.3
        
        proj = ReplacementProjection(
            starter_name=starter,
            replacement_name=replacement or "Unknown",
            position=position,
            sport=sport,
            team=team,
            starter_stats=starter_stats,
            projected_stats=projected,
            usage_bump_pct=usage_bump,
            confidence=confidence
        )
        
        self._projections[team].append(proj)
        
        # Emit event
        if self.event_bus:
            await self.event_bus.publish("injury.replacement_projection", {
                "starter": starter,
                "replacement": replacement,
                "team": team,
                "position": position,
                "sport": sport,
                "projected_stats": projected,
                "usage_bump_pct": usage_bump,
                "confidence": confidence,
                "ts": time.time()
            })
    
    def _infer_sport(self, position: str) -> str:
        if position in ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "K", "P"]:
            return "americanfootball_nfl"
        elif position in ["PG", "SG", "SF", "PF", "C"]:
            return "basketball_nba"
        elif position in ["SP", "RP", "C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"]:
            return "baseball_mlb"
        elif position in ["C", "LW", "RW", "D", "G"]:
            return "icehockey_nhl"
        return "unknown"
    
    async def _get_replacement(self, db, team: str, position: str, starter: str) -> Optional[str]:
        """Get replacement player from depth chart."""
        # Stub - would query depth chart table
        # Real impl: ESPN depth charts, NFLverse, etc.
        return None
    
    def _get_player_stats(self, db, player: str, team: str, sport: str) -> Dict[str, float]:
        """Get player's season stats."""
        # Stub - would query stats table
        # Real impl: from espn.player_season_stats or league_apis
        return {}
    
    def get_projections(self, team: str = None) -> List[ReplacementProjection]:
        """Get current projections."""
        if team:
            return self._projections.get(team, [])
        all_projs = []
        for projs in self._projections.values():
            all_projs.extend(projs)
        return all_projs


async def create_injury_replacement_agent(config: AgentConfig = None, event_bus: EventBus = None) -> InjuryReplacementAgent:
    if config is None:
        config = AgentConfig(
            name="injury_replacement",
            enabled=True,
            interval_seconds=1800,  # Every 30 minutes
            config={}
        )
    agent = InjuryReplacementAgent(config, event_bus)
    return agent