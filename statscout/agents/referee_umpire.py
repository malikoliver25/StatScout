"""
Referee/Umpire Agent - NBA/MLB/NFL officiating tendencies.

Features:
- Referee/umpire historical tendencies
- Home/away bias detection
- Penalty/foul rate analysis
- Strike zone tendencies (MLB)
- Travel/rest impact on officiating
- Real-time assignment tracking
"""
import asyncio
import json
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import statistics

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class Sport(str, Enum):
    NFL = "americanfootball_nfl"
    NBA = "basketball_nba"
    MLB = "baseball_mlb"
    NCAAF = "americanfootball_ncaaf"
    NCAAB = "basketball_ncaab"


class OfficialRole(str, Enum):
    REFEREE = "referee"          # NFL/NBA lead official
    UMPIRE = "umpire"            # MLB home plate
    CREW_CHIEF = "crew_chief"    # MLB crew chief
    LINE_JUDGE = "line_judge"    # NFL
    FIELD_JUDGE = "field_judge"  # NFL
    BACK_JUDGE = "back_judge"    # NFL


@dataclass
class OfficialProfile:
    """Historical profile for an official."""
    official_id: str
    name: str
    sport: Sport
    role: OfficialRole
    years_experience: int = 0
    
    # Tendencies
    home_favor_pct: float = 0.5      # % calls favoring home team
    total_games: int = 0
    games_this_season: int = 0
    
    # Sport-specific metrics
    # NFL
    penalties_per_game: float = 0.0
    home_penalties_pct: float = 0.5
    offensive_holding_rate: float = 0.0
    defensive_holding_rate: float = 0.0
    pass_interference_rate: float = 0.0
    roughing_passer_rate: float = 0.0
    
    # NBA
    fouls_per_game: float = 0.0
    home_fouls_pct: float = 0.5
    technical_foul_rate: float = 0.0
    free_throw_attempts_per_game: float = 0.0
    
    # MLB
    strike_zone_size: float = 1.0        # Relative to average
    strikes_called_pct: float = 0.0
    balls_called_pct: float = 0.0
    k_rate: float = 0.0                  # Strikeout rate
    bb_rate: float = 0.0                 # Walk rate
    home_strike_pct: float = 0.5
    
    # Travel/rest
    avg_rest_days: float = 7.0
    performance_by_rest: Dict[int, float] = field(default_factory=dict)
    
    # Trends
    recent_form: List[float] = field(default_factory=list)  # Last 10 games bias
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class GameAssignment:
    """Official assignment for a game."""
    game_id: str
    sport: Sport
    date: datetime
    home_team: str
    away_team: str
    officials: List[str]  # official_ids
    lead_official: str  # primary official_id
    stadium: str
    is_playoff: bool = False


@dataclass
class OfficiatingImpact:
    """Estimated impact of officiating on game."""
    game_id: str
    lead_official_id: str
    sport: Sport
    
    # Estimated impacts
    home_bias_pts: float = 0.0        # Points favoring home
    total_impact_pts: float = 0.0     # Impact on total
    spread_impact_pts: float = 0.0    # Impact on spread
    
    # Specific tendencies
    penalty_rate_mult: float = 1.0    # Multiplier vs average
    foul_rate_mult: float = 1.0
    strike_zone_mult: float = 1.0
    
    # Confidence
    confidence: float = 0.5
    sample_size: int = 0
    
    # Key factors
    key_factors: List[str] = field(default_factory=list)
    calculated_at: datetime = field(default_factory=datetime.utcnow)


class RefereeUmpireAgent(BaseAgent):
    """
    Referee/Umpire Agent - Officiating tendencies analysis.
    
    Sports covered:
    - NFL: Referee tendencies (penalties, home bias, specific penalties)
    - NBA: Referee tendencies (fouls, technicals, free throws, home bias)
    - MLB: Umpire tendencies (strike zone, K/BB rates, home bias)
    - NCAAF/NCAAB: College officials
    
    Features:
    - Historical tendency analysis
    - Home/away bias quantification
    - Travel/rest impact
    - Real-time assignment tracking
    - Game impact estimation
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.ru_config = config.config.get("referee_umpire", {})
        
        # Official profiles
        self._officials: Dict[str, OfficialProfile] = {}
        
        # Game assignments
        self._assignments: Dict[str, GameAssignment] = {}  # game_id -> assignment
        self._upcoming_assignments: Dict[str, GameAssignment] = {}
        
        # Sport-specific averages (for comparison)
        self._league_averages: Dict[Sport, Dict[str, float]] = {}
        
        # Configuration
        self.update_interval = self.ru_config.get("update_interval_seconds", 3600)
        self.min_games_for_profile = self.ru_config.get("min_games_for_profile", 20)
        self.lookback_seasons = self.ru_config.get("lookback_seasons", 3)
        
        # Data sources
        self._data_sources = self.ru_config.get("data_sources", {})
        
        # Database
        self._db = None
    
    async def _on_start(self) -> None:
        """Initialize referee/umpire agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS official_profiles (
                official_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                sport TEXT NOT NULL,
                role TEXT NOT NULL,
                years_experience INTEGER DEFAULT 0,
                profile_json TEXT NOT NULL,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS game_assignments (
                game_id TEXT PRIMARY KEY,
                sport TEXT NOT NULL,
                date TIMESTAMP NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                officials_json TEXT NOT NULL,
                lead_official TEXT NOT NULL,
                stadium TEXT NOT NULL,
                is_playoff BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS officiating_impacts (
                id TEXT PRIMARY KEY,
                game_id TEXT NOT NULL,
                lead_official_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                home_bias_pts REAL NOT NULL,
                total_impact_pts REAL NOT NULL,
                spread_impact_pts REAL NOT NULL,
                penalty_rate_mult REAL NOT NULL,
                foul_rate_mult REAL NOT NULL,
                strike_zone_mult REAL NOT NULL,
                confidence REAL NOT NULL,
                sample_size INTEGER NOT NULL,
                key_factors_json TEXT,
                calculated_at TIMESTAMP NOT NULL
            )
        """)
        self._db.commit()
        
        # Load profiles
        await self._load_profiles()
        await self._load_league_averages()
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("game.scheduled", self._on_game_scheduled)
            self.event_bus.subscribe("official.assigned", self._on_official_assigned)
        
        send_agent_alert(
            self.config.name, "started",
            f"Referee/Umpire Agent started - {len(self._officials)} officials loaded",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "Referee/Umpire Agent stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic updates."""
        await self._update_upcoming_assignments()
        await self._refresh_profiles()
    
    async def _load_profiles(self) -> None:
        """Load official profiles from database."""
        cursor = self._db.execute("SELECT * FROM official_profiles")
        for row in cursor.fetchall():
            import json
            profile_data = json.loads(row[4])
            profile = OfficialProfile(
                official_id=row[0],
                name=row[1],
                sport=Sport(row[2]),
                role=OfficialRole(row[3]),
                years_experience=row[4] if len(row) > 4 else 0,
                **profile_data
            )
            self._officials[profile.official_id] = profile
    
    async def _load_league_averages(self) -> None:
        """Calculate league averages from profiles."""
        by_sport: Dict[Sport, List[OfficialProfile]] = defaultdict(list)
        for profile in self._officials.values():
            if profile.total_games >= self.min_games_for_profile:
                by_sport[profile.sport].append(profile)
        
        for sport, profiles in by_sport.items():
            if not profiles:
                continue
            
            avg = {}
            # NFL averages
            if sport == Sport.NFL:
                avg["penalties_per_game"] = statistics.mean([p.penalties_per_game for p in profiles])
                avg["home_penalties_pct"] = statistics.mean([p.home_penalties_pct for p in profiles])
                avg["offensive_holding_rate"] = statistics.mean([p.offensive_holding_rate for p in profiles])
                avg["defensive_holding_rate"] = statistics.mean([p.defensive_holding_rate for p in profiles])
                avg["pass_interference_rate"] = statistics.mean([p.pass_interference_rate for p in profiles])
                avg["roughing_passer_rate"] = statistics.mean([p.roughing_passer_rate for p in profiles])
            elif sport == Sport.NBA:
                avg["fouls_per_game"] = statistics.mean([p.fouls_per_game for p in profiles])
                avg["home_fouls_pct"] = statistics.mean([p.home_fouls_pct for p in profiles])
                avg["technical_foul_rate"] = statistics.mean([p.technical_foul_rate for p in profiles])
                avg["fta_per_game"] = statistics.mean([p.free_throw_attempts_per_game for p in profiles])
            elif sport == Sport.MLB:
                avg["strike_zone_size"] = statistics.mean([p.strike_zone_size for p in profiles])
                avg["strikes_called_pct"] = statistics.mean([p.strikes_called_pct for p in profiles])
                avg["k_rate"] = statistics.mean([p.k_rate for p in profiles])
                avg["bb_rate"] = statistics.mean([p.bb_rate for p in profiles])
                avg["home_strike_pct"] = statistics.mean([p.home_strike_pct for p in profiles])
            
            avg["home_favor_pct"] = statistics.mean([p.home_favor_pct for p in profiles])
            self._league_averages[sport] = avg
    
    def get_official(self, official_id: str) -> Optional[OfficialProfile]:
        """Get official profile."""
        return self._officials.get(official_id)
    
    def get_officials_by_sport(self, sport: Sport) -> List[OfficialProfile]:
        """Get all officials for a sport."""
        return [p for p in self._officials.values() if p.sport == sport]
    
    def get_officials_by_role(self, sport: Sport, role: OfficialRole) -> List[OfficialProfile]:
        """Get officials by sport and role."""
        return [p for p in self._officials.values() if p.sport == sport and p.role == role]
    
    def calculate_game_impact(self, game_id: str, lead_official_id: str, 
                             sport: Sport, home_team: str, away_team: str) -> Optional[OfficiatingImpact]:
        """Calculate estimated officiating impact on a game."""
        official = self._officials.get(lead_official_id)
        if not official or official.total_games < self.min_games_for_profile:
            return None
        
        averages = self._league_averages.get(sport, {})
        if not averages:
            return None
        
        impact = OfficiatingImpact(
            game_id=game_id,
            lead_official_id=lead_official_id,
            sport=sport,
            sample_size=official.total_games
        )
        
        factors = []
        
        if sport == Sport.NFL:
            impact = self._calculate_nfl_impact(official, averages, impact)
        elif sport == Sport.NBA:
            impact = self._calculate_nba_impact(official, averages, impact)
        elif sport == Sport.MLB:
            impact = self._calculate_mlb_impact(official, averages, impact)
        
        # Confidence based on sample size
        if official.total_games >= 100:
            impact.confidence = 0.9
        elif official.total_games >= 50:
            impact.confidence = 0.7
        elif official.total_games >= 20:
            impact.confidence = 0.5
        else:
            impact.confidence = 0.3
        
        return impact
    
    def _calculate_nfl_impact(self, official: OfficialProfile, averages: Dict, 
                             impact: OfficiatingImpact) -> OfficiatingImpact:
        """Calculate NFL referee impact."""
        factors = []
        
        # Home bias
        home_bias = official.home_favor_pct - averages.get("home_favor_pct", 0.5)
        impact.home_bias_pts = home_bias * 3.0  # ~3 points per 10% bias
        if abs(home_bias) > 0.05:
            factors.append(f"Home bias: {home_bias:+.1%}")
        
        # Penalty rate
        pen_mult = official.penalties_per_game / max(averages.get("penalties_per_game", 1), 0.1)
        impact.penalty_rate_mult = pen_mult
        impact.total_impact_pts += (pen_mult - 1) * 1.5  # ~1.5 pts per penalty diff
        if abs(pen_mult - 1) > 0.15:
            factors.append(f"Penalty rate: {pen_mult:.2f}x avg")
        
        # Specific penalties
        if official.offensive_holding_rate > averages.get("offensive_holding_rate", 0) * 1.3:
            factors.append("High offensive holding rate")
        if official.pass_interference_rate > averages.get("pass_interference_rate", 0) * 1.3:
            impact.spread_impact_pts += 1.0  # PI favors offense
            factors.append("High PI rate")
        if official.roughing_passer_rate > averages.get("roughing_passer_rate", 0) * 1.3:
            factors.append("High roughing passer rate")
        
        impact.key_factors = factors
        return impact
    
    def _calculate_nba_impact(self, official: OfficialProfile, averages: Dict,
                             impact: OfficiatingImpact) -> OfficiatingImpact:
        """Calculate NBA referee impact."""
        factors = []
        
        # Home bias
        home_bias = official.home_favor_pct - averages.get("home_favor_pct", 0.5)
        impact.home_bias_pts = home_bias * 4.0  # ~4 points per 10% bias
        if abs(home_bias) > 0.05:
            factors.append(f"Home bias: {home_bias:+.1%}")
        
        # Foul rate
        foul_mult = official.fouls_per_game / max(averages.get("fouls_per_game", 1), 0.1)
        impact.foul_rate_mult = foul_mult
        impact.total_impact_pts += (foul_mult - 1) * 2.0  # More fouls = more FTs = higher total
        if abs(foul_mult - 1) > 0.15:
            factors.append(f"Foul rate: {foul_mult:.2f}x avg")
        
        # Technical fouls
        if official.technical_foul_rate > averages.get("technical_foul_rate", 0) * 2:
            factors.append("High technical foul rate")
        
        # Free throws
        fta_mult = official.free_throw_attempts_per_game / max(averages.get("fta_per_game", 1), 0.1)
        impact.total_impact_pts += (fta_mult - 1) * 1.5
        
        impact.key_factors = factors
        return impact
    
    def _calculate_mlb_impact(self, official: OfficialProfile, averages: Dict,
                             impact: OfficiatingImpact) -> OfficiatingImpact:
        """Calculate MLB umpire impact."""
        factors = []
        
        # Home strike bias
        home_strike_bias = official.home_strike_pct - averages.get("home_strike_pct", 0.5)
        impact.home_bias_pts = home_strike_bias * 0.5  # Runs
        if abs(home_strike_bias) > 0.03:
            factors.append(f"Home strike bias: {home_strike_bias:+.1%}")
        
        # Strike zone size
        sz_mult = official.strike_zone_size / max(averages.get("strike_zone_size", 1), 0.1)
        impact.strike_zone_mult = sz_mult
        
        # Larger zone = more Ks, fewer runs
        if sz_mult > 1.1:
            impact.total_impact_pts -= 0.3
            factors.append("Large strike zone")
        elif sz_mult < 0.9:
            impact.total_impact_pts += 0.3
            factors.append("Small strike zone")
        
        # K/BB rates
        k_mult = official.k_rate / max(averages.get("k_rate", 0.2), 0.01)
        bb_mult = official.bb_rate / max(averages.get("bb_rate", 0.08), 0.01)
        
        impact.total_impact_pts += (k_mult - 1) * 0.2 - (bb_mult - 1) * 0.3
        
        if k_mult > 1.2:
            factors.append("High strikeout rate")
        if bb_mult > 1.3:
            factors.append("High walk rate")
        
        impact.key_factors = factors
        return impact
    
    # ============================================================
    # Assignment Management
    # ============================================================
    
    async def _on_game_scheduled(self, event: Event) -> None:
        """Handle game scheduled event."""
        data = event.data
        game_id = data.get("game_id")
        if game_id:
            assignment = GameAssignment(
                game_id=game_id,
                sport=Sport(data.get("sport")),
                date=datetime.fromisoformat(data.get("date")),
                home_team=data.get("home_team"),
                away_team=data.get("away_team"),
                officials=data.get("officials", []),
                lead_official=data.get("lead_official", ""),
                stadium=data.get("stadium", ""),
                is_playoff=data.get("is_playoff", False)
            )
            self._upcoming_assignments[game_id] = assignment
    
    async def _on_official_assigned(self, event: Event) -> None:
        """Handle official assignment event."""
        data = event.data
        game_id = data.get("game_id")
        official_id = data.get("official_id")
        if game_id and official_id:
            if game_id in self._upcoming_assignments:
                self._upcoming_assignments[game_id].officials.append(official_id)
    
    async def _update_upcoming_assignments(self) -> None:
        """Update upcoming assignments from schedule."""
        # Would fetch from schedule API
        pass
    
    async def _refresh_profiles(self) -> None:
        """Refresh official profiles with recent data."""
        # Would fetch recent game data and update profiles
        pass
    
    # ============================================================
    # Persistence
    # ============================================================
    
    def _save_profile(self, profile: OfficialProfile) -> None:
        """Save official profile to database."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO official_profiles
               (official_id, name, sport, role, years_experience, profile_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (profile.official_id, profile.name, profile.sport.value,
             profile.role.value, profile.years_experience,
             json.dumps(profile.__dict__, default=str))
        )
        self._db.commit()
    
    def save_assignment(self, assignment: GameAssignment) -> None:
        """Save game assignment."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO game_assignments
               (game_id, sport, date, home_team, away_team, officials_json,
                lead_official, stadium, is_playoff)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (assignment.game_id, assignment.sport.value, assignment.date.isoformat(),
             assignment.home_team, assignment.away_team,
             json.dumps(assignment.officials), assignment.lead_official,
             assignment.stadium, assignment.is_playoff)
        )
        self._db.commit()
    
    def save_impact(self, impact: OfficiatingImpact) -> None:
        """Save officiating impact."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO officiating_impacts
               (id, game_id, lead_official_id, sport, home_bias_pts,
                total_impact_pts, spread_impact_pts, penalty_rate_mult,
                foul_rate_mult, strike_zone_mult, confidence, sample_size,
                key_factors_json, calculated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (f"impact_{impact.game_id}_{impact.lead_official_id}",
             impact.game_id, impact.lead_official_id, impact.sport.value,
             impact.home_bias_pts, impact.total_impact_pts,
             impact.spread_impact_pts, impact.penalty_rate_mult,
             impact.foul_rate_mult, impact.strike_zone_mult,
             impact.confidence, impact.sample_size,
             json.dumps(impact.key_factors), impact.calculated_at.isoformat())
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_official_summary(self, official_id: str) -> Optional[Dict]:
        """Get official summary for display."""
        official = self._officials.get(official_id)
        if not official:
            return None
        
        averages = self._league_averages.get(official.sport, {})
        
        return {
            "official_id": official.official_id,
            "name": official.name,
            "sport": official.sport.value,
            "role": official.role.value,
            "experience": official.years_experience,
            "total_games": official.total_games,
            "home_favor_pct": official.home_favor_pct,
            "league_avg_home_favor": averages.get("home_favor_pct", 0.5),
            "recent_form": official.recent_form[-5:] if official.recent_form else [],
            "key_tendencies": self._get_key_tendencies(official, averages)
        }
    
    def _get_key_tendencies(self, official: OfficialProfile, averages: Dict) -> List[str]:
        """Get key tendencies as strings."""
        tendencies = []
        
        if official.sport == Sport.NFL:
            if official.penalties_per_game > averages.get("penalties_per_game", 0) * 1.2:
                tendencies.append("High penalty rate")
            if official.pass_interference_rate > averages.get("pass_interference_rate", 0) * 1.3:
                tendencies.append("Calls more PI")
            if official.roughing_passer_rate > averages.get("roughing_passer_rate", 0) * 1.3:
                tendencies.append("Protects QB heavily")
        elif official.sport == Sport.NBA:
            if official.fouls_per_game > averages.get("fouls_per_game", 0) * 1.2:
                tendencies.append("Calls more fouls")
            if official.technical_foul_rate > averages.get("technical_foul_rate", 0) * 1.5:
                tendencies.append("Quick with technicals")
        elif official.sport == Sport.MLB:
            if official.strike_zone_size > 1.1:
                tendencies.append("Large strike zone")
            elif official.strike_zone_size < 0.9:
                tendencies.append("Small strike zone")
            if official.home_strike_pct > 0.53:
                tendencies.append("Home strike bias")
        
        return tendencies
    
    def get_game_impact_report(self, game_id: str) -> Optional[Dict]:
        """Get full officiating impact report for a game."""
        assignment = self._upcoming_assignments.get(game_id) or self._assignments.get(game_id)
        if not assignment:
            return None
        
        impact = self.calculate_game_impact(
            game_id, assignment.lead_official, assignment.sport,
            assignment.home_team, assignment.away_team
        )
        
        if not impact:
            return {"game_id": game_id, "status": "insufficient_data"}
        
        return {
            "game_id": game_id,
            "lead_official": assignment.lead_official,
            "official_name": self._officials.get(assignment.lead_official, OfficialProfile("", "", Sport.NFL, OfficialRole.REFEREE)).name,
            "sport": assignment.sport.value,
            "home_bias_pts": impact.home_bias_pts,
            "total_impact_pts": impact.total_impact_pts,
            "spread_impact_pts": impact.spread_impact_pts,
            "confidence": impact.confidence,
            "key_factors": impact.key_factors,
            "sample_size": impact.sample_size
        }


# ============================================================
# Convenience
# ============================================================

async def create_referee_umpire_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> RefereeUmpireAgent:
    """Create and start referee/umpire agent."""
    agent_config = AgentConfig(
        name="referee_umpire",
        interval_seconds=3600,
        config=config or {}
    )
    agent = RefereeUmpireAgent(agent_config, event_bus)
    await agent.start()
    return agent