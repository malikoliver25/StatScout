"""
ScheduleAgent - Unified schedule analysis for all sports.
Handles bye weeks, rest, travel, altitude, short weeks, and other scheduling factors.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from enum import Enum
import asyncio
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..notify import send_agent_alert


class ScheduleFactorType(str, Enum):
    """Types of schedule factors."""
    BYE_WEEK = "bye_week"
    REST_ADVANTAGE = "rest_advantage"
    SHORT_WEEK = "short_week"
    LONG_TRAVEL = "long_travel"
    ALTITUDE = "altitude"
    BACK_TO_BACK = "back_to_back"
    THREE_IN_FOUR = "three_in_four"
    FOUR_IN_FIVE = "four_in_five"
    FIVE_IN_SEVEN = "five_in_seven"
    LOOKAHEAD = "lookahead"
    SANDWICH = "sandwich"
    LETDOWN = "letdown"
    PRIMETIME = "primetime"
    HOLIDAY = "holiday"


class ScheduleImpact(str, Enum):
    """Impact level of schedule factor."""
    NEGATIVE = "negative"    # Team disadvantaged
    NEUTRAL = "neutral"      # No significant impact
    POSITIVE = "positive"    # Team advantaged


@dataclass
class ScheduleFactor:
    """A single schedule factor affecting a team."""
    factor_type: ScheduleFactorType
    team: str
    sport: str
    impact: ScheduleImpact
    magnitude: float  # 0.0 to 1.0
    description: str
    details: Dict[str, Any] = field(default_factory=dict)
    game_id: Optional[str] = None
    date: Optional[datetime] = None


@dataclass
class TeamSchedule:
    """Complete schedule analysis for a team."""
    team: str
    sport: str
    upcoming_game_id: Optional[str] = None
    upcoming_opponent: Optional[str] = None
    upcoming_date: Optional[datetime] = None
    factors: List[ScheduleFactor] = field(default_factory=list)
    net_impact: float = 0.0  # -1 to +1
    fatigue_score: float = 0.0  # 0 to 1
    rest_days: Optional[int] = None
    travel_miles: Optional[float] = None
    is_home: bool = True


class ScheduleAgent(BaseAgent):
    """
    Unified schedule analysis agent.
    
    Responsibilities:
    - Analyze rest differentials between teams
    - Detect short weeks (Thursday, Monday night games)
    - Calculate travel distances and altitude effects
    - Identify bye week advantages
    - Detect sandwich/lookahead games
    - Track back-to-back, 3-in-4, 4-in-5, 5-in-7 patterns
    - Provide schedule-adjusted edge for Kelly sizing
    """
    
    # Stadium locations for travel calculations
    STADIUM_COORDS = {
        # NFL
        "ARI": (33.5276, -112.2626),  # State Farm Stadium
        "ATL": (33.7554, -84.4008),   # Mercedes-Benz Stadium
        "BAL": (39.2780, -76.6233),   # M&T Bank Stadium
        "BUF": (42.7738, -78.7874),   # Highmark Stadium
        "CAR": (35.2258, -80.8536),   # Bank of America Stadium
        "CHI": (41.8623, -87.6167),   # Soldier Field
        "CIN": (39.0963, -84.5168),   # Paycor Stadium
        "CLE": (41.5060, -81.6995),   # Cleveland Browns Stadium
        "DAL": (32.7473, -97.0945),   # AT&T Stadium
        "DEN": (39.7439, -105.0201),  # Empower Field at Mile High
        "DET": (42.3400, -83.0456),   # Ford Field
        "GB": (44.5013, -88.0622),    # Lambeau Field
        "HOU": (29.6847, -95.4107),   # NRG Stadium
        "IND": (39.7601, -86.1639),   # Lucas Oil Stadium
        "JAX": (30.3235, -81.6373),   # EverBank Stadium
        "KC": (39.0489, -94.4844),    # GEHA Field at Arrowhead
        "LV": (36.0909, -115.1833),   # Allegiant Stadium
        "LAC": (33.9535, -118.3391),  # SoFi Stadium
        "LAR": (33.9535, -118.3391),  # SoFi Stadium
        "MIA": (25.9580, -80.2389),   # Hard Rock Stadium
        "MIN": (44.9738, -93.2580),   # U.S. Bank Stadium
        "NE": (42.0910, -71.2643),    # Gillette Stadium
        "NO": (29.9511, -90.0817),    # Caesars Superdome
        "NYG": (40.8136, -74.0745),   # MetLife Stadium
        "NYJ": (40.8136, -74.0745),   # MetLife Stadium
        "PHI": (39.9008, -75.1675),   # Lincoln Financial Field
        "PIT": (40.4468, -80.0158),   # Acrisure Stadium
        "SF": (37.7136, -122.3866),   # Levi's Stadium
        "SEA": (47.5952, -122.3316),  # Lumen Field
        "TB": (27.9759, -82.5033),    # Raymond James Stadium
        "TEN": (36.1665, -86.7713),   # Nissan Stadium
        "WAS": (38.9077, -76.8645),   # FedExField
        # NBA - major cities (simplified)
        "BOS": (42.3467, -71.0972),
        "BKN": (40.6826, -73.9754),
        "NYK": (40.7505, -73.9934),
        "PHI": (39.9012, -75.1719),
        "TOR": (43.6426, -79.3791),
        "CHI": (41.8807, -87.6742),
        "CLE": (41.4993, -81.6944),
        "DET": (42.3408, -83.0557),
        "IND": (39.7684, -86.1581),
        "MIL": (43.0451, -87.9172),
        "MIN": (44.9833, -93.2775),
        "OKC": (35.4634, -97.5151),
        "HOU": (29.7508, -95.3632),
        "DAL": (32.7905, -96.8103),
        "MEM": (35.1382, -90.0499),
        "NOP": (29.9490, -90.0821),
        "SAS": (29.4270, -98.4375),
        "DEN": (39.7488, -105.0075),
        "POR": (45.5316, -122.6668),
        "UTA": (40.7683, -111.9011),
        "GSW": (37.7680, -122.3877),
        "LAC": (34.0430, -118.2673),
        "LAL": (34.0430, -118.2673),
        "PHX": (33.4455, -112.0712),
        "SAC": (38.5816, -121.4944),
        "GSW": (37.7680, -122.3877),
        # MLB
        "ARI": (33.4455, -112.0712),
        "ATL": (33.8907, -84.4677),
        "BAL": (39.2839, -76.6217),
        "BOS": (42.3467, -71.0972),
        "CHC": (41.9484, -87.6553),
        "CWS": (41.8299, -87.6338),
        "CIN": (39.0974, -84.5065),
        "CLE": (41.4959, -81.6852),
        "COL": (39.7559, -104.9942),
        "DET": (42.3390, -83.0485),
        "HOU": (29.7570, -95.3552),
        "KC": (39.0517, -94.4803),
        "LAA": (33.8003, -117.8827),
        "LAD": (34.0739, -118.2400),
        "MIA": (25.7781, -80.2196),
        "MIL": (43.0280, -87.9712),
        "MIN": (44.9817, -93.2780),
        "NYM": (40.7571, -73.8458),
        "NYY": (40.8296, -73.9262),
        "OAK": (37.7516, -122.2005),
        "PHI": (39.9060, -75.1665),
        "PIT": (40.4469, -80.0057),
        "SD": (32.7073, -117.1573),
        "SEA": (47.5914, -122.3325),
        "SF": (37.7786, -122.3893),
        "STL": (38.6270, -90.1994),
        "TB": (27.7683, -82.6534),
        "TEX": (32.7512, -97.0820),
        "TOR": (43.6414, -79.3894),
        "WAS": (38.8730, -77.0074),
    }
    
    # Altitude data (feet)
    STADIUM_ALTITUDE = {
        "DEN": 5280,  # Mile High
        "COL": 5200,
        "ARI": 1150,
        "LV": 2000,
    }
    
    # Dome stadiums
    DOME_STADIUMS = {
        "ATL", "DET", "HOU", "IND", "LV", "MIN", "NO", "LAC", "LAR", "ARI"
    }
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self._schedule_cache: Dict[str, TeamSchedule] = {}
        self._game_schedule: Dict[str, List[Dict]] = {}
        
    async def _on_start(self) -> None:
        """Initialize schedule agent."""
        self._db = dbmod.connect()
        await self._load_schedules()
        
        if self.event_bus:
            self.event_bus.subscribe("schedule.analyze", self._on_analyze_request)
            self.event_bus.subscribe("game.created", self._on_game_created)
            
        print("[ScheduleAgent] Started with schedule analysis")
    
    async def _load_schedules(self) -> None:
        """Load upcoming game schedules from database."""
        self._db = dbmod.connect()
        # Load upcoming games for next 30 days
        cutoff = datetime.utcnow() + timedelta(days=30)
        rows = self._db.execute("""
            SELECT event_id, sport, home_team, away_team, commence_time, venue
            FROM games
            WHERE commence_time > ? AND commence_time < ?
            ORDER BY commence_time
        """, (datetime.utcnow(), cutoff)).fetchall()
        
        for row in rows:
            event_id, sport, home_team, away_team, commence_time, venue = row
            game_time = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
            
            # Add to home team schedule
            if home_team not in self._game_schedule:
                self._game_schedule[home_team] = []
            self._game_schedule[home_team].append({
                "event_id": event_id,
                "sport": sport,
                "opponent": away_team,
                "date": game_time,
                "home": True,
                "venue": venue or home_team
            })
            
            # Add to away team schedule
            if away_team not in self._game_schedule:
                self._game_schedule[away_team] = []
            self._game_schedule[away_team].append({
                "event_id": event_id,
                "sport": sport,
                "opponent": home_team,
                "date": game_time,
                "home": False,
                "venue": venue or home_team
            })
        
        # Sort schedules by date
        for team in self._game_schedule:
            self._game_schedule[team].sort(key=lambda x: x["date"])
        
        print(f"[ScheduleAgent] Loaded {len(self._game_schedule)} team schedules")
        
    async def _on_stop(self) -> None:
        pass
    
    async def _run_once(self) -> None:
        """Periodic schedule refresh."""
        await self._load_schedules()
        await self._analyze_all_upcoming()
        
    async def _on_game_created(self, event: Event) -> None:
        """Handle new game creation."""
        await self._load_schedules()
        
    async def _on_analyze_request(self, event: Event) -> None:
        """Handle schedule analysis request."""
        data = event.data
        team = data.get("team")
        sport = data.get("sport")
        game_id = data.get("game_id")
        
        if not team or not sport:
            return
            
        schedule = await self.analyze_team_schedule(team, sport, game_id)
        
        await self.event_bus.publish("schedule.analysis_complete", {
            "team": team,
            "sport": sport,
            "game_id": game_id,
            "schedule": {
                "net_impact": schedule.net_impact,
                "fatigue_score": schedule.fatigue_score,
                "rest_days": schedule.rest_days,
                "travel_miles": schedule.travel_miles,
                "factors": [
                    {
                        "type": f.factor_type.value,
                        "impact": f.impact.value,
                        "magnitude": f.magnitude,
                        "description": f.description,
                        "details": f.details
                    }
                    for f in schedule.factors
                ]
            }
        })
        
    async def _analyze_all_upcoming(self) -> None:
        """Analyze schedule for all teams with upcoming games."""
        for team, games in self._game_schedule.items():
            if games:
                next_game = games[0]
                await self.analyze_team_schedule(team, next_game.get("sport", ""), next_game.get("event_id"))
                
    async def analyze_team_schedule(self, team: str, sport: str, 
                                    game_id: str = None) -> TeamSchedule:
        """Analyze complete schedule for a team around a specific game."""
        games = self._game_schedule.get(team, [])
        if not games:
            return TeamSchedule(team=team, sport=sport)
            
        # Find target game
        target_game = None
        target_idx = -1
        if game_id:
            for i, g in enumerate(games):
                if g["event_id"] == game_id:
                    target_game = g
                    target_idx = i
                    break
        else:
            # Next upcoming game
            future_games = [g for g in games if g["date"] > datetime.utcnow()]
            if future_games:
                target_game = future_games[0]
                target_idx = games.index(target_game)
                
        if not target_game:
            return TeamSchedule(team=team, sport=sport)
            
        schedule = TeamSchedule(
            team=team,
            sport=sport,
            upcoming_game_id=target_game["event_id"],
            upcoming_opponent=target_game["opponent"],
            upcoming_date=target_game["date"],
            is_home=target_game["home"]
        )
        
        # Analyze all factors
        factors = []
        
        # 1. Rest advantage
        rest_factor = self._analyze_rest(team, target_idx, games)
        if rest_factor:
            factors.append(rest_factor)
            
        # 2. Short week
        short_week_factor = self._analyze_short_week(target_game)
        if short_week_factor:
            factors.append(short_week_factor)
            
        # 3. Travel distance
        travel_factor = self._analyze_travel(team, target_game)
        if travel_factor:
            factors.append(travel_factor)
            
        # 4. Altitude
        altitude_factor = self._analyze_altitude(target_game)
        if altitude_factor:
            factors.append(altitude_factor)
            
        # 5. Bye week
        bye_factor = self._analyze_bye_week(team, target_idx, games)
        if bye_factor:
            factors.append(bye_factor)
            
        # 6. Back-to-back / dense schedule
        density_factor = self._analyze_density(team, target_idx, games)
        if density_factor:
            factors.append(density_factor)
            
        # 7. Lookahead/Sandwich games
        lookahead_factor = self._analyze_lookahead(team, target_idx, games)
        if lookahead_factor:
            factors.append(lookahead_factor)
            
        sandwich_factor = self._analyze_sandwich(team, target_idx, games)
        if sandwich_factor:
            factors.append(sandwich_factor)
            
        # 8. Letdown game
        letdown_factor = self._analyze_letdown(team, target_idx, games)
        if letdown_factor:
            factors.append(letdown_factor)
            
        # 9. Primetime
        primetime_factor = self._analyze_primetime(target_game)
        if primetime_factor:
            factors.append(primetime_factor)
            
        # 10. Holiday
        holiday_factor = self._analyze_holiday(target_game)
        if holiday_factor:
            factors.append(holiday_factor)
            
        schedule.factors = factors
        
        # Calculate net impact
        schedule.net_impact = sum(
            f.magnitude * (1 if f.impact == ScheduleImpact.POSITIVE else -1)
            for f in factors
        )
        
        # Calculate fatigue score
        schedule.fatigue_score = self._calculate_fatigue(team, target_idx, games)
        
        # Set rest days and travel
        schedule.rest_days = self._get_rest_days(team, target_idx, games)
        if travel_factor:
            schedule.travel_miles = travel_factor.details.get("miles", 0)
            
        return schedule
    
    def _analyze_rest(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Analyze rest differential between teams."""
        if idx < 0 or idx >= len(games):
            return None
            
        target_game = games[idx]
        game_date = target_game["date"]
        
        # Find previous game
        prev_game = None
        for i in range(idx - 1, -1, -1):
            if games[i]["date"] < game_date:
                prev_game = games[i]
                break
                
        if not prev_game:
            return None
            
        rest_days = (game_date - prev_game["date"]).days
        
        # Determine opponent's rest (would need opponent's schedule)
        # Simplified: assume opponent has similar rest
        # In production, would fetch opponent's schedule
        
        if rest_days >= 10:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.REST_ADVANTAGE,
                team=team,
                sport="",
                impact=ScheduleImpact.POSITIVE,
                magnitude=0.15,
                description=f"Extended rest: {rest_days} days",
                details={"rest_days": rest_days}
            )
        elif rest_days <= 3:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.REST_ADVANTAGE,
                team=team,
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.1 * (4 - rest_days),
                description=f"Short rest: {rest_days} days",
                details={"rest_days": rest_days}
            )
            
        return None
    
    def _analyze_short_week(self, game: Dict) -> Optional[ScheduleFactor]:
        """Analyze if game is on short rest (Thursday, Monday night)."""
        if not game:
            return None
            
        game_date = game["date"]
        weekday = game_date.weekday()  # 0=Monday, 6=Sunday
        
        # Thursday game (weekday 3)
        if weekday == 3:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.SHORT_WEEK,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.15,
                description="Thursday game - short rest",
                details={"weekday": "Thursday"}
            )
            
        # Monday night (weekday 0, late game)
        if weekday == 0:
            hour = game["date"].hour
            if hour >= 20:  # 8 PM or later
                return ScheduleFactor(
                    factor_type=ScheduleFactorType.SHORT_WEEK,
                    team="",
                    sport="",
                    impact=ScheduleImpact.NEGATIVE,
                    magnitude=0.1,
                    description="Monday night game - short rest",
                    details={"weekday": "Monday", "primetime": True}
                )
                
        return None
    
    def _analyze_travel(self, team: str, game: Dict) -> Optional[ScheduleFactor]:
        """Analyze travel distance for away games."""
        if not game or game["home"]:
            return None
            
        team_coords = self.STADIUM_COORDS.get(team)
        venue_coords = self.STADIUM_COORDS.get(game["venue"])
        
        if not team_coords or not venue_coords:
            return None
            
        # Calculate distance (simplified haversine)
        lat1, lon1 = team_coords
        lat2, lon2 = venue_coords
        
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        miles = 3959 * c  # Earth radius in miles
        
        if miles > 2000:
            impact = ScheduleImpact.NEGATIVE
            magnitude = min(0.15, miles / 15000)
        elif miles > 1000:
            impact = ScheduleImpact.NEGATIVE
            magnitude = 0.08
        else:
            return None
            
        return ScheduleFactor(
            factor_type=ScheduleFactorType.LONG_TRAVEL,
            team="",
            sport="",
            impact=impact,
            magnitude=magnitude,
            description=f"Long travel: {int(miles)} miles",
            details={"miles": miles}
        )
    
    def _analyze_altitude(self, game: Dict) -> Optional[ScheduleFactor]:
        """Analyze altitude impact for games at high elevation."""
        if not game:
            return None
            
        venue = game["venue"]
        altitude = self.STADIUM_ALTITUDE.get(venue, 0)
        
        if altitude > 3000:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.ALTITUDE,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=min(0.15, altitude / 20000),
                description=f"High altitude game: {altitude} ft",
                details={"altitude": altitude}
            )
            
        return None
    
    def _analyze_bye_week(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Analyze if team coming off bye week."""
        if idx < 1:
            return None
            
        prev_game = games[idx - 1]
        game = games[idx]
        
        days_since_prev = (game["date"] - prev_game["date"]).days
        
        if days_since_prev >= 13:  # Bye week = 13+ days
            return ScheduleFactor(
                factor_type=ScheduleFactorType.BYE_WEEK,
                team="",
                sport="",
                impact=ScheduleImpact.POSITIVE,
                magnitude=0.12,
                description=f"Coming off bye week ({days_since_prev} days rest)",
                details={"rest_days": days_since_prev}
            )
            
        return None
    
    def _analyze_density(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Analyze game density (back-to-back, 3-in-4, 4-in-5, 5-in-7)."""
        if idx < 0:
            return None
            
        game = games[idx]
        game_date = game["date"]
        
        # Count games in windows
        windows = {
            7: 0,   # 5 in 7
            5: 0,   # 4 in 5
            4: 0,   # 3 in 4
            2: 0,   # back-to-back
        }
        
        for g in games[:idx+1]:
            days_diff = (game_date - g["date"]).days
            if days_diff < 0:
                continue
            if days_diff <= 1:
                windows[2] += 1
            if days_diff <= 3:
                windows[4] += 1
            if days_diff <= 4:
                windows[5] += 1
            if days_diff <= 6:
                windows[7] += 1
                
        # Determine most severe
        if windows[2] >= 2:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.BACK_TO_BACK,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.15,
                description="Back-to-back games",
                details={"games_in_2_days": windows[2]}
            )
        elif windows[4] >= 3:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.THREE_IN_FOUR,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.12,
                description="3 games in 4 days",
                details={"games_in_4_days": windows[4]}
            )
        elif windows[5] >= 4:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.FOUR_IN_FIVE,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.1,
                description="4 games in 5 days",
                details={"games_in_5_days": windows[5]}
            )
        elif windows[7] >= 5:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.FIVE_IN_SEVEN,
                team="",
                sport="",
                impact=ScheduleImpact.NEGATIVE,
                magnitude=0.08,
                description="5 games in 7 days",
                details={"games_in_7_days": windows[7]}
            )
            
        return None
    
    def _analyze_lookahead(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Detect lookahead game (big game coming up)."""
        if idx >= len(games) - 1:
            return None
            
        next_game = games[idx + 1]
        # Check if next game is vs rival or playoff contender
        # Simplified: check if next opponent is top tier
        # In production, would check standings/rankings
        return None
    
    def _analyze_sandwich(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Detect sandwich game (between two big games)."""
        if idx < 1 or idx >= len(games) - 1:
            return None
            
        prev_game = games[idx - 1]
        next_game = games[idx + 1]
        
        # Both adjacent games are vs strong opponents
        # Simplified check
        return None
    
    def _analyze_letdown(self, team: str, idx: int, games: List[Dict]) -> Optional[ScheduleFactor]:
        """Detect letdown after big win."""
        if idx < 1:
            return None
            
        prev_game = games[idx - 1]
        # Check if previous game was big win vs strong opponent
        # Simplified
        return None
    
    def _analyze_primetime(self, game: Dict) -> Optional[ScheduleFactor]:
        """Analyze primetime game effect."""
        if not game:
            return None
            
        game_date = game["date"]
        hour = game_date.hour
        
        # Primetime: 8 PM ET or later (00:00 UTC+)
        if hour >= 0 and hour <= 3:  # 8-11 PM ET
            return ScheduleFactor(
                factor_type=ScheduleFactorType.PRIMETIME,
                team="",
                sport="",
                impact=ScheduleImpact.NEUTRAL,
                magnitude=0.05,
                description="Primetime game - sharper lines",
                details={"primetime": True, "hour": hour}
            )
            
        return None
    
    def _analyze_holiday(self, game: Dict) -> Optional[ScheduleFactor]:
        """Analyze holiday game effect."""
        if not game:
            return None
            
        game_date = game["date"]
        month_day = (game_date.month, game_date.day)
        
        # Major holidays
        holidays = {
            (11, 4): "Thanksgiving",
            (12, 25): "Christmas",
            (1, 1): "New Year's Day",
            (7, 4): "Independence Day",
        }
        
        if month_day in holidays:
            return ScheduleFactor(
                factor_type=ScheduleFactorType.HOLIDAY,
                team="",
                sport="",
                impact=ScheduleImpact.NEUTRAL,
                magnitude=0.05,
                description=f"{holidays[month_day]} game",
                details={"holiday": holidays[month_day]}
            )
            
        return None
    
    def _calculate_fatigue(self, team: str, idx: int, games: List[Dict]) -> float:
        """Calculate fatigue score (0-1)."""
        if idx < 0:
            return 0.0
            
        fatigue = 0.0
        game = games[idx]
        game_date = game["date"]
        
        # Recent game density
        for g in games[:idx+1]:
            days_diff = (game_date - g["date"]).days
            if days_diff < 0:
                continue
            if days_diff <= 1:
                fatigue += 0.25
            elif days_diff <= 3:
                fatigue += 0.15
            elif days_diff <= 7:
                fatigue += 0.05
                
        # Travel fatigue
        if game["home"] == False:
            venue = game["venue"]
            team_coords = self.STADIUM_COORDS.get(game.get("team", ""))
            venue_coords = self.STADIUM_COORDS.get(venue)
            if team_coords and venue_coords:
                lat1, lon1 = team_coords
                lat2, lon2 = venue_coords
                lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
                c = 2 * math.asin(math.sqrt(a))
                miles = 3959 * c
                if miles > 2000:
                    fatigue += 0.15
                elif miles > 1000:
                    fatigue += 0.1
                    
        return min(1.0, fatigue)
    
    def _get_rest_days(self, team: str, idx: int, games: List[Dict]) -> Optional[int]:
        """Get rest days before game."""
        if idx < 1:
            return None
            
        game = games[idx]
        prev_game = games[idx - 1]
        return (game["date"] - prev_game["date"]).days


async def create_schedule_agent(config: AgentConfig = None, event_bus: EventBus = None) -> ScheduleAgent:
    """Create and start ScheduleAgent."""
    agent = ScheduleAgent(config or AgentConfig(
        name="ScheduleAgent",
        interval_seconds=3600,  # Refresh hourly
        config={}
    ), event_bus)
    await agent.start()
    return agent