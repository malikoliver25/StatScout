"""
WeatherImpactAgent - Per-venue wind/rain models for outdoor sports.
Free data from National Weather Service + stadium metadata.
"""
import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from .. import db as dbmod
from .base import BaseAgent, AgentConfig, Event, EventBus


# Stadium metadata - dome vs outdoor, wind patterns, elevation
STADIUM_DATA = {
    # NFL
    "Lambeau Field": {"type": "outdoor", "city": "Green Bay", "lat": 44.5, "lon": -88.1, "elevation": 640, "wind_factor": 1.0},
    "Soldier Field": {"type": "outdoor", "city": "Chicago", "lat": 41.9, "lon": -87.6, "elevation": 590, "wind_factor": 1.2},
    "MetLife Stadium": {"type": "outdoor", "city": "East Rutherford", "lat": 40.8, "lon": -74.1, "elevation": 50, "wind_factor": 1.0},
    "Gillette Stadium": {"type": "outdoor", "city": "Foxborough", "lat": 42.1, "lon": -71.3, "elevation": 200, "wind_factor": 1.1},
    "Highmark Stadium": {"type": "outdoor", "city": "Orchard Park", "lat": 42.8, "lon": -78.8, "elevation": 800, "wind_factor": 1.3},
    "Empower Field": {"type": "outdoor", "city": "Denver", "lat": 39.7, "lon": -105.0, "elevation": 5280, "wind_factor": 1.0},
    "Arrowhead Stadium": {"type": "outdoor", "city": "Kansas City", "lat": 39.0, "lon": -94.6, "elevation": 910, "wind_factor": 1.0},
    "Lumen Field": {"type": "outdoor", "city": "Seattle", "lat": 47.6, "lon": -122.3, "elevation": 30, "wind_factor": 0.8, "rain_factor": 1.5},
    "Levi's Stadium": {"type": "outdoor", "city": "Santa Clara", "lat": 37.4, "lon": -122.0, "elevation": 30, "wind_factor": 0.9},
    "SoFi Stadium": {"type": "outdoor", "city": "Inglewood", "lat": 33.9, "lon": -118.3, "elevation": 100, "wind_factor": 0.7},
    "Hard Rock Stadium": {"type": "outdoor", "city": "Miami Gardens", "lat": 25.9, "lon": -80.2, "elevation": 10, "wind_factor": 0.6, "rain_factor": 1.3},
    "Raymond James": {"type": "outdoor", "city": "Tampa", "lat": 27.9, "lon": -82.5, "elevation": 10, "wind_factor": 0.6, "rain_factor": 1.3},
    "Bank of America": {"type": "outdoor", "city": "Charlotte", "lat": 35.2, "lon": -80.9, "elevation": 750, "wind_factor": 1.0},
    "Nissan Stadium": {"type": "outdoor", "city": "Nashville", "lat": 36.2, "lon": -86.8, "elevation": 475, "wind_factor": 1.0},
    "M&T Bank Stadium": {"type": "outdoor", "city": "Baltimore", "lat": 39.3, "lon": -76.6, "elevation": 30, "wind_factor": 1.0},
    "Lincoln Financial": {"type": "outdoor", "city": "Philadelphia", "lat": 39.9, "lon": -75.2, "elevation": 50, "wind_factor": 1.0},
    "Northwest Stadium": {"type": "outdoor", "city": "Landover", "lat": 38.9, "lon": -76.9, "elevation": 200, "wind_factor": 1.0},
    "Paycor Stadium": {"type": "outdoor", "city": "Cincinnati", "lat": 39.1, "lon": -84.5, "elevation": 500, "wind_factor": 1.0},
    "FirstEnergy Stadium": {"type": "outdoor", "city": "Cleveland", "lat": 41.5, "lon": -81.7, "elevation": 600, "wind_factor": 1.2},
    "Acrisure Stadium": {"type": "outdoor", "city": "Pittsburgh", "lat": 40.4, "lon": -80.0, "elevation": 750, "wind_factor": 1.0},
    
    # MLB
    "Coors Field": {"type": "outdoor", "city": "Denver", "lat": 39.8, "lon": -104.9, "elevation": 5200, "wind_factor": 1.0, "hr_factor": 1.4},
    "Chase Field": {"type": "retractable", "city": "Phoenix", "lat": 33.4, "lon": -112.1, "elevation": 1100, "wind_factor": 0.3, "hr_factor": 1.1},
    "Globe Life Field": {"type": "retractable", "city": "Arlington", "lat": 32.8, "lon": -97.1, "elevation": 600, "wind_factor": 0.3},
    "T-Mobile Park": {"type": "retractable", "city": "Seattle", "lat": 47.6, "lon": -122.3, "elevation": 30, "wind_factor": 0.5, "rain_factor": 1.5},
    "loanDepot park": {"type": "retractable", "city": "Miami", "lat": 25.8, "lon": -80.2, "elevation": 10, "wind_factor": 0.4},
    "Oracle Park": {"type": "outdoor", "city": "San Francisco", "lat": 37.8, "lon": -122.4, "elevation": 50, "wind_factor": 1.5, "hr_factor": 0.8},
    "Petco Park": {"type": "outdoor", "city": "San Diego", "lat": 32.7, "lon": -117.2, "elevation": 30, "wind_factor": 0.7},
    "Dodger Stadium": {"type": "outdoor", "city": "Los Angeles", "lat": 34.1, "lon": -118.3, "elevation": 300, "wind_factor": 0.8},
    "Angel Stadium": {"type": "outdoor", "city": "Anaheim", "lat": 33.8, "lon": -117.9, "elevation": 150, "wind_factor": 0.7},
    "Oakland Coliseum": {"type": "outdoor", "city": "Oakland", "lat": 37.8, "lon": -122.2, "elevation": 50, "wind_factor": 1.0},
    "Tropicana Field": {"type": "dome", "city": "St. Petersburg", "lat": 27.8, "lon": -82.7, "elevation": 10},
    "American Family Field": {"type": "retractable", "city": "Milwaukee", "lat": 43.0, "lon": -87.9, "elevation": 600, "wind_factor": 0.5},
    "Minute Maid Park": {"type": "retractable", "city": "Houston", "lat": 29.8, "lon": -95.4, "elevation": 50, "wind_factor": 0.4},
    "Busch Stadium": {"type": "outdoor", "city": "St. Louis", "lat": 38.6, "lon": -90.2, "elevation": 450, "wind_factor": 1.0},
    "Wrigley Field": {"type": "outdoor", "city": "Chicago", "lat": 41.9, "lon": -87.6, "elevation": 600, "wind_factor": 1.3, "hr_factor": 1.1},
    "Fenway Park": {"type": "outdoor", "city": "Boston", "lat": 42.3, "lon": -71.1, "elevation": 20, "wind_factor": 1.1},
    "Yankee Stadium": {"type": "outdoor", "city": "Bronx", "lat": 40.8, "lon": -73.9, "elevation": 50, "wind_factor": 1.0, "hr_factor": 1.2},
    "Citi Field": {"type": "outdoor", "city": "Flushing", "lat": 40.7, "lon": -73.8, "elevation": 20, "wind_factor": 1.0},
    "Citizens Bank Park": {"type": "outdoor", "city": "Philadelphia", "lat": 39.9, "lon": -75.2, "elevation": 50, "wind_factor": 1.0, "hr_factor": 1.1},
    "Nationals Park": {"type": "outdoor", "city": "Washington", "lat": 38.9, "lon": -77.0, "elevation": 50, "wind_factor": 1.0},
    "PNC Park": {"type": "outdoor", "city": "Pittsburgh", "lat": 40.4, "lon": -80.0, "elevation": 750, "wind_factor": 1.1},
    "Great American Ball Park": {"type": "outdoor", "city": "Cincinnati", "lat": 39.1, "lon": -84.5, "elevation": 500, "wind_factor": 1.0, "hr_factor": 1.2},
    "Progressive Field": {"type": "outdoor", "city": "Cleveland", "lat": 41.5, "lon": -81.7, "elevation": 600, "wind_factor": 1.2},
    "Comerica Park": {"type": "outdoor", "city": "Detroit", "lat": 42.3, "lon": -83.0, "elevation": 600, "wind_factor": 1.0},
    "Kauffman Stadium": {"type": "outdoor", "city": "Kansas City", "lat": 39.0, "lon": -94.6, "elevation": 900, "wind_factor": 1.0},
    "Target Field": {"type": "outdoor", "city": "Minneapolis", "lat": 44.9, "lon": -93.3, "elevation": 850, "wind_factor": 1.2},
    "Truist Park": {"type": "outdoor", "city": "Atlanta", "lat": 33.9, "lon": -84.5, "elevation": 1000, "wind_factor": 0.9},
    "loanDepot park": {"type": "retractable", "city": "Miami", "lat": 25.8, "lon": -80.2, "elevation": 10},
}


@dataclass
class WeatherImpact:
    """Weather impact assessment for a game."""
    event_id: str
    sport: str
    venue: str
    wind_mph: float
    wind_direction: str  # "in", "out", "cross"
    temp_f: float
    precipitation_inches: float
    precipitation_type: str
    humidity: float
    total_impact: float  # Impact on game total (points/runs)
    hr_impact: float  # Impact on home runs (MLB)
    passing_impact: float  # Impact on passing yards (NFL)
    kicking_impact: float  # Impact on kicking (NFL)
    metadata: Dict


class WeatherImpactAgent(BaseAgent):
    """Provides per-venue weather impact assessments."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._cache: Dict[str, WeatherImpact] = {}
        self._running = False
    
    async def _on_start(self) -> None:
        self._running = True
        self.logger.info("WeatherImpactAgent started")
    
    async def _on_stop(self) -> None:
        self._running = False
        self.logger.info("WeatherImpactAgent stopped")
    
    async def _run_once(self) -> None:
        """Update weather for upcoming games."""
        if not self._running:
            return
        
        try:
            await self._update_weather()
        except Exception as e:
            self.logger.error(f"Weather update failed: {e}")
    
    async def _update_weather(self) -> None:
        """Fetch weather for upcoming games."""
        db = dbmod.connect()
        
        # Get upcoming games in next 72 hours
        rows = db.execute("""
            SELECT e.id, e.sport, e.venue, e.commence_time
            FROM events e
            WHERE e.commence_time >= ? AND e.commence_time <= ?
        """, (time.time(), time.time() + 72 * 3600)).fetchall()
        
        for row in rows:
            event_id = row["id"]
            venue = row["venue"]
            sport = row["sport"]
            
            # Check cache freshness
            if event_id in self._cache:
                cached = self._cache[event_id]
                if time.time() - cached.ts < 3600:  # 1 hour cache
                    continue
            
            # Get weather from NWS (would need actual API call)
            # For now, use stub - real impl would call NWS API
            weather = await self._fetch_weather(venue)
            
            impact = self._calculate_impact(event_id, sport, venue, weather)
            self._cache[event_id] = impact
            
            # Emit event
            if self.event_bus:
                await self.event_bus.publish("weather.impact_updated", {
                    "event_id": event_id,
                    "impact": impact.__dict__
                })
        
        db.close()
    
    async def _fetch_weather(self, venue: str) -> Dict:
        """Fetch weather from NWS - stub for now."""
        # Real implementation would call:
        # https://api.weather.gov/gridpoints/{office}/{grid_x},{grid_y}/forecast
        return {
            "wind_mph": 5,
            "wind_direction": "cross",
            "temp_f": 70,
            "precipitation_inches": 0,
            "precipitation_type": "none",
            "humidity": 50
        }
    
    def _calculate_impact(self, event_id: str, sport: str, venue: str, weather: Dict) -> WeatherImpact:
        """Calculate weather impact based on venue characteristics."""
        stadium = STADIUM_DATA.get(venue, {})
        venue_type = stadium.get("type", "outdoor")
        wind_factor = stadium.get("wind_factor", 1.0)
        hr_factor = stadium.get("hr_factor", 1.0)
        rain_factor = stadium.get("rain_factor", 1.0)
        
        wind = weather.get("wind_mph", 0)
        wind_dir = weather.get("wind_direction", "cross")
        temp = weather.get("temp_f", 70)
        precip = weather.get("precipitation_inches", 0)
        precip_type = weather.get("precipitation_type", "none")
        humidity = weather.get("humidity", 50)
        
        # Adjust for venue type
        if venue_type == "dome":
            wind = 0
            precip = 0
        elif venue_type == "retractable":
            # Retractable - assume closed if bad weather
            if wind > 15 or precip > 0.1:
                wind *= 0.3
                precip *= 0.3
        
        # Calculate impacts
        total_impact = 0.0
        hr_impact = 0.0
        passing_impact = 0.0
        kicking_impact = 0.0
        
        # Wind impact
        if wind >= 10:
            if wind_dir == "out":
                if sport == "baseball_mlb":
                    hr_impact = (wind - 10) * 0.02 * hr_factor
                    total_impact += (wind - 10) * 0.01 * hr_factor
            elif wind_dir == "in":
                if sport == "baseball_mlb":
                    hr_impact = -(wind - 10) * 0.02 * hr_factor
                    total_impact -= (wind - 10) * 0.01 * hr_factor
                elif "football" in sport:
                    passing_impact = -(wind - 10) * 0.03
                    kicking_impact = -(wind - 10) * 0.02
        
        # Precipitation impact
        if precip >= 0.1:
            total_impact -= precip * 2.0 * rain_factor
            if "football" in sport:
                passing_impact -= precip * 5.0
                kicking_impact -= precip * 3.0
        
        # Temperature impact
        if temp <= 32:
            if "football" in sport:
                kicking_impact -= 0.05
                total_impact -= 0.5
            elif sport == "baseball_mlb":
                hr_impact -= 0.02
                total_impact -= 0.3
        elif temp >= 90:
            if sport == "baseball_mlb":
                hr_impact += 0.03
                total_impact += 0.5
        
        # Humidity
        if humidity >= 80 and sport == "baseball_mlb":
            hr_impact += 0.01
            total_impact += 0.2
        
        return WeatherImpact(
            event_id=event_id,
            sport=sport,
            venue=venue,
            wind_mph=wind,
            wind_direction=wind_dir,
            temp_f=temp,
            precipitation_inches=precip,
            precipitation_type=precip_type,
            humidity=humidity,
            total_impact=total_impact,
            hr_impact=hr_impact,
            passing_impact=passing_impact,
            kicking_impact=kicking_impact,
            metadata={"venue_type": venue_type, "elevation": stadium.get("elevation", 0)}
        )
    
    def get_impact(self, event_id: str) -> Optional[WeatherImpact]:
        """Get cached weather impact."""
        return self._cache.get(event_id)


async def create_weather_impact_agent(config: AgentConfig = None, event_bus: EventBus = None) -> WeatherImpactAgent:
    if config is None:
        config = AgentConfig(
            name="weather_impact",
            enabled=True,
            interval_seconds=1800,  # Every 30 minutes
            config={}
        )
    agent = WeatherImpactAgent(config, event_bus)
    return agent