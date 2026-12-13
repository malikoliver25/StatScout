"""
Player Tracking Agent - Next Gen Stats, Second Spectrum, proprietary tracking data.

Features:
- NFL Next Gen Stats integration (separation, YAC, speed, acceleration)
- NBA Second Spectrum (player movement, spacing, gravity)
- MLB Statcast (exit velo, launch angle, spin rate)
- NHL Edge (skating speed, shot velocity)
- Proprietary metric calculations
- Real-time tracking alerts for props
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
    NHL = "icehockey_nhl"


class TrackingProvider(str, Enum):
    NEXT_GEN_STATS = "next_gen_stats"      # NFL
    SECOND_SPECTRUM = "second_spectrum"    # NBA
    STATCAST = "statcast"                   # MLB
    NHL_EDGE = "nhl_edge"                  # NHL


@dataclass
class PlayerTrackingProfile:
    """Player tracking profile with advanced metrics."""
    player_id: str
    name: str
    sport: Sport
    team: str
    position: str
    jersey_number: int = 0
    
    # NFL Next Gen Stats
    avg_separation: float = 0.0          # Yards separation from defender
    avg_yac: float = 0.0                 # Yards after catch
    avg_speed_mph: float = 0.0           # Max speed
    avg_acceleration: float = 0.0        # Acceleration
    route_run_rate: float = 0.0          # Routes per game
    target_share: float = 0.0            # % of team targets
    air_yards_share: float = 0.0         # % of team air yards
    contested_catch_rate: float = 0.0
    
    # NBA Second Spectrum
    avg_distance_covered: float = 0.0    # Miles per game
    avg_speed_mph: float = 0.0
    touches_per_game: float = 0.0
    pass_rate: float = 0.0
    drive_rate: float = 0.0
    shot_contest_rate: float = 0.0
    gravity_score: float = 0.0           # Defensive attention
    spacing_score: float = 0.0           # Offensive spacing
    
    # MLB Statcast
    avg_exit_velo: float = 0.0           # mph
    avg_launch_angle: float = 0.0        # degrees
    hard_hit_rate: float = 0.0           # % > 95 mph
    barrel_rate: float = 0.0             # % optimal launch/velo
    sprint_speed: float = 0.0            # ft/sec
    spin_rate_avg: float = 0.0           # rpm (pitchers)
    extension: float = 0.0               # ft (pitchers)
    
    # NHL Edge
    avg_skating_speed: float = 0.0       # km/h
    max_skating_speed: float = 0.0
    shot_velocity: float = 0.0           # mph
    shift_length: float = 0.0            # seconds
    zone_entries: float = 0.0            # per game
    
    # Trends
    recent_trend: str = "stable"         # "improving", "declining", "stable"
    last_game_metrics: Dict[str, float] = field(default_factory=dict)
    season_averages: Dict[str, float] = field(default_factory=dict)
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class GameTrackingData:
    """Single game tracking data."""
    game_id: str
    player_id: str
    sport: Sport
    date: datetime
    
    # Raw metrics
    metrics: Dict[str, float]
    
    # Derived
    vs_season_avg: Dict[str, float] = field(default_factory=dict)  # % diff
    vs_opponent_avg: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrackingAlert:
    """Alert for significant tracking changes."""
    id: str
    player_id: str
    player_name: str
    sport: Sport
    metric: str
    change_pct: float
    direction: str  # "up", "down"
    current_value: float
    baseline_value: float
    game_id: str
    timestamp: datetime
    acknowledged: bool = False


class PlayerTrackingAgent(BaseAgent):
    """
    Player Tracking Agent - Next Gen Stats, Second Spectrum, Statcast.
    
    Data Sources:
    - NFL: Next Gen Stats (NGS) - separation, YAC, speed, routes
    - NBA: Second Spectrum - movement, spacing, gravity, defense
    - MLB: Statcast - exit velo, launch angle, spin, sprint speed
    - NHL: NHL Edge - skating speed, shot velocity, shifts
    
    Features:
    - Player-level advanced metric tracking
    - Game-by-game vs season average comparison
    - Trend detection (improving/declining)
    - Prop betting edge identification
    - Real-time alerts on significant changes
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.pt_config = config.config.get("player_tracking", {})
        
        # Player profiles
        self._players: Dict[str, PlayerTrackingProfile] = {}
        
        # Game tracking data
        self._game_data: Dict[str, List[GameTrackingData]] = defaultdict(list)
        
        # Alerts
        self._alerts: List[TrackingAlert] = []
        
        # Configuration
        self.update_interval = self.pt_config.get("update_interval_seconds", 3600)
        self.trend_threshold = self.pt_config.get("trend_threshold_pct", 0.15)  # 15%
        self.min_games_for_trend = self.pt_config.get("min_games_for_trend", 3)
        
        # Data source configs
        self._data_sources = self.pt_config.get("data_sources", {})
        
        # Database
        self._db = None
    
    async def _on_start(self) -> None:
        """Initialize player tracking agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS player_tracking_profiles (
                player_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                sport TEXT NOT NULL,
                team TEXT NOT NULL,
                position TEXT NOT NULL,
                jersey_number INTEGER DEFAULT 0,
                metrics_json TEXT NOT NULL,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS game_tracking_data (
                id TEXT PRIMARY KEY,
                game_id TEXT NOT NULL,
                player_id TEXT NOT NULL,
                sport TEXT NOT NULL,
                date TIMESTAMP NOT NULL,
                metrics_json TEXT NOT NULL,
                vs_season_avg_json TEXT,
                vs_opponent_avg_json TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS tracking_alerts (
                id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL,
                player_name TEXT NOT NULL,
                sport TEXT NOT NULL,
                metric TEXT NOT NULL,
                change_pct REAL NOT NULL,
                direction TEXT NOT NULL,
                current_value REAL NOT NULL,
                baseline_value REAL NOT NULL,
                game_id TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.commit()
        
        # Load profiles
        await self._load_profiles()
        
        send_agent_alert(
            self.config.name, "started",
            f"Player Tracking Agent started - {len(self._players)} players loaded",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        send_agent_alert(
            self.config.name, "stopped",
            "Player Tracking Agent stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic updates."""
        await self._fetch_latest_data()
        await self._analyze_trends()
        await self._cleanup_old_data()
    
    async def _load_profiles(self) -> None:
        """Load player profiles from database."""
        cursor = self._db.execute("SELECT * FROM player_tracking_profiles")
        for row in cursor.fetchall():
            import json
            metrics = json.loads(row[6])
            profile = PlayerTrackingProfile(
                player_id=row[0],
                name=row[1],
                sport=row[2],  # This will need conversion
                team=row[3],
                position=row[4],
                jersey_number=row[5] if len(row) > 5 else 0,
                **metrics
            )
            self._players[profile.player_id] = profile
    
    def get_player(self, player_id: str) -> Optional[PlayerTrackingProfile]:
        """Get player profile."""
        return self._players.get(player_id)
    
    def get_players_by_team(self, team: str, sport: Sport) -> List[PlayerTrackingProfile]:
        """Get all players for a team."""
        return [p for p in self._players.values() 
                if p.team == team and p.sport == sport]
    
    def get_players_by_position(self, sport: Sport, position: str) -> List[PlayerTrackingProfile]:
        """Get all players for a position."""
        return [p for p in self._players.values() 
                if p.sport == sport and p.position == position]
    
    def update_player_metrics(self, player_id: str, metrics: Dict[str, float],
                             game_id: str = None, date: datetime = None) -> None:
        """Update player metrics from new game data."""
        if player_id not in self._players:
            return
        
        profile = self._players[player_id]
        date = date or datetime.utcnow()
        
        # Store game data
        game_data = GameTrackingData(
            game_id=game_id or f"game_{uuid.uuid4().hex[:8]}",
            player_id=player_id,
            sport=profile.sport,
            date=date,
            metrics=metrics
        )
        
        # Calculate vs season average
        for metric, value in metrics.items():
            season_avg = profile.season_averages.get(metric)
            if season_avg and season_avg != 0:
                game_data.vs_season_avg[metric] = (value - season_avg) / season_avg
        
        self._game_data[player_id].append(game_data)
        
        # Update season averages (running average)
        for metric, value in metrics.items():
            if metric in profile.season_averages:
                n = len(self._game_data[player_id])
                profile.season_averages[metric] = (
                    profile.season_averages[metric] * (n - 1) + value
                ) / n
            else:
                profile.season_averages[metric] = value
        
        # Store last game metrics
        profile.last_game_metrics = metrics
        profile.last_updated = datetime.utcnow()
        
        # Save
        self._save_profile(profile)
        self._save_game_data(game_data)
        
        # Check for alerts
        self._check_metric_alerts(profile, game_data)
    
    def _check_metric_alerts(self, profile: PlayerTrackingProfile, game_data: GameTrackingData) -> None:
        """Check for significant metric changes."""
        for metric, change_pct in game_data.vs_season_avg.items():
            if abs(change_pct) >= self.trend_threshold:
                direction = "up" if change_pct > 0 else "down"
                current = game_data.metrics.get(metric, 0)
                baseline = profile.season_averages.get(metric, 0)
                
                alert = TrackingAlert(
                    id=f"alert_{uuid.uuid4().hex[:12]}",
                    player_id=profile.player_id,
                    player_name=profile.name,
                    sport=profile.sport,
                    metric=metric,
                    change_pct=abs(change_pct),
                    direction=direction,
                    current_value=current,
                    baseline_value=baseline,
                    game_id=game_data.game_id,
                    timestamp=datetime.utcnow()
                )
                
                self._alerts.append(alert)
                self._save_alert(alert)
                
                send_agent_alert(
                    self.config.name, f"tracking_{direction}",
                    f"Tracking Alert: {profile.name} {metric} {direction} {change_pct:.1%} "
                    f"({current:.1f} vs {baseline:.1f})",
                    priority=2
                )
    
    def _save_profile(self, profile: PlayerTrackingProfile) -> None:
        """Save profile to database."""
        import json
        # Convert to dict, excluding non-serializable
        data = {k: v for k, v in profile.__dict__.items() 
                if k not in ['sport', 'last_updated'] and not k.startswith('_')}
        data['sport'] = profile.sport.value if hasattr(profile.sport, 'value') else str(profile.sport)
        
        self._db.execute(
            """INSERT OR REPLACE INTO player_tracking_profiles
               (player_id, name, sport, team, position, jersey_number, metrics_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (profile.player_id, profile.name, data['sport'], profile.team,
             profile.position, profile.jersey_number, json.dumps(data))
        )
        self._db.commit()
    
    def _save_game_data(self, game_data: GameTrackingData) -> None:
        """Save game tracking data."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO game_tracking_data
               (id, game_id, player_id, sport, date, metrics_json,
                vs_season_avg_json, vs_opponent_avg_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (f"gd_{game_data.game_id}_{game_data.player_id}",
             game_data.game_id, game_data.player_id,
             game_data.sport.value if hasattr(game_data.sport, 'value') else str(game_data.sport),
             game_data.date.isoformat(),
             json.dumps(game_data.metrics),
             json.dumps(game_data.vs_season_avg),
             json.dumps(game_data.vs_opponent_avg))
        )
        self._db.commit()
    
    def _save_alert(self, alert: TrackingAlert) -> None:
        """Save alert to database."""
        self._db.execute(
            """INSERT INTO tracking_alerts
               (id, player_id, player_name, sport, metric, change_pct,
                direction, current_value, baseline_value, game_id, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (alert.id, alert.player_id, alert.player_name,
             alert.sport.value if hasattr(alert.sport, 'value') else str(alert.sport),
             alert.metric, alert.change_pct, alert.direction,
             alert.current_value, alert.baseline_value, alert.game_id,
             alert.timestamp.isoformat())
        )
        self._db.commit()
    
    async def _fetch_latest_data(self) -> None:
        """Fetch latest tracking data from providers."""
        # In production, would fetch from:
        # - NFL Next Gen Stats API
        # - NBA Second Spectrum
        # - MLB Statcast
        # - NHL Edge
        
        # For now, simulate
        await self._simulate_data_fetch()
    
    async def _simulate_data_fetch(self) -> None:
        """Simulate data fetch for development."""
        # Mock data for key players
        pass
    
    def ingest_tracking_data(self, provider: str, data: Dict) -> None:
        """Ingest tracking data from provider."""
        sport = data.get("sport")
        player_id = data.get("player_id")
        metrics = data.get("metrics", {})
        game_id = data.get("game_id")
        date_str = data.get("date")
        date = datetime.fromisoformat(date_str) if date_str else datetime.utcnow()
        
        if player_id:
            self.update_player_metrics(player_id, metrics, game_id, date)
    
    async def _analyze_trends(self) -> None:
        """Analyze trends for all players."""
        for profile in self._players.values():
            if len(self._game_data[profile.player_id]) < self.min_games_for_trend:
                continue
            
            recent_games = self._game_data[profile.player_id][-self.min_games_for_trend:]
            
            # Check key metrics for trends
            key_metrics = self._get_key_metrics(profile.sport)
            
            for metric in key_metrics:
                values = [g.metrics.get(metric, 0) for g in recent_games 
                         if metric in g.metrics]
                
                if len(values) >= self.min_games_for_trend:
                    # Linear trend
                    trend = self._calculate_trend(values)
                    if abs(trend) > 0.05:  # 5% per game
                        profile.recent_trend = "improving" if trend > 0 else "declining"
    
    def _get_key_metrics(self, sport: Sport) -> List[str]:
        """Get key metrics to track by sport."""
        if sport == Sport.NFL:
            return ["separation", "yac", "speed", "target_share", "air_yards_share"]
        elif sport == Sport.NBA:
            return ["distance_covered", "speed", "touches", "gravity", "spacing"]
        elif sport == Sport.MLB:
            return ["exit_velo", "launch_angle", "hard_hit_rate", "barrel_rate", "spin_rate"]
        elif sport == Sport.NHL:
            return ["skating_speed", "shot_velocity", "shift_length", "zone_entries"]
        return []
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate linear trend slope."""
        if len(values) < 2:
            return 0.0
        
        n = len(values)
        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(values) / n
        
        numerator = sum((x[i] - x_mean) * (values[i] - y_mean) for i in range(n))
        denominator = sum((x[i] - x_mean) ** 2 for i in range(n))
        
        return numerator / denominator if denominator != 0 else 0.0
    
    async def _cleanup_old_data(self) -> None:
        """Clean up old data."""
        cutoff = datetime.utcnow() - timedelta(days=90)
        
        self._db.execute(
            "DELETE FROM game_tracking_data WHERE date < ?",
            (cutoff.isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_player_summary(self, player_id: str) -> Optional[Dict]:
        """Get player summary for display."""
        profile = self._players.get(player_id)
        if not profile:
            return None
        
        return {
            "player_id": profile.player_id,
            "name": profile.name,
            "sport": profile.sport.value if hasattr(profile.sport, 'value') else str(profile.sport),
            "team": profile.team,
            "position": profile.position,
            "season_averages": profile.season_averages,
            "last_game": profile.last_game_metrics,
            "trend": profile.recent_trend,
            "key_metrics": self._get_key_display_metrics(profile)
        }
    
    def _get_key_display_metrics(self, profile: PlayerTrackingProfile) -> Dict[str, float]:
        """Get key metrics for display."""
        if profile.sport == Sport.NFL:
            return {k: v for k, v in profile.season_averages.items() 
                   if k in ["separation", "yac", "speed", "target_share", "air_yards_share"]}
        elif profile.sport == Sport.NBA:
            return {k: v for k, v in profile.season_averages.items() 
                   if k in ["distance_covered", "speed", "touches", "gravity", "spacing"]}
        elif profile.sport == Sport.MLB:
            return {k: v for k, v in profile.season_averages.items() 
                   if k in ["exit_velo", "launch_angle", "hard_hit_rate", "barrel_rate"]}
        elif profile.sport == Sport.NHL:
            return {k: v for k, v in profile.season_averages.items() 
                   if k in ["skating_speed", "shot_velocity", "shift_length"]}
        return {}
    
    def get_player_game_log(self, player_id: str, games: int = 10) -> List[Dict]:
        """Get recent game log for player."""
        games_data = self._game_data.get(player_id, [])[-games:]
        return [
            {
                "game_id": g.game_id,
                "date": g.date.isoformat(),
                "metrics": g.metrics,
                "vs_season_avg": g.vs_season_avg
            }
            for g in reversed(games_data)
        ]
    
    def get_recent_alerts(self, hours: int = 24) -> List[TrackingAlert]:
        """Get recent tracking alerts."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [a for a in self._alerts if a.timestamp > cutoff]
    
    def get_trending_players(self, sport: Sport, direction: str = "improving",
                            limit: int = 10) -> List[Dict]:
        """Get players with strong trends."""
        trending = []
        for profile in self._players.values():
            if profile.sport == sport and profile.recent_trend == direction:
                trending.append({
                    "player_id": profile.player_id,
                    "name": profile.name,
                    "team": profile.team,
                    "position": profile.position,
                    "trend": profile.recent_trend,
                    "key_metrics": self._get_key_display_metrics(profile)
                })
        
        return trending[:limit]
    
    def get_metric_leaders(self, sport: Sport, metric: str, limit: int = 10) -> List[Dict]:
        """Get top players by metric."""
        players = [p for p in self._players.values() if p.sport == sport]
        players_with_metric = [(p, p.season_averages.get(metric, 0)) for p in players 
                              if metric in p.season_averages]
        
        players_with_metric.sort(key=lambda x: x[1], reverse=True)
        
        return [
            {"player_id": p.player_id, "name": p.name, "team": p.team, 
             "value": val}
            for p, val in players_with_metric[:limit]
        ]


# ============================================================
# Convenience
# ============================================================

async def create_player_tracking_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> PlayerTrackingAgent:
    """Create and start player tracking agent."""
    agent_config = AgentConfig(
        name="player_tracking",
        interval_seconds=3600,
        config=config or {}
    )
    agent = PlayerTrackingAgent(agent_config, event_bus)
    await agent.start()
    return agent