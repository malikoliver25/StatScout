"""
Live Betting Agent - In-play edges (momentum, timeouts, scoring runs).
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import math

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..domain.services import calculate_kelly
from ..notify import send_agent_alert, send_line_move_alert
from ..fetch.espn import live_minute, scoreboard, boxscore_player_stats
from ..fetch.odds import live_odds
from .. import db as dbmod


class LiveTriggerType(str, Enum):
    """Types of live betting triggers."""
    MOMENTUM_SHIFT = "momentum_shift"
    TIMEOUT_MOMENTUM = "timeout_momentum"
    SCORING_RUN = "scoring_run"
    KEY_PLAYER_INJURY = "key_player_injury"
    FOUL_TROUBLE = "foul_trouble"
    GOALIE_PULLED = "goalie_pulled"
    POWER_PLAY = "power_play"
    MOMENTUM_REVERSAL = "momentum_reversal"


@dataclass
class LiveGameState:
    """Current state of a live game."""
    event_id: str
    sport: str
    home_team: str
    away_team: str
    home_score: int = 0
    away_score: int = 0
    period: str = ""  # Q1, Q2, H1, H2, OT, etc.
    time_remaining: str = ""  # "10:30" format
    game_clock_seconds: int = 0
    status: str = "pre"  # pre, live, halftime, final
    
    # Momentum tracking
    home_momentum: float = 0.0  # -1 to 1
    away_momentum: float = 0.0
    last_scoring_play: Optional[datetime] = None
    scoring_run: Dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})
    
    # Timeouts
    home_timeouts_remaining: int = 0
    away_timeouts_remaining: int = 0
    last_timeout: Optional[datetime] = None
    
    # Player status
    key_players_out: List[str] = field(default_factory=list)
    foul_trouble: List[str] = field(default_factory=list)
    
    # Odds
    live_odds: Dict[str, Any] = field(default_factory=dict)
    
    last_update: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LiveBettingConfig:
    """Configuration for Live Betting Agent."""
    # Sports to watch live
    sports: List[str] = field(default_factory=lambda: [
        "americanfootball_nfl", "basketball_nba", "basketball_ncaab",
        "icehockey_nhl", "americanfootball_ncaaf"
    ])
    
    # Markets to bet live
    markets: List[str] = field(default_factory=lambda: [
        "spreads", "totals", "h2h"
    ])
    
    # Trigger thresholds
    momentum_threshold: float = 0.6
    scoring_run_threshold: int = 8  # Points unanswered
    timeout_momentum_window_seconds: int = 120
    scoring_run_window_seconds: int = 180
    foul_trouble_threshold: int = 4  # Fouls in NBA
    
    # Odds movement
    min_live_edge: float = 0.04  # Higher edge required live
    min_model_prob_live: float = 0.58
    max_live_odds_age_seconds: int = 30
    
    # Sizing
    kelly_fraction_live: float = 0.15  # More conservative live
    max_live_units_per_game: float = 3.0
    max_live_exposure_pct: float = 0.10  # 10% of bankroll
    
    # Polling
    live_poll_interval_seconds: int = 10
    pregame_poll_interval_seconds: int = 60


class LiveBettingAgent(BaseAgent):
    """
    Live Betting Agent - In-play edges.
    
    Detects:
    - Momentum shifts after scoring runs
    - Timeout momentum (team scores after opponent timeout)
    - Key player injuries/foul trouble
    - Goalie pulled (NHL)
    - Power plays (NHL)
    - Scoring runs (unanswered points)
    - Momentum reversals
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.lb_config = LiveBettingConfig(**config.config.get("live_betting", {}))
        self._db = None
        self.tracked_games: Dict[str, LiveGameState] = {}
        self._odds_cache: Dict[str, Any] = {}
        self._live_task: Optional[asyncio.Task] = None
        self._portfolio_state = None  # Will be set from PortfolioManager
    
    async def _on_start(self) -> None:
        """Initialize live betting agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("game.live", self._on_game_live)
            self.event_bus.subscribe("odds.live", self._on_live_odds)
            self.event_bus.subscribe("portfolio.state", self._on_portfolio_state)
            self.event_bus.subscribe("injury.alert", self._on_injury_alert)
        
        # Start live monitoring
        self._live_task = asyncio.create_task(self._live_monitoring_loop())
        
        send_agent_alert(
            self.config.name, "started",
            f"Live Betting started - monitoring {len(self.lb_config.sports)} sports",
            priority=2
        )
    
    async def _on_stop(self) -> None:
        if self._live_task:
            self._live_task.cancel()
            try:
                await self._live_task
            except asyncio.CancelledError:
                pass
        
        send_agent_alert(
            self.config.name, "stopped",
            "Live Betting stopped",
            priority=2
        )
    
    async def _run_once(self) -> None:
        """Periodic check for pre-game opportunities."""
        await self._scan_upcoming_games()
        await self._cleanup_finished_games()
    
    # ============================================================
    # Live Monitoring Loop
    # ============================================================
    
    async def _live_monitoring_loop(self) -> None:
        """Continuous live monitoring."""
        while not self._stop_event.is_set():
            try:
                await self._poll_live_games()
            except Exception as e:
                print(f"Error in live monitoring: {e}")
            
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.lb_config.live_poll_interval_seconds
                )
                break
            except asyncio.TimeoutError:
                continue
    
    async def _poll_live_games(self) -> None:
        """Poll live games for all configured sports."""
        for sport in self.lb_config.sports:
            try:
                # Get live games from ESPN
                data = scoreboard(sport)
                
                for event in data.get("events", []):
                    event_id = event.get("id")
                    if not event_id:
                        continue
                    
                    comp = event.get("competitions", [{}])[0]
                    status = comp.get("status", {}).get("type", {}).get("name", "")
                    
                    if status in ["STATUS_IN_PROGRESS", "STATUS_HALFTIME"]:
                        await self._update_game_state(sport, event)
                    elif status == "STATUS_FINAL":
                        await self._finalize_game(event_id)
                        
            except Exception as e:
                print(f"Error polling live games for {sport}: {e}")
    
    async def _update_game_state(self, sport: str, event: Dict) -> None:
        """Update game state from ESPN data."""
        event_id = event.get("id")
        if not event_id:
            return
        
        comp = event.get("competitions", [{}])[0]
        
        # Get or create game state
        if event_id not in self.tracked_games:
            self.tracked_games[event_id] = LiveGameState(
                event_id=event_id,
                sport=sport,
                home_team=comp.get("competitors", [{}])[0].get("team", {}).get("abbreviation", ""),
                away_team=comp.get("competitors", [{}])[1].get("team", {}).get("abbreviation", "") if len(comp.get("competitors", [])) > 1 else "",
            )
        
        game = self.tracked_games[event_id]
        
        # Update scores
        competitors = comp.get("competitors", [])
        if len(competitors) >= 2:
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            
            if home:
                new_score = home.get("score", 0)
                if new_score != game.home_score:
                    await self._on_scoring_play(game, "home", new_score - game.home_score)
                    game.home_score = new_score
            
            if away:
                new_score = away.get("score", 0)
                if new_score != game.away_score:
                    await self._on_scoring_play(game, "away", new_score - game.away_score)
                    game.away_score = new_score
        
        # Update game clock
        status = comp.get("status", {})
        game.clock = status.get("displayClock", "")
        game.period = status.get("period", 0)
        game.status = status.get("type", {}).get("name", "live")
        
        # Fetch live odds
        await self._fetch_live_odds(game)
        
        # Analyze for triggers
        await self._analyze_triggers(game)
        
        game.last_update = datetime.utcnow()
    
    async def _on_scoring_play(self, game: LiveGameState, team: str, points: int) -> None:
        """Handle scoring play - update momentum and check for runs."""
        now = datetime.utcnow()
        game.last_scoring_play = now
        
        if team == "home":
            game.scoring_run["home"] += points
            game.scoring_run["away"] = 0  # Reset opponent run
        else:
            game.scoring_run["away"] += points
            game.scoring_run["home"] = 0
        
        # Update momentum (simple exponential moving average)
        alpha = 0.3
        if team == "home":
            game.home_momentum = alpha * 1.0 + (1 - alpha) * game.home_momentum
            game.away_momentum *= 0.7  # Decay opponent momentum
        else:
            game.away_momentum = alpha * 1.0 + (1 - alpha) * game.away_momentum
            game.home_momentum *= 0.7
        
        # Check for scoring run trigger
        run = game.scoring_run["home"] if points > 0 and team == "home" else game.scoring_run["away"]
        if run >= self.lb_config.scoring_run_threshold:
            await self._trigger_scoring_run(game, team, run)
    
    async def _trigger_scoring_run(self, game: LiveGameState, team: str, points: int) -> None:
        """Trigger scoring run alert."""
        alert_key = f"scoring_run_{game.event_id}_{team}_{game.scoring_run[team]}"
        
        send_agent_alert(
            self.config.name, "milestone",
            f"SCORING RUN: {game.home_team if team == 'home' else game.away_team} "
            f"on {points}-0 run in {game.sport} ({game.home_score}-{game.away_score})",
            priority=3,
            details={
                "event_id": game.event_id,
                "team": team,
                "points": points,
                "score": f"{game.home_score}-{game.away_score}",
                "time_remaining": game.clock,
            }
        )
        
        # Check for live betting opportunity
        await self._evaluate_live_bet(game, "scoring_run", team)
    
    async def _evaluate_live_bet(
        self,
        game: LiveGameState,
        trigger_type: str,
        trigger_side: str
    ) -> None:
        """Evaluate if we should place a live bet."""
        # Check portfolio limits
        if self._portfolio_state:
            if self._portfolio_state.current_drawdown >= 0.15:
                return  # Too much drawdown
        
        # Get current live odds for relevant markets
        for market_type in self.lb_config.markets:
            odds = game.live_odds.get(market_type, {})
            if not odds:
                continue
            
            # Evaluate edge
            # In production: use live model to calculate edge
            # For now, simplified check
            edge = await self._calculate_live_edge(game, market_type, trigger_type, trigger_side)
            
            if edge >= self.lb_config.min_live_edge:
                # Place bet (would publish to portfolio manager)
                await self.event_bus.publish("live.bet_opportunity", {
                    "event_id": game.event_id,
                    "sport": game.sport,
                    "market": market_type,
                    "trigger_type": trigger_type,
                    "trigger_side": trigger_side,
                    "edge": edge,
                    "home_score": game.home_score,
                    "away_score": game.away_score,
                    "time_remaining": game.clock,
                })
    
    async def _calculate_live_edge(
        self,
        game: LiveGameState,
        market_type: str,
        trigger_type: str,
        trigger_side: str
    ) -> float:
        """Calculate live edge for a market."""
        # In production: use live model
        # For now: simplified heuristic
        base_edge = 0.0
        
        if trigger_type == "scoring_run":
            base_edge = 0.05  # 5% edge from scoring run
        elif trigger_type == "momentum_shift":
            base_edge = 0.04
        elif trigger_type == "key_player_injury":
            base_edge = 0.06
        elif trigger_type == "foul_trouble":
            base_edge = 0.03
        
        # Adjust for time remaining
        time_factor = self._get_time_factor(game)
        return base_edge * time_factor
    
    def _get_time_factor(self, game: LiveGameState) -> float:
        """Adjust edge based on time remaining."""
        # More time = more variance = lower edge
        try:
            if ":" in game.clock:
                minutes, seconds = map(int, game.clock.split(":"))
                total_seconds = minutes * 60 + seconds
                
                if game.sport in ["basketball_nba", "basketball_ncaab"]:
                    # NBA: 48 min regulation
                    total_game = 48 * 60
                elif game.sport in ["americanfootball_nfl", "americanfootball_ncaaf"]:
                    total_game = 60 * 60
                else:
                    total_game = 60 * 60
                
                remaining_pct = total_seconds / total_game
                return max(0.5, min(1.5, 2 - remaining_pct))
        except Exception:
            pass
        return 1.0
    
    async def _analyze_triggers(self, game: LiveGameState) -> None:
        """Analyze all triggers for a game."""
        # Momentum shift
        if game.home_momentum >= self.lb_config.momentum_threshold:
            await self._check_momentum_shift(game, "home")
        if game.away_momentum >= self.lb_config.momentum_threshold:
            await self._check_momentum_shift(game, "away")
        
        # Check for key player injuries (from injury alerts)
        # Check foul trouble (NBA)
        if game.sport in ["basketball_nba", "basketball_ncaab"]:
            for player in game.foul_trouble:
                if player not in getattr(game, '_alerted_foul_trouble', set()):
                    await self._trigger_foul_trouble(game, player)
    
    async def _check_momentum_shift(self, game: LiveGameState, team: str) -> None:
        """Check for momentum shift trigger."""
        alert_key = f"momentum_{game.event_id}_{team}"
        
        await self.event_bus.publish("live.trigger", {
            "type": "momentum_shift",
            "event_id": game.event_id,
            "team": team,
            "momentum": game.home_momentum if team == "home" else game.away_momentum,
            "score": f"{game.home_score}-{game.away_score}",
        })
    
    async def _trigger_foul_trouble(self, game: LiveGameState, player: str) -> None:
        """Trigger foul trouble alert."""
        send_agent_alert(
            self.config.name, "alert",
            f"FOUL TROUBLE: {player} in {game.sport} ({game.home_score}-{game.away_score})",
            priority=3,
            details={"event_id": game.event_id, "player": player}
        )
    
    async def _on_injury_alert(self, event: Event) -> None:
        """Handle injury alert from Line Watcher."""
        data = event.data
        event_id = data.get("event_id")
        player = data.get("player")
        team = data.get("team")
        
        if event_id in self.tracked_games:
            game = self.tracked_games[event_id]
            game.key_players_out.append(player)
            
            await self._evaluate_live_bet(game, "key_player_injury", team)
    
    async def _fetch_live_odds(self, game: LiveGameState) -> None:
        """Fetch live odds for a game."""
        try:
            # In production: fetch from live odds API
            # For now, skip
            pass
        except Exception:
            pass
    
    async def _scan_upcoming_games(self) -> None:
        """Scan for upcoming games to prepare."""
        for sport in self.lb_config.sports:
            try:
                data = scoreboard(sport)
                for event in data.get("events", []):
                    status = event.get("competitions", [{}])[0].get("status", {}).get("type", {}).get("name", "")
                    if status == "STATUS_SCHEDULED":
                        event_id = event.get("id")
                        if event_id and event_id not in self.tracked_games:
                            # Pre-load game state
                            comp = event.get("competitions", [{}])[0]
                            competitors = comp.get("competitors", [])
                            if len(competitors) >= 2:
                                home = next((c for c in competitors if c.get("homeAway") == "home"), None)
                                away = next((c for c in competitors if c.get("homeAway") == "away"), None)
                                if home and away:
                                    self.tracked_games[event_id] = LiveGameState(
                                        event_id=event_id,
                                        sport=sport,
                                        home_team=home.get("team", {}).get("abbreviation", ""),
                                        away_team=away.get("team", {}).get("abbreviation", ""),
                                        last_update=datetime.fromisoformat(
                                            event.get("date", "").replace("Z", "+00:00")
                                        ) if event.get("date") else datetime.utcnow(),
                                    )
            except Exception as e:
                print(f"Error scanning upcoming games for {sport}: {e}")
    
    async def _cleanup_finished_games(self) -> None:
        """Remove finished games from tracking."""
        for event_id, game in list(self.tracked_games.items()):
            if game.status == "final":
                del self.tracked_games[event_id]
    
    async def _on_game_live(self, event: Event) -> None:
        """Handle game live event."""
        pass
    
    async def _on_live_odds(self, event: Event) -> None:
        """Handle live odds update."""
        pass
    
    async def _on_portfolio_state(self, event: Event) -> None:
        """Update portfolio state from Portfolio Manager."""
        self._portfolio_state = type('PortfolioState', (), event.data)()
    
    async def _on_injury_alert(self, event: Event) -> None:
        """Handle injury alert."""
        pass
    
    async def _finalize_game(self, event_id: str) -> None:
        """Clean up after game ends."""
        if event_id in self.tracked_games:
            del self.tracked_games[event_id]
    
    def get_live_games(self) -> List[Dict]:
        """Get currently tracked live games."""
        return [
            {
                "event_id": gid,
                "sport": g.sport,
                "home": f"{g.home_team} {g.home_score}",
                "away": f"{g.away_team} {g.away_score}",
                "period": g.period,
                "clock": g.clock,
                "home_momentum": g.home_momentum,
                "away_momentum": g.away_momentum,
                "scoring_run": g.scoring_run,
                "status": g.status,
            }
            for gid, g in self.tracked_games.items()
            if g.status in ["live", "halftime"]
        ]


async def create_live_betting(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    lb_config: Dict = None
) -> LiveBettingAgent:
    """Create and start Live Betting agent."""
    if config is None:
        config = AgentConfig(
            name="LiveBetting",
            interval_seconds=60,
            config={"live_betting": lb_config or {}}
        )
    
    agent = LiveBettingAgent(config, event_bus)
    await agent.start()
    return agent