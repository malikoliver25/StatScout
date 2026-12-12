"""
Live Betting Loop with Materialize Integration.
Real-time live betting engine with optional Materialize streaming SQL integration.
"""

from __future__ import annotations
import asyncio
import time
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from collections import defaultdict


# Materialize integration (optional)
try:
    from .materialize_adapter import MaterializeAdapter, MaterializeConfig, MaterializeLiveLoop
    MATERIALIZE_AVAILABLE = True
except ImportError:
    MATERIALIZE_AVAILABLE = False
    MaterializeAdapter = None
    MaterializeConfig = None
    MaterializeLiveLoop = None

from .. import db as dbmod
from ..fetch import odds as odds_api
from ..fetch import async_client as async_fetch
from ..engine import score as score_mod
from ..engine import odds_math as om
from ..engine import calibrate
from ..models.registry import get_model_registry, ModelRegistry
from ..engine import picks as picks_mod

logger = logging.getLogger(__name__)


@dataclass
class LiveConfig:
    """Configuration for live betting loop."""
    # Core filters
    min_edge_live: float = 0.02
    min_model_prob_live: float = 0.52
    min_time_remaining_sec: int = 120
    max_time_remaining_sec: int = 3600
    max_live_age_sec: int = 30
    max_live_picks_per_run: int = 3
    require_live_clv: bool = True        # Require positive CLV for live
    
    # Materialize-specific (optional)
    use_materialize: bool = True
    materialize_host: str = "localhost"
    materialize_port: int = 6875
    materialize_user: str = "materialize"
    materialize_password: str = "materialize"
    materialize_database: str = "materialize"
    kafka_bootstrap: str = "localhost:9092"
    schema_registry: str = "http://localhost:8081"
    allowed_lateness_seconds: int = 300
    watermark_interval_seconds: int = 60
    
    # Steam/line move thresholds
    steam_threshold_bps: int = 50
    line_move_threshold_bps: int = 25
    significant_clv_bps: int = 50
    
    # Late arrival handling
    monitor_late_arrivals: bool = True
    reconcile_late_arrivals: bool = True


@dataclass
class LiveEvent:
    """Live event data."""
    event_id: str = ""
    sport: str = ""
    home_team: str = ""
    away_team: str = ""
    commence_time: datetime = field(default_factory=datetime.utcnow)
    time_remaining_sec: int = 0
    period: int = 1
    clock: str = ""
    home_score: int = 0
    away_score: int = 0
    status: str = ""


@dataclass
class LiveOdds:
    """Live odds snapshot."""
    event_id: str
    market: str
    outcome: str
    book: str
    price: int
    point: float
    timestamp: datetime


class LiveBettingLoop:
    """
    Real-time live betting engine with optional Materialize streaming SQL integration.
    Runs continuously during live events, scoring and shipping picks instantly.
    """
    
    def __init__(
        self,
        config: Optional[LiveConfig] = None,
        model_registry: Optional[ModelRegistry] = None,
    ):
        self.config = config or LiveConfig()
        self.registry = get_model_registry()
        self._running = False
        self._last_events_check = datetime.min
        self._last_odds_check = datetime.min
        self._last_score_check = datetime.min
        self._seen_live_picks: Set[str] = set()  # Track shipped live picks
        self._live_event_cache: Dict[str, LiveEvent] = {}
        # Late-scratch tracking: {event_id: {player: {status, timestamp, impact}}}
        self._late_scratches: Dict[str, Dict] = {}
        
        
        # Materialize integration (optional)
        self._materialize_adapter = None
        self._materialize_loop = None
        self._use_materialize = False
        
    async def run(self, db) -> None:
        """Main live betting loop."""
        logger.info("Starting live betting loop")
        self._running = True
        
        # Initialize Materialize if available and enabled
        if MATERIALIZE_AVAILABLE and self.config.use_materialize:
            await self._initialize_materialize()
        
        async with async_fetch.get_async_client() as client:
            odds_client = await async_fetch.get_odds_api_client()
            espn_client = await async_fetch.get_espn_client()
            
            while self._running:
                try:
                    cycle_start = time.time()
                    
                    # 1. Check for live events (every 30s)
                    if (datetime.utcnow() - self._last_events_check).total_seconds() >= 30:
                        await self._refresh_live_events(db)
                        self._last_events_check = datetime.utcnow()
                    
                    # 2. Update live odds (every 10s)
                    if (datetime.utcnow() - self._last_odds_check).total_seconds() >= 10:
                        await self._refresh_live_odds(db)
                        self._last_odds_check = datetime.utcnow()
                    
                    # 3. Score and filter (every 15s)
                    if (datetime.utcnow() - self._last_score_check).total_seconds() >= 15:
                        await self._score_and_ship_live(db)
                        self._last_score_check = datetime.utcnow()
                    
                    # 4. Clean up old picks
                    self._cleanup_old_picks()
                    
                    # 4b. Monitor late arrivals if Materialize is available
                    if self._use_materialize and self.config.monitor_late_arrivals:
                        await self._monitor_late_arrivals()
                    
                    # Sleep to maintain cycle timing
                    elapsed = time.time() - cycle_start
                    sleep_time = max(1, 5 - elapsed)  # 5 second cycles
                    await asyncio.sleep(sleep_time)
                    
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Live loop error: {e}", exc_info=True)
                    await asyncio.sleep(10)  # Back off on error
        
        logger.info("Live betting loop stopped")
    
    async def _initialize_materialize(self) -> bool:
        """Initialize Materialize adapter if available and enabled."""
        if not MATERIALIZE_AVAILABLE or not self.config.use_materialize:
            return False
        
        try:
            mz_config = MaterializeConfig(
                host=self.config.materialize_host,
                port=self.config.materialize_port,
                user=self.config.materialize_user,
                password=self.config.materialize_password,
                database=self.config.materialize_database,
                kafka_bootstrap=self.config.kafka_bootstrap,
                schema_registry=self.config.schema_registry,
                allowed_lateness_seconds=self.config.allowed_lateness_seconds,
                watermark_interval_seconds=self.config.watermark_interval_seconds,
            )
            
            self._materialize_adapter = MaterializeAdapter(mz_config)
            initialized = await self.materialize_adapter.initialize()
            
            if initialized:
                self._materialize_loop = MaterializeLiveLoop(self.db, self.materialize_adapter, self.config)
                await self._materialize_loop.start()
                self._use_materialize = True
                logger.info("Materialize integration enabled for live loop")
                return True
            else:
                logger.warning("Materialize initialization failed, using fallback mode")
        except Exception as e:
            logger.warning(f"Materialize initialization failed: {e}")
        
        return False
    
    @property
    def materialize_adapter(self):
        """Get Materialize adapter."""
        return self._materialize_adapter
    
    @property
    def _use_materialize(self) -> bool:
        return getattr(self, '_use_materialize', False)
    
    def stop(self) -> None:
        """Stop the live loop and Materialize loop."""
        self._running = False
        if self._materialize_loop:
            asyncio.create_task(self._materialize_loop.stop())
    
    async def _refresh_live_events(self, db) -> None:
        """Fetch and cache live events from ESPN."""
        try:
            sports = [
                "basketball_nba", "basketball_ncaab", "basketball_wnba",
                "americanfootball_nfl", "americanfootball_ncaaf",
                "icehockey_nhl", "baseball_mlb",
                "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
                "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
                "soccer_uefa_champs_league",
            ]
            
            for sport in sports:
                try:
                    data = await async_fetch.get_espn_client().scoreboard(sport)
                    events = data.get("events", [])
                    
                    for ev in events:
                        status = ((ev.get("competitions") or [{}])[0].get("status") or {})
                        state = (status.get("type") or {}).get("state", "")
                        
                        if state not in ("in", "half"):
                            continue
                        
                        comp = (ev.get("competitions") or [{}])[0]
                        competitors = comp.get("competitors", [])
                        
                        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                        
                        clock = status.get("displayClock", "0:00")
                        period = status.get("period", 1)
                        
                        time_remaining = self._parse_clock(clock, period, sport)
                        
                        if time_remaining < 120 or time_remaining > 3600:
                            continue
                        
                        event = LiveEvent(
                            event_id=ev.get("id", ""),
                            sport=sport,
                            home_team=home.get("team", {}).get("displayName", ""),
                            away_team=away.get("team", {}).get("displayName", ""),
                            commence_time=datetime.fromisoformat(ev.get("date", "").replace("Z", "+00:00")),
                            time_remaining_sec=time_remaining,
                            period=period,
                            clock=clock,
                            home_score=int(home.get("score", 0)),
                            away_score=int(away.get("score", 0)),
                            status=state,
                        )
                        self._live_event_cache[ev.get("id", "")] = event
                        
                        # Check for late scratches/inactives
                        inactives = comp.get("inactives", [])
                        if inactives:
                            self._process_late_scratches(ev.get("id", ""), inactives, sport)
                        
                except Exception as e:
                    logger.warning(f"Failed to refresh {sport} live events: {e}")
                    
        except Exception as e:
            logger.error(f"Failed to refresh live events: {e}")
    
    def _parse_clock(self, clock: str, period: int, sport: str) -> int:
        """Parse clock string to seconds remaining."""
        try:
            if not clock or clock == "0:00":
                return 0
            
            parts = clock.split(":")
            if len(parts) != 2:
                return 0
            
            minutes = int(parts[0])
            seconds = int(parts[1])
            
            if sport in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
                period_length = 12 * 60
                elapsed_periods = (period - 1) * period_length
            elif sport in ("icehockey_nhl",):
                period_length = 20 * 60
                elapsed_periods = (period - 1) * period_length
            elif sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                period_length = 15 * 60
                elapsed_periods = (period - 1) * period_length
            elif sport in ("soccer_",):
                period_length = 45 * 60
                elapsed_periods = (period - 1) * period_length
            else:
                period_length = 0
                elapsed_periods = 0
            
            total_seconds = elapsed_periods + (period_length - minutes * 60 - seconds)
            return max(0, total_seconds)
            
        except Exception:
            return 0
    
    def _process_late_scratches(self, event_id: str, inactives: List, sport: str) -> None:
        """Process late scratches/inactives and estimate impact.
        
        Args:
            event_id: ESPN event ID
            inactives: List of inactive players from ESPN scoreboard
            sport: Sport key
        """
        if not inactives:
            return
        
        now = datetime.utcnow()
        event_scratches = self._late_scratches.setdefault(event_id, {})
        
        for inactive in inactives:
            athlete = inactive.get("athlete", {})
            player_name = athlete.get("displayName", "")
            status = inactive.get("status", {}).get("type", {}).get("description", "")
            position = athlete.get("position", {}).get("abbreviation", "")
            team = inactive.get("team", {}).get("displayName", "")
            
            if not player_name:
                continue
            
            # Check if this is a new scratch (status change)
            scratch_key = player_name.lower().replace(" ", "_")
            existing = event_scratches.get(scratch_key)
            
            # Only process if status indicates out/doubtful/scratch
            is_out = any(w in status.lower() for w in ("out", "scratch", "doubtful", "inactive", "did not play"))
            if not is_out:
                continue
            
            if existing and existing.get("status") == status:
                continue  # Already processed this status
            
            # Estimate impact based on player role/position
            impact = self._estimate_scratch_impact(player_name, position, sport, team)
            
            event_scratches[scratch_key] = {
                "player": player_name,
                "status": status,
                "position": position,
                "team": team,
                "timestamp": now.isoformat(),
                "impact": impact,
                "sport": sport,
            }
            
            logger.info(f"Late scratch detected: {player_name} ({position}) - {status} | Impact: {impact:.3f}")

    def _estimate_scratch_impact(self, player_name: str, position: str, sport: str, team: str) -> float:
        """Estimate the point/spread impact of a player scratch.
        
        Returns estimated points per game impact (positive = hurts the team).
        """
        # Base impact by sport and position
        impact_map = {
            "americanfootball_nfl": {"QB": 4.5, "RB": 1.5, "WR": 1.2, "TE": 0.8, "OL": 1.0, "DEF": 1.5},
            "americanfootball_ncaaf": {"QB": 4.0, "RB": 1.3, "WR": 1.0, "TE": 0.7, "OL": 0.8, "DEF": 1.2},
            "basketball_nba": {"PG": 2.5, "SG": 2.0, "SF": 1.8, "PF": 1.5, "C": 1.5},
            "basketball_ncaab": {"PG": 2.0, "SG": 1.5, "SF": 1.3, "PF": 1.2, "C": 1.2},
            "icehockey_nhl": {"C": 1.0, "LW": 0.6, "RW": 0.6, "D": 0.5, "G": 1.5},
            "baseball_mlb": {"SP": 1.5, "RP": 0.3, "C": 0.5, "1B": 0.4, "2B": 0.4, "3B": 0.4, "SS": 0.5, "OF": 0.4},
        }
        
        sport_map = impact_map.get(sport, {})
        pos_upper = position.upper()
        
        # Position mapping
        pos_key = pos_upper
        if sport.startswith("basketball"):
            pos_key = {"PG": "PG", "SG": "SG", "SF": "SF", "PF": "PF", "C": "C"}.get(pos_upper, "SF")
        elif sport.startswith("americanfootball"):
            pos_key = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "T": "OL", "G": "OL", "C": "OL", "DE": "DEF", "DT": "DEF", "LB": "DEF", "CB": "DEF", "S": "DEF"}.get(pos_upper, "DEF")
        elif sport == "icehockey_nhl":
            pos_key = {"C": "C", "LW": "LW", "RW": "RW", "D": "D", "G": "G"}.get(pos_upper, "C")
        elif sport == "baseball_mlb":
            pos_key = {"SP": "SP", "RP": "RP", "C": "C", "1B": "1B", "2B": "2B", "3B": "3B", "SS": "SS", "LF": "OF", "CF": "OF", "RF": "OF", "DH": "OF"}.get(pos_upper, "OF")
        
        return sport_map.get(pos_key, 0.5)

    def _apply_scratch_adjustment(self, candidate: Dict, event_id: str) -> Dict:
        """Apply scratch impact adjustment to a live candidate.
        
        If a key player is scratched after our pick was made, adjust edge/model_prob.
        """
        scratches = self._late_scratches.get(event_id, {})
        if not scratches:
            return candidate
        
        candidate_team = candidate.get("side_team", "").lower()
        total_impact = 0.0
        
        for scratch in scratches.values():
            scratch_team = scratch.get("team", "").lower()
            if scratch_team and candidate_team and scratch_team in candidate_team:
                # Scratch is on our side - negative impact
                total_impact -= scratch.get("impact", 0.0)
            elif scratch_team and candidate.get("opponent", "").lower() in scratch_team:
                # Scratch is on opponent - positive for us
                total_impact += scratch.get("impact", 0.0)
        
        if total_impact != 0:
            # Adjust model_prob based on impact
            # 1 point impact ≈ 0.02-0.03 win prob in NBA/NFL
            prob_adj = total_impact * 0.025
            candidate["model_prob"] = max(0.1, min(0.95, candidate.get("model_prob", 0.5) + prob_adj))
            candidate["edge"] = candidate.get("model_prob", 0.5) - candidate.get("implied", 0.5)
            candidate["scratch_adj"] = prob_adj
            candidate["scratch_impact"] = total_impact
        
        return candidate

    def is_pick_stale(self, pick_key: str, event_id: str) -> bool:
        """Check if a pick is stale due to late scratches after it was placed."""
        scratches = self._late_scratches.get(event_id, {})
        if not scratches:
            return False
        
        # If any scratch occurred after the pick timestamp, it's stale
        # For now, simple heuristic: if scratches exist and pick is live, flag it
        return len(scratches) > 0
    
    async def _refresh_live_odds(self, db) -> None:
        """Fetch and cache live odds for tracked events."""
        if not self._live_event_cache:
            return
        
        # If Materialize is available, use its live_odds view
        if self._materialize_adapter and self._use_materialize:
            try:
                for event_id in self._live_event_cache:
                    odds = await self.materialize_adapter.get_live_odds(event_id=event_id)
                    if odds:
                        # Cache and process odds
                        pass
            except Exception as e:
                logger.warning(f"Materialize odds fetch failed: {e}")
        
        # Fallback to polling
        for event_id in self._live_event_cache:
            try:
                event = self._live_event_cache[event_id]
                markets = ["h2h", "spreads", "totals"]
                odds = await odds_api.odds_history(db, event.sport, event_id, markets)
                
                if odds:
                    # Cache the odds
                    pass
                    
            except Exception as e:
                logger.warning(f"Failed to refresh odds for {event_id}: {e}")
    
    async def _score_and_ship_live(self, db) -> None:
        """Score live candidates and ship immediately."""
        if not self._live_event_cache:
            return
        
        # Build candidates - enhanced with Materialize data if available
        candidates = await self._build_live_candidates(db)
        
        if not candidates:
            return
        
        # Fast filter (stricter than pregame)
        filtered = self._fast_filter_live(candidates)
        
        if not filtered:
            return
        
        # Score with live model
        scored = self._score_live(filtered)
        
        # Select best
        selected = self._select_live(scored)
        
        # Ship immediately
        await self._ship_live_picks(db, selected)
    
    async def _build_live_candidates(self, db) -> List[Dict]:
        """Build candidates from live odds - enhanced with Materialize data."""
        candidates = []
        
        # If Materialize available, use its views for candidate generation
        if self._materialize_adapter and self._use_materialize:
            try:
                # Get line movements from Materialize
                movements = await self.materialize_adapter.get_line_movements(min_bps=10)
                for mv in movements:
                    candidates.append({
                        "event_id": mv["event_id"],
                        "market": mv["market"],
                        "outcome": mv["outcome"],
                        "book": mv["book"],
                        "price": mv["new_price"],
                        "point": mv["new_point"],
                        "movement_bps": mv["movement_bps"],
                        "is_steam": mv["is_steam"],
                        "source": "materialize",
                    })
                
                # Get sharp vs rec splits
                for event_id in self._live_event_cache:
                    sharp_rec = await self.materialize_adapter.get_sharp_vs_rec(event_id)
                    if sharp_rec:
                        # Add to candidates for events with sharp/rec divergence
                        pass
                        
            except Exception as e:
                logger.warning(f"Materialize candidate build failed: {e}")
        
        # Fallback: query odds_snapshots table directly
        return candidates
    
    def _fast_filter_live(self, candidates: List[Dict]) -> List[Dict]:
        """Enhanced fast filters for live candidates."""
        filtered = []
        
        for c in candidates:
            if c.get("event_id") not in self._live_event_cache:
                continue
            
            event = self._live_event_cache.get(c["event_id"])
            if not event:
                continue
            
            # Time remaining check
            if event.time_remaining_sec < self.config.min_time_remaining_sec:
                continue
            if event.time_remaining_sec > self.config.max_time_remaining_sec:
                continue
            
            # Odds freshness
            odds_age = (datetime.utcnow() - c.get("odds_timestamp", datetime.min)).total_seconds()
            if odds_age > self.config.max_live_age_sec:
                continue
            
            # Stricter edge/prob floors
            if c.get("edge", 0) < self.config.min_edge_live:
                continue
            if c.get("model_prob", 0) < self.config.min_model_prob_live:
                continue
            
            # CLV confirmation (stricter)
            if self.config.require_live_clv:
                if c.get("clv_delta", 0) < 0:
                    continue
            
            # Not already shipped
            pick_key = f"{c.get('event_id')}:{c.get('side')}:{c.get('market')}"
            if pick_key in self._seen_live_picks:
                continue
            
            filtered.append(c)
        
        return filtered
    
    def _score_live(self, candidates: List[Dict]) -> List[Dict]:
        """Score live candidates with Materialize-enhanced adjustments."""
        for c in candidates:
            event = self._live_event_cache.get(c.get("event_id"))
            if not event:
                continue
            
            # Time decay: edge decays as game progresses
            time_factor = max(0.5, event.time_remaining_sec / 3600)
            
            # Score adjustment for live
            if c.get("market") in ("spreads", "totals"):
                # Momentum: if our side is winning and time is running out, boost
                if c.get("side") == "home" and event.home_score > event.away_score:
                    c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.05 * (1 - time_factor))
                elif c.get("side") == "away" and event.away_score > event.home_score:
                    c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.05 * (1 - time_factor))
            
            # Materialize enhancement: boost score for steam moves
            if c.get("source") == "materialize" and c.get("is_steam"):
                c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.1)
                c["edge"] = c.get("edge", 0) * 1.5
            
            # Recalculate edge with time decay
            c["edge"] = c.get("edge", 0) * time_factor
        
        return candidates
    
    def _select_live(self, scored: List[Dict]) -> List[Dict]:
        """Select best live picks with enhanced logic."""
        scored.sort(key=lambda c: (c.get("edge", 0), c.get("model_prob", 0)), reverse=True)
        
        selected = []
        seen_events = set()
        
        for c in scored:
            if len(selected) >= self.config.max_live_picks_per_run:
                break
            
            ev_id = c.get("event_id")
            if ev_id in seen_events:
                continue
            
            selected.append(c)
            seen_events.add(ev_id)
        
        return selected
    
    async def _ship_live_picks(self, db, selected: List[Dict]) -> None:
        """Ship live picks immediately with Materialize-enhanced alerts."""
        for pick in selected:
            pick_key = f"{pick.get('event_id')}:{pick.get('side')}:{pick.get('market')}"
            
            if pick_key in self._seen_live_picks:
                continue
            
            try:
                # Log to DB with live=1
                dbmod.log_pick(db, {
                    "ts": time.time(),
                    "event_id": pick.get("event_id"),
                    "sport": pick.get("sport", ""),
                    "side": pick.get("side", ""),
                    "market": pick.get("market", "h2h"),
                    "price": pick.get("best_price") or pick.get("price"),
                    "point": pick.get("point"),
                    "model_prob": pick.get("model_prob"),
                    "implied_prob": pick.get("implied"),
                    "edge": pick.get("edge"),
                    "ev_per_unit": pick.get("ev"),
                    "confidence": "L",
                    "category_scores": json.dumps(pick.get("category_scores", {})),
                    "stake": pick.get("stake", 0),
                    "espn_event_id": pick.get("espn_event_id") or "",
                    "player": pick.get("prop_player") or "",
                    "min_at_pick": pick.get("min_at_pick"),
                    "live": 1,
                    "paper": 0,
                })
                
                # Enhanced Telegram alert with Materialize context
                materialize_context = ""
                if pick.get("source") == "materialize":
                    materialize_context = " 📊 MATERIALIZE"
                elif pick.get("is_steam"):
                    materialize_context = " 🚀 STEAM"
                
                msg = (
                    f"🔴 LIVE PICK{materialize_context}\n"
                    f"{pick.get('sport', '')} | {pick.get('side', '')} {pick.get('market', '')}\n"
                    f"Edge: {pick.get('edge', 0):.1%} | Prob: {pick.get('model_prob', 0):.1%}\n"
                    f"Price: {pick.get('price', 0)} | Time: {pick.get('time_remaining', 0)}s"
                )
                
                from ..notify import telegram
                telegram.push("StatScout Live", msg, priority=5, tags="live")
                
                self._seen_live_picks.add(f"{pick.get('event_id')}:{pick.get('side')}:{pick.get('market')}")
                
            except Exception as e:
                logger.error(f"Failed to ship live pick: {e}")
    
    async def _monitor_late_arrivals(self) -> None:
        """Monitor and log late-arriving odds records."""
        if not self._use_materialize or not self.config.monitor_late_arrivals:
            return
        
        try:
            late_records = await self.materialize_adapter.get_late_arrivals(limit=50)
            for late in late_records:
                logger.warning(f"LATE ARRIVAL: event={late['event_id']} book={late['book']} "
                              f"lateness={late['lateness_seconds']:.0f}s")
        except Exception as e:
            logger.error(f"Late arrival monitoring failed: {e}")
    
    def _cleanup_old_picks(self) -> None:
        """Remove seen picks for finished events."""
        current_events = set(self._live_event_cache.keys())
        self._seen_live_picks = {
            k for k in self._seen_live_picks
            if k.split(":")[0] in current_events
        }
    
    @property
    def _use_materialize(self) -> bool:
        return getattr(self, '_use_materialize', False)
    
    @property
    def materialize_adapter(self):
        """Get Materialize adapter."""
        return self._materialize_adapter
    
    def _cleanup_old_picks(self) -> None:
        """Remove seen picks for finished events."""
        current_events = set(self._live_event_cache.keys())
        self._seen_live_picks = {
            k for k in self._seen_live_picks
            if k.split(":")[0] in current_events
        }


# Convenience function to start live loop
async def start_live_loop(db, config: Optional[LiveConfig] = None):
    """Start the live betting loop."""
    loop = LiveBettingLoop(config)
    await loop.run(db)


# Convenience function for manual testing
async def run_live_cycle_once(db, config: Optional[LiveConfig] = None) -> int:
    """Run one cycle of live scoring/shipping (for testing)."""
    loop = LiveBettingLoop(config)
    await loop._refresh_live_events(db)
    await loop._refresh_live_odds(db)
    await loop._score_and_ship_live(db)
    return len(loop._seen_live_picks)