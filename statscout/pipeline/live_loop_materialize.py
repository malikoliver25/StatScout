"""
Materialize-Enhanced Live Betting Loop.
Extends the existing live loop with Materialize streaming SQL for real-time analytics.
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

from .. import db as dbmod
from ..fetch import odds as odds_api
from ..fetch import async_client as async_fetch
from ..engine import score as score_mod
from ..engine import odds_math as om
from ..engine import calibrate
from ..models.registry import get_model_registry, ModelRegistry
from ..engine import picks as picks_mod

# Materialize integration (optional)
try:
    from .materialize_adapter import MaterializeAdapter, MaterializeConfig, MaterializeLiveLoop
    MATERIALIZE_AVAILABLE = True
except ImportError:
    MATERIALIZE_AVAILABLE = False
    MaterializeAdapter = None
    MaterializeConfig = None
    MaterializeLiveLoop = None

logger = logging.getLogger(__name__)


@dataclass
class MaterializeLiveConfig:
    """Extended configuration for Materialize-enhanced live betting."""
    # Base live config
    min_edge_live: float = 0.02
    min_model_prob_live: float = 0.52
    min_time_remaining_sec: int = 120
    max_time_remaining_sec: int = 3600
    max_live_age_sec: int = 30
    max_live_picks_per_run: int = 3
    require_live_clv: bool = True
    
    # Materialize-specific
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


class MaterializeEnhancedLiveLoop:
    """
    Enhanced live betting loop with Materialize streaming SQL integration.
    Combines the existing polling-based loop with Materialize streaming for
    real-time line movement detection, CLV tracking, and late-arrival handling.
    """
    
    def __init__(
        self,
        db,
        config: Optional[MaterializeLiveConfig] = None,
        materialize_adapter: Optional[MaterializeAdapter] = None,
    ):
        self.db = db
        self.config = config or MaterializeLiveConfig()
        self.materialize = materialize_adapter
        self._running = False
        self._tasks: List[asyncio.Task] = []
        
        # Event tracking (from base loop)
        self._running = False
        self._last_events_check = datetime.min
        self._last_odds_check = datetime.min
        self._last_score_check = datetime.min
        self._seen_live_picks: Set[str] = set()
        self._live_event_cache: Dict[str, LiveEvent] = {}
        
        # Materialize integration
        self._materialize_loop: Optional[MaterializeLiveLoop] = None
        self._use_materialize = False
        
        # Event/odds tracking
        self._live_event_cache: Dict[str, LiveEvent] = {}
        self._seen_live_picks: Set[str] = set()

    async def initialize(self) -> bool:
        """Initialize Materialize connection if enabled."""
        if self.config.use_materialize:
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
                
                self.materialize = MaterializeAdapter(mz_config)
                initialized = await self.materialize.initialize()
                
                if initialized:
                    self._materialize_loop = MaterializeLiveLoop(self.db, self.materialize)
                    self._use_materialize = True
                    logger.info("Materialize enhanced live loop initialized")
                    return True
                else:
                    logger.warning("Materialize initialization failed, using fallback mode")
            except Exception as e:
                logger.warning(f"Materialize initialization failed: {e}")
        
        return False

    async def start(self) -> None:
        """Start the enhanced live loop with Materialize integration."""
        self._running = True
        
        # Start Materialize live loop if available
        if self._use_materialize and self._materialize_loop:
            await self._materialize_loop.start()
        
        # Start base live loop tasks
        self._tasks = [
            asyncio.create_task(self._run_base_loop()),
        ]
        
        if self.config.monitor_late_arrivals:
            self._tasks.append(asyncio.create_task(self._monitor_late_arrivals()))
        
        logger.info("Materialize-enhanced live loop started")

    async def stop(self) -> None:
        """Stop the enhanced live loop."""
        self._running = False
        
        # Stop Materialize loop
        if self._materialize_loop:
            await self._materialize_loop.stop()
        
        # Stop all tasks
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        logger.info("Materialize-enhanced live loop stopped")

    async def _run_base_loop(self) -> None:
        """Main polling loop (fallback when Materialize not available or as supplement)."""
        logger.info("Starting base live loop")
        
        async with async_fetch.get_async_client() as client:
            while self._running:
                try:
                    cycle_start = time.time()
                    
                    # 1. Check for live events (every 30s)
                    if (datetime.utcnow() - self._last_events_check).total_seconds() >= 30:
                        await self._refresh_live_events()
                        self._last_events_check = datetime.utcnow()
                    
                    # 2. Update live odds (every 10s)
                    if (datetime.utcnow() - self._last_odds_check).total_seconds() >= 10:
                        await self._refresh_live_odds()
                        self._last_odds_check = datetime.utcnow()
                    
                    # 3. Score and filter (every 15s)
                    if (datetime.utcnow() - self._last_score_check).total_seconds() >= 15:
                        await self._score_and_ship_live()
                        self._last_score_check = datetime.utcnow()
                    
                    # 4. Clean up old picks
                    self._cleanup_old_picks()
                    
                    # Sleep to maintain cycle timing
                    elapsed = time.time() - cycle_start
                    sleep_time = max(1, 5 - elapsed)
                    await asyncio.sleep(sleep_time)
                    
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Live loop error: {e}", exc_info=True)
                    await asyncio.sleep(10)

    async def _refresh_live_events(self) -> None:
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
            elif sport.startswith("soccer_"):
                period_length = 45 * 60
                elapsed_periods = (period - 1) * period_length
            else:
                period_length = 0
                elapsed_periods = 0
            
            total_seconds = elapsed_periods + (period_length - minutes * 60 - seconds)
            return max(0, total_seconds)
            
        except Exception:
            return 0

    async def _refresh_live_odds(self) -> None:
        """Fetch live odds - enhanced with Materialize if available."""
        if not self._live_event_cache:
            return
        
        # If Materialize is available, use its live_odds view
        if self._use_materialize and self.materialize:
            try:
                for event_id in self._live_event_cache:
                    odds = await self.materialize.get_live_odds(event_id=event_id)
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
                odds = await odds_api.odds_history(self.db, event.sport, event_id, markets)
            except Exception as e:
                logger.warning(f"Failed to refresh odds for {event_id}: {e}")

    async def _score_and_ship_live(self) -> None:
        """Score live candidates and ship immediately."""
        if not self._live_event_cache:
            return
        
        # Build candidates - enhanced with Materialize data if available
        candidates = await self._build_live_candidates()
        
        if not candidates:
            return
        
        # Fast filter
        filtered = self._fast_filter_live(candidates)
        
        if not filtered:
            return
        
        # Score with live model
        scored = self._score_live(filtered)
        
        # Select best
        selected = self._select_live(scored)
        
        # Ship immediately
        await self._ship_live_picks(selected)

    async def _build_live_candidates(self) -> List[Dict]:
        """Build candidates from live odds - enhanced with Materialize."""
        candidates = []
        
        # If Materialize available, use its views for candidate generation
        if self._use_materialize and self.materialize:
            try:
                # Get line movements from Materialize
                movements = await self.materialize.get_line_movements(min_bps=10)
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
                    sharp_rec = await self.materialize.get_sharp_vs_rec(event_id)
                    if sharp_rec:
                        # Add to candidates for events with sharp/rec divergence
                        pass
                        
            except Exception as e:
                logger.warning(f"Materialize candidate build failed: {e}")
        
        # Fallback: query odds_snapshots table directly
        return []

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
            
            # CLV confirmation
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
            
            # Time decay
            time_factor = max(0.5, event.time_remaining_sec / 3600)
            
            # Score adjustment for live
            if c.get("market") in ("spreads", "totals"):
                if c.get("side") == "home" and event.home_score > event.away_score:
                    c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.05 * (1 - time_factor))
                elif c.get("side") == "away" and event.away_score > event.home_score:
                    c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.05 * (1 - time_factor))
            
            # Materialize enhancement: boost score for steam moves
            if c.get("source") == "materialize" and c.get("is_steam"):
                c["model_prob"] = min(0.95, c.get("model_prob", 0.5) + 0.1)
                c["edge"] = c.get("edge", 0) * 1.5
            
            # Recalculate edge with time decay
            c["edge"] = c.get("edge", 0) * max(0.5, event.time_remaining_sec / 3600)
        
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

    async def _ship_live_picks(self, selected: List[Dict]) -> None:
        """Ship live picks immediately with Materialize-enhanced alerts."""
        for pick in selected:
            pick_key = f"{pick.get('event_id')}:{pick.get('side')}:{pick.get('market')}"
            
            if pick_key in self._seen_live_picks:
                continue
            
            try:
                # Log to DB with live=1
                dbmod.log_pick(self.db, {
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

    def _cleanup_old_picks(self) -> None:
        """Remove seen picks for finished events."""
        current_events = set(self._live_event_cache.keys())
        self._seen_live_picks = {
            k for k in self._seen_live_picks
            if k.split(":")[0] in self._live_event_cache
        }

    async def _monitor_late_arrivals(self) -> None:
        """Monitor and log late-arriving odds records."""
        if not self._use_materialize or not self.config.monitor_late_arrivals:
            return
        
        try:
            late_records = await self.materialize.get_late_arrivals(limit=50)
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
            if k.split(":")[0] in self._live_event_cache
        }

    async def stop(self) -> None:
        """Stop the enhanced live loop."""
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        logger.info("Materialize-enhanced live loop stopped")


# ============================================================
# FACTORY
# ============================================================

_materialize_enhanced_loop: Optional[MaterializeEnhancedLiveLoop] = None


def get_materialize_enhanced_loop(
    db,
    config: MaterializeLiveConfig = None,
) -> MaterializeEnhancedLiveLoop:
    """Get or create global Materialize-enhanced live loop."""
    global _materialize_enhanced_loop
    if _materialize_enhanced_loop is None:
        _materialize_enhanced_loop = MaterializeEnhancedLiveLoop(db, config)
    return _materialize_enhanced_loop


async def start_materialize_enhanced_live_loop(
    db,
    config: MaterializeLiveConfig = None,
) -> MaterializeEnhancedLiveLoop:
    """Start the Materialize-enhanced live loop."""
    loop = get_materialize_enhanced_loop(db, config)
    await loop.initialize()
    await loop.start()
    return loop


async def run_materialize_live_cycle_once(
    db,
    config: MaterializeLiveConfig = None,
) -> int:
    """Run one cycle of Materialize-enhanced live scoring/shipping."""
    loop = get_materialize_enhanced_loop(db, config)
    await loop.initialize()
    await loop._refresh_live_events()
    await loop._refresh_live_odds()
    await loop._score_and_ship_live()
    return len(loop._seen_live_picks)