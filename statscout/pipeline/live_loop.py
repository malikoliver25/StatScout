"""
Live/In-Play Betting Engine.
Real-time scoring, fast filters, instant shipping.
"""

from __future__ import annotations
import asyncio
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from collections import defaultdict
import asyncio

from .. import db as dbmod
from .. import odds_api
from ..fetch import async_client as async_fetch
from ..engine import score as score_mod
from ..engine import odds_math as om
from .. import calibrate
from ..models.registry import get_model_registry, ModelRegistry
from .. import picks as picks_mod

logger = logging.getLogger(__name__)


@dataclass
class LiveConfig:
    """Configuration for live betting loop."""
    # Polling intervals
    live_odds_interval_sec: int = 10      # How often to poll live odds
    live_events_interval_sec: int = 30    # How often to check for live events
    score_update_interval_sec: int = 15   # How often to re-score live events
    
    # Filters (stricter than pregame for live)
    min_edge_live: float = 0.02          # 2% minimum edge for live
    min_model_prob_live: float = 0.55    # Higher probability floor for live
    max_live_age_sec: int = 300          # Max age of live odds (5 min)
    
    # In-play specific
    min_time_remaining_sec: int = 120    # Minimum 2 min remaining
    max_time_remaining_sec: int = 3600   # Max 1 hour remaining (no pre-game)
    
    # Risk controls
    max_live_picks_per_run: int = 3      # Max live picks per cycle
    max_live_exposure_pct: float = 0.10  # Max 10% of bankroll on live
    max_live_per_event: int = 1          # Max 1 pick per live event
    
    # Filters
    clv_confirm_bps: int = 10            # Tighter CLV confirmation (10 bps)
    require_live_clv: bool = True        # Require positive CLV for live


@dataclass
class LiveEvent:
    """Live event data."""
    event_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: datetime
    time_remaining_sec: int
    period: int
    clock: str
    home_score: int
    away_score: int
    status: str  # 'pre', 'live', 'half', 'final'
    home_team_id: str = ""
    away_team_id: str = ""


@dataclass
class LiveOdds:
    """Live odds snapshot."""
    event_id: str
    market: str
    outcome: str
    price: int
    point: Optional[float]
    book: str
    timestamp: datetime


class LiveBettingLoop:
    """
    Real-time live betting engine.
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
        
    async def run(self, db) -> None:
        """Main live betting loop."""
        logger.info("Starting live betting loop")
        self._running = True
        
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
    
    def stop(self):
        self._running = False
    
    async def _refresh_live_events(self, db) -> None:
        """Fetch and cache live events from ESPN."""
        try:
            espn_client = await async_fetch.get_espn_client()
            
            # Check all active sports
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
                        
                        # Parse live event
                        comp = (ev.get("competitions") or [{}])[0]
                        competitors = comp.get("competitors", [])
                        
                        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                        
                        # Parse clock
                        clock = status.get("displayClock", "0:00")
                        period = status.get("period", 1)
                        
                        # Parse time remaining
                        time_remaining = self._parse_clock(clock, period, sport)
                        
                        # Skip if too early/late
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
            
            # Adjust for period
            if sport in ("basketball_nba", "basketball_wnba", "basketball_ncaab"):
                period_length = 12 * 60  # 12 min quarters
                elapsed_periods = (period - 1) * period_length
            elif sport in ("icehockey_nhl",):
                period_length = 20 * 60  # 20 min periods
                elapsed_periods = (period - 1) * period_length
            elif sport in ("americanfootball_nfl", "americanfootball_ncaaf"):
                period_length = 15 * 60  # 15 min quarters
                elapsed_periods = (period - 1) * period_length
            elif sport in ("soccer_",):
                period_length = 45 * 60  # 45 min halves
                elapsed_periods = (period - 1) * period_length
            else:
                period_length = 0
                elapsed_periods = 0
            
            total_seconds = elapsed_periods + (period_length - minutes * 60 - seconds)
            return max(0, total_seconds)
            
        except Exception:
            return 0
    
    async def _refresh_live_odds(self, db) -> None:
        """Fetch and cache live odds for tracked events."""
        if not self._live_event_cache:
            return
        
        odds_client = await async_fetch.get_odds_api_client()
        event_ids = list(self._live_event_cache.keys())
        
        # Batch fetch live odds
        for event_id in event_ids:
            try:
                event = self._live_event_cache[event_id]
                sport = event.sport
                
                # Only get live markets
                markets = ["h2h", "spreads", "totals"]
                
                # Fetch from Odds API live endpoint
                odds = await odds_api.odds_history(db, sport, event_id, ["h2h", "spreads", "totals"])
                
                if odds:
                    # Cache the odds
                    pass
                    
            except Exception as e:
                logger.warning(f"Failed to refresh odds for {event_id}: {e}")
    
    async def _score_and_ship_live(self, db) -> None:
        """Score live candidates and ship immediately."""
        if not self._live_event_cache:
            return
        
        # Build candidates from live odds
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
        """Build candidates from live odds."""
        candidates = []
        
        # This would query the odds_snapshots table for live odds
        # and join with live events cache
        # Simplified for brevity
        return []
    
    def _fast_filter_live(self, candidates: List[Dict]) -> List[Dict]:
        """Fast filters for live candidates (stricter than pregame)."""
        filtered = []
        
        for c in candidates:
            # Must have live event
            if c.get("event_id") not in self._live_event_cache:
                continue
            
            event = self._live_event_cache[c["event_id"]]
            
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
        """Score live candidates with live-specific adjustments."""
        for c in candidates:
            # Get live event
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
            
            # Recalculate edge with time decay
            c["edge"] = c.get("edge", 0) * time_factor
            
        return candidates
    
    def _select_live(self, scored: List[Dict]) -> List[Dict]:
        """Select best live picks with caps."""
        # Sort by edge (primary) then model_prob
        scored.sort(key=lambda c: (c.get("edge", 0), c.get("model_prob", 0)), reverse=True)
        
        selected = []
        seen_events = set()
        
        for c in scored:
            if len(selected) >= self.config.max_live_picks_per_run:
                break
            
            ev_id = c.get("event_id")
            if ev_id in seen_events:
                continue
            
            # Per-event limit
            if c.get("event_id") in [s.get("event_id") for s in selected]:
                continue
            
            # Exposure check
            # (would check bankroll exposure here)
            
            selected.append(c)
            seen_events.add(ev_id)
        
        return selected
    
    async def _ship_live_picks(self, db, picks: List[Dict]) -> None:
        """Ship live picks immediately (no digest)."""
        for pick in picks:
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
                
                # Send immediate Telegram alert
                from ..notify import telegram
                msg = (
                    f"🔴 LIVE PICK\n"
                    f"{pick.get('sport', '')} | {pick.get('side', '')} {pick.get('market', '')}\n"
                    f"Edge: {pick.get('edge', 0):.1%} | Prob: {pick.get('model_prob', 0):.1%}\n"
                    f"Price: {pick.get('price', 0)} | Time: {pick.get('time_remaining', 0)}s"
                )
                telegram.push("StatScout Live", msg, priority=5, tags="live")
                
                self._seen_live_picks.add(f"{pick.get('event_id')}:{pick.get('side')}:{pick.get('market')}")
                
            except Exception as e:
                logger.error(f"Failed to ship live pick: {e}")
    
    def _cleanup_old_picks(self) -> None:
        """Remove seen picks for finished events."""
        current_events = set(self._live_event_cache.keys())
        self._seen_live_picks = {k for k in self._seen_live_picks 
                                 if k.split(":")[0] in current_events}


# Convenience function to start live loop
async def start_live_loop(db, config: Optional[LiveConfig] = None):
    """Start the live betting loop."""
    loop = LiveBettingLoop(config)
    try:
        await loop.run(db)
    except asyncio.CancelledError:
        logger.info("Live loop cancelled")
    except Exception as e:
        logger.error(f"Live loop crashed: {e}", exc_info=True)
        raise


# Convenience function for manual testing
async def run_live_cycle_once(db, config: Optional[LiveConfig] = None) -> int:
    """Run one cycle of live scoring/shipping (for testing)."""
    config = config or LiveConfig()
    loop = LiveBettingLoop(config)
    
    # Refresh events
    await loop._refresh_live_events(db)
    
    # Refresh odds
    await loop._refresh_live_odds(db)
    
    # Score and ship
    await loop._score_and_ship_live(db)
    
    return len(loop._seen_live_picks)