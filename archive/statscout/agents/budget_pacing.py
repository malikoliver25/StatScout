"""
Budget/Pacing Agent - unified budget and pace management.
Replaces the logic from main.py with agent-based budget control.
"""
import os
import datetime
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


@dataclass
class BudgetState:
    """Current budget and pace state."""
    daily_credits_used: int = 0
    daily_credits_us: int = 0
    server_remaining: Optional[int] = None
    per_run_allowance: Optional[int] = None
    pace_override: bool = False
    day_pace: Optional[int] = None
    day_remainder: Optional[int] = None
    run_share: Optional[int] = None
    run_cap: Optional[int] = None
    watchlist_reserve: int = 0
    slate_budget: Optional[int] = None
    active_leagues_today: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class BudgetPacingAgent(BaseAgent):
    """Manages budget and pace for the entire agent system."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._state = BudgetState()
        self._config = config.config if hasattr(config, 'config') else {}
    
    async def _on_start(self) -> None:
        """Initialize budget pacing agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("budget.get_state", self._on_get_state)
            self.event_bus.subscribe("budget.compute", self._on_compute_budget)
            self.event_bus.subscribe("budget.spend", self._on_spend_budget)
        
        print("[BudgetPacingAgent] Started")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[BudgetPacingAgent] Stopped")
    
    async def _on_get_state(self, event: Event) -> None:
        """Get current budget state."""
        await self._refresh_state()
        if self.event_bus:
            await self.event_bus.publish("budget.state", {
                "request_id": event.data.get("request_id"),
                "state": self._state.__dict__,
            })
    
    async def _on_compute_budget(self, event: Event) -> None:
        """Compute budget for a run (replaces main.py budget logic)."""
        print(f"[BudgetPacing] Received budget.compute request: {event.data}")
        await self._refresh_state()
        
        # Get config from event or agent config
        budget_per_run = event.data.get("budget_per_run") or self._config.get("budget_per_run") or os.getenv("STATSCOUT_BUDGET_PER_RUN")
        pace_override = event.data.get("pace_override") or self._config.get("pace_override") or os.getenv("STATSCOUT_PACE_OVERRIDE")
        dry_run = event.data.get("dry_run") or os.getenv("STATSCOUT_DRY_RUN") == "1"
        
        # Load leagues config
        from ..config_models import load_config
        cfg = load_config()
        
        await self._compute_run_budget(cfg, budget_per_run, pace_override, dry_run)
        
        if self.event_bus:
            print(f"[BudgetPacing] Publishing budget.computed response")
            await self.event_bus.publish("budget.computed", {
                "request_id": event.data.get("request_id"),
                "state": self._state.__dict__,
            })
    
    async def _refresh_state(self) -> None:
        """Refresh budget state from DB and server."""
        if not self._db:
            return
        
        # Get daily credits used
        self._state.daily_credits_used = dbmod.daily_credits(self._db)
        self._state.daily_credits_us = dbmod.daily_credits_us(self._db)
        
        # Get server remaining (from Odds API response headers)
        # This would be set by the fetcher after API calls
        # For now, use meta store
        remaining_str = dbmod.meta_get(self._db, "odds_api_remaining")
        if remaining_str:
            try:
                self._state.server_remaining = int(remaining_str)
            except ValueError:
                pass
        
        # Check if new UTC day (reset pace day key)
        today_key = "pace_day_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        stored = dbmod.meta_get(self._db, today_key)
        if self._state.server_remaining is not None and stored is None:
            dbmod.meta_set(self._db, today_key, str(self._state.server_remaining))
    
    async def _compute_run_budget(self, cfg: Dict, budget_per_run: Optional[str], 
                                   pace_override: Optional[str], dry_run: bool) -> None:
        """Compute run budget (core logic from main.py)."""
        
        # Parse budget per run
        per_run_allowance = None
        if dry_run:
            per_run_allowance = 0
        elif budget_per_run:
            try:
                per_run_allowance = max(0, int(budget_per_run))
            except ValueError:
                per_run_allowance = None
        
        self._state.per_run_allowance = per_run_allowance
        self._state.pace_override = pace_override is not None
        
        # Server remaining
        remaining = self._state.server_remaining
        
        # Day ceiling
        day_ceiling = max(self._config.get("budget", 100), dbmod.daily_credits(self._db))
        
        # Day pace
        day_pace = None
        if remaining is not None:
            # Get days left in month (simplified)
            now = datetime.datetime.now(datetime.timezone.utc)
            import calendar
            days_in_month = calendar.monthrange(now.year, now.month)[1]
            days_left = days_in_month - now.day + 1
            day_pace = max(3 if remaining > 0 else 0, remaining // days_left)
        
        self._state.day_pace = day_pace
        
        # Pace override
        if pace_override is not None and remaining is not None:
            day_pace = remaining
            self._state.day_pace = day_pace
        
        # Server-side daily spend
        today_key = "pace_day_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        stored = dbmod.meta_get(self._db, today_key)
        if remaining is not None and stored is None:
            dbmod.meta_set(self._db, today_key, str(remaining))
            stored = str(remaining)
        
        server_spent_today = 0
        if remaining is not None and stored:
            server_spent_today = max(0, int(float(stored)) - remaining)
        
        if pace_override is not None and remaining is not None:
            server_spent_today = 0
            per_run_allowance = remaining
        
        # Day remainder
        day_remainder = None
        if day_pace is not None:
            day_remainder = max(0, day_pace - server_spent_today)
        
        self._state.day_remainder = day_remainder
        
        # Run share
        run_share = None
        if per_run_allowance is not None and day_remainder is not None:
            run_share = min(per_run_allowance, day_remainder)
        elif per_run_allowance is not None:
            run_share = per_run_allowance
        elif day_remainder is not None:
            run_share = min(max(0, day_ceiling - dbmod.daily_credits(self._db)), day_remainder)
        else:
            run_share = max(0, day_ceiling - dbmod.daily_credits(self._db))
        
        self._state.run_share = run_share
        
        # Run cap
        run_cap = dbmod.daily_credits_us(self._db) + run_share
        self._state.run_cap = run_cap
        
        # Active leagues today
        from ..scheduler import _active_leagues_today
        active = _active_leagues_today(cfg.get("leagues", {}).get("rotation", {}))
        self._state.active_leagues_today = active
        
        # Slate minimum
        slate_min = 3 * min(len(active), cfg.get("leagues", {}).get("daily_sports", 4))
        
        # Watchlist reserve
        wl_cost_total = sum(
            len(w.get("markets", "").split(",")) 
            for w in cfg.get("watchlist_events", []) 
            if w.get("markets")
        )
        headroom = max(0, run_cap - dbmod.daily_credits(self._db))
        wl_reserve = min(
            min(cfg.get("watchlist_credit_cap", 40), wl_cost_total),
            max(0, headroom - slate_min)
        )
        self._state.watchlist_reserve = wl_reserve
        
        # Slate budget
        slate_budget = run_cap - wl_reserve
        self._state.slate_budget = slate_budget
        
        # Store for fetchers
        self._state.run_cap = run_cap
        
        # DRY_RUN OVERRIDE: force all budgets to 0
        if dry_run:
            self._state.per_run_allowance = 0
            self._state.run_cap = 0.0
            self._state.slate_budget = 0.0
            self._state.watchlist_reserve = 0
            self._state.run_share = 0
            self._state.day_remainder = 0
            self._state.day_pace = 0
            print(f"[BudgetPacing] DRY_RUN mode: all budgets forced to 0")
        
        print(f"[BudgetPacing] Run cap: {run_cap}, Slate budget: {slate_budget}, "
              f"Watchlist reserve: {wl_reserve}, Active leagues: {active}")
    
    async def _on_spend_budget(self, event: Event) -> None:
        """Record budget spend (called by fetchers)."""
        sport = event.data.get("sport")
        markets = event.data.get("markets", "")
        cost = event.data.get("cost", 1)
        
        if self._db:
            dbmod._spend(self._db, sport, markets, cost)
            dbmod.commit(self._db)
            # Refresh state
            await self._refresh_state()
    
    def get_slate_budget(self) -> int:
        """Get current slate budget for fetchers."""
        return self._state.slate_budget or 0
    
    def get_run_cap(self) -> int:
        """Get current run cap for fetchers."""
        return self._state.run_cap or 0
    
    def is_budget_exhausted(self) -> bool:
        """Check if budget is exhausted for scheduled runs."""
        return self._state.run_share is not None and self._state.run_share <= 0
    
    async def _run_once(self) -> None:
        """Periodic budget refresh."""
        await self._refresh_state()


async def create_budget_pacing_agent(config: AgentConfig = None, event_bus: EventBus = None) -> BudgetPacingAgent:
    """Create and start BudgetPacingAgent."""
    if config is None:
        config = AgentConfig(
            name="BudgetPacingAgent",
            interval_seconds=300,  # Refresh every 5 minutes
            config={}
        )
    agent = BudgetPacingAgent(config, event_bus)
    await agent.start()
    return agent