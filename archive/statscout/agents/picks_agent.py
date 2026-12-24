"""
Unified Picks Agent - replaces main.py pick generation logic.
Handles: candidate filtering, ranking, deduplication, key-number boost.
"""
import asyncio
import uuid
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..engine import picks as picks_mod
from ..engine import odds_math as om
from ..engine import clv as clv_mod
from ..engine import calibrate


@dataclass
class PickCandidate:
    """Candidate pick before final filtering."""
    event_id: str
    sport: str
    market: str
    side: str
    outcome: str
    model_prob: float
    edge: float
    best_price: int
    point: Optional[float] = None
    live: bool = False
    category_scores: Dict[str, float] = None
    model_name: str = ""


class PicksAgent(BaseAgent):
    """Generates final picks from scored candidates."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._config = config.config if hasattr(config, 'config') else {}
    
    async def _on_start(self) -> None:
        """Initialize picks agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("picks.generate_request", self._on_generate_request)
            self.event_bus.subscribe("gates.result", self._on_gates_result)
        
        print("[PicksAgent] Started")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        if self._db:
            self._db.close()
        print("[PicksAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic check (event-driven, minimal)."""
        pass
    
    async def _on_generate_request(self, event: Event) -> None:
        """Generate picks from candidates (replaces main.py pick logic)."""
        data = event.data
        request_id = data.get("request_id")
        candidates = data.get("candidates", [])
        run_id = data.get("run_id", "")
        
        print(f"[PicksAgent] Generating picks from {len(candidates)} candidates")
        
        # Apply filtering, ranking, deduplication
        final_picks = await self._generate_picks(candidates, run_id)
        
        if self.event_bus:
            await self.event_bus.publish("picks.generated", {
                "request_id": request_id,
                "picks": final_picks,
                "run_id": run_id,
            })
        
        print(f"[PicksAgent] Generated {len(final_picks)} final picks")
    
    async def _on_gates_result(self, event: Event) -> None:
        """Handle gate results (for async flow)."""
        # This handles the async gate evaluation flow
        pass
    
    async def _generate_picks(self, candidates: List[Dict], run_id: str) -> List[Dict]:
        """Full pick generation pipeline (replaces main.py lines ~3400-3600)."""
        
        eligible = self._apply_market_filters(candidates)
        
        ranked = self._rank_candidates(eligible)
        
        deduped = self._deduplicate_picks(ranked)
        
        max_picks = int(self._config.get("max_picks", 15))
        final = deduped[:max_picks]
        if len(deduped) > max_picks:
            print(f"[PicksAgent] Truncated picks from {len(deduped)} to {max_picks} (max_picks)")
        
        return [self._format_pick(c, run_id) for c in final]
    
    def _apply_market_filters(self, candidates: List[Dict]) -> List[Dict]:
        """Apply market-specific probability floors/ceilings and price bands.
        Now uses market_gates and prop_gates from config for research-backed thresholds."""
        # Load global config for price filtering (falls back to agent config if needed)
        from ..config_models import load_config
        global_cfg = load_config()
        
        cfg = self._config
        
        # Load market and prop gates (research-backed thresholds)
        market_gates = global_cfg.get("market_gates", {})
        prop_gates = global_cfg.get("prop_gates", {})
        
        # Dynamic edge function
        min_edge = cfg.get("min_edge_to_pick", global_cfg.get("min_edge_to_pick", 0.05))
        
        # Market-specific price limits (legacy, fallback)
        max_price_by_market = cfg.get("max_pick_price_by_market", global_cfg.get("max_pick_price_by_market", {}))
        min_price_by_market = cfg.get("min_pick_price_by_market", global_cfg.get("min_pick_price_by_market", {}))
        default_max_price = cfg.get("max_pick_price", global_cfg.get("max_pick_price"))
        default_min_price = cfg.get("min_pick_price", global_cfg.get("min_pick_price"))
        
        # Sport-specific overrides (for live mode)
        sport_overrides = cfg.get("sport_overrides", global_cfg.get("sport_overrides", {}))
        
        def max_price_for(c):
            mkt = c.get("market", "")
            return max_price_by_market.get(mkt, default_max_price)
        
        def min_price_for(c):
            mkt = c.get("market", "")
            return min_price_by_market.get(mkt, default_min_price)
        
        def min_mp_for(c):
            mkt = c.get("market", "")
            if "total" in mkt:
                return cfg.get("min_model_prob_totals", cfg.get("min_model_prob", 0.55))
            elif "spread" in mkt:
                return cfg.get("min_model_prob_spreads", cfg.get("min_model_prob", 0.55))
            else:
                return cfg.get("min_model_prob", 0.55)
        
        def max_mp_for(c):
            mkt = c.get("market", "")
            if "spread" in mkt:
                return cfg.get("max_model_prob_spreads", cfg.get("max_model_prob", 0.90))
            else:
                return cfg.get("max_model_prob", 0.90)
        
        # Dynamic edge function with sport-specific overrides
        def get_dyn_min_edge(c):
            min_edge = cfg.get("min_edge_to_pick", 0.05)
            sport = c.get("sport", "")
            if c.get("live", False) and sport in sport_overrides:
                override = sport_overrides[sport]
                min_edge = override.get("min_edge_to_pick", min_edge)
            return min_edge
        
        # Sport-specific max model prob for live mode
        def get_max_mp(c):
            sport = c.get("sport", "")
            max_mp_val = cfg.get("max_model_prob", 0.90)
            if c.get("live", False) and sport in cfg.get("sport_overrides", {}):
                override = cfg.get("sport_overrides", {})[sport]
                max_mp_val = override.get("max_model_prob", max_mp)
            return max_mp_val
        
        def min_mp_for(c):
            mkt = c.get("market", "")
            if "total" in mkt:
                return cfg.get("min_model_prob_totals", cfg.get("min_model_prob", 0.55))
            elif "spread" in mkt:
                return cfg.get("min_model_prob_spreads", cfg.get("min_model_prob", 0.55))
            else:
                return cfg.get("min_model_prob", 0.55)
        
        # Dynamic edge function with sport-specific overrides
        def get_dyn_min_edge(c):
            min_edge = cfg.get("min_edge_to_pick", 0.05)
            sport = c.get("sport", "")
            if c.get("live", False) and sport in sport_overrides:
                override = sport_overrides[sport]
                min_edge = override.get("min_edge_to_pick", min_edge)
            return min_edge
        
        # --- NEW: Market/Prop gate lookup functions ---
        def get_market_gate(c):
            """Get gate config for a market type."""
            mkt = c.get("market", "")
            sport = c.get("sport", "")
            # Check sport-specific market gate first
            sport_key = f"{sport}:{mkt}"
            if sport_key in market_gates:
                return market_gates[sport_key]
            # Check generic market gate
            if mkt in market_gates:
                return market_gates[mkt]
            # Check prop gate
            prop_key = f"{sport}:{mkt}" if mkt.startswith("player_") else None
            if prop_key and prop_key in prop_gates:
                return prop_gates[prop_key]
            return None
        
        def apply_gate(c, gate):
            """Apply gate config to candidate."""
            if not gate:
                return True
            # Model probability floor/ceiling
            if "min_model_prob" in gate:
                if c.get("model_prob", 0) < gate["min_model_prob"]:
                    return False
            if "max_model_prob" in gate:
                if c.get("model_prob", 1.0) > gate["max_model_prob"]:
                    return False
            # Edge floor
            if "min_edge" in gate:
                if c.get("edge", 0) < gate["min_edge"]:
                    return False
            # Price bands - handle American odds correctly
            # max_price: worst price we'll accept (e.g., -120 for spreads, +180 for dogs)
            # min_price: best price we'll accept (e.g., 180 for dogs, -110 for favorites)
            # For NEGATIVE odds: -110 is BETTER than -130 (less juice)
            # For POSITIVE odds: +200 is BETTER than +150 (more payout)
            price = c.get("best_price") or c.get("price", 0)
            if "max_price" in gate and gate["max_price"] is not None:
                max_price = gate["max_price"]
                # Reject if price is WORSE than max_price (same sign only)
                # For negatives: -130 is worse than -110 (more juice)
                # For positives: +200 is worse than +150 (more juice)
                if (price < 0 and max_price < 0 and price < max_price) or \
                   (price > 0 and max_price > 0 and price > max_price):
                    return False
            if "min_price" in gate and gate["min_price"] is not None:
                min_price = gate["min_price"]
                # Reject if price is WORSE than min_price (same sign only)
                # For negatives: -140 is worse than -110 (more juice) -> price < min_price
                # For positives: +150 is worse than +180 (less payout) -> price < min_price
                if (price > 0 and min_price > 0 and price < min_price) or \
                   (price < 0 and min_price < 0 and price < min_price):
                    return False
            # Sharp consensus requirement (for main markets)
            if gate.get("require_sharp_consensus", False):
                ctx = c.get("ctx") or {}
                sharp_books = {"pinnacle", "circa", "betcris", "bookmaker"}
                books = c.get("top3_books") or []
                has_sharp = any(b[0].lower() in sharp_books for b in books if b)
                if not has_sharp:
                    return False
            # Line shopping requirement (for props)
            if gate.get("require_line_shopping", False):
                min_books = gate.get("min_books", 3)
                books = c.get("top3_books") or c.get("alt_lines") or []
                if len(books) < min_books:
                    return False
            return True
        
        eligible = []
        for c in candidates:
            # Basic filters with sport-specific overrides for live mode
            if c.get("edge", 0) < get_dyn_min_edge(c):
                continue
            if c.get("model_prob", 0) < min_mp_for(c):
                continue
            # Check max model prob with sport-specific override for live mode
            sport = c.get("sport", "")
            max_mp_val = max_mp_for(c)
            if c.get("live", False) and sport in cfg.get("sport_overrides", {}):
                override = cfg.get("sport_overrides", {})[sport]
                max_mp_val = override.get("max_model_prob", max_mp_for(c))
            else:
                max_mp_val = max_mp_for(c)
            
            if c.get("model_prob", 1.0) > max_mp_val:
                continue
            if max_price_for(c) is not None:
                price = c.get("best_price") or c.get("price", 0)
                if price < max_price_for(c):
                    continue
            if min_price_for(c) is not None:
                price = c.get("best_price") or c.get("price", 0)
                if price > min_price_for(c):
                    continue
            
            # --- NEW: Apply market/prop gates ---
            gate = get_market_gate(c)
            if gate and not apply_gate(c, gate):
                continue
            
            eligible.append(c)
        
        return eligible
    
    def _rank_candidates(self, candidates: List[Dict]) -> List[Dict]:
        """Rank candidates by model_prob (default) or edge."""
        cfg = self._config
        rank_by = cfg.get("rank_by", "win_prob")  # win_prob, edge, win_prob_edge
        
        def key_number_boost(c):
            pt = c.get("point")
            if pt is None:
                return 0.0
            keys = picks_mod.key_numbers_for(c.get("sport", ""))
            if not keys:
                return 0.0
            return 0.02 if min(abs(abs(pt) - k) for k in keys) <= 0.5 else 0.0
        
        if rank_by == "edge":
            return sorted(candidates, key=lambda c: (c["edge"] + key_number_boost(c), c["model_prob"]), reverse=True)
        elif rank_by == "win_prob_edge":
            return sorted(candidates, key=lambda c: (c["model_prob"] + key_number_boost(c), c["edge"]), reverse=True)
        else:  # win_prob (default)
            return sorted(candidates, key=lambda c: (c["model_prob"] + key_number_boost(c), c["edge"]), reverse=True)
    
    def _deduplicate_picks(self, candidates: List[Dict]) -> List[Dict]:
        """Deduplicate to one pick per event."""
        # First: one per event+side+market
        best_by_key = {}
        for c in candidates:
            key = (c["event_id"], c.get("side") or c.get("outcome") or "", c.get("market", "h2h"))
            cur = best_by_key.get(key)
            if cur is None or c["model_prob"] > cur["model_prob"]:
                best_by_key[key] = c
        
        # Second: one per event (keep higher prob side)
        best_by_event = {}
        for c in best_by_key.values():
            cur = best_by_event.get(c["event_id"])
            if cur is None or c["model_prob"] > cur["model_prob"]:
                best_by_event[c["event_id"]] = c
        
        # Sort: live picks first, then by model_prob
        return sorted(best_by_event.values(), 
                     key=lambda c: (bool(c.get("live")), c["model_prob"]), 
                     reverse=True)
    
    def _format_pick(self, candidate: Dict, run_id: str) -> Dict:
        """Format candidate as final pick for output/storage."""
        return {
            "event_id": candidate["event_id"],
            "sport": candidate["sport"],
            "market": candidate["market"],
            "side": candidate.get("side", candidate.get("outcome", "")),
            "model_prob": candidate["model_prob"],
            "edge": candidate["edge"],
            "best_price": candidate["best_price"],
            "point": candidate.get("point"),
            "live": candidate.get("live", False),
            "category_scores": candidate.get("category_scores"),
            "model_name": candidate.get("model_name", ""),
            "run_id": run_id,
            "stake": candidate.get("stake"),  # Will be filled by KellySizingAgent
        }


async def create_picks_agent(config: AgentConfig = None, event_bus: EventBus = None) -> PicksAgent:
    """Create and start PicksAgent."""
    if config is None:
        config = AgentConfig(
            name="PicksAgent",
            interval_seconds=0,  # Event-driven
            config={}
        )
    agent = PicksAgent(config, event_bus)
    await agent.start()
    return agent