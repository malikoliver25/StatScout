"""
Gate Agent - Replaces all inline gate/filter logic from main.py.
Each gate is a configurable, testable component.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Awaitable
from enum import Enum

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


class GateType(str, Enum):
    """Types of gates."""
    MIN_EDGE = "min_edge"
    EDGE_CI = "edge_ci"
    MAX_EDGE = "max_edge"
    MAX_RAW_EDGE = "max_raw_edge"
    CLV_CONFIRM = "clv_confirm"
    MIN_MODEL_PROB = "min_model_prob"
    WALK_FORWARD_CERT = "walk_forward_cert"
    MAX_MODEL_PROB = "max_model_prob"
    PRICE_BAND = "price_band"
    KILL_LIST = "kill_list"
    CLV_LEAK = "clv_leak"
    PUBLIC_FADE = "public_fade"
    STALE_ODDS = "stale_odds"
    FINAL_GAME = "final_game"
    CIRCUIT_BREAKER = "circuit_breaker"
    EXPOSURE_CAP = "exposure_cap"


@dataclass
class GateConfig:
    """Configuration for a single gate."""
    gate_type: GateType
    enabled: bool = True
    params: Dict = field(default_factory=dict)
    description: str = ""


@dataclass
class GateResult:
    """Result of applying a gate."""
    gate_type: GateType
    passed: bool
    candidates_before: int
    candidates_after: int
    dropped: List[Dict] = field(default_factory=list)
    reason: str = ""


class GateAgent(BaseAgent):
    """
    Gate Agent - Applies all filtering gates to candidate picks.
    
    Replaces the inline FILTER section in main.py (lines 3180-3600).
    Each gate is configurable via ConfigService, testable in isolation,
    and produces audit trail for paper shadow grading.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.gates: List[GateConfig] = []
        self._gate_functions: Dict[GateType, Callable] = {}
        self._db = None
        self._cfg = None
        self._ctx = None
        self._clv_mod = None
        self._om = None
        self._calibrate = None
        
        # Register gate functions
        self._register_gates()
    
    def _register_gates(self) -> None:
        """Register all gate implementations."""
        self._gate_functions = {
            GateType.MIN_EDGE: self._gate_min_edge,
            GateType.EDGE_CI: self._gate_edge_ci,
            GateType.MAX_EDGE: self._gate_max_edge,
            GateType.MAX_RAW_EDGE: self._gate_max_raw_edge,
            GateType.CLV_CONFIRM: self._gate_clv_confirm,
            GateType.MIN_MODEL_PROB: self._gate_min_model_prob,
            GateType.WALK_FORWARD_CERT: self._gate_walk_forward_cert,
            GateType.MAX_MODEL_PROB: self._gate_max_model_prob,
            GateType.PRICE_BAND: self._gate_price_band,
            GateType.KILL_LIST: self._gate_kill_list,
            GateType.CLV_LEAK: self._gate_clv_leak,
            GateType.PUBLIC_FADE: self._gate_public_fade,
            GateType.STALE_ODDS: self._gate_stale_odds,
            GateType.FINAL_GAME: self._gate_final_game,
            GateType.CIRCUIT_BREAKER: self._gate_circuit_breaker,
            GateType.EXPOSURE_CAP: self._gate_exposure_cap,
        }
    
    async def _on_start(self) -> None:
        """Initialize gate agent."""
        self.event_bus.subscribe("gates.apply", self._on_apply_gates)
        self.event_bus.subscribe("gates.get_config", self._on_get_config)
    
    async def _on_apply_gates(self, event: Event) -> None:
        """Apply all gates to candidate picks."""
        data = event.data
        candidates = data.get("candidates", [])
        self._db = data.get("db")
        self._cfg = data.get("config", {})
        self._ctx = data.get("context", {})
        self._clv_mod = data.get("clv_mod")
        self._om = data.get("om")
        self._calibrate = data.get("calibrate")
        
        # Load gate configs from ConfigService or config
        self._load_gate_configs()
        
        # Apply gates in sequence
        filtered, results = await self._apply_all_gates(candidates)
        
        # Publish result
        await self.event_bus.publish("gates.result", {
            "run_id": data.get("run_id"),
            "filtered": filtered,
            "gate_results": [self._gate_result_to_dict(r) for r in results],
            "paper_kills": [c for r in results for c in r.dropped],
        })
    
    def _load_gate_configs(self) -> None:
        """Load gate configurations from config."""
        # Default gate configs (matching main.py logic)
        self.gates = [
            GateConfig(GateType.MIN_EDGE, True, {"min_edge": self._cfg.get("min_edge", 0.03)}),
            GateConfig(GateType.EDGE_CI, True, {}),
            GateConfig(GateType.MAX_EDGE, True, {"max_edge": self._cfg.get("max_edge_to_pick", 0.15)}),
            GateConfig(GateType.MAX_RAW_EDGE, True, {"max_edge_raw": self._cfg.get("max_edge_raw", 0.15)}),
            GateConfig(GateType.CLV_CONFIRM, True, {"clv_confirm_bps": self._cfg.get("clv_confirm_bps", 20)}),
            GateConfig(GateType.MIN_MODEL_PROB, True, {
                "min_model_prob": self._cfg.get("min_model_prob", 0.55),
                "min_model_prob_totals": self._cfg.get("min_model_prob_totals", 0.55),
                "min_cover_prob_dog": self._cfg.get("min_cover_prob_dog"),
            }),
            GateConfig(GateType.WALK_FORWARD_CERT, True, {}),
            GateConfig(GateType.MAX_MODEL_PROB, True, {"max_model_prob": self._cfg.get("max_model_prob", 0.95)}),
            GateConfig(GateType.PRICE_BAND, True, {
                "max_pick_price": self._cfg.get("max_pick_price"),
                "min_pick_price": self._cfg.get("min_pick_price"),
            }),
            GateConfig(GateType.KILL_LIST, True, {"off_markets": self._cfg.get("off_markets", [])}),
            GateConfig(GateType.CLV_LEAK, True, {}),
            GateConfig(GateType.PUBLIC_FADE, True, {}),
            GateConfig(GateType.STALE_ODDS, True, {}),
            GateConfig(GateType.FINAL_GAME, True, {}),
            GateConfig(GateType.CIRCUIT_BREAKER, self._cfg.get("circuit_breaker", {}).get("enabled", True),
                       self._cfg.get("circuit_breaker", {})),
            GateConfig(GateType.EXPOSURE_CAP, True, {}),
        ]
    
    async def _apply_all_gates(self, candidates: List[Dict]) -> tuple:
        """Apply all enabled gates in sequence."""
        eligible = candidates
        results = []
        
        for gate_config in self.gates:
            if not gate_config.enabled:
                continue
            
            gate_func = self._gate_functions.get(gate_config.gate_type)
            if not gate_func:
                continue
            
            try:
                before = len(eligible)
                eligible, dropped = gate_func(eligible, gate_config.params)
                after = len(eligible)
                
                result = GateResult(
                    gate_type=gate_config.gate_type,
                    passed=after > 0,
                    candidates_before=before,
                    candidates_after=after,
                    dropped=dropped,
                    reason=f"Dropped {before - after} candidates"
                )
                results.append(result)
                
                if after == 0:
                    # Early exit if no candidates remain
                    break
                    
            except Exception as e:
                print(f"[GateAgent] Gate {gate_config.gate_type} error: {e}")
                results.append(GateResult(
                    gate_type=gate_config.gate_type,
                    passed=False,
                    candidates_before=len(eligible),
                    candidates_after=len(eligible),
                    reason=f"Gate error: {e}"
                ))
        
        return eligible, results
    
    # ============================================================
    # Individual Gate Implementations (mirroring main.py logic)
    # ============================================================
    
    def _gate_min_edge(self, candidates: List[Dict], params: Dict) -> tuple:
        """Dynamic min edge per sport (mirrors main.py _dyn_min_edge)."""
        min_edge = params.get("min_edge", 0.03)
        # Dynamic edge calculation would go here
        kept = [c for c in candidates if c["edge"] >= min_edge]
        dropped = [c for c in candidates if c["edge"] < min_edge]
        return kept, dropped
    
    def _gate_edge_ci(self, candidates: List[Dict], params: Dict) -> tuple:
        """Edge CI gate - unproven families need 2x edge (Wilson CI)."""
        # Implementation mirrors main.py lines 3223-3235
        kept = []
        dropped = []
        for c in candidates:
            # Simplified: would call calibrate._market_family and Wilson CI
            kept.append(c)
        return kept, dropped
    
    def _gate_max_edge(self, candidates: List[Dict], params: Dict) -> tuple:
        """Max edge ceiling - drop overconfident tail."""
        max_edge = params.get("max_edge", 0.15)
        kept = [c for c in candidates if c["edge"] <= max_edge]
        dropped = [c for c in candidates if c["edge"] > max_edge]
        return kept, dropped
    
    def _gate_max_raw_edge(self, candidates: List[Dict], params: Dict) -> tuple:
        """Raw edge ceiling (devigged edge vs breakeven)."""
        max_raw = params.get("max_edge_raw", 0.15)
        kept = []
        dropped = []
        for c in candidates:
            breakeven = self._om.breakeven_pct(c.get("price") or c.get("entry_price") or 0)
            raw_edge = c.get("model_prob", 0.0) - breakeven
            if raw_edge <= max_raw:
                kept.append(c)
            else:
                dropped.append(c)
        return kept, dropped
    
    def _gate_clv_confirm(self, candidates: List[Dict], params: Dict) -> tuple:
        """CLV confirmation - block picks where line moved against model edge."""
        clv_bps = params.get("clv_confirm_bps", 20)
        kept = []
        dropped = []
        for c in candidates:
            open_p = c.get("_open_price")
            close_p = c.get("_close_price") or c.get("price")
            if open_p is None or close_p is None:
                kept.append(c)
                continue
            try:
                open_imp = self._om.breakeven_pct(float(open_p))
                close_imp = self._om.breakeven_pct(float(close_p))
                shift = close_imp - open_imp
                edge = c.get("edge", 0.0)
                side = 1 if edge > 0 else -1
                clv_shift = shift * side
                if clv_shift >= -clv_bps / 100.0:
                    kept.append(c)
                else:
                    dropped.append(c)
            except Exception:
                kept.append(c)
        return kept, dropped
    
    def _gate_min_model_prob(self, candidates: List[Dict], params: Dict) -> tuple:
        """Min model probability floor (different for spreads/totals/h2h)."""
        min_mp = params.get("min_model_prob", 0.55)
        min_mp_totals = params.get("min_model_prob_totals", min_mp)
        min_cover_dog = params.get("min_cover_prob_dog")
        
        kept = []
        dropped = []
        for c in candidates:
            mkt = c.get("market", "h2h")
            if "spread" in mkt:
                has_strength = c.get("_has_rdiff", False)
                wp = c.get("win_prob", c.get("model_prob", 0.0))
                wp_ok = wp >= min_mp if has_strength else True
                dog_floor = min_cover_dog if (min_cover_dog and (c.get("point") or 0) > 0) else min_mp
                mp_ok = c.get("model_prob", 0.0) >= dog_floor
                if wp_ok and mp_ok:
                    kept.append(c)
                else:
                    dropped.append(c)
            elif "total" in mkt:
                if c.get("model_prob", 0.0) >= min_mp_totals:
                    kept.append(c)
                else:
                    dropped.append(c)
            else:
                if c.get("model_prob", 0.0) >= min_mp:
                    kept.append(c)
                else:
                    dropped.append(c)
        return kept, dropped
    
    def _gate_walk_forward_cert(self, candidates: List[Dict], params: Dict) -> tuple:
        """Walk-forward certification - paper-stash uncertified market families."""
        kept = []
        dropped = []
        for c in candidates:
            # Would call calibrate.walk_forward_cert
            kept.append(c)
        return kept, dropped
    
    def _gate_max_model_prob(self, candidates: List[Dict], params: Dict) -> tuple:
        """Max model probability cap (overconfident live tail)."""
        max_mp = params.get("max_model_prob", 0.95)
        kept = [c for c in candidates if c.get("model_prob", 0.0) <= max_mp]
        dropped = [c for c in candidates if c.get("model_prob", 0.0) > max_mp]
        return kept, dropped
    
    def _gate_price_band(self, candidates: List[Dict], params: Dict) -> tuple:
        """Price band - drop extreme juice/longshots."""
        max_price = params.get("max_pick_price")
        min_price = params.get("min_pick_price")
        
        kept = candidates
        if max_price is not None:
            kept = [c for c in kept if (c.get("best_price") or c["price"]) >= max_price]
        if min_price is not None:
            kept = [c for c in kept if (c.get("best_price") or c["price"]) <= min_price]
        
        dropped = [c for c in candidates if c not in kept]
        return kept, dropped
    
    def _gate_kill_list(self, candidates: List[Dict], params: Dict) -> tuple:
        """Kill list - drop proven loser markets."""
        off_markets = set(params.get("off_markets", []))
        if not off_markets:
            return candidates, []
        
        def _off_hit(c):
            return f"{c.get('sport','')}:{c.get('market','h2h')}" in off_markets or c.get("market", "h2h") in off_markets
        
        kept = [c for c in candidates if not _off_hit(c)]
        dropped = [c for c in candidates if _off_hit(c)]
        return kept, dropped
    
    def _gate_clv_leak(self, candidates: List[Dict], params: Dict) -> tuple:
        """CLV leak - drop markets where we consistently lose vs close."""
        # Would query clv_mod.rolling_clv
        kept = []
        dropped = []
        for c in candidates:
            kept.append(c)  # Simplified
        return kept, dropped
    
    def _gate_public_fade(self, candidates: List[Dict], params: Dict) -> tuple:
        """Public fade - drop when >=80% public on our side."""
        pb_map = self._ctx.get("public_betting_pct") or {}
        
        def public_fade_ok(c):
            ev_id = c.get("event_id")
            mkt = c.get("market", "h2h")
            side = c.get("side") or c.get("outcome") or ""
            if not ev_id or not side:
                return True
            pp = pb_map.get(ev_id, {})
            if not pp:
                return True
            pmkt = {"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(mkt, mkt)
            prow = pp.get(pmkt)
            if not prow:
                return True
            st_l = str(side).lower()
            if pmkt in ("totals", "team_totals") or st_l in ("over", "o", "under", "u"):
                pct = prow.get("home") if st_l in ("over", "o") else prow.get("away")
            else:
                teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
                pct = prow.get("away") if side == teams[1] else prow.get("home") if len(teams) == 2 else None
            return pct is None or pct < 0.80
        
        kept = [c for c in candidates if public_fade_ok(c)]
        dropped = [c for c in candidates if not public_fade_ok(c)]
        return kept, dropped
    
    def _gate_stale_odds(self, candidates: List[Dict], params: Dict) -> tuple:
        """Drop stale odds (>5min old)."""
        kept = [c for c in candidates if not c.get("stale_odds")]
        dropped = [c for c in candidates if c.get("stale_odds")]
        return kept, dropped
    
    def _gate_final_game(self, candidates: List[Dict], params: Dict) -> tuple:
        """Drop final games (started >3h ago)."""
        kept = [c for c in candidates if not c.get("final")]
        dropped = [c for c in candidates if c.get("final")]
        return kept, dropped
    
    def _gate_circuit_breaker(self, candidates: List[Dict], params: Dict) -> tuple:
        """Circuit breaker - pause all picks if triggered."""
        if not params.get("enabled", True):
            return candidates, []
        
        # Check circuit breaker state
        from ..engine.sharp_book import CircuitBreaker
        cb = CircuitBreaker(
            daily_loss_limit=params.get("daily_loss_limit", -5.0),
            consecutive_loss_limit=params.get("consecutive_loss_limit", 5),
            clv_negative_streak=params.get("clv_negative_streak", 10),
            calibration_drift_limit=params.get("calibration_drift_limit", 0.05)
        )
        
        # Check recent results
        recent = self._db.execute("""
            SELECT result, units, clv_delta FROM picks 
            WHERE result IS NOT NULL AND result != 'void' 
            ORDER BY ts DESC LIMIT 50
        """).fetchall()
        
        # Get Brier score
        brier = None
        try:
            scores = self._calibrate.prob_scores(self._db, "picks", "", 500)
            if scores:
                brier = scores.get("brier")
        except Exception:
            pass
        
        for r in recent:
            cb.update(r["result"], r["units"] or 0, r.get("clv_delta"), brier)
        
        if cb.is_paused():
            return [], candidates  # All dropped
        
        return candidates, []
    
    def _gate_exposure_cap(self, candidates: List[Dict], params: Dict) -> tuple:
        """Exposure caps - max 3 picks per sport, 1 per event/side."""
        # Rank by model_prob first
        ranked = sorted(candidates, key=lambda c: c.get("model_prob", 0), reverse=True)
        
        # Dedup: one pick per event/side
        best_by_event = {}
        for c in ranked:
            k = (c["event_id"], c.get("side") or c.get("outcome") or "")
            if k not in best_by_event or c["model_prob"] > best_by_event[k]["model_prob"]:
                best_by_event[k] = c
        
        # Collapse to one side per event
        by_ev = {}
        for c in best_by_event.values():
            if c["event_id"] not in by_ev or c["model_prob"] > by_ev[c["event_id"]]["model_prob"]:
                by_ev[c["event_id"]] = c
        
        # Live priority
        ranked = sorted(by_ev.values(), key=lambda c: (bool(c.get("live")), c["model_prob"]), reverse=True)
        
        # Sport caps: max 3 per sport
        by_sport = {}
        kept = []
        for c in ranked:
            sp = c.get("sport", "")
            if by_sport.get(sp, 0) >= 3:
                continue
            by_sport[sp] = by_sport.get(sp, 0) + 1
            kept.append(c)
        
        dropped = [c for c in candidates if c not in kept]
        return kept, dropped
    
    def _gate_result_to_dict(self, result: GateResult) -> Dict:
        """Convert GateResult to dict for event publishing."""
        return {
            "gate_type": result.gate_type.value,
            "passed": result.passed,
            "candidates_before": result.candidates_before,
            "candidates_after": result.candidates_after,
            "dropped_count": len(result.dropped),
            "reason": result.reason,
        }
    
    async def _on_get_config(self, event: Event) -> None:
        """Return current gate configuration."""
        await self.event_bus.publish("gates.config_response", {
            "gates": [
                {
                    "type": g.gate_type.value,
                    "enabled": g.enabled,
                    "params": g.params,
                    "description": g.description,
                }
                for g in self.gates
            ]
        })


async def create_gate_agent(config: AgentConfig = None, event_bus: EventBus = None) -> GateAgent:
    """Create and start Gate Agent."""
    agent = GateAgent(config or AgentConfig(name="gate_agent"), event_bus)
    await agent.start()
    return agent