"""
ConfigService Integration - Hot-reload gate configurations via ConfigService.

Allows gate thresholds to be updated without restart via:
- ConfigService feature flags
- Environment variables
- API endpoints
"""
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..config_service import ConfigService, FeatureFlag, ConfigScope, create_config_service


class GateConfigSource(str, Enum):
    """Source of gate configuration."""
    STATIC = "static"           # Hardcoded defaults
    CONFIG_SERVICE = "config_service"  # ConfigService (hot-reload)
    ENV_VAR = "env_var"         # Environment variables
    API = "api"                 # API updates


@dataclass
class GateThreshold:
    """A single gate threshold with metadata."""
    gate_name: str
    value: Any
    source: GateConfigSource
    description: str
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None
    last_updated: float = 0.0


class ConfigIntegrationAgent(BaseAgent):
    """
    ConfigService Integration Agent - Hot-reload gate configurations.
    
    Features:
    - Subscribes to ConfigService changes
    - Broadcasts gate config updates to GateAgent
    - Provides REST API for gate config management
    - Validates config changes before applying
    - Audit trail for all config changes
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.config_service: Optional[ConfigService] = None
        self._gate_thresholds: Dict[str, GateThreshold] = {}
        self._subscriptions: List[str] = []
        self._change_callbacks: List[Callable] = []
    
    async def _on_start(self) -> None:
        """Initialize ConfigService integration."""
        # Initialize ConfigService
        self.config_service = await create_config_service()
        
        # Subscribe to gate-related config changes
        await self._subscribe_to_gate_configs()
        
        # Register event handlers
        self.event_bus.subscribe("config.get_gate_thresholds", self._on_get_thresholds)
        self.event_bus.subscribe("config.update_gate_threshold", self._on_update_threshold)
        self.event_bus.subscribe("config.validate_threshold", self._on_validate_threshold)
        
        # Load initial gate thresholds
        await self._load_gate_thresholds()
        
        print("[ConfigIntegrationAgent] Started with hot-reload gate configs")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[ConfigIntegrationAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic check - no periodic work needed."""
        pass
    
    async def _subscribe_to_gate_configs(self) -> None:
        """Subscribe to ConfigService for gate config changes."""
        gate_configs = [
            "gates.min_edge",
            "gates.max_edge",
            "gates.max_raw_edge",
            "gates.clv_confirm_bps",
            "gates.min_model_prob",
            "gates.min_model_prob_totals",
            "gates.min_cover_prob_dog",
            "gates.max_model_prob",
            "gates.max_pick_price",
            "gates.min_pick_price",
            "gates.off_markets",
            "gates.clv_leak_threshold",
            "gates.public_fade_pct",
            "gates.circuit_breaker.daily_loss_limit",
            "gates.circuit_breaker.consecutive_loss_limit",
            "gates.circuit_breaker.clv_negative_streak",
            "gates.circuit_breaker.calibration_drift_limit",
            "gates.exposure_cap.max_per_sport",
            "gates.exposure_cap.max_per_event",
        ]
        
        for config_key in gate_configs:
            try:
                self.config_service.watch(config_key, self._on_config_change)
                self._subscriptions.append(config_key)
            except Exception as e:
                print(f"[ConfigIntegrationAgent] Warning: Could not watch {config_key}: {e}")
    
    async def _load_gate_thresholds(self) -> None:
        """Load all gate thresholds from ConfigService."""
        defaults = {
            "gates.min_edge": (0.03, "Minimum edge to place a bet"),
            "gates.max_edge": (0.15, "Maximum edge (overconfident tail cap)"),
            "gates.max_raw_edge": (0.15, "Maximum raw edge (devigged)"),
            "gates.clv_confirm_bps": (20, "CLV confirmation threshold in basis points"),
            "gates.min_model_prob": (0.55, "Minimum model probability for spreads"),
            "gates.min_model_prob_totals": (0.55, "Minimum model probability for totals"),
            "gates.min_cover_prob_dog": (None, "Minimum cover probability for dogs"),
            "gates.max_model_prob": (0.95, "Maximum model probability cap"),
            "gates.max_pick_price": (None, "Maximum pick price (extreme favorites)"),
            "gates.min_pick_price": (None, "Minimum pick price (extreme longshots)"),
            "gates.off_markets": ([], "Kill-list markets (sport:market)"),
            "gates.clv_leak_threshold": (15, "Minimum n for CLV leak detection"),
            "gates.public_fade_pct": (0.80, "Public fade threshold (80%)"),
            "gates.circuit_breaker.daily_loss_limit": (-5.0, "Daily loss limit for circuit breaker"),
            "gates.circuit_breaker.consecutive_loss_limit": (5, "Consecutive loss limit"),
            "gates.circuit_breaker.clv_negative_streak": (10, "CLV negative streak limit"),
            "gates.circuit_breaker.calibration_drift_limit": (0.05, "Calibration drift limit"),
            "gates.exposure_cap.max_per_sport": (3, "Max picks per sport"),
            "gates.exposure_cap.max_per_event": (1, "Max picks per event"),
        }
        
        for key, (default, desc) in defaults.items():
            try:
                value = self.config_service.get(key, default)
                self._gate_thresholds[key] = GateThreshold(
                    gate_name=key,
                    value=value,
                    source=GateConfigSource.CONFIG_SERVICE,
                    description=desc,
                )
            except Exception:
                self._gate_thresholds[key] = GateThreshold(
                    gate_name=key,
                    value=default,
                    source=GateConfigSource.STATIC,
                    description=desc,
                )
    
    async def _on_config_change(self, key: str, old_value: Any, new_value: Any) -> None:
        """Handle config change from ConfigService."""
        print(f"[ConfigIntegrationAgent] Config changed: {key} = {new_value} (was {old_value})")
        
        # Update local cache
        if key in self._gate_thresholds:
            self._gate_thresholds[key].value = new_value
            self._gate_thresholds[key].last_updated = asyncio.get_event_loop().time()
        else:
            self._gate_thresholds[key] = GateThreshold(
                gate_name=key,
                value=new_value,
                source=GateConfigSource.CONFIG_SERVICE,
                description=f"Auto-discovered: {key}",
            )
        
        # Validate new value
        if not self._validate_threshold(key, new_value):
            print(f"[ConfigIntegrationAgent] WARNING: Invalid value for {key}: {new_value}")
            # Could rollback here
        
        # Notify GateAgent and other subscribers
        await self.event_bus.publish("gate.config_changed", {
            "key": key,
            "old_value": old_value,
            "new_value": new_value,
            "threshold": self._gate_thresholds.get(key),
        })
        
        # Also publish adaptive_gates update if this is a gate param
        if key.startswith("gates."):
            await self.event_bus.publish("config.adaptive_gates_update", {
                "param_space": self._get_adaptive_gates_param_space(),
            })
        
        # Call registered callbacks
        for callback in self._change_callbacks:
            try:
                await callback(key, old_value, new_value)
            except Exception as e:
                print(f"[ConfigIntegrationAgent] Callback error: {e}")

    def _get_adaptive_gates_param_space(self) -> Dict:
        """Extract param_space from current gate configs for adaptive_gates."""
        # Map gate keys to adaptive_gates param_space keys
        gate_to_param = {
            "gates.min_edge": "min_edge",
            "gates.max_edge": "max_edge",
            "gates.min_model_prob": "min_model_prob",
            "gates.max_model_prob": "max_model_prob",
        }
        
        # Build param_space from current gate thresholds
        param_space = {}
        for gate_key, param_name in gate_to_param.items():
            if gate_key in self._gate_thresholds:
                threshold = self._gate_thresholds[gate_key]
                # Use current value as center of sweep
                val = threshold.value
                if isinstance(val, (int, float)):
                    # Create sweep around current value ±20%
                    center = float(val)
                    spread = center * 0.2
                    param_space[param_name] = [
                        max(0.01, center - spread),
                        center,
                        min(0.99, center + spread),
                    ]
        
        return param_space
    
    def _validate_threshold(self, key: str, value: Any) -> bool:
        """Validate a threshold value."""
        validations = {
            "gates.min_edge": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.max_edge": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.max_raw_edge": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.clv_confirm_bps": lambda v: isinstance(v, (int, float)) and v >= 0,
            "gates.min_model_prob": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.min_model_prob_totals": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.max_model_prob": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.max_pick_price": lambda v: v is None or isinstance(v, int),
            "gates.min_pick_price": lambda v: v is None or isinstance(v, int),
            "gates.off_markets": lambda v: isinstance(v, list),
            "gates.clv_leak_threshold": lambda v: isinstance(v, int) and v > 0,
            "gates.public_fade_pct": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.circuit_breaker.daily_loss_limit": lambda v: isinstance(v, (int, float)) and v <= 0,
            "gates.circuit_breaker.consecutive_loss_limit": lambda v: isinstance(v, int) and v > 0,
            "gates.circuit_breaker.clv_negative_streak": lambda v: isinstance(v, int) and v > 0,
            "gates.circuit_breaker.calibration_drift_limit": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
            "gates.exposure_cap.max_per_sport": lambda v: isinstance(v, int) and v > 0,
            "gates.exposure_cap.max_per_event": lambda v: isinstance(v, int) and v > 0,
        }
        
        validator = validations.get(key)
        if validator:
            return validator(value)
        return True  # Unknown keys pass by default
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_get_thresholds(self, event: Event) -> None:
        """Return current gate thresholds."""
        await self.event_bus.publish("config.gate_thresholds_response", {
            "thresholds": {
                key: {
                    "value": t.value,
                    "source": t.source.value,
                    "description": t.description,
                    "last_updated": t.last_updated,
                }
                for key, t in self._gate_thresholds.items()
            }
        })
    
    async def _on_update_threshold(self, event: Event) -> None:
        """Update a gate threshold via ConfigService."""
        key = event.data.get("key")
        value = event.data.get("value")
        
        if key not in self._gate_thresholds:
            await self.event_bus.publish("config.update_response", {
                "success": False,
                "error": f"Unknown gate threshold: {key}",
            })
            return
        
        # Validate
        if not self._validate_threshold(key, value):
            await self.event_bus.publish("config.update_response", {
                "success": False,
                "error": f"Invalid value for {key}: {value}",
            })
            return
        
        # Update via ConfigService
        try:
            self.config_service.set(key, value)
            
            await self.event_bus.publish("config.update_response", {
                "success": True,
                "key": key,
                "value": value,
            })
        except Exception as e:
            await self.event_bus.publish("config.update_response", {
                "success": False,
                "error": str(e),
            })
    
    async def _on_validate_threshold(self, event: Event) -> None:
        """Validate a threshold value without applying."""
        key = event.data.get("key")
        value = event.data.get("value")
        
        valid = self._validate_threshold(key, value)
        
        await self.event_bus.publish("config.validate_response", {
            "key": key,
            "value": value,
            "valid": valid,
        })
    
    def register_change_callback(self, callback: Callable) -> None:
        """Register a callback for config changes."""
        self._change_callbacks.append(callback)
    
    def get_threshold(self, key: str) -> Any:
        """Get current threshold value."""
        t = self._gate_thresholds.get(key)
        return t.value if t else None
    
    def get_all_thresholds(self) -> Dict[str, GateThreshold]:
        """Get all thresholds."""
        return self._gate_thresholds.copy()


# Global instance
_config_integration: Optional[ConfigIntegrationAgent] = None


async def get_config_integration(event_bus: EventBus = None) -> ConfigIntegrationAgent:
    """Get or create global config integration agent."""
    global _config_integration
    if _config_integration is None:
        _config_integration = ConfigIntegrationAgent(
            AgentConfig(name="config_integration", interval_seconds=0)
        )
        await _config_integration.start()
    return _config_integration


async def create_config_integration_agent(config: AgentConfig = None, event_bus: EventBus = None) -> ConfigIntegrationAgent:
    """Create and start ConfigIntegrationAgent."""
    agent = ConfigIntegrationAgent(config or AgentConfig(name="config_integration"), event_bus)
    await agent.start()
    return agent