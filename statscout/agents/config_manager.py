"""
ConfigManager - Single Writer for config.yaml (prevents collision)

All agents that need to update config.yaml go through this manager.
Uses file locking and version control to prevent race conditions.
"""

import asyncio
import time
import yaml
import fcntl
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
from threading import Lock

from .base import BaseAgent, Event, EventBus, AgentConfig


@dataclass
class ConfigChange:
    """A proposed config change with metadata."""
    change_id: str
    agent_name: str
    timestamp: float
    path: List[str]  # e.g., ["gates", "min_consensus"]
    old_value: Any
    new_value: Any
    reason: str
    priority: str  # "low", "normal", "high", "critical"
    auto_apply: bool = False


class ConfigManager(BaseAgent):
    """
    Single writer for config.yaml with file locking and change tracking.
    
    All agents submit ConfigChange requests via event bus.
    ConfigManager applies them atomically with locking.
    Maintains audit trail of all changes.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        self.config_path = Path(config.params.get("config_path", "statscout/config.yaml"))
        self.backup_dir = Path(config.params.get("backup_dir", "statscout/config_backups"))
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory state
        self._pending_changes: List[ConfigChange] = []
        self._change_history: List[ConfigChange] = []
        self._current_config: Dict[str, Any] = {}
        self._lock = Lock()
        self._file_lock_path = self.backup_dir / ".config.lock"
        
        # Load initial config
        self._load_config()
        
        # Subscriptions
        self.event_bus.subscribe("config.request_change", self._on_request_change)
        self.event_bus.subscribe("config.get_current", self._on_get_current)
        self.event_bus.subscribe("config.get_history", self._on_get_history)
        self.event_bus.subscribe("config.force_reload", self._on_force_reload)
    
    def _load_config(self) -> None:
        """Load config from disk."""
        try:
            with open(self.config_path, 'r') as f:
                self._current_config = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"[ConfigManager] Failed to load config: {e}")
            self._current_config = {}
    
    async def _on_start(self) -> None:
        print(f"[ConfigManager] Started - managing {self.config_path}")
        # Publish initial config to all agents
        await self.event_bus.publish("config.loaded", {"config": self._current_config})
    
    async def _on_request_change(self, event: Event) -> None:
        """Handle config change request from agent."""
        change = ConfigChange(
            change_id=f"change_{event.data.get('agent', 'unknown')}_{int(time.time() * 1000)}",
            agent_name=event.data.get("agent", "unknown"),
            timestamp=time.time(),
            path=event.data.get("path", []),
            old_value=event.data.get("old_value"),
            new_value=event.data.get("new_value"),
            reason=event.data.get("reason", ""),
            priority=event.data.get("priority", "normal"),
            auto_apply=event.data.get("auto_apply", False)
        )
        
        with self._lock:
            self._pending_changes.append(change)
        
        # If auto_apply and high priority, apply immediately
        if change.auto_apply and change.priority in ("high", "critical"):
            await self._apply_change(change)
        
        # Respond to requesting agent
        await self.event_bus.publish("config.change_queued", {
            "change_id": change.change_id,
            "status": "queued" if not (change.auto_apply and change.priority in ("high", "critical")) else "applied"
        })
    
    async def _on_get_current(self, event: Event) -> None:
        """Return current config."""
        request_id = event.data.get("request_id")
        await self.event_bus.publish("config.current_result", {
            "request_id": request_id,
            "config": self._current_config
        })
    
    async def _on_get_history(self, event: Event) -> None:
        """Return change history."""
        request_id = event.data.get("request_id")
        limit = event.data.get("limit", 100)
        
        await self.event_bus.publish("config.history_result", {
            "request_id": request_id,
            "history": self._change_history[-limit:]
        })
    
    async def _on_force_reload(self, event: Event) -> None:
        """Force reload config from disk."""
        self._load_config()
        await self.event_bus.publish("config.loaded", {"config": self._current_config})
    
    async def _apply_change(self, change: ConfigChange) -> bool:
        """Apply a single change atomically with file locking."""
        lock_file = None
        try:
            # Acquire file lock
            lock_file = open(self._file_lock_path, 'w')
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            
            # Reload latest config (in case other process changed it)
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
            
            # Navigate to target path
            target = config
            for key in change.path[:-1]:
                if key not in target:
                    target[key] = {}
                target = target[key]
            
            final_key = change.path[-1]
            old_value = target.get(final_key)
            
            # Apply change
            target[final_key] = change.new_value
            
            # Create backup
            backup_path = self.backup_dir / f"config_{int(time.time())}.yaml"
            with open(backup_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            # Write new config atomically
            temp_path = self.config_path.with_suffix('.yaml.tmp')
            with open(temp_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            # Atomic rename
            temp_path.replace(self.config_path)
            
            # Update in-memory
            self._current_config = config
            
            # Record in history
            change.old_value = old_value
            self._change_history.append(change)
            if change in self._pending_changes:
                self._pending_changes.remove(change)
            
            print(f"[ConfigManager] Applied change {change.change_id}: {'.'.join(change.path)} = {change.new_value} (from {old_value})")
            
            # Notify all agents of config change
            await self.event_bus.publish("config.changed", {
                "change_id": change.change_id,
                "path": change.path,
                "old_value": old_value,
                "new_value": change.new_value,
                "agent": change.agent_name,
                "reason": change.reason
            })
            
            return True
            
        except Exception as e:
            print(f"[ConfigManager] Failed to apply change {change.change_id}: {e}")
            return False
        finally:
            if lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                lock_file.close()
    
    async def process_pending_changes(self) -> int:
        """Process all pending changes (called periodically)."""
        applied = 0
        with self._lock:
            pending = list(self._pending_changes)
        
        for change in pending:
            if await self._apply_change(change):
                applied += 1
        
        return applied


# ============================================================
# Factory Function
# ============================================================

def create_config_manager(config: AgentConfig, event_bus: EventBus) -> ConfigManager:
    """Factory function for ConfigManager."""
    return ConfigManager(config, event_bus)