"""
Agent Registry - Discovery and management of agents.
"""
from typing import Dict, Type, Optional, List, Any
from dataclasses import dataclass, field
from .base import BaseAgent, AgentConfig, AgentState
from .event_bus import EventBus, get_event_bus
import asyncio


@dataclass
class AgentRegistration:
    """Agent registration info."""
    agent_class: Type[BaseAgent]
    config: AgentConfig
    instance: Optional[BaseAgent] = None
    tags: List[str] = field(default_factory=list)


class AgentRegistry:
    """Registry for agent discovery and lifecycle management."""
    
    def __init__(self, event_bus: EventBus = None):
        self._registrations: Dict[str, AgentRegistration] = {}
        self._event_bus = event_bus or get_event_bus()
        self._startup_order: List[str] = []
        self._shutdown_order: List[str] = []
    
    def register(self, 
                 name: str, 
                 agent_class: Type[BaseAgent], 
                 config: AgentConfig = None,
                 tags: List[str] = None,
                 auto_start: bool = False,
                 depends_on: List[str] = None) -> str:
        """Register an agent class with configuration."""
        if name in self._registrations:
            raise ValueError(f"Agent '{name}' already registered")
        
        if config is None:
            config = AgentConfig(name=name)
        elif config.name != name:
            config.name = name
        
        registration = AgentRegistration(
            agent_class=agent_class,
            config=config,
            tags=tags or [],
        )
        
        self._registrations[name] = registration
        
        # Handle dependencies for startup/shutdown order
        if depends_on:
            for dep in depends_on:
                if dep not in self._registrations:
                    raise ValueError(f"Dependency '{dep}' not registered")
        
        return name
    
    def unregister(self, name: str) -> bool:
        """Unregister an agent."""
        if name not in self._registrations:
            return False
        
        del self._registrations[name]
        return True
    
    def get(self, name: str) -> Optional[AgentRegistration]:
        """Get agent registration by name."""
        return self._registrations.get(name)
    
    def get_instance(self, name: str) -> Optional[BaseAgent]:
        """Get running agent instance."""
        reg = self._registrations.get(name)
        return reg.instance if reg else None
    
    def list_agents(self, tags: List[str] = None) -> List[str]:
        """List registered agent names, optionally filtered by tags."""
        if tags is None:
            return list(self._registrations.keys())
        
        return [
            name for name, reg in self._registrations.items()
            if any(tag in reg.tags for tag in tags)
        ]
    
    def create_instance(self, name: str) -> BaseAgent:
        """Create agent instance (but don't start)."""
        reg = self._registrations.get(name)
        if not reg:
            raise ValueError(f"Agent '{name}' not registered")
        
        if reg.instance is not None:
            raise RuntimeError(f"Agent '{name}' already instantiated")
        
        reg.instance = reg.agent_class(reg.config, self._event_bus)
        return reg.instance
    
    async def start_agent(self, name: str) -> BaseAgent:
        """Create and start an agent."""
        agent = self.create_instance(name)
        await agent.start()
        return agent
    
    async def stop_agent(self, name: str, timeout: float = 30.0) -> bool:
        """Stop an agent."""
        reg = self._registrations.get(name)
        if not reg or not reg.instance:
            return False
        
        await reg.instance.stop(timeout)
        reg.instance = None
        return True
    
    async def start_all(self, tag: str = None) -> Dict[str, BaseAgent]:
        """Start all registered agents (or those with tag)."""
        names = self.list_agents(tags=[tag] if tag else None)
        # Sort by dependencies (simplified - could use topological sort)
        started = {}
        
        for name in names:
            reg = self._registrations[name]
            if reg.config.enabled:
                try:
                    agent = await self.start_agent(name)
                    started[name] = agent
                except Exception as e:
                    print(f"Failed to start agent '{name}': {e}")
        
        return started
    
    async def stop_all(self, timeout: float = 30.0) -> Dict[str, bool]:
        """Stop all running agents."""
        results = {}
        for name, reg in self._registrations.items():
            if reg.instance:
                results[name] = await self.stop_agent(name, timeout)
            else:
                results[name] = True  # Already stopped
        return results
    
    def get_status_all(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all agents."""
        status = {}
        for name, reg in self._registrations.items():
            if reg.instance:
                status[name] = reg.instance.get_status()
            else:
                status[name] = {
                    "name": name,
                    "status": "not_started",
                    "config": {
                        "enabled": reg.config.enabled,
                        "interval_seconds": reg.config.interval_seconds,
                        "tags": reg.tags,
                    }
                }
        return status


# Global registry instance
_registry: "AgentRegistry" = None


def get_registry() -> AgentRegistry:
    """Get global agent registry instance."""
    global _registry
    if _registry is None:
        _registry = AgentRegistry()
    return _registry


def set_registry(registry: AgentRegistry) -> None:
    """Set global agent registry instance."""
    global _registry
    _registry = registry


# Convenience function for quick registration
def register_agent(name: str, agent_class: Type[BaseAgent], **kwargs) -> str:
    """Quick register an agent with global registry."""
    return get_registry().register(name, agent_class, **kwargs)