"""
Base classes for StatScout agents.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
from enum import Enum
import asyncio
import uuid
from collections import defaultdict


@dataclass
class Event:
    """Event for agent communication."""
    type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    correlation_id: Optional[str] = None


class EventBus:
    """Simple event bus for agent communication."""
    
    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._running = False
    
    def subscribe(self, event_type: str, handler: Callable) -> None:
        """Subscribe to an event type."""
        self._subscribers[event_type].append(handler)
    
    def unsubscribe(self, event_type: str, handler: Callable) -> None:
        """Unsubscribe from an event type."""
        if handler in self._subscribers.get(event_type, []):
            self._subscribers[event_type].remove(handler)
    
    async def publish(self, event_type: str, payload: Dict[str, Any], source: str = "") -> None:
        """Publish an event to all subscribers."""
        event = Event(
            type=event_type,
            payload=payload,
            source=source,
        )
        for handler in self._subscribers.get(event_type, []):
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception:
                pass  # Don't let handler errors break the bus
    
    def get_subscribers(self, event_type: str) -> List[Callable]:
        """Get subscribers for an event type."""
        return self._subscribers.get(event_type, [])


class AgentStatus(str, Enum):
    """Agent lifecycle status."""
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class AgentConfig:
    """Configuration for an agent."""
    name: str
    enabled: bool = True
    interval_seconds: float = 60.0  # How often to run main loop
    max_concurrent_tasks: int = 5
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    """Runtime state of an agent."""
    agent_id: str
    name: str
    status: AgentStatus = AgentStatus.STOPPED
    started_at: Optional[datetime] = None
    last_run_at: Optional[datetime] = None
    last_error: Optional[str] = None
    run_count: int = 0
    error_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Base class for all StatScout agents."""
    
    def __init__(self, config: AgentConfig, event_bus=None):
        self.config = config
        self.event_bus = event_bus
        self.state = AgentState(
            agent_id=str(uuid.uuid4())[:8],
            name=config.name,
        )
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._shutdown_event = self._stop_event  # Alias for compatibility
        self._semaphore = asyncio.Semaphore(config.max_concurrent_tasks)
    
    @property
    def is_running(self) -> bool:
        return self.state.status == AgentStatus.RUNNING
    
    @property
    def is_healthy(self) -> bool:
        return self.state.status not in (AgentStatus.ERROR, AgentStatus.STOPPED)
    
    async def start(self) -> None:
        """Start the agent."""
        if self.state.status == AgentStatus.RUNNING:
            return
        
        self.state.status = AgentStatus.STARTING
        self.state.started_at = datetime.utcnow()
        self._stop_event.clear()
        
        try:
            await self._on_start()
            self.state.status = AgentStatus.RUNNING
            self._task = asyncio.create_task(self._run_loop())
        except Exception as e:
            self.state.status = AgentStatus.ERROR
            self.state.last_error = str(e)
            raise
    
    async def stop(self, timeout: float = 30.0) -> None:
        """Stop the agent gracefully."""
        if self.state.status == AgentStatus.STOPPED:
            return
        
        self.state.status = AgentStatus.STOPPING
        self._stop_event.set()
        
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=timeout)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
        
        await self._on_stop()
        self.state.status = AgentStatus.STOPPED
    
    async def pause(self) -> None:
        """Pause the agent."""
        if self.state.status == AgentStatus.RUNNING:
            self.state.status = AgentStatus.PAUSED
    
    async def resume(self) -> None:
        """Resume the agent."""
        if self.state.status == AgentStatus.PAUSED:
            self.state.status = AgentStatus.RUNNING
    
    async def _run_loop(self) -> None:
        """Main run loop."""
        while not self._stop_event.is_set():
            if self.state.status == AgentStatus.PAUSED:
                await asyncio.sleep(1.0)
                continue
            
            try:
                await self._run_once()
                self.state.run_count += 1
                self.state.last_run_at = datetime.utcnow()
            except Exception as e:
                self.state.error_count += 1
                self.state.last_error = str(e)
                # Log error but continue running
                if self.event_bus:
                    await self.event_bus.publish("agent.error", {
                        "agent": self.config.name,
                        "error": str(e),
                    })
            
            # Wait for next interval or stop signal
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.config.interval_seconds
                )
                break  # Stop event was set
            except asyncio.TimeoutError:
                continue  # Normal interval timeout, continue loop
    
    @abstractmethod
    async def _on_start(self) -> None:
        """Called when agent starts. Override in subclass."""
        pass
    
    @abstractmethod
    async def _on_stop(self) -> None:
        """Called when agent stops. Override in subclass."""
        pass
    
    @abstractmethod
    async def _run_once(self) -> None:
        """Single iteration of agent work. Override in subclass."""
        pass
    
    def get_status(self) -> Dict[str, Any]:
        """Get agent status for monitoring."""
        return {
            "agent_id": self.state.agent_id,
            "name": self.state.name,
            "status": self.state.status.value,
            "started_at": self.state.started_at.isoformat() if self.state.started_at else None,
            "last_run_at": self.state.last_run_at.isoformat() if self.state.last_run_at else None,
            "run_count": self.state.run_count,
            "error_count": self.state.error_count,
            "last_error": self.state.last_error,
            "metadata": self.state.metadata,
        }


# Convenience decorator for event handlers
def event_handler(event_type: str):
    """Decorator to register event handler on agent."""
    def decorator(func):
        func._event_type = event_type
        return func
    return decorator

# Alias for backward compatibility
Agent = BaseAgent