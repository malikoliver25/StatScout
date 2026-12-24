"""
Event Bus - Pub/Sub system for agent communication.
"""
from typing import Dict, List, Callable, Any, Awaitable
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
import asyncio
import uuid


@dataclass
class Event:
    """Event message for inter-agent communication."""
    event_type: str
    data: Dict[str, Any]
    source: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    correlation_id: str = ""


Handler = Callable[[Event], Awaitable[None]]


class EventBus:
    """Simple async pub/sub event bus for agent communication."""
    
    def __init__(self):
        self._subscribers: Dict[str, List[Handler]] = defaultdict(list)
        self._middleware: List[Callable[[Event], Awaitable[Event]]] = []
        self._event_log: List[Event] = []
        self._max_log_size = 1000
    
    def subscribe(self, event_type: str, handler: Handler) -> Callable[[], None]:
        """Subscribe to an event type. Returns unsubscribe function."""
        self._subscribers[event_type].append(handler)
        
        def unsubscribe():
            if handler in self._subscribers[event_type]:
                self._subscribers[event_type].remove(handler)
        
        return unsubscribe
    
    def add_middleware(self, middleware: Callable[[Event], Awaitable[Event]]) -> None:
        """Add middleware to process events before delivery."""
        self._middleware.append(middleware)
    
    async def publish(self, event_type: str, data: Dict[str, Any], 
                      source: str = "", correlation_id: str = "") -> None:
        """Publish an event to all subscribers."""
        event = Event(
            event_type=event_type,
            data=data,
            source=source,
            correlation_id=correlation_id or str(uuid.uuid4())[:8],
        )
        
        # Apply middleware
        for middleware in self._middleware:
            event = await middleware(event)
        
        # Log event
        self._event_log.append(event)
        if len(self._event_log) > self._max_log_size:
            self._event_log = self._event_log[-self._max_log_size:]
        
        # Deliver to subscribers
        handlers = self._subscribers.get(event_type, [])
        if not handlers:
            return
        
        # Run all handlers concurrently
        await asyncio.gather(
            *[self._safe_call(handler, event) for handler in handlers],
            return_exceptions=True
        )
    
    async def _safe_call(self, handler: Handler, event: Event) -> None:
        """Safely call handler, catching and logging exceptions."""
        try:
            await handler(event)
        except Exception as e:
            # Log exception with event type for debugging
            import traceback
            print(f"[EventBus] ERROR in handler for {event.event_type}: {e}")
            traceback.print_exc()
            # Emit error event for monitoring
            try:
                await self.publish("event_bus.handler_error", {
                    "event_type": event.event_type,
                    "handler": str(handler),
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                })
            except Exception:
                pass
    
    def get_recent_events(self, event_type: str = None, limit: int = 100) -> List[Event]:
        """Get recent events from log."""
        events = self._event_log
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events[-limit:]
    
    def clear_log(self) -> None:
        """Clear event log."""
        self._event_log.clear()


# Global event bus instance
_event_bus: "EventBus" = None


def get_event_bus() -> EventBus:
    """Get global event bus instance."""
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus


def set_event_bus(bus: EventBus) -> None:
    """Set global event bus instance."""
    global _event_bus
    _event_bus = bus