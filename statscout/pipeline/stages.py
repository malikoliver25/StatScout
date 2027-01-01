"""
Event-driven pipeline stages for the betting pipeline.
Each stage is an independent, testable unit that processes events from an event bus.
"""

from __future__ import annotations
import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PipelineEvent:
    """Base event for pipeline communication."""
    event_type: str
    payload: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.utcnow)
    trace_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StageResult:
    """Result of a stage execution."""
    stage_name: str
    status: StageStatus
    events_produced: List[PipelineEvent] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0


class PipelineStage(ABC):
    """Abstract base class for pipeline stages."""
    
    def __init__(self, name: str, config: Optional[Dict] = None):
        self.name = name
        self.config = config or {}
        self._subscribers: List[Callable[[PipelineEvent], Awaitable[None]]] = []
        self._event_bus: Optional['EventBus'] = None
    
    @abstractmethod
    async def process(self, event: PipelineEvent) -> StageResult:
        """Process a single event. Must be implemented by subclasses."""
        pass
    
    def subscribe(self, callback: Callable[[PipelineEvent], Awaitable[None]]) -> None:
        """Subscribe to events produced by this stage."""
        self._subscribers.append(callback)
    
    def set_event_bus(self, bus: 'EventBus') -> None:
        self._event_bus = bus
    
    async def emit(self, event: PipelineEvent) -> None:
        """Emit an event to subscribers and event bus."""
        for sub in self._subscribers:
            try:
                await sub(event)
            except Exception as e:
                logger.error(f"Subscriber error in {self.name}: {e}")
        if self._event_bus:
            await self._event_bus.publish(event)


class EventBus:
    """Central event bus for pipeline communication."""
    
    def __init__(self):
        self._subscribers: Dict[str, List[Callable[[PipelineEvent], Awaitable[None]]]] = {}
        self._event_history: List[PipelineEvent] = []
        self._max_history = 10000
    
    def subscribe(self, event_type: str, callback: Callable[[PipelineEvent], Awaitable[None]]) -> None:
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)
    
    def unsubscribe(self, event_type: str, callback: Callable[[PipelineEvent], Awaitable[None]]) -> None:
        if event_type in self._subscribers:
            self._subscribers[event_type].remove(callback)
    
    async def publish(self, event: PipelineEvent) -> None:
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history = self._event_history[-self._max_history:]
        
        # Notify specific subscribers
        if event.event_type in self._subscribers:
            for callback in self._subscribers[event.event_type]:
                try:
                    await callback(event)
                except Exception as e:
                    logger.error(f"EventBus subscriber error for {event.event_type}: {e}")
        
        # Notify wildcard subscribers
        if '*' in self._subscribers:
            for callback in self._subscribers['*']:
                try:
                    await callback(event)
                except Exception as e:
                    logger.error(f"EventBus wildcard subscriber error: {e}")
    
    def get_history(self, event_type: Optional[str] = None, limit: int = 100) -> List[PipelineEvent]:
        events = self._event_history
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events[-limit:]


class Pipeline:
    """Orchestrates pipeline stages with event-driven execution."""
    
    def __init__(self, name: str, event_bus: Optional[EventBus] = None):
        self.name = name
        self.event_bus = event_bus or EventBus()
        self.stages: List[PipelineStage] = []
        self._stage_map: Dict[str, PipelineStage] = {}
        self._running = False
    
    def add_stage(self, stage: PipelineStage) -> 'Pipeline':
        stage.set_event_bus(self.event_bus)
        self.stages.append(stage)
        self._stage_map[stage.name] = stage
        return self
    
    def get_stage(self, name: str) -> Optional[PipelineStage]:
        return self._stage_map.get(name)
    
    async def run(self, initial_event: PipelineEvent) -> List[StageResult]:
        """Run the pipeline with an initial event."""
        self._running = True
        results = []
        
        # Publish initial event
        await self.event_bus.publish(initial_event)
        
        for stage in self.stages:
            if not self._running:
                break
            
            # Create stage event
            stage_event = PipelineEvent(
                event_type=f"stage.{stage.name}.start",
                payload={"initial_event": initial_event.payload},
                trace_id=initial_event.trace_id
            )
            
            start_time = time.time()
            result = await stage.process(stage_event)
            result.duration_ms = (time.time() - start_time) * 1000
            
            results.append(result)
            
            # Emit completion event
            completion_event = PipelineEvent(
                event_type=f"stage.{stage.name}.complete",
                payload={"result": result.__dict__},
                trace_id=initial_event.trace_id
            )
            await self.event_bus.publish(completion_event)
            
            if result.status == StageStatus.FAILED:
                logger.error(f"Stage {stage.name} failed: {result.error}")
                if self.config.get("stop_on_failure", True):
                    break
        
        self._running = False
        return results
    
    def stop(self) -> None:
        self._running = False


# Concrete Stage Implementations

class FetchEventsStage(PipelineStage):
    """Stage 1: Fetch events from Odds API and other sources."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            sport = event.payload.get("sport", "all")
            date = event.payload.get("date", datetime.utcnow().strftime("%Y-%m-%d"))
            
            # Import here to avoid circular imports
            from .. import odds_api
            from ..fetch import espn
            
            # Fetch odds
            odds_events = await asyncio.to_thread(
                odds_api.get_events, sport, date
            )
            
            # Fetch ESPN data for enrichment
            espn_data = {}
            if odds_events:
                event_ids = [e.get("id") for e in odds_events if e.get("id")]
                espn_data = await asyncio.to_thread(
                    espn.batch_fetch, event_ids
                )
            
            # Emit fetched events
            for ev in odds_events:
                await self.emit(PipelineEvent(
                    event_type="event.fetched",
                    payload={"event": ev, "espn_data": espn_data.get(ev.get("id"), {})},
                    trace_id=self._generate_trace_id()
                ))
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"events_fetched": len(odds_events)},
                duration_ms=(time.time() - time.time()) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )
    
    def _generate_trace_id(self) -> str:
        import uuid
        return str(uuid.uuid4())[:8]


class EnrichContextStage(PipelineStage):
    """Stage 2: Enrich events with context (weather, injuries, news, etc.)."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        enriched_count = 0
        try:
            # This stage consumes event.fetched events
            # In practice, you'd collect events from the bus
            # For now, process from payload
            events = event.payload.get("events", [])
            
            for ev in events:
                # Enrich with weather, injuries, news, etc.
                enriched = await self._enrich_event(ev)
                await self.emit(PipelineEvent(
                    event_type="event.enriched",
                    payload={"event": enriched},
                    trace_id=event.trace_id
                ))
                enriched_count += 1
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"events_enriched": enriched_count},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )
    
    async def _enrich_event(self, event: dict) -> dict:
        # Enrichment logic here
        return event


class ScoreCandidatesStage(PipelineStage):
    """Stage 3: Score all candidate sides."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            scored_count = 0
            # Process enriched events
            # Would consume from event bus in real implementation
            scored_count = event.payload.get("scored_count", 0)
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"candidates_scored": scored_count},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


class FilterCandidatesStage(PipelineStage):
    """Stage 4: Apply filters (edge, price, CLV, etc.)."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            filtered_count = 0
            # Filtering logic
            filtered_count = event.payload.get("filtered_count", 0)
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"candidates_filtered": filtered_count},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


class SelectPicksStage(PipelineStage):
    """Stage 5: Select final picks with ranking and caps."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            picks = event.payload.get("picks", [])
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"picks_selected": len(picks)},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


class ShipPicksStage(PipelineStage):
    """Stage 6: Ship picks (Telegram, logging, DB)."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            picks = event.payload.get("picks", [])
            shipped = 0
            
            for pick in picks:
                # Ship to Telegram, log to DB
                shipped += 1
            
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"picks_shipped": shipped},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


class AuditLogStage(PipelineStage):
    """Stage 7: Audit logging and event sourcing."""
    
    async def process(self, event: PipelineEvent) -> StageResult:
        start = time.time()
        try:
            # Log all decisions to event store
            return StageResult(
                stage_name=self.name,
                status=StageStatus.COMPLETED,
                metrics={"events_logged": 1},
                duration_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return StageResult(
                stage_name=self.name,
                status=StageStatus.FAILED,
                error=str(e),
                duration_ms=(time.time() - start_time) * 1000
            )


def create_default_pipeline(config: Dict = None) -> Pipeline:
    """Create the default betting pipeline with all stages."""
    pipeline = Pipeline("betting_pipeline")
    
    pipeline.add_stage(FetchEventsStage("fetch_events"))
    pipeline.add_stage(EnrichContextStage("enrich_context"))
    pipeline.add_stage(ScoreCandidatesStage("score_candidates"))
    pipeline.add_stage(FilterCandidatesStage("filter_candidates"))
    pipeline.add_stage(SelectPicksStage("select_picks"))
    pipeline.add_stage(ShipPicksStage("ship_picks"))
    pipeline.add_stage(AuditLogStage("audit_log"))
    
    return pipeline