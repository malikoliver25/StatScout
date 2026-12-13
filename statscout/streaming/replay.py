"""
Replay Manager - Message replay and time-travel debugging.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable, AsyncIterator
from enum import Enum
from typing import TYPE_CHECKING

from .stream import Stream, StreamConfig, Message, MessageHeaders, StreamType, MessagePriority

if TYPE_CHECKING:
    from .stream import Stream


class ReplayMode(str, Enum):
    """Replay mode."""
    EXACT = "exact"              # Exact replay with original timing
    FAST = "fast"                # As fast as possible
    CONTROLLED = "controlled"    # Controlled rate
    DEBUG = "debug"              # Step-through debugging


@dataclass
class ReplayConfig:
    """Configuration for replay."""
    mode: ReplayMode = ReplayMode.FAST
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    start_id: Optional[str] = None
    end_id: Optional[str] = None
    speed_multiplier: float = 1.0  # For controlled mode
    filter_streams: List[str] = field(default_factory=list)
    filter_types: List[str] = field(default_factory=list)
    transform_fn: Optional[Callable] = None  # Transform messages during replay
    stop_on_error: bool = True
    max_messages: int = 0  # 0 = unlimited
    replay_to_stream: Optional[str] = None  # Replay to different stream


@dataclass
class ReplayResult:
    """Result of a replay operation."""
    replay_id: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    total_messages: int = 0
    processed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: List[str] = field(default_factory=list)
    status: str = "running"  # running, completed, failed, cancelled
    error: Optional[str] = None


class ReplayManager:
    """
    Replay Manager - Message replay and time-travel debugging.
    
    Features:
    - Time-range based replay
    - Message ID range replay
    - Speed-controlled replay
    - Message transformation during replay
    - Replay to different streams
    - Debugging with breakpoints
    - Replay metrics and progress tracking
    """
    
    def __init__(self, redis_client, streams: Dict[str, Stream]):
        self.redis = redis_client
        self.streams = streams
        self._active_replays: Dict[str, ReplayResult] = {}
        self._replay_history: List = []
        self._breakpoints: Dict[str, List] = {}
    
    async def replay(self, config: ReplayConfig) -> ReplayResult:
        """Execute a replay operation."""
        replay_id = f"replay_{uuid.uuid4().hex[:12]}"
        
        result = ReplayResult(
            replay_id=replay_id,
            started_at=datetime.utcnow(),
        )
        
        self._active_replays[replay_id] = result
        
        try:
            if config.start_id or config.end_id:
                await self._replay_by_id_range(config, result)
            else:
                await self._replay_by_time_range(config, result)
            
            result.status = "completed"
            result.completed_at = datetime.utcnow()
            
        except Exception as e:
            result.status = "failed"
            result.error = str(e)
            result.completed_at = datetime.utcnow()
        
        # Move to history
        self._replay_history.append(result)
        self._active_replays.pop(replay_id, None)
        
        return result
    
    async def _replay_by_time_range(self, config: ReplayConfig, result: ReplayResult) -> None:
        """Replay messages within a time range."""
        streams = config.filter_streams or list(self.streams.keys())
        
        for stream_name in streams:
            if config.max_messages and result.processed >= config.max_messages:
                break
            
            stream = self.streams.get(stream_name)
            if not stream:
                continue
            
            # Get messages in time range
            messages = await self._get_messages_in_range(
                stream, config.start_time, config.end_time
            )
            
            # Apply filters
            filtered = self._filter_messages(messages, config)
            
            # Process messages
            for msg in filtered:
                if config.max_messages and result.processed >= config.max_messages:
                    break
                
                if config.transform_fn:
                    try:
                        msg = config.transform_fn(msg)
                    except Exception as e:
                        result.errors.append(f"Transform error: {e}")
                        result.failed += 1
                        continue
                
                # Replay to target stream
                if config.replay_to_stream:
                    target_stream = self.streams.get(config.replay_to_stream)
                    if target_stream:
                        await target_stream.add(msg)
                        result.processed += 1
                else:
                    # Replay to same stream (for debugging)
                    result.processed += 1
                
                # Control replay speed
                if config.mode == ReplayMode.CONTROLLED:
                    await asyncio.sleep(1.0 / max(config.speed_multiplier, 0.01))
            
            result.total_messages += len(filtered)
    
    async def _replay_by_id_range(self, config: ReplayConfig, result: ReplayResult) -> None:
        """Replay messages by ID range."""
        streams = config.filter_streams or list(self.streams.keys())
        
        for stream_name in streams:
            stream = self.streams.get(stream_name)
            if not stream:
                continue
            
            # Get messages by ID range
            messages = await stream.get_range(
                start=config.start_id or "-",
                end=config.end_id or "+",
                count=config.max_messages,
            )
            
            # Apply filters
            filtered = self._filter_messages(messages, config)
            
            for msg in filtered:
                if result.processed >= config.max_messages:
                    break
                
                if config.transform_fn:
                    try:
                        msg = config.transform_fn(msg)
                    except Exception as e:
                        result.errors.append(f"Transform error: {e}")
                        result.failed += 1
                        continue
                
                if config.replay_to_stream:
                    target_stream = self.streams.get(config.replay_to_stream)
                    if target_stream:
                        await target_stream.add(msg)
                        result.processed += 1
                else:
                    result.processed += 1
                
                if config.mode == ReplayMode.CONTROLLED:
                    await asyncio.sleep(1.0 / max(config.speed_multiplier, 0.01))
            
            result.total_messages += len(filtered)
    
    def _filter_messages(self, messages: List, config: ReplayConfig) -> List:
        """Apply filters to messages."""
        filtered = []
        for msg in messages:
            # Filter by stream type
            if config.filter_types and msg.headers.stream_type.value not in config.filter_types:
                continue
            
            # Filter by stream name
            if config.filter_streams:
                # Would need stream name on message
                pass
            
            filtered.append(msg)
        
        return filtered
    
    async def _get_messages_in_range(self, stream: Stream, 
                                    start: datetime, end: datetime) -> List:
        """Get messages within time range."""
        # This is a simplified implementation
        # In production, would use Redis sorted sets with timestamps
        # or query by timestamp in message payload
        
        # For now, get all and filter
        messages = await stream.get_range(count=10000)
        
        filtered = []
        for msg in messages:
            msg_time = msg.headers.timestamp
            if start and msg_time < start:
                continue
            if end and msg_time > end:
                continue
            filtered.append(msg)
        
        return filtered
    
    # Debugging support
    def set_breakpoint(self, stream_name: str, condition: Callable) -> str:
        """Set a breakpoint on a stream."""
        bp_id = str(uuid.uuid4())
        if stream_name not in self._breakpoints:
            self._breakpoints[stream_name] = []
        self._breakpoints[stream_name].append({
            "id": bp_id,
            "condition": condition,
            "hit_count": 0,
        })
        return bp_id
    
    def remove_breakpoint(self, stream_name: str, bp_id: str) -> bool:
        """Remove a breakpoint."""
        if stream_name in self._breakpoints:
            self._breakpoints[stream_name] = [
                bp for bp in self._breakpoints[stream_name] if bp["id"] != bp_id
            ]
            return True
        return False
    
    def get_breakpoints(self, stream_name: str = None) -> Dict:
        """Get all breakpoints."""
        if stream_name:
            return {stream_name: self._breakpoints.get(stream_name, [])}
        return self._breakpoints
    
    # Replay control
    def get_active_replays(self) -> List:
        """Get active replays."""
        return list(self._active_replays.values())
    
    def get_replay(self, replay_id: str) -> Optional:
        """Get replay by ID."""
        return self._active_replays.get(replay_id)
    
    def cancel_replay(self, replay_id: str) -> bool:
        """Cancel a running replay."""
        if replay_id in self._active_replays:
            self._active_replays[replay_id].status = "cancelled"
            return True
        return False
    
    def get_replay_history(self, limit: int = 100) -> List:
        """Get replay history."""
        # In production, would persist to Redis
        return []  # Simplified


class ReplayDebugger:
    """Interactive replay debugger."""
    
    def __init__(self, replay_manager: ReplayManager):
        self.replay_manager = replay_manager
        self._step_mode = False
        self._current_message: Optional = None
        self._paused = False
    
    async def start_debug_replay(self, config: ReplayConfig) -> ReplayResult:
        """Start a debug replay session."""
        self._step_mode = True
        self._paused = False
        
        config.mode = ReplayMode.DEBUG
        
        # Set up step-through
        original_transform = config.transform_fn
        
        async def debug_transform(msg):
            self._current_message = msg
            self._paused = True
            
            # Wait for continue
            while self._paused:
                await asyncio.sleep(0.1)
            
            if original_transform:
                return original_transform(msg)
            return msg
        
        config.transform_fn = debug_transform
        
        result = await self.replay_manager.replay(config)
        return result
    
    def continue_execution(self) -> None:
        """Continue from breakpoint."""
        self._paused = False
    
    def step_over(self) -> None:
        """Step over to next message."""
        self._paused = False
        self._step_mode = True
    
    def step_into(self) -> None:
        """Step into message processing."""
        self._paused = False
        self._step_mode = True
    
    def get_current_message(self):
        """Get current message at breakpoint."""
        return self._current_message
    
    def get_variables(self) -> Dict:
        """Get variables at current breakpoint."""
        if self._current_message:
            return {
                "message_id": self._current_message.headers.message_id,
                "correlation_id": self._current_message.headers.correlation_id,
                "stream_type": self._current_message.headers.stream_type.value,
                "payload": self._current_message.payload,
            }
        return {}


class TimeTravelQuery:
    """Time-travel queries for debugging."""
    
    def __init__(self, redis_client, streams: Dict):
        self.redis = redis_client
        self.streams = streams
    
    async def get_state_at(self, stream_name: str, timestamp: datetime) -> Dict:
        """Get stream state at a specific point in time."""
        stream = self.streams.get(stream_name)
        if not stream:
            return {}
        
        # Get messages up to timestamp
        messages = await self._get_messages_up_to(stream, timestamp)
        
        # Reconstruct state
        state = {}
        for msg in messages:
            # Apply message to state
            # This would depend on message type
            pass
        
        return state
    
    async def get_message_at(self, stream_name: str, timestamp: datetime) -> Optional:
        """Get message closest to timestamp."""
        stream = self.streams.get(stream_name)
        if not stream:
            return None
        
        messages = await stream.get_range(count=1)
        if not messages:
            return None
        
        # Find closest
        closest = min(messages, key=lambda m: abs(
            (m.headers.timestamp - timestamp).total_seconds()
        ))
        
        return closest
    
    async def get_changes_between(self, stream_name: str, 
                                 start: datetime, end: datetime) -> List:
        """Get all changes between two timestamps."""
        stream = self.streams.get(stream_name)
        if not stream:
            return []
        
        return await self._get_messages_in_range(stream, start, end)
    
    async def _get_messages_up_to(self, stream, timestamp: datetime) -> List:
        """Get all messages up to timestamp."""
        messages = await stream.get_range(count=10000)
        return [m for m in messages if m.headers.timestamp <= timestamp]
    
    async def _get_messages_in_range(self, stream, start: datetime, end: datetime) -> List:
        """Get messages in time range."""
        messages = await stream.get_range(count=10000)
        return [m for m in messages if start <= m.headers.timestamp <= end]


# Convenience functions
async def create_replay_manager(redis_client, streams: Dict) -> ReplayManager:
    """Create replay manager."""
    return ReplayManager(redis_client, streams)


async def create_replay_debugger(replay_manager: ReplayManager) -> ReplayDebugger:
    """Create replay debugger."""
    return ReplayDebugger(replay_manager)


async def create_time_travel_query(redis_client, streams: Dict) -> TimeTravelQuery:
    """Create time travel query."""
    return TimeTravelQuery(redis_client, streams)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .stream import Stream