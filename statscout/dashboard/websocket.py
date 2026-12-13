"""
WebSocket Manager - Real-time WebSocket connection management.
"""
import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
from enum import Enum
import asyncio

from aiohttp import web


class ConnectionState(str, Enum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DISCONNECTING = "disconnecting"
    DISCONNECTED = "disconnected"


@dataclass
class WSConnection:
    """WebSocket connection info."""
    connection_id: str
    websocket: web.WebSocketResponse
    state: ConnectionState = ConnectionState.CONNECTING
    subscribed_channels: Set[str] = field(default_factory=set)
    connected_at: datetime = field(default_factory=datetime.utcnow)
    last_ping: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict = field(default_factory=dict)
    
    async def send(self, data: Dict) -> bool:
        """Send message to connection."""
        try:
            await self.websocket.send_json(data)
            return True
        except Exception:
            return False
    
    async def send_text(self, text: str) -> bool:
        """Send text message."""
        try:
            await self.websocket.send_str(text)
            return True
        except Exception:
            return False


class WebSocketManager:
    """
    WebSocket connection manager.
    
    Features:
    - Connection lifecycle management
    - Channel-based pub/sub
    - Connection health monitoring
    - Message broadcasting
    - Connection metadata
    """
    
    def __init__(self, max_connections: int = 1000, heartbeat_interval: int = 30):
        self._connections: Dict[str, Dict] = {}  # connection_id -> {ws, channels, metadata}
        self._channels: Dict[str, Set[str]] = {}  # channel -> set of connection_ids
        self.max_connections = 1000
        self.heartbeat_interval = 30
        self._running = False
        self._heartbeat_task = None
    
    async def start(self) -> None:
        """Start WebSocket manager."""
        self._running = True
        # Start heartbeat task
        asyncio.create_task(self._heartbeat_loop())
    
    async def stop(self) -> None:
        """Stop WebSocket manager."""
        # Close all connections
        for conn_id, conn_data in list(self._connections.items()):
            try:
                await conn_data["ws"].close()
            except Exception:
                pass
        self._connections.clear()
        self._channels.clear()
    
    async def add_connection(self, connection_id: str, ws: 'web.WebSocketResponse') -> bool:
        """Register a new WebSocket connection."""
        if len(self._connections) >= 1000:  # max_connections
            return False
        
        self._connections[connection_id] = {
            "ws": ws,
            "channels": set(),
            "metadata": {},
            "connected_at": datetime.utcnow(),
            "last_ping": datetime.utcnow(),
        }
        return True
    
    async def remove_connection(self, connection_id: str) -> bool:
        """Remove a WebSocket connection."""
        if connection_id not in self._connections:
            return False
        
        # Remove from all channels
        conn_data = self._connections.get(connection_id)
        if conn_data:
            for channel in conn_data.get("channels", set()):
                self._remove_from_channel(connection_id, channel)
        
        del self._connections[connection_id]
        return True
    
    async def subscribe(self, connection_id: str, channels: List[str]) -> bool:
        """Subscribe connection to channels."""
        if connection_id not in self._connections:
            return False
        
        conn_data = self._connections[connection_id]
        for channel in channels:
            if channel not in conn_data["channels"]:
                conn_data["channels"].add(channel)
                if channel not in self._channels:
                    self._channels[channel] = set()
                self._channels[channel].add(connection_id)
        return True
    
    async def unsubscribe(self, connection_id: str, channels: List[str]) -> bool:
        """Unsubscribe from channels."""
        if connection_id not in self._connections:
            return False
        
        conn_data = self._connections[connection_id]
        for channel in channels:
            if channel in conn_data["channels"]:
                conn_data["channels"].discard(channel)
                self._remove_from_channel(connection_id, channel)
        return True
    
    def _remove_from_channel(self, connection_id: str, channel: str) -> None:
        """Remove connection from channel."""
        if channel in self._channels:
            self._channels[channel].discard(connection_id)
            if not self._channels[channel]:
                del self._channels[channel]
    
    async def broadcast(self, channel: str, message: Dict) -> int:
        """Broadcast message to all connections in a channel."""
        if channel not in self._channels:
            return 0
        
        sent = 0
        for conn_id in self._channels.get(channel, set()):
            conn_data = self._connections.get(channel)
            if conn_data:
                ws = conn_data.get("ws")
                if ws and not ws.closed:
                    try:
                        await ws.send_json(data)
                        sent += 1
                    except Exception:
                        pass
        return sent
    
    async def send_to_connection(self, connection_id: str, data: Dict) -> bool:
        """Send message to specific connection."""
        conn_data = self._connections.get(connection_id)
        if not conn_data:
            return False
        
        try:
            ws = conn_data.get("ws")
            if ws and not ws.closed:
                await ws.send_json(data)
                return True
        except Exception:
            pass
        return False
    
    async def send_text(self, connection_id: str, text: str) -> bool:
        """Send text to connection."""
        conn_data = self._connections.get(connection_id)
        if not conn_data:
            return False
        
        try:
            ws = conn_data.get("ws")
            if ws and not ws.closed:
                await ws.send_str(text)
                return True
        except Exception:
            pass
        return False
    
    async def broadcast_all(self, data: Dict) -> int:
        """Broadcast to all connected clients."""
        sent = 0
        for conn_id, conn_data in self._connections.items():
            ws = conn_data.get("ws")
            if ws and not ws.closed:
                try:
                    await ws.send_json(data)
                    sent += 1
                except Exception:
                    pass
        return sent
    
    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to detect dead connections."""
        while True:
            await asyncio.sleep(30)
            now = datetime.utcnow()
            dead_connections = []
            
            for conn_id, conn_data in self._connections.items():
                ws = conn_data.get("ws")
                if ws and ws.closed:
                    dead_connections.append(conn_id)
                elif (datetime.utcnow() - conn_data.get("last_ping", datetime.utcnow())).total_seconds() > 60:
                    dead_connections.append(conn_id)
            
            for conn_id in dead_connections:
                await self.remove_connection(conn_id)
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_connection_count(self) -> int:
        """Get total connection count."""
        return len(self._connections)
    
    def get_channel_count(self, channel: str) -> int:
        """Get subscriber count for a channel."""
        return len(self._channels.get(channel, set()))
    
    def get_channels(self) -> List[str]:
        """Get list of active channels."""
        return list(self._channels.keys())
    
    def get_connection_info(self, connection_id: str) -> Optional[Dict]:
        """Get connection info."""
        conn = self._connections.get(connection_id)
        if not conn:
            return None
        return {
            "connection_id": conn.get("connection_id"),
            "channels": list(conn.get("channels", [])),
            "metadata": conn.get("metadata", {}),
            "connected_at": conn.get("connected_at"),
            "last_ping": conn.get("last_ping"),
        }
    
    def get_channel_subscribers(self, channel: str) -> List[str]:
        """Get list of connection IDs subscribed to channel."""
        return list(self._channels.get(channel, set()))
    
    def is_connected(self, connection_id: str) -> bool:
        """Check if connection is active."""
        conn = self._connections.get(connection_id)
        if not conn:
            return False
        ws = conn.get("ws")
        return ws is not None and not ws.closed
    
    async def close_connection(self, connection_id: str, code: int = 1000, reason: str = "") -> bool:
        """Close a specific connection."""
        conn_data = self._connections.get(connection_id)
        if not conn_data:
            return False
        
        ws = conn_data.get("ws")
        if ws and not ws.closed:
            await ws.close()
        
        await self.remove_connection(connection_id)
        return True
    
    def get_stats(self) -> Dict:
        """Get manager statistics."""
        return {
            "total_connections": len(self._connections),
            "total_channels": len(self._channels),
            "channels": {ch: len(subs) for ch, subs in self._channels.items()},
        }


# Convenience
async def create_ws_manager(max_connections: int = 1000, heartbeat_interval: int = 30) -> 'WebSocketManager':
    """Create and start WebSocket manager."""
    manager = WebSocketManager(max_connections=max_connections, heartbeat_interval=30)
    await manager.start()
    return manager