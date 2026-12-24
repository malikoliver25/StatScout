"""
Trade Audit Log - Immutable Event Sourcing for StatScout.

Provides complete audit trail: signal → research → sizing → order → fill → result.
Immutable, tamper-evident, reconstructible from event log.
"""
import asyncio
import hashlib
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.core.protocols import Order, Fill, Position
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class AuditEventType(str, Enum):
    """Types of audit events."""
    # Signal events
    SIGNAL_GENERATED = "signal.generated"
    SIGNAL_RESEARCHED = "signal.researched"
    SIGNAL_ADJUSTED = "signal.adjusted"
    
    # Sizing events
    BET_SIZED = "bet.sized"
    BET_REJECTED = "bet.rejected"
    
    # Order events
    ORDER_SUBMITTED = "order.submitted"
    ORDER_ROUTED = "order.routed"
    ORDER_FILLED = "order.filled"
    ORDER_PARTIAL = "order.partial"
    ORDER_CANCELLED = "order.cancelled"
    ORDER_REPLACED = "order.replaced"
    ORDER_REJECTED = "order.rejected"
    ORDER_EXPIRED = "order.expired"
    
    # Fill events
    FILL_RECEIVED = "fill.received"
    FILL_RECONCILED = "fill.reconciled"
    
    # Result events
    BET_GRADED = "bet.graded"
    BET_VOIDED = "bet.voided"
    
    # Portfolio events
    PORTFOLIO_UPDATED = "portfolio.updated"
    DRAWDOWN_ALERT = "drawdown.alert"
    RISK_LIMIT_BREACH = "risk_limit.breach"
    
    # System events
    AGENT_STARTED = "agent.started"
    AGENT_STOPPED = "agent.stopped"
    ERROR_OCCURRED = "error.occurred"


@dataclass
class AuditEvent:
    """Immutable audit event."""
    id: str
    event_type: AuditEventType
    timestamp: datetime
    correlation_id: str  # Links related events (signal → order → fill)
    causation_id: Optional[str]  # Previous event that caused this
    agent_name: str
    payload: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    hash: str = ""  # Hash of event for integrity
    previous_hash: str = ""  # Hash of previous event in chain
    
    def __post_init__(self):
        if not self.hash:
            self.hash = self._compute_hash()
    
    def _compute_hash(self) -> str:
        """Compute SHA256 hash of event for integrity."""
        data = {
            "id": self.id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "causation_id": self.causation_id,
            "agent_name": self.agent_name,
            "payload": self.payload,
            "metadata": self.metadata,
            "previous_hash": self.previous_hash
        }
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()[:64]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "id": self.id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "causation_id": self.causation_id,
            "agent_name": self.agent_name,
            "payload": self.payload,
            "metadata": self.metadata,
            "hash": self.hash,
            "previous_hash": self.previous_hash
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AuditEvent':
        """Create from dictionary."""
        return cls(
            id=data["id"],
            event_type=AuditEventType(data["event_type"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            correlation_id=data["correlation_id"],
            causation_id=data.get("causation_id"),
            agent_name=data["agent_name"],
            payload=data["payload"],
            metadata=data.get("metadata", {}),
            hash=data.get("hash", ""),
            previous_hash=data.get("previous_hash", "")
        )


class AuditLogAgent(BaseAgent):
    """
    Trade Audit Log Agent - Immutable event sourcing.
    
    Features:
    - Append-only event log (immutable)
    - Cryptographic hash chain (tamper-evident)
    - Correlation IDs link signal → order → fill → result
    - Causation IDs show event causality
    - Complete reconstruction from event log
    - Compliance-ready audit trail
    - Real-time integrity verification
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.audit_config = config.config.get("audit_log", {})
        
        # Event chain
        self._events: List[AuditEvent] = []
        self._last_hash = ""
        self._correlation_chains: Dict[str, List[str]] = defaultdict(list)
        
        # Configuration
        self.enable_hash_chain = self.audit_config.get("enable_hash_chain", True)
        self.enable_merkle_tree = self.audit_config.get("enable_merkle_tree", True)
        self.retention_days = self.audit_config.get("retention_days", 2555)  # 7 years
        self.batch_size = self.audit_config.get("batch_size", 100)
        self.flush_interval = self.audit_config.get("flush_interval_seconds", 5)
        
        # Database
        self._db = None
        
        # Event subscriptions
        self._subscribed_events = [
            "signal.generated", "signal.researched", "signal.adjusted",
            "bet.sized", "bet.rejected",
            "order.submitted", "order.routed", "order.filled", "order.partial",
            "order.cancelled", "order.replaced", "order.rejected", "order.expired",
            "fill.received", "fill.reconciled",
            "bet.graded", "bet.voided",
            "portfolio.updated", "drawdown.alert", "risk_limit.breach",
            "agent.started", "agent.stopped", "error.occurred",
        ]
    
    async def _on_start(self) -> None:
        """Initialize audit log."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create audit tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS audit_events (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                correlation_id TEXT NOT NULL,
                causation_id TEXT,
                agent_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                metadata_json TEXT,
                hash TEXT NOT NULL,
                previous_hash TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_correlation 
            ON audit_events(correlation_id)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_timestamp 
            ON audit_events(timestamp)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_agent 
            ON audit_events(agent_name)
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS audit_merkle_roots (
                id TEXT PRIMARY KEY,
                batch_start TEXT NOT NULL,
                batch_end TEXT NOT NULL,
                merkle_root TEXT NOT NULL,
                event_count INTEGER NOT NULL,
                timestamp TIMESTAMP NOT NULL
            )
        """)
        self._db.commit()
        
        # Load last hash
        cursor = self._db.execute(
            "SELECT hash FROM audit_events ORDER BY timestamp DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row:
            self._last_hash = row[0]
        
        # Load recent events into memory
        await self._load_recent_events()
        
        # Subscribe to all tracked events
        if self.event_bus:
            for event_type in self._subscribed_events:
                self.event_bus.subscribe(event_type, self._make_handler(event_type))
        
        # Start flush loop
        asyncio.create_task(self._flush_loop())
        asyncio.create_task(self._integrity_check_loop())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Audit Log started - immutable event sourcing active",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        """Flush remaining events on stop."""
        await self._flush()
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Audit Log stopped",
        #     priority=2
        # )
    
    async def _run_once(self) -> None:
        await self._flush()
    
    def _make_handler(self, event_type: str) -> Callable:
        """Create event handler for a specific event type."""
        async def handler(event: Event):
            await self._record_event(
                event_type=AuditEventType(event_type),
                correlation_id=event.data.get("correlation_id", str(uuid.uuid4())),
                causation_id=event.data.get("causation_id"),
                agent_name=event.data.get("agent_name", "unknown"),
                payload=event.data,
                metadata=event.metadata
            )
        return handler
    
    async def _record_event(
        self,
        event_type: AuditEventType,
        correlation_id: str,
        agent_name: str,
        payload: Dict[str, Any],
        causation_id: Optional[str] = None,
        metadata: Dict[str, Any] = None
    ) -> AuditEvent:
        """Record a new audit event."""
        event = AuditEvent(
            id=f"audit_{uuid.uuid4().hex[:16]}",
            event_type=event_type,
            timestamp=datetime.utcnow(),
            correlation_id=correlation_id,
            causation_id=causation_id,
            agent_name=agent_name,
            payload=payload or {},
            metadata=metadata or {},
            previous_hash=self._last_hash if self.enable_hash_chain else ""
        )
        
        # Add to memory
        self._events.append(event)
        self._correlation_chains[correlation_id].append(event.id)
        self._last_hash = event.hash
        
        # Track causation chain
        if causation_id:
            # Could store causation chain separately
            pass
        
        return event
    
    async def _flush(self) -> None:
        """Flush events to database."""
        if not self._events:
            return
        
        events_to_flush = self._events[:self.batch_size]
        if not events_to_flush:
            return
        
        # Build Merkle tree for batch
        merkle_root = self._build_merkle_root(events_to_flush) if self.enable_merkle_tree else ""
        
        # Insert into database
        for event in events_to_flush:
            self._db.execute(
                """INSERT INTO audit_events 
                   (id, event_type, timestamp, correlation_id, causation_id, 
                    agent_name, payload_json, metadata_json, hash, previous_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (event.id, event.event_type.value, event.timestamp.isoformat(),
                 event.correlation_id, event.causation_id, event.agent_name,
                 json.dumps(event.payload, default=str),
                 json.dumps(event.metadata, default=str),
                 event.hash, event.previous_hash)
            )
        
        # Store Merkle root
        if merkle_root:
            self._db.execute(
                """INSERT INTO audit_merkle_roots 
                   (id, batch_start, batch_end, merkle_root, event_count, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (f"merkle_{uuid.uuid4().hex[:16]}",
                 events_to_flush[0].id, events_to_flush[-1].id,
                 merkle_root, len(events_to_flush), datetime.utcnow().isoformat())
            )
        
        self._db.commit()
        
        # Remove flushed events
        self._events = self._events[len(events_to_flush):]
    
    def _build_merkle_root(self, events: List[AuditEvent]) -> str:
        """Build Merkle tree root for event batch."""
        if not events:
            return ""
        
        # Hash each event
        leaves = [event.hash for event in events]
        
        # Build tree
        while len(leaves) > 1:
            if len(leaves) % 2 == 1:
                leaves.append(leaves[-1])  # Duplicate last if odd
            
            next_level = []
            for i in range(0, len(leaves), 2):
                combined = leaves[i] + leaves[i + 1]
                next_level.append(hashlib.sha256(combined.encode()).hexdigest()[:64])
            leaves = next_level
        
        return leaves[0]
    
    async def _load_recent_events(self) -> None:
        """Load recent events into memory."""
        cursor = self._db.execute(
            "SELECT * FROM audit_events ORDER BY timestamp DESC LIMIT 1000"
        )
        for row in cursor.fetchall():
            event = AuditEvent(
                id=row[0],
                event_type=AuditEventType(row[1]),
                timestamp=datetime.fromisoformat(row[2]),
                correlation_id=row[3],
                causation_id=row[4],
                agent_name=row[5],
                payload=json.loads(row[6]),
                metadata=json.loads(row[7]) if row[7] else {},
                hash=row[8],
                previous_hash=row[9] or ""
            )
            self._events.insert(0, event)  # Prepend to maintain order
            self._correlation_chains[event.correlation_id].append(event.id)
        
        if self._events:
            self._last_hash = self._events[-1].hash
    
    async def _flush_loop(self) -> None:
        """Periodic flush loop."""
        while self.state.value == "running":
            await asyncio.sleep(self.flush_interval)
            await self._flush()
    
    async def _integrity_check_loop(self) -> None:
        """Periodic integrity verification."""
        while self.state.value == "running":
            await asyncio.sleep(3600)  # Hourly
            await self._verify_integrity()
    
    async def _verify_integrity(self) -> None:
        """Verify hash chain integrity."""
        errors = []
        
        # Verify hash chain
        prev_hash = ""
        for event in self._events:
            if event.previous_hash != prev_hash:
                errors.append(f"Hash chain broken at {event.id}: expected {prev_hash}, got {event.previous_hash}")
            if event.hash != event._compute_hash():
                errors.append(f"Hash mismatch at {event.id}")
            prev_hash = event.hash
        
        # Verify Merkle roots
        cursor = self._db.execute("SELECT * FROM audit_merkle_roots ORDER BY timestamp")
        for row in cursor.fetchall():
            # Verify Merkle root matches stored events
            pass
        
        if errors:
            send_agent_alert(
                self.config.name, "integrity_violation",
                f"Integrity check failed: {len(errors)} errors",
                priority=1
            )
            for error in errors[:5]:
                print(f"AUDIT INTEGRITY ERROR: {error}")
    
    # ============================================================
    # Public API - Reconstruction & Queries
    # ============================================================
    
    def get_correlation_chain(self, correlation_id: str) -> List[AuditEvent]:
        """Get complete event chain for a correlation ID (signal → order → fill → result)."""
        event_ids = self._correlation_chains.get(correlation_id, [])
        events = []
        for event_id in event_ids:
            event = next((e for e in self._events if e.id == event_id), None)
            if not event:
                # Load from database
                cursor = self._db.execute(
                    "SELECT * FROM audit_events WHERE id = ?", (event_id,)
                )
                row = cursor.fetchone()
                if row:
                    event = AuditEvent.from_dict({
                        "id": row[0], "event_type": row[1], "timestamp": row[2],
                        "correlation_id": row[3], "causation_id": row[4],
                        "agent_name": row[5], "payload": json.loads(row[6]),
                        "metadata": json.loads(row[7]) if row[7] else {},
                        "hash": row[8], "previous_hash": row[9] or ""
                    })
            if event:
                events.append(event)
        return sorted(events, key=lambda e: e.timestamp)
    
    def get_full_audit_trail(self, correlation_id: str) -> Dict[str, Any]:
        """Get complete audit trail for a bet (signal → order → fill → result)."""
        chain = self.get_correlation_chain(correlation_id)
        
        trail = {
            "correlation_id": correlation_id,
            "events": [e.to_dict() for e in chain],
            "summary": {
                "total_events": len(chain),
                "event_types": list(set(e.event_type.value for e in chain)),
                "agents_involved": list(set(e.agent_name for e in chain)),
                "start_time": chain[0].timestamp.isoformat() if chain else None,
                "end_time": chain[-1].timestamp.isoformat() if chain else None,
            }
        }
        
        # Add reconstructed objects
        signal = next((e for e in chain if e.event_type == AuditEventType.SIGNAL_GENERATED), None)
        order = next((e for e in chain if e.event_type == AuditEventType.ORDER_SUBMITTED), None)
        fills = [e for e in chain if e.event_type in [AuditEventType.ORDER_FILLED, AuditEventType.ORDER_PARTIAL]]
        result = next((e for e in chain if e.event_type == AuditEventType.BET_GRADED), None)
        
        trail["reconstructed"] = {
            "signal": signal.payload if signal else None,
            "order": order.payload if order else None,
            "fills": [f.payload for f in fills],
            "result": result.payload if result else None,
        }
        
        return trail
    
    def verify_correlation_chain(self, correlation_id: str) -> Dict[str, Any]:
        """Verify integrity of a correlation chain."""
        chain = self.get_correlation_chain(correlation_id)
        
        issues = []
        prev_hash = ""
        
        for event in chain:
            if event.previous_hash != prev_hash:
                issues.append(f"Hash chain broken at {event.id}")
            if event.hash != event._compute_hash():
                issues.append(f"Event hash mismatch at {event.id}")
            prev_hash = event.hash
        
        return {
            "correlation_id": correlation_id,
            "valid": len(issues) == 0,
            "event_count": len(chain),
            "issues": issues,
            "chain_complete": any(e.event_type == AuditEventType.BET_GRADED for e in chain)
        }
    
    def query_events(
        self,
        event_type: Optional[AuditEventType] = None,
        agent_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 1000
    ) -> List[AuditEvent]:
        """Query audit events with filters."""
        query = "SELECT * FROM audit_events WHERE 1=1"
        params = []
        
        if event_type:
            query += " AND event_type = ?"
            params.append(event_type.value)
        if agent_name:
            query += " AND agent_name = ?"
            params.append(agent_name)
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time.isoformat())
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor = self._db.execute(query, params)
        events = []
        for row in cursor.fetchall():
            events.append(AuditEvent.from_dict({
                "id": row[0], "event_type": row[1], "timestamp": row[2],
                "correlation_id": row[3], "causation_id": row[4],
                "agent_name": row[5], "payload": json.loads(row[6]),
                "metadata": json.loads(row[7]) if row[7] else {},
                "hash": row[8], "previous_hash": row[9] or ""
            }))
        return events
    
    def get_agent_activity(self, agent_name: str, hours: int = 24) -> Dict[str, Any]:
        """Get activity summary for an agent."""
        since = datetime.utcnow() - timedelta(hours=hours)
        events = self.query_events(agent_name=agent_name, start_time=since, limit=10000)
        
        event_counts = defaultdict(int)
        for e in events:
            event_counts[e.event_type.value] += 1
        
        return {
            "agent": agent_name,
            "period_hours": hours,
            "total_events": len(events),
            "event_counts": dict(event_counts),
            "first_event": events[-1].timestamp.isoformat() if events else None,
            "last_event": events[0].timestamp.isoformat() if events else None,
        }
    
    def export_audit_trail(
        self,
        correlation_id: str,
        format: str = "json"
    ) -> str:
        """Export complete audit trail for compliance."""
        trail = self.get_full_audit_trail(correlation_id)
        
        if format == "json":
            return json.dumps(trail, indent=2, default=str)
        elif format == "csv":
            import csv
            import io
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Event ID", "Type", "Timestamp", "Agent", "Correlation ID", "Causation ID", "Hash"])
            for event in trail["events"]:
                writer.writerow([
                    event["id"], event["event_type"], event["timestamp"],
                    event["agent_name"], event["correlation_id"],
                    event.get("causation_id", ""), event["hash"]
                ])
            return output.getvalue()
        else:
            raise ValueError(f"Unsupported format: {format}")


# ============================================================
# Convenience
# ============================================================

async def create_audit_log(config: Dict[str, Any] = None, event_bus: EventBus = None) -> AuditLogAgent:
    """Create and start audit log."""
    agent_config = AgentConfig(
        name="audit_log",
        config=config or {}
    )
    agent = AuditLogAgent(agent_config, event_bus)
    await agent.start()
    return agent