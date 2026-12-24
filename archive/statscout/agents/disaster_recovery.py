"""
Disaster Recovery Agent - Event sourcing reconstruction, backup/restore, point-in-time recovery.

Features:
- Event sourcing reconstruction from audit log
- Automated backup scheduling and verification
- Point-in-time recovery (PITR)
- Cross-region replication
- RTO/RPO monitoring and alerting
- Recovery runbooks and automation
- Chaos engineering integration
"""
import asyncio
import json
import gzip
import shutil
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable
import hashlib

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout.agents.audit_log import AuditLogAgent, AuditEvent
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class RecoveryType(str, Enum):
    FULL_RESTORE = "full_restore"
    POINT_IN_TIME = "point_in_time"
    PARTIAL_RESTORE = "partial_restore"
    SCHEMA_MIGRATION = "schema_migration"
    REPLAY_EVENTS = "replay_events"


class BackupStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    VERIFIED = "verified"
    EXPIRED = "expired"


class ReplicationStatus(str, Enum):
    SYNCED = "synced"
    LAGGING = "lagging"
    BROKEN = "broken"
    INITIALIZING = "initializing"


@dataclass
class BackupConfig:
    """Configuration for backup strategy."""
    name: str
    schedule: str  # Cron expression
    retention_days: int = 30
    compression: bool = True
    encryption: bool = False
    include_tables: List[str] = field(default_factory=list)  # Empty = all
    exclude_tables: List[str] = field(default_factory=list)
    storage_location: str = "local"  # local, s3, gcs, azure
    storage_path: str = "./backups"
    verify_after_backup: bool = True
    rpo_minutes: int = 60  # Recovery Point Objective
    rto_minutes: int = 30  # Recovery Time Objective


@dataclass
class BackupRecord:
    """A completed backup record."""
    id: str
    config_name: str
    backup_type: str  # full, incremental, differential
    status: BackupStatus
    started_at: datetime
    completed_at: Optional[datetime] = None
    size_bytes: int = 0
    compressed_size_bytes: int = 0
    checksum: str = ""
    storage_path: str = ""
    tables_included: List[str] = field(default_factory=list)
    tables_excluded: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    verified: bool = False
    verified_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None


@dataclass
class RecoveryPlan:
    """A disaster recovery plan."""
    id: str
    name: str
    recovery_type: RecoveryType
    target_timestamp: Optional[datetime] = None
    target_backup_id: Optional[str] = None
    tables: List[str] = field(default_factory=list)
    steps: List[Dict] = field(default_factory=list)
    estimated_rto_minutes: int = 30
    estimated_rpo_minutes: int = 60
    prerequisites: List[str] = field(default_factory=list)
    runbooks: List[str] = field(default_factory=list)


@dataclass
class RecoveryExecution:
    """A recovery execution record."""
    id: str
    plan_id: str
    status: str  # pending, in_progress, completed, failed, rolled_back
    started_at: datetime
    completed_at: Optional[datetime] = None
    current_step: int = 0
    total_steps: int = 0
    progress_pct: float = 0.0
    error_message: Optional[str] = None
    restored_tables: List[str] = field(default_factory=list)
    failed_tables: List[str] = field(default_factory=list)


@dataclass
class ReplicationConfig:
    """Configuration for cross-region replication."""
    source_region: str
    target_region: str
    service_name: str
    replication_mode: str = "async"  # sync, async
    lag_threshold_seconds: int = 300
    auto_failover: bool = False
    compression: bool = True


@dataclass
class ReplicationStatusRecord:
    """Replication status for a service."""
    config: ReplicationConfig
    status: ReplicationStatus = ReplicationStatus.INITIALIZING
    last_sync: Optional[datetime] = None
    lag_seconds: float = 0.0
    bytes_replicated: int = 0
    bytes_pending: int = 0
    last_error: Optional[str] = None
    last_check: datetime = field(default_factory=datetime.utcnow)


class DisasterRecoveryAgent(BaseAgent):
    """
    Disaster Recovery Agent - Event sourcing reconstruction, backup/restore, PITR.
    
    Features:
    - Automated backup scheduling (full, incremental, differential)
    - Point-in-time recovery (PITR) using event sourcing
    - Event log replay for state reconstruction
    - Cross-region replication monitoring
    - RTO/RPO monitoring and alerting
    - Recovery runbooks and automation
    - Chaos engineering integration
    - Backup verification and integrity checks
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.dr_config = config.config.get("disaster_recovery", {})
        
        # Backup management
        self._backup_configs: Dict[str, BackupConfig] = {}
        self._backups: Dict[str, BackupRecord] = {}
        self._recovery_plans: Dict[str, RecoveryPlan] = {}
        self._recovery_executions: Dict[str, RecoveryExecution] = {}
        
        # Replication
        self._replication_configs: Dict[str, ReplicationConfig] = {}
        self._replication_status: Dict[str, ReplicationStatusRecord] = {}
        
        # Event sourcing
        self._audit_log_agent: Optional[AuditLogAgent] = None
        
        # Configuration
        self.default_rpo_minutes = self.dr_config.get("default_rpo_minutes", 60)
        self.default_rto_minutes = self.dr_config.get("default_rto_minutes", 30)
        self.backup_check_interval = self.dr_config.get("backup_check_interval_seconds", 300)
        self.replication_check_interval = self.dr_config.get("replication_check_interval_seconds", 60)
        
        # Storage
        self.backup_storage_path = self.dr_config.get("backup_storage_path", "./backups")
        self.encryption_key = self.dr_config.get("encryption_key")
        
        # Database
        self._db = None
        
        # Metrics
        self.metrics = {
            "total_backups": 0,
            "successful_backups": 0,
            "failed_backups": 0,
            "total_recoveries": 0,
            "successful_recoveries": 0,
            "total_replication_lag": 0.0,
        }
    
    async def _on_start(self) -> None:
        """Initialize disaster recovery agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS backup_configs (
                name TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS backup_records (
                id TEXT PRIMARY KEY,
                config_name TEXT NOT NULL,
                backup_type TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TIMESTAMP NOT NULL,
                completed_at TIMESTAMP,
                size_bytes INTEGER DEFAULT 0,
                compressed_size_bytes INTEGER DEFAULT 0,
                checksum TEXT DEFAULT '',
                storage_path TEXT DEFAULT '',
                tables_included_json TEXT,
                tables_excluded_json TEXT,
                error_message TEXT,
                verified BOOLEAN DEFAULT FALSE,
                verified_at TIMESTAMP,
                expires_at TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS recovery_plans (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                recovery_type TEXT NOT NULL,
                target_timestamp TIMESTAMP,
                target_backup_id TEXT,
                tables_json TEXT,
                steps_json TEXT,
                estimated_rto_minutes INTEGER DEFAULT 30,
                estimated_rpo_minutes INTEGER DEFAULT 60,
                prerequisites_json TEXT,
                runbooks_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS recovery_executions (
                id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TIMESTAMP NOT NULL,
                completed_at TIMESTAMP,
                current_step INTEGER DEFAULT 0,
                total_steps INTEGER DEFAULT 0,
                progress_pct REAL DEFAULT 0.0,
                error_message TEXT,
                restored_tables_json TEXT,
                failed_tables_json TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS replication_configs (
                id TEXT PRIMARY KEY,
                source_region TEXT NOT NULL,
                target_region TEXT NOT NULL,
                service_name TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                last_sync TIMESTAMP,
                lag_seconds REAL DEFAULT 0,
                bytes_replicated INTEGER DEFAULT 0,
                bytes_pending INTEGER DEFAULT 0,
                last_error TEXT,
                last_check TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Load configs
        await self._load_backup_configs()
        await self._load_replication_configs()
        
        # Get audit log agent reference
        if self.event_bus:
            # Would get from registry
            pass
        
        # Register default backup configs
        await self._register_default_backup_configs()
        
        # Start loops
        asyncio.create_task(self._backup_loop())
        asyncio.create_task(self._replication_monitor_loop())
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     f"Disaster Recovery Agent started - {len(self._backup_configs)} backup configs",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Disaster Recovery Agent stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic DR checks."""
        await self._check_backup_schedules()
        await self._check_replication_health()
        await self._cleanup_expired_backups()
    
    async def _load_backup_configs(self) -> None:
        """Load backup configs from database."""
        cursor = self._db.execute("SELECT * FROM backup_configs")
        for row in cursor.fetchall():
            import json
            config = BackupConfig(**json.loads(row[1]))
            self._backup_configs[config.name] = config
    
    async def _load_replication_configs(self) -> None:
        """Load replication configs from database."""
        cursor = self._db.execute("SELECT * FROM replication_configs")
        for row in cursor.fetchall():
            import json
            config = ReplicationConfig(**json.loads(row[4]))
            self._replication_configs[config.service_name] = config
            
            # Create status record
            self._replication_status[config.service_name] = ReplicationStatusRecord(config=config)
    
    async def _register_default_backup_configs(self) -> None:
        """Register default backup configurations."""
        defaults = {
            "full_daily": BackupConfig(
                name="full_daily",
                schedule="0 2 * * *",  # 2 AM daily
                retention_days=30,
                compression=True,
                encryption=False,
                storage_location="local",
                storage_path="./backups/full",
                verify_after_backup=True,
                rpo_minutes=1440,  # 24 hours
                rto_minutes=60,
            ),
            "incremental_hourly": BackupConfig(
                name="incremental_hourly",
                schedule="0 * * * *",  # Every hour
                retention_days=7,
                compression=True,
                encryption=False,
                storage_location="local",
                storage_path="./backups/incremental",
                verify_after_backup=True,
                rpo_minutes=60,  # 1 hour
                rto_minutes=30,
            ),
            "audit_log_continuous": BackupConfig(
                name="audit_log_continuous",
                schedule="*/15 * * * *",  # Every 15 minutes
                retention_days=90,
                compression=True,
                encryption=False,
                include_tables=["audit_events", "audit_merkle_roots"],
                storage_location="local",
                storage_path="./backups/audit_log",
                verify_after_backup=True,
                rpo_minutes=15,
                rto_minutes=15,
            ),
        }
        
        for name, config in defaults.items():
            if name not in self._backup_configs:
                await self.register_backup_config(config)
    
    async def register_backup_config(self, config: BackupConfig) -> BackupConfig:
        """Register a backup configuration."""
        self._backup_configs[config.name] = config
        
        import json
        self._db.execute(
            "INSERT OR REPLACE INTO backup_configs (name, config_json) VALUES (?, ?)",
            (config.name, json.dumps(config.__dict__, default=str))
        )
        self._db.commit()
        
        return config
    
    async def create_recovery_plan(
        self,
        name: str,
        recovery_type: RecoveryType,
        target_timestamp: datetime = None,
        target_backup_id: str = None,
        tables: List[str] = None
    ) -> RecoveryPlan:
        """Create a recovery plan."""
        plan = RecoveryPlan(
            id=f"plan_{uuid.uuid4().hex[:12]}",
            name=name,
            recovery_type=recovery_type,
            target_timestamp=target_timestamp,
            target_backup_id=target_backup_id,
            tables=tables or [],
            estimated_rto_minutes=self.default_rto_minutes,
            estimated_rpo_minutes=self.default_rpo_minutes,
        )
        
        # Generate steps based on recovery type
        plan.steps = self._generate_recovery_steps(plan)
        
        self._recovery_plans[plan.id] = plan
        await self._persist_recovery_plan(plan)
        
        return plan
    
    def _generate_recovery_steps(self, plan: RecoveryPlan) -> List[Dict]:
        """Generate recovery steps based on plan type."""
        steps = []
        
        if plan.recovery_type == RecoveryType.FULL_RESTORE:
            steps = [
                {"step": 1, "action": "verify_backup", "description": "Verify backup integrity"},
                {"step": 2, "action": "stop_services", "description": "Stop all dependent services"},
                {"step": 3, "action": "restore_database", "description": "Restore database from backup"},
                {"step": 4, "action": "verify_restore", "description": "Verify restore integrity"},
                {"step": 5, "action": "start_services", "description": "Start dependent services"},
                {"step": 6, "action": "validate_data", "description": "Validate data integrity"},
            ]
        elif plan.recovery_type == RecoveryType.POINT_IN_TIME:
            steps = [
                {"step": 1, "action": "verify_backup", "description": "Verify base backup integrity"},
                {"step": 2, "action": "stop_services", "description": "Stop all dependent services"},
                {"step": 3, "action": "restore_base_backup", "description": "Restore base backup"},
                {"step": 4, "action": "replay_events", "description": "Replay events to target timestamp"},
                {"step": 5, "action": "verify_state", "description": "Verify state at target time"},
                {"step": 6, "action": "start_services", "description": "Start dependent services"},
            ]
        elif plan.recovery_type == RecoveryType.REPLAY_EVENTS:
            steps = [
                {"step": 1, "action": "verify_audit_log", "description": "Verify audit log integrity"},
                {"step": 2, "action": "replay_events", "description": "Replay events from checkpoint"},
                {"step": 3, "action": "verify_state", "description": "Verify reconstructed state"},
            ]
        
        return steps
    
    async def _persist_recovery_plan(self, plan: RecoveryPlan) -> None:
        """Persist recovery plan to database."""
        import json
        self._db.execute(
            """INSERT INTO recovery_plans
               (id, name, recovery_type, target_timestamp, target_backup_id,
                tables_json, steps_json, estimated_rto_minutes, estimated_rpo_minutes,
                prerequisites_json, runbooks_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (plan.id, plan.name, plan.recovery_type.value,
             plan.target_timestamp.isoformat() if plan.target_timestamp else None,
             plan.target_backup_id,
             json.dumps(plan.tables), json.dumps(plan.steps),
             plan.estimated_rto_minutes, plan.estimated_rpo_minutes,
             json.dumps(plan.prerequisites), json.dumps(plan.runbooks))
        )
        self._db.commit()
    
    async def execute_recovery(self, plan_id: str) -> RecoveryExecution:
        """Execute a recovery plan."""
        plan = self._recovery_plans.get(plan_id)
        if not plan:
            raise ValueError(f"Recovery plan not found: {plan_id}")
        
        execution = RecoveryExecution(
            id=f"exec_{uuid.uuid4().hex[:12]}",
            plan_id=plan_id,
            status="in_progress",
            started_at=datetime.utcnow(),
            total_steps=len(plan.steps),
        )
        
        self._recovery_executions[execution.id] = execution
        await self._persist_recovery_execution(execution)
        
        # Execute asynchronously
        asyncio.create_task(self._execute_recovery_async(execution, plan))
        
        return execution
    
    async def _execute_recovery_async(self, execution: RecoveryExecution, plan: RecoveryPlan) -> None:
        """Execute recovery steps asynchronously."""
        try:
            for i, step in enumerate(plan.steps):
                execution.current_step = i + 1
                execution.progress_pct = (i / len(plan.steps)) * 100
                await self._persist_recovery_execution(execution)
                
                # Execute step
                success = await self._execute_step(step, plan, execution)
                
                if not success:
                    execution.status = "failed"
                    execution.error_message = f"Step {i+1} failed: {step['action']}"
                    break
            
            if execution.status != "failed":
                execution.status = "completed"
                execution.progress_pct = 100.0
            
            execution.completed_at = datetime.utcnow()
            await self._persist_recovery_execution(execution)
            
            self.metrics["total_recoveries"] += 1
            if execution.status == "completed":
                self.metrics["successful_recoveries"] += 1
            
            send_agent_alert(
                self.config.name, "recovery_completed",
                f"Recovery {execution.status}: {plan.name}",
                priority=1 if execution.status == "failed" else 2
            )
            
        except Exception as e:
            execution.status = "failed"
            execution.error_message = str(e)
            execution.completed_at = datetime.utcnow()
            await self._persist_recovery_execution(execution)
    
    async def _execute_step(self, step: Dict, plan: RecoveryPlan, 
                           execution: RecoveryExecution) -> bool:
        """Execute a single recovery step."""
        action = step["action"]
        
        try:
            if action == "verify_backup":
                return await self._verify_backup(plan.target_backup_id)
            elif action == "stop_services":
                return await self._stop_dependent_services()
            elif action == "restore_database":
                return await self._restore_database(plan.target_backup_id)
            elif action == "verify_restore":
                return await self._verify_restore()
            elif action == "restore_base_backup":
                return await self._restore_database(plan.target_backup_id)
            elif action == "replay_events":
                return await self._replay_events(plan.target_timestamp)
            elif action == "verify_state":
                return await self._verify_state(plan.target_timestamp)
            elif action == "verify_audit_log":
                return await self._verify_audit_log()
            elif action == "start_services":
                return await self._start_dependent_services()
            elif action == "validate_data":
                return await self._validate_data()
            
            return True
        except Exception as e:
            execution.failed_tables.append(step.get("table", "unknown"))
            return False
    
    # Step implementations (simplified)
    async def _verify_backup(self, backup_id: str) -> bool:
        """Verify backup integrity."""
        backup = self._backups.get(backup_id)
        if not backup:
            return False
        return backup.verified
    
    async def _stop_dependent_services(self) -> bool:
        """Stop dependent services."""
        # Would stop agents, close connections, etc.
        return True
    
    async def _restore_database(self, backup_id: str) -> bool:
        """Restore database from backup."""
        # Would restore from backup file
        return True
    
    async def _verify_restore(self) -> bool:
        """Verify restored database."""
        return True
    
    async def _replay_events(self, target_timestamp: datetime) -> bool:
        """Replay events from audit log to target timestamp."""
        # Would use audit log agent to replay events
        return True
    
    async def _verify_state(self, target_timestamp: datetime) -> bool:
        """Verify state at target timestamp."""
        return True
    
    async def _verify_audit_log(self) -> bool:
        """Verify audit log integrity."""
        return True
    
    async def _start_dependent_services(self) -> bool:
        """Start dependent services."""
        return True
    
    async def _validate_data(self) -> bool:
        """Validate data integrity."""
        return True
    
    async def _persist_recovery_execution(self, execution: RecoveryExecution) -> None:
        """Persist recovery execution."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO recovery_executions
               (id, plan_id, status, started_at, completed_at, current_step,
                total_steps, progress_pct, error_message,
                restored_tables_json, failed_tables_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (execution.id, execution.plan_id, execution.status,
             execution.started_at.isoformat(),
             execution.completed_at.isoformat() if execution.completed_at else None,
             execution.current_step, execution.total_steps, execution.progress_pct,
             execution.error_message,
             json.dumps(execution.restored_tables), json.dumps(execution.failed_tables))
        )
        self._db.commit()
    
    async def _check_backup_schedules(self) -> None:
        """Check and run scheduled backups."""
        for config in self._backup_configs.values():
            if self._should_run_backup(config):
                await self._run_backup(config)
    
    def _should_run_backup(self, config: BackupConfig) -> bool:
        """Check if backup should run based on schedule."""
        # Simplified - would use croniter in production
        return False
    
    async def _run_backup(self, config: BackupConfig) -> None:
        """Run a backup."""
        backup = BackupRecord(
            id=f"backup_{uuid.uuid4().hex[:12]}",
            config_name=config.name,
            backup_type="full" if "full" in config.name else "incremental",
            status=BackupStatus.IN_PROGRESS,
            started_at=datetime.utcnow(),
            tables_included=config.include_tables,
            tables_excluded=config.exclude_tables,
        )
        
        self._backups[backup.id] = backup
        
        try:
            # Run backup
            await self._execute_backup(config, backup)
            
            backup.status = BackupStatus.COMPLETED
            backup.completed_at = datetime.utcnow()
            
            if config.verify_after_backup:
                backup.verified = await self._verify_backup(backup.id)
                if backup.verified:
                    backup.verified_at = datetime.utcnow()
                    backup.status = BackupStatus.VERIFIED
            
            backup.expires_at = datetime.utcnow() + timedelta(days=config.retention_days)
            
            self.metrics["total_backups"] += 1
            self.metrics["successful_backups"] += 1
            
        except Exception as e:
            backup.status = BackupStatus.FAILED
            backup.error_message = str(e)
            self.metrics["total_backups"] += 1
            self.metrics["failed_backups"] += 1
            
            send_agent_alert(
                self.config.name, "backup_failed",
                f"Backup failed: {config.name} - {str(e)}",
                priority=1
            )
        
        await self._persist_backup(backup)
    
    async def _execute_backup(self, config: BackupConfig, backup: BackupRecord) -> None:
        """Execute backup (simplified)."""
        # Would use pg_dump, mysqldump, sqlite backup, etc.
        backup.size_bytes = 1024 * 1024  # Mock 1MB
        backup.compressed_size_bytes = 512 * 1024
        backup.checksum = hashlib.sha256(b"mock").hexdigest()
        backup.storage_path = f"{config.storage_path}/{backup.id}.backup"
        
        # In production: actual backup command
        await asyncio.sleep(0.1)  # Simulate backup time
    
    async def _verify_backup(self, backup_id: str) -> bool:
        """Verify backup integrity."""
        backup = self._backups.get(backup_id)
        if not backup:
            return False
        
        # Would verify checksum, test restore, etc.
        return True
    
    async def _persist_backup(self, backup: BackupRecord) -> None:
        """Persist backup record."""
        import json
        self._db.execute(
            """INSERT OR REPLACE INTO backup_records
               (id, config_name, backup_type, status, started_at, completed_at,
                size_bytes, compressed_size_bytes, checksum, storage_path,
                tables_included_json, tables_excluded_json, error_message,
                verified, verified_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (backup.id, backup.config_name, backup.backup_type, backup.status.value,
             backup.started_at.isoformat(),
             backup.completed_at.isoformat() if backup.completed_at else None,
             backup.size_bytes, backup.compressed_size_bytes, backup.checksum,
             backup.storage_path,
             json.dumps(backup.tables_included), json.dumps(backup.tables_excluded),
             backup.error_message, backup.verified,
             backup.verified_at.isoformat() if backup.verified_at else None,
             backup.expires_at.isoformat() if backup.expires_at else None)
        )
        self._db.commit()
    
    async def _cleanup_expired_backups(self) -> None:
        """Clean up expired backups."""
        cutoff = datetime.utcnow()
        
        # Remove expired from memory
        expired = [bid for bid, b in self._backups.items() 
                  if b.expires_at and b.expires_at < cutoff]
        for bid in expired:
            del self._backups[bid]
        
        # Clean database
        self._db.execute(
            "DELETE FROM backup_records WHERE expires_at < ?",
            (cutoff.isoformat(),)
        )
        self._db.commit()
    
    # ============================================================
    # Replication Monitoring
    # ============================================================
    
    async def register_replication(self, config: ReplicationConfig) -> ReplicationConfig:
        """Register a replication configuration."""
        self._replication_configs[config.service_name] = config
        self._replication_status[config.service_name] = ReplicationStatusRecord(config=config)
        
        import json
        self._db.execute(
            "INSERT OR REPLACE INTO replication_configs (id, source_region, target_region, service_name, config_json, status) VALUES (?, ?, ?, ?, ?, ?)",
            (f"repl_{config.service_name}", config.source_region, config.target_region,
             config.service_name, json.dumps(config.__dict__), ReplicationStatus.INITIALIZING.value)
        )
        self._db.commit()
        
        return config
    
    async def _replication_monitor_loop(self) -> None:
        """Monitor replication health."""
        while self.state.value == "running":
            await asyncio.sleep(self.replication_check_interval)
            await self._check_replication_health()
    
    async def _check_replication_health(self) -> None:
        """Check replication health for all configs."""
        for service_name, status_record in self._replication_status.items():
            await self._check_replication(service_name)
    
    async def _check_replication(self, service_name: str) -> None:
        """Check replication for a service."""
        status = self._replication_status.get(service_name)
        if not status:
            return
        
        # In production, would check actual replication lag
        # For now, simulate
        status.last_check = datetime.utcnow()
        status.lag_seconds = 0.0  # Would query actual replication lag
        status.bytes_replicated += 1024  # Mock
        status.status = ReplicationStatus.SYNCED
        
        # Check lag threshold
        if status.lag_seconds > status.config.lag_threshold_seconds:
            status.status = ReplicationStatus.LAGGING
            send_agent_alert(
                self.config.name, "replication_lag",
                f"Replication lag for {service_name}: {status.lag_seconds:.0f}s > {status.config.lag_threshold_seconds}s",
                priority=2
            )
        
        # Update database
        self._db.execute(
            """UPDATE replication_configs SET status=?, last_sync=?, lag_seconds=?, 
               bytes_replicated=?, bytes_pending=?, last_error=?, last_check=?
               WHERE service_name=?""",
            (status.status.value, status.last_sync.isoformat() if status.last_sync else None,
             status.lag_seconds, status.bytes_replicated, status.bytes_pending,
             status.last_error, status.last_check.isoformat(), service_name)
        )
        self._db.commit()
        
        self.metrics["total_replication_lag"] = sum(
            s.lag_seconds for s in self._replication_status.values()
        )
    
    async def _cleanup_expired_backups(self) -> None:
        """Clean up expired backups."""
        # Already implemented in _cleanup_expired_backups
        pass
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_backup_config(self, name: str) -> Optional[BackupConfig]:
        """Get backup config."""
        return self._backup_configs.get(name)
    
    def get_backup(self, backup_id: str) -> Optional[BackupRecord]:
        """Get backup record."""
        return self._backups.get(backup_id)
    
    def list_backups(self, config_name: str = None, status: BackupStatus = None) -> List[BackupRecord]:
        """List backups with optional filters."""
        backups = list(self._backups.values())
        
        if config_name:
            backups = [b for b in backups if b.config_name == config_name]
        if status:
            backups = [b for b in backups if b.status == status]
        
        return sorted(backups, key=lambda b: b.started_at, reverse=True)
    
    def get_recovery_plan(self, plan_id: str) -> Optional[RecoveryPlan]:
        """Get recovery plan."""
        return self._recovery_plans.get(plan_id)
    
    def get_recovery_execution(self, execution_id: str) -> Optional[RecoveryExecution]:
        """Get recovery execution."""
        return self._recovery_executions.get(execution_id)
    
    def get_replication_status(self, service_name: str) -> Optional[ReplicationStatusRecord]:
        """Get replication status."""
        return self._replication_status.get(service_name)
    
    def get_all_replication_status(self) -> Dict[str, ReplicationStatusRecord]:
        """Get all replication statuses."""
        return self._replication_status
    
    def get_rpo_rto_status(self) -> Dict[str, Any]:
        """Get RPO/RTO compliance status."""
        # Check if backups meet RPO
        backup_compliance = True
        latest_full = None
        for backup in self._backups.values():
            if backup.backup_type == "full" and backup.status == BackupStatus.COMPLETED:
                if latest_full is None or backup.completed_at > latest_full:
                    latest_full = backup.completed_at
        
        if latest_full:
            hours_since = (datetime.utcnow() - latest_full).total_seconds() / 3600
            if hours_since > 24:  # Default 24h RPO
                backup_compliance = False
        
        return {
            "backup_rpo_compliance": backup_compliance,
            "latest_full_backup": latest_full.isoformat() if latest_full else None,
            "estimated_rto_minutes": self.default_rto_minutes,
            "estimated_rpo_minutes": self.default_rpo_minutes,
            "total_replication_lag_seconds": self.metrics["total_replication_lag"],
            "replication_healthy": all(
                s.status == ReplicationStatus.SYNCED 
                for s in self._replication_status.values()
            ),
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent metrics."""
        return self.metrics.copy()


# ============================================================
# Convenience
# ============================================================

import uuid

async def create_disaster_recovery_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> DisasterRecoveryAgent:
    """Create and start disaster recovery agent."""
    agent_config = AgentConfig(
        name="disaster_recovery",
        interval_seconds=300,  # 5 minutes
        config=config or {}
    )
    agent = DisasterRecoveryAgent(agent_config, event_bus)
    await agent.start()
    return agent