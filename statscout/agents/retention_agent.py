"""
Retention Agent - automated data cleanup per retention policy.
Prevents unbounded growth of SQLite database.
"""
import time
import asyncio
from typing import Dict, Union, Optional, List
from dataclasses import dataclass, field

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod


class RetentionAgent(BaseAgent):
    """Automated data cleanup per retention policy."""
    
    # Retention policy: table -> {default_days, subtypes...}
    RETENTION_POLICY: Dict[str, Union[int, Dict]] = {
        "news_articles": {
            "default": 30,  # classified/processed news
            "subtype_column": "source",  # news_articles uses 'source' column, not 'source_type'
            "subtypes": {
                "beat_reporter_bluesky": 7,
                "beat_reporter_rss": 7,
                "local_paper": 7,
                "national_outlet": 7,
                "team_official": 30,
                "league_official": 30,
                "injury_report": 30,
                "weather_service": 7,
            }
        },
        "odds_snapshots": 1,  # 24 hours
        "microstructure_alerts": 7,
        "vpin_history": 7,
        "toxicity_history": 7,
        "regime_history": 90,
        "calibration_metrics": 90,
        "signal_attribution_log": 90,
        "line_move_attributions": 30,
        "social_posts": 7,
        "venue_conditions": 30,
        "weather_conditions": 7,
        "injury_reports": 30,
    }
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._config = config.config if hasattr(config, 'config') else {}
    
    async def _on_start(self) -> None:
        """Initialize retention agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Enable WAL mode for concurrent access
        self._db.execute("PRAGMA journal_mode=WAL")
        
        if self.event_bus:
            self.event_bus.subscribe("retention.run", self._on_run_retention)
            self.event_bus.subscribe("retention.status", self._on_status)
        
        print("[RetentionAgent] Started with retention policies:")
        for table, policy in self.RETENTION_POLICY.items():
            if isinstance(policy, dict) and "subtypes" in policy:
                print(f"  {table}: default {policy.get('default', '?')}d, subtypes: {list(policy['subtypes'].keys())}")
            else:
                print(f"  {table}: {policy}d")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        if self._db:
            self._db.close()
        print("[RetentionAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic cleanup (runs daily via scheduler)."""
        await self._run_cleanup()
    
    async def _on_run_retention(self, event: Event) -> None:
        """Manual trigger for retention cleanup."""
        await self._run_cleanup()
        
        if self.event_bus:
            await self.event_bus.publish("retention.completed", {
                "request_id": event.data.get("request_id"),
                "timestamp": time.time(),
            })
    
    async def _on_status(self, event: Event) -> None:
        """Return retention policy status."""
        status = {}
        for table, policy in self.RETENTION_POLICY.items():
            count = 0
            try:
                row = self._db.execute(f"SELECT COUNT(*) as c FROM {table}").fetchone()
                count = row["c"] if row else 0
            except Exception:
                pass
            status[table] = {"policy": policy, "current_rows": count}
        
        if self.event_bus:
            await self.event_bus.publish("retention.status_response", {
                "request_id": event.data.get("request_id"),
                "status": status,
            })
    
    async def _run_cleanup(self) -> None:
        """Run cleanup for all tables per policy."""
        print("[RetentionAgent] Running cleanup...")
        total_deleted = 0
        
        for table, policy in self.RETENTION_POLICY.items():
            try:
                # Skip if table doesn't exist
                if not self._table_exists(table):
                    continue
                
                if isinstance(policy, dict) and "subtypes" in policy:
                    # Subtype-aware policy (e.g., news_articles)
                    await self._cleanup_with_subtypes(table, policy)
                else:
                    # Simple days-based policy
                    days = policy
                    deleted = await self._cleanup_table(table, days)
                    if deleted > 0:
                        print(f"[Retention] Cleaned {deleted} rows from {table} (>{days}d)")
                        total_deleted += deleted
            except Exception as e:
                print(f"[Retention] Error cleaning {table}: {e}")
        
        if total_deleted > 0:
            print(f"[Retention] Total cleaned: {total_deleted} rows")
        else:
            print("[Retention] No rows needed cleanup")
    
    async def _cleanup_table(self, table: str, days: int) -> int:
        """Delete rows older than N days."""
        cutoff = time.time() - (days * 86400)
        
        # Find timestamp column
        ts_col = self._get_timestamp_column(table)
        if not ts_col:
            print(f"[Retention] No timestamp column found for {table}, skipping")
            return 0
        
        try:
            cursor = self._db.execute(
                f"DELETE FROM {table} WHERE {ts_col} < ?",
                (time.time() - (days * 86400),)
            )
            self._db.commit()
            return cursor.rowcount
        except Exception as e:
            print(f"[Retention] Error cleaning {table}: {e}")
            return 0
    
    async def _cleanup_with_subtypes(self, table: str, policy: Dict) -> None:
        """Cleanup with subtype-specific retention."""
        default_days = policy.get("default", 30)
        subtypes = policy.get("subtypes", {})
        subtype_col = policy.get("subtype_column", "source_type")
        
        # Check if subtype column exists
        columns = self._get_columns(table)
        if subtype_col not in columns:
            print(f"[Retention] Subtype column '{subtype_col}' not found in {table}, using default retention")
            deleted = await self._cleanup_table(table, default_days)
            if deleted > 0:
                print(f"[Retention] Cleaned {deleted} rows from {table} (default >{default_days}d)")
            return
        
        # First, clean rows matching specific subtypes
        for subtype, days in subtypes.items():
            deleted = await self._cleanup_subtype(table, subtype_col, subtype, days)
            if deleted > 0:
                print(f"[Retention] Cleaned {deleted} rows from {table} ({subtype} >{days}d)")
        
        # Then clean remaining rows with default retention
        # (rows that don't match any subtype or have no subtype)
        ts_col = self._get_timestamp_column(table)
        if not ts_col:
            print(f"[Retention] No timestamp column for {table}, skipping default cleanup")
            return
        
        subtype_placeholders = ",".join(["?" for _ in subtypes])
        if subtype_placeholders:
            cursor = self._db.execute(
                f"DELETE FROM {table} WHERE {subtype_col} NOT IN ({subtype_placeholders}) "
                f"AND {ts_col} < ?",
                list(subtypes.keys()) + [time.time() - (default_days * 86400)]
            )
        else:
            cursor = self._db.execute(
                f"DELETE FROM {table} WHERE {ts_col} < ?",
                (time.time() - (default_days * 86400),)
            )
        self._db.commit()
        if cursor.rowcount > 0:
            print(f"[Retention] Cleaned {cursor.rowcount} rows from {table} (default >{default_days}d)")
    
    async def _cleanup_subtype(self, table: str, subtype_col: str, subtype: str, days: int) -> int:
        """Clean rows of a specific subtype older than N days."""
        ts_col = self._get_timestamp_column(table)
        if not ts_col:
            print(f"[Retention] No timestamp column for {table}, skipping subtype {subtype}")
            return 0
        try:
            cursor = self._db.execute(
                f"DELETE FROM {table} WHERE {subtype_col} = ? AND {ts_col} < ?",
                (subtype, time.time() - (days * 86400))
            )
            self._db.commit()
            return cursor.rowcount
        except Exception as e:
            print(f"[Retention] Error cleaning {table} ({subtype}): {e}")
            return 0
    
    def _get_timestamp_column(self, table: str) -> Optional[str]:
        """Find the timestamp column for a table."""
        try:
            columns = self._db.execute(f"PRAGMA table_info({table})").fetchall()
            col_names = [col[1] for col in columns]
            print(f"[Retention] Columns in {table}: {col_names}")
            
            # Priority order for timestamp columns
            for name in ("created_at", "timestamp", "ts", "published_at", "processed_at", "ts_utc"):
                if name in col_names:
                    print(f"[Retention] Found timestamp column '{name}' in {table}")
                    return name
            
            # Fallback: first TIMESTAMP/DATETIME/REAL/INTEGER column
            for col in columns:
                if col[2].upper() in ("TIMESTAMP", "DATETIME", "REAL", "INTEGER"):
                    print(f"[Retention] Fallback to column '{col[1]}' (type: {col[2]}) in {table}")
                    return col[1]
        except Exception as e:
            print(f"[Retention] Error getting timestamp column for {table}: {e}")
            pass
        return None
    
    def _table_exists(self, table: str) -> bool:
        """Check if table exists."""
        try:
            row = self._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            return row is not None
        except Exception:
            return False
    
    def _get_columns(self, table: str) -> List[str]:
        """Get column names for a table."""
        try:
            columns = self._db.execute(f"PRAGMA table_info({table})").fetchall()
            return [col[1] for col in columns]
        except Exception:
            return []
    
    async def _on_start(self) -> None:
        """Initialize retention agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Enable WAL mode for concurrent access
        self._db.execute("PRAGMA journal_mode=WAL")
        
        if self.event_bus:
            self.event_bus.subscribe("retention.run", self._on_run_retention)
            self.event_bus.subscribe("retention.status", self._on_status)
        
        print("[RetentionAgent] Started with retention policies:")
        for table, policy in self.RETENTION_POLICY.items():
            if isinstance(policy, dict) and "subtypes" in policy:
                print(f"  {table}: default {policy.get('default', '?')}d, subtypes: {list(policy['subtypes'].keys())}")
            else:
                print(f"  {table}: {policy}d")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        if self._db:
            self._db.close()
        print("[RetentionAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic cleanup (runs daily via scheduler)."""
        await self._run_cleanup()
    
    async def _on_run_retention(self, event: Event) -> None:
        """Manual trigger for retention cleanup."""
        await self._run_cleanup()
        
        if self.event_bus:
            await self.event_bus.publish("retention.completed", {
                "request_id": event.data.get("request_id"),
                "timestamp": time.time(),
            })
    
    async def _on_status(self, event: Event) -> None:
        """Return retention policy status."""
        status = {}
        for table, policy in self.RETENTION_POLICY.items():
            count = 0
            try:
                row = self._db.execute(f"SELECT COUNT(*) as c FROM {table}").fetchone()
                count = row["c"] if row else 0
            except Exception:
                pass
            status[table] = {"policy": policy, "current_rows": count}
        
        if self.event_bus:
            await self.event_bus.publish("retention.status_response", {
                "request_id": event.data.get("request_id"),
                "status": status,
            })


async def create_retention_agent(config: AgentConfig = None, event_bus: EventBus = None) -> RetentionAgent:
    """Create and start RetentionAgent."""
    if config is None:
        config = AgentConfig(
            name="RetentionAgent",
            interval_seconds=86400,  # Run daily
            config={}
        )
    agent = RetentionAgent(config, event_bus)
    await agent.start()
    return agent