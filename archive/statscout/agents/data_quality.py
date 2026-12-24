"""
Data Quality Gates Agent - Auto-detects anomalies in data before they poison models.

Detects:
- Stale odds (no update > threshold)
- Missing injury data
- API anomalies (rate limits, errors, schema changes)
- Data distribution shifts
- Schema validation
"""
import asyncio
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

from statscout.agents.base import BaseAgent, AgentConfig
from statscout.agents.event_bus import EventBus, Event, get_event_bus
from statscout import db as dbmod
from statscout.notify import send_agent_alert


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class DataSource(str, Enum):
    ODDS_API = "odds_api"
    ESPN = "espn"
    NFLVERSE = "nflverse"
    CFBD = "cfbd"
    NBA_STATS = "nba_stats"
    ACTION_NETWORK = "action_network"
    INJURIES = "injuries"
    WEATHER = "weather"


@dataclass
class QualityRule:
    """A data quality rule."""
    name: str
    source: DataSource
    check_fn: Callable[[Any], bool]
    severity: Severity = Severity.WARNING
    description: str = ""
    cooldown_seconds: int = 300


@dataclass
class QualityIssue:
    """A detected data quality issue."""
    id: str
    rule_name: str
    source: DataSource
    severity: Severity
    message: str
    details: Dict[str, Any]
    timestamp: datetime
    acknowledged: bool = False


@dataclass
class DataQualityMetrics:
    """Aggregated data quality metrics."""
    source: DataSource
    last_check: datetime
    records_checked: int
    issues_found: int
    critical_issues: int
    warning_issues: int
    info_issues: int
    health_score: float  # 0-100
    latency_ms: float
    availability_pct: float


class DataQualityAgent(BaseAgent):
    """
    Data Quality Gates Agent.
    
    Continuously monitors data sources for:
    - Freshness (stale data detection)
    - Completeness (missing fields/records)
    - Validity (schema, ranges, formats)
    - Consistency (cross-source agreement)
    - Anomalies (statistical outliers)
    
    Publishes alerts and can block downstream processing.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self.dq_config = config.config.get("data_quality", {})
        
        # Rules registry
        self._rules: Dict[str, QualityRule] = {}
        self._issues: List[QualityIssue] = []
        self._metrics: Dict[DataSource, DataQualityMetrics] = {}
        
        # Data buffers for statistical checks
        self._data_buffers: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self._last_values: Dict[str, Any] = {}
        
        # Configuration
        self.check_interval = self.dq_config.get("check_interval_seconds", 60)
        self.staleness_thresholds = self.dq_config.get("staleness_thresholds", {
            DataSource.ODDS_API: 120,      # 2 minutes
            DataSource.ESPN: 300,          # 5 minutes
            DataSource.NFLVERSE: 86400,    # 24 hours (static CSV)
            DataSource.CFBD: 3600,         # 1 hour
            DataSource.NBA_STATS: 3600,    # 1 hour
            DataSource.ACTION_NETWORK: 300, # 5 minutes
            DataSource.INJURIES: 3600,     # 1 hour
            DataSource.WEATHER: 1800,      # 30 minutes
        })
        
        self.anomaly_thresholds = self.dq_config.get("anomaly_thresholds", {
            "z_score": 3.0,
            "iqr_multiplier": 1.5,
            "rate_of_change": 0.5,  # 50% change
        })
        
        self.availability_thresholds = self.dq_config.get("availability_thresholds", {
            DataSource.ODDS_API: 0.99,
            DataSource.ESPN: 0.95,
            DataSource.NFLVERSE: 0.99,
            DataSource.CFBD: 0.95,
            DataSource.NBA_STATS: 0.95,
            DataSource.ACTION_NETWORK: 0.95,
        })
        
        # Database
        self._db = None
        
        # Alert cooldowns
        self._alert_cooldowns: Dict[str, datetime] = {}
    
    async def _on_start(self) -> None:
        """Initialize data quality agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        # Create tables
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS data_quality_issues (
                id TEXT PRIMARY KEY,
                rule_name TEXT NOT NULL,
                source TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT,
                timestamp TIMESTAMP NOT NULL,
                acknowledged BOOLEAN DEFAULT FALSE
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS data_quality_metrics (
                source TEXT PRIMARY KEY,
                last_check TIMESTAMP NOT NULL,
                records_checked INTEGER,
                issues_found INTEGER,
                critical_issues INTEGER,
                warning_issues INTEGER,
                info_issues INTEGER,
                health_score REAL,
                latency_ms REAL,
                availability_pct REAL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.commit()
        
        # Register default rules
        self._register_default_rules()
        
        # Load recent issues
        await self._load_recent_issues()
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Data Quality Gates started - monitoring all data sources",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Data Quality Gates stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Run all quality checks."""
        await self._run_all_checks()
        await self._update_metrics()
        await self._cleanup_old_issues()
    
    def _register_default_rules(self) -> None:
        """Register default quality rules."""
        
        # Freshness rules
        for source, threshold in self.staleness_thresholds.items():
            self.register_rule(QualityRule(
                name=f"freshness_{source.value}",
                source=source,
                check_fn=lambda data, src=source, thresh=threshold: self._check_freshness(data, src, thresh),
                severity=Severity.WARNING,
                description=f"Data from {source.value} is older than {threshold}s",
            ))
        
        # Schema validation rules
        self.register_rule(QualityRule(
            name="odds_schema_validation",
            source=DataSource.ODDS_API,
            check_fn=self._validate_odds_schema,
            severity=Severity.CRITICAL,
            description="Odds API response missing required fields",
        ))
        
        self.register_rule(QualityRule(
            name="injuries_schema_validation",
            source=DataSource.INJURIES,
            check_fn=self._validate_injuries_schema,
            severity=Severity.WARNING,
            description="Injuries data missing required fields",
        ))
        
        # Anomaly detection rules
        self.register_rule(QualityRule(
            name="odds_anomaly_detection",
            source=DataSource.ODDS_API,
            check_fn=lambda data: self._detect_anomalies(data, "odds"),
            severity=Severity.WARNING,
            description="Odds values show statistical anomalies",
        ))
        
        self.register_rule(QualityRule(
            name="public_betting_anomaly",
            source=DataSource.ACTION_NETWORK,
            check_fn=lambda data: self._detect_anomalies(data, "public_betting"),
            severity=Severity.WARNING,
            description="Public betting percentages show anomalies",
        ))
        
        # Completeness rules
        self.register_rule(QualityRule(
            name="injuries_completeness",
            source=DataSource.INJURIES,
            check_fn=self._check_injuries_completeness,
            severity=Severity.INFO,
            description="Injuries data missing for some teams",
        ))
        
        # Cross-source consistency
        self.register_rule(QualityRule(
            name="odds_cross_source_consistency",
            source=DataSource.ODDS_API,
            check_fn=self._check_cross_source_consistency,
            severity=Severity.WARNING,
            description="Odds differ significantly between sharp books",
        ))
    
    def register_rule(self, rule: QualityRule) -> None:
        """Register a quality rule."""
        self._rules[rule.name] = rule
    
    def _check_freshness(self, data: Any, source: DataSource, threshold: int) -> bool:
        """Check if data is fresh."""
        if not data:
            return False
        
        # Check for timestamp field
        if isinstance(data, list) and data:
            latest_time = None
            for item in data:
                if isinstance(item, dict):
                    ts = item.get("timestamp") or item.get("last_update") or item.get("commence_time")
                    if ts:
                        try:
                            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                            if latest_time is None or dt > latest_time:
                                latest_time = dt
                        except Exception:
                            pass
            
            if latest_time:
                age = (datetime.utcnow() - latest_time).total_seconds()
                return age <= threshold
        
        return True  # Can't determine, assume OK
    
    def _validate_odds_schema(self, data: Any) -> bool:
        """Validate odds API response schema."""
        if not data or not isinstance(data, list):
            return False
        
        required_fields = ["id", "sport_key", "commence_time", "bookmakers"]
        for event in data:
            if not isinstance(event, dict):
                return False
            for field in required_fields:
                if field not in event:
                    return False
            
            # Check bookmakers
            if not event.get("bookmakers"):
                return False
            for bm in event["bookmakers"]:
                if not all(k in bm for k in ["key", "markets"]):
                    return False
                for market in bm["markets"]:
                    if not all(k in market for k in ["key", "outcomes"]):
                        return False
        
        return True
    
    def _validate_injuries_schema(self, data: Any) -> bool:
        """Validate injuries data schema."""
        if not data or not isinstance(data, list):
            return False
        
        required_fields = ["player", "team", "status", "injury"]
        for injury in data:
            if not isinstance(injury, dict):
                return False
            for field in required_fields:
                if field not in injury:
                    return False
        
        return True
    
    def _check_injuries_completeness(self, data: Any) -> bool:
        """Check if injuries data covers all teams."""
        if not data or not isinstance(data, list):
            return False
        
        teams_with_injuries = set()
        for injury in data:
            if isinstance(injury, dict):
                team = injury.get("team")
                if team:
                    teams_with_injuries.add(team.upper())
        
        # NFL has 32 teams - warn if significantly fewer
        return len(teams_with_injuries) >= 20
    
    def _detect_anomalies(self, data: Any, data_type: str) -> bool:
        """Detect statistical anomalies in data."""
        if not data or not isinstance(data, list):
            return True
        
        values = []
        for item in data:
            if isinstance(item, dict):
                if data_type == "odds" and "price" in item:
                    values.append(item["price"])
                elif data_type == "public_betting" and "percentage" in item:
                    values.append(item["percentage"])
                elif data_type == "odds" and "point" in item and item["point"] is not None:
                    values.append(item["point"])
        
        if len(values) < 10:
            return True  # Not enough data
        
        # Z-score check
        try:
            mean = statistics.mean(values)
            stdev = statistics.stdev(values)
            if stdev > 0:
                z_scores = [abs(v - mean) / stdev for v in values]
                threshold = self.anomaly_thresholds.get("z_score", 3.0)
                if any(z > threshold for z in z_scores):
                    return False
        except Exception:
            pass
        
        # IQR check
        try:
            sorted_vals = sorted(values)
            q1 = sorted_vals[len(sorted_vals) // 4]
            q3 = sorted_vals[3 * len(sorted_vals) // 4]
            iqr = q3 - q1
            if iqr > 0:
                multiplier = self.anomaly_thresholds.get("iqr_multiplier", 1.5)
                lower = q1 - multiplier * iqr
                upper = q3 + multiplier * iqr
                outliers = [v for v in values if v < lower or v > upper]
                if len(outliers) > len(values) * 0.05:  # More than 5% outliers
                    return False
        except Exception:
            pass
        
        return True
    
    def _check_cross_source_consistency(self, data: Any) -> bool:
        """Check odds consistency between sharp books."""
        if not data or not isinstance(data, list):
            return True
        
        sharp_books = ["pinnacle", "circa", "bookmaker", "betonline", "heritage"]
        
        for event in data:
            if not isinstance(event, dict):
                continue
            
            # Collect lines per book
            book_lines = {}
            for bm in event.get("bookmakers", []):
                key = bm.get("key", "").lower()
                if key in sharp_books:
                    for market in bm.get("markets", []):
                        if market.get("key") == "spreads":
                            for outcome in market.get("outcomes", []):
                                team = outcome.get("name", "")
                                point = outcome.get("point")
                                price = outcome.get("price")
                                if point is not None:
                                    if team not in book_lines:
                                        book_lines[team] = {}
                                    book_lines[team][key] = (point, price)
            
            # Check consistency for each team
            for team, lines in book_lines.items():
                if len(lines) < 2:
                    continue
                
                points = [v[0] for v in lines.values() if v[0] is not None]
                if len(points) >= 2:
                    spread = max(points) - min(points)
                    if spread > 1.5:  # More than 1.5 point difference
                        return False
        
        return True
    
    async def _run_all_checks(self) -> None:
        """Run all registered quality checks."""
        # This would be called with actual data from data sources
        # For now, we just update metrics
        pass
    
    async def check_data(self, source: DataSource, data: Any, latency_ms: float = 0) -> List[QualityIssue]:
        """Check data against all rules for a source."""
        issues = []
        applicable_rules = [r for r in self._rules.values() if r.source == source]
        
        for rule in applicable_rules:
            # Check cooldown
            cooldown_key = f"{rule.name}_{source.value}"
            if cooldown_key in self._alert_cooldowns:
                if datetime.utcnow() < self._alert_cooldowns[cooldown_key]:
                    continue
            
            try:
                passed = rule.check_fn(data)
                if not passed:
                    issue = QualityIssue(
                        id=f"issue_{uuid.uuid4().hex[:12]}",
                        rule_name=rule.name,
                        source=source,
                        severity=rule.severity,
                        message=rule.description,
                        details={
                            "rule": rule.name,
                            "source": source.value,
                            "data_sample": str(data)[:200] if data else "None",
                        },
                        timestamp=datetime.utcnow()
                    )
                    issues.append(issue)
                    self._issues.append(issue)
                    self._store_issue(issue)
                    
                    # Set cooldown
                    self._alert_cooldowns[cooldown_key] = datetime.utcnow() + timedelta(seconds=rule.cooldown_seconds)
                    
                    # Send alert
                    await self._send_alert(issue)
            except Exception as e:
                # Rule execution error
                error_issue = QualityIssue(
                    id=f"issue_{uuid.uuid4().hex[:12]}",
                    rule_name=rule.name,
                    source=source,
                    severity=Severity.CRITICAL,
                    message=f"Quality rule execution failed: {str(e)}",
                    details={"rule": rule.name, "error": str(e)},
                    timestamp=datetime.utcnow()
                )
                self._issues.append(error_issue)
                self._store_issue(error_issue)
        
        return issues
    
    async def _update_metrics(self) -> None:
        """Update quality metrics for all sources."""
        for source in DataSource:
            source_issues = [i for i in self._issues if i.source == source]
            recent_issues = [i for i in source_issues 
                           if i.timestamp > datetime.utcnow() - timedelta(hours=1)]
            
            critical = sum(1 for i in recent_issues if i.severity == Severity.CRITICAL)
            warning = sum(1 for i in recent_issues if i.severity == Severity.WARNING)
            info = sum(1 for i in recent_issues if i.severity == Severity.INFO)
            
            # Calculate health score
            health = 100.0
            health -= critical * 20
            health -= warning * 5
            health -= info * 1
            health = max(0, health)
            
            metrics = DataQualityMetrics(
                source=source,
                last_check=datetime.utcnow(),
                records_checked=0,  # Would track actual count
                issues_found=len(recent_issues),
                critical_issues=critical,
                warning_issues=warning,
                info_issues=info,
                health_score=health,
                latency_ms=0.0,  # Would track actual
                availability_pct=100.0 if critical == 0 else max(0, 100 - critical * 10)
            )
            
            self._metrics[source] = metrics
            self._store_metrics(metrics)
    
    def _store_issue(self, issue: QualityIssue) -> None:
        """Store issue in database."""
        import json
        self._db.execute(
            """INSERT INTO data_quality_issues 
               (id, rule_name, source, severity, message, details_json, timestamp, acknowledged)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (issue.id, issue.rule_name, issue.source.value, issue.severity.value,
             issue.message, json.dumps(issue.details), issue.timestamp.isoformat(), False)
        )
        self._db.commit()
    
    def _store_metrics(self, metrics: DataQualityMetrics) -> None:
        """Store metrics in database."""
        self._db.execute(
            """INSERT OR REPLACE INTO data_quality_metrics
               (source, last_check, records_checked, issues_found, critical_issues,
                warning_issues, info_issues, health_score, latency_ms, availability_pct)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (metrics.source.value, metrics.last_check.isoformat(), metrics.records_checked,
             metrics.issues_found, metrics.critical_issues, metrics.warning_issues,
             metrics.info_issues, metrics.health_score, metrics.latency_ms, metrics.availability_pct)
        )
        self._db.commit()
    
    async def _load_recent_issues(self) -> None:
        """Load recent issues from database."""
        cursor = self._db.execute(
            "SELECT * FROM data_quality_issues WHERE timestamp > ? ORDER BY timestamp DESC LIMIT 1000",
            ((datetime.utcnow() - timedelta(days=7)).isoformat(),)
        )
        for row in cursor.fetchall():
            issue = QualityIssue(
                id=row[0],
                rule_name=row[1],
                source=DataSource(row[2]),
                severity=Severity(row[3]),
                message=row[4],
                details=json.loads(row[5]) if row[5] else {},
                timestamp=datetime.fromisoformat(row[6]),
                acknowledged=row[7]
            )
            self._issues.append(issue)
    
    async def _cleanup_old_issues(self) -> None:
        """Remove old issues from memory."""
        cutoff = datetime.utcnow() - timedelta(days=7)
        self._issues = [i for i in self._issues if i.timestamp > cutoff]
        
        # Also clean database
        self._db.execute(
            "DELETE FROM data_quality_issues WHERE timestamp < ?",
            ((datetime.utcnow() - timedelta(days=30)).isoformat(),)
        )
        self._db.commit()
    
    async def _send_alert(self, issue: QualityIssue) -> None:
        """Send alert for quality issue."""
        send_agent_alert(
            self.config.name, f"quality_{issue.severity.value}",
            f"Data Quality Issue: {issue.message}",
            priority=1 if issue.severity == Severity.CRITICAL else 2
        )
    
    # ============================================================
    # Public API
    # ============================================================
    
    def get_metrics(self, source: Optional[DataSource] = None) -> Dict[str, DataQualityMetrics]:
        """Get quality metrics."""
        if source:
            return {source: self._metrics.get(source)}
        return self._metrics
    
    def get_issues(
        self,
        source: Optional[DataSource] = None,
        severity: Optional[Severity] = None,
        hours: int = 24
    ) -> List[QualityIssue]:
        """Get recent issues."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        issues = [i for i in self._issues if i.timestamp > cutoff]
        
        if source:
            issues = [i for i in issues if i.source == source]
        if severity:
            issues = [i for i in issues if i.severity == severity]
        
        return sorted(issues, key=lambda x: x.timestamp, reverse=True)
    
    def get_health_score(self, source: DataSource) -> float:
        """Get health score for a source."""
        metrics = self._metrics.get(source)
        return metrics.health_score if metrics else 100.0
    
    def is_source_healthy(self, source: DataSource, min_score: float = 70) -> bool:
        """Check if source is healthy."""
        return self.get_health_score(source) >= min_score


# ============================================================
# Convenience
# ============================================================

import uuid

async def create_data_quality_agent(config: Dict[str, Any] = None, event_bus: EventBus = None) -> DataQualityAgent:
    """Create and start data quality agent."""
    agent_config = AgentConfig(
        name="data_quality",
        interval_seconds=60,
        config=config or {}
    )
    agent = DataQualityAgent(agent_config, event_bus)
    await agent.start()
    return agent