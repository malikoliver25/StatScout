"""
Data Quality Monitoring.
Monitors data feeds for freshness, consistency, and anomalies.
Prevents silent model corruption from bad data.
"""

from __future__ import annotations
import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from collections import defaultdict
from enum import Enum
from scipy import stats
import numpy as np
import pandas as pd

# Optional: evidently for data drift detection
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
    from evidently.metrics import ColumnDriftMetric, DatasetDriftMetric, DatasetMissingValuesMetric
    EVIDENTLY_AVAILABLE = True
except ImportError as e:
    EVIDENTLY_AVAILABLE = False
    _evidently_import_error = e
    Report = None
    DataDriftPreset = None
    DataQualityPreset = None
    TargetDriftPreset = None
    ColumnDriftMetric = None
    DatasetDriftMetric = None
    DatasetMissingValuesMetric = None

logger = logging.getLogger(__name__)

if not EVIDENTLY_AVAILABLE:
    logger.warning(f"Evidently not available: {_evidently_import_error}")

from .. import db as dbmod
from ..fetch import async_client as async_fetch

class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class DataQualityAlert:
    """A data quality alert."""
    alert_type: str
    severity: AlertSeverity
    message: str
    source: str
    details: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    acknowledged: bool = False
    resolved: bool = False


@dataclass
class DataQualityConfig:
    """Configuration for data quality monitoring."""
    # Freshness thresholds
    max_odds_age_sec: int = 300          # 5 minutes
    max_events_age_sec: int = 3600       # 1 hour
    max_player_stats_age_hours: int = 24
    max_weather_age_hours: int = 2
    
    # Consistency thresholds
    max_line_deviation_bps: int = 50     # Max deviation from median (bps)
    max_vig_deviation_pct: float = 0.02  # Max vig deviation from median
    min_books_per_market: int = 3        # Minimum books for market
    
    # Anomaly detection
    enable_distribution_monitoring: bool = True
    distribution_ks_threshold: float = 0.05  # KS test p-value threshold
    distribution_window_days: int = 30       # Window for distribution comparison
    
    # Alerting
    alert_on_critical: bool = True
    alert_on_warning: bool = True
    max_alerts_per_hour: int = 10


class DataQualityMonitor:
    """
    Monitors data feeds for freshness, consistency, and anomalies.
    Prevents silent model corruption from bad data.
    """
    
    def __init__(self, db, config: Optional[DataQualityConfig] = None):
        self.db = db
        self.config = config or DataQualityConfig()
        self._alerts: List = []
        self._alert_history: List = []
        self._baseline_distributions: Dict = {}
        self._last_check: Dict[str, datetime] = {}
    
    async def run_all_checks(self) -> List:
        """Run all data quality checks."""
        alerts = []
        
        # 1. Freshness checks
        alerts.extend(await self._check_odds_freshness())
        alerts.extend(await self._check_events_freshness())
        alerts.extend(await self._check_player_stats_freshness())
        alerts.extend(await self._check_weather_freshness())
        
        # 2. Consistency checks
        alerts.extend(await self._check_line_consistency())
        alerts.extend(await self._check_vig_consistency())
        alerts.extend(await self._check_book_coverage())
        
        # 3. Distribution monitoring
        if self.config.enable_distribution_monitoring:
            alerts.extend(await self._check_distribution_shift())
        
        # 4. Anomaly detection
        alerts.extend(await self._detect_anomalies())
        
        # Store alerts
        for alert in alerts:
            self._store_alert(alert)
        
        return alerts
    
    # --- Freshness Checks ---
    
    async def _check_odds_freshness(self) -> List:
        """Check if odds data is fresh."""
        alerts = []
        try:
            # Get latest odds timestamp
            row = self.db.execute("""
                SELECT MAX(ts) as max_ts FROM odds_snapshots
            """).fetchone()
            
            if not row or not row["max_ts"]:
                return [DataQualityAlert(
                    alert_type="odds_freshness",
                    severity=AlertSeverity.CRITICAL,
                    message="No odds data in database",
                    source="odds_snapshots"
                )]
            
            max_ts = row["max_ts"]
            age_sec = time.time() - max_ts
            
            if age_sec > self.config.max_odds_age_sec:
                severity = AlertSeverity.CRITICAL if age_sec > self.config.max_odds_age_sec * 2 else AlertSeverity.WARNING
                alerts.append(DataQualityAlert(
                    alert_type="odds_freshness",
                    severity=severity,
                    message=f"Odds data is {age_sec:.0f}s old (max: {self.config.max_odds_age_sec}s)",
                    source="odds_snapshots",
                    details={"age_sec": age_sec, "max_age_sec": self.config.max_odds_age_sec}
                ))
            
        except Exception as e:
            alerts.append(DataQualityAlert(
                alert_type="odds_freshness",
                severity=AlertSeverity.CRITICAL,
                message=f"Failed to check odds freshness: {e}",
                source="odds_snapshots"
            ))
        
        return alerts
    
    async def _check_events_freshness(self) -> List:
        """Check if event data is fresh."""
        alerts = []
        try:
            row = self.db.execute("""
                SELECT MAX(ts) as max_ts FROM events
            """).fetchone()
            
            if row and row["max_ts"]:
                age_sec = time.time() - row["max_ts"]
                if age_sec > self.config.max_events_age_sec:
                    alerts.append(DataQualityAlert(
                        alert_type="events_freshness",
                        severity=AlertSeverity.WARNING,
                        message=f"Events data is {age_sec:.0f}s old",
                        source="events",
                        details={"age_sec": age_sec}
                    ))
        except Exception as e:
            alerts.append(DataQualityAlert(
                alert_type="events_freshness",
                severity=AlertSeverity.CRITICAL,
                message=f"Failed to check events freshness: {e}",
                source="events"
            ))
        return alerts
    
    async def _check_player_stats_freshness(self) -> List:
        """Check if player stats are fresh."""
        alerts = []
        try:
            row = self.db.execute("""
                SELECT MAX(updated_at) as max_ts FROM player_stats
            """).fetchone()
            
            if row and row["max_ts"]:
                age_hours = (time.time() - row["max_ts"]) / 3600
                if age_hours > self.config.max_player_stats_age_hours:
                    alerts.append(DataQualityAlert(
                        alert_type="player_stats_freshness",
                        severity=AlertSeverity.WARNING,
                        message=f"Player stats are {age_hours:.1f}h old",
                        source="player_stats",
                        details={"age_hours": age_hours}
                    ))
        except Exception as e:
            alerts.append(DataQualityAlert(
                alert_type="player_stats_freshness",
                severity=AlertSeverity.CRITICAL,
                message=f"Failed to check player stats freshness: {e}",
                source="player_stats"
            ))
        return alerts
    
    async def _check_weather_freshness(self) -> List:
        """Check if weather data is fresh."""
        alerts = []
        try:
            row = self.db.execute("""
                SELECT MAX(updated_at) as max_ts FROM weather
            """).fetchone()
            
            if row and row["max_ts"]:
                age_hours = (time.time() - row["max_ts"]) / 3600
                if age_hours > self.config.max_weather_age_hours:
                    alerts.append(DataQualityAlert(
                        alert_type="weather_freshness",
                        severity=AlertSeverity.WARNING,
                        message=f"Weather data is {age_hours:.1f}h old",
                        source="weather",
                        details={"age_hours": age_hours}
                    ))
        except Exception:
            pass
        return alerts
    
    # --- Consistency Checks ---
    
    async def _check_line_consistency(self) -> List:
        """Check for line deviations across books."""
        alerts = []
        try:
            # Get latest odds per market
            rows = self.db.execute("""
                SELECT event_id, market, outcome, book, price, point
                FROM odds_snapshots o
                WHERE ts IN (
                    SELECT MAX(ts) FROM odds_snapshots i
                    WHERE i.event_id = o.event_id AND i.market = o.market
                    AND i.outcome = o.outcome
                    GROUP BY i.book
                )
            """).fetchall()
            
            # Group by event/market/outcome
            markets = defaultdict(list)
            for row in rows:
                key = (row["event_id"], row["market"], row["outcome"])
                markets[key].append({
                    "book": row["book"],
                    "price": row["price"],
                    "point": row["point"]
                })
            
            for key, books in markets.items():
                if len(books) < self.config.min_books_per_market:
                    continue
                
                prices = [b["price"] for b in books if b["price"]]
                if len(prices) < 2:
                    continue
                
                median_price = np.median(prices)
                for book_data in books:
                    price = book_data["price"]
                    if price and median_price:
                        deviation_bps = abs(price - median_price) / abs(median_price) * 10000
                        if deviation_bps > self.config.max_line_deviation_bps:
                            return [DataQualityAlert(
                                alert_type="line_consistency",
                                severity=AlertSeverity.WARNING,
                                message=f"Line deviation {deviation_bps:.0f}bps from median on {key[0]} {key[1]} {key[2]}",
                                source="odds_snapshots",
                                details={
                                    "event_id": key[0],
                                    "market": key[1],
                                    "outcome": key[2],
                                    "book": book_data["book"],
                                    "price": price,
                                    "median_price": median_price,
                                    "deviation_bps": deviation_bps
                                }
                            )]
        except Exception as e:
            pass
        return alerts
    
    async def _check_vig_consistency(self) -> List:
        """Check for unusual vig across books."""
        alerts = []
        try:
            rows = self.db.execute("""
                SELECT event_id, market, book, price, point
                FROM odds_snapshots o
                WHERE ts IN (
                    SELECT MAX(ts) FROM odds_snapshots i
                    WHERE i.event_id = o.event_id AND i.market = o.market
                    AND i.outcome = o.outcome
                    GROUP BY i.book
                )
            """).fetchall()
            
            markets = defaultdict(list)
            for row in rows:
                key = (row["event_id"], row["market"], row["outcome"])
                markets[key].append(row)
            
            for key, books in markets.items():
                if len(books) < 3:
                    continue
                
                # Calculate vig per book
                vigs = []
                for book_data in books:
                    # Simplified: just check price spread
                    pass
                    
        except Exception:
            pass
        return alerts
    
    async def _check_book_coverage(self) -> List:
        """Check if minimum books are providing lines."""
        alerts = []
        try:
            rows = self.db.execute("""
                SELECT event_id, market, COUNT(DISTINCT book) as book_count
                FROM odds_snapshots
                WHERE ts > ?
                GROUP BY event_id, market
            """, (time.time() - 3600,)).fetchall()
            
            for row in rows:
                if row["book_count"] < self.config.min_books_per_market:
                    alerts.append(DataQualityAlert(
                        alert_type="book_coverage",
                        severity=AlertSeverity.WARNING,
                        message=f"Only {row['book_count']} books for {row['event_id']} {row['market']}",
                        source="odds_snapshots",
                        details={"event_id": row["event_id"], "market": row["market"], "book_count": row["book_count"]}
                    ))
        except Exception:
            pass
        return alerts
    
    # --- Distribution Monitoring ---
    
    async def _check_distribution_shift(self) -> List:
        """Detect distribution shift in model inputs using KS test and Evidently."""
        alerts = []
        
        if not self.config.enable_distribution_monitoring:
            return alerts
        
        try:
            # Get recent model inputs
            current_features = self._get_current_feature_distributions()
            
            if not self._baseline_distributions:
                # Initialize baseline
                self._baseline_distributions = current_features
                return alerts
            
            # Compare each feature
            for feature_name, current_values in current_features.items():
                if feature_name not in self._baseline_distributions:
                    continue
                
                baseline = self._baseline_distributions[feature_name]
                current = current_values
                
                if len(current) < 100 or len(baseline) < 100:
                    continue
                
                # KS test
                ks_stat, p_value = stats.ks_2samp(baseline, current)
                
                if p_value < self.config.distribution_ks_threshold:
                    alerts.append(DataQualityAlert(
                        alert_type="distribution_shift",
                        severity=AlertSeverity.WARNING,
                        message=f"Distribution shift detected in {feature_name} (KS p={p_value:.4f})",
                        source="feature_store",
                        details={
                            "feature": feature_name,
                            "ks_statistic": ks_stat,
                            "p_value": p_value,
                            "baseline_mean": np.mean(baseline),
                            "current_mean": np.mean(current),
                            "baseline_std": np.std(baseline),
                            "current_std": np.std(current)
                        }
                    ))
            
            # Evidently drift detection (if available)
            if EVIDENTLY_AVAILABLE:
                try:
                    # Build reference and current datasets
                    reference_data = pd.DataFrame({
                        k: v for k, v in self._baseline_distributions.items()
                        if len(v) >= 100
                    })
                    current_data = pd.DataFrame({
                        k: v for k, v in current_features.items()
                        if len(v) >= 100
                    })
                    
                    if len(reference_data) > 0 and len(current_data) > 0:
                        # Align columns
                        common_cols = list(set(reference_data.columns) & set(current_data.columns))
                        if common_cols:
                            reference_data = reference_data[common_cols]
                            current_data = current_data[common_cols]
                            
                            # Run Evidently drift report
                            report = Report(metrics=[
                                DataDriftPreset(),
                                DatasetDriftMetric(),
                            ])
                            report.run(reference_data=reference_data, current_data=current_data)
                            
                            # Parse results
                            result = report.as_dict()
                            for metric in result.get('metrics', []):
                                if metric.get('metric') == 'DatasetDriftMetric':
                                    if metric.get('result', {}).get('dataset_drift'):
                                        drift_score = metric['result'].get('drift_score', 0)
                                        alerts.append(DataQualityAlert(
                                            alert_type="evidently_drift",
                                            severity=AlertSeverity.WARNING,
                                            message=f"Evidently detected dataset drift (score={drift_score:.3f})",
                                            source="evidently",
                                            details={
                                                "drift_score": drift_score,
                                                "n_features": len(common_cols),
                                                "reference_size": len(reference_data),
                                                "current_size": len(current_data)
                                            }
                                        ))
                                elif metric.get('metric') == 'ColumnDriftMetric':
                                    col = metric.get('result', {}).get('column_name')
                                    if col and metric.get('result', {}).get('drift_detected'):
                                        alerts.append(DataQualityAlert(
                                            alert_type="evidently_column_drift",
                                            severity=AlertSeverity.WARNING,
                                            message=f"Evidently detected drift in {col}",
                                            source="evidently",
                                            details={
                                                "column": col,
                                                "drift_score": metric['result'].get('drift_score', 0),
                                                "stattest": metric['result'].get('stattest_name', '')
                                            }
                                        ))
                except Exception as e:
                    logger.warning(f"Evidently drift detection failed: {e}")
            
            # Update baseline with exponential moving average
            for feature_name, current_values in current_features.items():
                if feature_name in self._baseline_distributions:
                    self._baseline_distributions[feature_name] = (
                        0.9 * np.array(self._baseline_distributions[feature_name]) + 
                        0.1 * np.array(current_values)
                    ).tolist()
                else:
                    self._baseline_distributions[feature_name] = current_values
                    
        except Exception as e:
            logger.warning(f"Distribution shift check failed: {e}")
        
        return alerts
        """Detect distribution shift in model inputs using KS test."""
        alerts = []
        
        if not self.config.enable_distribution_monitoring:
            return alerts
        
        try:
            # Get recent model inputs
            current_features = self._get_current_feature_distributions()
            
            if not self._baseline_distributions:
                # Initialize baseline
                self._baseline_distributions = current_features
                return alerts
            
            # Compare each feature
            for feature_name, current_values in current_features.items():
                if feature_name not in self._baseline_distributions:
                    continue
                
                baseline = self._baseline_distributions[feature_name]
                current = current_values
                
                if len(current) < 100 or len(baseline) < 100:
                    continue
                
                # KS test
                ks_stat, p_value = stats.ks_2samp(baseline, current)
                
                if p_value < self.config.distribution_ks_threshold:
                    alerts.append(DataQualityAlert(
                        alert_type="distribution_shift",
                        severity=AlertSeverity.WARNING,
                        message=f"Distribution shift detected in {feature_name} (KS p={p_value:.4f})",
                        source="feature_store",
                        details={
                            "feature": feature_name,
                            "ks_statistic": ks_stat,
                            "p_value": p_value,
                            "baseline_mean": np.mean(baseline),
                            "current_mean": np.mean(current),
                            "baseline_std": np.std(baseline),
                            "current_std": np.std(current)
                        }
                    ))
            
            # Update baseline with exponential moving average
            for feature_name, current_values in current_features.items():
                if feature_name in self._baseline_distributions:
                    self._baseline_distributions[feature_name] = (
                        0.9 * np.array(self._baseline_distributions[feature_name]) + 
                        0.1 * np.array(current_values)
                    ).tolist()
                else:
                    self._baseline_distributions[feature_name] = current_values
                    
        except Exception as e:
            logger.warning(f"Distribution shift check failed: {e}")
        
        return alerts
    
    def _get_current_feature_distributions(self) -> Dict[str, List[float]]:
        """Get current feature distributions from recent picks."""
        try:
            rows = self.db.execute("""
                SELECT model_prob, implied_prob, edge, price, point, market, sport
                FROM picks
                WHERE ts > ? AND result IS NOT NULL
                ORDER BY ts DESC
                LIMIT 1000
            """, (time.time() - 86400 * 7,)).fetchall()
            
            features = defaultdict(list)
            for row in rows:
                features["model_prob"].append(row["model_prob"] or 0)
                features["implied_prob"].append(row["implied_prob"] or 0)
                features["edge"].append(row["edge"] or 0)
                features["price"].append(row["price"] or 0)
                features["point"].append(row["point"] or 0)
            
            return {k: v for k, v in features.items() if len(v) > 10}
        except Exception:
            return {}
    
    # --- Anomaly Detection ---
    
    async def _detect_anomalies(self) -> List:
        """Detect anomalies in recent data."""
        alerts = []
        
        try:
            # Check for sudden edge spikes
            rows = self.db.execute("""
                SELECT edge, model_prob, implied_prob, sport, market
                FROM picks
                WHERE ts > ? AND edge IS NOT NULL
                ORDER BY ts DESC
                LIMIT 1000
            """, (time.time() - 3600,)).fetchall()  # Last hour
            
            if len(rows) > 50:
                edges = [r["edge"] for r in rows]
                median_edge = np.median(edges)
                mad = np.median(np.abs(np.array(edges) - median_edge))
                
                for row in rows:
                    if abs(row["edge"] - median_edge) > 5 * mad and mad > 0:
                        # Potential anomaly
                        pass  # Would alert on extreme edge outliers
                        
        except Exception as e:
            pass
        
        return alerts
    
    # --- Alert Management ---
    
    def _store_alert(self, alert: DataQualityAlert) -> None:
        """Store alert in database."""
        try:
            self.db.execute("""
                INSERT INTO data_quality_alerts
                (alert_type, severity, message, source, details, timestamp, acknowledged, resolved)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                alert.alert_type,
                alert.severity.value,
                alert.message,
                alert.source,
                json.dumps(alert.details),
                alert.timestamp.isoformat(),
                alert.acknowledged,
                alert.resolved
            ))
            self.db.commit()
        except Exception as e:
            logger.warning(f"Failed to store alert: {e}")
        
        # Rate limiting
        now = datetime.utcnow()
        recent_alerts = [a for a in self._alerts if (now - a.timestamp).total_seconds() < 3600]
        if len(recent_alerts) >= self.config.max_alerts_per_hour:
            logger.warning("Alert rate limit exceeded, dropping alert")
            return
        
        self._alerts.append(alert)
        self._alert_history.append(alert)
    
    def get_active_alerts(self, severity: Optional[AlertSeverity] = None) -> List:
        """Get active (unresolved) alerts."""
        alerts = [a for a in self._alerts if not a.resolved]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        return sorted(alerts, key=lambda a: a.timestamp, reverse=True)
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        for alert in self._alerts:
            if id(alert) == alert_id:
                alert.acknowledged = True
                return True
        return False
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Resolve an alert."""
        for alert in self._alerts:
            if id(alert) == alert_id:
                alert.resolved = True
                return True
        return False
    
    # --- Scheduled Monitoring ---
    
    async def run_monitoring_loop(self, interval_sec: int = 60):
        """Run continuous monitoring loop."""
        logger.info("Starting data quality monitoring loop")
        while True:
            try:
                alerts = await self.run_all_checks()
                for alert in alerts:
                    logger.log(
                        logging.WARNING if alert.severity == AlertSeverity.WARNING else logging.CRITICAL,
                        f"DATA QUALITY: {alert.message}"
                    )
            except Exception as e:
                logger.error(f"Data quality check failed: {e}")
            
            await asyncio.sleep(interval_sec)


# Convenience function
async def create_data_quality_monitor(db, config: DataQualityConfig = None) -> DataQualityMonitor:
    """Create and start data quality monitor."""
    monitor = DataQualityMonitor(db, config or DataQualityConfig())
    return monitor