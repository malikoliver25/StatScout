"""
Alerting - Alert management, routing, and notification channels.
"""
import asyncio
import uuid
import smtplib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from abc import ABC, abstractmethod
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import asyncio


class AlertSeverity(str, Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class AlertStatus(str, Enum):
    """Alert lifecycle status."""
    FIRING = "firing"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    SUPPRESSED = "suppressed"


class AlertChannelType(str, Enum):
    """Alert notification channel types."""
    EMAIL = "email"
    SLACK = "slack"
    PAGERDUTY = "pagerduty"
    WEBHOOK = "webhook"
    SMS = "sms"
    OPSGENIE = "opsgenie"
    VICTOROPS = "victorops"
    CUSTOM = "custom"


@dataclass
class Alert:
    """Alert representation."""
    id: str = field(default_factory=lambda: f"alert_{uuid.uuid4().hex[:12]}")
    name: str = ""
    severity: AlertSeverity = AlertSeverity.WARNING
    status: AlertStatus = AlertStatus.FIRING
    message: str = ""
    summary: str = ""
    description: str = ""
    source: str = ""
    labels: Dict[str, str] = field(default_factory=dict)
    annotations: Dict[str, str] = field(default_factory=dict)
    starts_at: datetime = field(default_factory=datetime.utcnow)
    ends_at: Optional[datetime] = None
    updated_at: datetime = field(default_factory=datetime.utcnow)
    generator_url: str = ""
    fingerprint: str = ""
    silenced: bool = False
    inhibited_by: Optional[str] = None


class AlertChannel(ABC):
    """Abstract alert notification channel."""
    
    @abstractmethod
    async def send(self, alert: "Alert") -> bool:
        """Send alert notification. Returns True if successful."""
        pass
    
    @abstractmethod
    async def test(self) -> bool:
        """Test channel connectivity."""
        pass


class EmailChannel:
    """Email notification channel."""
    
    def __init__(self, 
                 smtp_host: str = "localhost",
                 smtp_port: int = 587,
                 username: str = "",
                 password: str = "",
                 from_addr: str = "alerts@statscout.com",
                 use_tls: bool = True,
                 to_addrs: List[str] = None):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.from_addr = from_addr
        self.use_tls = use_tls
        self.to_addrs = to_addrs or []
    
    async def send(self, alert: "Alert") -> bool:
        """Send alert via email."""
        try:
            msg = MIMEMultipart()
            msg["From"] = self.from_addr
            msg["To"] = ", ".join(self.to_addrs)
            msg["Subject"] = f"[{alert.severity.value.upper()}] {alert.name}"
            
            body = f"""
Alert: {alert.name}
Severity: {alert.severity.value.upper()}
Status: {alert.status.value}
Time: {alert.starts_at.isoformat()}

Summary: {alert.summary}
Description: {alert.description}

Labels:
{json.dumps(alert.labels, indent=2)}

Annotations:
{json.dumps(alert.annotations, indent=2)}
"""
            msg.attach(MIMEText(body, "plain"))
            
            # Send email
            loop = asyncio.get_event_loop()
            await asyncio.get_event_loop().run_in_executor(
                None, self._send_sync, msg
            )
            return True
        except Exception as e:
            print(f"Failed to send email alert: {e}")
            return False
    
    def _send_sync(self, msg: MIMEMultipart) -> None:
        """Send email synchronously."""
        with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
            server.starttls()
            if self.username and self.password:
                server.login(self.username, self.password)
            server.send_message(msg)
    
    async def test(self) -> bool:
        """Test email channel."""
        test_alert = Alert(
            name="Test Alert",
            severity=AlertSeverity.INFO,
            summary="Test alert from StatScout",
            description="This is a test alert to verify email channel configuration.",
        )
        return await self.send(alert)


class SlackChannel:
    """Slack notification channel."""
    
    def __init__(self, webhook_url: str, channel: str = "#alerts", 
                 username: str = "StatScout Alerts", icon_emoji: str = ":warning:"):
        self.webhook_url = webhook_url
        self.channel = channel
        self.username = username
        self.icon_emoji = icon_emoji
    
    async def send(self, alert: "Alert") -> bool:
        """Send alert to Slack."""
        try:
            color_map = {
                "info": "#36a64f",
                "warning": "#ffcc00",
                "critical": "#ff0000",
                "emergency": "#8b0000",
            }
            
            payload = {
                "channel": self.channel,
                "username": self.username,
                "icon_emoji": self.icon_emoji,
                "attachments": [{
                    "color": color_map.get(alert.severity.value, "#ffcc00"),
                    "title": f"{alert.severity.value.upper()}: {alert.name}",
                    "text": alert.summary,
                    "fields": [
                        {"title": "Status", "value": alert.status.value, "short": True},
                        {"title": "Severity", "value": alert.severity.value, "short": True},
                        {"title": "Source", "value": alert.source, "short": True},
                        {"title": "Time", "value": alert.starts_at.isoformat(), "short": True},
                    ],
                    "footer": "StatScout Alerting",
                    "ts": int(alert.starts_at.timestamp()),
                }]
            }
            
            if alert.description:
                payload["attachments"][0]["text"] = alert.description
            
            # Send to Slack webhook
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(self.webhook_url, json=payload) as resp:
                    return resp.status == 200
        except Exception as e:
            print(f"Failed to send Slack alert: {e}")
            return False
    
    async def test(self) -> bool:
        """Test Slack channel."""
        test_alert = Alert(
            name="Test Alert",
            severity=AlertSeverity.INFO,
            summary="Test alert from StatScout",
            description="This is a test alert to verify Slack channel configuration.",
        )
        return await self.send(alert)


class WebhookChannel:
    """Generic webhook notification channel."""
    
    def __init__(self, url: str, headers: Dict[str, str] = None,
                 timeout: int = 10, method: str = "POST"):
        self.url = url
        self.headers = headers or {"Content-Type": "application/json"}
        self.timeout = timeout
        self.method = method
    
    async def send(self, alert: "Alert") -> bool:
        """Send alert via webhook."""
        try:
            payload = {
                "alert": {
                    "id": alert.id,
                    "name": alert.name,
                    "severity": alert.severity.value,
                    "status": alert.status.value,
                    "summary": alert.summary,
                    "description": alert.description,
                    "source": alert.source,
                    "labels": alert.labels,
                    "annotations": alert.annotations,
                    "starts_at": alert.starts_at.isoformat(),
                    "ends_at": alert.ends_at.isoformat() if alert.ends_at else None,
                    "generator_url": alert.generator_url,
                    "fingerprint": alert.fingerprint,
                }
            }
            
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.request(
                    "POST", self.url,
                    json={"alert": {
                        "id": alert.id,
                        "name": alert.name,
                        "severity": alert.severity.value,
                        "status": alert.status.value,
                        "summary": alert.summary,
                        "description": alert.description,
                        "source": alert.source,
                        "labels": alert.labels,
                        "annotations": alert.annotations,
                        "starts_at": alert.starts_at.isoformat(),
                        "ends_at": alert.ends_at.isoformat() if alert.ends_at else None,
                        "generator_url": alert.generator_url,
                        "fingerprint": alert.fingerprint,
                    }},
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as resp:
                    return resp.status < 400
        except Exception as e:
            print(f"Failed to send webhook alert: {e}")
            return False
    
    async def test(self) -> bool:
        """Test webhook channel."""
        test_alert = Alert(
            name="Test Alert",
            severity=AlertSeverity.INFO,
            summary="Test alert from StatScout",
            description="This is a test alert to verify webhook channel configuration.",
        )
        return await self.send(alert)


class PagerDutyChannel:
    """PagerDuty notification channel."""
    
    def __init__(self, integration_key: str, service_key: str = None):
        self.integration_key = integration_key
        self.service_key = service_key
        self.api_url = "https://events.pagerduty.com/v2/enqueue"
    
    async def send(self, alert: "Alert") -> bool:
        """Send alert to PagerDuty."""
        try:
            severity_map = {
                "info": "info",
                "warning": "warning",
                "critical": "critical",
                "emergency": "critical",
            }
            
            payload = {
                "routing_key": self.integration_key,
                "event_action": "trigger" if alert.status == AlertStatus.FIRING else "resolve",
                "dedup_key": alert.fingerprint or alert.id,
                "payload": {
                    "summary": alert.summary,
                    "source": alert.source or "statscout",
                    "severity": severity_map.get(alert.severity.value, "warning"),
                    "component": alert.source,
                    "group": alert.labels.get("service", "statscout"),
                    "class": alert.name,
                    "custom_details": {
                        "description": alert.description,
                        "labels": alert.labels,
                        "annotations": alert.annotations,
                    },
                }
            }
            
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.api_url,
                    json={"payload": payload, "routing_key": self.integration_key, "event_action": "trigger"},
                    headers={"Content-Type": "application/json"}
                ) as resp:
                    return resp.status == 202
        except Exception as e:
            print(f"Failed to send PagerDuty alert: {e}")
            return False
    
    async def test(self) -> bool:
        test_alert = Alert(
            name="Test Alert",
            severity=AlertSeverity.INFO,
            summary="Test alert from StatScout",
        )
        return await self.send(alert)


class AlertRule:
    """Alert rule for triggering alerts based on conditions."""
    
    def __init__(self, 
                 name: str,
                 condition: Callable[[Dict], bool],
                 severity: AlertSeverity = AlertSeverity.WARNING,
                 message: str = "",
                 labels: Dict[str, str] = None,
                 annotations: Dict[str, str] = None,
                 cooldown_minutes: int = 60,
                 channels: List[str] = None):
        self.name = name
        self.condition = condition
        self.severity = severity
        self.message = message
        self.labels = labels or {}
        self.annotations = annotations or {}
        self.cooldown_minutes = cooldown_minutes
        self.channels = channels or []
        self.last_fired: Optional[datetime] = None
        self.enabled = True
    
    def evaluate(self, metrics: Dict) -> bool:
        """Evaluate rule condition."""
        if not self.enabled:
            return False
        try:
            return self.condition(self.metrics)
        except Exception:
            return False
    
    def should_fire(self) -> bool:
        """Check if alert should fire (respect cooldown)."""
        if not self.enabled:
            return False
        if self.last_fired and (datetime.utcnow() - self.last_fired).total_seconds() < self.cooldown_minutes * 60:
            return False
        return True
    
    def fire(self, metrics: Dict) -> "Alert":
        """Create alert from rule."""
        alert = Alert(
            name=self.name,
            severity=self.severity,
            message=self.message,
            labels=self.labels,
            annotations=self.annotations,
            source="alert_rule",
        )
        self.last_fired = datetime.utcnow()
        return alert


class AlertManager:
    """
    Alert Manager - Central alert management and routing.
    
    Features:
    - Alert rule evaluation
    - Deduplication and grouping
    - Multi-channel notification
    - Silencing and inhibition
    - Alert history and audit trail
    """
    
    def __init__(self):
        self._rules: List = []
        self._channels: Dict[str, object] = {}
        self._active_alerts: Dict[str, "Alert"] = {}
        self._alert_history: List = []
        self._silences: List = []
        self._inhibitions: List = []
        self._inhibitors: Dict[str, List] = defaultdict(list)
        self._running = False
        self._evaluation_interval = 30  # seconds
        _evaluation_task = None
    
    def add_channel(self, name: str, channel) -> None:
        """Add notification channel."""
        self._channels[name] = channel
    
    def remove_channel(self, name: str) -> bool:
        if name in self._channels:
            del self._channels[name]
            return True
        return False
    
    def add_rule(self, rule) -> None:
        self._rules.append(rule)
    
    def remove_rule(self, name: str) -> bool:
        for i, rule in enumerate(self._rules):
            if rule.name == name:
                self._rules.pop(i)
                return True
        return False
    
    def add_silence(self, silence) -> None:
        self._silences.append(silence)
    
    def add_inhibition(self, inhibitor_name: str, target_rule: str) -> None:
        self._inhibitors[target_rule].append(inhibitor_name)
    
    async def start(self) -> None:
        """Start alert evaluation loop."""
        self._running = True
        self._evaluation_task = asyncio.create_task(self._evaluation_loop())
    
    async def stop(self) -> None:
        self._running = False
        if self._evaluation_task:
            self._evaluation_task.cancel()
            try:
                await self._evaluation_task
            except asyncio.CancelledError:
                pass
    
    async def _evaluation_loop(self) -> None:
        """Main evaluation loop."""
        while True:
            try:
                await self._evaluate_rules()
            except Exception as e:
                print(f"Error in alert evaluation: {e}")
            await asyncio.sleep(30)  # Evaluate every 30 seconds
    
    async def _evaluate_rules(self) -> None:
        """Evaluate all alert rules."""
        # In production, would fetch current metrics
        metrics = self._get_current_metrics()
        
        for rule in self._rules:
            if not rule.enabled:
                continue
            
            try:
                if rule.evaluate(self._get_current_metrics()):
                    if rule.should_fire():
                        alert = rule.fire(self._get_current_metrics())
                        await self._fire_alert(alert)
            except Exception as e:
                print(f"Error evaluating rule {rule.name}: {e}")
    
    def _get_current_metrics(self) -> Dict:
        """Get current metrics for rule evaluation."""
        # In production, would query metrics collector
        return {}
    
    async def _fire_alert(self, alert) -> None:
        """Fire an alert through all configured channels."""
        # Check silencing
        if self._is_silenced(alert):
            alert.status = AlertStatus.SUPPRESSED
            return
        
        # Check inhibition
        if self._is_inhibited(alert):
            alert.status = AlertStatus.SUPPRESSED
            alert.inhibited_by = self._get_inhibitor(alert)
            return
        
        # Check for existing alert (deduplication)
        fingerprint = alert.fingerprint or alert.id
        if fingerprint in self._active_alerts:
            existing = self._active_alerts[fingerprint]
            existing.updated_at = datetime.utcnow()
            existing.ends_at = None
            return
        
        alert.fingerprint = alert.fingerprint or alert.id
        alert.starts_at = datetime.utcnow()
        self._active_alerts[alert.fingerprint] = alert
        
        # Send to channels
        for channel_name in alert.channels:
            channel = self._channels.get(channel_name)
            if channel:
                try:
                    await channel.send(alert)
                except Exception as e:
                    print(f"Failed to send alert via {channel}: {e}")
        
        # Record in history
        self._alert_history.append(alert)
    
    def _is_silenced(self, alert) -> bool:
        for silence in self._silences:
            if silence.matches(alert):
                return True
        return False
    
    def _is_inhibited(self, alert) -> bool:
        for inhibitor in self._inhibitors.get(alert.name, []):
            if inhibitor in self._active_alerts:
                return True
        return False
    
    def _get_inhibitor(self, alert) -> Optional[str]:
        for inhibitor in self._inhibitors.get(alert.name, []):
            if inhibitor in self._active_alerts:
                return inhibitor
        return None
    
    def acknowledge(self, alert_id: str, user: str = "") -> bool:
        """Acknowledge an alert."""
        alert = self._active_alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.ACKNOWLEDGED
            alert.annotations["acknowledged_by"] = user
            alert.updated_at = datetime.utcnow()
            return True
        return False
    
    def resolve(self, alert_id: str) -> bool:
        """Resolve an alert."""
        alert = self._active_alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.RESOLVED
            alert.ends_at = datetime.utcnow()
            alert.updated_at = datetime.utcnow()
            # Remove from active
            self._active_alerts.pop(alert.fingerprint, None)
            return True
        return False
    
    def get_active_alerts(self, severity: str = None) -> List:
        alerts = list(self._active_alerts.values())
        if severity:
            alerts = [a for a in alerts if a.severity.value == severity]
        return alerts
    
    def get_alert_history(self, since: datetime = None, limit: int = 100) -> List:
        alerts = self._alert_history
        if since:
            alerts = [a for a in alerts if a.starts_at >= since]
        return alerts[-limit:]


class AlertManager:
    """High-level alert manager facade."""
    
    def __init__(self):
        self._manager = AlertManager()
        self._channels: Dict[str, object] = {}
    
    def add_email_channel(self, name: str, **kwargs) -> None:
        self._channels[name] = EmailChannel(**kwargs)
    
    def add_slack_channel(self, name: str, webhook_url: str, **kwargs) -> None:
        self._channels[name] = SlackChannel(webhook_url, **kwargs)
    
    def add_webhook_channel(self, name: str, url: str, **kwargs) -> None:
        self._channels[name] = WebhookChannel(url, **kwargs)
    
    def add_pagerduty_channel(self, name: str, integration_key: str, **kwargs) -> None:
        self._channels[name] = PagerDutyChannel(integration_key, **kwargs)
    
    def add_slack_channel(self, name: str, webhook_url: str, **kwargs) -> None:
        self._channels[name] = SlackChannel(webhook_url, **kwargs)
    
    def add_custom_channel(self, name: str, channel) -> None:
        self._channels[name] = channel
    
    def add_rule(self, rule) -> None:
        self._rules.append(rule)
    
    def add_silence(self, silence) -> None:
        self._silences.append(silence)
    
    async def start(self) -> None:
        self._running = True
        self._evaluation_task = asyncio.create_task(self._evaluation_loop())
    
    async def stop(self) -> None:
        self._running = False
        if self._evaluation_task:
            self._evaluation_task.cancel()
            try:
                await self._evaluation_task
            except asyncio.CancelledError:
                pass
    
    def get_active_alerts(self) -> List:
        return list(self._active_alerts.values())
    
    def get_alert_history(self, limit: int = 100) -> List:
        return self._alert_history[-100:]
    
    def acknowledge_alert(self, fingerprint: str, user: str = "") -> bool:
        alert = self._active_alerts.get(fingerprint)
        if alert:
            alert.status = AlertStatus.ACKNOWLEDGED
            alert.annotations["acknowledged_by"] = user
            alert.updated_at = datetime.utcnow()
            return True
        return False
    
    def resolve_alert(self, fingerprint: str) -> bool:
        alert = self._active_alerts.get(fingerprint)
        if alert:
            alert.status = AlertStatus.RESOLVED
            alert.ends_at = datetime.utcnow()
            alert.updated_at = datetime.utcnow()
            self._active_alerts.pop(fingerprint, None)
            return True
        return False


# Convenience functions
async def create_alert_manager() -> AlertManager:
    return AlertManager()


async def create_email_channel(name: str, **kwargs) -> EmailChannel:
    return EmailChannel(**kwargs)


async def create_slack_channel(name: str, webhook_url: str, **kwargs) -> SlackChannel:
    return SlackChannel(webhook_url, **kwargs)


async def create_webhook_channel(name: str, url: str, **kwargs) -> WebhookChannel:
    return WebhookChannel(**kwargs)


async def create_pagerduty_channel(name: str, integration_key: str) -> PagerDutyChannel:
    return PagerDutyChannel(integration_key, **kwargs)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import uuid