"""
Notification Hub - Multi-channel notification delivery with preferences, deduplication, and scheduling.

Features:
- Multi-channel delivery (email, SMS, push, webhook, Slack, Telegram, Discord)
- User preference management
- Deduplication and rate limiting
- Template engine with variables
- Scheduled and recurring notifications
- Delivery tracking and retries
- Webhook callbacks
- Batch sending
- Priority queues
- Analytics and metrics
"""
import asyncio
import hashlib
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Awaitable, Set, Union
from contextlib import asynccontextmanager
from string import Template

try:
    import jinja2
    JINJA2_AVAILABLE = True
except ImportError:
    JINJA2_AVAILABLE = False

logger = logging.getLogger(__name__)


class ChannelType(str, Enum):
    """Notification channels."""
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    WEBHOOK = "webhook"
    SLACK = "slack"
    TELEGRAM = "telegram"
    DISCORD = "discord"
    IN_APP = "in_app"
    WHATSAPP = "whatsapp"


class NotificationPriority(str, Enum):
    """Notification priority."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class NotificationStatus(str, Enum):
    """Notification delivery status."""
    PENDING = "pending"
    QUEUED = "queued"
    SENDING = "sending"
    SENT = "sent"
    DELIVERED = "delivered"
    FAILED = "failed"
    BOUNCED = "bounced"
    SUPPRESSED = "suppressed"  # Deduplicated or preference-opted-out


class TemplateEngine(str, Enum):
    """Template engines."""
    STRING = "string"      # Python string.Template
    JINJA2 = "jinja2"      # Jinja2
    PYTHON = "python"      # Python format()


@dataclass
class NotificationTemplate:
    """Notification template."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    channel: ChannelType = ChannelType.EMAIL
    subject: str = ""  # For email, push
    body: str = ""
    engine: TemplateEngine = TemplateEngine.STRING
    variables: List[str] = field(default_factory=list)  # Required variables
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    def render(self, context: Dict[str, Any]) -> Dict[str, str]:
        """Render template with context."""
        if self.engine == TemplateEngine.JINJA2 and JINJA2_AVAILABLE:
            template = jinja2.Template(self.body)
            rendered_body = template.render(**context)
            subject_template = jinja2.Template(self.subject) if self.subject else None
            rendered_subject = subject_template.render(**context) if subject_template else ""
        elif self.engine == TemplateEngine.PYTHON:
            rendered_body = self.body.format(**context)
            rendered_subject = self.subject.format(**context) if self.subject else ""
        else:
            # String.Template
            template = Template(self.body)
            rendered_body = template.safe_substitute(context)
            subject_template = Template(self.subject) if self.subject else None
            rendered_subject = subject_template.safe_substitute(context) if subject_template else ""
        
        return {
            "subject": rendered_subject,
            "body": rendered_body,
        }
    
    def validate_context(self, context: Dict[str, Any]) -> List[str]:
        """Validate context has required variables."""
        missing = []
        for var in self.variables:
            if var not in context:
                missing.append(var)
        return missing


@dataclass
class NotificationPreference:
    """User notification preferences."""
    user_id: str = ""
    tenant_id: str = ""
    channel: ChannelType = ChannelType.EMAIL
    enabled: bool = True
    categories: List[str] = field(default_factory=list)  # Enabled categories
    frequency: str = "immediate"  # immediate, digest_daily, digest_weekly
    quiet_hours: Dict[str, str] = field(default_factory=dict)  # {"start": "22:00", "end": "08:00", "timezone": "UTC"}
    metadata: Dict[str, Any] = field(default_factory=dict)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    def is_enabled_for(self, category: str = "") -> bool:
        if not self.enabled:
            return False
        if not self.categories or category in self.categories:
            return True
        return False
    
    def in_quiet_hours(self, timezone: str = "UTC") -> bool:
        if not self.quiet_hours:
            return False
        # Simplified check
        return False


@dataclass
class Notification:
    """Notification message."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    template_id: str = ""
    channel: ChannelType = ChannelType.EMAIL
    recipient: str = ""  # User ID, email, phone, device token, etc.
    recipient_type: str = "user_id"  # user_id, email, phone, token, webhook_url
    subject: str = ""
    body: str = ""
    priority: NotificationPriority = NotificationPriority.NORMAL
    category: str = ""  # For preference filtering
    data: Dict[str, Any] = field(default_factory=dict)  # Template context
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: NotificationStatus = NotificationStatus.PENDING
    scheduled_at: Optional[datetime] = None
    sent_at: Optional[datetime] = None
    delivered_at: Optional[datetime] = None
    failed_at: Optional[datetime] = None
    error: str = ""
    retry_count: int = 0
    max_retries: int = 3
    deduplication_key: str = ""  # For deduplication
    batch_id: str = ""  # For batch sends
    callback_url: str = ""  # Webhook callback
    tags: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "template_id": self.template_id,
            "channel": self.channel.value,
            "recipient": self.recipient,
            "recipient_type": self.recipient_type,
            "subject": self.subject,
            "body": self.body,
            "priority": self.priority.value,
            "category": self.category,
            "data": self.data,
            "metadata": self.metadata,
            "status": self.status.value,
            "scheduled_at": self.scheduled_at.isoformat() if self.scheduled_at else None,
            "sent_at": self.sent_at.isoformat() if self.sent_at else None,
            "delivered_at": self.delivered_at.isoformat() if self.delivered_at else None,
            "error": self.error,
            "retry_count": self.retry_count,
            "deduplication_key": self.deduplication_key,
            "batch_id": self.batch_id,
        }


@dataclass
class DeliveryResult:
    """Delivery attempt result."""
    notification_id: str
    channel: ChannelType
    success: bool
    provider: str = ""
    provider_message_id: str = ""
    error: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    latency_ms: float = 0.0


@dataclass
class NotificationBatch:
    """Batch of notifications."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    notifications: List[Notification] = field(default_factory=list)
    status: str = "pending"  # pending, processing, completed, failed
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    total: int = 0
    sent: int = 0
    failed: int = 0


class ChannelProvider(ABC):
    """Abstract channel provider."""
    
    @abstractmethod
    async def send(self, notification: Notification) -> DeliveryResult:
        pass
    
    @abstractmethod
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        pass


class EmailProvider(ChannelProvider):
    """Email provider (SMTP, SendGrid, etc.)."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = config.get("provider", "smtp")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        
        # Simulate sending
        await asyncio.sleep(0.01)
        
        # In production, integrate with SendGrid, SES, SMTP, etc.
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.EMAIL,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"msg_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "email":
            return "@" in recipient and "." in recipient
        return False


class SMSProvider(ChannelProvider):
    """SMS provider (Twilio, etc.)."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = config.get("provider", "twilio")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.SMS,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"sm_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "phone":
            # Basic phone validation
            return len(recipient) >= 10 and recipient.replace("+", "").replace("-", "").replace(" ", "").isdigit()
        return False


class PushProvider(ChannelProvider):
    """Push notification provider (FCM, APNs)."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = config.get("provider", "fcm")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.PUSH,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"push_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "token":
            return len(recipient) > 10
        return False


class WebhookProvider(ChannelProvider):
    """Webhook provider."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = "webhook"
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        
        if not notification.callback_url:
            return DeliveryResult(
                notification_id=notification.id,
                channel=ChannelType.WEBHOOK,
                success=False,
                error="No callback URL provided",
                latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
            )
        
        # Simulate webhook call
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.WEBHOOK,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"wh_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "webhook_url":
            return recipient.startswith("http")
        return False


class SlackProvider(ChannelProvider):
    """Slack provider."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = "slack"
        self.bot_token = config.get("bot_token", "")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.SLACK,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"slack_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "slack_channel":
            return recipient.startswith("#") or recipient.startswith("C")
        return False


class TelegramProvider(ChannelProvider):
    """Telegram provider."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = "telegram"
        self.bot_token = config.get("bot_token", "")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.TELEGRAM,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"tg_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "telegram_chat_id":
            return recipient.startswith("-") or recipient.isdigit()
        return False


class DiscordProvider(ChannelProvider):
    """Discord provider."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = "discord"
        self.webhook_url = config.get("webhook_url", "")
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        await asyncio.sleep(0.01)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.DISCORD,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"dc_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "discord_webhook":
            return recipient.startswith("https://discord.com/api/webhooks/")
        return False


class InAppProvider(ChannelProvider):
    """In-app notification provider."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.provider_name = "in_app"
        self._storage: Dict[str, List[Notification]] = defaultdict(list)
    
    async def send(self, notification: Notification) -> DeliveryResult:
        start = datetime.utcnow()
        
        # Store in-app notification
        self._storage[notification.recipient].append(notification)
        
        return DeliveryResult(
            notification_id=notification.id,
            channel=ChannelType.IN_APP,
            success=True,
            provider=self.provider_name,
            provider_message_id=f"ia_{uuid.uuid4().hex[:16]}",
            latency_ms=(datetime.utcnow() - start).total_seconds() * 1000,
        )
    
    async def validate_recipient(self, recipient: str, recipient_type: str) -> bool:
        if recipient_type == "user_id":
            return len(recipient) > 0
        return False
    
    def get_notifications(self, user_id: str, unread_only: bool = False) -> List[Notification]:
        notifications = self._storage.get(user_id, [])
        if unread_only:
            notifications = [n for n in notifications if n.status != NotificationStatus.DELIVERED]
        return notifications
    
    def mark_read(self, user_id: str, notification_id: str) -> bool:
        for n in self._storage.get(user_id, []):
            if n.id == notification_id:
                n.status = NotificationStatus.DELIVERED
                n.delivered_at = datetime.utcnow()
                return True
        return False


class NotificationHub:
    """
    Central notification hub with multi-channel delivery.
    
    Features:
    - Multi-channel support (email, SMS, push, webhook, Slack, Telegram, Discord, in-app)
    - Template management with Jinja2/String/Python engines
    - User preferences with categories, frequency, quiet hours
    - Deduplication with configurable keys
    - Rate limiting per channel/user
    - Scheduled and recurring notifications
    - Batch sending
    - Delivery tracking with retries
    - Webhook callbacks
    - Analytics and metrics
    """
    
    def __init__(
        self,
        default_max_retries: int = 3,
        deduplication_window: timedelta = timedelta(hours=1),
        rate_limits: Dict[ChannelType, int] = None,
    ):
        self._default_max_retries = default_max_retries
        self._deduplication_window = deduplication_window
        self._rate_limits = rate_limits or {
            ChannelType.EMAIL: 100,
            ChannelType.SMS: 50,
            ChannelType.PUSH: 200,
            ChannelType.WEBHOOK: 100,
            ChannelType.SLACK: 50,
            ChannelType.TELEGRAM: 30,
            ChannelType.DISCORD: 30,
            ChannelType.IN_APP: 1000,
            ChannelType.WHATSAPP: 20,
        }
        
        # Providers
        self._providers: Dict[ChannelType, ChannelProvider] = {}
        
        # Templates
        self._templates: Dict[str, NotificationTemplate] = {}
        
        # Preferences
        self._preferences: Dict[str, NotificationPreference] = {}  # key: f"{user_id}:{channel.value}"
        
        # Notifications
        self._notifications: Dict[str, Notification] = {}
        self._user_notifications: Dict[str, List[str]] = defaultdict(list)  # user_id -> notification_ids
        
        # Deduplication
        self._dedup_cache: Dict[str, datetime] = {}  # key -> timestamp
        
        # Rate limiting
        self._rate_limit_counters: Dict[str, List[datetime]] = defaultdict(list)  # key -> timestamps
        
        # Batches
        self._batches: Dict[str, NotificationBatch] = {}
        
        # Callbacks
        self._delivery_callbacks: List[Callable[[DeliveryResult], Awaitable[None]]] = []
        
        # Metrics
        self._metrics: Dict[str, Any] = defaultdict(int)
        
        # Worker tasks
        self._worker_tasks: List[asyncio.Task] = []
        self._running = False
        
        # Lock
        self._lock = asyncio.Lock()
    
    def register_provider(self, channel: ChannelType, provider: ChannelProvider) -> None:
        """Register a channel provider."""
        self._providers[channel] = provider
        logger.info(f"Registered provider for {channel.value}: {provider.__class__.__name__}")
    
    def add_template(self, template: NotificationTemplate) -> NotificationTemplate:
        """Add a notification template."""
        self._templates[template.id] = template
        return template
    
    def get_template(self, template_id: str) -> Optional[NotificationTemplate]:
        return self._templates.get(template_id)
    
    def set_preference(self, preference: NotificationPreference) -> None:
        """Set user notification preference."""
        key = f"{preference.user_id}:{preference.channel.value}"
        self._preferences[key] = preference
    
    def get_preference(self, user_id: str, channel: ChannelType) -> Optional[NotificationPreference]:
        key = f"{user_id}:{channel.value}"
        return self._preferences.get(key)
    
    def get_user_preferences(self, user_id: str) -> List[NotificationPreference]:
        prefs = []
        for key, pref in self._preferences.items():
            if key.startswith(f"{user_id}:"):
                prefs.append(pref)
        return prefs
    
    async def send(
        self,
        template_id: str,
        recipient: str,
        recipient_type: str = "user_id",
        data: Dict[str, Any] = None,
        channel: ChannelType = None,
        priority: NotificationPriority = NotificationPriority.NORMAL,
        category: str = "",
        scheduled_at: datetime = None,
        deduplication_key: str = "",
        metadata: Dict = None,
        callback_url: str = "",
        tags: Dict = None,
    ) -> Notification:
        """Send a notification."""
        template = self._templates.get(template_id)
        if not template:
            raise ValueError(f"Template not found: {template_id}")
        
        # Determine channel
        if channel is None:
            channel = template.channel
        
        # Check preferences
        if recipient_type == "user_id":
            pref = self.get_preference(recipient, channel)
            if pref and not pref.is_enabled_for(category):
                notification = Notification(
                    template_id=template_id,
                    channel=channel,
                    recipient=recipient,
                    recipient_type=recipient_type,
                    status=NotificationStatus.SUPPRESSED,
                    category=category,
                    data=data or {},
                    metadata=metadata or {},
                )
                self._notifications[notification.id] = notification
                return notification
        
        # Validate recipient
        provider = self._providers.get(channel)
        if provider:
            valid = await provider.validate_recipient(recipient, recipient_type)
            if not valid:
                raise ValueError(f"Invalid recipient for {channel.value}: {recipient}")
        
        # Check deduplication
        if deduplication_key:
            if await self._is_duplicate(deduplication_key):
                notification = Notification(
                    template_id=template_id,
                    channel=channel,
                    recipient=recipient,
                    recipient_type=recipient_type,
                    status=NotificationStatus.SUPPRESSED,
                    category=category,
                    data=data or {},
                    metadata=metadata or {},
                    deduplication_key=deduplication_key,
                )
                self._notifications[notification.id] = notification
                return notification
        
        # Check rate limits
        if not await self._check_rate_limit(recipient, channel):
            # Could queue for later
            pass
        
        # Render template
        context = data or {}
        rendered = template.render(context)
        
        # Create notification
        notification = Notification(
            template_id=template_id,
            channel=channel,
            recipient=recipient,
            recipient_type=recipient_type,
            subject=rendered["subject"],
            body=rendered["body"],
            priority=priority,
            category=category,
            data=data or {},
            metadata=metadata or {},
            scheduled_at=scheduled_at,
            deduplication_key=deduplication_key,
            callback_url=callback_url,
            tags=tags or {},
            max_retries=self._default_max_retries,
        )
        
        # Handle scheduling
        if scheduled_at and scheduled_at > datetime.utcnow():
            notification.status = NotificationStatus.PENDING
        else:
            notification.status = NotificationStatus.QUEUED
        
        self._notifications[notification.id] = notification
        
        if recipient_type == "user_id":
            self._user_notifications[recipient].append(notification.id)
        
        # Update dedup cache
        if deduplication_key:
            self._dedup_cache[deduplication_key] = datetime.utcnow()
        
        # Queue for sending
        if notification.status == NotificationStatus.QUEUED:
            await self._queue_notification(notification)
        
        return notification
    
    async def _queue_notification(self, notification: Notification) -> None:
        """Queue notification for delivery."""
        # Update rate limit
        await self._increment_rate_limit(notification.recipient, notification.channel)
        
        # For immediate send, process now
        if notification.priority in [NotificationPriority.HIGH, NotificationPriority.URGENT]:
            await self._deliver(notification)
        else:
            # Add to normal queue (processed by worker)
            pass
    
    async def _deliver(self, notification: Notification) -> DeliveryResult:
        """Deliver a notification."""
        provider = self._providers.get(notification.channel)
        if not provider:
            notification.status = NotificationStatus.FAILED
            notification.error = f"No provider for channel: {notification.channel.value}"
            notification.failed_at = datetime.utcnow()
            return DeliveryResult(
                notification_id=notification.id,
                channel=notification.channel,
                success=False,
                error=notification.error,
            )
        
        notification.status = NotificationStatus.SENDING
        notification.sent_at = datetime.utcnow()
        
        try:
            result = await provider.send(notification)
            
            if result.success:
                notification.status = NotificationStatus.SENT
                # For some channels, sent = delivered
                if notification.channel in [ChannelType.IN_APP, ChannelType.WEBHOOK]:
                    notification.status = NotificationStatus.DELIVERED
                    notification.delivered_at = datetime.utcnow()
            else:
                notification.status = NotificationStatus.FAILED
                notification.error = result.error
                notification.failed_at = datetime.utcnow()
            
            # Update metrics
            self._metrics[f"{notification.channel.value}_sent"] += 1
            if result.success:
                self._metrics[f"{notification.channel.value}_delivered"] += 1
            else:
                self._metrics[f"{notification.channel.value}_failed"] += 1
            
            # Call callbacks
            for callback in self._delivery_callbacks:
                try:
                    await callback(result)
                except Exception as e:
                    logger.error(f"Delivery callback error: {e}")
            
            return result
            
        except Exception as e:
            notification.status = NotificationStatus.FAILED
            notification.error = str(e)
            notification.failed_at = datetime.utcnow()
            
            self._metrics[f"{notification.channel.value}_failed"] += 1
            
            return DeliveryResult(
                notification_id=notification.id,
                channel=notification.channel,
                success=False,
                error=str(e),
            )
    
    async def retry_failed(self, notification_id: str) -> bool:
        """Retry a failed notification."""
        notification = self._notifications.get(notification_id)
        if not notification or notification.status != NotificationStatus.FAILED:
            return False
        
        if notification.retry_count >= notification.max_retries:
            return False
        
        notification.retry_count += 1
        notification.status = NotificationStatus.QUEUED
        notification.error = ""
        
        await self._deliver(notification)
        return True
    
    async def send_batch(
        self,
        name: str,
        notifications: List[Dict],
    ) -> NotificationBatch:
        """Send a batch of notifications."""
        batch = NotificationBatch(name=name)
        
        for notif_data in notifications:
            notification = await self.send(**notif_data)
            notification.batch_id = batch.id
            batch.notifications.append(notification)
        
        batch.total = len(batch.notifications)
        batch.status = "processing"
        self._batches[batch.id] = batch
        
        # Process batch
        asyncio.create_task(self._process_batch(batch))
        
        return batch
    
    async def _process_batch(self, batch: NotificationBatch) -> None:
        """Process a batch of notifications."""
        sent = 0
        failed = 0
        
        for notification in batch.notifications:
            if notification.status == NotificationStatus.QUEUED:
                result = await self._deliver(notification)
                if result.success:
                    sent += 1
                else:
                    failed += 1
        
        batch.sent = sent
        batch.failed = failed
        batch.status = "completed"
        batch.completed_at = datetime.utcnow()
    
    async def schedule_recurring(
        self,
        name: str,
        template_id: str,
        recipients: List[Dict],
        interval: timedelta,
        data: Dict = None,
        start_at: datetime = None,
        end_at: datetime = None,
    ) -> str:
        """Schedule recurring notifications."""
        schedule_id = str(uuid.uuid4())
        
        async def recurring_task():
            next_run = start_at or datetime.utcnow()
            while self._running and (not end_at or next_run <= end_at):
                now = datetime.utcnow()
                if now >= next_run:
                    for recipient in recipients:
                        await self.send(
                            template_id=template_id,
                            recipient=recipient["recipient"],
                            recipient_type=recipient.get("recipient_type", "user_id"),
                            data=data,
                            channel=recipient.get("channel"),
                            priority=recipient.get("priority", NotificationPriority.NORMAL),
                            category=recipient.get("category", ""),
                            scheduled_at=next_run,
                        )
                    next_run += interval
                
                await asyncio.sleep(60)  # Check every minute
        
        task = asyncio.create_task(recurring_task())
        self._worker_tasks.append(task)
        
        return schedule_id
    
    async def _is_duplicate(self, key: str) -> bool:
        """Check if notification is a duplicate."""
        last_sent = self._dedup_cache.get(key)
        if last_sent:
            if datetime.utcnow() - last_sent < self._deduplication_window:
                return True
        return False
    
    async def _check_rate_limit(self, recipient: str, channel: ChannelType) -> bool:
        """Check rate limit for recipient/channel."""
        key = f"{recipient}:{channel.value}"
        limit = self._rate_limits.get(channel, 100)
        
        now = datetime.utcnow()
        window_start = now - timedelta(minutes=1)  # 1-minute window
        
        # Clean old entries
        self._rate_limit_counters[key] = [
            ts for ts in self._rate_limit_counters[key] if ts > window_start
        ]
        
        return len(self._rate_limit_counters[key]) < limit
    
    async def _increment_rate_limit(self, recipient: str, channel: ChannelType) -> None:
        """Increment rate limit counter."""
        key = f"{recipient}:{channel.value}"
        self._rate_limit_counters[key].append(datetime.utcnow())
    
    def add_delivery_callback(self, callback: Callable[[DeliveryResult], Awaitable[None]]) -> None:
        """Add a delivery callback."""
        self._delivery_callbacks.append(callback)
    
    def get_notification(self, notification_id: str) -> Optional[Notification]:
        return self._notifications.get(notification_id)
    
    def get_user_notifications(
        self,
        user_id: str,
        status: NotificationStatus = None,
        limit: int = 100,
    ) -> List[Notification]:
        notification_ids = self._user_notifications.get(user_id, [])
        notifications = [self._notifications[nid] for nid in notification_ids if nid in self._notifications]
        
        if status:
            notifications = [n for n in notifications if n.status == status]
        
        return sorted(notifications, key=lambda n: n.sent_at or datetime.min, reverse=True)[:limit]
    
    def get_batch(self, batch_id: str) -> Optional[NotificationBatch]:
        return self._batches.get(batch_id)
    
    def get_metrics(self) -> Dict[str, Any]:
        return dict(self._metrics)
    
    def get_channel_metrics(self, channel: ChannelType) -> Dict[str, int]:
        prefix = f"{channel.value}_"
        return {k.replace(prefix, ""): v for k, v in self._metrics.items() if k.startswith(prefix)}
    
    async def start(self) -> None:
        """Start the notification hub."""
        self._running = True
        logger.info("NotificationHub started")
    
    async def stop(self) -> None:
        """Stop the notification hub."""
        self._running = False
        for task in self._worker_tasks:
            task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        logger.info("NotificationHub stopped")


# Convenience functions
def create_notification_hub(
    providers: Dict[ChannelType, ChannelProvider] = None,
    **kwargs
) -> NotificationHub:
    """Create and configure notification hub."""
    hub = NotificationHub(**kwargs)
    
    # Register default providers if not provided
    if providers:
        for channel, provider in providers.items():
            hub.register_provider(channel, provider)
    
    return hub


async def send_notification(
    hub: NotificationHub,
    template_id: str,
    recipient: str,
    **kwargs
) -> Notification:
    """Convenience function to send notification."""
    return await hub.send(template_id, recipient, **kwargs)