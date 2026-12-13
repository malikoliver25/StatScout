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
from .hub import (
    NotificationHub,
    Notification,
    NotificationTemplate,
    NotificationPreference,
    NotificationBatch,
    DeliveryResult,
    ChannelProvider,
    EmailProvider,
    SMSProvider,
    PushProvider,
    WebhookProvider,
    SlackProvider,
    TelegramProvider,
    DiscordProvider,
    InAppProvider,
    ChannelType,
    NotificationPriority,
    NotificationStatus,
    TemplateEngine,
    create_notification_hub,
    send_notification,
)

__all__ = [
    "NotificationHub",
    "Notification",
    "NotificationTemplate",
    "NotificationPreference",
    "NotificationBatch",
    "DeliveryResult",
    "ChannelProvider",
    "EmailProvider",
    "SMSProvider",
    "PushProvider",
    "WebhookProvider",
    "SlackProvider",
    "TelegramProvider",
    "DiscordProvider",
    "InAppProvider",
    "ChannelType",
    "NotificationPriority",
    "NotificationStatus",
    "TemplateEngine",
    "create_notification_hub",
    "send_notification",
]

__version__ = "1.0.0"