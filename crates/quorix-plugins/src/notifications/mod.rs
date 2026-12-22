//! OpenSearch 3.10.1 Notifications plugin: Webhook, Slack, Microsoft Teams, Chime, Email
//! (SMTP/SES), and SNS channels with envelope-encrypted secrets, SSRF protection, bounded retry
//! queue, Dead-Letter Queue, and all 10 REST operations.

#![deny(unsafe_code)]

pub mod config;
pub mod delivery;
pub mod json;
pub mod router;

pub use config::{
    ChimeConfig, EmailConfig, EmailGroupConfig, MicrosoftTeamsConfig, NotificationConfig,
    NotificationConfigBody, NotificationConfigStore, NotificationConfigType,
    NotificationsSsrfPolicy, REDACTED_VALUE, SesAccountConfig, SlackConfig, SmtpAccountConfig,
    SmtpMethod, SnsConfig, WebhookConfig, WebhookMethod,
};
pub use delivery::{
    DeadLetterEntry, DeliveryOutcome, DispatcherConfig, IDEMPOTENCY_HEADER, NotificationDispatcher,
    NotificationMessage,
};
pub use json::{NotifyJson, parse_json, parse_json_body};
pub use router::{NOTIFICATIONS_API_OPERATIONS, NotificationsPluginRouter};
