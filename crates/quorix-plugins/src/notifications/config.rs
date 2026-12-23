//! Notifications channel configuration model, envelope-encrypted credentials, redaction,
//! and SSRF host/IP deny-list enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::net::IpAddr;
use std::sync::{Arc, RwLock};

use quorix_common::outbound_tls::OutboundTls;
use quorix_common::{QuorixClock, QuorixError, QuorixResult, SystemClock};
use quorix_ml::{
    AeadAlgorithm, AwsCredentials, EncryptedSecretEnvelope, KeyEncryptionProvider,
    ML_CONNECTOR_ALLOWED_ROLES, MockKmsProvider, NodeRoleSet, ParsedUrl, SsrfPolicy,
    ZeroizingSecret, is_blocked_ip, parse_http_url,
};

use super::json::NotifyJson;

/// Default redaction sentinel for credential fields.
pub const REDACTED_VALUE: &str = "[REDACTED]";

/// HTTP method supported by custom Webhook notification channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WebhookMethod {
    /// HTTP `POST`.
    #[default]
    Post,
    /// HTTP `PUT`.
    Put,
}

impl WebhookMethod {
    /// Parses `"POST"` or `"PUT"` (case-insensitive).
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "POST" => Ok(Self::Post),
            "PUT" => Ok(Self::Put),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unsupported webhook method [{other}]; expected POST or PUT"),
            }),
        }
    }

    /// Returns the uppercase HTTP method string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Post => "POST",
            Self::Put => "PUT",
        }
    }
}

/// Transport security mode for SMTP account configs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmtpMethod {
    /// Plaintext SMTP (typically for internal relays / tests).
    None,
    /// Implicit TLS (`SMTPS`).
    Ssl,
    /// Explicit `STARTTLS` upgrade.
    #[default]
    StartTls,
}

impl SmtpMethod {
    /// Parses `"none"`, `"ssl"`, or `"start_tls"`.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "ssl" => Ok(Self::Ssl),
            "start_tls" | "starttls" => Ok(Self::StartTls),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported smtp method [{other}]; expected none, ssl, or start_tls"
                ),
            }),
        }
    }

    /// Returns the canonical OpenSearch SMTP method name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ssl => "ssl",
            Self::StartTls => "start_tls",
        }
    }
}

/// Supported OpenSearch 3.10.1 Notifications config types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NotificationConfigType {
    /// Generic HTTP webhook.
    Webhook,
    /// Slack incoming webhook.
    Slack,
    /// Microsoft Teams incoming webhook.
    MicrosoftTeams,
    /// Amazon Chime incoming webhook.
    Chime,
    /// SMTP sender account.
    SmtpAccount,
    /// Amazon SES sender account.
    SesAccount,
    /// Reusable email recipient group.
    EmailGroup,
    /// Email notification channel referencing an account and groups/recipients.
    Email,
    /// Amazon SNS topic signed with AWS SigV4.
    Sns,
}

impl NotificationConfigType {
    /// Returns the canonical OpenSearch config type key.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Webhook => "webhook",
            Self::Slack => "slack",
            Self::MicrosoftTeams => "microsoft_teams",
            Self::Chime => "chime",
            Self::SmtpAccount => "smtp_account",
            Self::SesAccount => "ses_account",
            Self::EmailGroup => "email_group",
            Self::Email => "email",
            Self::Sns => "sns",
        }
    }
}

/// Custom webhook configuration (credentials stored separately in encrypted envelopes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebhookConfig {
    /// Target webhook URL.
    pub url: String,
    /// HTTP method (`POST` or `PUT`).
    pub method: WebhookMethod,
    /// Custom outbound HTTP headers.
    pub header_params: BTreeMap<String, String>,
    /// Optional per-channel maximum retry override.
    pub max_retry: Option<u32>,
    /// Whether an envelope-encrypted auth token is attached.
    pub has_auth_token: bool,
}

/// Slack incoming webhook configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackConfig {
    /// Slack incoming webhook URL.
    pub url: String,
}

/// Microsoft Teams incoming webhook configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicrosoftTeamsConfig {
    /// Microsoft Teams incoming webhook URL.
    pub url: String,
}

/// Amazon Chime incoming webhook configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChimeConfig {
    /// Amazon Chime incoming webhook URL.
    pub url: String,
}

/// SMTP sender account configuration (password stored in encrypted envelope).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtpAccountConfig {
    /// SMTP server hostname or IP.
    pub host: String,
    /// SMTP server port.
    pub port: u16,
    /// Transport method (`none`, `ssl`, `start_tls`).
    pub method: SmtpMethod,
    /// Sender `From` email address.
    pub from_address: String,
    /// Optional SMTP username.
    pub username: Option<String>,
    /// Whether an envelope-encrypted password is stored.
    pub has_password: bool,
}

/// Amazon SES sender account configuration (AWS secret stored in encrypted envelope).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SesAccountConfig {
    /// AWS region (e.g., `"us-east-1"`).
    pub region: String,
    /// IAM role ARN assumed for SES sending.
    pub role_arn: String,
    /// Sender `From` email address.
    pub from_address: String,
    /// Optional AWS access key ID (non-secret identifier).
    pub access_key_id: Option<String>,
    /// Whether an envelope-encrypted AWS secret key is stored.
    pub has_secret_key: bool,
}

/// Email recipient group configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailGroupConfig {
    /// Recipient email addresses.
    pub email_group_id_list: Vec<String>,
}

/// Email notification channel configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailConfig {
    /// Referenced `smtp_account` or `ses_account` config ID.
    pub email_account_id: String,
    /// Referenced `email_group` config IDs.
    pub email_group_id_list: Vec<String>,
    /// Direct recipient email addresses.
    pub recipient_list: Vec<String>,
}

/// Amazon SNS topic configuration (AWS secret stored in encrypted envelope).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnsConfig {
    /// SNS topic ARN (`arn:aws:sns:<region>:<account>:<topic>`).
    pub topic_arn: String,
    /// AWS region.
    pub region: String,
    /// IAM role ARN for publishing.
    pub role_arn: String,
    /// Optional explicit endpoint URL override (e.g., local mock endpoint in tests).
    pub endpoint_url: Option<String>,
    /// Optional AWS access key ID.
    pub access_key_id: Option<String>,
    /// Whether an envelope-encrypted AWS secret key is stored.
    pub has_secret_key: bool,
}

impl SnsConfig {
    /// Computes the outbound SNS HTTPS endpoint URL (or returns the explicit override).
    #[must_use]
    pub fn resolved_endpoint_url(&self) -> String {
        if let Some(ref url) = self.endpoint_url {
            url.clone()
        } else {
            format!("https://sns.{}.amazonaws.com/", self.region)
        }
    }
}

/// Typed body of a notification configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotificationConfigBody {
    /// Generic HTTP webhook.
    Webhook(WebhookConfig),
    /// Slack webhook.
    Slack(SlackConfig),
    /// Microsoft Teams webhook.
    MicrosoftTeams(MicrosoftTeamsConfig),
    /// Amazon Chime webhook.
    Chime(ChimeConfig),
    /// SMTP sender account.
    SmtpAccount(SmtpAccountConfig),
    /// Amazon SES sender account.
    SesAccount(SesAccountConfig),
    /// Email recipient group.
    EmailGroup(EmailGroupConfig),
    /// Email channel.
    Email(EmailConfig),
    /// Amazon SNS topic.
    Sns(SnsConfig),
}

impl NotificationConfigBody {
    /// Returns the matching [`NotificationConfigType`].
    #[must_use]
    pub const fn config_type(&self) -> NotificationConfigType {
        match self {
            Self::Webhook(_) => NotificationConfigType::Webhook,
            Self::Slack(_) => NotificationConfigType::Slack,
            Self::MicrosoftTeams(_) => NotificationConfigType::MicrosoftTeams,
            Self::Chime(_) => NotificationConfigType::Chime,
            Self::SmtpAccount(_) => NotificationConfigType::SmtpAccount,
            Self::SesAccount(_) => NotificationConfigType::SesAccount,
            Self::EmailGroup(_) => NotificationConfigType::EmailGroup,
            Self::Email(_) => NotificationConfigType::Email,
            Self::Sns(_) => NotificationConfigType::Sns,
        }
    }

    /// Serializes this config body into a strictly redacted OpenSearch JSON object.
    #[must_use]
    pub fn to_redacted_json(&self) -> NotifyJson {
        let mut obj = NotifyJson::object();
        match self {
            Self::Webhook(w) => {
                obj.insert("url", NotifyJson::string(&w.url));
                obj.insert("method", NotifyJson::string(w.method.as_str()));
                let mut headers = NotifyJson::object();
                for (k, v) in &w.header_params {
                    if is_sensitive_header(k) {
                        headers.insert(k, NotifyJson::string(REDACTED_VALUE));
                    } else {
                        headers.insert(k, NotifyJson::string(v));
                    }
                }
                obj.insert("header_params", headers);
                if let Some(max_retry) = w.max_retry {
                    obj.insert("max_retry", NotifyJson::u64(u64::from(max_retry)));
                }
                if w.has_auth_token {
                    obj.insert("auth_token", NotifyJson::string(REDACTED_VALUE));
                }
            }
            Self::Slack(s) => obj.insert("url", NotifyJson::string(&s.url)),
            Self::MicrosoftTeams(t) => obj.insert("url", NotifyJson::string(&t.url)),
            Self::Chime(c) => obj.insert("url", NotifyJson::string(&c.url)),
            Self::SmtpAccount(a) => {
                obj.insert("host", NotifyJson::string(&a.host));
                obj.insert("port", NotifyJson::u64(u64::from(a.port)));
                obj.insert("method", NotifyJson::string(a.method.as_str()));
                obj.insert("from_address", NotifyJson::string(&a.from_address));
                if let Some(ref user) = a.username {
                    obj.insert("username", NotifyJson::string(user));
                }
                if a.has_password {
                    obj.insert("password", NotifyJson::string(REDACTED_VALUE));
                }
            }
            Self::SesAccount(a) => {
                obj.insert("region", NotifyJson::string(&a.region));
                obj.insert("role_arn", NotifyJson::string(&a.role_arn));
                obj.insert("from_address", NotifyJson::string(&a.from_address));
                if let Some(ref ak) = a.access_key_id {
                    obj.insert("access_key_id", NotifyJson::string(ak));
                }
                if a.has_secret_key {
                    obj.insert("secret_key", NotifyJson::string(REDACTED_VALUE));
                }
            }
            Self::EmailGroup(g) => {
                obj.insert(
                    "email_group_id_list",
                    NotifyJson::Array(
                        g.email_group_id_list
                            .iter()
                            .map(NotifyJson::string)
                            .collect(),
                    ),
                );
            }
            Self::Email(e) => {
                obj.insert("email_account_id", NotifyJson::string(&e.email_account_id));
                obj.insert(
                    "email_group_id_list",
                    NotifyJson::Array(
                        e.email_group_id_list
                            .iter()
                            .map(NotifyJson::string)
                            .collect(),
                    ),
                );
                obj.insert(
                    "recipient_list",
                    NotifyJson::Array(e.recipient_list.iter().map(NotifyJson::string).collect()),
                );
            }
            Self::Sns(s) => {
                obj.insert("topic_arn", NotifyJson::string(&s.topic_arn));
                obj.insert("region", NotifyJson::string(&s.region));
                obj.insert("role_arn", NotifyJson::string(&s.role_arn));
                if let Some(ref ep) = s.endpoint_url {
                    obj.insert("endpoint_url", NotifyJson::string(ep));
                }
                if let Some(ref ak) = s.access_key_id {
                    obj.insert("access_key_id", NotifyJson::string(ak));
                }
                if s.has_secret_key {
                    obj.insert("secret_key", NotifyJson::string(REDACTED_VALUE));
                }
            }
        }
        obj
    }
}

fn is_sensitive_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization" | "proxy-authorization" | "x-api-key" | "api-key" | "x-auth-token"
    )
}

/// Stored notification configuration with envelope-encrypted secrets.
///
/// The `Debug` implementation strictly redacts all encrypted secret envelopes.
#[derive(Clone)]
pub struct NotificationConfig {
    /// Unique configuration identifier.
    pub config_id: String,
    /// Human-readable channel name.
    pub name: String,
    /// Optional description.
    pub description: String,
    /// Whether this config is enabled for delivery.
    pub is_enabled: bool,
    /// Creation timestamp (epoch ms).
    pub created_time_ms: u64,
    /// Last modification timestamp (epoch ms).
    pub last_updated_time_ms: u64,
    /// Monotonic config version used as secret envelope version.
    pub version: u64,
    /// Typed channel body.
    pub body: NotificationConfigBody,
    /// Envelope-encrypted secret fields (`auth_token`, `password`, `secret_key`, `session_token`).
    encrypted_secrets: BTreeMap<String, EncryptedSecretEnvelope>,
    /// Original `config` request object with every secret field removed; lets the config be
    /// rebuilt exactly after a restart (secrets are re-supplied from their envelopes).
    source: NotifyJson,
}

/// Secret field names stripped from [`NotificationConfig::source`].
const SECRET_FIELDS: [&str; 4] = ["auth_token", "password", "secret_key", "session_token"];

fn strip_secret_fields(config_obj: &NotifyJson) -> NotifyJson {
    let mut out = config_obj.clone();
    let Some(ty) = config_obj
        .get_str("config_type")
        .map(str::to_ascii_lowercase)
    else {
        return out;
    };
    if let Some(sub) = config_obj.get(&ty).and_then(NotifyJson::as_object) {
        let mut cleaned = NotifyJson::object();
        for (k, v) in sub {
            if !SECRET_FIELDS.contains(&k.as_str()) {
                cleaned.insert(k.clone(), v.clone());
            }
        }
        out.insert(ty, cleaned);
    }
    out
}

impl fmt::Debug for NotificationConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let secret_keys: Vec<&str> = self.encrypted_secrets.keys().map(String::as_str).collect();
        f.debug_struct("NotificationConfig")
            .field("config_id", &self.config_id)
            .field("name", &self.name)
            .field("config_type", &self.body.config_type().as_str())
            .field("is_enabled", &self.is_enabled)
            .field("version", &self.version)
            .field("encrypted_secret_keys", &secret_keys)
            .field("secrets", &REDACTED_VALUE)
            .finish()
    }
}

impl NotificationConfig {
    /// Returns the config type.
    #[must_use]
    pub const fn config_type(&self) -> NotificationConfigType {
        self.body.config_type()
    }

    /// Returns the list of encrypted secret field names without exposing values.
    #[must_use]
    pub fn encrypted_secret_keys(&self) -> Vec<String> {
        self.encrypted_secrets.keys().cloned().collect()
    }

    /// Returns a cloned secret envelope for inspection in tests (ciphertext only).
    #[must_use]
    pub fn secret_envelope(&self, field: &str) -> Option<&EncryptedSecretEnvelope> {
        self.encrypted_secrets.get(field)
    }

    /// Serializes this configuration into a redacted OpenSearch JSON envelope.
    #[must_use]
    pub fn to_redacted_json(&self) -> NotifyJson {
        let mut inner = NotifyJson::object();
        inner.insert("name", NotifyJson::string(&self.name));
        inner.insert("description", NotifyJson::string(&self.description));
        inner.insert(
            "config_type",
            NotifyJson::string(self.body.config_type().as_str()),
        );
        inner.insert("is_enabled", NotifyJson::Bool(self.is_enabled));
        inner.insert(
            self.body.config_type().as_str(),
            self.body.to_redacted_json(),
        );
        if !self.encrypted_secrets.is_empty() {
            inner.insert(
                "redacted_secret_fields",
                NotifyJson::Array(
                    self.encrypted_secrets
                        .keys()
                        .map(NotifyJson::string)
                        .collect(),
                ),
            );
        }

        let mut root = NotifyJson::object();
        root.insert("config_id", NotifyJson::string(&self.config_id));
        root.insert("created_time_ms", NotifyJson::u64(self.created_time_ms));
        root.insert(
            "last_updated_time_ms",
            NotifyJson::u64(self.last_updated_time_ms),
        );
        root.insert("config", inner);
        root
    }
}

/// A CIDR block of the host deny list (`10.0.0.0/8`, `fd00::/8`, or a single address).
#[derive(Debug, Clone, PartialEq, Eq)]
struct CidrBlock {
    network: IpAddr,
    prefix: u8,
}

impl CidrBlock {
    fn parse(text: &str) -> Option<Self> {
        let (addr, prefix) = match text.split_once('/') {
            Some((addr, prefix)) => (addr, Some(prefix.parse::<u8>().ok()?)),
            None => (text, None),
        };
        let network = addr.parse::<IpAddr>().ok()?;
        let max = if network.is_ipv4() { 32 } else { 128 };
        let prefix = prefix.unwrap_or(max);
        (prefix <= max).then_some(Self { network, prefix })
    }

    fn contains(&self, ip: IpAddr) -> bool {
        // An IPv4 address in IPv6 form must not slip past an IPv4 block.
        let ip = ip.to_canonical();
        let (net, ip) = match (self.network, ip) {
            (IpAddr::V4(n), IpAddr::V4(i)) => (u128::from(u32::from(n)), u128::from(u32::from(i))),
            (IpAddr::V6(n), IpAddr::V6(i)) => (u128::from(n), u128::from(i)),
            _ => return false,
        };
        let bits: u32 = if self.network.is_ipv4() { 32 } else { 128 };
        let host_bits = bits - u32::from(self.prefix);
        host_bits >= 128 || (net >> host_bits) == (ip >> host_bits)
    }
}

/// Outbound SSRF policy for Notifications channels, reusing `quorix_ml::SsrfPolicy` and
/// `quorix_ml::is_blocked_ip`.
///
/// Private and loopback addresses are blocked unless the host is named in
/// `quorix.notifications.allowed_private_hosts`. `opensearch.notifications.core.http.host_deny_list`
/// (empty by default in OpenSearch) denies further hosts and address blocks.
#[derive(Debug, Clone)]
pub struct NotificationsSsrfPolicy {
    inner: SsrfPolicy,
    denied_hosts: Vec<String>,
    allowed_private_hosts: Vec<String>,
    deny_list_hosts: Vec<String>,
    deny_list_blocks: Vec<CidrBlock>,
}

impl Default for NotificationsSsrfPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

const DENY_LIST_REASON: &str =
    "Host of url is denied, based on plugin setting [notification.core.http.host_deny_list]";

impl NotificationsSsrfPolicy {
    /// Strict production default: blocks loopback, RFC 1918 private, link-local/metadata,
    /// unspecified, IPv6 ULA/link-local/loopback, and `localhost`. The node settings for allowed
    /// private hosts and the host deny list are applied.
    #[must_use]
    pub fn strict() -> Self {
        let settings = quorix_common::outbound_tls::installed_settings();
        Self::with_lists(
            &settings.notifications_allowed_private_hosts,
            &settings.notifications_host_deny_list,
        )
    }

    /// Strict policy with explicit lists (`allowed_private_hosts`, `host_deny_list`).
    #[must_use]
    pub fn with_lists(allowed_private_hosts: &[String], host_deny_list: &[String]) -> Self {
        let inner = SsrfPolicy::from_patterns(std::iter::empty::<&str>()).unwrap_or_default();
        let mut policy = Self {
            inner,
            denied_hosts: vec![
                "localhost".to_owned(),
                "metadata.google.internal".to_owned(),
            ],
            allowed_private_hosts: allowed_private_hosts
                .iter()
                .map(|h| normalize_host(h))
                .collect(),
            deny_list_hosts: Vec::new(),
            deny_list_blocks: Vec::new(),
        };
        for entry in host_deny_list {
            match CidrBlock::parse(entry.trim()) {
                Some(block) => policy.deny_list_blocks.push(block),
                None => policy.deny_list_hosts.push(normalize_host(entry)),
            }
        }
        policy
    }

    /// Explicit test-only policy allowing private/loopback mock servers.
    #[must_use]
    pub fn for_tests() -> Self {
        let inner =
            SsrfPolicy::for_tests_with_patterns(std::iter::empty::<&str>()).unwrap_or_else(|_| {
                let mut p = SsrfPolicy::default();
                p.allow_private_ip_for_tests = true;
                p
            });
        Self {
            inner,
            denied_hosts: Vec::new(),
            allowed_private_hosts: Vec::new(),
            deny_list_hosts: Vec::new(),
            deny_list_blocks: Vec::new(),
        }
    }

    /// Returns whether private/loopback IPs are explicitly allowed for tests.
    #[must_use]
    pub fn allow_private_ip_for_tests(&self) -> bool {
        self.inner.allow_private_ip_for_tests
    }

    /// Adds a hostname to the explicit deny-list (case-insensitive).
    #[must_use]
    pub fn with_denied_host(mut self, host: impl Into<String>) -> Self {
        self.denied_hosts.push(host.into().to_ascii_lowercase());
        self
    }

    fn is_allowed_private(&self, host: &str) -> bool {
        let host = normalize_host(host);
        self.allowed_private_hosts.contains(&host)
    }

    fn check_deny_list(&self, host: &str) -> QuorixResult<()> {
        let host = normalize_host(host);
        let ip_denied = host
            .parse::<IpAddr>()
            .is_ok_and(|ip| self.deny_list_blocks.iter().any(|b| b.contains(ip)));
        if ip_denied || self.deny_list_hosts.contains(&host) {
            return Err(QuorixError::IllegalArgument {
                reason: DENY_LIST_REASON.to_owned(),
            });
        }
        Ok(())
    }

    /// Validates an outbound HTTP(S) URL for Webhook/Slack/Teams/Chime/SNS.
    pub fn validate_url(&self, raw_url: &str) -> QuorixResult<ParsedUrl> {
        let parsed = parse_http_url(raw_url)?;
        if self.is_allowed_private(&parsed.host) {
            self.check_deny_list(&parsed.host)?;
            return Ok(parsed);
        }
        let parsed = self.inner.validate_url(raw_url)?;
        self.validate_host(&parsed.host)?;
        Ok(parsed)
    }

    /// Validates an outbound SMTP host against the SSRF host/IP deny-list.
    pub fn validate_host(&self, host: &str) -> QuorixResult<()> {
        let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
        if trimmed.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "outbound notification host must not be empty".to_owned(),
            });
        }
        self.check_deny_list(trimmed)?;
        if self.inner.allow_private_ip_for_tests || self.is_allowed_private(trimmed) {
            return Ok(());
        }
        let lower = trimmed.to_ascii_lowercase();
        if self.denied_hosts.iter().any(|d| d == &lower) {
            return Err(QuorixError::Forbidden {
                reason: format!("notification host [{trimmed}] is blocked by SSRF policy"),
            });
        }
        if let Ok(ip) = trimmed.parse::<IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "notification host IP [{ip}] is blocked by SSRF policy (private/loopback/link-local/metadata range)"
                    ),
                });
            }
            self.inner.validate_ip(ip)?;
        }
        Ok(())
    }

    /// Validates an address that `host` resolved to; this is the address that is connected to.
    pub fn validate_resolved(&self, host: &str, ip: IpAddr) -> QuorixResult<()> {
        if self.deny_list_blocks.iter().any(|b| b.contains(ip)) {
            return Err(QuorixError::IllegalArgument {
                reason: DENY_LIST_REASON.to_owned(),
            });
        }
        if self.is_allowed_private(host) {
            // Named hosts may be private or loopback, never link-local (cloud metadata),
            // unspecified or multicast.
            return match ip.to_canonical() {
                ip if ip.is_unspecified() || ip.is_multicast() => Err(QuorixError::Forbidden {
                    reason: format!("resolved address [{ip}] is not allowed"),
                }),
                IpAddr::V4(v4) if v4.is_link_local() => Err(QuorixError::Forbidden {
                    reason: format!("resolved address [{v4}] is not allowed"),
                }),
                IpAddr::V6(v6) if (v6.segments()[0] & 0xffc0) == 0xfe80 => {
                    Err(QuorixError::Forbidden {
                        reason: format!("resolved address [{v6}] is not allowed"),
                    })
                }
                _ => Ok(()),
            };
        }
        self.inner.validate_ip(ip)
    }

    /// Validates a resolved IP address against the SSRF IP deny-list.
    pub fn validate_ip(&self, ip: IpAddr) -> QuorixResult<()> {
        self.inner.validate_ip(ip)
    }
}

fn normalize_host(host: &str) -> String {
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase()
}

/// Thread-safe store for notification configurations backed by envelope encryption and SSRF checks.
pub struct NotificationConfigStore {
    configs: RwLock<BTreeMap<String, NotificationConfig>>,
    kms: Arc<dyn KeyEncryptionProvider>,
    ssrf: NotificationsSsrfPolicy,
    tls: Option<OutboundTls>,
    clock: Arc<dyn QuorixClock>,
    next_id: std::sync::atomic::AtomicU64,
}

impl fmt::Debug for NotificationConfigStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NotificationConfigStore")
            .field("config_count", &self.len())
            .field(
                "allow_private_ip_for_tests",
                &self.ssrf.allow_private_ip_for_tests(),
            )
            .finish()
    }
}

impl Default for NotificationConfigStore {
    fn default() -> Self {
        let kms = MockKmsProvider::new("notifications-kek-v1", AeadAlgorithm::Aes256Gcm)
            .expect("mock KMS initialization");
        Self::new(
            Arc::new(kms),
            NotificationsSsrfPolicy::strict(),
            Arc::new(SystemClock::new()),
        )
    }
}

impl NotificationConfigStore {
    /// Creates a new config store with explicit KMS provider, SSRF policy, and clock.
    #[must_use]
    pub fn new(
        kms: Arc<dyn KeyEncryptionProvider>,
        ssrf: NotificationsSsrfPolicy,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        Self {
            configs: RwLock::new(BTreeMap::new()),
            kms,
            ssrf,
            tls: None,
            clock,
            next_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// Uses `tls` for https and secure SMTP instead of the node-wide client.
    #[must_use]
    pub fn with_tls(mut self, tls: OutboundTls) -> Self {
        self.tls = Some(tls);
        self
    }

    pub(super) fn tls_override(&self) -> Option<&OutboundTls> {
        self.tls.as_ref()
    }

    /// The TLS client of outgoing deliveries.
    pub fn outbound_tls(&self) -> QuorixResult<OutboundTls> {
        match &self.tls {
            Some(tls) => Ok(tls.clone()),
            None => OutboundTls::shared(),
        }
    }

    /// Serializes every config, including decrypted secrets, as JSON text for durable storage.
    ///
    /// The result contains plaintext secrets and must only be written to owner-only storage.
    pub fn export_state(&self) -> QuorixResult<String> {
        let guard = self
            .configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut items = Vec::with_capacity(guard.len());
        for cfg in guard.values() {
            let mut secrets = NotifyJson::object();
            for field in cfg.encrypted_secrets.keys() {
                if let Some(secret) = self.decrypt_secret(cfg, field)? {
                    secrets.insert(field.clone(), NotifyJson::string(secret.as_str()?));
                }
            }
            let mut item = NotifyJson::object();
            item.insert("config_id", NotifyJson::string(&cfg.config_id));
            item.insert("created_time_ms", NotifyJson::u64(cfg.created_time_ms));
            item.insert(
                "last_updated_time_ms",
                NotifyJson::u64(cfg.last_updated_time_ms),
            );
            item.insert("version", NotifyJson::u64(cfg.version));
            item.insert("source", cfg.source.clone());
            item.insert("secrets", secrets);
            items.push(item);
        }
        let mut root = NotifyJson::object();
        root.insert(
            "next_id",
            NotifyJson::u64(self.next_id.load(std::sync::atomic::Ordering::Relaxed)),
        );
        root.insert("configs", NotifyJson::Array(items));
        Ok(root.to_json_string())
    }

    /// Replaces all configs with state produced by [`Self::export_state`], re-encrypting
    /// secrets under this store's key provider. Nothing changes when the input is invalid.
    pub fn import_state(&self, raw: &str) -> QuorixResult<()> {
        let bad = |reason: String| QuorixError::IllegalArgument { reason };
        let root = super::json::parse_json(raw).map_err(bad)?;
        let items = root
            .get("configs")
            .and_then(NotifyJson::as_array)
            .ok_or_else(|| bad("missing [configs]".to_owned()))?;
        let mut restored = BTreeMap::new();
        for item in items {
            let config_id = item
                .get_str("config_id")
                .ok_or_else(|| bad("config without [config_id]".to_owned()))?
                .to_owned();
            let source = item
                .get("source")
                .ok_or_else(|| bad(format!("config [{config_id}] without [source]")))?;
            let (name, description, is_enabled, body, _) = parse_config_payload(source)?;
            let version = item.get_u64("version").unwrap_or(1);
            let mut plaintext = BTreeMap::new();
            if let Some(secrets) = item.get("secrets").and_then(NotifyJson::as_object) {
                for (field, value) in secrets {
                    if let Some(v) = value.as_str() {
                        plaintext.insert(field.clone(), v.to_owned());
                    }
                }
            }
            let encrypted_secrets = self.encrypt_secrets(&config_id, version, plaintext)?;
            let body = sync_has_secret_flags(body, &encrypted_secrets);
            restored.insert(
                config_id.clone(),
                NotificationConfig {
                    config_id,
                    name,
                    description,
                    is_enabled,
                    created_time_ms: item.get_u64("created_time_ms").unwrap_or(0),
                    last_updated_time_ms: item.get_u64("last_updated_time_ms").unwrap_or(0),
                    version,
                    body,
                    encrypted_secrets,
                    source: source.clone(),
                },
            );
        }
        *self
            .configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = restored;
        if let Some(next) = root.get_u64("next_id") {
            self.next_id
                .fetch_max(next, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    /// Returns the active SSRF policy.
    #[must_use]
    pub fn ssrf_policy(&self) -> &NotificationsSsrfPolicy {
        &self.ssrf
    }

    /// Returns the number of stored configs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` when no configs are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Creates a new config from an OpenSearch JSON payload after SSRF validation and envelope encryption.
    pub fn create_from_json(&self, json: &NotifyJson) -> QuorixResult<NotificationConfig> {
        let requested_id = json
            .get_str("config_id")
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned);
        let config_id = requested_id.unwrap_or_else(|| {
            let seq = self
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            format!("notify-cfg-{seq}")
        });

        let config_obj = json.get("config").unwrap_or(json);
        let (name, description, is_enabled, body, plaintext_secrets) =
            parse_config_payload(config_obj)?;
        self.validate_body_ssrf(&body)?;

        let now_ms = self.clock.now_unix_ms();
        let version = 1u64;
        let encrypted_secrets = self.encrypt_secrets(&config_id, version, plaintext_secrets)?;

        let cfg = NotificationConfig {
            config_id: config_id.clone(),
            name,
            description,
            is_enabled,
            created_time_ms: now_ms,
            last_updated_time_ms: now_ms,
            version,
            body,
            encrypted_secrets,
            source: strip_secret_fields(config_obj),
        };

        let mut guard = self
            .configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.contains_key(&config_id) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("notification config [{config_id}] already exists"),
            });
        }
        guard.insert(config_id, cfg.clone());
        Ok(cfg)
    }

    /// Updates an existing config by ID, rotating secret envelope version when new secrets are supplied.
    pub fn update_from_json(
        &self,
        config_id: &str,
        json: &NotifyJson,
    ) -> QuorixResult<NotificationConfig> {
        let config_obj = json.get("config").unwrap_or(json);
        let (name, description, is_enabled, body, plaintext_secrets) =
            parse_config_payload(config_obj)?;
        self.validate_body_ssrf(&body)?;

        let mut guard = self
            .configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let existing = guard
            .get(config_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "notification_config".to_owned(),
                resource_id: config_id.to_owned(),
                reason: format!("notification config [{config_id}] not found"),
            })?;
        let next_version = existing.version.saturating_add(1);
        let created_time_ms = existing.created_time_ms;
        let mut encrypted_secrets = if plaintext_secrets.is_empty() {
            existing.encrypted_secrets.clone()
        } else {
            self.encrypt_secrets(config_id, next_version, plaintext_secrets)?
        };
        if !matches!(body, NotificationConfigBody::Webhook(_))
            && !matches!(body, NotificationConfigBody::SmtpAccount(_))
            && !matches!(body, NotificationConfigBody::SesAccount(_))
            && !matches!(body, NotificationConfigBody::Sns(_))
        {
            encrypted_secrets.clear();
        }
        let body = sync_has_secret_flags(body, &encrypted_secrets);

        let updated = NotificationConfig {
            config_id: config_id.to_owned(),
            name,
            description,
            is_enabled,
            created_time_ms,
            last_updated_time_ms: self.clock.now_unix_ms(),
            version: next_version,
            body,
            encrypted_secrets,
            source: strip_secret_fields(config_obj),
        };
        guard.insert(config_id.to_owned(), updated.clone());
        Ok(updated)
    }

    /// Retrieves a config by ID.
    #[must_use]
    pub fn get(&self, config_id: &str) -> Option<NotificationConfig> {
        self.configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(config_id)
            .cloned()
    }

    /// Lists all configs, optionally filtered by `config_type`.
    #[must_use]
    pub fn list(&self, config_type_filter: Option<&str>) -> Vec<NotificationConfig> {
        let guard = self
            .configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .values()
            .filter(|cfg| match config_type_filter {
                None => true,
                Some(t) => cfg.config_type().as_str().eq_ignore_ascii_case(t),
            })
            .cloned()
            .collect()
    }

    /// Deletes a single config by ID.
    pub fn delete(&self, config_id: &str) -> QuorixResult<NotificationConfig> {
        self.configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(config_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "notification_config".to_owned(),
                resource_id: config_id.to_owned(),
                reason: format!("notification config [{config_id}] not found"),
            })
    }

    /// Deletes multiple configs by ID list, returning `(deleted_ids, missing_ids)`.
    pub fn delete_many(&self, ids: &[String]) -> (Vec<String>, Vec<String>) {
        let mut guard = self
            .configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut deleted = Vec::new();
        let mut missing = Vec::new();
        for id in ids {
            if guard.remove(id).is_some() {
                deleted.push(id.clone());
            } else {
                missing.push(id.clone());
            }
        }
        (deleted, missing)
    }

    /// Decrypts a single named secret field for outbound delivery using an authorized role set.
    pub fn decrypt_secret(
        &self,
        cfg: &NotificationConfig,
        field: &str,
    ) -> QuorixResult<Option<ZeroizingSecret>> {
        let Some(envelope) = cfg.encrypted_secrets.get(field) else {
            return Ok(None);
        };
        let secret = envelope.decrypt(NodeRoleSet::ingest_only(), self.kms.as_ref())?;
        Ok(Some(secret))
    }

    /// Builds transient [`AwsCredentials`] for SigV4 signing from an SNS or SES config.
    pub fn resolve_aws_credentials(
        &self,
        cfg: &NotificationConfig,
        access_key_id: Option<&str>,
    ) -> QuorixResult<AwsCredentials> {
        let ak = access_key_id.unwrap_or("QUORIX_IAM_ROLE").to_owned();
        let sk = match self.decrypt_secret(cfg, "secret_key")? {
            Some(sec) => sec.as_str()?.to_owned(),
            None => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "config [{}] is missing encrypted AWS secret_key",
                        cfg.config_id
                    ),
                });
            }
        };
        let session_token = match self.decrypt_secret(cfg, "session_token")? {
            Some(sec) => Some(sec.as_str()?.to_owned()),
            None => None,
        };
        Ok(AwsCredentials::new(ak, sk, session_token))
    }

    /// Resolves all recipient addresses for an `EmailConfig` by expanding referenced groups.
    pub fn resolve_email_recipients(&self, email: &EmailConfig) -> Vec<String> {
        let guard = self
            .configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = email.recipient_list.clone();
        for group_id in &email.email_group_id_list {
            if let Some(cfg) = guard.get(group_id)
                && let NotificationConfigBody::EmailGroup(ref g) = cfg.body
            {
                for addr in &g.email_group_id_list {
                    if !out.contains(addr) {
                        out.push(addr.clone());
                    }
                }
            }
        }
        out
    }

    fn validate_body_ssrf(&self, body: &NotificationConfigBody) -> QuorixResult<()> {
        match body {
            NotificationConfigBody::Webhook(w) => {
                self.ssrf.validate_url(&w.url)?;
            }
            NotificationConfigBody::Slack(s) => {
                self.ssrf.validate_url(&s.url)?;
            }
            NotificationConfigBody::MicrosoftTeams(t) => {
                self.ssrf.validate_url(&t.url)?;
            }
            NotificationConfigBody::Chime(c) => {
                self.ssrf.validate_url(&c.url)?;
            }
            NotificationConfigBody::SmtpAccount(a) => {
                self.ssrf.validate_host(&a.host)?;
            }
            NotificationConfigBody::Sns(s) => {
                let ep = s.resolved_endpoint_url();
                self.ssrf.validate_url(&ep)?;
            }
            NotificationConfigBody::SesAccount(_)
            | NotificationConfigBody::EmailGroup(_)
            | NotificationConfigBody::Email(_) => {}
        }
        Ok(())
    }

    fn encrypt_secrets(
        &self,
        config_id: &str,
        version: u64,
        plaintext_secrets: BTreeMap<String, String>,
    ) -> QuorixResult<BTreeMap<String, EncryptedSecretEnvelope>> {
        let mut encrypted = BTreeMap::new();
        for (field, value) in plaintext_secrets {
            let secret_name = format!("notifications/{config_id}/{field}");
            let envelope = EncryptedSecretEnvelope::encrypt(
                secret_name,
                value.as_bytes(),
                ML_CONNECTOR_ALLOWED_ROLES,
                AeadAlgorithm::Aes256Gcm,
                version,
                self.kms.as_ref(),
            )?;
            encrypted.insert(field, envelope);
        }
        Ok(encrypted)
    }
}

fn sync_has_secret_flags(
    mut body: NotificationConfigBody,
    secrets: &BTreeMap<String, EncryptedSecretEnvelope>,
) -> NotificationConfigBody {
    match &mut body {
        NotificationConfigBody::Webhook(w) => {
            w.has_auth_token = secrets.contains_key("auth_token");
        }
        NotificationConfigBody::SmtpAccount(a) => {
            a.has_password = secrets.contains_key("password");
        }
        NotificationConfigBody::SesAccount(a) => {
            a.has_secret_key = secrets.contains_key("secret_key");
        }
        NotificationConfigBody::Sns(s) => {
            s.has_secret_key = secrets.contains_key("secret_key");
        }
        _ => {}
    }
    body
}

type ParsedConfigPayload = (
    String,
    String,
    bool,
    NotificationConfigBody,
    BTreeMap<String, String>,
);

fn parse_config_payload(obj: &NotifyJson) -> QuorixResult<ParsedConfigPayload> {
    let name = obj
        .get_str("name")
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "config.name is required".to_owned(),
        })?
        .to_owned();
    let description = obj.get_str("description").unwrap_or_default().to_owned();
    let is_enabled = obj.get_bool("is_enabled").unwrap_or(true);
    let config_type = obj
        .get_str("config_type")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "config.config_type is required".to_owned(),
        })?
        .to_ascii_lowercase();

    let mut secrets = BTreeMap::new();
    let body = match config_type.as_str() {
        "webhook" => {
            let sub = obj
                .get("webhook")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.webhook object is required".to_owned(),
                })?;
            let url = require_str(sub, "url", "webhook")?;
            let method = match sub.get_str("method") {
                Some(m) => WebhookMethod::parse(m)?,
                None => WebhookMethod::Post,
            };
            let mut header_params = BTreeMap::new();
            if let Some(headers) = sub.get("header_params").and_then(NotifyJson::as_object) {
                for (k, v) in headers {
                    if let Some(vs) = v.as_str() {
                        header_params.insert(k.clone(), vs.to_owned());
                    }
                }
            }
            let max_retry = sub.get_u64("max_retry").map(|v| v as u32);
            let auth_token = sub.get_str("auth_token").filter(|s| !s.is_empty());
            if let Some(tok) = auth_token {
                secrets.insert("auth_token".to_owned(), tok.to_owned());
            }
            NotificationConfigBody::Webhook(WebhookConfig {
                url,
                method,
                header_params,
                max_retry,
                has_auth_token: auth_token.is_some(),
            })
        }
        "slack" => {
            let sub = obj
                .get("slack")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.slack object is required".to_owned(),
                })?;
            NotificationConfigBody::Slack(SlackConfig {
                url: require_str(sub, "url", "slack")?,
            })
        }
        "microsoft_teams" => {
            let sub = obj
                .get("microsoft_teams")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.microsoft_teams object is required".to_owned(),
                })?;
            NotificationConfigBody::MicrosoftTeams(MicrosoftTeamsConfig {
                url: require_str(sub, "url", "microsoft_teams")?,
            })
        }
        "chime" => {
            let sub = obj
                .get("chime")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.chime object is required".to_owned(),
                })?;
            NotificationConfigBody::Chime(ChimeConfig {
                url: require_str(sub, "url", "chime")?,
            })
        }
        "smtp_account" => {
            let sub = obj
                .get("smtp_account")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.smtp_account object is required".to_owned(),
                })?;
            let host = require_str(sub, "host", "smtp_account")?;
            let port = sub.get_u64("port").unwrap_or(25) as u16;
            let method = match sub.get_str("method") {
                Some(m) => SmtpMethod::parse(m)?,
                None => SmtpMethod::StartTls,
            };
            let from_address = require_str(sub, "from_address", "smtp_account")?;
            let username = sub.get_str("username").map(str::to_owned);
            let password = sub.get_str("password").filter(|s| !s.is_empty());
            if let Some(pw) = password {
                secrets.insert("password".to_owned(), pw.to_owned());
            }
            NotificationConfigBody::SmtpAccount(SmtpAccountConfig {
                host,
                port,
                method,
                from_address,
                username,
                has_password: password.is_some(),
            })
        }
        "ses_account" => {
            let sub = obj
                .get("ses_account")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.ses_account object is required".to_owned(),
                })?;
            let region = require_str(sub, "region", "ses_account")?;
            let role_arn = require_str(sub, "role_arn", "ses_account")?;
            let from_address = require_str(sub, "from_address", "ses_account")?;
            let access_key_id = sub.get_str("access_key_id").map(str::to_owned);
            let secret_key = sub.get_str("secret_key").filter(|s| !s.is_empty());
            if let Some(sk) = secret_key {
                secrets.insert("secret_key".to_owned(), sk.to_owned());
            }
            if let Some(st) = sub.get_str("session_token").filter(|s| !s.is_empty()) {
                secrets.insert("session_token".to_owned(), st.to_owned());
            }
            NotificationConfigBody::SesAccount(SesAccountConfig {
                region,
                role_arn,
                from_address,
                access_key_id,
                has_secret_key: secret_key.is_some(),
            })
        }
        "email_group" => {
            let sub = obj
                .get("email_group")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.email_group object is required".to_owned(),
                })?;
            let list = parse_string_list(sub, "email_group_id_list");
            NotificationConfigBody::EmailGroup(EmailGroupConfig {
                email_group_id_list: list,
            })
        }
        "email" => {
            let sub = obj
                .get("email")
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "config.email object is required".to_owned(),
                })?;
            let email_account_id = require_str(sub, "email_account_id", "email")?;
            let email_group_id_list = parse_string_list(sub, "email_group_id_list");
            let recipient_list = parse_string_list(sub, "recipient_list");
            NotificationConfigBody::Email(EmailConfig {
                email_account_id,
                email_group_id_list,
                recipient_list,
            })
        }
        "sns" => {
            let sub = obj.get("sns").ok_or_else(|| QuorixError::IllegalArgument {
                reason: "config.sns object is required".to_owned(),
            })?;
            let topic_arn = require_str(sub, "topic_arn", "sns")?;
            let region = require_str(sub, "region", "sns")?;
            let role_arn = require_str(sub, "role_arn", "sns")?;
            let endpoint_url = sub.get_str("endpoint_url").map(str::to_owned);
            let access_key_id = sub.get_str("access_key_id").map(str::to_owned);
            let secret_key = sub.get_str("secret_key").filter(|s| !s.is_empty());
            if let Some(sk) = secret_key {
                secrets.insert("secret_key".to_owned(), sk.to_owned());
            }
            if let Some(st) = sub.get_str("session_token").filter(|s| !s.is_empty()) {
                secrets.insert("session_token".to_owned(), st.to_owned());
            }
            NotificationConfigBody::Sns(SnsConfig {
                topic_arn,
                region,
                role_arn,
                endpoint_url,
                access_key_id,
                has_secret_key: secret_key.is_some(),
            })
        }
        other => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("unsupported notification config_type [{other}]"),
            });
        }
    };

    Ok((name, description, is_enabled, body, secrets))
}

fn require_str(obj: &NotifyJson, field: &str, section: &str) -> QuorixResult<String> {
    obj.get_str(field)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("config.{section}.{field} is required"),
        })
}

fn parse_string_list(obj: &NotifyJson, field: &str) -> Vec<String> {
    obj.get(field)
        .and_then(NotifyJson::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(NotifyJson::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}
