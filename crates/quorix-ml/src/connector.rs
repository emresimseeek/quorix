//! ML Commons connector blueprint model, parameter/credential templating, and JSONPath extraction.

use std::collections::BTreeMap;
use std::fmt;

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::credentials::{
    AeadAlgorithm, ConnectorCredentials, CredentialMetadataView, EncryptedCredentialStore,
    KeyEncryptionProvider, NodeRoleSet, SecretRoleScope,
};

/// Wire protocol used by a remote ML/LLM connector.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConnectorProtocol {
    /// Standard HTTP(S) REST connector (Bearer / API key / custom headers).
    #[default]
    Http,
    /// AWS Signature Version 4 signed HTTP(S) connector (Bedrock, SageMaker, etc.).
    AwsSigV4 {
        /// AWS service name (e.g. `"bedrock"` or `"sagemaker"`).
        service: String,
        /// AWS region (e.g. `"us-east-1"`).
        region: String,
    },
}

/// Logical action kind exposed by a connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionType {
    /// Single-request inference (`_predict`).
    #[default]
    Predict,
    /// Batched inference (`_batch_predict`).
    BatchPredict,
    /// Generic tool/agent execution (`_execute`).
    Execute,
}

/// Supported HTTP methods for connector actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum HttpMethod {
    /// HTTP `GET`.
    Get,
    /// HTTP `POST`.
    #[default]
    Post,
    /// HTTP `PUT`.
    Put,
}

impl HttpMethod {
    /// Returns the uppercase HTTP method token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
        }
    }
}

/// Single HTTP action definition inside a connector blueprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorAction {
    /// Logical action type (`predict`, `batch_predict`, `execute`).
    pub action_type: ActionType,
    /// HTTP method (`GET`, `POST`, `PUT`).
    pub method: HttpMethod,
    /// Target URL template (supports `${parameters.*}` and `${credential.*}`).
    pub url: String,
    /// Outbound HTTP headers (values support `${parameters.*}` and `${credential.*}`).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Optional request body template (supports `${parameters.*}` and `${credential.*}`).
    #[serde(default)]
    pub request_body: Option<String>,
    /// Optional pre-process JSONPath expression applied to caller input before templating.
    #[serde(default)]
    pub pre_process_function: Option<String>,
    /// Optional post-process JSONPath expression applied to the JSON response body.
    #[serde(default)]
    pub post_process_function: Option<String>,
}

/// Retry backoff strategy matching OpenSearch `RetryBackoffPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryBackoffPolicy {
    /// Fixed delay equal to `retry_backoff_millis`.
    #[default]
    Constant,
    /// Exponential backoff with equal jitter capped at `retry_timeout_seconds`.
    ExponentialEqualJitter,
    /// Exponential backoff with full jitter capped at `i32::MAX` milliseconds.
    ExponentialFullJitter,
}

impl RetryBackoffPolicy {
    /// Returns the lowercase wire name used in OpenSearch responses.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::ExponentialEqualJitter => "exponential_equal_jitter",
            Self::ExponentialFullJitter => "exponential_full_jitter",
        }
    }

    /// Parses a policy name case-insensitively, matching OpenSearch `RetryBackoffPolicy.from`.
    pub fn parse_str(value: &str) -> QuorixResult<Self> {
        match value.to_ascii_uppercase().as_str() {
            "CONSTANT" => Ok(Self::Constant),
            "EXPONENTIAL_EQUAL_JITTER" => Ok(Self::ExponentialEqualJitter),
            "EXPONENTIAL_FULL_JITTER" => Ok(Self::ExponentialFullJitter),
            _ => Err(QuorixError::IllegalArgument {
                reason: "Unsupported retry backoff policy".to_owned(),
            }),
        }
    }
}

/// Default `client_config.max_connection` in OpenSearch 3.10.1.
pub const DEFAULT_MAX_CONNECTION: i32 = 30;
/// Default `client_config.connection_timeout` (seconds) in OpenSearch 3.10.1.
pub const DEFAULT_CONNECTION_TIMEOUT_SECS: i32 = 30;
/// Default `client_config.read_timeout` (seconds) in OpenSearch 3.10.1.
pub const DEFAULT_READ_TIMEOUT_SECS: i32 = 30;
/// Default `client_config.retry_backoff_millis` in OpenSearch 3.10.1.
pub const DEFAULT_RETRY_BACKOFF_MILLIS: i32 = 200;
/// Default `client_config.retry_timeout_seconds` in OpenSearch 3.10.1.
pub const DEFAULT_RETRY_TIMEOUT_SECONDS: i32 = 30;
/// Default `client_config.max_retry_times` in OpenSearch 3.10.1 (`0` means one attempt total).
pub const DEFAULT_MAX_RETRY_TIMES: i32 = 0;
/// Default `client_config.retry_backoff_policy` in OpenSearch 3.10.1.
pub const DEFAULT_RETRY_BACKOFF_POLICY: RetryBackoffPolicy = RetryBackoffPolicy::Constant;
/// Default `client_config.skip_ssl_verification` in OpenSearch 3.10.1.
pub const DEFAULT_SKIP_SSL_VERIFICATION: bool = false;
/// Default `client_config.mutual_tls_enabled` in OpenSearch 3.10.1.
pub const DEFAULT_MUTUAL_TLS_ENABLED: bool = false;

const fn default_max_connection() -> i32 {
    DEFAULT_MAX_CONNECTION
}

const fn default_connection_timeout() -> i32 {
    DEFAULT_CONNECTION_TIMEOUT_SECS
}

const fn default_read_timeout() -> i32 {
    DEFAULT_READ_TIMEOUT_SECS
}

const fn default_retry_backoff_millis() -> i32 {
    DEFAULT_RETRY_BACKOFF_MILLIS
}

const fn default_retry_timeout_seconds() -> i32 {
    DEFAULT_RETRY_TIMEOUT_SECONDS
}

const fn default_max_retry_times() -> i32 {
    DEFAULT_MAX_RETRY_TIMES
}

/// Per-connector HTTP client, timeout, retry, and TLS configuration matching OpenSearch 3.10.1
/// `ConnectorClientConfig`.
///
/// Field declaration order matches OpenSearch's `toXContent` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorClientConfig {
    /// Maximum concurrent outbound requests for this connector (still bounded by node limit).
    #[serde(default = "default_max_connection")]
    pub max_connection: i32,
    /// Connect and TLS handshake timeout in seconds.
    #[serde(default = "default_connection_timeout")]
    pub connection_timeout: i32,
    /// Response read timeout in seconds.
    #[serde(default = "default_read_timeout")]
    pub read_timeout: i32,
    /// Initial retry backoff delay in milliseconds.
    #[serde(default = "default_retry_backoff_millis")]
    pub retry_backoff_millis: i32,
    /// Overall retry timeout budget in seconds from the start of the call.
    #[serde(default = "default_retry_timeout_seconds")]
    pub retry_timeout_seconds: i32,
    /// Maximum retries after the first attempt (`0` = no retries, `-1` = retry until timeout).
    #[serde(default = "default_max_retry_times")]
    pub max_retry_times: i32,
    /// Backoff delay strategy for retries.
    #[serde(default)]
    pub retry_backoff_policy: RetryBackoffPolicy,
    /// Whether TLS certificate verification is disabled for this connector only.
    #[serde(default)]
    pub skip_ssl_verification: bool,
    /// Whether mutual TLS is enabled (unsupported; setting `true` is rejected with HTTP 400).
    #[serde(default)]
    pub mutual_tls_enabled: bool,
    /// Client keystore type (unsupported; non-null values are rejected with HTTP 400).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keystore_type: Option<String>,
}

impl Default for ConnectorClientConfig {
    fn default() -> Self {
        Self {
            max_connection: DEFAULT_MAX_CONNECTION,
            connection_timeout: DEFAULT_CONNECTION_TIMEOUT_SECS,
            read_timeout: DEFAULT_READ_TIMEOUT_SECS,
            retry_backoff_millis: DEFAULT_RETRY_BACKOFF_MILLIS,
            retry_timeout_seconds: DEFAULT_RETRY_TIMEOUT_SECONDS,
            max_retry_times: DEFAULT_MAX_RETRY_TIMES,
            retry_backoff_policy: DEFAULT_RETRY_BACKOFF_POLICY,
            skip_ssl_verification: DEFAULT_SKIP_SSL_VERIFICATION,
            mutual_tls_enabled: DEFAULT_MUTUAL_TLS_ENABLED,
            keystore_type: None,
        }
    }
}

impl ConnectorClientConfig {
    /// Parses a REST `client_config` JSON value with OpenSearch 3.10.1 defaults and validation.
    pub fn parse_value(value: &Value) -> QuorixResult<Self> {
        let Some(map) = value.as_object() else {
            let token = match value {
                Value::Null => "VALUE_NULL",
                Value::Bool(_) => "VALUE_BOOLEAN",
                Value::Number(_) => "VALUE_NUMBER",
                Value::String(_) => "VALUE_STRING",
                Value::Array(_) => "START_ARRAY",
                Value::Object(_) => "START_OBJECT",
            };
            return Err(QuorixError::Typed {
                status: 400,
                error_type: "parsing_exception".to_owned(),
                reason: format!(
                    "Failed to parse object: expecting token of type [START_OBJECT] but found [{token}]"
                ),
                caused_by: None,
            });
        };

        let mut cfg = Self::default();
        for (field, raw) in map {
            match field.as_str() {
                "max_connection" => cfg.max_connection = parse_client_i32(field, raw)?,
                "connection_timeout" => cfg.connection_timeout = parse_client_i32(field, raw)?,
                "read_timeout" => cfg.read_timeout = parse_client_i32(field, raw)?,
                "retry_backoff_millis" => cfg.retry_backoff_millis = parse_client_i32(field, raw)?,
                "retry_timeout_seconds" => {
                    cfg.retry_timeout_seconds = parse_client_i32(field, raw)?;
                }
                "max_retry_times" => cfg.max_retry_times = parse_client_i32(field, raw)?,
                "retry_backoff_policy" => {
                    let text = raw.as_str().ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "Unsupported retry backoff policy".to_owned(),
                    })?;
                    cfg.retry_backoff_policy = RetryBackoffPolicy::parse_str(text)?;
                }
                "skip_ssl_verification" => cfg.skip_ssl_verification = parse_client_bool(raw)?,
                "mutual_tls_enabled" => cfg.mutual_tls_enabled = parse_client_bool(raw)?,
                "keystore_type" => match raw {
                    Value::Null => cfg.keystore_type = None,
                    Value::String(s) => cfg.keystore_type = Some(s.clone()),
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "client_config.keystore_type must be a string or null, found [{other}]"
                            ),
                        });
                    }
                },
                _ => {
                    // Match OpenSearch ConnectorClientConfig.parse(): skip unknown fields.
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates supported options and numeric bounds for this client configuration.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.mutual_tls_enabled {
            return Err(QuorixError::IllegalArgument {
                reason: "client_config.mutual_tls_enabled is not supported".to_owned(),
            });
        }
        if self.keystore_type.is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "client_config.keystore_type is not supported because mutual TLS is not supported"
                    .to_owned(),
            });
        }
        if self.max_connection < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.max_connection must be >= 1, got {}",
                    self.max_connection
                ),
            });
        }
        if self.connection_timeout < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.connection_timeout must be >= 1, got {}",
                    self.connection_timeout
                ),
            });
        }
        if self.read_timeout < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.read_timeout must be >= 1, got {}",
                    self.read_timeout
                ),
            });
        }
        if self.retry_backoff_millis < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.retry_backoff_millis must be >= 1, got {}",
                    self.retry_backoff_millis
                ),
            });
        }
        if self.retry_timeout_seconds < 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.retry_timeout_seconds must be >= 0, got {}",
                    self.retry_timeout_seconds
                ),
            });
        }
        if self.max_retry_times < -1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "client_config.max_retry_times must be >= -1, got {}",
                    self.max_retry_times
                ),
            });
        }
        Ok(())
    }
}

fn parse_client_i32(field: &str, raw: &Value) -> QuorixResult<i32> {
    match raw {
        Value::Number(n) => n
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("Failed to parse value [{raw}] for client_config.{field}"),
            }),
        Value::String(s) => s.parse::<i32>().map_err(|_| QuorixError::Typed {
            status: 400,
            error_type: "number_format_exception".to_owned(),
            reason: format!("For input string: \"{s}\""),
            caused_by: None,
        }),
        other => Err(QuorixError::IllegalArgument {
            reason: format!("Failed to parse value [{other}] for client_config.{field}"),
        }),
    }
}

fn parse_client_bool(raw: &Value) -> QuorixResult<bool> {
    match raw {
        Value::Bool(b) => Ok(*b),
        Value::String(s) if s == "true" => Ok(true),
        Value::String(s) if s == "false" => Ok(false),
        Value::String(s) => Err(QuorixError::IllegalArgument {
            reason: format!("Failed to parse value [{s}] as only [true] or [false] are allowed."),
        }),
        other => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed."
            ),
        }),
    }
}

/// Non-secret configuration defining a remote ML/LLM connector blueprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorConfig {
    /// Human-readable connector name.
    pub name: String,
    /// Optional connector description.
    #[serde(default)]
    pub description: Option<String>,
    /// Blueprint version string (e.g. `"1"`).
    #[serde(default = "default_version")]
    pub version: String,
    /// Transport protocol (`http` or `aws_sig_v4`).
    #[serde(default)]
    pub protocol: ConnectorProtocol,
    /// Default parameters injected into URL, header, and body templates.
    #[serde(default)]
    pub parameters: BTreeMap<String, Value>,
    /// Actions supported by this connector.
    pub actions: Vec<ConnectorAction>,
    /// Optional HTTP client, timeout, retry, and TLS configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_config: Option<ConnectorClientConfig>,
}

fn default_version() -> String {
    "1".to_owned()
}

impl ConnectorConfig {
    /// Validates basic structural invariants for this connector configuration.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "connector name must not be empty".to_owned(),
            });
        }
        if self.actions.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("connector [{}] must define at least one action", self.name),
            });
        }
        if let ConnectorProtocol::AwsSigV4 { service, region } = &self.protocol
            && (service.trim().is_empty() || region.trim().is_empty())
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "connector [{}] aws_sig_v4 protocol requires non-empty service and region",
                    self.name
                ),
            });
        }
        for action in &self.actions {
            if action.url.trim().is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("connector [{}] action URL must not be empty", self.name),
                });
            }
        }
        if let Some(ref cc) = self.client_config {
            cc.validate()?;
        }
        Ok(())
    }

    /// Finds the first action matching `action_type`.
    #[must_use]
    pub fn action(&self, action_type: ActionType) -> Option<&ConnectorAction> {
        self.actions.iter().find(|a| a.action_type == action_type)
    }
}

/// Registered remote ML/LLM connector combining blueprint configuration and envelope-encrypted
/// credentials.
///
/// [`fmt::Debug`] and [`Connector::to_view`] strictly redact all credential material.
#[derive(Clone)]
pub struct Connector {
    /// Unique connector identifier.
    pub id: String,
    /// Non-secret connector blueprint configuration.
    pub config: ConnectorConfig,
    /// Envelope-encrypted credential store (zero plaintext).
    pub credentials: EncryptedCredentialStore,
}

impl Connector {
    /// Creates a connector by encrypting `plaintext_credentials` into `quorix-raft` envelopes.
    pub fn create(
        id: impl Into<String>,
        config: ConnectorConfig,
        plaintext_credentials: &ConnectorCredentials,
        allowed_roles: SecretRoleScope,
        algorithm: AeadAlgorithm,
        version: u64,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<Self> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "connector id must not be empty".to_owned(),
            });
        }
        config.validate()?;
        let credentials = if plaintext_credentials.is_empty() {
            EncryptedCredentialStore::empty()
        } else {
            plaintext_credentials.seal(&id, allowed_roles, algorithm, version, kms)?
        };
        Ok(Self {
            id,
            config,
            credentials,
        })
    }

    /// Decrypts credentials transiently for an authorized `ml` / `ingest` caller.
    pub fn decrypt_credentials(
        &self,
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ConnectorCredentials> {
        self.credentials.decrypt_all(caller_roles, kms)
    }

    /// Returns a strictly redacted view safe for `GET /_plugins/_ml/connectors/{id}` responses.
    #[must_use]
    pub fn to_view(&self) -> ConnectorView {
        ConnectorView {
            id: self.id.clone(),
            name: self.config.name.clone(),
            description: self.config.description.clone(),
            version: self.config.version.clone(),
            protocol: self.config.protocol.clone(),
            parameters: self.config.parameters.clone(),
            actions: self.config.actions.clone(),
            client_config: self.config.client_config.clone(),
            credential: self.credentials.metadata_view(),
        }
    }
}

impl fmt::Debug for Connector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connector")
            .field("id", &self.id)
            .field("config", &self.config)
            .field("credentials", &self.credentials)
            .finish()
    }
}

/// Strictly redacted serialized representation returned by connector `GET` APIs.
///
/// Plaintext credentials can never be represented in this type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorView {
    /// Unique connector identifier.
    pub id: String,
    /// Human-readable connector name.
    pub name: String,
    /// Optional description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Blueprint version string.
    pub version: String,
    /// Wire protocol.
    pub protocol: ConnectorProtocol,
    /// Default parameters.
    pub parameters: BTreeMap<String, Value>,
    /// Configured actions.
    pub actions: Vec<ConnectorAction>,
    /// Optional HTTP client configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_config: Option<ConnectorClientConfig>,
    /// Redacted credential metadata only.
    pub credential: BTreeMap<String, CredentialMetadataView>,
}

/// Renders a template string replacing `${parameters.<path>}` and `${credential.<key>}`
/// placeholders with runtime values.
///
/// Missing parameter placeholders produce [`QuorixError::IllegalArgument`].
/// Missing credential placeholders produce [`QuorixError::Forbidden`] (without revealing any
/// secret names or values beyond the missing placeholder key).
pub fn render_template(
    template: &str,
    parameters: &BTreeMap<String, Value>,
    credentials: &ConnectorCredentials,
) -> QuorixResult<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;

    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            return Err(QuorixError::IllegalArgument {
                reason: "unterminated template placeholder '${' in connector template".to_owned(),
            });
        };
        let token = after_open[..end].trim();
        if let Some(param_path) = token.strip_prefix("parameters.") {
            let val = lookup_parameter_path(parameters, param_path).ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: format!("missing required connector parameter [{param_path}]"),
                }
            })?;
            match val {
                Value::String(s) => out.push_str(s),
                other => out.push_str(&other.to_string()),
            }
        } else if let Some(cred_key) = token.strip_prefix("credential.") {
            let secret = credentials
                .get(cred_key)
                .ok_or_else(|| QuorixError::Forbidden {
                    reason: format!("missing required connector credential [{cred_key}]"),
                })?;
            out.push_str(secret);
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported template placeholder [${{{token}}}]; expected parameters.* or credential.*"
                ),
            });
        }
        rest = &after_open[end + 1..];
    }

    out.push_str(rest);
    Ok(out)
}

/// Renders a JSON `request_body` template, JSON-escaping string values inserted inside double
/// quotes so quotes, backslashes, and newlines in user documents cannot break the JSON payload.
pub fn render_json_body_template(
    template: &str,
    parameters: &BTreeMap<String, Value>,
    credentials: &ConnectorCredentials,
) -> QuorixResult<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    let mut in_quotes = false;

    while let Some(start) = rest.find("${") {
        let prefix = &rest[..start];
        update_json_quote_state(prefix, &mut in_quotes);
        out.push_str(prefix);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            return Err(QuorixError::IllegalArgument {
                reason: "unterminated template placeholder '${' in connector template".to_owned(),
            });
        };
        let token = after_open[..end].trim();
        if let Some(param_path) = token.strip_prefix("parameters.") {
            let val = lookup_parameter_path(parameters, param_path).ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: format!("missing required connector parameter [{param_path}]"),
                }
            })?;
            match (val, in_quotes) {
                (Value::String(s), true) => push_json_escaped(&mut out, s),
                (Value::String(s), false) => out.push_str(s),
                (other, true) => push_json_escaped(&mut out, &other.to_string()),
                (other, false) => out.push_str(&other.to_string()),
            }
        } else if let Some(cred_key) = token.strip_prefix("credential.") {
            let secret = credentials
                .get(cred_key)
                .ok_or_else(|| QuorixError::Forbidden {
                    reason: format!("missing required connector credential [{cred_key}]"),
                })?;
            if in_quotes {
                push_json_escaped(&mut out, secret);
            } else {
                out.push_str(secret);
            }
        } else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported template placeholder [${{{token}}}]; expected parameters.* or credential.*"
                ),
            });
        }
        rest = &after_open[end + 1..];
    }

    out.push_str(rest);
    Ok(out)
}

fn update_json_quote_state(segment: &str, in_quotes: &mut bool) {
    let mut escaped = false;
    for b in segment.bytes() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' {
            escaped = *in_quotes;
        } else if b == b'"' {
            *in_quotes = !*in_quotes;
        }
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    if let Ok(encoded) = serde_json::to_string(s)
        && encoded.len() >= 2
    {
        out.push_str(&encoded[1..encoded.len() - 1]);
    }
}

fn lookup_parameter_path<'a>(
    parameters: &'a BTreeMap<String, Value>,
    path: &str,
) -> Option<&'a Value> {
    let mut segments = path.split('.');
    let first = segments.next()?;
    let mut current = parameters.get(first)?;
    for seg in segments {
        current = current.as_object()?.get(seg)?;
    }
    Some(current)
}

/// Evaluates a lightweight JSONPath-style expression against a JSON [`Value`].
///
/// Supports:
/// - Root prefix `$` (optional leading `$.`).
/// - Dot-separated object keys: `$.choices[0].message.content`.
/// - Array indexing: `[0]`, `[1]`, etc.
/// - Array wildcard projection: `[*]`, e.g. `$.data[*].embedding` or `$.results[*].relevance_score`.
#[must_use]
pub fn extract_jsonpath(root: &Value, expr: &str) -> Option<Value> {
    let trimmed = expr.trim();
    let path = trimmed
        .strip_prefix("$.")
        .or_else(|| trimmed.strip_prefix('$'))
        .unwrap_or(trimmed);
    if path.is_empty() {
        return Some(root.clone());
    }

    let segments = parse_jsonpath_segments(path)?;
    eval_segments(root, &segments)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PathSegment<'a> {
    Key(&'a str),
    Index(usize),
    Wildcard,
}

fn parse_jsonpath_segments(path: &str) -> Option<Vec<PathSegment<'_>>> {
    let mut segments = Vec::new();
    let mut bytes = path.as_bytes();
    let mut offset = 0usize;

    while !bytes.is_empty() {
        if bytes[0] == b'.' {
            bytes = &bytes[1..];
            offset += 1;
            continue;
        }
        if bytes[0] == b'[' {
            let close = path[offset..].find(']')?;
            let inside = &path[offset + 1..offset + close];
            if inside == "*" {
                segments.push(PathSegment::Wildcard);
            } else {
                let idx = inside.parse::<usize>().ok()?;
                segments.push(PathSegment::Index(idx));
            }
            let advance = close + 1;
            bytes = &bytes[advance..];
            offset += advance;
            continue;
        }
        let end = path[offset..]
            .find(['.', '['])
            .unwrap_or(path.len() - offset);
        let key = &path[offset..offset + end];
        if !key.is_empty() {
            segments.push(PathSegment::Key(key));
        }
        bytes = &bytes[end..];
        offset += end;
    }

    Some(segments)
}

fn eval_segments(current: &Value, segments: &[PathSegment<'_>]) -> Option<Value> {
    let Some((first, rest)) = segments.split_first() else {
        return Some(current.clone());
    };
    match first {
        PathSegment::Key(key) => {
            let next = current.as_object()?.get(*key)?;
            eval_segments(next, rest)
        }
        PathSegment::Index(idx) => {
            let next = current.as_array()?.get(*idx)?;
            eval_segments(next, rest)
        }
        PathSegment::Wildcard => {
            let arr = current.as_array()?;
            let mut projected = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(val) = eval_segments(item, rest) {
                    projected.push(val);
                }
            }
            if projected.is_empty() && !arr.is_empty() {
                None
            } else {
                Some(Value::Array(projected))
            }
        }
    }
}

/// Helper to extract a vector of `f32` embedding vectors from raw arrays, provider envelopes
/// (`embeddings`, `embedding`, `data`), or OpenSearch `TensorData` / `inference_results`.
#[must_use]
pub fn extract_embeddings(value: &Value) -> Option<Vec<Vec<f32>>> {
    if let Some(arr) = value.as_array() {
        if arr.is_empty() {
            return Some(Vec::new());
        }
        if arr[0].is_number() {
            let single = arr
                .iter()
                .map(|v| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
                .collect::<Option<Vec<f32>>>()?;
            return Some(vec![single]);
        }
        let any_indexed = arr
            .iter()
            .any(|item| item.as_object().is_some_and(|o| o.contains_key("index")));
        if any_indexed {
            let mut seen = vec![false; arr.len()];
            let mut ordered: Vec<(usize, Vec<f32>)> = Vec::with_capacity(arr.len());
            for item in arr {
                let obj = item.as_object()?;
                let idx_u64 = obj.get("index").and_then(Value::as_u64)?;
                let idx = usize::try_from(idx_u64).ok()?;
                if idx >= arr.len() || seen[idx] {
                    return None;
                }
                seen[idx] = true;
                let emb = obj.get("embedding")?;
                let mut nested = extract_embeddings(emb)?;
                if nested.len() != 1 {
                    return None;
                }
                ordered.push((idx, nested.remove(0)));
            }
            ordered.sort_by_key(|(idx, _)| *idx);
            return Some(ordered.into_iter().map(|(_, vec)| vec).collect());
        }
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(obj) = item.as_object()
                && let Some(emb) = obj.get("embedding")
            {
                let mut nested = extract_embeddings(emb)?;
                out.append(&mut nested);
                continue;
            }
            let vec_f32 = item
                .as_array()?
                .iter()
                .map(|v| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
                .collect::<Option<Vec<f32>>>()?;
            out.push(vec_f32);
        }
        return Some(out);
    }
    let obj = value.as_object()?;
    if let Some(embs) = obj.get("embeddings") {
        return extract_embeddings(embs);
    }
    if let Some(emb) = obj.get("embedding") {
        return extract_embeddings(emb);
    }
    if let Some(data) = obj.get("data") {
        return extract_embeddings(data);
    }
    if let Some(results) = obj.get("inference_results").and_then(Value::as_array) {
        let mut out = Vec::new();
        for res in results {
            if let Some(outputs) = res.get("output").and_then(Value::as_array) {
                for output in outputs {
                    if let Some(mut v) = extract_embeddings(output) {
                        out.append(&mut v);
                    }
                }
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    None
}

/// Helper to extract rerank scores from a JSONPath array result or object envelope.
#[must_use]
pub fn extract_rerank_scores(value: &Value) -> Option<Vec<f64>> {
    if let Some(arr) = value.as_array() {
        return arr
            .iter()
            .map(|v| {
                v.as_f64()
                    .or_else(|| {
                        v.get("relevance_score")
                            .or_else(|| v.get("relevanceScore"))
                            .or_else(|| v.get("score"))
                            .and_then(Value::as_f64)
                    })
                    .filter(|s| s.is_finite() && (*s as f32).is_finite())
            })
            .collect();
    }
    let obj = value.as_object()?;
    if let Some(results) = obj.get("results") {
        return extract_rerank_scores(results);
    }
    if let Some(data) = obj.get("data") {
        return extract_rerank_scores(data);
    }
    if let Some(scores) = obj.get("scores") {
        return extract_rerank_scores(scores);
    }
    None
}

/// Helper to extract sparse term weights (`token -> weight`) from a JSON object result.
#[must_use]
pub fn extract_sparse_weights(value: &Value) -> Option<BTreeMap<String, f32>> {
    let obj = value.as_object()?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let weight = v.as_f64()? as f32;
        if !weight.is_finite() {
            return None;
        }
        out.insert(k.clone(), weight);
    }
    Some(out)
}

/// Helper to extract a batch of sparse term-weight maps from raw arrays, `{"responses": [...]}`,
/// `{"response": [...]}`, or OpenSearch `{"name": "response", "dataAsMap": {"response": [...]}}`.
#[must_use]
pub fn extract_sparse_weights_batch(value: &Value) -> Option<Vec<BTreeMap<String, f32>>> {
    if let Some(arr) = value.as_array() {
        return arr.iter().map(extract_sparse_weights).collect();
    }
    let obj = value.as_object()?;
    if let Some(data_as_map) = obj.get("dataAsMap").and_then(Value::as_object)
        && let Some(resp) = data_as_map.get("response")
    {
        return extract_sparse_weights_batch(resp);
    }
    if let Some(responses) = obj.get("responses") {
        return extract_sparse_weights_batch(responses);
    }
    if let Some(response) = obj.get("response") {
        return extract_sparse_weights_batch(response);
    }
    if let Some(results) = obj.get("inference_results").and_then(Value::as_array) {
        let mut out = Vec::new();
        for res in results {
            if let Some(outputs) = res.get("output").and_then(Value::as_array) {
                for output in outputs {
                    if let Some(mut v) = extract_sparse_weights_batch(output) {
                        out.append(&mut v);
                    }
                }
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    extract_sparse_weights(value).map(|single| vec![single])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_embeddings_orders_by_index_and_rejects_bad_indices() {
        let out_of_order = json!({
            "data": [
                { "index": 1, "embedding": [2.0, 2.0] },
                { "index": 0, "embedding": [1.0, 1.0] }
            ]
        });
        assert_eq!(
            extract_embeddings(&out_of_order),
            Some(vec![vec![1.0, 1.0], vec![2.0, 2.0]])
        );

        let dup = json!({
            "data": [
                { "index": 0, "embedding": [1.0] },
                { "index": 0, "embedding": [2.0] }
            ]
        });
        assert!(extract_embeddings(&dup).is_none());

        let oob = json!({
            "data": [
                { "index": 0, "embedding": [1.0] },
                { "index": 3, "embedding": [2.0] }
            ]
        });
        assert!(extract_embeddings(&oob).is_none());

        let mixed = json!({
            "data": [
                { "index": 1, "embedding": [1.0] },
                { "embedding": [2.0] }
            ]
        });
        assert!(extract_embeddings(&mixed).is_none());
    }

    #[test]
    fn extract_rerank_scores_rejects_f32_overflow() {
        let ok = json!({ "results": [{ "relevance_score": 0.75 }] });
        assert_eq!(extract_rerank_scores(&ok), Some(vec![0.75]));

        let overflow = json!({ "results": [{ "relevance_score": 1e40 }] });
        assert!(extract_rerank_scores(&overflow).is_none());
    }
}
