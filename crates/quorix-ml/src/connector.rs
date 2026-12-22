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

/// Helper to extract a vector of `f32` embedding vectors from a JSONPath result.
#[must_use]
pub fn extract_embeddings(value: &Value) -> Option<Vec<Vec<f32>>> {
    let arr = value.as_array()?;
    if arr.is_empty() {
        return Some(Vec::new());
    }
    if arr[0].is_number() {
        let single = arr
            .iter()
            .map(|v| v.as_f64().map(|f| f as f32))
            .collect::<Option<Vec<f32>>>()?;
        return Some(vec![single]);
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let vec_f32 = item
            .as_array()?
            .iter()
            .map(|v| v.as_f64().map(|f| f as f32))
            .collect::<Option<Vec<f32>>>()?;
        out.push(vec_f32);
    }
    Some(out)
}

/// Helper to extract rerank scores from a JSONPath array result.
#[must_use]
pub fn extract_rerank_scores(value: &Value) -> Option<Vec<f64>> {
    value.as_array()?.iter().map(Value::as_f64).collect()
}

/// Helper to extract sparse term weights (`token -> weight`) from a JSON object result.
#[must_use]
pub fn extract_sparse_weights(value: &Value) -> Option<BTreeMap<String, f32>> {
    let obj = value.as_object()?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let weight = v.as_f64()? as f32;
        out.insert(k.clone(), weight);
    }
    Some(out)
}
