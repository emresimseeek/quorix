//! OpenSearch Dashboards 3.10 Multi-Tenancy resolver and index isolator.
//!
//! Maps the `securitytenant` HTTP header and a user's [`TenantPermission`] grants to an
//! isolated physical saved-object index (e.g., `.kibana`, `.kibana_<hash>_<name>`) while
//! enforcing `ReadOnly` vs `ReadWrite` vs `403 Forbidden` fail-closed semantics.

use std::fmt;

use quorix_common::{OpenSearchErrorBody, OpenSearchErrorEnvelope, RootCause};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::freshness::SECURITY_EXCEPTION_TYPE;
use crate::rbac::{
    SECURITY_FORBIDDEN_STATUS, TenantPermission, UserIdentity, security_wildcard_match,
};

/// HTTP header used by OpenSearch Dashboards to select the active tenant.
pub const SECURITY_TENANT_HEADER: &str = "securitytenant";

/// Canonical OpenSearch Dashboards global tenant identifier.
pub const GLOBAL_TENANT_NAME: &str = "global_tenant";

/// Canonical OpenSearch Dashboards private (per-user) tenant identifier.
pub const PRIVATE_TENANT_NAME: &str = "__user__";

/// Logical Dashboards tenant classification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TenantKind {
    /// Shared global tenant (`""` or `"global"` / `"global_tenant"`).
    Global,
    /// Per-user private tenant (`"__user__"`).
    Private,
    /// Named custom tenant shared across authorized roles.
    Custom(String),
}

impl TenantKind {
    /// Returns the canonical name used for permission matching and diagnostics.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        match self {
            Self::Global => GLOBAL_TENANT_NAME,
            Self::Private => PRIVATE_TENANT_NAME,
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// Effective access level granted to a principal for a resolved tenant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TenantAccessLevel {
    /// No access (`403 Forbidden`).
    None,
    /// Read-only access (writes rejected with `403 Forbidden`).
    ReadOnly,
    /// Full read and write access.
    ReadWrite,
}

/// Errors emitted when tenant resolution or authorization fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TenantAccessError {
    /// Principal has no permission for the requested tenant.
    Forbidden { tenant: String, reason: String },
    /// Principal attempted a write against a read-only tenant.
    ReadOnly { tenant: String },
    /// Tenant header contained an invalid or unsafe tenant name.
    InvalidTenantName(String),
}

impl TenantAccessError {
    /// Returns the HTTP status code (`403`).
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        SECURITY_FORBIDDEN_STATUS
    }

    /// Converts this error into an OpenSearch-compatible error envelope.
    #[must_use]
    pub fn to_opensearch_envelope(&self) -> OpenSearchErrorEnvelope {
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new(SECURITY_EXCEPTION_TYPE, self.to_string()),
                None,
            ),
            status: self.status_code(),
        }
    }
}

impl fmt::Display for TenantAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forbidden { tenant, reason } => {
                write!(f, "Access to tenant '{tenant}' forbidden: {reason}")
            }
            Self::ReadOnly { tenant } => {
                write!(f, "Write rejected: tenant '{tenant}' is read-only")
            }
            Self::InvalidTenantName(name) => write!(f, "Invalid tenant name '{name}'"),
        }
    }
}

impl std::error::Error for TenantAccessError {}

/// Fully resolved tenant context for a single request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTenant {
    /// Logical tenant classification.
    pub kind: TenantKind,
    /// Canonical tenant identifier.
    pub canonical_name: String,
    /// Username used when computing `Private` physical index names.
    pub username: String,
    /// Effective access level granted for this request.
    pub access: TenantAccessLevel,
}

impl ResolvedTenant {
    /// Maps a logical saved-object index (e.g., `".kibana"`, `".opensearch-dashboards"`)
    /// to its isolated physical tenant index name.
    #[must_use]
    pub fn physical_index(&self, logical_index: &str) -> String {
        resolve_physical_tenant_index(logical_index, &self.kind, &self.username)
    }

    /// Returns `Ok(())` if read access is permitted (`ReadOnly` or `ReadWrite`).
    pub fn authorize_read(&self) -> Result<(), TenantAccessError> {
        if self.access >= TenantAccessLevel::ReadOnly {
            Ok(())
        } else {
            Err(TenantAccessError::Forbidden {
                tenant: self.canonical_name.clone(),
                reason: "missing tenant read permission".to_string(),
            })
        }
    }

    /// Returns `Ok(())` if write access is permitted (`ReadWrite`).
    pub fn authorize_write(&self) -> Result<(), TenantAccessError> {
        match self.access {
            TenantAccessLevel::ReadWrite => Ok(()),
            TenantAccessLevel::ReadOnly => Err(TenantAccessError::ReadOnly {
                tenant: self.canonical_name.clone(),
            }),
            TenantAccessLevel::None => Err(TenantAccessError::Forbidden {
                tenant: self.canonical_name.clone(),
                reason: "missing tenant write permission".to_string(),
            }),
        }
    }
}

/// Deterministic resolver for OpenSearch Dashboards multi-tenancy headers and permissions.
#[derive(Debug, Clone, Default)]
pub struct MultiTenancyResolver {
    /// Whether the private (`__user__`) tenant is enabled.
    pub enable_private_tenant: bool,
}

impl MultiTenancyResolver {
    /// Creates a [`MultiTenancyResolver`] with the private tenant enabled by default.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enable_private_tenant: true,
        }
    }

    /// Parses the `securitytenant` header into a [`TenantKind`].
    pub fn parse_tenant_header(header: Option<&str>) -> Result<TenantKind, TenantAccessError> {
        let Some(raw) = header.map(str::trim) else {
            return Ok(TenantKind::Global);
        };
        if raw.is_empty()
            || raw.eq_ignore_ascii_case("global")
            || raw.eq_ignore_ascii_case(GLOBAL_TENANT_NAME)
        {
            return Ok(TenantKind::Global);
        }
        if raw == PRIVATE_TENANT_NAME {
            return Ok(TenantKind::Private);
        }
        validate_custom_tenant_name(raw)?;
        Ok(TenantKind::Custom(raw.to_string()))
    }

    /// Resolves the requested tenant header against the user's effective [`TenantPermission`]s.
    ///
    /// Fails closed with [`TenantAccessError::Forbidden`] (`403`) if no permission grants access.
    pub fn resolve(
        &self,
        security_tenant_header: Option<&str>,
        user: &UserIdentity,
        tenant_permissions: &[TenantPermission],
    ) -> Result<ResolvedTenant, TenantAccessError> {
        let kind = Self::parse_tenant_header(security_tenant_header)?;

        if matches!(kind, TenantKind::Private) && !self.enable_private_tenant {
            return Err(TenantAccessError::Forbidden {
                tenant: PRIVATE_TENANT_NAME.to_string(),
                reason: "private tenant is disabled".to_string(),
            });
        }

        let access = evaluate_tenant_access(&kind, user, tenant_permissions);
        if access == TenantAccessLevel::None {
            return Err(TenantAccessError::Forbidden {
                tenant: kind.canonical_name().to_string(),
                reason: format!("user '{}' lacks permission for tenant", user.username),
            });
        }

        Ok(ResolvedTenant {
            canonical_name: kind.canonical_name().to_string(),
            kind,
            username: user.username.clone(),
            access,
        })
    }

    /// Convenience helper enforcing write permission on the resolved tenant (`403` if read-only).
    pub fn authorize_write(&self, resolved: &ResolvedTenant) -> Result<(), TenantAccessError> {
        resolved.authorize_write()
    }

    /// Convenience helper enforcing read permission on the resolved tenant.
    pub fn authorize_read(&self, resolved: &ResolvedTenant) -> Result<(), TenantAccessError> {
        resolved.authorize_read()
    }
}

/// Maps a logical saved-object index deterministically to an isolated physical tenant index name.
///
/// - `Global` -> `<logical_index>` (e.g., `.kibana`)
/// - `Private` -> `<logical_index>_<xxh3_hex>_<sanitized_username>`
/// - `Custom(name)` -> `<logical_index>_<xxh3_hex>_<sanitized_name>`
#[must_use]
pub fn resolve_physical_tenant_index(
    logical_index: &str,
    kind: &TenantKind,
    username: &str,
) -> String {
    let base = logical_index.trim();
    match kind {
        TenantKind::Global => base.to_string(),
        TenantKind::Private => {
            let hash = xxh3_64(username.as_bytes());
            let sanitized = sanitize_tenant_segment(username);
            format!("{base}_{hash:016x}_{sanitized}")
        }
        TenantKind::Custom(name) => {
            let hash = xxh3_64(name.as_bytes());
            let sanitized = sanitize_tenant_segment(name);
            format!("{base}_{hash:016x}_{sanitized}")
        }
    }
}

fn evaluate_tenant_access(
    kind: &TenantKind,
    user: &UserIdentity,
    tenant_permissions: &[TenantPermission],
) -> TenantAccessLevel {
    let mut best = TenantAccessLevel::None;

    for perm in tenant_permissions {
        let matches = perm.tenant_patterns.iter().any(|pattern| match kind {
            TenantKind::Global => {
                security_wildcard_match(pattern, GLOBAL_TENANT_NAME)
                    || security_wildcard_match(pattern, "global")
            }
            TenantKind::Private => {
                security_wildcard_match(pattern, PRIVATE_TENANT_NAME)
                    || security_wildcard_match(pattern, &user.username)
            }
            TenantKind::Custom(name) => security_wildcard_match(pattern, name),
        });
        if !matches {
            continue;
        }
        for action in &perm.allowed_actions {
            let level = classify_tenant_action(action);
            if level > best {
                best = level;
            }
            if best == TenantAccessLevel::ReadWrite {
                return best;
            }
        }
    }

    best
}

fn classify_tenant_action(action: &str) -> TenantAccessLevel {
    match action.trim() {
        "kibana_all_write" | "indices:data/write/*" | "*" => TenantAccessLevel::ReadWrite,
        "kibana_all_read" | "kibana_read_only" | "indices:data/read/*" => {
            TenantAccessLevel::ReadOnly
        }
        _ => TenantAccessLevel::None,
    }
}

fn validate_custom_tenant_name(name: &str) -> Result<(), TenantAccessError> {
    if name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(TenantAccessError::InvalidTenantName(name.to_string()));
    }
    Ok(())
}

fn sanitize_tenant_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tenant".to_string()
    } else {
        out
    }
}
