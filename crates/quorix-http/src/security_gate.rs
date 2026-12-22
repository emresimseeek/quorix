//! Global HTTP authentication and RBAC gate for enforced security mode.
//!
//! When [`HttpSecurityMode::Enforced`] is active, every routed REST request must present
//! verifiable credentials (`Authorization: Basic`, `ApiKey`, or `Bearer`). Client-supplied
//! identity headers such as `x-quorix-principal` are never trusted. Basic credentials are
//! verified against `SecurityConfigStore` internal-user password hashes
//! (`$2` bcrypt / PBKDF2 / Argon2id), and failures return `401 Unauthorized` with a
//! `WWW-Authenticate: Basic realm="Quorix"` challenge. Authenticated principals that lack the
//! required role receive `403 Forbidden`.

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::header::{AUTHORIZATION, HeaderMap, HeaderValue, WWW_AUTHENTICATE};
use hyper::{Response, StatusCode};
use quorix_common::{Principal, QuorixError, SecurityContext, Tenant};
use quorix_security::{
    SecurityConfigStore, base64_decode, sha256_hex, verify_dummy_password, verify_password,
};
use serde_json::Value;

use crate::server::{FullBytesBody, error_response};

/// `WWW-Authenticate` challenge emitted on all `401` responses in enforced mode.
pub const WWW_AUTHENTICATE_BASIC: &str = r#"Basic realm="Quorix""#;

/// Global HTTP security enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HttpSecurityMode {
    /// Dev/test default or explicit `DISABLE_SECURITY_PLUGIN=true`.
    #[default]
    Disabled,
    /// Security enabled (`plugins.security.disabled: false`): authenticate + authorize every
    /// REST request and build a request-scoped [`SecurityContext`].
    Enforced,
}

#[derive(Debug, Clone)]
struct TokenIdentity {
    username: String,
    roles: Vec<String>,
}

#[derive(Debug, Clone)]
struct ApiKeyEntry {
    secret_hash: String,
    identity: TokenIdentity,
}

/// Shared HTTP authentication/RBAC state attached to [`crate::server::QuorixHttpServer`].
#[derive(Debug, Clone, Default)]
pub struct HttpSecurityState {
    mode: HttpSecurityMode,
    store: Option<Arc<SecurityConfigStore>>,
    bearer_tokens: BTreeMap<String, TokenIdentity>,
    api_keys: BTreeMap<String, ApiKeyEntry>,
}

impl HttpSecurityState {
    /// Creates a disabled (dev/test) security state.
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Creates an enforced state backed by `store`.
    #[must_use]
    pub fn enforced(store: Arc<SecurityConfigStore>) -> Self {
        Self {
            mode: HttpSecurityMode::Enforced,
            store: Some(store),
            ..Self::default()
        }
    }

    /// Returns the configured mode.
    #[must_use]
    pub const fn mode(&self) -> HttpSecurityMode {
        self.mode
    }

    /// Replaces the security mode.
    pub fn set_mode(&mut self, mode: HttpSecurityMode) {
        self.mode = mode;
    }

    /// Attaches the backing [`SecurityConfigStore`].
    pub fn set_store(&mut self, store: Arc<SecurityConfigStore>) {
        self.store = Some(store);
    }

    /// Attaches `store` only when no store has been configured yet.
    pub fn ensure_store(&mut self, store: Arc<SecurityConfigStore>) {
        if self.store.is_none() {
            self.store = Some(store);
        }
    }

    /// Registers a static bearer token mapped to `(username, roles)`.
    pub fn add_bearer_token(
        &mut self,
        token: impl AsRef<str>,
        username: impl Into<String>,
        roles: Vec<String>,
    ) {
        self.bearer_tokens.insert(
            sha256_hex(token.as_ref().as_bytes()),
            TokenIdentity {
                username: username.into(),
                roles,
            },
        );
    }

    /// Registers a static API key (`Authorization: ApiKey base64(id:secret)`).
    pub fn add_api_key(
        &mut self,
        id: impl Into<String>,
        secret: &str,
        username: impl Into<String>,
        roles: Vec<String>,
    ) {
        self.api_keys.insert(
            id.into(),
            ApiKeyEntry {
                secret_hash: sha256_hex(secret.as_bytes()),
                identity: TokenIdentity {
                    username: username.into(),
                    roles,
                },
            },
        );
    }

    /// Authenticates `headers` and authorizes `operation_group`, returning the verified
    /// request-scoped [`SecurityContext`] or an HTTP `401`/`403` response.
    pub async fn authenticate_and_authorize(
        &self,
        headers: &HeaderMap,
        operation_group: &str,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        if self.mode != HttpSecurityMode::Enforced {
            return Ok(SecurityContext::unrestricted());
        }
        let auth = headers
            .get(AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let Some(auth) = auth else {
            return Err(unauthorized_response("missing authentication credentials"));
        };
        let Some((scheme, payload)) = auth.split_once(' ') else {
            return Err(unauthorized_response("malformed Authorization header"));
        };
        let context = if scheme.eq_ignore_ascii_case("basic") {
            self.authenticate_basic(payload.trim()).await?
        } else if scheme.eq_ignore_ascii_case("bearer") {
            self.authenticate_bearer(payload.trim())?
        } else if scheme.eq_ignore_ascii_case("apikey") || scheme.eq_ignore_ascii_case("api-key") {
            self.authenticate_api_key(payload.trim())?
        } else {
            return Err(unauthorized_response("unsupported authentication scheme"));
        };

        authorize_operation(operation_group, &context.principal).map_err(forbidden_response)?;
        Ok(context)
    }

    async fn authenticate_basic(
        &self,
        payload: &str,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        let decoded = base64_decode(payload)
            .map_err(|_| unauthorized_response("invalid Basic credentials encoding"))?;
        let text = String::from_utf8(decoded)
            .map_err(|_| unauthorized_response("invalid Basic credentials encoding"))?;
        let Some((username, password)) = text.split_once(':') else {
            return Err(unauthorized_response("malformed Basic credentials"));
        };
        if username.is_empty() {
            return Err(unauthorized_response("missing username"));
        }
        let Some(store) = self.store.as_ref() else {
            return Err(unauthorized_response(
                "security configuration store unavailable",
            ));
        };
        let raw_users = store.get_raw("internalusers");
        let user = raw_users.get(username).filter(|value| value.is_object());
        let stored_hash = user
            .and_then(|value| value.get("hash"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let password_owned = password.to_owned();
        let verified = tokio::task::spawn_blocking(move || match stored_hash {
            Some(hash) => verify_password(&password_owned, &hash).unwrap_or(false),
            None => {
                let _ = verify_dummy_password(&password_owned);
                false
            }
        })
        .await
        .unwrap_or(false);
        let Some(user) = user.filter(|_| verified) else {
            return Err(unauthorized_response("invalid username or password"));
        };

        let direct_roles = string_list(user.get("roles"));
        let backend_roles = string_list(user.get("backend_roles"));
        let mut roles = direct_roles;
        for role in &backend_roles {
            if !roles.contains(role) {
                roles.push(role.clone());
            }
        }
        let evaluated = store.evaluate_rbac_dls_for_principal(
            username,
            &backend_roles,
            "*",
            "indices:data/read/search",
        );
        if let Some(mapped) = evaluated.get("roles").and_then(Value::as_array) {
            for role in mapped.iter().filter_map(Value::as_str) {
                if !roles.iter().any(|existing| existing == role) {
                    roles.push(role.to_owned());
                }
            }
        }

        let mut principal = Principal::new(username)
            .with_roles(roles)
            .with_backend_roles(backend_roles);
        if let Some(attrs) = user.get("attributes").and_then(Value::as_object) {
            for (key, value) in attrs {
                let rendered = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
                principal.attributes.insert(key.clone(), rendered);
            }
        }
        let epoch = store.current_security_epoch();
        Ok(SecurityContext::new(principal, Tenant::Global, epoch))
    }

    fn authenticate_bearer(&self, token: &str) -> Result<SecurityContext, Response<FullBytesBody>> {
        if token.is_empty() {
            return Err(unauthorized_response("missing bearer token"));
        }
        let hash = sha256_hex(token.as_bytes());
        let Some(identity) = self.bearer_tokens.get(&hash) else {
            return Err(unauthorized_response("invalid bearer token"));
        };
        Ok(self.context_from_identity(identity))
    }

    fn authenticate_api_key(
        &self,
        token: &str,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        if token.is_empty() {
            return Err(unauthorized_response("missing API key"));
        }
        let parsed = base64_decode(token)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .and_then(|text| {
                let (id, secret) = text.split_once(':')?;
                Some((id.to_owned(), secret.to_owned()))
            });
        if let Some((id, secret)) = parsed
            && let Some(entry) = self.api_keys.get(&id)
        {
            if constant_time_eq(
                entry.secret_hash.as_bytes(),
                sha256_hex(secret.as_bytes()).as_bytes(),
            ) {
                return Ok(self.context_from_identity(&entry.identity));
            }
            return Err(unauthorized_response("invalid API key secret"));
        }
        let hash = sha256_hex(token.as_bytes());
        if let Some(identity) = self.bearer_tokens.get(&hash) {
            return Ok(self.context_from_identity(identity));
        }
        Err(unauthorized_response("invalid API key"))
    }

    fn context_from_identity(&self, identity: &TokenIdentity) -> SecurityContext {
        let epoch = self
            .store
            .as_ref()
            .map_or(0, |store| store.current_security_epoch());
        SecurityContext::new(
            Principal::new(identity.username.clone()).with_roles(identity.roles.clone()),
            Tenant::Global,
            epoch,
        )
    }
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn principal_roles_lower(principal: &Principal) -> Vec<String> {
    principal
        .roles
        .iter()
        .chain(principal.backend_roles.iter())
        .map(|role| role.trim().to_ascii_lowercase())
        .filter(|role| !role.is_empty())
        .collect()
}

/// Returns `true` when the principal holds an administrative role.
#[must_use]
pub fn is_cluster_admin(security: &SecurityContext) -> bool {
    principal_roles_lower(&security.principal)
        .iter()
        .any(|role| {
            matches!(
                role.as_str(),
                "admin" | "cluster_admin" | "all_access" | "cluster_admin_role"
            )
        })
}

/// Authorizes one routed operation against the authenticated principal's roles.
pub fn authorize_operation(operation_group: &str, principal: &Principal) -> Result<(), String> {
    let roles = principal_roles_lower(principal);
    let has_admin = roles
        .iter()
        .any(|role| matches!(role.as_str(), "admin" | "cluster_admin" | "all_access"));

    if operation_group.starts_with("security.") {
        let self_service = matches!(
            operation_group,
            "security.who_am_i"
                | "security.who_am_i_protected"
                | "security.get_account_details"
                | "security.change_password"
                | "security.authinfo"
                | "security.get_permissions_info"
                | "security.authtoken"
                | "security.generate_user_token"
                | "security.generate_user_token_legacy"
                | "security.generate_obo_token"
        );
        if self_service || has_admin {
            return Ok(());
        }
        return Err(format!(
            "no permissions for [{}] and User [name={}]",
            operation_group, principal.username
        ));
    }

    match operation_group {
        "observability.pprof_profile" | "observability.pprof_heap" => {
            let allowed = has_admin
                || roles.iter().any(|role| {
                    matches!(
                        role.as_str(),
                        "cluster:admin/quorix/debug/pprof" | "pprof_admin"
                    )
                });
            if allowed {
                Ok(())
            } else {
                Err(format!(
                    "no permissions for [cluster:admin/quorix/debug/pprof] and User [name={}]",
                    principal.username
                ))
            }
        }
        "observability.prometheus_metrics" => {
            let allowed = has_admin
                || roles.iter().any(|role| {
                    matches!(
                        role.as_str(),
                        "cluster_monitor" | "cluster:monitor/prometheus" | "monitoring_user"
                    )
                });
            if allowed {
                Ok(())
            } else {
                Err(format!(
                    "no permissions for [cluster:monitor/prometheus] and User [name={}]",
                    principal.username
                ))
            }
        }
        _ => Ok(()),
    }
}

fn unauthorized_response(reason: &str) -> Response<FullBytesBody> {
    let mut response = error_response(&QuorixError::Unauthorized {
        reason: reason.to_owned(),
    });
    response.headers_mut().insert(
        WWW_AUTHENTICATE,
        HeaderValue::from_static(WWW_AUTHENTICATE_BASIC),
    );
    response
}

fn forbidden_response(reason: String) -> Response<FullBytesBody> {
    let mut response = error_response(&QuorixError::Forbidden { reason });
    *response.status_mut() = StatusCode::FORBIDDEN;
    response
}
