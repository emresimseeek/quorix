//! Global HTTP authentication gate for enforced security mode. The permissions of the user are
//! attached to the [`SecurityContext`]; `access` checks them before a handler runs.
//!
//! When [`HttpSecurityMode::Enforced`] is active, every routed REST request must present
//! verifiable credentials (`Authorization: Basic`, `ApiKey`, or `Bearer`). Client-supplied
//! identity headers such as `x-quorix-principal` are never trusted. Basic credentials are
//! verified against `SecurityConfigStore` internal-user password hashes
//! (`$2` bcrypt / PBKDF2 / Argon2id), and failures return `401 Unauthorized` with a
//! `WWW-Authenticate: Basic realm="Quorix"` challenge.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use hyper::header::{AUTHORIZATION, HeaderMap, HeaderValue, WWW_AUTHENTICATE};
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SecurityContext, Tenant};
use quorix_security::{
    SecurityConfigStore, UserIdentity, base64_decode, on_behalf_of, sha256_hex,
    verify_dummy_password, verify_password,
};
use serde_json::Value;

use crate::cluster_service::{NODE_IDENTITY_HEADER, NODE_USER_HEADER};
use crate::server::{FullBytesBody, error_response};

/// `WWW-Authenticate` challenge emitted on all `401` responses in enforced mode.
pub const WWW_AUTHENTICATE_BASIC: &str = r#"Basic realm="Quorix""#;

/// Value of [`on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE`] for static API keys.
pub(crate) const AUTHENTICATED_BY_API_KEY: &str = "api_key";
/// Non-secret API key identifier attached to authenticated principals.
pub(crate) const API_KEY_ID_ATTR: &str = "quorix_api_key_id";
/// Value of [`on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE`] for static bearer tokens.
pub(crate) const AUTHENTICATED_BY_BEARER: &str = "bearer_token";
/// Non-secret SHA-256 hex digest of a static bearer token attached to authenticated principals.
pub(crate) const TOKEN_HASH_ATTR: &str = "quorix_token_hash";
/// Expiration timestamp (epoch seconds) of an on-behalf-of token.
pub(crate) const TOKEN_EXP_ATTR: &str = "quorix_token_exp";
/// Whether an on-behalf-of token belonged to an internal user when issued.
pub(crate) const TOKEN_INTERNAL_ATTR: &str = "quorix_token_internal";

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

#[derive(Debug, Default)]
struct DynamicSecurityState {
    bearer_tokens: BTreeMap<String, TokenIdentity>,
    api_keys: BTreeMap<String, ApiKeyEntry>,
    /// Seconds since the epoch; the system clock when unset.
    clock_secs: Option<fn() -> u64>,
}

/// Shared HTTP authentication/RBAC state attached to [`crate::server::QuorixHttpServer`].
#[derive(Debug, Clone, Default)]
pub struct HttpSecurityState {
    mode: HttpSecurityMode,
    store: Option<Arc<SecurityConfigStore>>,
    dynamic: Arc<RwLock<DynamicSecurityState>>,
    /// Secret that makes a request a call of a background job of this node; only the internal
    /// listener of a clustered node has one.
    node_identity_secret: Option<Arc<str>>,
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
        self.dynamic
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bearer_tokens
            .insert(
                sha256_hex(token.as_ref().as_bytes()),
                TokenIdentity {
                    username: username.into(),
                    roles,
                },
            );
    }

    /// Removes a static bearer token; returns `true` if it existed.
    pub fn remove_bearer_token(&self, token: &str) -> bool {
        self.dynamic
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bearer_tokens
            .remove(&sha256_hex(token.as_bytes()))
            .is_some()
    }

    /// Looks up `(username, roles)` for a bearer token hash.
    pub(crate) fn bearer_token_identity(&self, hash: &str) -> Option<(String, Vec<String>)> {
        self.dynamic
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .bearer_tokens
            .get(hash)
            .map(|entry| (entry.username.clone(), entry.roles.clone()))
    }

    /// Looks up `(username, roles)` for an API key ID.
    pub(crate) fn api_key_identity(&self, id: &str) -> Option<(String, Vec<String>)> {
        self.dynamic
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .api_keys
            .get(id)
            .map(|entry| {
                (
                    entry.identity.username.clone(),
                    entry.identity.roles.clone(),
                )
            })
    }

    /// Current clock time in seconds since the epoch.
    pub(crate) fn now_secs(&self) -> u64 {
        self.dynamic
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clock_secs
            .map_or_else(system_secs, |clock| clock())
    }

    /// Sets the secret of this process that [`NODE_IDENTITY_HEADER`] must carry.
    pub fn set_node_identity_secret(&mut self, secret: &str) {
        self.node_identity_secret = Some(Arc::from(secret));
    }

    /// Whether `headers` carry the secret of this process.
    pub(crate) fn node_identity_verified(&self, headers: &HeaderMap) -> bool {
        let Some(secret) = &self.node_identity_secret else {
            return false;
        };
        headers
            .get(NODE_IDENTITY_HEADER)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| constant_time_eq(value.as_bytes(), secret.as_bytes()))
    }

    /// Whether `headers` carry the verified inter-node forwarding secret of this process.
    pub(crate) fn node_call_verified(&self, headers: &HeaderMap) -> bool {
        let Some(secret) = &self.node_identity_secret else {
            return false;
        };
        headers
            .get(crate::cluster_service::NODE_CALL_HEADER)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| constant_time_eq(value.as_bytes(), secret.as_bytes()))
    }

    /// The context of a request that carries the identity of a node: the roles of the user named
    /// in [`NODE_USER_HEADER`], or unrestricted when no user is named. An unreadable user is
    /// refused.
    pub(crate) fn node_context(
        &self,
        headers: &HeaderMap,
        operation_group: &str,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        if self.mode != HttpSecurityMode::Enforced {
            return Ok(SecurityContext::unrestricted());
        }
        let context = match headers.get(NODE_USER_HEADER) {
            None => SecurityContext::unrestricted(),
            Some(value) => {
                let invalid = || unauthorized_response("invalid user of a node call");
                let store = self.store.as_ref().ok_or_else(invalid)?;
                let who = value
                    .to_str()
                    .ok()
                    .and_then(|text| base64_decode(text).ok())
                    .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                    .ok_or_else(invalid)?;
                let name = who.get("u").and_then(Value::as_str).ok_or_else(invalid)?;
                let mut identity =
                    UserIdentity::new(name).with_backend_roles(string_list(who.get("b")));
                if let Some(attributes) = who.get("a").and_then(Value::as_object) {
                    for (key, value) in attributes {
                        if let Some(text) = value.as_str() {
                            identity = identity.with_attribute(key.clone(), text);
                        }
                    }
                }
                let has_auth_marker =
                    who.get("a")
                        .and_then(Value::as_object)
                        .is_some_and(|attrs| {
                            attrs.contains_key(on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE)
                        });
                let roles = string_list(who.get("r"));
                if has_auth_marker {
                    context_for_roles(store, identity, &roles)
                } else {
                    context_for(store, identity, &roles)
                }
            }
        };
        authorize_operation(operation_group, &context).map_err(forbidden_response)?;
        Ok(context)
    }

    /// Replaces the clock that checks the validity window of on-behalf-of tokens.
    pub fn set_clock_secs(&mut self, clock: fn() -> u64) {
        self.dynamic
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clock_secs = Some(clock);
    }

    /// Registers a static API key (`Authorization: ApiKey base64(id:secret)`).
    pub fn add_api_key(
        &mut self,
        id: impl Into<String>,
        secret: &str,
        username: impl Into<String>,
        roles: Vec<String>,
    ) {
        self.dynamic
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .api_keys
            .insert(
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

    /// Removes a static API key; returns `true` if it existed.
    pub fn remove_api_key(&self, id: &str) -> bool {
        self.dynamic
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .api_keys
            .remove(id)
            .is_some()
    }

    /// Authenticates `headers` and authorizes `operation_group`, returning the verified
    /// request-scoped [`SecurityContext`] or an HTTP `401`/`403` response. Role mappings can refer
    /// to `client_ip`.
    pub async fn authenticate_and_authorize(
        &self,
        headers: &HeaderMap,
        operation_group: &str,
        client_ip: std::net::IpAddr,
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
            self.authenticate_basic(payload.trim(), client_ip).await?
        } else if scheme.eq_ignore_ascii_case("bearer") {
            self.authenticate_bearer(payload.trim(), client_ip)?
        } else if scheme.eq_ignore_ascii_case("apikey") || scheme.eq_ignore_ascii_case("api-key") {
            self.authenticate_api_key(payload.trim(), client_ip)?
        } else {
            return Err(unauthorized_response("unsupported authentication scheme"));
        };

        authorize_operation(operation_group, &context).map_err(forbidden_response)?;
        Ok(context)
    }

    async fn authenticate_basic(
        &self,
        payload: &str,
        client_ip: std::net::IpAddr,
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

        let mut assigned = string_list(user.get("roles"));
        assigned.extend(string_list(user.get("opendistro_security_roles")));
        let backend_roles = string_list(user.get("backend_roles"));
        let mut identity = UserIdentity::new(username)
            .with_backend_roles(backend_roles)
            .with_host(client_ip.to_string());
        if let Some(attrs) = user.get("attributes").and_then(Value::as_object) {
            for (key, value) in attrs {
                let rendered = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
                identity = identity.with_attribute(key.clone(), rendered);
            }
        }
        Ok(context_for(store, identity, &assigned))
    }

    fn authenticate_bearer(
        &self,
        token: &str,
        client_ip: std::net::IpAddr,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        if token.is_empty() {
            return Err(unauthorized_response("missing bearer token"));
        }
        let hash = sha256_hex(token.as_bytes());
        let identity = self
            .dynamic
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .bearer_tokens
            .get(&hash)
            .cloned();
        let Some(identity) = identity else {
            return self.authenticate_on_behalf_of(token, client_ip);
        };
        self.context_from_identity(
            &identity,
            client_ip,
            AUTHENTICATED_BY_BEARER,
            TOKEN_HASH_ATTR,
            hash,
        )
    }

    fn authenticate_on_behalf_of(
        &self,
        token: &str,
        client_ip: std::net::IpAddr,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        let invalid = || unauthorized_response("invalid bearer token");
        let Some(store) = self.store.as_ref() else {
            return Err(invalid());
        };
        let section = store.on_behalf_of_section();
        if !on_behalf_of::verification_enabled(&section) {
            return Err(invalid());
        }
        let now = self.now_secs();
        let verified = on_behalf_of::OnBehalfOfKeys::from_section(&section)
            .ok()
            .and_then(|keys| on_behalf_of::verify(&keys, token, &store.cluster_name(), now))
            .ok_or_else(invalid)?;
        // The token never outlives a change of its user: roles the user lost are dropped and a
        // deleted internal user is refused.
        let roles =
            match crate::security_token_handler::internal_user_roles(store, &verified.subject) {
                Some(current) => verified
                    .roles
                    .iter()
                    .filter(|role| current.contains(role))
                    .cloned()
                    .collect(),
                None if verified.internal_user => return Err(invalid()),
                None => verified.roles.clone(),
            };
        let identity = UserIdentity::new(verified.subject)
            .with_host(client_ip.to_string())
            .with_attribute(
                on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE,
                on_behalf_of::AUTHENTICATED_BY_TOKEN,
            )
            .with_attribute(TOKEN_EXP_ATTR, verified.exp.to_string())
            .with_attribute(
                TOKEN_INTERNAL_ATTR,
                if verified.internal_user {
                    "true"
                } else {
                    "false"
                },
            );
        Ok(context_for_roles(store, identity, &roles))
    }

    fn authenticate_api_key(
        &self,
        token: &str,
        client_ip: std::net::IpAddr,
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
        if let Some((id, secret)) = parsed {
            let entry = self
                .dynamic
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .api_keys
                .get(&id)
                .cloned();
            if let Some(entry) = entry {
                if constant_time_eq(
                    entry.secret_hash.as_bytes(),
                    sha256_hex(secret.as_bytes()).as_bytes(),
                ) {
                    return self.context_from_identity(
                        &entry.identity,
                        client_ip,
                        AUTHENTICATED_BY_API_KEY,
                        API_KEY_ID_ATTR,
                        id,
                    );
                }
                return Err(unauthorized_response("invalid API key secret"));
            }
        }
        let hash = sha256_hex(token.as_bytes());
        let identity = self
            .dynamic
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .bearer_tokens
            .get(&hash)
            .cloned();
        if let Some(identity) = identity {
            return self.context_from_identity(
                &identity,
                client_ip,
                AUTHENTICATED_BY_BEARER,
                TOKEN_HASH_ATTR,
                hash,
            );
        }
        Err(unauthorized_response("invalid API key"))
    }

    fn context_from_identity(
        &self,
        identity: &TokenIdentity,
        client_ip: std::net::IpAddr,
        auth_by: &str,
        marker_key: &str,
        marker_value: String,
    ) -> Result<SecurityContext, Response<FullBytesBody>> {
        let Some(store) = self.store.as_ref() else {
            return Err(unauthorized_response(
                "security configuration store unavailable",
            ));
        };
        let user = UserIdentity::new(identity.username.clone())
            .with_host(client_ip.to_string())
            .with_attribute(on_behalf_of::AUTHENTICATED_BY_ATTRIBUTE, auth_by)
            .with_attribute(marker_key, marker_value);
        Ok(context_for_roles(store, user, &identity.roles))
    }
}

/// Context of an authenticated user with the permissions of the roles in `assigned` and of the
/// roles that are mapped to the user.
fn context_for(
    store: &SecurityConfigStore,
    user: UserIdentity,
    assigned: &[String],
) -> SecurityContext {
    let epoch = store.current_security_epoch();
    let access = store.access_for(user.clone(), assigned);
    let principal = user.to_principal(access.roles().to_vec());
    SecurityContext::new(principal, Tenant::Global, epoch).with_access(access)
}

/// Context of an authenticated credential limited to the roles in `assigned`.
fn context_for_roles(
    store: &SecurityConfigStore,
    user: UserIdentity,
    assigned: &[String],
) -> SecurityContext {
    let epoch = store.current_security_epoch();
    let access = store.access_for_roles(user.clone(), assigned);
    let principal = user.to_principal(access.roles().to_vec());
    SecurityContext::new(principal, Tenant::Global, epoch).with_access(access)
}

fn system_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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

/// Roles whose users administer the cluster.
const ADMIN_ROLES: [&str; 2] = ["all_access", "security_rest_api_access"];

/// Returns `true` when the principal holds an administrative role.
#[must_use]
pub fn is_cluster_admin(security: &SecurityContext) -> bool {
    security
        .principal
        .roles
        .iter()
        .any(|role| ADMIN_ROLES.contains(&role.as_str()))
}

/// Authorizes an operation of the security API: users manage their own account, everything else is
/// for administrators.
pub(crate) fn authorize_security_api(
    operation_group: &str,
    security: &SecurityContext,
) -> QuorixResult<()> {
    let self_service = matches!(
        operation_group,
        "security.who_am_i"
            | "security.who_am_i_protected"
            | "security.get_account_details"
            | "security.change_password"
            | "security.authinfo"
            | "security.get_permissions_info"
            | "security.authtoken"
    );
    if operation_group == "security.generate_obo_token" {
        return security.check_cluster("security:obo/create");
    }
    if self_service || is_cluster_admin(security) {
        Ok(())
    } else {
        Err(security.missing_permission(operation_group))
    }
}

/// Authorizes the operations that the server answers without a handler; others are left to
/// `access`.
pub fn authorize_operation(
    operation_group: &str,
    security: &SecurityContext,
) -> Result<(), String> {
    let (action, role) = match operation_group {
        "observability.pprof_profile" | "observability.pprof_heap" => {
            ("cluster:admin/quorix/debug/pprof", "pprof_admin")
        }
        "observability.prometheus_metrics" => ("cluster:monitor/prometheus", "monitoring_user"),
        _ => return Ok(()),
    };
    if security.allows_cluster(action) || security.principal.roles.iter().any(|r| r == role) {
        Ok(())
    } else {
        Err(security.missing_permission(action).to_string())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, HeaderValue::from_str(value).expect("header value"));
        }
        map
    }

    #[test]
    fn only_the_secret_of_the_process_is_the_identity_of_a_node() {
        let mut state = HttpSecurityState::disabled();
        assert!(!state.node_identity_verified(&headers(&[(NODE_IDENTITY_HEADER, "s3cret")])));
        state.set_node_identity_secret("s3cret");
        assert!(state.node_identity_verified(&headers(&[(NODE_IDENTITY_HEADER, "s3cret")])));
        for wrong in ["", "s3cre", "s3cret!", "S3CRET", "1"] {
            assert!(!state.node_identity_verified(&headers(&[(NODE_IDENTITY_HEADER, wrong)])));
        }
        assert!(!state.node_identity_verified(&HeaderMap::new()));
        // The user header alone is nothing.
        assert!(!state.node_identity_verified(&headers(&[(NODE_USER_HEADER, "s3cret")])));
    }

    #[test]
    fn a_node_without_a_user_is_unrestricted_and_an_unreadable_user_is_refused() {
        let state = HttpSecurityState::enforced(Arc::new(SecurityConfigStore::new()));
        let plain = state
            .node_context(&HeaderMap::new(), "search")
            .expect("the node itself");
        assert!(plain.principal.username.is_empty());
        for bad in ["not base64!", "e30", "bm90IGpzb24"] {
            let refused = state
                .node_context(&headers(&[(NODE_USER_HEADER, bad)]), "search")
                .expect_err("refused");
            assert_eq!(refused.status(), StatusCode::UNAUTHORIZED, "{bad}");
        }
    }
}
