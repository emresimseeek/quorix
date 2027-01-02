//! Global HTTP authentication gate for enforced security mode. The permissions of the user are
//! attached to the [`SecurityContext`]; `access` checks them before a handler runs.
//!
//! When [`HttpSecurityMode::Enforced`] is active, every routed REST request must present
//! verifiable credentials (`Authorization: Basic`, `ApiKey`, or `Bearer`). Client-supplied
//! identity headers such as `x-quorix-principal` are never trusted. Basic credentials are
//! verified against `SecurityConfigStore` internal-user password hashes
//! (`$2` bcrypt / PBKDF2 / Argon2id), and failures return `401 Unauthorized` with a
//! `WWW-Authenticate: Basic realm="Quorix"` challenge.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use hyper::header::{AUTHORIZATION, HeaderMap, HeaderValue, WWW_AUTHENTICATE};
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SecurityContext, Tenant};
use quorix_security::{
    SecurityConfigStore, UserIdentity, Zeroizing, base64_decode, on_behalf_of, sha256_hex,
    verify_dummy_password, verify_password,
};
use serde_json::Value;
use tokio::sync::watch;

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

#[derive(Clone)]
struct ApiKeyEntry {
    secret_hash: String,
    identity: TokenIdentity,
}

impl std::fmt::Debug for ApiKeyEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyEntry")
            .field("secret_hash", &"[REDACTED]")
            .field("identity", &self.identity)
            .finish()
    }
}

#[derive(Default)]
struct DynamicSecurityState {
    bearer_tokens: BTreeMap<String, TokenIdentity>,
    api_keys: BTreeMap<String, ApiKeyEntry>,
    /// Seconds since the epoch; the system clock when unset.
    clock_secs: Option<fn() -> u64>,
}

impl std::fmt::Debug for DynamicSecurityState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicSecurityState")
            .field("bearer_token_count", &self.bearer_tokens.len())
            .field("api_key_count", &self.api_keys.len())
            .field("custom_clock", &self.clock_secs.is_some())
            .finish()
    }
}

/// Maximum concurrent in-flight Basic-auth verifications tracked for single-flight coalescing.
const MAX_INFLIGHT_BASIC_AUTH: usize = 4_096;

/// Maximum time a coalesced Basic-auth waiter waits for the leader's verification result.
const INFLIGHT_BASIC_AUTH_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum single-flight retry rounds before one final uncoalesced check (then HTTP 503).
const MAX_BASIC_AUTH_ROUNDS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InflightOutcome {
    Valid,
    WrongPassword,
    /// Generation changed, leader was dropped, or verification errored: waiters must retry.
    Retry,
}

#[derive(Default)]
struct InflightBasicAuth {
    flights: Mutex<HashMap<[u8; 32], watch::Sender<Option<InflightOutcome>>>>,
}

impl std::fmt::Debug for InflightBasicAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self.flights.lock().unwrap_or_else(|e| e.into_inner()).len();
        f.debug_struct("InflightBasicAuth")
            .field("active", &len)
            .finish()
    }
}

struct FlightGuard<'a> {
    state: &'a InflightBasicAuth,
    key: [u8; 32],
    tx: watch::Sender<Option<InflightOutcome>>,
    finished: bool,
}

impl FlightGuard<'_> {
    fn finish(mut self, outcome: InflightOutcome) {
        self.finished = true;
        // Remove the flight before waking waiters so retries acquire a fresh slot immediately.
        self.state
            .flights
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
        let _ = self.tx.send(Some(outcome));
    }
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            // Remove the flight before waking waiters to start over when a leader drops.
            self.state
                .flights
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.key);
            let _ = self.tx.send(Some(InflightOutcome::Retry));
        }
    }
}

enum FlightSlot<'a> {
    Leader(FlightGuard<'a>),
    Waiter(watch::Receiver<Option<InflightOutcome>>),
    Uncoalesced,
}

impl InflightBasicAuth {
    fn acquire(&self, key: [u8; 32]) -> FlightSlot<'_> {
        let mut flights = self.flights.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = flights.get(&key) {
            return FlightSlot::Waiter(tx.subscribe());
        }
        if flights.len() >= MAX_INFLIGHT_BASIC_AUTH {
            return FlightSlot::Uncoalesced;
        }
        let (tx, _rx) = watch::channel(None);
        flights.insert(key, tx.clone());
        FlightSlot::Leader(FlightGuard {
            state: self,
            key,
            tx,
            finished: false,
        })
    }
}

/// Shared HTTP authentication/RBAC state attached to [`crate::server::QuorixHttpServer`].
#[derive(Clone, Default)]
pub struct HttpSecurityState {
    mode: HttpSecurityMode,
    store: Option<Arc<SecurityConfigStore>>,
    dynamic: Arc<RwLock<DynamicSecurityState>>,
    inflight_basic: Arc<InflightBasicAuth>,
    /// Secret that makes a request a call of a background job of this node; only the internal
    /// listener of a clustered node has one.
    node_identity_secret: Option<Arc<str>>,
}

impl std::fmt::Debug for HttpSecurityState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dynamic = self
            .dynamic
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("HttpSecurityState")
            .field("mode", &self.mode)
            .field("store_present", &self.store.is_some())
            .field("dynamic", &*dynamic)
            .field("inflight_basic", &self.inflight_basic)
            .field(
                "node_identity_secret_set",
                &self.node_identity_secret.is_some(),
            )
            .finish()
    }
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
        self.authenticate_basic_with(payload, client_ip, verify_basic_hash)
            .await
    }

    async fn authenticate_basic_with<F, Fut>(
        &self,
        payload: &str,
        client_ip: std::net::IpAddr,
        verify_fn: F,
    ) -> Result<SecurityContext, Response<FullBytesBody>>
    where
        F: Fn(Option<String>, Zeroizing<String>) -> Fut,
        Fut: std::future::Future<Output = Result<bool, String>>,
    {
        let decoded = base64_decode(payload)
            .map_err(|_| unauthorized_response("invalid Basic credentials encoding"))?;
        let text = Zeroizing::new(String::from_utf8(decoded).map_err(|err| {
            let _bytes = Zeroizing::new(err.into_bytes());
            unauthorized_response("invalid Basic credentials encoding")
        })?);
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

        // Run up to MAX_BASIC_AUTH_ROUNDS coalesced attempts, followed by one uncoalesced check.
        // Only a completed mismatch against the current generation returns 401; generation churn,
        // dropped leaders, waiter timeouts, and worker errors retry or return 503.
        for attempt in 0..=MAX_BASIC_AUTH_ROUNDS {
            let use_single_flight = attempt < MAX_BASIC_AUTH_ROUNDS;
            let (epoch, cache_gen, user) = store.snapshot_internal_user(username);
            let stored_hash = user
                .as_ref()
                .and_then(|value| value.get("hash"))
                .and_then(Value::as_str)
                .map(str::to_owned);

            if let Some(ref hash) = stored_hash
                && store.check_basic_auth_cache(epoch, cache_gen, username, password, hash)
                && let Some(ref user_val) = user
            {
                match build_basic_context(store, epoch, cache_gen, username, user_val, client_ip) {
                    Some(ctx) => return Ok(ctx),
                    None => continue,
                }
            }

            // Single-flight coalescing is keyed by the ephemeral HMAC digest over the password,
            // epoch, cache_gen, and hash digest (no plaintext password or plain hash is retained).
            // Concurrent requests with the same wrong password share one check, so bcrypt runs for
            // wrong passwords remain bounded by the number of distinct passwords.
            let flight_guard = if use_single_flight {
                let flight_key = store.derive_basic_auth_key(
                    epoch,
                    cache_gen,
                    username,
                    password,
                    stored_hash.as_deref(),
                );
                match self.inflight_basic.acquire(flight_key) {
                    FlightSlot::Waiter(mut rx) => {
                        let outcome = tokio::time::timeout(
                            INFLIGHT_BASIC_AUTH_TIMEOUT,
                            rx.wait_for(Option::is_some),
                        )
                        .await;
                        match outcome {
                            Ok(Ok(val)) => match *val {
                                Some(InflightOutcome::Valid)
                                    if store.current_generation() == (epoch, cache_gen) =>
                                {
                                    if let Some(ref user_val) = user
                                        && let Some(ctx) = build_basic_context(
                                            store, epoch, cache_gen, username, user_val, client_ip,
                                        )
                                    {
                                        return Ok(ctx);
                                    }
                                    continue;
                                }
                                Some(InflightOutcome::WrongPassword)
                                    if store.current_generation() == (epoch, cache_gen) =>
                                {
                                    return Err(unauthorized_response(
                                        "invalid username or password",
                                    ));
                                }
                                // Retry on leader drop, generation change, or unexpected state.
                                _ => continue,
                            },
                            // Leader sender dropped or waiter timed out: start over cleanly.
                            Ok(Err(_)) | Err(_) => continue,
                        }
                    }
                    FlightSlot::Leader(guard) => {
                        // Re-check cache after taking the leader slot in case a prior leader filled it.
                        if let Some(ref hash) = stored_hash
                            && store
                                .check_basic_auth_cache(epoch, cache_gen, username, password, hash)
                            && let Some(ref user_val) = user
                        {
                            match build_basic_context(
                                store, epoch, cache_gen, username, user_val, client_ip,
                            ) {
                                Some(ctx) => {
                                    guard.finish(InflightOutcome::Valid);
                                    return Ok(ctx);
                                }
                                None => {
                                    guard.finish(InflightOutcome::Retry);
                                    continue;
                                }
                            }
                        }
                        Some(guard)
                    }
                    FlightSlot::Uncoalesced => None,
                }
            } else {
                None
            };

            store.record_auth_verification();
            let pw_owned = Zeroizing::new(password.to_owned());
            // If this leader future is dropped while waiting, the detached spawn_blocking task
            // finishes on its own and its result is discarded; FlightGuard::drop wakes waiters.
            let verified = match verify_fn(stored_hash.clone(), pw_owned).await {
                Ok(result) => result,
                Err(_reason) => {
                    if let Some(guard) = flight_guard {
                        guard.finish(InflightOutcome::Retry);
                    }
                    return Err(unavailable_response("authentication service unavailable"));
                }
            };

            // Generation changed while checking: never cache under the new generation, retry.
            if store.current_generation() != (epoch, cache_gen) {
                if let Some(guard) = flight_guard {
                    guard.finish(InflightOutcome::Retry);
                }
                continue;
            }

            if verified && let (Some(hash), Some(user_val)) = (&stored_hash, &user) {
                store.insert_basic_auth_cache(epoch, cache_gen, username, password, hash);
                match build_basic_context(store, epoch, cache_gen, username, user_val, client_ip) {
                    Some(ctx) => {
                        if let Some(guard) = flight_guard {
                            guard.finish(InflightOutcome::Valid);
                        }
                        return Ok(ctx);
                    }
                    None => {
                        if let Some(guard) = flight_guard {
                            guard.finish(InflightOutcome::Retry);
                        }
                        continue;
                    }
                }
            }

            if let Some(guard) = flight_guard {
                guard.finish(InflightOutcome::WrongPassword);
            }
            return Err(unauthorized_response("invalid username or password"));
        }

        Err(unavailable_response(
            "authentication configuration changed during verification",
        ))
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
        let identity = UserIdentity::new(verified.subject.clone())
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
        // The token never outlives a change of its user: resolve user record, role intersection,
        // permissions, and epoch under one consistent generation.
        let Some((epoch, access)) = store.resolve_token_access_for_user(
            &verified.subject,
            &verified.roles,
            identity.clone(),
            verified.internal_user,
        ) else {
            return Err(invalid());
        };
        let principal = identity.to_principal(access.roles().to_vec());
        Ok(SecurityContext::new(principal, Tenant::Global, epoch).with_access(access))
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

async fn verify_basic_hash(
    stored_hash: Option<String>,
    password: Zeroizing<String>,
) -> Result<bool, String> {
    tokio::task::spawn_blocking(move || match stored_hash {
        Some(hash) => verify_password(&password, &hash).unwrap_or(false),
        None => {
            let _ = verify_dummy_password(&password);
            false
        }
    })
    .await
    .map_err(|err| err.to_string())
}

fn build_basic_context(
    store: &SecurityConfigStore,
    epoch: u64,
    cache_gen: u64,
    username: &str,
    user: &Value,
    client_ip: std::net::IpAddr,
) -> Option<SecurityContext> {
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
    let access = store.access_for_gen(epoch, cache_gen, identity.clone(), &assigned)?;
    let principal = identity.to_principal(access.roles().to_vec());
    Some(SecurityContext::new(principal, Tenant::Global, epoch).with_access(access))
}

/// Context of an authenticated user with the permissions of the roles in `assigned` and of the
/// roles that are mapped to the user.
fn context_for(
    store: &SecurityConfigStore,
    user: UserIdentity,
    assigned: &[String],
) -> SecurityContext {
    let (epoch, access) = store.access_and_epoch_for(user.clone(), assigned);
    let principal = user.to_principal(access.roles().to_vec());
    SecurityContext::new(principal, Tenant::Global, epoch).with_access(access)
}

/// Context of an authenticated credential limited to the roles in `assigned`.
fn context_for_roles(
    store: &SecurityConfigStore,
    user: UserIdentity,
    assigned: &[String],
) -> SecurityContext {
    let (epoch, access) = store.access_and_epoch_for_roles(user.clone(), assigned);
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

fn unavailable_response(reason: &str) -> Response<FullBytesBody> {
    let mut response = error_response(&QuorixError::ServiceUnavailable {
        reason: reason.to_owned(),
    });
    *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
    response
}

static HTTP_SECURITY_STATES: std::sync::LazyLock<Mutex<HashMap<u64, Arc<HttpSecurityState>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// Attaches `state` to `engine` so background tasks can validate live credentials, and mirrors
/// whether enforcement is active onto `engine`'s lock-free flag.
pub fn set_http_security_state(
    engine: &crate::engine::SingleNodeEngine,
    state: Arc<HttpSecurityState>,
) {
    engine.set_security_enforced(state.mode() == HttpSecurityMode::Enforced);
    HTTP_SECURITY_STATES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(engine.instance_id(), state);
}

/// Returns the HTTP security state attached to `engine`, when one has been bound.
#[must_use]
pub fn http_security_state(
    engine: &crate::engine::SingleNodeEngine,
) -> Option<Arc<HttpSecurityState>> {
    HTTP_SECURITY_STATES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine.instance_id())
        .cloned()
}

/// Removes any security state stored for a dropped engine instance id.
pub(crate) fn release_http_security_state(engine_id: u64) {
    HTTP_SECURITY_STATES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_security::base64_encode;
    use serde_json::json;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, HeaderValue::from_str(value).expect("header value"));
        }
        map
    }

    fn basic_header(user: &str, password: &str) -> HeaderMap {
        let token = base64_encode(format!("{user}:{password}").as_bytes());
        headers(&[("authorization", &format!("Basic {token}"))])
    }

    fn store_with_user(user: &str, password: &str, roles: &[&str]) -> Arc<SecurityConfigStore> {
        let store = Arc::new(SecurityConfigStore::new());
        store
            .upsert_resource(
                "internalusers",
                user,
                json!({
                    "password": password,
                    "roles": roles,
                }),
                "admin",
            )
            .expect("upsert user");
        store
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn basic_auth_caches_hits_and_never_caches_failures() {
        let store = store_with_user("alice", "Correct!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

        let first = state
            .authenticate_and_authorize(&basic_header("alice", "Correct!Pass#1"), "search", ip)
            .await
            .expect("first login");
        assert_eq!(first.principal.username, "alice");
        assert_eq!(store.auth_cache_stats().verifications, 1);
        assert_eq!(store.auth_cache_stats().size, 1);

        // Second request must hit the cache without running bcrypt again.
        let second = state
            .authenticate_and_authorize(&basic_header("alice", "Correct!Pass#1"), "search", ip)
            .await
            .expect("second login");
        assert_eq!(second.principal.username, "alice");
        assert_eq!(store.auth_cache_stats().verifications, 1);
        assert_eq!(store.auth_cache_stats().hits, 1);

        // Wrong passwords are never cached and always run bcrypt.
        for _ in 0..2 {
            let err = state
                .authenticate_and_authorize(&basic_header("alice", "Wrong!Pass#2"), "search", ip)
                .await
                .expect_err("wrong password");
            assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        }
        assert_eq!(store.auth_cache_stats().verifications, 3);
        assert_eq!(store.auth_cache_stats().size, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn basic_auth_cache_invalidates_on_password_change_delete_role_and_flush() {
        let store = store_with_user("alice", "Old!Pass#1", &["all_access"]);
        store
            .upsert_resource(
                "roles",
                "reader",
                json!({"index_permissions": [{"index_patterns": ["*"], "allowed_actions": ["read"]}]}),
                "admin",
            )
            .expect("role");
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

        state
            .authenticate_and_authorize(&basic_header("alice", "Old!Pass#1"), "search", ip)
            .await
            .expect("initial login");
        assert_eq!(store.auth_cache_stats().verifications, 1);

        // Password change immediately rejects the old password and forces a fresh bcrypt check.
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "New!Pass#2", "roles": ["all_access", "reader"]}),
                "admin",
            )
            .expect("password change");
        assert_eq!(store.auth_cache_stats().size, 0);
        let err = state
            .authenticate_and_authorize(&basic_header("alice", "Old!Pass#1"), "search", ip)
            .await
            .expect_err("old password rejected");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(store.auth_cache_stats().verifications, 2);

        let ctx = state
            .authenticate_and_authorize(&basic_header("alice", "New!Pass#2"), "search", ip)
            .await
            .expect("new password accepted");
        assert!(ctx.principal.roles.contains(&"reader".to_owned()));
        assert_eq!(store.auth_cache_stats().verifications, 3);

        // Role removal clears cache and drops the removed role on the very next request.
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "New!Pass#2", "roles": ["reader"]}),
                "admin",
            )
            .expect("remove role");
        assert_eq!(store.auth_cache_stats().size, 0);
        let ctx = state
            .authenticate_and_authorize(&basic_header("alice", "New!Pass#2"), "search", ip)
            .await
            .expect("still valid");
        assert!(!ctx.principal.roles.contains(&"all_access".to_owned()));
        assert!(ctx.principal.roles.contains(&"reader".to_owned()));
        assert_eq!(store.auth_cache_stats().verifications, 4);

        // Flushing cache via record_operation (DELETE /_plugins/_security/api/cache) clears entries.
        assert_eq!(store.auth_cache_stats().size, 1);
        store
            .record_operation("admin", "DELETE", "cache", "*", "OK")
            .expect("flush cache");
        assert_eq!(store.auth_cache_stats().size, 0);
        state
            .authenticate_and_authorize(&basic_header("alice", "New!Pass#2"), "search", ip)
            .await
            .expect("re-auth after flush");
        assert_eq!(store.auth_cache_stats().verifications, 5);

        // Deleting the user rejects subsequent requests immediately.
        store
            .delete_resource("internalusers", "alice", "admin")
            .expect("delete user");
        assert_eq!(store.auth_cache_stats().size, 0);
        let err = state
            .authenticate_and_authorize(&basic_header("alice", "New!Pass#2"), "search", ip)
            .await
            .expect_err("deleted user rejected");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn basic_auth_cache_disabled_when_ttl_is_zero() {
        let store = store_with_user("alice", "ZeroTtl!Pass#1", &["all_access"]);
        store.set_auth_cache_ttl_minutes(0);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

        for _ in 0..2 {
            state
                .authenticate_and_authorize(&basic_header("alice", "ZeroTtl!Pass#1"), "search", ip)
                .await
                .expect("login");
        }
        assert_eq!(store.auth_cache_stats().size, 0);
        assert_eq!(store.auth_cache_stats().verifications, 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn basic_auth_coalesces_concurrent_requests_for_same_credentials() {
        let store = store_with_user("alice", "Burst!Pass#1", &["all_access"]);
        store.set_auth_cache_ttl_minutes(0);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let payload = base64_encode(b"alice:Burst!Pass#1");

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let release_rx = Arc::new(tokio::sync::Mutex::new(Some(release_rx)));

        let leader_state = state.clone();
        let leader_payload = payload.clone();
        let leader = tokio::spawn(async move {
            leader_state
                .authenticate_basic_with(&leader_payload, ip, move |hash, pw| {
                    let entered_tx = Arc::clone(&entered_tx);
                    let release_rx = Arc::clone(&release_rx);
                    async move {
                        if let Some(tx) = entered_tx.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx.lock().await.take() {
                            let _ = rx.await;
                        }
                        verify_basic_hash(hash, pw).await
                    }
                })
                .await
        });

        entered_rx.await.expect("leader entered verifier");

        let mut waiters = Vec::new();
        for _ in 0..15 {
            let s = state.clone();
            let p = payload.clone();
            waiters.push(tokio::spawn(async move {
                s.authenticate_basic_with(&p, ip, verify_basic_hash).await
            }));
        }

        // Wait deterministically until every waiter is subscribed to the leader's flight.
        while {
            let flights = state.inflight_basic.flights.lock().unwrap();
            flights
                .values()
                .next()
                .is_none_or(|tx| tx.receiver_count() < 15)
        } {
            tokio::task::yield_now().await;
        }

        let _ = release_tx.send(());
        let ctx = leader.await.expect("leader join").expect("leader auth");
        assert_eq!(ctx.principal.username, "alice");
        for waiter in waiters {
            let ctx = waiter.await.expect("waiter join").expect("waiter auth");
            assert_eq!(ctx.principal.username, "alice");
        }
        assert_eq!(store.auth_cache_stats().verifications, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropped_leader_lets_waiters_retry_once_and_clears_inflight() {
        let store = store_with_user("alice", "Leader!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let payload = base64_encode(b"alice:Leader!Pass#1");

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let leader_state = state.clone();
        let leader_payload = payload.clone();
        let mut leader = tokio::spawn(async move {
            leader_state
                .authenticate_basic_with(&leader_payload, ip, |_hash, _pw| {
                    let entered_tx = Arc::clone(&entered_tx);
                    async move {
                        if let Some(tx) = entered_tx.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        std::future::pending::<Result<bool, String>>().await
                    }
                })
                .await
        });

        // Leader now holds the flight entry.
        entered_rx.await.expect("leader entered verifier");

        let mut waiters = Vec::new();
        for _ in 0..4 {
            let waiter_state = state.clone();
            let waiter_payload = payload.clone();
            waiters.push(tokio::spawn(async move {
                waiter_state
                    .authenticate_basic_with(&waiter_payload, ip, verify_basic_hash)
                    .await
            }));
        }

        // Wait deterministically until all 4 waiters have subscribed to the leader's channel.
        while {
            let flights = state.inflight_basic.flights.lock().unwrap();
            flights
                .values()
                .next()
                .is_none_or(|tx| tx.receiver_count() < 4)
        } {
            tokio::task::yield_now().await;
        }

        // Cancel the leader future; FlightGuard::drop removes the flight before waking waiters.
        leader.abort();
        let _ = (&mut leader).await;

        for waiter in waiters {
            let ctx = waiter
                .await
                .expect("waiter join")
                .expect("waiter must succeed after leader drop");
            assert_eq!(ctx.principal.username, "alice");
        }
        // Dropped leader (1) + single coalesced retry (1) = 2 verifications total.
        assert_eq!(store.auth_cache_stats().verifications, 2);
        assert!(state.inflight_basic.flights.lock().unwrap().is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn generation_change_during_check_rechecks_new_record() {
        use std::sync::atomic::{AtomicBool, Ordering};

        // Case 1: unrelated change while checking -> retry succeeds and caches under new gen.
        let store = store_with_user("alice", "Keep!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let payload = base64_encode(b"alice:Keep!Pass#1");
        let fired = Arc::new(AtomicBool::new(false));
        let (old_epoch, old_gen) = store.current_generation();
        let old_hash = store.snapshot_internal_user("alice").2.unwrap()["hash"]
            .as_str()
            .unwrap()
            .to_owned();

        let store_c = Arc::clone(&store);
        let fired_c = Arc::clone(&fired);
        let ctx = state
            .authenticate_basic_with(&payload, ip, move |hash, pw| {
                let store_c = Arc::clone(&store_c);
                let fired_c = Arc::clone(&fired_c);
                async move {
                    let res = verify_basic_hash(hash, pw).await;
                    if !fired_c.swap(true, Ordering::SeqCst) {
                        store_c
                            .upsert_resource(
                                "internalusers",
                                "bob",
                                json!({"password": "Bob!Pass#1", "roles": []}),
                                "admin",
                            )
                            .expect("unrelated user change");
                    }
                    res
                }
            })
            .await
            .expect("unchanged user must still succeed");
        assert_eq!(ctx.principal.username, "alice");
        assert_eq!(store.auth_cache_stats().verifications, 2);
        assert!(
            !store.check_basic_auth_cache(old_epoch, old_gen, "alice", "Keep!Pass#1", &old_hash),
            "old generation must not contain the login"
        );

        // Case 2: password changed while checking -> retry returns 401.
        let store = store_with_user("alice", "Old!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let payload = base64_encode(b"alice:Old!Pass#1");
        let fired = Arc::new(AtomicBool::new(false));
        let store_c = Arc::clone(&store);
        let fired_c = Arc::clone(&fired);
        let err = state
            .authenticate_basic_with(&payload, ip, move |hash, pw| {
                let store_c = Arc::clone(&store_c);
                let fired_c = Arc::clone(&fired_c);
                async move {
                    let res = verify_basic_hash(hash, pw).await;
                    if !fired_c.swap(true, Ordering::SeqCst) {
                        store_c
                            .upsert_resource(
                                "internalusers",
                                "alice",
                                json!({"password": "New!Pass#2", "roles": ["all_access"]}),
                                "admin",
                            )
                            .expect("password change");
                    }
                    res
                }
            })
            .await
            .expect_err("changed password must be rejected");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(store.auth_cache_stats().verifications, 2);

        // Case 3: user deleted while checking -> retry returns 401.
        let store = store_with_user("alice", "Gone!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let payload = base64_encode(b"alice:Gone!Pass#1");
        let fired = Arc::new(AtomicBool::new(false));
        let store_c = Arc::clone(&store);
        let fired_c = Arc::clone(&fired);
        let err = state
            .authenticate_basic_with(&payload, ip, move |hash, pw| {
                let store_c = Arc::clone(&store_c);
                let fired_c = Arc::clone(&fired_c);
                async move {
                    let res = verify_basic_hash(hash, pw).await;
                    if !fired_c.swap(true, Ordering::SeqCst) {
                        store_c
                            .delete_resource("internalusers", "alice", "admin")
                            .expect("delete user");
                    }
                    res
                }
            })
            .await
            .expect_err("deleted user must be rejected");
        assert_eq!(err.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(store.auth_cache_stats().verifications, 2);

        // Case 4: role removed after a cache hit before building context must not mix old roles
        // with the new epoch.
        let store = store_with_user("alice", "Role!Pass#1", &["all_access"]);
        let (snap_epoch, snap_gen, snap_user) = store.snapshot_internal_user("alice");
        let snap_user = snap_user.expect("alice record");
        let snap_hash = snap_user["hash"].as_str().expect("hash").to_owned();
        store.insert_basic_auth_cache(snap_epoch, snap_gen, "alice", "Role!Pass#1", &snap_hash);
        assert!(store.check_basic_auth_cache(
            snap_epoch,
            snap_gen,
            "alice",
            "Role!Pass#1",
            &snap_hash
        ));
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "Role!Pass#1", "roles": []}),
                "admin",
            )
            .expect("remove role");
        assert!(
            build_basic_context(&store, snap_epoch, snap_gen, "alice", &snap_user, ip).is_none(),
            "old snapshot must not resolve against a newer generation"
        );
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let fresh = state
            .authenticate_and_authorize(&basic_header("alice", "Role!Pass#1"), "search", ip)
            .await
            .expect("fresh login");
        assert!(fresh.principal.roles.is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn worker_error_and_repeated_generation_churn_return_503() {
        let store = store_with_user("alice", "Err!Pass#1", &["all_access"]);
        let state = HttpSecurityState::enforced(Arc::clone(&store));
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let payload = base64_encode(b"alice:Err!Pass#1");

        let err = state
            .authenticate_basic_with(&payload, ip, |_hash, _pw| async {
                Err("worker panicked".to_owned())
            })
            .await
            .expect_err("worker error must return 503");
        assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);

        let store_c = Arc::clone(&store);
        let err = state
            .authenticate_basic_with(&payload, ip, move |_hash, _pw| {
                let store_c = Arc::clone(&store_c);
                async move {
                    store_c
                        .record_operation("admin", "PUT", "roles", "churn", "OK")
                        .expect("bump generation");
                    Ok(true)
                }
            })
            .await
            .expect_err("repeated churn must return 503");
        assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            store.auth_cache_stats().verifications,
            1 + (MAX_BASIC_AUTH_ROUNDS as u64 + 1)
        );
    }
}
