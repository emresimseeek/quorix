//! Async pure-Rust HTTP/1.1 client with SSRF checks, AWS SigV4 signing, bounded retries,
//! concurrency limiting, and a per-client circuit breaker.

use std::collections::{BTreeMap, HashMap};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use hyper::body::{Body, Bytes, Frame};
use hyper::header::{HeaderName, HeaderValue};
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use quorix_common::outbound_tls::{OutboundTls, OutboundTlsConfig, VerificationMode};
use quorix_common::{QuorixError, QuorixResult};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::sync::Semaphore;

use crate::connector::{
    ActionType, Connector, ConnectorClientConfig, ConnectorProtocol, HttpMethod,
    RetryBackoffPolicy, render_json_body_template, render_template,
};
use crate::credentials::{ConnectorCredentials, KeyEncryptionProvider, NodeRoleSet};
use crate::functions::{apply_post_process, apply_pre_process, apply_rerank_pre_process};
use crate::sigv4::{AwsCredentials, format_amz_date_now, sign_request};
use crate::ssrf::SsrfPolicy;

/// Configuration for [`RemoteConnectorClient`].
#[derive(Debug, Clone)]
pub struct RemoteClientConfig {
    /// Per-attempt request timeout.
    pub timeout: Duration,
    /// Maximum retry attempts after the initial attempt (for `429`, `5xx`, and transient IO).
    pub max_retries: u32,
    /// Base delay for exponential backoff retries.
    pub base_backoff: Duration,
    /// Upper bound for exponential backoff delay.
    pub max_backoff: Duration,
    /// Maximum concurrent in-flight outbound requests.
    pub max_concurrency: usize,
    /// Consecutive failures required to trip the circuit breaker open.
    pub circuit_breaker_failure_threshold: u32,
    /// Duration the circuit breaker remains open before allowing a half-open probe.
    pub circuit_breaker_reset_timeout: Duration,
    /// Outbound SSRF protection policy.
    pub ssrf_policy: SsrfPolicy,
    /// Maximum accepted HTTP response body size in bytes.
    pub max_response_bytes: usize,
    /// TLS client for `https://` endpoints; `None` uses the node-wide client (system roots plus
    /// the configured certificate authorities).
    pub tls: Option<OutboundTls>,
    /// Whether timeout errors consume retry attempts (defaults to `true`).
    pub retry_on_timeout: bool,
    /// Maximum sanitized bytes included from a remote HTTP error response body.
    pub error_body_preview_bytes: usize,
}

impl Default for RemoteClientConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(30),
            max_retries: 2,
            base_backoff: Duration::from_millis(50),
            max_backoff: Duration::from_secs(2),
            max_concurrency: 32,
            circuit_breaker_failure_threshold: 5,
            circuit_breaker_reset_timeout: Duration::from_secs(30),
            ssrf_policy: SsrfPolicy::default(),
            max_response_bytes: 16 * 1024 * 1024,
            tls: None,
            retry_on_timeout: true,
            error_body_preview_bytes: 1024,
        }
    }
}

/// Circuit breaker state exposed for diagnostics and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitBreakerState {
    /// Normal operation: requests flow freely.
    Closed,
    /// Tripped open: requests fail fast with `429 circuit_breaking_exception`.
    Open,
    /// Reset timeout elapsed: allowing a single probe request.
    HalfOpen,
}

#[derive(Debug)]
struct BreakerInner {
    state: CircuitBreakerState,
    consecutive_failures: u32,
    opened_at: Option<Instant>,
    probe_in_flight: bool,
}

#[derive(Debug)]
struct CircuitBreaker {
    failure_threshold: u32,
    reset_timeout: Duration,
    inner: Mutex<BreakerInner>,
}

struct ProbeGuard<'a> {
    breaker: &'a CircuitBreaker,
    active: bool,
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut guard = self
                .breaker
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.state == CircuitBreakerState::HalfOpen {
                guard.probe_in_flight = false;
            }
        }
    }
}

impl CircuitBreaker {
    fn new(failure_threshold: u32, reset_timeout: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            reset_timeout,
            inner: Mutex::new(BreakerInner {
                state: CircuitBreakerState::Closed,
                consecutive_failures: 0,
                opened_at: None,
                probe_in_flight: false,
            }),
        }
    }

    fn state(&self) -> CircuitBreakerState {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.state == CircuitBreakerState::Open
            && let Some(opened) = guard.opened_at
            && opened.elapsed() >= self.reset_timeout
        {
            guard.state = CircuitBreakerState::HalfOpen;
            guard.probe_in_flight = false;
        }
        guard.state
    }

    fn acquire_probe(&self) -> QuorixResult<ProbeGuard<'_>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.state == CircuitBreakerState::Open
            && let Some(opened) = guard.opened_at
            && opened.elapsed() >= self.reset_timeout
        {
            guard.state = CircuitBreakerState::HalfOpen;
            guard.probe_in_flight = false;
        }
        match guard.state {
            CircuitBreakerState::Closed => Ok(ProbeGuard {
                breaker: self,
                active: false,
            }),
            CircuitBreakerState::HalfOpen if !guard.probe_in_flight => {
                guard.probe_in_flight = true;
                Ok(ProbeGuard {
                    breaker: self,
                    active: true,
                })
            }
            CircuitBreakerState::Open | CircuitBreakerState::HalfOpen => {
                Err(QuorixError::CircuitBreaking {
                    reason: "remote ML connector circuit breaker is open".to_owned(),
                    bytes_wanted: 1,
                    bytes_limit: 0,
                    durability: Some("TRANSIENT".to_owned()),
                })
            }
        }
    }

    fn record_success(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state = CircuitBreakerState::Closed;
        guard.consecutive_failures = 0;
        guard.opened_at = None;
        guard.probe_in_flight = false;
    }

    fn record_failure(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.consecutive_failures = guard.consecutive_failures.saturating_add(1);
        if guard.state == CircuitBreakerState::HalfOpen
            || guard.consecutive_failures >= self.failure_threshold
        {
            guard.state = CircuitBreakerState::Open;
            guard.opened_at = Some(Instant::now());
            guard.probe_in_flight = false;
        }
    }
}

/// Output returned after invoking a remote connector action.
#[derive(Debug, Clone)]
pub struct ConnectorResponse {
    /// HTTP status code returned by the remote endpoint.
    pub status: u16,
    /// Raw JSON body (when parseable as JSON).
    pub raw_json: Option<Value>,
    /// Extracted result from `post_process_function` (or `raw_json` if no expression is set).
    pub output: Option<Value>,
    /// Raw response body bytes.
    pub raw_body: Vec<u8>,
    /// Number of HTTP attempts performed (including retries).
    pub attempts: u32,
}

/// Computes the retry delay matching OpenSearch 3.10.1 `BackoffPolicy`.
///
/// `retry_index` is zero-based (`0` for the first retry after the initial attempt fails).
/// `next_rand` receives an exclusive upper bound `bound >= 1` and returns a sample in `0..bound`.
#[must_use]
pub fn compute_retry_backoff(
    policy: RetryBackoffPolicy,
    base_delay_ms: u64,
    retry_timeout_seconds: u64,
    retry_index: u32,
    mut next_rand: impl FnMut(u64) -> u64,
) -> Duration {
    match policy {
        RetryBackoffPolicy::Constant => Duration::from_millis(base_delay_ms),
        RetryBackoffPolicy::ExponentialEqualJitter => {
            let max_delay_ms = retry_timeout_seconds.saturating_mul(1000);
            let exp_shift = retry_index.min(30);
            let exp_delay = (1u64 << exp_shift)
                .saturating_mul(base_delay_ms)
                .min(max_delay_ms);
            let half = exp_delay / 2;
            let bound = half.saturating_add(1);
            let jitter = next_rand(bound) % bound;
            Duration::from_millis(half.saturating_add(jitter))
        }
        RetryBackoffPolicy::ExponentialFullJitter => {
            let cap = i32::MAX as u64;
            let current_delay = base_delay_ms
                .saturating_mul(1u64 << retry_index.min(31))
                .min(cap)
                .max(1);
            let jitter = next_rand(current_delay) % current_delay;
            Duration::from_millis(jitter.saturating_add(1))
        }
    }
}

/// Pure retry state machine matching OpenSearch 3.10.1 `RetryableAction` + `RemoteConnectorExecutor`.
#[derive(Debug, Clone)]
pub struct RetrySchedule {
    policy: RetryBackoffPolicy,
    base_delay_ms: u64,
    retry_timeout: Duration,
    max_retry_times: i32,
    retry_on_timeout: bool,
    retries_attempted: u32,
    node_fallback: Option<(Duration, Duration)>,
}

impl RetrySchedule {
    /// Builds a schedule from a connector's `client_config`.
    #[must_use]
    pub fn from_client_config(cc: &ConnectorClientConfig) -> Self {
        Self {
            policy: cc.retry_backoff_policy,
            base_delay_ms: cc.retry_backoff_millis.max(1) as u64,
            retry_timeout: Duration::from_secs(cc.retry_timeout_seconds.max(0) as u64),
            max_retry_times: cc.max_retry_times,
            retry_on_timeout: true,
            retries_attempted: 0,
            node_fallback: None,
        }
    }

    /// Builds a schedule from the node-level [`RemoteClientConfig`] when a connector omits
    /// `client_config`.
    #[must_use]
    pub fn from_node_config(cfg: &RemoteClientConfig) -> Self {
        Self {
            policy: RetryBackoffPolicy::Constant,
            base_delay_ms: cfg.base_backoff.as_millis() as u64,
            retry_timeout: Duration::MAX,
            max_retry_times: i32::try_from(cfg.max_retries).unwrap_or(i32::MAX),
            retry_on_timeout: cfg.retry_on_timeout,
            retries_attempted: 0,
            node_fallback: Some((cfg.base_backoff, cfg.max_backoff)),
        }
    }

    /// Returns the number of retry decisions consumed so far (1-based after the first failure).
    #[must_use]
    pub const fn retries_attempted(&self) -> u32 {
        self.retries_attempted
    }

    /// Decides whether to retry after a failed attempt and returns the delay before the next try.
    ///
    /// Returns `None` when the failure is non-retryable, `max_retry_times` is exhausted, or
    /// `elapsed >= retry_timeout`.
    pub fn next_delay(
        &mut self,
        retryable: bool,
        is_timeout: bool,
        elapsed: Duration,
        next_rand: impl FnMut(u64) -> u64,
    ) -> Option<Duration> {
        if !retryable || (is_timeout && !self.retry_on_timeout) {
            return None;
        }
        let retry_index = self.retries_attempted;
        self.retries_attempted = self.retries_attempted.saturating_add(1);
        if self.max_retry_times != -1
            && i64::from(self.retries_attempted) > i64::from(self.max_retry_times)
        {
            return None;
        }
        if elapsed >= self.retry_timeout {
            return None;
        }
        if let Some((base, max)) = self.node_fallback {
            let shift = retry_index.min(16);
            let mult = 1u32 << shift;
            return Some(base.saturating_mul(mult).min(max));
        }
        Some(compute_retry_backoff(
            self.policy,
            self.base_delay_ms,
            self.retry_timeout.as_secs(),
            retry_index,
            next_rand,
        ))
    }
}

fn next_jitter_u64(bound: u64) -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    if bound <= 1 {
        return 0;
    }
    static SEED: OnceLock<AtomicU64> = OnceLock::new();
    let state = SEED.get_or_init(|| {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        AtomicU64::new(h.finish())
    });
    let mut x = state.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x = x ^ (x >> 31);
    x % bound
}

type ConnectorLimitMap = HashMap<String, (usize, Arc<Semaphore>)>;

/// Pure-Rust async HTTP/1.1 remote ML/LLM connector execution client.
#[derive(Clone)]
pub struct RemoteConnectorClient {
    config: RemoteClientConfig,
    live_limits: Arc<RwLock<(SsrfPolicy, usize)>>,
    semaphore: Arc<Semaphore>,
    connector_semaphores: Arc<RwLock<ConnectorLimitMap>>,
    skip_ssl_tls: Arc<OnceLock<OutboundTls>>,
    breaker: Arc<CircuitBreaker>,
    fixed_amz_date: Option<String>,
}

impl RemoteConnectorClient {
    /// Creates a new client with the provided configuration.
    #[must_use]
    pub fn new(config: RemoteClientConfig) -> Self {
        let max_conc = config.max_concurrency.max(1);
        let threshold = config.circuit_breaker_failure_threshold;
        let reset = config.circuit_breaker_reset_timeout;
        let live_limits = Arc::new(RwLock::new((
            config.ssrf_policy.clone(),
            config.max_response_bytes,
        )));
        Self {
            config,
            live_limits,
            semaphore: Arc::new(Semaphore::new(max_conc)),
            connector_semaphores: Arc::new(RwLock::new(HashMap::new())),
            skip_ssl_tls: Arc::new(OnceLock::new()),
            breaker: Arc::new(CircuitBreaker::new(threshold, reset)),
            fixed_amz_date: None,
        }
    }

    /// Removes the cached per-connector concurrency limiter when a connector or inline-connector
    /// model is deleted.
    pub fn remove_connector_limit(&self, connector_id: &str) {
        self.connector_semaphores
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(connector_id);
    }

    fn connector_semaphore(&self, connector_id: &str, max_connection: usize) -> Arc<Semaphore> {
        let cap = max_connection.max(1);
        if let Some((existing_cap, sem)) = self
            .connector_semaphores
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(connector_id)
            && *existing_cap == cap
        {
            return Arc::clone(sem);
        }
        let mut guard = self
            .connector_semaphores
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((existing_cap, sem)) = guard.get(connector_id)
            && *existing_cap == cap
        {
            return Arc::clone(sem);
        }
        let sem = Arc::new(Semaphore::new(cap));
        guard.insert(connector_id.to_owned(), (cap, Arc::clone(&sem)));
        sem
    }

    fn skip_ssl_tls(&self) -> QuorixResult<OutboundTls> {
        if let Some(tls) = self.skip_ssl_tls.get() {
            return Ok(tls.clone());
        }
        let tls = OutboundTls::new(&OutboundTlsConfig {
            verification_mode: VerificationMode::None,
            ..OutboundTlsConfig::default()
        })?;
        Ok(self.skip_ssl_tls.get_or_init(|| tls).clone())
    }

    /// Updates the SSRF policy and response-size limit in place across all clones without
    /// resetting the concurrency semaphore or circuit breaker.
    pub fn update_policy_and_limits(&self, ssrf_policy: SsrfPolicy, max_response_bytes: usize) {
        let mut guard = self
            .live_limits
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = (ssrf_policy, max_response_bytes);
    }

    /// Returns `true` if `other` shares the same concurrency semaphore and circuit breaker.
    #[must_use]
    pub fn shares_state_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.semaphore, &other.semaphore) && Arc::ptr_eq(&self.breaker, &other.breaker)
    }

    fn current_policy_and_max_bytes(&self) -> (SsrfPolicy, usize) {
        self.live_limits
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Overrides the AWS SigV4 timestamp (`YYYYMMDDTHHMMSSZ`) for deterministic tests.
    #[must_use]
    pub fn with_fixed_amz_date(mut self, amz_date: impl Into<String>) -> Self {
        self.fixed_amz_date = Some(amz_date.into());
        self
    }

    /// Returns the current circuit breaker state.
    #[must_use]
    pub fn circuit_breaker_state(&self) -> CircuitBreakerState {
        self.breaker.state()
    }

    /// Executes `action_type` on `connector`, decrypting credentials strictly for `caller_roles`.
    pub async fn execute(
        &self,
        connector: &Connector,
        action_type: ActionType,
        runtime_parameters: &BTreeMap<String, Value>,
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ConnectorResponse> {
        let action =
            connector
                .config
                .action(action_type)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "connector [{}] does not define action [{action_type:?}]",
                        connector.id
                    ),
                })?;

        let credentials = connector.decrypt_credentials(caller_roles, kms)?;
        let merged_params = apply_pre_process(
            action.pre_process_function.as_deref(),
            &connector.config.parameters,
            runtime_parameters,
        )?;
        self.execute_prepared(connector, action, credentials, merged_params)
            .await
    }

    /// Executes a `TEXT_SIMILARITY` (rerank) invocation in a single HTTP request, matching
    /// OpenSearch `RemoteConnectorExecutor` and `ConnectorUtils.processMLInput`.
    pub async fn execute_text_similarity(
        &self,
        connector: &Connector,
        action_type: ActionType,
        query_text: &str,
        text_docs: &[String],
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ConnectorResponse> {
        let action =
            connector
                .config
                .action(action_type)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "connector [{}] does not define action [{action_type:?}]",
                        connector.id
                    ),
                })?;

        let credentials = connector.decrypt_credentials(caller_roles, kms)?;
        let merged_params = apply_rerank_pre_process(
            action.pre_process_function.as_deref(),
            &connector.config.parameters,
            query_text,
            text_docs,
        )?;
        self.execute_prepared(connector, action, credentials, merged_params)
            .await
    }

    async fn execute_prepared(
        &self,
        connector: &Connector,
        action: &crate::connector::ConnectorAction,
        credentials: crate::credentials::ConnectorCredentials,
        merged_params: BTreeMap<String, Value>,
    ) -> QuorixResult<ConnectorResponse> {
        let client_cfg = connector.config.client_config.as_ref();
        if let Some(cc) = client_cfg {
            cc.validate()?;
            if cc.max_retry_times != 0 && cc.retry_backoff_millis < 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Initial delay was less than 1 millisecond: {}ms",
                        cc.retry_backoff_millis
                    ),
                });
            }
        }

        validate_url_runtime_params(&action.url, &connector.config.parameters, &merged_params)?;

        let rendered_url = render_template(&action.url, &merged_params, &credentials)?;
        let (initial_policy, _) = self.current_policy_and_max_bytes();
        let (parsed_url, _) = initial_policy.validate_url_for_request(&rendered_url)?;

        let skip_ssl = client_cfg.is_some_and(|cc| cc.skip_ssl_verification);
        let tls = if parsed_url.scheme == "https" {
            if skip_ssl {
                Some(self.skip_ssl_tls()?)
            } else {
                Some(match &self.config.tls {
                    Some(tls) => tls.clone(),
                    None => OutboundTls::shared()?,
                })
            }
        } else {
            None
        };

        let mut headers = BTreeMap::new();
        for (name, raw_val) in &action.headers {
            let val = render_template(raw_val, &merged_params, &credentials)?;
            headers.insert(name.to_ascii_lowercase(), val);
        }

        let body_bytes = if let Some(ref body_tmpl) = action.request_body {
            render_json_body_template(body_tmpl, &merged_params, &credentials)?.into_bytes()
        } else {
            Vec::new()
        };

        if let ConnectorProtocol::AwsSigV4 { service, region } = &connector.config.protocol {
            let aws_creds = extract_aws_credentials(&credentials)?;
            let amz_date = self
                .fixed_amz_date
                .clone()
                .unwrap_or_else(format_amz_date_now);
            let signed = sign_request(
                action.method.as_str(),
                &parsed_url.path,
                &parsed_url.query,
                &parsed_url.host_header(),
                &headers,
                &body_bytes,
                region,
                service,
                &aws_creds,
                &amz_date,
            );
            headers.insert("authorization".to_owned(), signed.authorization);
            headers.insert("x-amz-date".to_owned(), signed.amz_date);
            headers.insert("x-amz-content-sha256".to_owned(), signed.content_sha256);
            if let Some(token) = signed.security_token {
                headers.insert("x-amz-security-token".to_owned(), token);
            }
        }

        // Fail fast before waiting on a per-connector slot when the node circuit breaker is open.
        if self.breaker.state() == CircuitBreakerState::Open {
            return Err(QuorixError::CircuitBreaking {
                reason: "remote ML connector circuit breaker is open".to_owned(),
                bytes_wanted: 1,
                bytes_limit: 0,
                durability: Some("TRANSIENT".to_owned()),
            });
        }
        // Enforce the connector's max_connection before taking a node-wide slot so a slow
        // connector cannot starve other connectors, while the node semaphore stays in force above it.
        let _connector_permit = if let Some(cc) = client_cfg {
            let sem = self.connector_semaphore(&connector.id, cc.max_connection.max(1) as usize);
            Some(
                sem.acquire_owned()
                    .await
                    .map_err(|_| QuorixError::RejectedExecution {
                        reason: "remote ML connector semaphore closed".to_owned(),
                    })?,
            )
        } else {
            None
        };
        let _permit =
            self.semaphore
                .acquire()
                .await
                .map_err(|_| QuorixError::RejectedExecution {
                    reason: "remote ML connector semaphore closed".to_owned(),
                })?;
        // Re-check circuit breaker after acquiring permits so queued requests fail fast once tripped.
        let _probe = self.breaker.acquire_probe()?;

        let body_template = Bytes::from(body_bytes);
        let mut retry_schedule = match client_cfg {
            Some(cc) => RetrySchedule::from_client_config(cc),
            None => RetrySchedule::from_node_config(&self.config),
        };
        let timeouts = client_cfg.map(|cc| {
            (
                Duration::from_secs(cc.connection_timeout.max(1) as u64),
                Duration::from_secs(cc.read_timeout.max(1) as u64),
            )
        });
        let started_at = Instant::now();
        let mut attempt: u32 = 0;

        loop {
            attempt = attempt.saturating_add(1);
            // Re-read the live SSRF policy and size limit on every attempt so runtime flips to
            // `private_ip_enabled=false` take effect immediately for retries too.
            let (live_policy, live_max_response_bytes) = self.current_policy_and_max_bytes();
            let (_, live_private_matched) = live_policy.validate_url_for_request(&rendered_url)?;
            let live_private_explicit = live_policy.matches_explicit_private_pattern(&parsed_url);
            let outcome = match timeouts {
                Some((connect_timeout, read_timeout)) => {
                    send_http1_request_split_timeouts(
                        action.method,
                        &parsed_url.host,
                        parsed_url.port,
                        &parsed_url.host_header(),
                        &parsed_url.request_target(),
                        &headers,
                        body_template.clone(),
                        &live_policy,
                        live_private_matched,
                        live_private_explicit,
                        live_max_response_bytes,
                        tls.as_ref(),
                        connect_timeout,
                        read_timeout,
                        &connector.id,
                    )
                    .await
                }
                None => match tokio::time::timeout(
                    self.config.timeout,
                    send_http1_request(
                        action.method,
                        &parsed_url.host,
                        parsed_url.port,
                        &parsed_url.host_header(),
                        &parsed_url.request_target(),
                        &headers,
                        body_template.clone(),
                        &live_policy,
                        live_private_matched,
                        live_private_explicit,
                        live_max_response_bytes,
                        tls.as_ref(),
                    ),
                )
                .await
                {
                    Ok(res) => res,
                    Err(_) => Err(QuorixError::Timeout {
                        reason: format!(
                            "remote ML connector [{}] timed out after {:?}",
                            connector.id, self.config.timeout
                        ),
                    }),
                },
            };

            match outcome {
                Ok(raw_resp) => {
                    let status = raw_resp.status;
                    let raw_body = raw_resp.body;
                    if (200..300).contains(&status) {
                        self.breaker.record_success();
                        let raw_json = serde_json::from_slice::<Value>(&raw_body).ok();
                        let output = apply_post_process(
                            action.post_process_function.as_deref(),
                            raw_json.as_ref(),
                            &raw_body,
                        )?;
                        return Ok(ConnectorResponse {
                            status,
                            raw_json,
                            output,
                            raw_body,
                            attempts: attempt,
                        });
                    }
                    if raw_resp.amz_throttled {
                        let err = QuorixError::Typed {
                            status,
                            error_type: "remote_connector_throttling_exception".to_owned(),
                            reason: "Error from remote service: The request was denied due to remote server throttling. To change the retry policy and behavior, please update the connector client_config.".to_owned(),
                            caused_by: None,
                        };
                        if let Some(delay) = retry_schedule.next_delay(
                            true,
                            false,
                            started_at.elapsed(),
                            next_jitter_u64,
                        ) {
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                        self.breaker.record_failure();
                        return Err(err);
                    }
                    let sanitized_body = sanitize_error_body(
                        &raw_body,
                        self.config.error_body_preview_bytes,
                        &credentials,
                    );
                    if status == 429 || (500..600).contains(&status) {
                        let reason = if sanitized_body.is_empty() {
                            format!(
                                "remote ML connector [{}] returned HTTP {status}",
                                connector.id
                            )
                        } else {
                            format!("Error from remote service: {sanitized_body}")
                        };
                        let err = QuorixError::ServiceUnavailable { reason };
                        if let Some(delay) = retry_schedule.next_delay(
                            true,
                            false,
                            started_at.elapsed(),
                            next_jitter_u64,
                        ) {
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                        self.breaker.record_failure();
                        return Err(err);
                    }
                    // Non-retryable 4xx/3xx error does not trip the circuit breaker.
                    let reason = if (300..400).contains(&status) {
                        format!(
                            "remote ML connector [{}] received HTTP redirect {status}; redirects are not followed",
                            connector.id
                        )
                    } else if sanitized_body.is_empty() {
                        format!(
                            "remote ML connector [{}] returned non-retryable HTTP {status}",
                            connector.id
                        )
                    } else {
                        format!(
                            "remote ML connector [{}] returned non-retryable HTTP {status}: {sanitized_body}",
                            connector.id
                        )
                    };
                    return Err(QuorixError::IllegalArgument { reason });
                }
                Err(err) => {
                    let is_timeout = matches!(err, QuorixError::Timeout { .. });
                    let is_retryable =
                        matches!(err, QuorixError::Io { .. } | QuorixError::Timeout { .. });
                    if !is_retryable {
                        return Err(err);
                    }
                    if let Some(delay) = retry_schedule.next_delay(
                        true,
                        is_timeout,
                        started_at.elapsed(),
                        next_jitter_u64,
                    ) {
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    self.breaker.record_failure();
                    return Err(err);
                }
            }
        }
    }
}

fn validate_url_runtime_params(
    url_template: &str,
    base_parameters: &BTreeMap<String, Value>,
    merged_parameters: &BTreeMap<String, Value>,
) -> QuorixResult<()> {
    let mut rest = url_template;
    while let Some(start) = rest.find("${") {
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            break;
        };
        let token = after[..end].trim();
        if let Some(param_path) = token.strip_prefix("parameters.") {
            let top = param_path.split('.').next().unwrap_or(param_path);
            let merged_val = merged_parameters.get(top);
            let base_val = base_parameters.get(top);
            if merged_val != base_val
                && let Some(val) = merged_val
            {
                let text = match val {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if text
                    .bytes()
                    .any(|b| matches!(b, b'@' | b'?' | b'#' | b'\\' | b'\r' | b'\n' | b'\0' | b'%'))
                    || text.split('/').any(|seg| seg == "..")
                {
                    return Err(QuorixError::Forbidden {
                        reason: format!(
                            "runtime parameter [{param_path}] contains disallowed URL control characters"
                        ),
                    });
                }
            }
        }
        rest = &after[end + 1..];
    }
    Ok(())
}

fn sanitize_error_body(raw_body: &[u8], max_bytes: usize, creds: &ConnectorCredentials) -> String {
    if max_bytes == 0 || raw_body.is_empty() {
        return String::new();
    }
    let max_secret_len = creds
        .keys()
        .into_iter()
        .filter_map(|k| creds.get(&k).map(str::len))
        .max()
        .unwrap_or(0);
    // Redact over a window wide enough that a secret straddling `max_bytes` is never partially leaked.
    let scan_len = raw_body.len().min(max_bytes.saturating_add(max_secret_len));
    let mut text = String::from_utf8_lossy(&raw_body[..scan_len])
        .trim()
        .to_owned();
    for key in creds.keys() {
        if let Some(secret) = creds.get(&key)
            && !secret.is_empty()
        {
            text = text.replace(secret, "[REDACTED]");
        }
    }
    if text.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

fn extract_aws_credentials(creds: &ConnectorCredentials) -> QuorixResult<AwsCredentials> {
    let access_key = creds
        .get("access_key")
        .or_else(|| creds.get("aws_access_key_id"))
        .ok_or_else(|| QuorixError::Forbidden {
            reason: "missing required AWS credential [access_key]".to_owned(),
        })?;
    let secret_key = creds
        .get("secret_key")
        .or_else(|| creds.get("aws_secret_access_key"))
        .ok_or_else(|| QuorixError::Forbidden {
            reason: "missing required AWS credential [secret_key]".to_owned(),
        })?;
    let session_token = creds
        .get("session_token")
        .or_else(|| creds.get("aws_session_token"))
        .map(ToOwned::to_owned);
    Ok(AwsCredentials::new(access_key, secret_key, session_token))
}

async fn connect_first_allowed_addr(
    addrs: &[std::net::SocketAddr],
    ssrf_policy: &SsrfPolicy,
    private_pattern_matched: bool,
    private_explicit_matched: bool,
) -> QuorixResult<TcpStream> {
    if addrs.is_empty() {
        return Err(QuorixError::Io {
            reason: "connector host resolved to no addresses".to_owned(),
            caused_by: None,
        });
    }
    for addr in addrs {
        ssrf_policy.validate_ip_for_request_explicit(
            addr.ip(),
            private_pattern_matched,
            private_explicit_matched,
        )?;
    }
    let mut last_err: Option<QuorixError> = None;
    for &target_addr in addrs {
        match TcpStream::connect(target_addr).await {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                last_err = Some(QuorixError::Io {
                    reason: format!("failed to connect to [{target_addr}]: {err}"),
                    caused_by: None,
                });
            }
        }
    }
    Err(last_err.unwrap_or_else(|| QuorixError::Io {
        reason: "failed to connect to any resolved connector address".to_owned(),
        caused_by: None,
    }))
}

struct RawHttpResponse {
    status: u16,
    amz_throttled: bool,
    body: Vec<u8>,
}

async fn connect_tcp_allowed(
    host: &str,
    port: u16,
    ssrf_policy: &SsrfPolicy,
    private_pattern_matched: bool,
    private_explicit_matched: bool,
) -> QuorixResult<TcpStream> {
    // Resolve host and validate every resolved IP against SSRF policy before connecting.
    let addrs: Vec<_> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("failed to resolve connector host [{host}:{port}]: {err}"),
            caused_by: None,
        })?
        .collect();
    if addrs.is_empty() {
        return Err(QuorixError::Io {
            reason: format!("connector host [{host}:{port}] resolved to no addresses"),
            caused_by: None,
        });
    }
    connect_first_allowed_addr(
        &addrs,
        ssrf_policy,
        private_pattern_matched,
        private_explicit_matched,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn send_http1_request(
    method: HttpMethod,
    host: &str,
    port: u16,
    host_header: &str,
    request_target: &str,
    headers: &BTreeMap<String, String>,
    body: Bytes,
    ssrf_policy: &SsrfPolicy,
    private_pattern_matched: bool,
    private_explicit_matched: bool,
    max_response_bytes: usize,
    tls: Option<&OutboundTls>,
) -> QuorixResult<RawHttpResponse> {
    let stream = connect_tcp_allowed(
        host,
        port,
        ssrf_policy,
        private_pattern_matched,
        private_explicit_matched,
    )
    .await?;
    match tls {
        Some(tls) => {
            let secure = tls
                .connect(stream, host)
                .await
                .map_err(|err| QuorixError::Io {
                    reason: format!("TLS handshake with [{host}] failed: {err}"),
                    caused_by: None,
                })?;
            exchange(
                secure,
                method,
                host_header,
                request_target,
                headers,
                body,
                max_response_bytes,
            )
            .await
        }
        None => {
            exchange(
                stream,
                method,
                host_header,
                request_target,
                headers,
                body,
                max_response_bytes,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn send_http1_request_split_timeouts(
    method: HttpMethod,
    host: &str,
    port: u16,
    host_header: &str,
    request_target: &str,
    headers: &BTreeMap<String, String>,
    body: Bytes,
    ssrf_policy: &SsrfPolicy,
    private_pattern_matched: bool,
    private_explicit_matched: bool,
    max_response_bytes: usize,
    tls: Option<&OutboundTls>,
    connect_timeout: Duration,
    read_timeout: Duration,
    connector_id: &str,
) -> QuorixResult<RawHttpResponse> {
    let connect_deadline = tokio::time::Instant::now() + connect_timeout;
    let stream = match tokio::time::timeout_at(
        connect_deadline,
        connect_tcp_allowed(
            host,
            port,
            ssrf_policy,
            private_pattern_matched,
            private_explicit_matched,
        ),
    )
    .await
    {
        Ok(Ok(stream)) => stream,
        Ok(Err(err)) => return Err(err),
        Err(_) => {
            return Err(QuorixError::Timeout {
                reason: format!(
                    "remote ML connector [{connector_id}] connection timed out after {connect_timeout:?}"
                ),
            });
        }
    };
    let read_res = match tls {
        Some(tls) => {
            let secure = match tokio::time::timeout_at(connect_deadline, tls.connect(stream, host))
                .await
            {
                Ok(Ok(secure)) => secure,
                Ok(Err(err)) => {
                    return Err(QuorixError::Io {
                        reason: format!("TLS handshake with [{host}] failed: {err}"),
                        caused_by: None,
                    });
                }
                Err(_) => {
                    return Err(QuorixError::Timeout {
                        reason: format!(
                            "remote ML connector [{connector_id}] connection timed out after {connect_timeout:?}"
                        ),
                    });
                }
            };
            tokio::time::timeout(
                read_timeout,
                exchange(
                    secure,
                    method,
                    host_header,
                    request_target,
                    headers,
                    body,
                    max_response_bytes,
                ),
            )
            .await
        }
        None => {
            tokio::time::timeout(
                read_timeout,
                exchange(
                    stream,
                    method,
                    host_header,
                    request_target,
                    headers,
                    body,
                    max_response_bytes,
                ),
            )
            .await
        }
    };
    match read_res {
        Ok(res) => res,
        Err(_) => Err(QuorixError::Timeout {
            reason: format!(
                "remote ML connector [{connector_id}] read timed out after {read_timeout:?}"
            ),
        }),
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[allow(clippy::too_many_arguments)]
async fn exchange<IO>(
    stream: IO,
    method: HttpMethod,
    host_header: &str,
    request_target: &str,
    headers: &BTreeMap<String, String>,
    body: Bytes,
    max_response_bytes: usize,
) -> QuorixResult<RawHttpResponse>
where
    IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP/1.1 handshake failed: {err}"),
            caused_by: None,
        })?;

    // Aborting on drop immediately closes the outbound socket when the caller cancels or times out.
    let _conn_guard = AbortOnDrop(tokio::spawn(async move {
        let _ = conn.await;
    }));

    let hyper_method = match method {
        HttpMethod::Get => Method::GET,
        HttpMethod::Post => Method::POST,
        HttpMethod::Put => Method::PUT,
    };

    let mut builder = Request::builder()
        .method(hyper_method)
        .uri(request_target)
        .header("host", host_header)
        .header("content-length", body.len().to_string());

    for (name, val) in headers {
        if name == "host" || name == "content-length" || name == "transfer-encoding" {
            continue;
        }
        let h_name = HeaderName::from_bytes(name.as_bytes()).map_err(|err| {
            QuorixError::IllegalArgument {
                reason: format!("invalid header name [{name}]: {err}"),
            }
        })?;
        let h_val = HeaderValue::from_str(val).map_err(|err| QuorixError::IllegalArgument {
            reason: format!("invalid header value for [{name}]: {err}"),
        })?;
        builder = builder.header(h_name, h_val);
    }

    let req = builder
        .body(SimpleBytesBody { data: Some(body) })
        .map_err(|err| QuorixError::IllegalArgument {
            reason: format!("failed to construct HTTP request: {err}"),
        })?;

    let mut resp = sender
        .send_request(req)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP request failed: {err}"),
            caused_by: None,
        })?;

    let status = resp.status().as_u16();
    let amz_throttled = resp
        .headers()
        .get_all("x-amzn-errortype")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|s| s.starts_with("ThrottlingException"));
    let mut collected = Vec::new();
    let mut resp_body = resp.body_mut();

    while let Some(frame_res) =
        std::future::poll_fn(|cx| Pin::new(&mut resp_body).poll_frame(cx)).await
    {
        let frame = frame_res.map_err(|err| QuorixError::Io {
            reason: format!("failed reading HTTP response body: {err}"),
            caused_by: None,
        })?;
        if let Ok(chunk) = frame.into_data() {
            if collected.len().saturating_add(chunk.len()) > max_response_bytes {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "remote ML connector response exceeded max_response_bytes ({max_response_bytes})"
                    ),
                });
            }
            collected.extend_from_slice(&chunk);
        }
    }

    Ok(RawHttpResponse {
        status,
        amz_throttled,
        body: collected,
    })
}

struct SimpleBytesBody {
    data: Option<Bytes>,
}

impl Body for SimpleBytesBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.data.take() {
            Some(bytes) if !bytes.is_empty() => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            _ => Poll::Ready(None),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.data.as_ref().is_none_or(Bytes::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_error_body_redacts_secret_straddling_limit() {
        let secret = "sk-topsecret-12345";
        let prefix = "x".repeat(10);
        let body = format!("{prefix}{secret}tail");
        let creds = ConnectorCredentials::new().with("api_key", secret);
        let sanitized = sanitize_error_body(body.as_bytes(), 16, &creds);
        assert!(
            !sanitized.contains("sk-top"),
            "partial secret leaked: {sanitized}"
        );
        assert!(sanitized.len() <= 16);
    }

    #[test]
    fn validate_url_runtime_params_blocks_injection_chars() {
        let mut base = BTreeMap::new();
        base.insert("model".to_owned(), Value::String("m1".to_owned()));
        let url = "https://api.example.com/v1/${parameters.model}/predict";

        let mut ok_merged = base.clone();
        ok_merged.insert("model".to_owned(), Value::String("embed-v2".to_owned()));
        assert!(validate_url_runtime_params(url, &base, &ok_merged).is_ok());

        for bad in ["a/../b", "a?b=1", "a#frag", "a@evil", "a\\b", "a%2e%2e"] {
            let mut bad_merged = base.clone();
            bad_merged.insert("model".to_owned(), Value::String(bad.to_owned()));
            assert!(
                validate_url_runtime_params(url, &base, &bad_merged).is_err(),
                "param {bad:?} must fail"
            );
        }
    }

    #[test]
    fn half_open_breaker_permits_single_probe_and_releases_on_drop() {
        let breaker = CircuitBreaker::new(1, Duration::ZERO);
        breaker.record_failure();
        assert_eq!(breaker.state(), CircuitBreakerState::HalfOpen);

        let probe = breaker.acquire_probe().expect("first probe allowed");
        assert!(breaker.acquire_probe().is_err(), "second probe blocked");
        drop(probe);

        let probe2 = breaker
            .acquire_probe()
            .expect("probe slot released on drop");
        drop(probe2);
        breaker.record_success();
        assert_eq!(breaker.state(), CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn connect_first_allowed_addr_falls_through_and_blocks_mixed_list() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let live_addr = listener.local_addr().expect("live");

        // Grab and immediately release an ephemeral port so the first address refuses connections.
        let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind closed");
        let closed_addr = closed_listener.local_addr().expect("closed");
        drop(closed_listener);

        let policy =
            SsrfPolicy::for_tests_with_patterns([r"http://127\.0\.0\.1:.*"]).expect("policy");
        let stream = connect_first_allowed_addr(&[closed_addr, live_addr], &policy, true, false)
            .await
            .expect("must fall through to second allowed address");
        drop(stream);

        let blocked: std::net::SocketAddr = "169.254.169.254:80".parse().expect("addr");
        assert!(
            connect_first_allowed_addr(&[live_addr, blocked], &policy, false, false)
                .await
                .is_err(),
            "mixed list containing a blocked IP must fail before connecting"
        );
    }

    #[tokio::test]
    async fn dropping_exchange_closes_outbound_socket() {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (seen_tx, seen_rx) = tokio::sync::oneshot::channel();
        let (eof_tx, eof_rx) = tokio::sync::oneshot::channel();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = [0u8; 512];
            let _ = sock.read(&mut buf).await.expect("read req");
            let _ = seen_tx.send(());
            let mut tail = [0u8; 16];
            let n = sock.read(&mut tail).await.unwrap_or(0);
            let _ = eof_tx.send(n);
        });

        let stream = TcpStream::connect(addr).await.expect("connect");
        let host = addr.to_string();
        let headers = BTreeMap::new();
        let mut fut = Box::pin(exchange(
            stream,
            HttpMethod::Post,
            &host,
            "/hang",
            &headers,
            Bytes::from_static(b"{}"),
            1024,
        ));
        tokio::select! {
            _ = &mut fut => panic!("hanging server must not answer"),
            _ = seen_rx => {}
        }
        drop(fut);
        let n = eof_rx.await.expect("eof");
        assert_eq!(n, 0, "outbound socket must close on drop");
    }
}
