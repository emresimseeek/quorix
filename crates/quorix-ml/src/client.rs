//! Async pure-Rust HTTP/1.1 client with SSRF checks, AWS SigV4 signing, bounded retries,
//! concurrency limiting, and a per-client circuit breaker.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use hyper::body::{Body, Bytes, Frame};
use hyper::header::{HeaderName, HeaderValue};
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use quorix_common::outbound_tls::OutboundTls;
use quorix_common::{QuorixError, QuorixResult};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::sync::Semaphore;

use crate::connector::{
    ActionType, Connector, ConnectorProtocol, HttpMethod, extract_jsonpath, render_template,
};
use crate::credentials::{ConnectorCredentials, KeyEncryptionProvider, NodeRoleSet};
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
}

#[derive(Debug)]
struct CircuitBreaker {
    failure_threshold: u32,
    reset_timeout: Duration,
    inner: Mutex<BreakerInner>,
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
        }
        guard.state
    }

    fn check_allow(&self) -> QuorixResult<()> {
        match self.state() {
            CircuitBreakerState::Closed | CircuitBreakerState::HalfOpen => Ok(()),
            CircuitBreakerState::Open => Err(QuorixError::CircuitBreaking {
                reason: "remote ML connector circuit breaker is open".to_owned(),
                bytes_wanted: 1,
                bytes_limit: 0,
                durability: Some("TRANSIENT".to_owned()),
            }),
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

/// Pure-Rust async HTTP/1.1 remote ML/LLM connector execution client.
#[derive(Clone)]
pub struct RemoteConnectorClient {
    config: RemoteClientConfig,
    semaphore: Arc<Semaphore>,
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
        Self {
            config,
            semaphore: Arc::new(Semaphore::new(max_conc)),
            breaker: Arc::new(CircuitBreaker::new(threshold, reset)),
            fixed_amz_date: None,
        }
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
        let mut merged_params = connector.config.parameters.clone();
        for (k, v) in runtime_parameters {
            merged_params.insert(k.clone(), v.clone());
        }

        let rendered_url = render_template(&action.url, &merged_params, &credentials)?;
        let parsed_url = self.config.ssrf_policy.validate_url(&rendered_url)?;

        let tls = if parsed_url.scheme == "https" {
            Some(match &self.config.tls {
                Some(tls) => tls.clone(),
                None => OutboundTls::shared()?,
            })
        } else {
            None
        };

        let mut headers = BTreeMap::new();
        for (name, raw_val) in &action.headers {
            let val = render_template(raw_val, &merged_params, &credentials)?;
            headers.insert(name.to_ascii_lowercase(), val);
        }

        let body_bytes = if let Some(ref body_tmpl) = action.request_body {
            render_template(body_tmpl, &merged_params, &credentials)?.into_bytes()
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

        self.breaker.check_allow()?;
        let _permit =
            self.semaphore
                .acquire()
                .await
                .map_err(|_| QuorixError::RejectedExecution {
                    reason: "remote ML connector semaphore closed".to_owned(),
                })?;

        let max_attempts = self.config.max_retries.saturating_add(1);
        let mut last_err: Option<QuorixError> = None;

        for attempt in 1..=max_attempts {
            match tokio::time::timeout(
                self.config.timeout,
                send_http1_request(
                    action.method,
                    &parsed_url.host,
                    parsed_url.port,
                    &parsed_url.host_header(),
                    &parsed_url.request_target(),
                    &headers,
                    Bytes::from(body_bytes.clone()),
                    &self.config.ssrf_policy,
                    self.config.max_response_bytes,
                    tls.as_ref(),
                ),
            )
            .await
            {
                Ok(Ok((status, raw_body))) => {
                    if (200..300).contains(&status) {
                        self.breaker.record_success();
                        let raw_json = serde_json::from_slice::<Value>(&raw_body).ok();
                        let output = match (&action.post_process_function, &raw_json) {
                            (Some(expr), Some(json)) => extract_jsonpath(json, expr),
                            (None, Some(json)) => Some(json.clone()),
                            _ => None,
                        };
                        return Ok(ConnectorResponse {
                            status,
                            raw_json,
                            output,
                            raw_body,
                            attempts: attempt,
                        });
                    }
                    if status == 429 || (500..600).contains(&status) {
                        last_err = Some(QuorixError::ServiceUnavailable {
                            reason: format!(
                                "remote ML connector [{}] returned HTTP {status}",
                                connector.id
                            ),
                        });
                        if attempt < max_attempts {
                            tokio::time::sleep(self.backoff_for_attempt(attempt)).await;
                            continue;
                        }
                        self.breaker.record_failure();
                    } else {
                        // Non-retryable 4xx client error does not trip the circuit breaker.
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "remote ML connector [{}] returned non-retryable HTTP {status}",
                                connector.id
                            ),
                        });
                    }
                }
                Ok(Err(err)) => {
                    let is_ssrf = matches!(err, QuorixError::Forbidden { .. });
                    if is_ssrf {
                        return Err(err);
                    }
                    last_err = Some(err);
                    if attempt < max_attempts {
                        tokio::time::sleep(self.backoff_for_attempt(attempt)).await;
                        continue;
                    }
                    self.breaker.record_failure();
                }
                Err(_) => {
                    last_err = Some(QuorixError::Timeout {
                        reason: format!(
                            "remote ML connector [{}] timed out after {:?}",
                            connector.id, self.config.timeout
                        ),
                    });
                    if attempt < max_attempts {
                        tokio::time::sleep(self.backoff_for_attempt(attempt)).await;
                        continue;
                    }
                    self.breaker.record_failure();
                }
            }
        }

        Err(last_err.unwrap_or_else(|| QuorixError::ServiceUnavailable {
            reason: format!("remote ML connector [{}] failed", connector.id),
        }))
    }

    fn backoff_for_attempt(&self, attempt: u32) -> Duration {
        let shift = attempt.saturating_sub(1).min(16);
        let mult = 1u32 << shift;
        self.config
            .base_backoff
            .saturating_mul(mult)
            .min(self.config.max_backoff)
    }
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
    max_response_bytes: usize,
    tls: Option<&OutboundTls>,
) -> QuorixResult<(u16, Vec<u8>)> {
    // Resolve host and validate every resolved IP against SSRF policy before connecting.
    let addrs: Vec<_> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("failed to resolve connector host [{host}:{port}]: {err}"),
            caused_by: None,
        })?
        .collect();

    let Some(target_addr) = addrs.first().copied() else {
        return Err(QuorixError::Io {
            reason: format!("connector host [{host}:{port}] resolved to no addresses"),
            caused_by: None,
        });
    };
    for addr in &addrs {
        ssrf_policy.validate_ip(addr.ip())?;
    }

    let stream = TcpStream::connect(target_addr)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("failed to connect to [{target_addr}]: {err}"),
            caused_by: None,
        })?;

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
async fn exchange<IO>(
    stream: IO,
    method: HttpMethod,
    host_header: &str,
    request_target: &str,
    headers: &BTreeMap<String, String>,
    body: Bytes,
    max_response_bytes: usize,
) -> QuorixResult<(u16, Vec<u8>)>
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

    tokio::spawn(async move {
        let _ = conn.await;
    });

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
        if name == "host" || name == "content-length" {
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

    Ok((status, collected))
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
