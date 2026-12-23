//! Outbound notification delivery engine (HTTP/1.1 Webhook/Slack/Teams/Chime/SNS + SMTP),
//! deterministic idempotency headers, SSRF checks, bounded retry queue, and Dead-Letter Queue.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use quorix_common::outbound_tls::{OutboundTls, read_line_bounded};
use quorix_common::{QuorixClock, QuorixError, QuorixResult, SystemClock};
use quorix_ml::{AwsCredentials, ParsedUrl, format_amz_date_now, sign_request};

use super::config::{
    NotificationConfig, NotificationConfigBody, NotificationConfigStore, NotificationsSsrfPolicy,
    SmtpMethod, WebhookConfig,
};
use super::json::NotifyJson;

/// Deterministic idempotency header attached to every outbound notification attempt.
pub const IDEMPOTENCY_HEADER: &str = "X-Quorix-Idempotency-Key";

/// Payload dispatched to a configured notification channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotificationMessage {
    /// Short notification title / email subject.
    pub title: String,
    /// Notification body text.
    pub message: String,
    /// Optional caller-supplied idempotency key (computed deterministically when omitted).
    pub idempotency_key: Option<String>,
}

impl NotificationMessage {
    /// Constructs a message with automatic deterministic idempotency key derivation.
    #[must_use]
    pub fn new(title: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            message: message.into(),
            idempotency_key: None,
        }
    }

    /// Attaches an explicit idempotency key.
    #[must_use]
    pub fn with_idempotency_key(mut self, key: impl Into<String>) -> Self {
        self.idempotency_key = Some(key.into());
        self
    }

    /// Returns the explicit key or a deterministic FNV-1a key derived from `(config_id, title, message)`.
    #[must_use]
    pub fn resolved_idempotency_key(&self, config_id: &str) -> String {
        if let Some(ref key) = self.idempotency_key
            && !key.trim().is_empty()
        {
            return key.clone();
        }
        let hash = fnv1a_64(&[
            config_id.as_bytes(),
            b"\0",
            self.title.as_bytes(),
            b"\0",
            self.message.as_bytes(),
        ]);
        format!("qnx-{hash:016x}")
    }
}

/// Permanently failed delivery recorded in the bounded Dead-Letter Queue (DLQ).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeadLetterEntry {
    /// Target notification config identifier.
    pub config_id: String,
    /// Deterministic idempotency key used for all attempts.
    pub idempotency_key: String,
    /// Total attempts executed before giving up.
    pub attempts: u32,
    /// Last delivery error description.
    pub last_error: String,
    /// Epoch timestamp (ms) when the entry was moved to the DLQ.
    pub failed_at_ms: u64,
}

/// Outcome of delivering a notification message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryOutcome {
    /// Delivery succeeded with an HTTP 2xx or SMTP 250/221 response.
    Delivered {
        /// Status code returned by the remote endpoint.
        status_code: u16,
        /// Number of attempts executed (1-based).
        attempts: u32,
        /// Deterministic idempotency key sent on every attempt.
        idempotency_key: String,
    },
    /// Delivery failed permanently and was recorded in the DLQ.
    DeadLettered(DeadLetterEntry),
}

/// Tuning parameters for [`NotificationDispatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatcherConfig {
    /// Bounded mpsc queue capacity (enqueuing beyond this fails fast without blocking).
    pub max_queue_depth: usize,
    /// Maximum retry attempts after the initial attempt.
    pub max_retries: u32,
    /// Initial exponential backoff delay in milliseconds.
    pub base_backoff_ms: u64,
    /// Maximum exponential backoff delay in milliseconds.
    pub max_backoff_ms: u64,
    /// Per-attempt connect/read/write timeout in milliseconds.
    pub attempt_timeout_ms: u64,
    /// Maximum number of entries retained in the in-memory Dead-Letter Queue.
    pub max_dlq_entries: usize,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: 1024,
            max_retries: 3,
            base_backoff_ms: 50,
            max_backoff_ms: 2_000,
            attempt_timeout_ms: 5_000,
            max_dlq_entries: 1024,
        }
    }
}

/// Address policy and TLS client of one delivery attempt.
struct Net<'a> {
    ssrf: &'a NotificationsSsrfPolicy,
    tls: Option<&'a OutboundTls>,
}

impl Net<'_> {
    fn tls(&self) -> Result<OutboundTls, AttemptError> {
        match self.tls {
            Some(tls) => Ok(tls.clone()),
            None => OutboundTls::shared().map_err(|e| AttemptError::permanent(format!("{e}"))),
        }
    }
}

struct QueuedNotification {
    config_id: String,
    message: NotificationMessage,
}

struct AttemptError {
    retryable: bool,
    reason: String,
}

impl AttemptError {
    fn retryable(reason: impl Into<String>) -> Self {
        Self {
            retryable: true,
            reason: reason.into(),
        }
    }

    fn permanent(reason: impl Into<String>) -> Self {
        Self {
            retryable: false,
            reason: reason.into(),
        }
    }
}

/// Non-blocking notification dispatcher with a bounded retry queue and Dead-Letter Queue.
pub struct NotificationDispatcher {
    store: Arc<NotificationConfigStore>,
    config: DispatcherConfig,
    clock: Arc<dyn QuorixClock>,
    dlq: Arc<Mutex<VecDeque<DeadLetterEntry>>>,
    delivered_count: Arc<AtomicU64>,
    dlq_count: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    sender: Option<mpsc::SyncSender<QueuedNotification>>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for NotificationDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotificationDispatcher")
            .field("max_queue_depth", &self.config.max_queue_depth)
            .field("max_retries", &self.config.max_retries)
            .field("delivered_count", &self.delivered_count())
            .field("dlq_count", &self.dlq_count())
            .finish()
    }
}

impl NotificationDispatcher {
    /// Creates a dispatcher and spawns its background delivery worker thread.
    #[must_use]
    pub fn new(store: Arc<NotificationConfigStore>, config: DispatcherConfig) -> Self {
        Self::with_clock(store, config, Arc::new(SystemClock::new()))
    }

    /// Creates a dispatcher using a custom [`QuorixClock`].
    #[must_use]
    pub fn with_clock(
        store: Arc<NotificationConfigStore>,
        config: DispatcherConfig,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        let queue_cap = config.max_queue_depth.max(1);
        let (tx, rx) = mpsc::sync_channel::<QueuedNotification>(queue_cap);
        let dlq = Arc::new(Mutex::new(VecDeque::with_capacity(
            config.max_dlq_entries.min(256),
        )));
        let delivered_count = Arc::new(AtomicU64::new(0));
        let dlq_count = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));

        let worker_store = Arc::clone(&store);
        let worker_cfg = config.clone();
        let worker_clock = Arc::clone(&clock);
        let worker_dlq = Arc::clone(&dlq);
        let worker_delivered = Arc::clone(&delivered_count);
        let worker_dlq_count = Arc::clone(&dlq_count);
        let worker_shutdown = Arc::clone(&shutdown);

        let worker = thread::Builder::new()
            .name("quorix-notify".to_owned())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    if worker_shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    let outcome = deliver_with_retries(
                        &worker_store,
                        &worker_cfg,
                        worker_clock.as_ref(),
                        &item.config_id,
                        &item.message,
                    );
                    match outcome {
                        DeliveryOutcome::Delivered { .. } => {
                            worker_delivered.fetch_add(1, Ordering::Relaxed);
                        }
                        DeliveryOutcome::DeadLettered(entry) => {
                            record_dlq(&worker_dlq, worker_cfg.max_dlq_entries, entry);
                            worker_dlq_count.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            })
            .ok();

        Self {
            store,
            config,
            clock,
            dlq,
            delivered_count,
            dlq_count,
            shutdown,
            sender: Some(tx),
            worker,
        }
    }

    /// Returns a reference to the backing config store.
    #[must_use]
    pub fn store(&self) -> Arc<NotificationConfigStore> {
        Arc::clone(&self.store)
    }

    /// Non-blocking enqueue onto the bounded retry queue.
    ///
    /// Returns immediately with `Err(CircuitBreaking)` if the queue is full so slow or down
    /// external webhooks never stall the Job Scheduler.
    pub fn enqueue(&self, config_id: &str, message: NotificationMessage) -> QuorixResult<String> {
        let idempotency_key = message.resolved_idempotency_key(config_id);
        let msg = message.with_idempotency_key(idempotency_key.clone());
        let sender = self
            .sender
            .as_ref()
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: "notification dispatcher is shutting down".to_owned(),
            })?;
        sender
            .try_send(QueuedNotification {
                config_id: config_id.to_owned(),
                message: msg,
            })
            .map_err(|err| match err {
                mpsc::TrySendError::Full(_) => QuorixError::CircuitBreaking {
                    reason: format!(
                        "notification retry queue is full (capacity {})",
                        self.config.max_queue_depth
                    ),
                    bytes_wanted: self.config.max_queue_depth.saturating_add(1) as u64,
                    bytes_limit: self.config.max_queue_depth as u64,
                    durability: Some("TRANSIENT".to_owned()),
                },
                mpsc::TrySendError::Disconnected(_) => QuorixError::ServiceUnavailable {
                    reason: "notification worker disconnected".to_owned(),
                },
            })?;
        Ok(idempotency_key)
    }

    /// Synchronously delivers a notification with bounded exponential backoff retries (used by
    /// `/_plugins/_notifications/feature/test/{config_id}`).
    pub fn deliver_now(&self, config_id: &str, message: &NotificationMessage) -> DeliveryOutcome {
        let outcome = deliver_with_retries(
            &self.store,
            &self.config,
            self.clock.as_ref(),
            config_id,
            message,
        );
        match &outcome {
            DeliveryOutcome::Delivered { .. } => {
                self.delivered_count.fetch_add(1, Ordering::Relaxed);
            }
            DeliveryOutcome::DeadLettered(entry) => {
                record_dlq(&self.dlq, self.config.max_dlq_entries, entry.clone());
                self.dlq_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        outcome
    }

    /// Returns a snapshot of entries currently in the Dead-Letter Queue.
    #[must_use]
    pub fn dead_letters(&self) -> Vec<DeadLetterEntry> {
        self.dlq
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Returns total successful deliveries observed by this dispatcher.
    #[must_use]
    pub fn delivered_count(&self) -> u64 {
        self.delivered_count.load(Ordering::Acquire)
    }

    /// Returns total deliveries moved to the Dead-Letter Queue.
    #[must_use]
    pub fn dlq_count(&self) -> u64 {
        self.dlq_count.load(Ordering::Acquire)
    }
}

impl Drop for NotificationDispatcher {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.sender.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn record_dlq(dlq: &Mutex<VecDeque<DeadLetterEntry>>, max_entries: usize, entry: DeadLetterEntry) {
    let mut guard = dlq
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if max_entries > 0 {
        while guard.len() >= max_entries {
            guard.pop_front();
        }
        guard.push_back(entry);
    }
}

fn deliver_with_retries(
    store: &NotificationConfigStore,
    dispatcher_cfg: &DispatcherConfig,
    clock: &dyn QuorixClock,
    config_id: &str,
    message: &NotificationMessage,
) -> DeliveryOutcome {
    let idempotency_key = message.resolved_idempotency_key(config_id);
    let Some(cfg) = store.get(config_id) else {
        return DeliveryOutcome::DeadLettered(DeadLetterEntry {
            config_id: config_id.to_owned(),
            idempotency_key,
            attempts: 0,
            last_error: format!("notification config [{config_id}] not found"),
            failed_at_ms: clock.now_unix_ms(),
        });
    };
    if !cfg.is_enabled {
        return DeliveryOutcome::DeadLettered(DeadLetterEntry {
            config_id: config_id.to_owned(),
            idempotency_key,
            attempts: 0,
            last_error: format!("notification config [{config_id}] is disabled"),
            failed_at_ms: clock.now_unix_ms(),
        });
    }

    let max_retries = match &cfg.body {
        NotificationConfigBody::Webhook(w) => w.max_retry.unwrap_or(dispatcher_cfg.max_retries),
        _ => dispatcher_cfg.max_retries,
    };
    let max_attempts = max_retries.saturating_add(1);
    let timeout = Duration::from_millis(dispatcher_cfg.attempt_timeout_ms.max(50));

    let mut attempts = 0u32;
    let mut last_error = String::new();
    while attempts < max_attempts {
        attempts += 1;
        match execute_single_attempt(store, &cfg, message, &idempotency_key, timeout) {
            Ok(status_code) => {
                return DeliveryOutcome::Delivered {
                    status_code,
                    attempts,
                    idempotency_key,
                };
            }
            Err(err) => {
                last_error = err.reason;
                if !err.retryable || attempts >= max_attempts {
                    break;
                }
                let shift = (attempts - 1).min(16);
                let backoff_ms = dispatcher_cfg
                    .base_backoff_ms
                    .saturating_mul(1u64 << shift)
                    .min(dispatcher_cfg.max_backoff_ms);
                if backoff_ms > 0 {
                    thread::sleep(Duration::from_millis(backoff_ms));
                }
            }
        }
    }

    DeliveryOutcome::DeadLettered(DeadLetterEntry {
        config_id: config_id.to_owned(),
        idempotency_key,
        attempts,
        last_error,
        failed_at_ms: clock.now_unix_ms(),
    })
}

fn execute_single_attempt(
    store: &NotificationConfigStore,
    cfg: &NotificationConfig,
    message: &NotificationMessage,
    idempotency_key: &str,
    timeout: Duration,
) -> Result<u16, AttemptError> {
    let ssrf = &Net {
        ssrf: store.ssrf_policy(),
        tls: store.tls_override(),
    };
    match &cfg.body {
        NotificationConfigBody::Webhook(w) => {
            deliver_webhook(store, cfg, w, message, idempotency_key, ssrf, timeout)
        }
        NotificationConfigBody::Slack(s) => {
            let mut body = NotifyJson::object();
            body.insert(
                "text",
                NotifyJson::string(format!("{}\n{}", message.title, message.message)),
            );
            send_http_json(
                ssrf,
                "POST",
                &s.url,
                BTreeMap::new(),
                body.to_json_string().into_bytes(),
                idempotency_key,
                timeout,
            )
        }
        NotificationConfigBody::MicrosoftTeams(t) => {
            let mut body = NotifyJson::object();
            body.insert("title", NotifyJson::string(&message.title));
            body.insert("text", NotifyJson::string(&message.message));
            send_http_json(
                ssrf,
                "POST",
                &t.url,
                BTreeMap::new(),
                body.to_json_string().into_bytes(),
                idempotency_key,
                timeout,
            )
        }
        NotificationConfigBody::Chime(c) => {
            let mut body = NotifyJson::object();
            body.insert(
                "Content",
                NotifyJson::string(format!("{}\n{}", message.title, message.message)),
            );
            send_http_json(
                ssrf,
                "POST",
                &c.url,
                BTreeMap::new(),
                body.to_json_string().into_bytes(),
                idempotency_key,
                timeout,
            )
        }
        NotificationConfigBody::Sns(s) => {
            let endpoint = s.resolved_endpoint_url();
            let parsed = ssrf
                .ssrf
                .validate_url(&endpoint)
                .map_err(|e| AttemptError::permanent(format!("{e}")))?;
            let creds = store
                .resolve_aws_credentials(cfg, s.access_key_id.as_deref())
                .map_err(|e| AttemptError::permanent(format!("{e}")))?;

            let mut payload = NotifyJson::object();
            payload.insert("Action", NotifyJson::string("Publish"));
            payload.insert("TopicArn", NotifyJson::string(&s.topic_arn));
            payload.insert("Subject", NotifyJson::string(&message.title));
            payload.insert("Message", NotifyJson::string(&message.message));
            payload.insert(
                "MessageDeduplicationId",
                NotifyJson::string(idempotency_key),
            );
            let body = payload.to_json_string().into_bytes();

            let mut headers = BTreeMap::new();
            headers.insert("content-type".to_owned(), "application/json".to_owned());
            headers.insert(
                IDEMPOTENCY_HEADER.to_ascii_lowercase(),
                idempotency_key.to_owned(),
            );
            attach_sigv4_headers(
                &mut headers,
                "POST",
                &parsed,
                &body,
                &s.region,
                "sns",
                &creds,
            );
            send_http_raw(
                ssrf,
                "POST",
                &parsed,
                &headers,
                &body,
                idempotency_key,
                timeout,
            )
        }
        NotificationConfigBody::Email(email) => {
            let account = store.get(&email.email_account_id).ok_or_else(|| {
                AttemptError::permanent(format!(
                    "email account [{}] not found",
                    email.email_account_id
                ))
            })?;
            let recipients = store.resolve_email_recipients(email);
            if recipients.is_empty() {
                return Err(AttemptError::permanent("email config has no recipients"));
            }
            match &account.body {
                NotificationConfigBody::SmtpAccount(smtp) => {
                    ssrf.ssrf
                        .validate_host(&smtp.host)
                        .map_err(|e| AttemptError::permanent(format!("{e}")))?;
                    send_smtp(
                        ssrf,
                        &smtp.host,
                        smtp.port,
                        smtp.method,
                        &smtp.from_address,
                        &recipients,
                        &message.title,
                        &message.message,
                        idempotency_key,
                        timeout,
                    )
                }
                NotificationConfigBody::SesAccount(_) => Err(AttemptError::permanent(
                    "SES delivery requires configured AWS SES HTTP endpoint",
                )),
                other => Err(AttemptError::permanent(format!(
                    "config [{}] is not an email account (found {})",
                    email.email_account_id,
                    other.config_type().as_str()
                ))),
            }
        }
        other => Err(AttemptError::permanent(format!(
            "notification config type [{}] is not directly deliverable",
            other.config_type().as_str()
        ))),
    }
}

fn deliver_webhook(
    store: &NotificationConfigStore,
    cfg: &NotificationConfig,
    webhook: &WebhookConfig,
    message: &NotificationMessage,
    idempotency_key: &str,
    ssrf: &Net<'_>,
    timeout: Duration,
) -> Result<u16, AttemptError> {
    let mut headers = webhook.header_params.clone();
    if let Some(secret) = store
        .decrypt_secret(cfg, "auth_token")
        .map_err(|e| AttemptError::permanent(format!("{e}")))?
        && let Ok(token) = secret.as_str()
    {
        headers.insert("Authorization".to_owned(), format!("Bearer {token}"));
    }
    let mut payload = NotifyJson::object();
    payload.insert("title", NotifyJson::string(&message.title));
    payload.insert("message", NotifyJson::string(&message.message));
    payload.insert("idempotency_key", NotifyJson::string(idempotency_key));
    send_http_json(
        ssrf,
        webhook.method.as_str(),
        &webhook.url,
        headers,
        payload.to_json_string().into_bytes(),
        idempotency_key,
        timeout,
    )
}

fn attach_sigv4_headers(
    headers: &mut BTreeMap<String, String>,
    method: &str,
    parsed: &ParsedUrl,
    body: &[u8],
    region: &str,
    service: &str,
    creds: &AwsCredentials,
) {
    let amz_date = format_amz_date_now();
    let host = parsed.host_header();
    let signed = sign_request(
        method,
        &parsed.path,
        &parsed.query,
        &host,
        headers,
        body,
        region,
        service,
        creds,
        &amz_date,
    );
    headers.insert("authorization".to_owned(), signed.authorization);
    headers.insert("x-amz-date".to_owned(), signed.amz_date);
    headers.insert("x-amz-content-sha256".to_owned(), signed.content_sha256);
    if let Some(token) = signed.security_token {
        headers.insert("x-amz-security-token".to_owned(), token);
    }
}

fn send_http_json(
    ssrf: &Net<'_>,
    method: &str,
    url: &str,
    mut headers: BTreeMap<String, String>,
    body: Vec<u8>,
    idempotency_key: &str,
    timeout: Duration,
) -> Result<u16, AttemptError> {
    let parsed = ssrf
        .ssrf
        .validate_url(url)
        .map_err(|e| AttemptError::permanent(format!("{e}")))?;
    headers
        .entry("Content-Type".to_owned())
        .or_insert_with(|| "application/json".to_owned());
    send_http_raw(
        ssrf,
        method,
        &parsed,
        &headers,
        &body,
        idempotency_key,
        timeout,
    )
}

fn reject_crlf_or_nul(label: &str, value: &str) -> Result<(), AttemptError> {
    if value.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0')) {
        return Err(AttemptError::permanent(format!(
            "notification {label} must not contain CR, LF, or NUL bytes"
        )));
    }
    Ok(())
}

fn send_http_raw(
    net: &Net<'_>,
    method: &str,
    parsed: &ParsedUrl,
    headers: &BTreeMap<String, String>,
    body: &[u8],
    idempotency_key: &str,
    timeout: Duration,
) -> Result<u16, AttemptError> {
    reject_crlf_or_nul("HTTP method", method)?;
    reject_crlf_or_nul("HTTP request target", &parsed.request_target())?;
    reject_crlf_or_nul("HTTP Host header", &parsed.host_header())?;
    reject_crlf_or_nul("idempotency key", idempotency_key)?;
    for (k, v) in headers {
        reject_crlf_or_nul("HTTP header name", k)?;
        reject_crlf_or_nul("HTTP header value", v)?;
    }
    let https = parsed.scheme.eq_ignore_ascii_case("https");
    let tls = if https { Some(net.tls()?) } else { None };

    let addr = resolve_and_validate(net.ssrf, &parsed.host, parsed.port)?;
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| AttemptError::retryable(format!("connect {addr} failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        method.to_ascii_uppercase(),
        parsed.request_target(),
        parsed.host_header(),
        body.len(),
    );
    let mut has_idempotency = false;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("content-length")
            || k.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        if k.eq_ignore_ascii_case(IDEMPOTENCY_HEADER) {
            has_idempotency = true;
        }
        req.push_str(k);
        req.push_str(": ");
        req.push_str(v);
        req.push_str("\r\n");
    }
    if !has_idempotency {
        req.push_str(IDEMPOTENCY_HEADER);
        req.push_str(": ");
        req.push_str(idempotency_key);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");

    let deadline = Instant::now() + timeout;
    match tls {
        Some(tls) => {
            let mut secure = tls
                .connect_blocking(stream, &parsed.host, deadline)
                .map_err(|e| tls_failure(&parsed.host, &e))?;
            http_exchange(&mut secure, req.as_bytes(), body, deadline)
        }
        None => {
            let mut plain = stream;
            http_exchange(&mut plain, req.as_bytes(), body, deadline)
        }
    }
}

/// A failed handshake is a certificate problem the next attempt will not cure.
fn tls_failure(host: &str, err: &std::io::Error) -> AttemptError {
    if quorix_common::outbound_tls::is_certificate_error(err) {
        AttemptError::permanent(format!("TLS handshake with [{host}] failed: {err}"))
    } else {
        AttemptError::retryable(format!("TLS handshake with [{host}] failed: {err}"))
    }
}

fn http_exchange<S: Read + Write>(
    stream: &mut S,
    head: &[u8],
    body: &[u8],
    deadline: Instant,
) -> Result<u16, AttemptError> {
    stream
        .write_all(head)
        .and_then(|()| stream.write_all(body))
        .and_then(|()| stream.flush())
        .map_err(|e| AttemptError::retryable(format!("HTTP write failed: {e}")))?;

    let line = read_line_bounded(stream, 1024, deadline)
        .map_err(|e| AttemptError::retryable(format!("HTTP read failed: {e}")))?;
    let head = std::str::from_utf8(&line)
        .map_err(|_| AttemptError::retryable("invalid UTF-8 HTTP status line"))?;
    let status_line = head
        .lines()
        .next()
        .ok_or_else(|| AttemptError::retryable("empty HTTP response"))?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            AttemptError::retryable(format!("invalid HTTP status line [{status_line}]"))
        })?;

    if (200..300).contains(&code) {
        Ok(code)
    } else if code == 429 || code >= 500 {
        Err(AttemptError::retryable(format!("HTTP {code}")))
    } else {
        Err(AttemptError::permanent(format!("HTTP {code}")))
    }
}

#[allow(clippy::too_many_arguments)]
fn send_smtp(
    net: &Net<'_>,
    host: &str,
    port: u16,
    method: SmtpMethod,
    from: &str,
    recipients: &[String],
    subject: &str,
    body: &str,
    idempotency_key: &str,
    timeout: Duration,
) -> Result<u16, AttemptError> {
    reject_crlf_or_nul("SMTP MAIL FROM", from)?;
    reject_crlf_or_nul("SMTP Subject", subject)?;
    reject_crlf_or_nul("SMTP idempotency key", idempotency_key)?;
    for rcpt in recipients {
        reject_crlf_or_nul("SMTP RCPT TO", rcpt)?;
    }
    let tls = if method == SmtpMethod::None {
        None
    } else {
        Some(net.tls()?)
    };

    let addr = resolve_and_validate(net.ssrf, host, port)?;
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| AttemptError::retryable(format!("SMTP connect {addr} failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let message = SmtpMessage {
        from,
        recipients,
        subject,
        body,
        idempotency_key,
    };
    match (method, tls) {
        (SmtpMethod::Ssl, Some(tls)) => {
            let secure = tls
                .connect_blocking(stream, host, Instant::now() + timeout)
                .map_err(|e| tls_failure(host, &e))?;
            let mut reader = BufReader::new(secure);
            expect_smtp_code(&mut reader, &[220], "greeting")?;
            smtp_transaction(&mut reader, &message)
        }
        (SmtpMethod::StartTls, Some(tls)) => {
            let mut reader = BufReader::new(stream);
            expect_smtp_code(&mut reader, &[220], "greeting")?;
            smtp_cmd(&mut reader, "EHLO quorix.local\r\n", &[250], "EHLO")?;
            smtp_cmd(&mut reader, "STARTTLS\r\n", &[220], "STARTTLS")?;
            // Bytes the server sent before the handshake must not be read as TLS data.
            if !reader.buffer().is_empty() {
                return Err(AttemptError::permanent(
                    "SMTP server sent data before the TLS handshake",
                ));
            }
            let secure = tls
                .connect_blocking(reader.into_inner(), host, Instant::now() + timeout)
                .map_err(|e| tls_failure(host, &e))?;
            smtp_transaction(&mut BufReader::new(secure), &message)
        }
        _ => {
            let mut reader = BufReader::new(stream);
            expect_smtp_code(&mut reader, &[220], "greeting")?;
            smtp_transaction(&mut reader, &message)
        }
    }
}

struct SmtpMessage<'a> {
    from: &'a str,
    recipients: &'a [String],
    subject: &'a str,
    body: &'a str,
    idempotency_key: &'a str,
}

fn smtp_transaction<S: Read + Write>(
    reader: &mut BufReader<S>,
    message: &SmtpMessage<'_>,
) -> Result<u16, AttemptError> {
    let SmtpMessage {
        from,
        recipients,
        subject,
        body,
        idempotency_key,
    } = message;
    smtp_cmd(reader, "EHLO quorix.local\r\n", &[250], "EHLO")?;
    smtp_cmd(
        reader,
        &format!("MAIL FROM:<{from}>\r\n"),
        &[250],
        "MAIL FROM",
    )?;
    for rcpt in *recipients {
        smtp_cmd(
            reader,
            &format!("RCPT TO:<{rcpt}>\r\n"),
            &[250, 251],
            "RCPT TO",
        )?;
    }
    smtp_cmd(reader, "DATA\r\n", &[354], "DATA")?;

    let to_header = recipients.join(", ");
    let mut payload = format!(
        "From: {from}\r\nTo: {to_header}\r\nSubject: {subject}\r\n{IDEMPOTENCY_HEADER}: {idempotency_key}\r\n\r\n"
    );
    for line in body.lines() {
        if line.starts_with('.') {
            payload.push('.');
        }
        payload.push_str(line);
        payload.push_str("\r\n");
    }
    payload.push_str(".\r\n");

    let writer = reader.get_mut();
    writer
        .write_all(payload.as_bytes())
        .and_then(|()| writer.flush())
        .map_err(|e| AttemptError::retryable(format!("SMTP DATA write failed: {e}")))?;
    let code = expect_smtp_code(reader, &[250], "DATA end")?;
    let _ = smtp_cmd(reader, "QUIT\r\n", &[221], "QUIT");
    Ok(code)
}

fn smtp_cmd<S: Read + Write>(
    reader: &mut BufReader<S>,
    cmd: &str,
    expected: &[u16],
    stage: &str,
) -> Result<u16, AttemptError> {
    let writer = reader.get_mut();
    writer
        .write_all(cmd.as_bytes())
        .and_then(|()| writer.flush())
        .map_err(|e| AttemptError::retryable(format!("SMTP {stage} write failed: {e}")))?;
    expect_smtp_code(reader, expected, stage)
}

fn expect_smtp_code<S: Read>(
    reader: &mut BufReader<S>,
    expected: &[u16],
    stage: &str,
) -> Result<u16, AttemptError> {
    let mut last_line;
    let mut lines = 0usize;
    loop {
        lines += 1;
        if lines > 128 {
            return Err(AttemptError::permanent(format!(
                "SMTP {stage}: reply has too many lines"
            )));
        }
        let mut line = String::new();
        let n = reader
            .by_ref()
            .take(4096)
            .read_line(&mut line)
            .map_err(|e| AttemptError::retryable(format!("SMTP {stage} read failed: {e}")))?;
        if n == 0 {
            return Err(AttemptError::retryable(format!(
                "SMTP {stage}: unexpected EOF"
            )));
        }
        let is_cont = line.len() >= 4 && line.as_bytes()[3] == b'-';
        last_line = line;
        if !is_cont {
            break;
        }
    }
    let code = last_line
        .get(..3)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            AttemptError::retryable(format!("SMTP {stage}: invalid reply [{last_line}]"))
        })?;
    if expected.contains(&code) {
        Ok(code)
    } else if (400..500).contains(&code) {
        Err(AttemptError::retryable(format!(
            "SMTP {stage}: {code} {}",
            last_line.trim()
        )))
    } else {
        Err(AttemptError::permanent(format!(
            "SMTP {stage}: {code} {}",
            last_line.trim()
        )))
    }
}

fn resolve_and_validate(
    ssrf: &NotificationsSsrfPolicy,
    host: &str,
    port: u16,
) -> Result<SocketAddr, AttemptError> {
    ssrf.validate_host(host)
        .map_err(|e| AttemptError::permanent(format!("{e}")))?;
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| AttemptError::retryable(format!("DNS resolve {host}:{port} failed: {e}")))?;
    let mut chosen = None;
    for addr in addrs {
        ssrf.validate_resolved(host, addr.ip())
            .map_err(|e| AttemptError::permanent(format!("{e}")))?;
        if chosen.is_none() {
            chosen = Some(addr);
        }
    }
    chosen
        .ok_or_else(|| AttemptError::retryable(format!("no addresses resolved for {host}:{port}")))
}

fn fnv1a_64(chunks: &[&[u8]]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for chunk in chunks {
        for &b in *chunk {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_crlf_and_nul_in_http_and_smtp() {
        let policy = NotificationsSsrfPolicy::for_tests();
        let ssrf = &Net {
            ssrf: &policy,
            tls: None,
        };
        let parsed = policy
            .validate_url("http://127.0.0.1:9999/hook")
            .expect("valid http url");

        let mut bad_headers = BTreeMap::new();
        bad_headers.insert("X-Test".to_owned(), "ok\r\nX-Evil: 1".to_owned());
        let err = send_http_raw(
            ssrf,
            "POST",
            &parsed,
            &bad_headers,
            b"{}",
            "key-1",
            Duration::from_millis(200),
        )
        .expect_err("CRLF header value must fail");
        assert!(!err.retryable);
        assert!(err.reason.contains("CR, LF, or NUL"));

        let err = send_smtp(
            ssrf,
            "127.0.0.1",
            2525,
            SmtpMethod::None,
            "a@example.com\r\nRCPT TO:<evil@example.com>",
            &["b@example.com".to_owned()],
            "hello",
            "body",
            "key-1",
            Duration::from_millis(200),
        )
        .expect_err("CRLF MAIL FROM must fail");
        assert!(!err.retryable);
        assert!(err.reason.contains("CR, LF, or NUL"));

        let err = send_smtp(
            ssrf,
            "127.0.0.1",
            2525,
            SmtpMethod::None,
            "a@example.com",
            &["b@example.com".to_owned()],
            "hello\nBcc: evil@example.com",
            "body",
            "key-1",
            Duration::from_millis(200),
        )
        .expect_err("CRLF subject must fail");
        assert!(!err.retryable);
        assert!(err.reason.contains("CR, LF, or NUL"));
    }
}
