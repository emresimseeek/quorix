//! Per-model dynamic micro-batching scheduler with a `1–5 ms` coalescing window.
//!
//! Concurrent [`MicroBatchScheduler::embed_dense`], [`MicroBatchScheduler::encode_sparse`], and
//! [`MicroBatchScheduler::rerank`] calls are admitted into a bounded per-model queue, flushed when
//! either `max_batch_size` requests accumulate or `max_wait_ms` elapses from the first queued
//! request, sorted by estimated token/character length to reduce padding waste, and scattered back
//! to each caller's `oneshot` response in exact 1:1 order.
//!
//! Every queued request carries an optional monotonic [`tokio::time::Instant`] deadline and
//! optional [`CancellationToken`]. Expired, cancelled, or dropped callers are removed before any
//! backend tensor execution so compute is never wasted on dead callers.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use quorix_common::{CancellationToken, QuorixError};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

use crate::local::LocalInferenceBackend;

/// Default maximum number of requests coalesced into one backend batch.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 32;
/// Default coalescing wait window in milliseconds (`1..=5 ms` recommended for inference).
pub const DEFAULT_MAX_WAIT_MS: u64 = 3;
/// Default maximum number of outstanding queued/executing requests per model.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 1024;
/// Minimum configurable coalescing wait window in milliseconds.
pub const MIN_MAX_WAIT_MS: u64 = 1;
/// Maximum configurable custom coalescing wait window in milliseconds.
pub const MAX_MAX_WAIT_MS: u64 = 50;
/// Extra backend invocation cost (in estimated tokens) used when deciding whether to split a
/// length-sorted batch into tighter padding-efficient sub-batches.
const EXTRA_CALL_PADDING_PENALTY: u64 = 32;

/// Configuration for a [`MicroBatchScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MicroBatchConfig {
    /// Maximum requests in one coalesced backend batch (`>= 1`, default `32`).
    pub max_batch_size: usize,
    /// Coalescing timer window in milliseconds (`1..=50`, default `3`; `1..=5` recommended).
    pub max_wait_ms: u64,
    /// Maximum outstanding requests before rejecting with HTTP `429`
    /// [`QuorixError::CircuitBreaking`] (`>= 1`, default `1024`).
    pub max_queue_depth: usize,
    /// Whether to sort queued requests by estimated token/character length and split into
    /// padding-efficient sub-batches (default `true`).
    pub length_sort_enabled: bool,
}

impl Default for MicroBatchConfig {
    fn default() -> Self {
        Self {
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_wait_ms: DEFAULT_MAX_WAIT_MS,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            length_sort_enabled: true,
        }
    }
}

impl MicroBatchConfig {
    /// Validates all configuration bounds.
    pub fn validate(&self) -> Result<(), QuorixError> {
        if self.max_batch_size == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "max_batch_size must be >= 1".to_owned(),
            });
        }
        if self.max_queue_depth == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "max_queue_depth must be >= 1".to_owned(),
            });
        }
        if !(MIN_MAX_WAIT_MS..=MAX_MAX_WAIT_MS).contains(&self.max_wait_ms) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "max_wait_ms must be in {}..={}, got {}",
                    MIN_MAX_WAIT_MS, MAX_MAX_WAIT_MS, self.max_wait_ms
                ),
            });
        }
        Ok(())
    }

    /// Sets `max_batch_size`.
    #[must_use]
    pub fn with_max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.max_batch_size = max_batch_size;
        self
    }

    /// Sets `max_wait_ms`.
    #[must_use]
    pub fn with_max_wait_ms(mut self, max_wait_ms: u64) -> Self {
        self.max_wait_ms = max_wait_ms;
        self
    }

    /// Sets `max_queue_depth`.
    #[must_use]
    pub fn with_max_queue_depth(mut self, max_queue_depth: usize) -> Self {
        self.max_queue_depth = max_queue_depth;
        self
    }

    /// Enables or disables length sorting.
    #[must_use]
    pub fn with_length_sort_enabled(mut self, length_sort_enabled: bool) -> Self {
        self.length_sort_enabled = length_sort_enabled;
        self
    }
}

/// Per-request cancellation and monotonic deadline controls.
#[derive(Debug, Clone, Default)]
pub struct RequestControl {
    /// Optional cooperative cancellation token (`TaskCancelled` when signalled).
    pub cancel: Option<CancellationToken>,
    /// Optional monotonic deadline (`Timeout` once elapsed).
    pub deadline: Option<Instant>,
}

impl RequestControl {
    /// Creates a request with no cancellation token or deadline.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a cooperative cancellation token.
    #[must_use]
    pub fn with_cancel_token(mut self, token: CancellationToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Sets an absolute monotonic deadline.
    #[must_use]
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(match self.deadline {
            Some(existing) => existing.min(deadline),
            None => deadline,
        });
        self
    }

    /// Sets a relative timeout from now, keeping the earlier of any existing deadline.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        if let Some(candidate) = Instant::now().checked_add(timeout) {
            self = self.with_deadline(candidate);
        }
        self
    }
}

/// Snapshot of cumulative micro-batching telemetry for one scheduler/model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroBatchStats {
    /// Total requests admitted into the scheduler queue.
    pub total_requests: u64,
    /// Total backend batch invocations dispatched.
    pub total_batches: u64,
    /// Average number of requests per dispatched backend batch.
    pub avg_batch_size: f64,
    /// Requests dropped because their deadline expired before execution.
    pub dropped_expired: u64,
    /// Requests dropped because they were cancelled or their caller hung up.
    pub dropped_cancelled: u64,
    /// Admission requests rejected with HTTP `429` because the queue was full.
    pub queue_rejected: u64,
    /// Estimated padding tokens avoided by length-sorted sub-batching.
    pub total_padding_tokens_saved: u64,
}

/// Estimates token/character length for ordering and padding calculations.
#[must_use]
pub fn estimate_text_length(text: &str) -> usize {
    text.chars().count().max(1)
}

/// Per-model dynamic micro-batching inference scheduler.
pub struct MicroBatchScheduler {
    config: MicroBatchConfig,
    sender: mpsc::Sender<QueuedRequest>,
    shutdown_tx: watch::Sender<bool>,
    shutting_down: AtomicBool,
    metrics: Arc<SchedulerMetrics>,
    queue_depth: Arc<AtomicUsize>,
    worker: tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl fmt::Debug for MicroBatchScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MicroBatchScheduler")
            .field("config", &self.config)
            .field("shutting_down", &self.shutting_down.load(Ordering::Relaxed))
            .field("stats", &self.stats())
            .finish()
    }
}

#[derive(Default)]
struct SchedulerMetrics {
    total_requests: AtomicU64,
    total_batches: AtomicU64,
    total_batched_items: AtomicU64,
    dropped_expired: AtomicU64,
    dropped_cancelled: AtomicU64,
    queue_rejected: AtomicU64,
    total_padding_tokens_saved: AtomicU64,
}

impl SchedulerMetrics {
    fn snapshot(&self) -> MicroBatchStats {
        let total_batches = self.total_batches.load(Ordering::Relaxed);
        let total_batched_items = self.total_batched_items.load(Ordering::Relaxed);
        let avg_batch_size = if total_batches == 0 {
            0.0
        } else {
            total_batched_items as f64 / total_batches as f64
        };
        MicroBatchStats {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            total_batches,
            avg_batch_size,
            dropped_expired: self.dropped_expired.load(Ordering::Relaxed),
            dropped_cancelled: self.dropped_cancelled.load(Ordering::Relaxed),
            queue_rejected: self.queue_rejected.load(Ordering::Relaxed),
            total_padding_tokens_saved: self.total_padding_tokens_saved.load(Ordering::Relaxed),
        }
    }
}

struct QueuePermit {
    depth: Arc<AtomicUsize>,
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        self.depth.fetch_sub(1, Ordering::AcqRel);
    }
}

struct QueuedRequest {
    kind: RequestKind,
    cancel: Option<CancellationToken>,
    deadline: Option<Instant>,
    responder: oneshot::Sender<Result<BatchOutput, QuorixError>>,
    _permit: QueuePermit,
}

impl QueuedRequest {
    fn est_tokens(&self) -> usize {
        match &self.kind {
            RequestKind::EmbedDense { est_tokens, .. }
            | RequestKind::EncodeSparse { est_tokens, .. }
            | RequestKind::Rerank { est_tokens, .. } => *est_tokens,
        }
    }
}

enum RequestKind {
    EmbedDense {
        text: String,
        est_tokens: usize,
    },
    EncodeSparse {
        text: String,
        est_tokens: usize,
    },
    Rerank {
        query: String,
        documents: Vec<String>,
        est_tokens: usize,
    },
}

enum BatchOutput {
    EmbedDense(Vec<f32>),
    EncodeSparse(HashMap<String, f32>),
    Rerank(Vec<f32>),
}

type BatchResponse = oneshot::Receiver<Result<BatchOutput, QuorixError>>;

impl MicroBatchScheduler {
    /// Creates and starts a per-model micro-batching scheduler on the current Tokio runtime.
    pub fn new(
        backend: Arc<dyn LocalInferenceBackend>,
        config: MicroBatchConfig,
    ) -> Result<Self, QuorixError> {
        config.validate()?;
        let handle = Handle::try_current().map_err(|_| QuorixError::Internal {
            reason: "MicroBatchScheduler requires an active Tokio runtime".to_owned(),
            caused_by: None,
        })?;

        let (sender, receiver) = mpsc::channel(config.max_queue_depth);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let metrics = Arc::new(SchedulerMetrics::default());
        let queue_depth = Arc::new(AtomicUsize::new(0));

        let worker_config = config.clone();
        let worker_metrics = Arc::clone(&metrics);
        let join = handle.spawn(run_worker(
            backend,
            worker_config,
            worker_metrics,
            receiver,
            shutdown_rx,
        ));

        Ok(Self {
            config,
            sender,
            shutdown_tx,
            shutting_down: AtomicBool::new(false),
            metrics,
            queue_depth,
            worker: tokio::sync::Mutex::new(Some(join)),
        })
    }

    /// Returns the immutable scheduler configuration.
    #[must_use]
    pub fn config(&self) -> &MicroBatchConfig {
        &self.config
    }

    /// Returns a consistent-enough cumulative telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> MicroBatchStats {
        self.metrics.snapshot()
    }

    /// Returns `true` once graceful shutdown has been requested.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    /// Submits a dense embedding request using default controls.
    pub async fn embed_dense(&self, text: impl Into<String>) -> Result<Vec<f32>, QuorixError> {
        self.embed_dense_controlled(text, RequestControl::default())
            .await
    }

    /// Submits a dense embedding request with explicit cancellation/deadline controls.
    pub async fn embed_dense_controlled(
        &self,
        text: impl Into<String>,
        control: RequestControl,
    ) -> Result<Vec<f32>, QuorixError> {
        let text = text.into();
        let est_tokens = estimate_text_length(&text);
        let receiver = self.enqueue(RequestKind::EmbedDense { text, est_tokens }, control)?;
        match await_batch(receiver).await? {
            BatchOutput::EmbedDense(vector) => Ok(vector),
            _ => Err(QuorixError::Internal {
                reason: "micro-batch dense response kind mismatch".to_owned(),
                caused_by: None,
            }),
        }
    }

    /// Submits a sparse SPLADE encoding request using default controls.
    pub async fn encode_sparse(
        &self,
        text: impl Into<String>,
    ) -> Result<HashMap<String, f32>, QuorixError> {
        self.encode_sparse_controlled(text, RequestControl::default())
            .await
    }

    /// Submits a sparse SPLADE encoding request with explicit cancellation/deadline controls.
    pub async fn encode_sparse_controlled(
        &self,
        text: impl Into<String>,
        control: RequestControl,
    ) -> Result<HashMap<String, f32>, QuorixError> {
        let text = text.into();
        let est_tokens = estimate_text_length(&text);
        let receiver = self.enqueue(RequestKind::EncodeSparse { text, est_tokens }, control)?;
        match await_batch(receiver).await? {
            BatchOutput::EncodeSparse(map) => Ok(map),
            _ => Err(QuorixError::Internal {
                reason: "micro-batch sparse response kind mismatch".to_owned(),
                caused_by: None,
            }),
        }
    }

    /// Submits a cross-encoder rerank request using default controls.
    pub async fn rerank<D, S>(
        &self,
        query: impl Into<String>,
        documents: D,
    ) -> Result<Vec<f32>, QuorixError>
    where
        D: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.rerank_controlled(query, documents, RequestControl::default())
            .await
    }

    /// Submits a cross-encoder rerank request with explicit cancellation/deadline controls.
    pub async fn rerank_controlled<D, S>(
        &self,
        query: impl Into<String>,
        documents: D,
        control: RequestControl,
    ) -> Result<Vec<f32>, QuorixError>
    where
        D: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let query = query.into();
        let documents: Vec<String> = documents.into_iter().map(Into::into).collect();
        let est_tokens = estimate_text_length(&query)
            + documents
                .iter()
                .map(|doc| estimate_text_length(doc))
                .sum::<usize>();
        let receiver = self.enqueue(
            RequestKind::Rerank {
                query,
                documents,
                est_tokens,
            },
            control,
        )?;
        match await_batch(receiver).await? {
            BatchOutput::Rerank(scores) => Ok(scores),
            _ => Err(QuorixError::Internal {
                reason: "micro-batch rerank response kind mismatch".to_owned(),
                caused_by: None,
            }),
        }
    }

    /// Gracefully flushes all queued requests, stops the worker, and rejects future submissions.
    pub async fn shutdown(&self) -> Result<(), QuorixError> {
        self.shutting_down.store(true, Ordering::Release);
        let _ = self.shutdown_tx.send(true);
        let mut guard = self.worker.lock().await;
        if let Some(join) = guard.take() {
            join.await.map_err(|err| QuorixError::Internal {
                reason: format!("micro-batch worker join failed: {err}"),
                caused_by: None,
            })?;
        }
        Ok(())
    }

    fn enqueue(
        &self,
        kind: RequestKind,
        control: RequestControl,
    ) -> Result<BatchResponse, QuorixError> {
        if self.is_shutting_down() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "micro-batch scheduler is shut down".to_owned(),
            });
        }
        let permit = self.acquire_slot()?;
        let (responder, receiver) = oneshot::channel();
        let request = QueuedRequest {
            kind,
            cancel: control.cancel,
            deadline: control.deadline,
            responder,
            _permit: permit,
        };
        match self.sender.try_send(request) {
            Ok(()) => {
                self.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
                Ok(receiver)
            }
            Err(mpsc::error::TrySendError::Full(_request)) => {
                self.metrics.queue_rejected.fetch_add(1, Ordering::Relaxed);
                Err(self.queue_full_error())
            }
            Err(mpsc::error::TrySendError::Closed(_request)) => {
                self.metrics.queue_rejected.fetch_add(1, Ordering::Relaxed);
                Err(QuorixError::ServiceUnavailable {
                    reason: "micro-batch scheduler worker is no longer accepting requests"
                        .to_owned(),
                })
            }
        }
    }

    fn acquire_slot(&self) -> Result<QueuePermit, QuorixError> {
        let limit = self.config.max_queue_depth;
        loop {
            let current = self.queue_depth.load(Ordering::Acquire);
            if current >= limit {
                self.metrics.queue_rejected.fetch_add(1, Ordering::Relaxed);
                return Err(self.queue_full_error());
            }
            if self
                .queue_depth
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(QueuePermit {
                    depth: Arc::clone(&self.queue_depth),
                });
            }
        }
    }

    fn queue_full_error(&self) -> QuorixError {
        let limit = saturating_u64(self.config.max_queue_depth);
        QuorixError::CircuitBreaking {
            reason: format!(
                "micro-batch queue full for model (max_queue_depth={}); rejecting request with HTTP 429",
                self.config.max_queue_depth
            ),
            bytes_wanted: limit.saturating_add(1),
            bytes_limit: limit,
            durability: Some("TRANSIENT".to_owned()),
        }
    }
}

async fn await_batch(receiver: BatchResponse) -> Result<BatchOutput, QuorixError> {
    receiver
        .await
        .map_err(|_| QuorixError::ServiceUnavailable {
            reason: "micro-batch worker dropped the response channel".to_owned(),
        })?
}

#[allow(clippy::too_many_lines)]
async fn run_worker(
    backend: Arc<dyn LocalInferenceBackend>,
    config: MicroBatchConfig,
    metrics: Arc<SchedulerMetrics>,
    mut receiver: mpsc::Receiver<QueuedRequest>,
    mut shutdown: watch::Receiver<bool>,
) {
    let wait = Duration::from_millis(config.max_wait_ms);
    let mut pending: Vec<QueuedRequest> = Vec::with_capacity(config.max_batch_size);
    let mut flush_at: Option<Instant> = None;
    let mut shutdown_requested = *shutdown.borrow();
    let mut channel_closed = false;

    loop {
        if pending.len() >= config.max_batch_size {
            flush_pending(&backend, &config, &metrics, &mut pending).await;
            flush_at = None;
            continue;
        }

        if shutdown_requested || channel_closed {
            while let Ok(request) = receiver.try_recv() {
                pending.push(request);
                if pending.len() >= config.max_batch_size {
                    flush_pending(&backend, &config, &metrics, &mut pending).await;
                }
            }
            if !pending.is_empty() {
                flush_pending(&backend, &config, &metrics, &mut pending).await;
            }
            break;
        }

        if pending.is_empty() {
            tokio::select! {
                biased;
                changed = shutdown.changed() => {
                    shutdown_requested = changed.is_err() || *shutdown.borrow();
                }
                maybe = receiver.recv() => {
                    match maybe {
                        Some(request) => {
                            pending.push(request);
                            flush_at = Some(Instant::now() + wait);
                        }
                        None => {
                            channel_closed = true;
                        }
                    }
                }
            }
            continue;
        }

        let deadline = match flush_at {
            Some(deadline) => deadline,
            None => {
                let deadline = Instant::now() + wait;
                flush_at = Some(deadline);
                deadline
            }
        };

        if Instant::now() >= deadline {
            flush_pending(&backend, &config, &metrics, &mut pending).await;
            flush_at = None;
            continue;
        }

        tokio::select! {
            biased;
            _ = tokio::time::sleep_until(deadline) => {
                flush_pending(&backend, &config, &metrics, &mut pending).await;
                flush_at = None;
            }
            changed = shutdown.changed() => {
                shutdown_requested = changed.is_err() || *shutdown.borrow();
            }
            maybe = receiver.recv() => {
                match maybe {
                    Some(request) => {
                        pending.push(request);
                    }
                    None => {
                        channel_closed = true;
                    }
                }
            }
        }
    }
}

async fn flush_pending(
    backend: &Arc<dyn LocalInferenceBackend>,
    config: &MicroBatchConfig,
    metrics: &Arc<SchedulerMetrics>,
    pending: &mut Vec<QueuedRequest>,
) {
    let batch = std::mem::replace(pending, Vec::with_capacity(config.max_batch_size));
    process_batch(backend, config, metrics, batch).await;
}

async fn process_batch(
    backend: &Arc<dyn LocalInferenceBackend>,
    config: &MicroBatchConfig,
    metrics: &Arc<SchedulerMetrics>,
    requests: Vec<QueuedRequest>,
) {
    let alive = prune_dead(requests, Instant::now(), metrics);
    if alive.is_empty() {
        return;
    }

    let mut dense = Vec::new();
    let mut sparse = Vec::new();
    let mut rerank = Vec::new();

    for request in alive {
        let tag = match &request.kind {
            RequestKind::EmbedDense { .. } => 0u8,
            RequestKind::EncodeSparse { .. } => 1u8,
            RequestKind::Rerank { .. } => 2u8,
        };
        match tag {
            0 => dense.push(request),
            1 => sparse.push(request),
            _ => rerank.push(request),
        }
    }

    dispatch_dense(backend, config, metrics, dense).await;
    dispatch_sparse(backend, config, metrics, sparse).await;
    dispatch_rerank(backend, config, metrics, rerank).await;
}

fn prune_dead(
    requests: Vec<QueuedRequest>,
    now: Instant,
    metrics: &SchedulerMetrics,
) -> Vec<QueuedRequest> {
    let mut alive = Vec::with_capacity(requests.len());
    for request in requests {
        let cancelled = request
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled);
        if cancelled {
            metrics.dropped_cancelled.fetch_add(1, Ordering::Relaxed);
            let QueuedRequest { responder, .. } = request;
            let _ = responder.send(Err(QuorixError::TaskCancelled {
                reason: "micro-batch request cancelled before tensor execution".to_owned(),
            }));
            continue;
        }

        let expired = request.deadline.is_some_and(|deadline| now >= deadline)
            || request
                .cancel
                .as_ref()
                .is_some_and(CancellationToken::is_timed_out);
        if expired {
            metrics.dropped_expired.fetch_add(1, Ordering::Relaxed);
            let QueuedRequest { responder, .. } = request;
            let _ = responder.send(Err(QuorixError::Timeout {
                reason: "micro-batch request deadline expired before tensor execution".to_owned(),
            }));
            continue;
        }

        if request.responder.is_closed() {
            metrics.dropped_cancelled.fetch_add(1, Ordering::Relaxed);
            drop(request);
            continue;
        }

        alive.push(request);
    }
    alive
}

fn build_length_groups(
    mut requests: Vec<QueuedRequest>,
    length_sort_enabled: bool,
) -> (Vec<Vec<QueuedRequest>>, u64) {
    if requests.is_empty() {
        return (Vec::new(), 0);
    }
    if !length_sort_enabled {
        return (vec![requests], 0);
    }

    requests.sort_by_key(QueuedRequest::est_tokens);
    let lengths: Vec<usize> = requests.iter().map(QueuedRequest::est_tokens).collect();
    let ranges = plan_length_ranges(&lengths);
    let baseline_padding = group_padding(&lengths, 0, lengths.len());
    let mut actual_padding = 0u64;
    for &(start, end) in &ranges {
        actual_padding = actual_padding.saturating_add(group_padding(&lengths, start, end));
    }

    let mut iter = requests.into_iter();
    let mut groups = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        groups.push(iter.by_ref().take(end - start).collect());
    }
    (groups, baseline_padding.saturating_sub(actual_padding))
}

fn plan_length_ranges(lengths: &[usize]) -> Vec<(usize, usize)> {
    let n = lengths.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(0, 1)];
    }

    let mut dp = vec![u64::MAX; n + 1];
    let mut previous = vec![0usize; n + 1];
    dp[0] = 0;

    for end in 1..=n {
        for start in 0..end {
            let padding = group_padding(lengths, start, end);
            let penalty = if start == 0 {
                0
            } else {
                EXTRA_CALL_PADDING_PENALTY
            };
            let cost = dp[start].saturating_add(padding).saturating_add(penalty);
            if cost < dp[end] {
                dp[end] = cost;
                previous[end] = start;
            }
        }
    }

    let mut ranges = Vec::new();
    let mut end = n;
    while end > 0 {
        let start = previous[end];
        ranges.push((start, end));
        end = start;
    }
    ranges.reverse();
    ranges
}

fn group_padding(lengths: &[usize], start: usize, end: usize) -> u64 {
    if end <= start {
        return 0;
    }
    let count = saturating_u64(end - start);
    let max_len = saturating_u64(lengths[end - 1]);
    let sum: u64 = lengths[start..end]
        .iter()
        .map(|&len| saturating_u64(len))
        .sum();
    max_len.saturating_mul(count).saturating_sub(sum)
}

async fn dispatch_dense(
    backend: &Arc<dyn LocalInferenceBackend>,
    config: &MicroBatchConfig,
    metrics: &Arc<SchedulerMetrics>,
    requests: Vec<QueuedRequest>,
) {
    let requests = prune_dead(requests, Instant::now(), metrics);
    if requests.is_empty() {
        return;
    }
    let (groups, padding_saved) = build_length_groups(requests, config.length_sort_enabled);
    if padding_saved > 0 {
        metrics
            .total_padding_tokens_saved
            .fetch_add(padding_saved, Ordering::Relaxed);
    }

    for group in groups {
        let group = prune_dead(group, Instant::now(), metrics);
        if group.is_empty() {
            continue;
        }
        let mut texts = Vec::with_capacity(group.len());
        let mut responders = Vec::with_capacity(group.len());
        let mut permits = Vec::with_capacity(group.len());
        for request in group {
            let QueuedRequest {
                kind,
                responder,
                _permit,
                ..
            } = request;
            if let RequestKind::EmbedDense { text, .. } = kind {
                texts.push(text);
                responders.push(responder);
                permits.push(_permit);
            }
        }
        if texts.is_empty() {
            continue;
        }

        metrics.total_batches.fetch_add(1, Ordering::Relaxed);
        metrics
            .total_batched_items
            .fetch_add(saturating_u64(texts.len()), Ordering::Relaxed);
        let backend_clone = Arc::clone(backend);
        let result = tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            backend_clone.embed_dense(&refs)
        })
        .await;

        match result {
            Ok(Ok(vectors)) if vectors.len() == responders.len() => {
                for (responder, vector) in responders.into_iter().zip(vectors) {
                    let _ = responder.send(Ok(BatchOutput::EmbedDense(vector)));
                }
            }
            Ok(Ok(vectors)) => {
                let err = QuorixError::Internal {
                    reason: format!(
                        "micro-batch backend returned {} dense vectors for {} requests",
                        vectors.len(),
                        responders.len()
                    ),
                    caused_by: None,
                };
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Ok(Err(err)) => {
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Err(join_err) => {
                let err = QuorixError::Internal {
                    reason: format!("micro-batch dense worker join failed: {join_err}"),
                    caused_by: None,
                };
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
        }
        drop(permits);
    }
}

async fn dispatch_sparse(
    backend: &Arc<dyn LocalInferenceBackend>,
    config: &MicroBatchConfig,
    metrics: &Arc<SchedulerMetrics>,
    requests: Vec<QueuedRequest>,
) {
    let requests = prune_dead(requests, Instant::now(), metrics);
    if requests.is_empty() {
        return;
    }
    let (groups, padding_saved) = build_length_groups(requests, config.length_sort_enabled);
    if padding_saved > 0 {
        metrics
            .total_padding_tokens_saved
            .fetch_add(padding_saved, Ordering::Relaxed);
    }

    for group in groups {
        let group = prune_dead(group, Instant::now(), metrics);
        if group.is_empty() {
            continue;
        }
        let mut texts = Vec::with_capacity(group.len());
        let mut responders = Vec::with_capacity(group.len());
        let mut permits = Vec::with_capacity(group.len());
        for request in group {
            let QueuedRequest {
                kind,
                responder,
                _permit,
                ..
            } = request;
            if let RequestKind::EncodeSparse { text, .. } = kind {
                texts.push(text);
                responders.push(responder);
                permits.push(_permit);
            }
        }
        if texts.is_empty() {
            continue;
        }

        metrics.total_batches.fetch_add(1, Ordering::Relaxed);
        metrics
            .total_batched_items
            .fetch_add(saturating_u64(texts.len()), Ordering::Relaxed);
        let backend_clone = Arc::clone(backend);
        let result = tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            backend_clone.encode_sparse(&refs)
        })
        .await;

        match result {
            Ok(Ok(maps)) if maps.len() == responders.len() => {
                for (responder, map) in responders.into_iter().zip(maps) {
                    let _ = responder.send(Ok(BatchOutput::EncodeSparse(map)));
                }
            }
            Ok(Ok(maps)) => {
                let err = QuorixError::Internal {
                    reason: format!(
                        "micro-batch backend returned {} sparse maps for {} requests",
                        maps.len(),
                        responders.len()
                    ),
                    caused_by: None,
                };
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Ok(Err(err)) => {
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Err(join_err) => {
                let err = QuorixError::Internal {
                    reason: format!("micro-batch sparse worker join failed: {join_err}"),
                    caused_by: None,
                };
                for responder in responders {
                    let _ = responder.send(Err(err.clone()));
                }
            }
        }
        drop(permits);
    }
}

async fn dispatch_rerank(
    backend: &Arc<dyn LocalInferenceBackend>,
    config: &MicroBatchConfig,
    metrics: &Arc<SchedulerMetrics>,
    requests: Vec<QueuedRequest>,
) {
    let mut requests = prune_dead(requests, Instant::now(), metrics);
    if requests.is_empty() {
        return;
    }
    if config.length_sort_enabled {
        requests.sort_by_key(QueuedRequest::est_tokens);
    }

    let mut query_index: HashMap<String, usize> = HashMap::new();
    let mut grouped: Vec<(String, Vec<QueuedRequest>)> = Vec::new();
    for request in requests {
        let query_key = match &request.kind {
            RequestKind::Rerank { query, .. } => query.clone(),
            _ => {
                let QueuedRequest { responder, .. } = request;
                let _ = responder.send(Err(QuorixError::Internal {
                    reason: "non-rerank request routed to rerank micro-batch".to_owned(),
                    caused_by: None,
                }));
                continue;
            }
        };
        if let Some(&index) = query_index.get(&query_key) {
            grouped[index].1.push(request);
        } else {
            let index = grouped.len();
            query_index.insert(query_key.clone(), index);
            grouped.push((query_key, vec![request]));
        }
    }

    for (query, entries) in grouped {
        let entries = prune_dead(entries, Instant::now(), metrics);
        if entries.is_empty() {
            continue;
        }
        let mut documents = Vec::new();
        let mut layout = Vec::with_capacity(entries.len());
        for request in entries {
            let QueuedRequest {
                kind,
                responder,
                _permit,
                ..
            } = request;
            if let RequestKind::Rerank {
                documents: docs, ..
            } = kind
            {
                let count = docs.len();
                documents.extend(docs);
                layout.push((responder, count, _permit));
            }
        }
        if layout.is_empty() {
            continue;
        }

        let total_documents = documents.len();
        let request_count = layout.len();
        metrics.total_batches.fetch_add(1, Ordering::Relaxed);
        metrics
            .total_batched_items
            .fetch_add(saturating_u64(request_count), Ordering::Relaxed);
        let backend_clone = Arc::clone(backend);
        let result = tokio::task::spawn_blocking(move || {
            let doc_refs: Vec<&str> = documents.iter().map(String::as_str).collect();
            backend_clone.rerank(&query, &doc_refs)
        })
        .await;

        match result {
            Ok(Ok(scores)) if scores.len() == total_documents => {
                let mut cursor = 0usize;
                for (responder, count, _permit) in layout {
                    let slice = scores[cursor..cursor + count].to_vec();
                    cursor += count;
                    let _ = responder.send(Ok(BatchOutput::Rerank(slice)));
                }
            }
            Ok(Ok(scores)) => {
                let err = QuorixError::Internal {
                    reason: format!(
                        "micro-batch backend returned {} rerank scores for {} documents",
                        scores.len(),
                        total_documents
                    ),
                    caused_by: None,
                };
                for (responder, _, _permit) in layout {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Ok(Err(err)) => {
                for (responder, _, _permit) in layout {
                    let _ = responder.send(Err(err.clone()));
                }
            }
            Err(join_err) => {
                let err = QuorixError::Internal {
                    reason: format!("micro-batch rerank worker join failed: {join_err}"),
                    caused_by: None,
                };
                for (responder, _, _permit) in layout {
                    let _ = responder.send(Err(err.clone()));
                }
            }
        }
    }
}

fn saturating_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_planner_splits_mixed_lengths_and_keeps_uniform_batch() {
        let uniform = [8usize; 8];
        assert_eq!(plan_length_ranges(&uniform), vec![(0, 8)]);

        let mixed = [4, 4, 5, 5, 40, 40, 40, 40];
        let ranges = plan_length_ranges(&mixed);
        assert_eq!(ranges, vec![(0, 4), (4, 8)]);
        assert_eq!(group_padding(&mixed, 0, 4), 2);
        assert_eq!(group_padding(&mixed, 4, 8), 0);
        assert_eq!(group_padding(&mixed, 0, 8), 142);
    }

    #[test]
    fn config_defaults_and_validation() {
        let cfg = MicroBatchConfig::default();
        assert_eq!(cfg.max_batch_size, 32);
        assert_eq!(cfg.max_wait_ms, 3);
        assert_eq!(cfg.max_queue_depth, 1024);
        assert!(cfg.length_sort_enabled);
        assert!(cfg.validate().is_ok());

        for bad in [
            MicroBatchConfig::default().with_max_batch_size(0),
            MicroBatchConfig::default().with_max_queue_depth(0),
            MicroBatchConfig::default().with_max_wait_ms(0),
            MicroBatchConfig::default().with_max_wait_ms(51),
        ] {
            assert!(matches!(
                bad.validate(),
                Err(QuorixError::IllegalArgument { .. })
            ));
        }
    }
}
