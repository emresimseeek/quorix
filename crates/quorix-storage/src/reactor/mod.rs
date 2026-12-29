//! Storage reactor configuration, telemetry counters, error conversion, and [`InFlightSlab`].
//!
//! This module and [`native`] are 100% safe Rust. Platform-specific `unsafe` code for OS syscalls
//! lives exclusively in [`linux_uring`] and [`blocking_pool`].

use std::error::Error;
use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use quorix_common::QuorixError;

pub mod slab;

#[cfg(unix)]
pub mod blocking_pool;

#[cfg(target_os = "linux")]
pub mod linux_uring;

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub mod native;

pub use slab::{
    InFlightSlab, MAX_SLAB_CAPACITY, MIN_SLAB_CAPACITY, SlabDrain, SlabFull, decode_op_id,
    encode_op_id,
};

#[cfg(unix)]
pub use blocking_pool::{BlockingFile, BlockingStorageIo};

#[cfg(target_os = "linux")]
pub use linux_uring::{LinuxUringFile, LinuxUringStorageIo};

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use native::{NativeFile, NativeStorageIo, StorageBackendKind};

/// Minimum SQ ring size accepted by [`ReactorConfig`].
pub const MIN_RING_ENTRIES: u32 = MIN_SLAB_CAPACITY as u32;

/// Maximum SQ ring size accepted by [`ReactorConfig`].
pub const MAX_RING_ENTRIES: u32 = MAX_SLAB_CAPACITY as u32;

/// Default SQ ring size (`1024` entries).
pub const DEFAULT_RING_ENTRIES: u32 = MIN_RING_ENTRIES;

/// Lower bound on concurrent leaf blocking filesystem syscalls so opening/syncing hundreds of
/// shards at once does not spawn hundreds of Tokio blocking threads (and per-thread allocator
/// arenas). The effective limit is `max(8, available_parallelism)`.
#[cfg(unix)]
const MIN_CONCURRENT_BLOCKING_IO: usize = 8;

/// Bounds concurrent 1 MiB zero-fill preallocations so hundreds of shards receiving their first
/// write together allocate at most 4 MiB instead of hundreds of MiB.
#[cfg(unix)]
const MAX_CONCURRENT_PREALLOC: usize = 4;

#[cfg(unix)]
fn blocking_io_sem() -> &'static std::sync::Arc<tokio::sync::Semaphore> {
    static SEM: std::sync::OnceLock<std::sync::Arc<tokio::sync::Semaphore>> =
        std::sync::OnceLock::new();
    SEM.get_or_init(|| {
        let limit = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .max(MIN_CONCURRENT_BLOCKING_IO);
        std::sync::Arc::new(tokio::sync::Semaphore::new(limit))
    })
}

#[cfg(unix)]
static PREALLOC_SEM: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_CONCURRENT_PREALLOC);

#[cfg(unix)]
pub(crate) async fn run_blocking_io<F, R>(label: &str, f: F) -> quorix_common::QuorixResult<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let permit = std::sync::Arc::clone(blocking_io_sem())
        .acquire_owned()
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("{label} semaphore closed: {err}"),
            caused_by: None,
        })?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await
    .map_err(|err| QuorixError::Internal {
        reason: format!("{label} worker panicked: {err}"),
        caused_by: None,
    })
}

#[cfg(unix)]
pub(crate) async fn acquire_prealloc_permit()
-> quorix_common::QuorixResult<tokio::sync::SemaphorePermit<'static>> {
    PREALLOC_SEM
        .acquire()
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("preallocate_zeroed semaphore closed: {err}"),
            caused_by: None,
        })
}

/// Upper cap for the default worker formula `min(4, cores / 4).max(1)`.
pub const MAX_DEFAULT_WORKERS: usize = 4;

/// Lower cap for default blocking fallback worker threads.
pub const MIN_DEFAULT_BLOCKING_WORKERS: usize = 4;

/// Upper cap for default blocking fallback worker threads.
pub const MAX_DEFAULT_BLOCKING_WORKERS: usize = 16;

/// Configuration for dedicated storage I/O reactor threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReactorConfig {
    /// Number of dedicated reactor threads (`min(4, cores / 4).max(1)` by default).
    pub worker_count: usize,
    /// `io_uring` submission queue ring depth (clamped to `1024..=4096`).
    pub ring_entries: u32,
    /// Enable `IORING_SETUP_COOP_TASKRUN` when supported by the kernel.
    pub enable_coop_taskrun: bool,
    /// Maximum concurrent in-flight operations per reactor slab (clamped to `1024..=4096`).
    pub max_inflight_per_reactor: usize,
}

impl ReactorConfig {
    /// Computes `min(4, cores / 4).max(1)`.
    #[must_use]
    pub const fn default_worker_count_for_cores(cores: usize) -> usize {
        let quarter = cores / 4;
        if quarter == 0 {
            1
        } else if quarter > MAX_DEFAULT_WORKERS {
            MAX_DEFAULT_WORKERS
        } else {
            quarter
        }
    }

    /// Detects host parallelism and returns `min(4, cores / 4).max(1)`.
    #[must_use]
    pub fn default_worker_count() -> usize {
        #[cfg(miri)]
        {
            1
        }
        #[cfg(not(miri))]
        {
            let cores = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1);
            Self::default_worker_count_for_cores(cores)
        }
    }

    /// Computes `(cores * 2).clamp(4, 16)` for blocking I/O pools where each thread executes one
    /// synchronous syscall (`pwrite`/`fdatasync`/`F_FULLFSYNC`) at a time.
    #[must_use]
    pub const fn default_blocking_worker_count_for_cores(cores: usize) -> usize {
        let twice = cores.saturating_mul(2);
        if twice < MIN_DEFAULT_BLOCKING_WORKERS {
            MIN_DEFAULT_BLOCKING_WORKERS
        } else if twice > MAX_DEFAULT_BLOCKING_WORKERS {
            MAX_DEFAULT_BLOCKING_WORKERS
        } else {
            twice
        }
    }

    /// Detects host parallelism and returns `(cores * 2).clamp(4, 16)`.
    #[must_use]
    pub fn default_blocking_worker_count() -> usize {
        #[cfg(miri)]
        {
            MIN_DEFAULT_BLOCKING_WORKERS
        }
        #[cfg(not(miri))]
        {
            let cores = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1);
            Self::default_blocking_worker_count_for_cores(cores)
        }
    }

    /// Overrides the number of reactor worker threads (clamped to `>= 1` by [`Self::normalized`]).
    #[must_use]
    pub const fn with_worker_count(mut self, worker_count: usize) -> Self {
        self.worker_count = worker_count;
        self
    }

    /// Overrides the SQ ring depth (clamped to `1024..=4096` by [`Self::normalized`]).
    #[must_use]
    pub const fn with_ring_entries(mut self, ring_entries: u32) -> Self {
        self.ring_entries = ring_entries;
        self
    }

    /// Enables or disables `IORING_SETUP_COOP_TASKRUN`.
    #[must_use]
    pub const fn with_coop_taskrun(mut self, enable_coop_taskrun: bool) -> Self {
        self.enable_coop_taskrun = enable_coop_taskrun;
        self
    }

    /// Overrides the per-reactor [`InFlightSlab`] capacity (clamped to `1024..=4096`).
    #[must_use]
    pub const fn with_max_inflight_per_reactor(mut self, max_inflight_per_reactor: usize) -> Self {
        self.max_inflight_per_reactor = max_inflight_per_reactor;
        self
    }

    /// Returns a copy with `worker_count >= 1` and ring/slab bounds clamped to `1024..=4096`.
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            worker_count: self.worker_count.max(1),
            ring_entries: self.ring_entries.clamp(MIN_RING_ENTRIES, MAX_RING_ENTRIES),
            enable_coop_taskrun: self.enable_coop_taskrun,
            max_inflight_per_reactor: self
                .max_inflight_per_reactor
                .clamp(MIN_SLAB_CAPACITY, MAX_SLAB_CAPACITY),
        }
    }
}

impl Default for ReactorConfig {
    fn default() -> Self {
        Self {
            worker_count: Self::default_worker_count(),
            ring_entries: DEFAULT_RING_ENTRIES,
            enable_coop_taskrun: true,
            max_inflight_per_reactor: MIN_SLAB_CAPACITY,
        }
    }
}

/// Point-in-time snapshot of [`ReactorStats`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReactorStatsSnapshot {
    /// Total logical I/O operations submitted to reactor workers.
    pub submissions: u64,
    /// Total logical I/O operations completed by reactor workers.
    pub completions: u64,
    /// Number of `io_uring_enter` submission syscalls issued with at least one staged I/O SQE.
    pub enter_calls: u64,
    /// Number of `read_batch` calls submitted as a single reactor batch.
    pub batch_submissions: u64,
    /// Number of orphaned `AlignedBuf` buffers reclaimed strictly after completion.
    pub orphan_reclaimed: u64,
    /// Number of slots currently occupied across reactor [`InFlightSlab`] instances.
    pub inflight: usize,
}

/// Lock-free atomic counters shared across a reactor's worker threads and slabs.
#[derive(Debug, Default)]
pub struct ReactorStats {
    submissions: AtomicU64,
    completions: AtomicU64,
    enter_calls: AtomicU64,
    batch_submissions: AtomicU64,
    orphan_reclaimed: Arc<AtomicU64>,
    inflight: Arc<AtomicUsize>,
}

impl ReactorStats {
    /// Creates zero-initialized reactor counters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Captures a point-in-time [`ReactorStatsSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> ReactorStatsSnapshot {
        ReactorStatsSnapshot {
            submissions: self.submissions.load(Ordering::Relaxed),
            completions: self.completions.load(Ordering::Relaxed),
            enter_calls: self.enter_calls.load(Ordering::Relaxed),
            batch_submissions: self.batch_submissions.load(Ordering::Relaxed),
            orphan_reclaimed: self.orphan_reclaimed.load(Ordering::Relaxed),
            inflight: self.inflight.load(Ordering::Acquire),
        }
    }

    /// Returns a cloned `Arc` to the shared `inflight` counter for wiring into [`InFlightSlab`].
    #[must_use]
    pub fn inflight_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.inflight)
    }

    /// Returns a cloned `Arc` to the shared `orphan_reclaimed` counter for wiring into [`InFlightSlab`].
    #[must_use]
    pub fn orphan_reclaimed_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.orphan_reclaimed)
    }

    /// Increments `submissions` by `count`.
    #[inline]
    pub fn record_submission(&self, count: u64) {
        self.submissions.fetch_add(count, Ordering::Relaxed);
    }

    /// Increments `completions` by `count`.
    #[inline]
    pub fn record_completion(&self, count: u64) {
        self.completions.fetch_add(count, Ordering::Relaxed);
    }

    /// Increments `enter_calls` by 1.
    #[inline]
    pub fn record_enter_call(&self) {
        self.enter_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `batch_submissions` by 1.
    #[inline]
    pub fn record_batch_submission(&self) {
        self.batch_submissions.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `orphan_reclaimed` by `count`.
    #[inline]
    pub fn record_orphan_reclaimed(&self, count: u64) {
        self.orphan_reclaimed.fetch_add(count, Ordering::Relaxed);
    }

    /// Returns the total submitted logical operations.
    #[inline]
    #[must_use]
    pub fn submissions(&self) -> u64 {
        self.submissions.load(Ordering::Relaxed)
    }

    /// Returns the total completed logical operations.
    #[inline]
    #[must_use]
    pub fn completions(&self) -> u64 {
        self.completions.load(Ordering::Relaxed)
    }

    /// Returns the total `io_uring_enter` submission calls with staged I/O SQEs.
    #[inline]
    #[must_use]
    pub fn enter_calls(&self) -> u64 {
        self.enter_calls.load(Ordering::Relaxed)
    }

    /// Returns the total batch submissions recorded.
    #[inline]
    #[must_use]
    pub fn batch_submissions(&self) -> u64 {
        self.batch_submissions.load(Ordering::Relaxed)
    }

    /// Returns the total orphaned buffers reclaimed after completion.
    #[inline]
    #[must_use]
    pub fn orphan_reclaimed(&self) -> u64 {
        self.orphan_reclaimed.load(Ordering::Relaxed)
    }

    /// Returns the current number of occupied slab slots.
    #[inline]
    #[must_use]
    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }
}

/// Converts a [`std::io::Error`] into a [`QuorixError::Io`].
#[must_use]
pub fn io_error_to_quorix(err: io::Error) -> QuorixError {
    QuorixError::Io {
        reason: err.to_string(),
        caused_by: None,
    }
}

#[cfg(any(unix, test))]
pub(crate) fn io_error_with_context(context: impl fmt::Display, err: io::Error) -> QuorixError {
    QuorixError::Io {
        reason: format!("{context}: {err}"),
        caused_by: None,
    }
}

/// Returns `true` when `err` indicates `io_uring` is blocked or unsupported (`EPERM`/`ENOSYS`).
#[must_use]
pub fn is_uring_unavailable(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(err.raw_os_error(), Some(libc::EPERM | libc::ENOSYS))
    }
    #[cfg(not(unix))]
    {
        matches!(
            err.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported
        )
    }
}

/// Error returned when initializing a Linux `io_uring` reactor fails.
///
/// Distinguishes `EPERM`/`ENOSYS` seccomp/kernel unavailability ([`Self::Unavailable`]) from
/// unexpected initialization failures ([`Self::Io`]) so fallback selection can react cleanly.
#[derive(Debug)]
pub enum UringInitError {
    /// `io_uring_setup` failed with `EPERM` or `ENOSYS` (for example under container `seccomp`).
    Unavailable {
        /// Raw OS errno when available (`EPERM` or `ENOSYS`).
        raw_os_error: Option<i32>,
        /// Underlying OS error returned by `io_uring_setup`.
        source: io::Error,
    },
    /// Any other I/O error encountered during ring setup or reactor thread startup.
    Io(io::Error),
}

impl UringInitError {
    /// Classifies a [`std::io::Error`] from `io_uring` initialization into [`Self`].
    #[must_use]
    pub fn from_io_error(source: io::Error) -> Self {
        if is_uring_unavailable(&source) {
            Self::Unavailable {
                raw_os_error: source.raw_os_error(),
                source,
            }
        } else {
            Self::Io(source)
        }
    }

    /// Returns `true` if `io_uring` is unavailable due to `EPERM`/`ENOSYS`.
    #[must_use]
    pub const fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable { .. })
    }

    /// Returns the raw OS errno carried by the underlying error, if present.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Self::Unavailable {
                raw_os_error,
                source,
            } => (*raw_os_error).or_else(|| source.raw_os_error()),
            Self::Io(source) => source.raw_os_error(),
        }
    }

    /// Borrows the underlying [`std::io::Error`].
    #[must_use]
    pub const fn io_error(&self) -> &io::Error {
        match self {
            Self::Unavailable { source, .. } | Self::Io(source) => source,
        }
    }

    /// Consumes this error and converts it into a [`QuorixError::Io`].
    #[must_use]
    pub fn into_quorix_error(self) -> QuorixError {
        match self {
            Self::Unavailable {
                raw_os_error,
                source,
            } => QuorixError::Io {
                reason: format!("io_uring unavailable (errno={raw_os_error:?}): {source}"),
                caused_by: None,
            },
            Self::Io(source) => io_error_to_quorix(source),
        }
    }
}

impl fmt::Display for UringInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable {
                raw_os_error,
                source,
            } => write!(f, "io_uring unavailable (errno={raw_os_error:?}): {source}"),
            Self::Io(source) => write!(f, "io_uring initialization failed: {source}"),
        }
    }
}

impl Error for UringInitError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.io_error())
    }
}

impl From<UringInitError> for QuorixError {
    fn from(err: UringInitError) -> Self {
        err.into_quorix_error()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_worker_count_matches_rfc010_formula() {
        assert_eq!(ReactorConfig::default_worker_count_for_cores(0), 1);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(1), 1);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(3), 1);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(4), 1);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(7), 1);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(8), 2);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(12), 3);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(16), 4);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(64), 4);
        assert_eq!(ReactorConfig::default_worker_count_for_cores(128), 4);
    }

    #[test]
    fn default_blocking_worker_count_scales_with_cores_and_clamps() {
        assert_eq!(ReactorConfig::default_blocking_worker_count_for_cores(0), 4);
        assert_eq!(ReactorConfig::default_blocking_worker_count_for_cores(1), 4);
        assert_eq!(ReactorConfig::default_blocking_worker_count_for_cores(2), 4);
        assert_eq!(ReactorConfig::default_blocking_worker_count_for_cores(4), 8);
        assert_eq!(
            ReactorConfig::default_blocking_worker_count_for_cores(6),
            12
        );
        assert_eq!(
            ReactorConfig::default_blocking_worker_count_for_cores(8),
            16
        );
        assert_eq!(
            ReactorConfig::default_blocking_worker_count_for_cores(64),
            16
        );
    }

    #[test]
    fn reactor_config_defaults_and_clamping() {
        let cfg = ReactorConfig::default();
        assert!((1..=MAX_DEFAULT_WORKERS).contains(&cfg.worker_count));
        assert_eq!(cfg.ring_entries, DEFAULT_RING_ENTRIES);
        assert!(cfg.enable_coop_taskrun);
        assert_eq!(cfg.max_inflight_per_reactor, MIN_SLAB_CAPACITY);

        let low = ReactorConfig::default()
            .with_worker_count(0)
            .with_ring_entries(16)
            .with_coop_taskrun(false)
            .with_max_inflight_per_reactor(8)
            .normalized();
        assert_eq!(low.worker_count, 1);
        assert_eq!(low.ring_entries, MIN_RING_ENTRIES);
        assert!(!low.enable_coop_taskrun);
        assert_eq!(low.max_inflight_per_reactor, MIN_SLAB_CAPACITY);

        let high = ReactorConfig::default()
            .with_worker_count(8)
            .with_ring_entries(32_768)
            .with_max_inflight_per_reactor(32_768)
            .normalized();
        assert_eq!(high.worker_count, 8);
        assert_eq!(high.ring_entries, MAX_RING_ENTRIES);
        assert_eq!(high.max_inflight_per_reactor, MAX_SLAB_CAPACITY);
    }

    #[test]
    fn reactor_stats_and_shared_slab_counters_snapshot() {
        let stats = ReactorStats::new();
        let mut slab: InFlightSlab<u8> = InFlightSlab::with_shared_counters(
            MIN_SLAB_CAPACITY,
            stats.inflight_counter(),
            stats.orphan_reclaimed_counter(),
        );

        let id = slab.insert(7).expect("insert");
        stats.record_submission(4);
        stats.record_batch_submission();
        stats.record_enter_call();
        stats.record_completion(3);
        stats.record_orphan_reclaimed(2);

        let snap = stats.snapshot();
        assert_eq!(
            snap,
            ReactorStatsSnapshot {
                submissions: 4,
                completions: 3,
                enter_calls: 1,
                batch_submissions: 1,
                orphan_reclaimed: 2,
                inflight: 1,
            }
        );

        assert!(slab.reclaim_orphaned(id));
        assert_eq!(stats.inflight(), 0);
        assert_eq!(stats.orphan_reclaimed(), 3);
        assert_eq!(stats.submissions(), 4);
        assert_eq!(stats.completions(), 3);
        assert_eq!(stats.enter_calls(), 1);
        assert_eq!(stats.batch_submissions(), 1);
    }

    #[test]
    fn io_error_to_quorix_and_uring_unavailable_detection() {
        let qerr = io_error_to_quorix(io::Error::new(io::ErrorKind::NotFound, "missing file"));
        assert!(matches!(qerr, QuorixError::Io { .. }));
        assert!(qerr.to_string().contains("missing file"));

        let ctx_err = io_error_with_context(
            "open /tmp/a",
            io::Error::new(io::ErrorKind::PermissionDenied, "denied"),
        );
        assert!(ctx_err.to_string().contains("open /tmp/a"));

        #[cfg(unix)]
        {
            let eperm = io::Error::from_raw_os_error(libc::EPERM);
            let enosys = io::Error::from_raw_os_error(libc::ENOSYS);
            let einval = io::Error::from_raw_os_error(libc::EINVAL);

            assert!(is_uring_unavailable(&eperm));
            assert!(is_uring_unavailable(&enosys));
            assert!(!is_uring_unavailable(&einval));

            let init_eperm = UringInitError::from_io_error(eperm);
            assert!(init_eperm.is_unavailable());
            assert_eq!(init_eperm.raw_os_error(), Some(libc::EPERM));
            assert!(init_eperm.source().is_some());
            assert!(init_eperm.to_string().contains("unavailable"));
            let q_init: QuorixError = init_eperm.into();
            assert!(matches!(q_init, QuorixError::Io { .. }));

            let init_einval = UringInitError::from_io_error(einval);
            assert!(!init_einval.is_unavailable());
            assert_eq!(init_einval.raw_os_error(), Some(libc::EINVAL));
            assert!(init_einval.to_string().contains("initialization failed"));
            let q_einval: QuorixError = init_einval.into();
            assert!(matches!(q_einval, QuorixError::Io { .. }));
        }
    }
}
