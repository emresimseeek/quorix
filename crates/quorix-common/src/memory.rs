//! JVM-less memory limit detection, workload budget profiles, and hierarchical circuit breakers.
//!
//! Quorix partitions its usable memory ceiling (`cgroup v2
//! memory.max` or `90%` of physical RAM) deterministically across six pools with zero JVM GC heap
//! ceiling, and enforces OpenSearch 3.10.1-compatible hierarchical circuit breakers backed by
//! lock-free `AtomicU64` counters and thread-local credit batching.

use std::cell::RefCell;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use serde::{Deserialize, Serialize};

use crate::error::{QuorixError, QuorixResult};

/// Default fallback memory ceiling (`4 GiB`) when OS/container detection is unavailable.
pub const DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Default per-script Painless memory breaker limit (`16 MiB`).
pub const DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES: u64 = 16 * 1024 * 1024;

/// Default thread-local credit batch size (`64 KiB`) for hot-path small breaker reservations.
pub const DEFAULT_TL_BATCH_BYTES: u64 = 64 * 1024;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const TIB: u64 = 1024 * GIB;

const BREAKER_COUNT: usize = 6;

/// Monotonic identifier assigned to each [`CircuitBreakerRegistry`] instance so thread-local
/// credit caches never collide across registries.
static NEXT_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TLS_CACHE: RefCell<TlsCache> = const { RefCell::new(TlsCache::new()) };
}

/// Computes `floor(total * pct / 100)` using widening `u128` arithmetic to avoid overflow.
#[inline]
const fn pct_floor(total: u64, pct: u64) -> u64 {
    ((total as u128 * pct as u128) / 100) as u64
}

/// Parses a Linux cgroup v2 `memory.max` file payload.
///
/// Returns `None` for `"max"` (unlimited), empty content, or unparseable values.
///
/// # Examples
/// ```
/// use quorix_common::parse_cgroup_v2_memory_max;
///
/// assert_eq!(parse_cgroup_v2_memory_max("max\n"), None);
/// assert_eq!(parse_cgroup_v2_memory_max("34359738368\n"), Some(34_359_738_368));
/// ```
#[must_use]
pub fn parse_cgroup_v2_memory_max(content: &str) -> Option<u64> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parses a Linux cgroup v1 `memory.limit_in_bytes` payload.
///
/// Returns `None` for empty/unparseable values, zero, kernel "unlimited" sentinels (`>= 2^60`),
/// or limits at or above `host_total`.
#[must_use]
pub fn parse_cgroup_v1_memory_limit_bytes(content: &str, host_total: Option<u64>) -> Option<u64> {
    const UNLIMITED_SENTINEL: u64 = 1u64 << 60;
    let val = content.trim().parse::<u64>().ok()?;
    if val == 0 || val >= UNLIMITED_SENTINEL {
        return None;
    }
    if let Some(total) = host_total
        && val >= total
    {
        return None;
    }
    Some(val)
}

/// Real-memory usage classification against the node/container memory limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    /// Below the soft mark; normal ingest proceeds without extra checks.
    Normal,
    /// At or above [`REAL_MEMORY_SOFT_RATIO_PCT`]; flush largest buffers, trim, and wait briefly.
    Soft,
    /// At or above [`REAL_MEMORY_HARD_RATIO_PCT`]; reject new bulk requests with HTTP `429`.
    Hard,
}

/// Soft real-memory pressure mark as a percentage of the node/container limit (`65%`).
pub const REAL_MEMORY_SOFT_RATIO_PCT: u64 = 65;

/// Hard real-memory pressure mark as a percentage of the node/container limit (`80%`).
pub const REAL_MEMORY_HARD_RATIO_PCT: u64 = 80;

/// Minimum interval between real-memory `/proc/self/status` reads on the normal fast path.
const REAL_MEMORY_SAMPLE_INTERVAL_MS: u64 = 25;

/// Parses anonymous resident memory (`RssAnon`) from a Linux `/proc/self/status` payload in bytes.
///
/// The kernel reports `RssAnon:` in KiB regardless of page size, excluding file-backed page cache
/// and other processes in the container or cgroup.
#[must_use]
pub fn parse_proc_status_rss_anon_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        let Some(rest) = line.trim_start().strip_prefix("RssAnon:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let val = parts.next()?.parse::<u64>().ok()?;
        return match parts.next() {
            Some(unit) if unit.eq_ignore_ascii_case("kB") || unit.eq_ignore_ascii_case("KiB") => {
                val.checked_mul(KIB)
            }
            None => val.checked_mul(KIB),
            Some(_) => None,
        };
    }
    None
}

#[cfg(target_os = "linux")]
fn read_process_memory_used_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_rss_anon_bytes(&status)
}

#[cfg(not(target_os = "linux"))]
fn read_process_memory_used_bytes() -> Option<u64> {
    None
}

fn sample_real_memory_bytes(force: bool) -> Option<u64> {
    static ANCHOR: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_SAMPLE_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_BYTES: AtomicU64 = AtomicU64::new(0);

    let now_ms = u64::try_from(
        ANCHOR
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis(),
    )
    .unwrap_or(u64::MAX)
    .max(1);
    let prev_ms = LAST_SAMPLE_MS.load(Ordering::Relaxed);
    if !force && prev_ms != 0 && now_ms.saturating_sub(prev_ms) < REAL_MEMORY_SAMPLE_INTERVAL_MS {
        let cached = LAST_BYTES.load(Ordering::Relaxed);
        return (cached > 0).then_some(cached);
    }
    if !force
        && LAST_SAMPLE_MS
            .compare_exchange(prev_ms, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
    {
        let cached = LAST_BYTES.load(Ordering::Relaxed);
        return (cached > 0).then_some(cached);
    }
    let used = read_process_memory_used_bytes()?;
    LAST_BYTES.store(used, Ordering::Relaxed);
    LAST_SAMPLE_MS.store(now_ms, Ordering::Release);
    Some(used)
}

/// Parses `MemTotal` from a Linux `/proc/meminfo` payload and converts it to bytes.
///
/// Supports `kB`/`KiB`, `mB`/`MB`/`MiB`, `gB`/`GB`/`GiB`, and `B` (or unitless bytes), returning
/// `None` if `MemTotal:` is missing, malformed, uses an unknown unit, or overflows `u64`.
///
/// # Examples
/// ```
/// use quorix_common::parse_proc_meminfo_total_bytes;
///
/// let sample = "MemTotal:       32768000 kB\nMemFree:        1024 kB\n";
/// assert_eq!(parse_proc_meminfo_total_bytes(sample), Some(32_768_000 * 1024));
/// ```
#[must_use]
pub fn parse_proc_meminfo_total_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        let Some(rest) = line.trim_start().strip_prefix("MemTotal:") else {
            continue;
        };
        let mut tokens = rest.split_ascii_whitespace();
        let value = tokens.next()?.parse::<u64>().ok()?;
        let multiplier = match tokens.next() {
            None => 1u64,
            Some(unit) => match unit.to_ascii_lowercase().as_str() {
                "b" => 1,
                "kb" | "kib" => KIB,
                "mb" | "mib" => MIB,
                "gb" | "gib" => GIB,
                _ => return None,
            },
        };
        return value.checked_mul(multiplier);
    }
    None
}

/// Parses a `QUORIX_MEMORY_LIMIT` environment override string into a non-zero byte count.
///
/// Accepts plain byte counts or binary suffixes (`K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`,
/// `T`/`TB`/`TiB`, case-insensitive). Rejects zero, negative values, unknown suffixes, and overflow.
///
/// # Examples
/// ```
/// use quorix_common::parse_memory_limit_override;
///
/// assert_eq!(parse_memory_limit_override("32G"), Some(32 * 1024 * 1024 * 1024));
/// assert_eq!(parse_memory_limit_override("512MiB"), Some(512 * 1024 * 1024));
/// assert_eq!(parse_memory_limit_override("0"), None);
/// ```
#[must_use]
pub fn parse_memory_limit_override(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let digit_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return None;
    }

    let value = trimmed[..digit_end].parse::<u64>().ok()?;
    if value == 0 {
        return None;
    }

    let suffix = trimmed[digit_end..].trim().to_ascii_lowercase();
    let multiplier = match suffix.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => KIB,
        "m" | "mb" | "mib" => MIB,
        "g" | "gb" | "gib" => GIB,
        "t" | "tb" | "tib" => TIB,
        _ => return None,
    };

    value.checked_mul(multiplier)
}

/// Resolves the effective memory ceiling from an optional override, cgroup v2 limit, and host RAM.
///
/// Precedence:
/// 1. Valid `QUORIX_MEMORY_LIMIT` override (`env_override`).
/// 2. Minimum of non-zero `cgroup_max_bytes` and `90%` of non-zero `host_physical_bytes`.
/// 3. Whichever of `cgroup_max_bytes` or `90%` of `host_physical_bytes` is available.
/// 4. [`DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES`] (`4 GiB`).
#[must_use]
pub fn resolve_memory_limit_bytes(
    env_override: Option<&str>,
    cgroup_max_bytes: Option<u64>,
    host_physical_bytes: Option<u64>,
) -> u64 {
    if let Some(override_bytes) = env_override.and_then(parse_memory_limit_override) {
        return override_bytes;
    }

    let host_90 = host_physical_bytes
        .filter(|&bytes| bytes > 0)
        .map(|bytes| pct_floor(bytes, 90));

    match (cgroup_max_bytes.filter(|&bytes| bytes > 0), host_90) {
        (Some(cgroup), Some(host)) => cgroup.min(host),
        (Some(cgroup), None) => cgroup,
        (None, Some(host)) => host,
        (None, None) => DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES,
    }
}

/// Detects the node's usable memory ceiling in bytes using safe standard-library APIs.
///
/// Checks `QUORIX_MEMORY_LIMIT` first, then queries platform memory limits:
/// - Linux: `min(cgroup v2 memory.max or cgroup v1 memory.limit_in_bytes, 90% of /proc/meminfo MemTotal)`.
/// - macOS: `90%` of `sysctl -n hw.memsize`.
/// - Other platforms or failed detection: [`DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES`] (`4 GiB`).
#[must_use]
pub fn detect_memory_limit_bytes() -> u64 {
    if let Some(override_bytes) = std::env::var("QUORIX_MEMORY_LIMIT")
        .ok()
        .as_deref()
        .and_then(parse_memory_limit_override)
    {
        return override_bytes;
    }

    detect_platform_memory_limit_bytes()
}

#[cfg(target_os = "linux")]
fn detect_platform_memory_limit_bytes() -> u64 {
    let host_total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(parse_proc_meminfo_total_bytes);
    let cgroup_max = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .as_deref()
        .and_then(parse_cgroup_v2_memory_max)
        .or_else(|| {
            std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                .ok()
                .as_deref()
                .and_then(|s| parse_cgroup_v1_memory_limit_bytes(s, host_total))
        });
    resolve_memory_limit_bytes(None, cgroup_max, host_total)
}

#[cfg(target_os = "macos")]
fn detect_platform_memory_limit_bytes() -> u64 {
    use std::process::Command;

    let output = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .or_else(|_| Command::new("sysctl").args(["-n", "hw.memsize"]).output())
        .ok();
    let host_total = output
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok());
    resolve_memory_limit_bytes(None, None, host_total)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn detect_platform_memory_limit_bytes() -> u64 {
    resolve_memory_limit_bytes(None, None, None)
}

/// Workload memory allocation profile (`node.memory.profile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryProfile {
    /// Default balanced split: OS page cache 40%, k-NN 25%, `foyer` 10%, indexing 10%, query 10%, runtime 5%.
    #[default]
    Balanced,
    /// Vector-heavy split: OS page cache 25%, k-NN 45%, `foyer` 8%, indexing 7%, query 10%, runtime 5%.
    VectorHeavy,
    /// Logs-ingest split: OS page cache 45%, k-NN 5%, `foyer` 15%, indexing 20%, query 10%, runtime 5%.
    LogsIngest,
}

impl MemoryProfile {
    /// Returns the canonical OpenSearch/Quorix configuration string for this profile.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::VectorHeavy => "vector_heavy",
            Self::LogsIngest => "logs_ingest",
        }
    }

    /// Returns `(os_page_cache, knn, foyer, indexing_buffer, query_in_flight, runtime_constants)` percentages.
    const fn percentages(self) -> (u64, u64, u64, u64, u64, u64) {
        match self {
            Self::Balanced => (40, 25, 10, 10, 10, 5),
            Self::VectorHeavy => (25, 45, 8, 7, 10, 5),
            Self::LogsIngest => (45, 5, 15, 20, 10, 5),
        }
    }
}

impl fmt::Display for MemoryProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryProfile {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" => Ok(Self::Balanced),
            "vector_heavy" => Ok(Self::VectorHeavy),
            "logs_ingest" => Ok(Self::LogsIngest),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unknown memory profile [{other}]; expected one of [balanced, vector_heavy, logs_ingest]"
                ),
            }),
        }
    }
}

/// Deterministic JVM-less memory budget split across the six Quorix memory pools.
///
/// The sum of all six pool byte fields is guaranteed to equal `total_bytes` for every `u64` value;
/// any integer-division rounding remainder (`0..=5` bytes) is assigned deterministically to the
/// kernel-managed `os_page_cache_bytes` pool.
///
/// # Examples
/// ```
/// use quorix_common::{MemoryBudget, MemoryProfile};
///
/// let total = 32 * 1024 * 1024 * 1024;
/// let budget = MemoryBudget::from_total_bytes(total, MemoryProfile::Balanced);
/// assert_eq!(budget.allocated_sum_bytes(), total);
/// assert_eq!(budget.knn_bytes, 8 * 1024 * 1024 * 1024);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// Workload profile used to derive this split.
    pub profile: MemoryProfile,
    /// Total memory ceiling in bytes (`M`).
    pub total_bytes: u64,
    /// Kernel-managed OS page cache pool for immutable `mmap` `.qseg` sections.
    pub os_page_cache_bytes: u64,
    /// Vector / k-NN pool (HNSW, RaBitQ RAM, SoA factors).
    pub knn_bytes: u64,
    /// `foyer` S3-FIFO caches (filter bitsets, request cache, DLS).
    pub foyer_cache_bytes: u64,
    /// Indexing buffer (per-thread DWPT, `LiveVersionMap`, `AlignedBufPool`).
    pub indexing_buffer_bytes: u64,
    /// Query execution & in-flight request pool (`bumpalo`, aggregations, `_bulk`, network).
    pub query_in_flight_bytes: u64,
    /// Runtime constants (`ClusterState`, Painless `CodeSlab`, `wasmtime` pool, reactors/stacks).
    pub runtime_constants_bytes: u64,
}

/// Smallest default write-buffer budget (`4 MiB`).
pub const MIN_WRITE_BUFFER_BYTES: u64 = 4 * MIB;

/// Largest default write-buffer budget (`256 MiB`).
pub const MAX_WRITE_BUFFER_BYTES: u64 = 256 * MIB;

/// The default write-buffer budget is the memory ceiling divided by this value: `128 MiB` for a
/// `3 GiB` ceiling, proportionally less for smaller ones.
pub const WRITE_BUFFER_MEMORY_DIVISOR: u64 = 24;

/// An explicit `indices.memory.index_buffer_size`: a share of the memory ceiling or a byte size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexBufferSetting {
    /// Share of the memory ceiling in basis points (`10%` is `1000`).
    Percent {
        /// Hundredths of a percent.
        basis_points: u32,
    },
    /// Absolute number of bytes.
    Bytes(u64),
}

impl IndexBufferSetting {
    /// Parses `"<n>%"` (fractions allowed) or a byte size such as `"96mb"`.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if let Some(percent) = trimmed.strip_suffix('%') {
            let value: f64 = percent.trim().parse().ok()?;
            if !value.is_finite() || value <= 0.0 || value > 100.0 {
                return None;
            }
            return Some(Self::Percent {
                basis_points: (value * 100.0).round() as u32,
            });
        }
        parse_memory_limit_override(trimmed).map(Self::Bytes)
    }

    /// Resolves the setting to bytes for a node whose memory ceiling is `total_bytes`.
    #[must_use]
    pub fn resolve(self, total_bytes: u64) -> u64 {
        match self {
            Self::Percent { basis_points } => {
                (u128::from(total_bytes) * u128::from(basis_points) / 10_000) as u64
            }
            Self::Bytes(bytes) => bytes,
        }
    }
}

impl MemoryBudget {
    /// Splits `total_bytes` deterministically according to `profile`.
    #[must_use]
    pub const fn from_total_bytes(total_bytes: u64, profile: MemoryProfile) -> Self {
        let (_os_pct, knn_pct, foyer_pct, indexing_pct, query_pct, runtime_pct) =
            profile.percentages();

        let knn_bytes = pct_floor(total_bytes, knn_pct);
        let foyer_cache_bytes = pct_floor(total_bytes, foyer_pct);
        let indexing_buffer_bytes = pct_floor(total_bytes, indexing_pct);
        let query_in_flight_bytes = pct_floor(total_bytes, query_pct);
        let runtime_constants_bytes = pct_floor(total_bytes, runtime_pct);

        let non_mmap = knn_bytes
            + foyer_cache_bytes
            + indexing_buffer_bytes
            + query_in_flight_bytes
            + runtime_constants_bytes;
        let os_page_cache_bytes = total_bytes - non_mmap;

        Self {
            profile,
            total_bytes,
            os_page_cache_bytes,
            knn_bytes,
            foyer_cache_bytes,
            indexing_buffer_bytes,
            query_in_flight_bytes,
            runtime_constants_bytes,
        }
    }

    /// Detects the host/container memory ceiling and computes a budget for `profile`.
    #[must_use]
    pub fn detect(profile: MemoryProfile) -> Self {
        Self::from_total_bytes(detect_memory_limit_bytes(), profile)
    }

    /// Returns the total non-mmap budget (`total_bytes - os_page_cache_bytes`).
    #[must_use]
    pub const fn non_mmap_bytes(&self) -> u64 {
        self.total_bytes - self.os_page_cache_bytes
    }

    /// Returns the exact sum of all six budget pools (always equal to `total_bytes`).
    #[must_use]
    pub const fn allocated_sum_bytes(&self) -> u64 {
        self.os_page_cache_bytes
            + self.knn_bytes
            + self.foyer_cache_bytes
            + self.indexing_buffer_bytes
            + self.query_in_flight_bytes
            + self.runtime_constants_bytes
    }

    /// Returns the total size of all write buffers (documents indexed but not yet flushed).
    ///
    /// Without an explicit setting, small containers (e.g. `1 GiB`) may use up to their full
    /// indexing pool (capped at `128 MiB`) so many indices do not thrash tiny segments; larger
    /// ceilings keep `total_bytes / 24`, bounded by [`MIN_WRITE_BUFFER_BYTES`]..=
    /// [`MAX_WRITE_BUFFER_BYTES`] and never above the profile's indexing pool (`102 MiB` for
    /// `1 GiB`, `128 MiB` for `2–3 GiB`, `256 MiB` for `6 GiB`). An explicit
    /// `indices.memory.index_buffer_size` is honoured as configured, only kept within
    /// `1 MiB..=total_bytes / 2`.
    #[must_use]
    pub fn write_buffer_bytes(&self, explicit: Option<IndexBufferSetting>) -> u64 {
        match explicit {
            Some(setting) => setting
                .resolve(self.total_bytes)
                .clamp(MIB, (self.total_bytes / 2).max(MIB)),
            None => (self.total_bytes / WRITE_BUFFER_MEMORY_DIVISOR)
                .max(self.indexing_buffer_bytes.min(128 * MIB))
                .clamp(MIN_WRITE_BUFFER_BYTES, MAX_WRITE_BUFFER_BYTES)
                .min(self.indexing_buffer_bytes.max(MIN_WRITE_BUFFER_BYTES)),
        }
    }

    /// Derives the default hierarchical [`BreakerLimits`] from this budget.
    #[must_use]
    pub const fn default_breaker_limits(&self) -> BreakerLimits {
        BreakerLimits::from_budget(self)
    }
}

/// Canonical circuit breaker identifiers matching OpenSearch 3.10.1 breaker hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerKind {
    /// Total parent breaker bounding the sum of all active child reservations.
    Parent,
    /// Single-request query/aggregation/sort/scroll breaker.
    Request,
    /// In-flight HTTP and Plane-1/2 transport body buffer breaker.
    InFlightRequests,
    /// Fielddata and eager global-ordinals breaker (`PERMANENT` durability).
    Fielddata,
    /// k-NN graph and vector index RAM breaker.
    Knn,
    /// Painless script arena memory breaker.
    Script,
}

impl BreakerKind {
    /// All six breaker kinds in canonical index order.
    pub const ALL: [Self; BREAKER_COUNT] = [
        Self::Parent,
        Self::Request,
        Self::InFlightRequests,
        Self::Fielddata,
        Self::Knn,
        Self::Script,
    ];

    /// The five child breakers accounted under [`Self::Parent`].
    pub const CHILDREN: [Self; BREAKER_COUNT - 1] = [
        Self::Request,
        Self::InFlightRequests,
        Self::Fielddata,
        Self::Knn,
        Self::Script,
    ];

    /// Returns the canonical OpenSearch breaker name used in error messages and stats.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Parent => "parent",
            Self::Request => "request",
            Self::InFlightRequests => "in_flight_requests",
            Self::Fielddata => "fielddata",
            Self::Knn => "knn",
            Self::Script => "script",
        }
    }

    /// Returns the corresponding OpenSearch configuration setting name.
    #[must_use]
    pub const fn setting_name(self) -> &'static str {
        match self {
            Self::Parent => "indices.breaker.total.limit",
            Self::Request => "indices.breaker.request.limit",
            Self::InFlightRequests => "network.breaker.inflight_requests.limit",
            Self::Fielddata => "indices.breaker.fielddata.limit",
            Self::Knn => "knn.memory.circuit_breaker.limit",
            Self::Script => "script.painless.memory.limit",
        }
    }

    /// Returns the OpenSearch `durability` label emitted on `circuit_breaking_exception`.
    #[must_use]
    pub const fn durability(self) -> &'static str {
        match self {
            Self::Fielddata => "PERMANENT",
            Self::Parent | Self::Request | Self::InFlightRequests | Self::Knn | Self::Script => {
                "TRANSIENT"
            }
        }
    }

    /// Returns `true` if this kind is [`Self::Parent`].
    #[must_use]
    pub const fn is_parent(self) -> bool {
        matches!(self, Self::Parent)
    }

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::Parent => 0,
            Self::Request => 1,
            Self::InFlightRequests => 2,
            Self::Fielddata => 3,
            Self::Knn => 4,
            Self::Script => 5,
        }
    }
}

impl fmt::Display for BreakerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Configured byte ceilings for all six breakers in a [`CircuitBreakerRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakerLimits {
    /// Total parent limit (`95%` of `budget.non_mmap_bytes()` by default).
    pub parent: u64,
    /// Single-request limit (`60%` of `budget.query_in_flight_bytes` by default).
    pub request: u64,
    /// In-flight HTTP/transport buffer limit (`100%` of `budget.query_in_flight_bytes` by default).
    pub in_flight_requests: u64,
    /// Fielddata / global ordinals limit (`40%` of `budget.non_mmap_bytes()` by default).
    pub fielddata: u64,
    /// k-NN vector graph limit (`budget.knn_bytes` by default — 25%, 45%, or 5% of total).
    pub knn: u64,
    /// Per-script Painless limit ([`DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES`] = `16 MiB` by default).
    pub script: u64,
}

impl BreakerLimits {
    /// Computes default breaker ceilings from a [`MemoryBudget`].
    ///
    /// - `parent`: `95%` of `budget.non_mmap_bytes()`
    /// - `request`: `60%` of `budget.query_in_flight_bytes`
    /// - `in_flight_requests`: `100%` of `budget.query_in_flight_bytes`
    /// - `fielddata`: `40%` of `budget.non_mmap_bytes()`
    /// - `knn`: `budget.knn_bytes`
    /// - `script`: [`DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES`] (`16 MiB`)
    #[must_use]
    pub const fn from_budget(budget: &MemoryBudget) -> Self {
        let non_mmap = budget.non_mmap_bytes();
        Self {
            parent: pct_floor(non_mmap, 95),
            request: pct_floor(budget.query_in_flight_bytes, 60),
            in_flight_requests: budget.query_in_flight_bytes,
            fielddata: pct_floor(non_mmap, 40),
            knn: budget.knn_bytes,
            script: DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES,
        }
    }

    /// Returns the configured byte limit for `kind`.
    #[must_use]
    pub const fn limit_for(&self, kind: BreakerKind) -> u64 {
        match kind {
            BreakerKind::Parent => self.parent,
            BreakerKind::Request => self.request,
            BreakerKind::InFlightRequests => self.in_flight_requests,
            BreakerKind::Fielddata => self.fielddata,
            BreakerKind::Knn => self.knn,
            BreakerKind::Script => self.script,
        }
    }

    /// Overrides the `parent` breaker limit.
    #[must_use]
    pub const fn with_parent(mut self, bytes: u64) -> Self {
        self.parent = bytes;
        self
    }

    /// Overrides the `request` breaker limit.
    #[must_use]
    pub const fn with_request(mut self, bytes: u64) -> Self {
        self.request = bytes;
        self
    }

    /// Overrides the `in_flight_requests` breaker limit.
    #[must_use]
    pub const fn with_in_flight_requests(mut self, bytes: u64) -> Self {
        self.in_flight_requests = bytes;
        self
    }

    /// Overrides the `fielddata` breaker limit.
    #[must_use]
    pub const fn with_fielddata(mut self, bytes: u64) -> Self {
        self.fielddata = bytes;
        self
    }

    /// Overrides the `knn` breaker limit.
    #[must_use]
    pub const fn with_knn(mut self, bytes: u64) -> Self {
        self.knn = bytes;
        self
    }

    /// Overrides the `script` breaker limit.
    #[must_use]
    pub const fn with_script(mut self, bytes: u64) -> Self {
        self.script = bytes;
        self
    }
}

/// Point-in-time telemetry snapshot for a single breaker (used by `_nodes/stats/breaker`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BreakerStats {
    /// Breaker identifier.
    pub kind: BreakerKind,
    /// Configured byte ceiling.
    pub limit_bytes: u64,
    /// Currently reserved bytes (including cached thread-local credits not yet released).
    pub estimated_bytes: u64,
    /// Cumulative count of trips rejected with `429 circuit_breaking_exception`.
    pub tripped_count: u64,
    /// Estimation overhead multiplier (defaults to `1.0`).
    pub overhead: f64,
}

#[derive(Debug)]
struct BreakerCounter {
    limit_bytes: u64,
    estimated_bytes: AtomicU64,
    tripped_count: AtomicU64,
}

impl BreakerCounter {
    const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            estimated_bytes: AtomicU64::new(0),
            tripped_count: AtomicU64::new(0),
        }
    }
}

/// Per-thread pre-reserved credit bank for one registry.
///
/// Conservation invariant: every byte stored in `credits[k]` for a child `k` is already accounted
/// in BOTH `breakers[k].estimated_bytes` and `breakers[Parent].estimated_bytes`; every byte in
/// `credits[Parent]` is already accounted in `breakers[Parent].estimated_bytes`.
#[derive(Debug)]
struct ThreadCreditSlot {
    credits: [AtomicU64; BREAKER_COUNT],
}

impl ThreadCreditSlot {
    const fn new() -> Self {
        Self {
            credits: [const { AtomicU64::new(0) }; BREAKER_COUNT],
        }
    }
}

struct TlsRegistryEntry {
    registry_id: u64,
    inner: Weak<RegistryInner>,
    slot: Arc<ThreadCreditSlot>,
}

struct TlsCache {
    entries: Vec<TlsRegistryEntry>,
}

impl TlsCache {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn find(&self, registry_id: u64) -> Option<&Arc<ThreadCreditSlot>> {
        self.entries
            .iter()
            .find(|entry| entry.registry_id == registry_id)
            .map(|entry| &entry.slot)
    }
}

impl Drop for TlsCache {
    fn drop(&mut self) {
        for entry in self.entries.drain(..) {
            if let Some(inner) = entry.inner.upgrade() {
                for kind in BreakerKind::ALL {
                    let leftover = entry.slot.credits[kind.index()].swap(0, Ordering::AcqRel);
                    if leftover > 0 {
                        inner.release_global(kind, leftover);
                    }
                }
            }
        }
    }
}

/// Default of `search.max_buckets`.
const DEFAULT_BUCKET_LIMIT: u64 = 65_535;

/// Callback invoked on breaker pressure to evict cache memory before returning a 429 error.
pub type BreakerReclaimer = Arc<dyn Fn(u64) -> u64 + Send + Sync>;

struct ReclaimerEntry {
    kind: BreakerKind,
    reclaim: BreakerReclaimer,
}

impl std::fmt::Debug for ReclaimerEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReclaimerEntry")
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct RegistryInner {
    id: u64,
    batch_size_bytes: u64,
    breakers: [BreakerCounter; BREAKER_COUNT],
    slots: Mutex<Vec<Weak<ThreadCreditSlot>>>,
    reclaimers: Mutex<Vec<ReclaimerEntry>>,
    /// `search.max_buckets` as the aggregations of the running searches see it.
    bucket_limit: AtomicU64,
    /// Node/container memory ceiling used to evaluate real-memory pressure marks.
    memory_limit_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct TripInfo {
    tripped: BreakerKind,
    source: BreakerKind,
    bytes_wanted: u64,
    bytes_limit: u64,
}

impl TripInfo {
    fn into_error(self) -> QuorixError {
        let reason = format!(
            "[{}] Data too large, data for [<{}>] would be [{}/{}], which is larger than the limit of [{}/{}]",
            self.tripped.name(),
            self.source.name(),
            self.bytes_wanted,
            format_byte_size(self.bytes_wanted),
            self.bytes_limit,
            format_byte_size(self.bytes_limit),
        );
        QuorixError::CircuitBreaking {
            reason,
            bytes_wanted: self.bytes_wanted,
            bytes_limit: self.bytes_limit,
            durability: Some(self.tripped.durability().to_owned()),
        }
    }
}

fn format_byte_size(bytes: u64) -> String {
    const KB_F: f64 = 1024.0;
    const MB_F: f64 = 1024.0 * 1024.0;
    const GB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    const TB_F: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

    let value_f = bytes as f64;
    let (scaled, unit) = if value_f >= TB_F {
        (value_f / TB_F, "tb")
    } else if value_f >= GB_F {
        (value_f / GB_F, "gb")
    } else if value_f >= MB_F {
        (value_f / MB_F, "mb")
    } else if value_f >= KB_F {
        (value_f / KB_F, "kb")
    } else {
        return format!("{bytes}b");
    };

    let rounded = format!("{scaled:.1}");
    let trimmed = rounded.strip_suffix(".0").unwrap_or(&rounded);
    format!("{trimmed}{unit}")
}

impl RegistryInner {
    fn effective_batch_size(&self, kind: BreakerKind) -> u64 {
        let parent_limit = self.breakers[BreakerKind::Parent.index()].limit_bytes;
        let cap = if kind.is_parent() {
            parent_limit
        } else {
            self.breakers[kind.index()].limit_bytes.min(parent_limit)
        };
        self.batch_size_bytes.min(cap / 16)
    }

    fn try_add_counter(
        counter: &BreakerCounter,
        bytes: u64,
        tripped: BreakerKind,
        source: BreakerKind,
    ) -> Result<(), TripInfo> {
        let mut cur = counter.estimated_bytes.load(Ordering::Acquire);
        loop {
            let wanted = match cur.checked_add(bytes) {
                Some(next) if next <= counter.limit_bytes => next,
                Some(next) => {
                    return Err(TripInfo {
                        tripped,
                        source,
                        bytes_wanted: next,
                        bytes_limit: counter.limit_bytes,
                    });
                }
                None => {
                    return Err(TripInfo {
                        tripped,
                        source,
                        bytes_wanted: u64::MAX,
                        bytes_limit: counter.limit_bytes,
                    });
                }
            };

            match counter.estimated_bytes.compare_exchange_weak(
                cur,
                wanted,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => cur = observed,
            }
        }
    }

    fn try_reserve_global(&self, kind: BreakerKind, bytes: u64) -> Result<(), TripInfo> {
        if bytes == 0 {
            return Ok(());
        }

        let parent = &self.breakers[BreakerKind::Parent.index()];
        if kind.is_parent() {
            return Self::try_add_counter(parent, bytes, BreakerKind::Parent, BreakerKind::Parent);
        }

        let child = &self.breakers[kind.index()];
        Self::try_add_counter(child, bytes, kind, kind)?;

        if let Err(parent_trip) = Self::try_add_counter(parent, bytes, BreakerKind::Parent, kind) {
            // Roll back the child reservation immediately so parent trips never leak child bytes.
            child.estimated_bytes.fetch_sub(bytes, Ordering::AcqRel);
            return Err(parent_trip);
        }

        Ok(())
    }

    fn release_global(&self, kind: BreakerKind, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if !kind.is_parent() {
            self.breakers[kind.index()]
                .estimated_bytes
                .fetch_sub(bytes, Ordering::AcqRel);
        }
        self.breakers[BreakerKind::Parent.index()]
            .estimated_bytes
            .fetch_sub(bytes, Ordering::AcqRel);
    }

    fn take_local_credit(&self, kind: BreakerKind, bytes: u64) -> bool {
        let idx = kind.index();
        TLS_CACHE
            .try_with(|cache| {
                let cache = cache.borrow();
                let Some(slot) = cache.find(self.id) else {
                    return false;
                };
                let credit = &slot.credits[idx];
                let mut cur = credit.load(Ordering::Acquire);
                loop {
                    if cur < bytes {
                        return false;
                    }
                    match credit.compare_exchange_weak(
                        cur,
                        cur - bytes,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return true,
                        Err(observed) => cur = observed,
                    }
                }
            })
            .unwrap_or(false)
    }

    fn take_all_caller_credit(&self, kind: BreakerKind) -> u64 {
        let idx = kind.index();
        TLS_CACHE
            .try_with(|cache| {
                let cache = cache.borrow();
                cache
                    .find(self.id)
                    .map(|slot| slot.credits[idx].swap(0, Ordering::AcqRel))
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    }

    fn try_deposit_local(&self, kind: BreakerKind, bytes: u64, max_local_credit: u64) -> bool {
        let idx = kind.index();
        enum DepositOutcome {
            NoSlot,
            Deposited,
            Flush(u64),
        }

        let outcome = TLS_CACHE
            .try_with(|cache| {
                let cache = cache.borrow();
                let Some(slot) = cache.find(self.id) else {
                    return DepositOutcome::NoSlot;
                };
                let credit = &slot.credits[idx];
                let mut cur = credit.load(Ordering::Acquire);
                loop {
                    match cur.checked_add(bytes) {
                        Some(next) if next <= max_local_credit => {
                            match credit.compare_exchange_weak(
                                cur,
                                next,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            ) {
                                Ok(_) => return DepositOutcome::Deposited,
                                Err(observed) => cur = observed,
                            }
                        }
                        _ => {
                            let flushed = credit.swap(0, Ordering::AcqRel);
                            return DepositOutcome::Flush(flushed);
                        }
                    }
                }
            })
            .unwrap_or(DepositOutcome::NoSlot);

        match outcome {
            DepositOutcome::Deposited => true,
            DepositOutcome::Flush(flushed) => {
                // `flushed <= max_local_credit` and `bytes < effective_batch <= cap / 16`, so sum cannot overflow.
                self.release_global(kind, flushed.saturating_add(bytes));
                true
            }
            DepositOutcome::NoSlot => false,
        }
    }

    fn get_or_register_slot(self: &Arc<Self>) -> Option<Arc<ThreadCreditSlot>> {
        TLS_CACHE
            .try_with(|cache| {
                let mut cache = cache.borrow_mut();
                if let Some(existing) = cache.find(self.id) {
                    return Arc::clone(existing);
                }

                // Prune entries belonging to dropped registries.
                cache.entries.retain(|entry| entry.inner.strong_count() > 0);

                let slot = Arc::new(ThreadCreditSlot::new());
                let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
                slots.retain(|weak| weak.strong_count() > 0);
                slots.push(Arc::downgrade(&slot));
                drop(slots);

                cache.entries.push(TlsRegistryEntry {
                    registry_id: self.id,
                    inner: Arc::downgrade(self),
                    slot: Arc::clone(&slot),
                });
                slot
            })
            .ok()
    }

    fn reclaim_credits_for_kind(&self, tripped: BreakerKind) {
        let active_slots: Vec<Arc<ThreadCreditSlot>> = {
            let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            let mut live = Vec::with_capacity(slots.len());
            slots.retain(|weak| {
                if let Some(slot) = weak.upgrade() {
                    live.push(slot);
                    true
                } else {
                    false
                }
            });
            live
        };

        if tripped.is_parent() {
            for slot in &active_slots {
                for kind in BreakerKind::ALL {
                    let leftover = slot.credits[kind.index()].swap(0, Ordering::AcqRel);
                    if leftover > 0 {
                        self.release_global(kind, leftover);
                    }
                }
            }
        } else {
            let idx = tripped.index();
            for slot in &active_slots {
                let leftover = slot.credits[idx].swap(0, Ordering::AcqRel);
                if leftover > 0 {
                    self.release_global(tripped, leftover);
                }
            }
        }
    }

    fn run_reclaimers(&self, tripped: BreakerKind, bytes_needed: u64) {
        let callbacks: Vec<BreakerReclaimer> = {
            let guard = self
                .reclaimers
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard
                .iter()
                .filter(|entry| tripped.is_parent() || entry.kind == tripped)
                .map(|entry| Arc::clone(&entry.reclaim))
                .collect()
        };
        let mut remaining = bytes_needed;
        for cb in callbacks {
            if remaining == 0 {
                break;
            }
            remaining = remaining.saturating_sub(cb(remaining));
        }
    }

    fn try_reserve_no_reclaim(&self, kind: BreakerKind, bytes: u64) -> QuorixResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        match self.try_reserve_global(kind, bytes) {
            Ok(()) => Ok(()),
            Err(trip) => {
                self.reclaim_credits_for_kind(trip.tripped);
                self.try_reserve_global(kind, bytes)
                    .map_err(TripInfo::into_error)
            }
        }
    }

    fn reserve_bytes(self: &Arc<Self>, kind: BreakerKind, bytes: u64) -> QuorixResult<()> {
        if bytes == 0 {
            return Ok(());
        }

        let effective_batch = self.effective_batch_size(kind);

        // Hot path: consume from the calling thread's pre-reserved credit bank (zero global atomics).
        if effective_batch > 0 && bytes < effective_batch && self.take_local_credit(kind, bytes) {
            return Ok(());
        }

        // Slow path: return any stale local credit first so it never inflates `bytes_wanted`.
        if effective_batch > 0 {
            let leftover = self.take_all_caller_credit(kind);
            if leftover > 0 {
                self.release_global(kind, leftover);
            }
        }

        // Speculatively refill the calling thread's credit bank for small requests.
        if effective_batch > 0
            && bytes < effective_batch
            && let Some(slot) = self.get_or_register_slot()
            && self.try_reserve_global(kind, effective_batch).is_ok()
        {
            slot.credits[kind.index()].fetch_add(effective_batch - bytes, Ordering::Release);
            return Ok(());
        }

        // Exact global attempt, reclaim unused thread credits, then ask caches to evict once
        // before returning a 429 error.
        let trip = match self.try_reserve_global(kind, bytes) {
            Ok(()) => return Ok(()),
            Err(trip) => trip,
        };

        self.reclaim_credits_for_kind(trip.tripped);

        let trip = match self.try_reserve_global(kind, bytes) {
            Ok(()) => return Ok(()),
            Err(trip) => trip,
        };

        let shortfall = trip
            .bytes_wanted
            .saturating_sub(trip.bytes_limit)
            .max(bytes);
        self.run_reclaimers(trip.tripped, shortfall);
        self.reclaim_credits_for_kind(trip.tripped);

        match self.try_reserve_global(kind, bytes) {
            Ok(()) => Ok(()),
            Err(final_trip) => {
                self.breakers[final_trip.tripped.index()]
                    .tripped_count
                    .fetch_add(1, Ordering::Relaxed);
                Err(final_trip.into_error())
            }
        }
    }

    fn release_bytes(&self, kind: BreakerKind, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let effective_batch = self.effective_batch_size(kind);
        if effective_batch > 0
            && bytes < effective_batch
            && self.try_deposit_local(kind, bytes, effective_batch.saturating_mul(2))
        {
            return;
        }
        self.release_global(kind, bytes);
    }

    fn flush_thread_local(&self) {
        let mut leftovers = [0u64; BREAKER_COUNT];
        let _ = TLS_CACHE.try_with(|cache| {
            let cache = cache.borrow();
            if let Some(slot) = cache.find(self.id) {
                for kind in BreakerKind::ALL {
                    let idx = kind.index();
                    leftovers[idx] = slot.credits[idx].swap(0, Ordering::AcqRel);
                }
            }
        });
        for kind in BreakerKind::ALL {
            let bytes = leftovers[kind.index()];
            if bytes > 0 {
                self.release_global(kind, bytes);
            }
        }
    }
}

/// Hierarchical, lock-free circuit breaker registry enforcing parent and child memory ceilings.
///
/// Cloning is cheap (`Arc`-backed) and shares the same breaker counters. Every reservation is
/// returned as an RAII [`MemoryReservation`] that automatically releases bytes on drop, including
/// during stack unwinds.
///
/// # Examples
/// ```
/// use quorix_common::{BreakerKind, CircuitBreakerRegistry, MemoryBudget, MemoryProfile};
///
/// let budget = MemoryBudget::from_total_bytes(32 * 1024 * 1024 * 1024, MemoryProfile::Balanced);
/// let registry = CircuitBreakerRegistry::from_budget(&budget);
/// {
///     let _guard = registry.reserve(BreakerKind::Request, 4096).expect("within limit");
///     assert!(registry.estimated_bytes(BreakerKind::Request) >= 4096);
/// }
/// registry.flush_thread_local();
/// assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
/// assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);
/// ```
#[derive(Debug, Clone)]
pub struct CircuitBreakerRegistry {
    inner: Arc<RegistryInner>,
}

impl CircuitBreakerRegistry {
    /// Creates a registry configured with default limits derived from `budget`.
    #[must_use]
    pub fn from_budget(budget: &MemoryBudget) -> Self {
        Self::with_batch_size_and_memory_limit(
            BreakerLimits::from_budget(budget),
            DEFAULT_TL_BATCH_BYTES,
            budget.total_bytes,
        )
    }

    /// Creates a registry with explicit [`BreakerLimits`] and [`DEFAULT_TL_BATCH_BYTES`].
    #[must_use]
    pub fn from_limits(limits: BreakerLimits) -> Self {
        Self::with_batch_size(limits, DEFAULT_TL_BATCH_BYTES)
    }

    /// Creates a registry with explicit [`BreakerLimits`] and thread-local credit batch size.
    ///
    /// Passing `batch_size_bytes = 0` disables thread-local batching so every reservation hits the
    /// global atomic counters directly.
    #[must_use]
    pub fn with_batch_size(limits: BreakerLimits, batch_size_bytes: u64) -> Self {
        Self::with_batch_size_and_memory_limit(
            limits,
            batch_size_bytes,
            detect_memory_limit_bytes(),
        )
    }

    fn with_batch_size_and_memory_limit(
        limits: BreakerLimits,
        batch_size_bytes: u64,
        memory_limit_bytes: u64,
    ) -> Self {
        let id = NEXT_REGISTRY_ID.fetch_add(1, Ordering::Relaxed);
        let breakers = [
            BreakerCounter::new(limits.parent),
            BreakerCounter::new(limits.request),
            BreakerCounter::new(limits.in_flight_requests),
            BreakerCounter::new(limits.fielddata),
            BreakerCounter::new(limits.knn),
            BreakerCounter::new(limits.script),
        ];
        Self {
            inner: Arc::new(RegistryInner {
                id,
                batch_size_bytes,
                breakers,
                slots: Mutex::new(Vec::new()),
                reclaimers: Mutex::new(Vec::new()),
                bucket_limit: AtomicU64::new(DEFAULT_BUCKET_LIMIT),
                memory_limit_bytes,
            }),
        }
    }

    /// Classifies `used_bytes` against `limit_bytes` using the soft/hard real-memory marks.
    #[must_use]
    pub const fn memory_pressure_from_sample(
        used_bytes: u64,
        limit_bytes: u64,
    ) -> MemoryPressureLevel {
        if limit_bytes == 0 {
            return MemoryPressureLevel::Normal;
        }
        let hard = ((limit_bytes as u128) * (REAL_MEMORY_HARD_RATIO_PCT as u128) / 100) as u64;
        if used_bytes >= hard {
            return MemoryPressureLevel::Hard;
        }
        let soft = ((limit_bytes as u128) * (REAL_MEMORY_SOFT_RATIO_PCT as u128) / 100) as u64;
        if used_bytes >= soft {
            MemoryPressureLevel::Soft
        } else {
            MemoryPressureLevel::Normal
        }
    }

    /// Returns `(pressure_level, used_bytes, limit_bytes)` using the cached real-memory sample.
    #[must_use]
    pub fn memory_pressure_level(&self) -> (MemoryPressureLevel, u64, u64) {
        let limit = self.inner.memory_limit_bytes;
        let used = sample_real_memory_bytes(false).unwrap_or(0);
        let level = Self::memory_pressure_from_sample(used, limit);
        crate::memory_trim::set_pressure_active(level != MemoryPressureLevel::Normal);
        (level, used, limit)
    }

    /// Forces a fresh real-memory sample and returns `(pressure_level, used_bytes, limit_bytes)`.
    #[must_use]
    pub fn refresh_memory_pressure_level(&self) -> (MemoryPressureLevel, u64, u64) {
        let limit = self.inner.memory_limit_bytes;
        let used = sample_real_memory_bytes(true).unwrap_or(0);
        let level = Self::memory_pressure_from_sample(used, limit);
        crate::memory_trim::set_pressure_active(level != MemoryPressureLevel::Normal);
        (level, used, limit)
    }

    /// Returns `true` when both handles reference the same underlying breaker registry.
    #[must_use]
    pub fn same_registry(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Reserves `bytes` against `kind` (and [`BreakerKind::Parent`] for child breakers).
    ///
    /// On failure, rolls back any partial child reservation and returns HTTP `429`
    /// [`QuorixError::CircuitBreaking`] with `bytes_wanted`, `bytes_limit`, and `durability`.
    pub fn reserve(&self, kind: BreakerKind, bytes: u64) -> QuorixResult<MemoryReservation> {
        self.inner.reserve_bytes(kind, bytes)?;
        Ok(MemoryReservation {
            registry: Arc::clone(&self.inner),
            kind,
            bytes,
        })
    }

    /// Reserves `bytes` without running cache reclaim callbacks (used by caches themselves so
    /// inserting an entry cannot recurse or deadlock under the cache lock).
    pub fn try_reserve_no_reclaim(
        &self,
        kind: BreakerKind,
        bytes: u64,
    ) -> QuorixResult<MemoryReservation> {
        self.inner.try_reserve_no_reclaim(kind, bytes)?;
        Ok(MemoryReservation {
            registry: Arc::clone(&self.inner),
            kind,
            bytes,
        })
    }

    /// Registers a cache eviction callback invoked when `kind` (or [`BreakerKind::Parent`]) is
    /// about to trip. Callbacks must never call [`Self::reserve`] on the same registry.
    pub fn register_reclaimer(&self, kind: BreakerKind, reclaim: BreakerReclaimer) {
        self.inner
            .reclaimers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(ReclaimerEntry { kind, reclaim });
    }

    /// Sets the number of buckets one aggregation may create (`search.max_buckets`).
    pub fn set_bucket_limit(&self, limit: u64) {
        self.inner.bucket_limit.store(limit, Ordering::Relaxed);
    }

    /// Number of buckets one aggregation may create (`search.max_buckets`).
    #[must_use]
    pub fn bucket_limit(&self) -> u64 {
        self.inner.bucket_limit.load(Ordering::Relaxed)
    }

    /// Flushes all unused credits cached in the calling thread's local bank back to global counters.
    pub fn flush_thread_local(&self) {
        self.inner.flush_thread_local();
    }

    /// Flushes all unused credits cached across all live threads back to global counters.
    pub fn flush_all_cached_credits(&self) {
        self.inner.reclaim_credits_for_kind(BreakerKind::Parent);
    }

    /// Returns the currently reserved bytes recorded globally for `kind`.
    #[must_use]
    pub fn estimated_bytes(&self, kind: BreakerKind) -> u64 {
        self.inner.breakers[kind.index()]
            .estimated_bytes
            .load(Ordering::Acquire)
    }

    /// Returns the configured byte limit for `kind`.
    #[must_use]
    pub fn limit_bytes(&self, kind: BreakerKind) -> u64 {
        self.inner.breakers[kind.index()].limit_bytes
    }

    /// Returns the cumulative number of rejected trips recorded on `kind`.
    #[must_use]
    pub fn tripped_count(&self, kind: BreakerKind) -> u64 {
        self.inner.breakers[kind.index()]
            .tripped_count
            .load(Ordering::Relaxed)
    }

    /// Returns a copy of the registry's configured [`BreakerLimits`].
    #[must_use]
    pub fn limits(&self) -> BreakerLimits {
        BreakerLimits {
            parent: self.limit_bytes(BreakerKind::Parent),
            request: self.limit_bytes(BreakerKind::Request),
            in_flight_requests: self.limit_bytes(BreakerKind::InFlightRequests),
            fielddata: self.limit_bytes(BreakerKind::Fielddata),
            knn: self.limit_bytes(BreakerKind::Knn),
            script: self.limit_bytes(BreakerKind::Script),
        }
    }

    /// Returns a point-in-time [`BreakerStats`] snapshot for `kind`.
    #[must_use]
    pub fn stats(&self, kind: BreakerKind) -> BreakerStats {
        BreakerStats {
            kind,
            limit_bytes: self.limit_bytes(kind),
            estimated_bytes: self.estimated_bytes(kind),
            tripped_count: self.tripped_count(kind),
            overhead: 1.0,
        }
    }

    /// Returns point-in-time [`BreakerStats`] snapshots for all six breakers.
    #[must_use]
    pub fn all_stats(&self) -> [BreakerStats; BREAKER_COUNT] {
        BreakerKind::ALL.map(|kind| self.stats(kind))
    }
}

/// RAII memory reservation guard owned by an operation and released automatically on drop.
///
/// # Examples
/// ```
/// use quorix_common::{BreakerKind, BreakerLimits, CircuitBreakerRegistry};
///
/// let limits = BreakerLimits {
///     parent: 1024,
///     request: 512,
///     in_flight_requests: 512,
///     fielddata: 512,
///     knn: 512,
///     script: 512,
/// };
/// let registry = CircuitBreakerRegistry::with_batch_size(limits, 0);
/// let mut guard = registry.reserve(BreakerKind::Request, 128).expect("reserve");
/// guard.grow(64).expect("grow");
/// let child = guard.split(96).expect("split");
/// assert_eq!(guard.bytes(), 96);
/// assert_eq!(child.bytes(), 96);
/// drop(child);
/// guard.shrink(32);
/// assert_eq!(guard.bytes(), 64);
/// drop(guard);
/// assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);
/// ```
#[derive(Debug)]
pub struct MemoryReservation {
    registry: Arc<RegistryInner>,
    kind: BreakerKind,
    bytes: u64,
}

impl MemoryReservation {
    /// Returns the number of bytes currently held by this reservation.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Returns the [`BreakerKind`] billed by this reservation.
    #[must_use]
    pub const fn kind(&self) -> BreakerKind {
        self.kind
    }

    /// Attempts to reserve an additional `extra_bytes` against the same breaker.
    ///
    /// Leaves `self.bytes()` unchanged if the reservation trips either the child or parent limit.
    pub fn grow(&mut self, extra_bytes: u64) -> QuorixResult<()> {
        if extra_bytes == 0 {
            return Ok(());
        }
        self.registry.reserve_bytes(self.kind, extra_bytes)?;
        if let Some(updated) = self.bytes.checked_add(extra_bytes) {
            self.bytes = updated;
            Ok(())
        } else {
            self.registry.release_bytes(self.kind, extra_bytes);
            Err(QuorixError::CircuitBreaking {
                reason: format!(
                    "[{}] Data too large, reservation byte counter overflowed u64",
                    self.kind.name()
                ),
                bytes_wanted: u64::MAX,
                bytes_limit: self.registry.breakers[self.kind.index()].limit_bytes,
                durability: Some(self.kind.durability().to_owned()),
            })
        }
    }

    /// Attempts to reserve an additional `extra_bytes` against the same breaker without running
    /// cache reclaim callbacks (safe to call while holding cache or reader configuration locks).
    pub fn try_grow_no_reclaim(&mut self, extra_bytes: u64) -> QuorixResult<()> {
        if extra_bytes == 0 {
            return Ok(());
        }
        self.registry
            .try_reserve_no_reclaim(self.kind, extra_bytes)?;
        if let Some(updated) = self.bytes.checked_add(extra_bytes) {
            self.bytes = updated;
            Ok(())
        } else {
            self.registry.release_bytes(self.kind, extra_bytes);
            Err(QuorixError::CircuitBreaking {
                reason: format!(
                    "[{}] Data too large, reservation byte counter overflowed u64",
                    self.kind.name()
                ),
                bytes_wanted: u64::MAX,
                bytes_limit: self.registry.breakers[self.kind.index()].limit_bytes,
                durability: Some(self.kind.durability().to_owned()),
            })
        }
    }

    /// Releases `bytes.min(self.bytes())` immediately back to the registry.
    pub fn shrink(&mut self, bytes: u64) {
        let release = bytes.min(self.bytes);
        if release == 0 {
            return;
        }
        self.bytes -= release;
        self.registry.release_bytes(self.kind, release);
    }

    /// Splits `bytes` off into a new [`MemoryReservation`] with zero atomic counter traffic.
    ///
    /// Returns [`QuorixError::IllegalArgument`] if `bytes > self.bytes()`.
    pub fn split(&mut self, bytes: u64) -> QuorixResult<Self> {
        if bytes > self.bytes {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot split {bytes} bytes from reservation holding {} bytes",
                    self.bytes
                ),
            });
        }
        self.bytes -= bytes;
        Ok(Self {
            registry: Arc::clone(&self.registry),
            kind: self.kind,
            bytes,
        })
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.registry.release_bytes(self.kind, self.bytes);
            self.bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Barrier;
    use std::thread;

    const GB_DEC: u64 = 1_000_000_000;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    fn tight_limits(parent: u64, child: u64) -> BreakerLimits {
        BreakerLimits {
            parent,
            request: child,
            in_flight_requests: child,
            fielddata: child,
            knn: child,
            script: child,
        }
    }

    #[test]
    fn memory_types_are_send_sync_static() {
        assert_send_sync_static::<CircuitBreakerRegistry>();
        assert_send_sync_static::<MemoryReservation>();
        assert_send_sync_static::<MemoryBudget>();
        assert_send_sync_static::<BreakerLimits>();
        assert_send_sync_static::<BreakerStats>();
    }

    #[test]
    fn cgroup_v2_memory_max_parser() {
        assert_eq!(parse_cgroup_v2_memory_max("max\n"), None);
        assert_eq!(parse_cgroup_v2_memory_max("  MAX  "), None);
        assert_eq!(parse_cgroup_v2_memory_max(""), None);
        assert_eq!(parse_cgroup_v2_memory_max("   \n"), None);
        assert_eq!(parse_cgroup_v2_memory_max("34359738368\n"), Some(32 * GIB));
        assert_eq!(parse_cgroup_v2_memory_max("0"), Some(0));
        assert_eq!(parse_cgroup_v2_memory_max("not-a-number"), None);
        assert_eq!(parse_cgroup_v2_memory_max("99999999999999999999999"), None);
    }

    #[test]
    fn proc_meminfo_total_bytes_parser() {
        let sample = "\
MemTotal:       32768000 kB
MemFree:        12345678 kB
MemAvailable:   23456789 kB
";
        assert_eq!(
            parse_proc_meminfo_total_bytes(sample),
            Some(32_768_000 * KIB)
        );
        assert_eq!(
            parse_proc_meminfo_total_bytes("MemTotal: 64 GiB\n"),
            Some(64 * GIB)
        );
        assert_eq!(
            parse_proc_meminfo_total_bytes("MemTotal: 4096 MB\n"),
            Some(4096 * MIB)
        );
        assert_eq!(
            parse_proc_meminfo_total_bytes("MemTotal: 1024 B\n"),
            Some(1024)
        );
        assert_eq!(
            parse_proc_meminfo_total_bytes("MemTotal: 2048\n"),
            Some(2048)
        );
        assert_eq!(parse_proc_meminfo_total_bytes("MemFree: 1024 kB\n"), None);
        assert_eq!(parse_proc_meminfo_total_bytes("MemTotal: abc kB\n"), None);
        assert_eq!(parse_proc_meminfo_total_bytes("MemTotal: 100 XB\n"), None);
        assert_eq!(
            parse_proc_meminfo_total_bytes("MemTotal: 18446744073709551615 kB\n"),
            None
        );
    }

    #[test]
    fn memory_limit_override_and_resolution() {
        assert_eq!(parse_memory_limit_override("1024"), Some(1024));
        assert_eq!(parse_memory_limit_override("1024b"), Some(1024));
        assert_eq!(parse_memory_limit_override("64K"), Some(64 * KIB));
        assert_eq!(parse_memory_limit_override("64 kb"), Some(64 * KIB));
        assert_eq!(parse_memory_limit_override("512MiB"), Some(512 * MIB));
        assert_eq!(parse_memory_limit_override("32G"), Some(32 * GIB));
        assert_eq!(parse_memory_limit_override("2TB"), Some(2 * TIB));
        assert_eq!(parse_memory_limit_override("0"), None);
        assert_eq!(parse_memory_limit_override("0G"), None);
        assert_eq!(parse_memory_limit_override("-1G"), None);
        assert_eq!(parse_memory_limit_override("12PB"), None);
        assert_eq!(parse_memory_limit_override("   "), None);
        assert_eq!(parse_memory_limit_override("18446744073709551615G"), None);

        // Env override takes precedence over cgroup and host RAM.
        assert_eq!(
            resolve_memory_limit_bytes(Some("8G"), Some(2 * GIB), Some(64 * GIB)),
            8 * GIB
        );
        // Invalid env override falls through to cgroup/host resolution.
        assert_eq!(
            resolve_memory_limit_bytes(Some("bad"), Some(16 * GIB), Some(32 * GIB)),
            16 * GIB
        );
        // cgroup max vs 90% host RAM takes minimum.
        assert_eq!(
            resolve_memory_limit_bytes(None, Some(20 * GIB), Some(100 * GIB)),
            20 * GIB
        );
        assert_eq!(
            resolve_memory_limit_bytes(None, Some(120 * GIB), Some(100 * GIB)),
            90 * GIB
        );
        // Zero cgroup is ignored in favor of 90% host RAM.
        assert_eq!(
            resolve_memory_limit_bytes(None, Some(0), Some(100 * GIB)),
            90 * GIB
        );
        // Missing cgroup uses 90% host RAM.
        assert_eq!(
            resolve_memory_limit_bytes(None, None, Some(10 * GIB)),
            9 * GIB
        );
        // Host unavailable uses cgroup limit directly.
        assert_eq!(
            resolve_memory_limit_bytes(None, Some(6 * GIB), None),
            6 * GIB
        );
        // Everything unavailable uses documented 4 GiB fallback.
        assert_eq!(
            resolve_memory_limit_bytes(None, None, None),
            DEFAULT_FALLBACK_MEMORY_LIMIT_BYTES
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn detect_memory_limit_bytes_returns_positive_value() {
        let detected = detect_memory_limit_bytes();
        assert!(detected > 0, "detected memory limit must be non-zero");
    }

    #[test]
    fn memory_profile_parsing_display_and_serde() {
        assert_eq!(MemoryProfile::default(), MemoryProfile::Balanced);
        for (raw, expected) in [
            ("balanced", MemoryProfile::Balanced),
            ("BALANCED", MemoryProfile::Balanced),
            ("vector_heavy", MemoryProfile::VectorHeavy),
            ("logs_ingest", MemoryProfile::LogsIngest),
        ] {
            let parsed: MemoryProfile = raw.parse().expect("valid profile");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), expected.as_str());
            let json = serde_json::to_string(&parsed).expect("serialize profile");
            assert_eq!(json, format!("\"{}\"", expected.as_str()));
            let back: MemoryProfile = serde_json::from_str(&json).expect("deserialize profile");
            assert_eq!(back, expected);
        }

        let err = "unknown_mode"
            .parse::<MemoryProfile>()
            .expect_err("invalid");
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "illegal_argument_exception");
    }

    #[test]
    fn deterministic_budget_splits_32gb_and_128gb_all_profiles() {
        // Reference values for 32 GB & 128 GB.
        for total in [32 * GB_DEC, 128 * GB_DEC] {
            let balanced = MemoryBudget::from_total_bytes(total, MemoryProfile::Balanced);
            assert_eq!(balanced.allocated_sum_bytes(), total);
            assert_eq!(balanced.os_page_cache_bytes, total * 40 / 100);
            assert_eq!(balanced.knn_bytes, total * 25 / 100);
            assert_eq!(balanced.foyer_cache_bytes, total * 10 / 100);
            assert_eq!(balanced.indexing_buffer_bytes, total * 10 / 100);
            assert_eq!(balanced.query_in_flight_bytes, total * 10 / 100);
            assert_eq!(balanced.runtime_constants_bytes, total * 5 / 100);

            let vector = MemoryBudget::from_total_bytes(total, MemoryProfile::VectorHeavy);
            assert_eq!(vector.allocated_sum_bytes(), total);
            assert_eq!(vector.os_page_cache_bytes, total * 25 / 100);
            assert_eq!(vector.knn_bytes, total * 45 / 100);
            assert_eq!(vector.foyer_cache_bytes, total * 8 / 100);
            assert_eq!(vector.indexing_buffer_bytes, total * 7 / 100);
            assert_eq!(vector.query_in_flight_bytes, total * 10 / 100);
            assert_eq!(vector.runtime_constants_bytes, total * 5 / 100);

            let logs = MemoryBudget::from_total_bytes(total, MemoryProfile::LogsIngest);
            assert_eq!(logs.allocated_sum_bytes(), total);
            assert_eq!(logs.os_page_cache_bytes, total * 45 / 100);
            assert_eq!(logs.knn_bytes, total * 5 / 100);
            assert_eq!(logs.foyer_cache_bytes, total * 15 / 100);
            assert_eq!(logs.indexing_buffer_bytes, total * 20 / 100);
            assert_eq!(logs.query_in_flight_bytes, total * 10 / 100);
            assert_eq!(logs.runtime_constants_bytes, total * 5 / 100);
        }

        // Verify exact sum == total_bytes for 32 GiB, 128 GiB, and rounding edge values.
        for total in [0, 1, 99, 32 * GIB, 128 * GIB, u64::MAX] {
            for profile in [
                MemoryProfile::Balanced,
                MemoryProfile::VectorHeavy,
                MemoryProfile::LogsIngest,
            ] {
                let budget = MemoryBudget::from_total_bytes(total, profile);
                assert_eq!(
                    budget.allocated_sum_bytes(),
                    total,
                    "sum mismatch for total={total}, profile={profile}"
                );
                assert_eq!(budget.non_mmap_bytes() + budget.os_page_cache_bytes, total);
            }
        }
    }

    #[test]
    fn default_breaker_limits_and_overrides() {
        let total = 32 * GIB;
        for profile in [
            MemoryProfile::Balanced,
            MemoryProfile::VectorHeavy,
            MemoryProfile::LogsIngest,
        ] {
            let budget = MemoryBudget::from_total_bytes(total, profile);
            let limits = budget.default_breaker_limits();
            assert_eq!(limits.parent, pct_floor(budget.non_mmap_bytes(), 95));
            assert_eq!(limits.request, pct_floor(budget.query_in_flight_bytes, 60));
            assert_eq!(limits.in_flight_requests, budget.query_in_flight_bytes);
            assert_eq!(limits.fielddata, pct_floor(budget.non_mmap_bytes(), 40));
            assert_eq!(limits.knn, budget.knn_bytes);
            assert_eq!(limits.script, DEFAULT_SCRIPT_BREAKER_LIMIT_BYTES);
        }

        let base = BreakerLimits::from_budget(&MemoryBudget::from_total_bytes(
            32 * GIB,
            MemoryProfile::Balanced,
        ));
        let overridden = base
            .with_parent(100)
            .with_request(20)
            .with_in_flight_requests(30)
            .with_fielddata(40)
            .with_knn(50)
            .with_script(60);
        assert_eq!(overridden.limit_for(BreakerKind::Parent), 100);
        assert_eq!(overridden.limit_for(BreakerKind::Request), 20);
        assert_eq!(overridden.limit_for(BreakerKind::InFlightRequests), 30);
        assert_eq!(overridden.limit_for(BreakerKind::Fielddata), 40);
        assert_eq!(overridden.limit_for(BreakerKind::Knn), 50);
        assert_eq!(overridden.limit_for(BreakerKind::Script), 60);
    }

    #[test]
    fn child_and_parent_trips_emit_429_envelope_and_roll_back() {
        let registry = CircuitBreakerRegistry::with_batch_size(tight_limits(1000, 600), 0);

        let held_req = registry
            .reserve(BreakerKind::Request, 500)
            .expect("req 500");
        // Exceeding child Request limit (500 + 200 = 700 > 600).
        let child_err = registry
            .reserve(BreakerKind::Request, 200)
            .expect_err("child trip");
        assert_eq!(child_err.status_code(), 429);
        assert_eq!(child_err.error_type(), "circuit_breaking_exception");
        let child_json: serde_json::Value =
            serde_json::from_str(&child_err.to_envelope().to_json_string().expect("json"))
                .expect("parse json");
        assert_eq!(child_json["status"], 429);
        assert_eq!(child_json["error"]["type"], "circuit_breaking_exception");
        assert_eq!(child_json["error"]["bytes_wanted"], 700);
        assert_eq!(child_json["error"]["bytes_limit"], 600);
        assert_eq!(child_json["error"]["durability"], "TRANSIENT");
        assert_eq!(child_json["error"]["root_cause"][0]["bytes_wanted"], 700);
        assert_eq!(child_json["error"]["root_cause"][0]["bytes_limit"], 600);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 500);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 500);
        assert_eq!(registry.tripped_count(BreakerKind::Request), 1);

        // Fielddata fits its own child limit (600 <= 600), but trips Parent (500 + 600 = 1100 > 1000).
        let parent_err = registry
            .reserve(BreakerKind::Fielddata, 600)
            .expect_err("parent trip");
        assert_eq!(parent_err.status_code(), 429);
        let parent_json: serde_json::Value =
            serde_json::from_str(&parent_err.to_envelope().to_json_string().expect("json"))
                .expect("parse json");
        assert_eq!(parent_json["error"]["bytes_wanted"], 1100);
        assert_eq!(parent_json["error"]["bytes_limit"], 1000);
        assert_eq!(parent_json["error"]["durability"], "TRANSIENT");
        // Child Fielddata must have been rolled back to 0!
        assert_eq!(registry.estimated_bytes(BreakerKind::Fielddata), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 500);
        assert_eq!(registry.tripped_count(BreakerKind::Parent), 1);

        // Fielddata child trip reports PERMANENT durability.
        let held_fd = registry
            .reserve(BreakerKind::Fielddata, 400)
            .expect("fd 400");
        let fd_err = registry
            .reserve(BreakerKind::Fielddata, 300)
            .expect_err("fd trip");
        let fd_json: serde_json::Value =
            serde_json::from_str(&fd_err.to_envelope().to_json_string().expect("json"))
                .expect("parse json");
        assert_eq!(fd_json["error"]["durability"], "PERMANENT");
        assert_eq!(fd_json["error"]["bytes_wanted"], 700);
        assert_eq!(fd_json["error"]["bytes_limit"], 600);

        // Overflowing u64 saturates bytes_wanted safely instead of wrapping.
        let overflow_err = registry
            .reserve(BreakerKind::Knn, u64::MAX)
            .expect_err("overflow trip");
        assert_eq!(overflow_err.status_code(), 429);
        let overflow_json: serde_json::Value =
            serde_json::from_str(&overflow_err.to_envelope().to_json_string().expect("json"))
                .expect("parse json");
        assert_eq!(overflow_json["error"]["bytes_wanted"], u64::MAX);

        drop(held_fd);
        drop(held_req);
        for kind in BreakerKind::ALL {
            assert_eq!(registry.estimated_bytes(kind), 0);
        }
    }

    #[test]
    fn cross_thread_credit_reclaim_prevents_false_trip() {
        let registry = CircuitBreakerRegistry::with_batch_size(tight_limits(2048, 2048), 1024);

        // Thread 1 reserves 10 bytes, caching 118 bytes of unused batch credit (effective_batch = 2048/16 = 128).
        let barrier_parked = Arc::new(Barrier::new(2));
        let barrier_done = Arc::new(Barrier::new(2));
        let reg1 = registry.clone();
        let bp = Arc::clone(&barrier_parked);
        let bd = Arc::clone(&barrier_done);
        let handle = thread::spawn(move || {
            let guard = reg1
                .reserve(BreakerKind::Request, 10)
                .expect("small reserve");
            bp.wait();
            bd.wait();
            drop(guard);
            reg1.flush_thread_local();
        });

        barrier_parked.wait();
        // Global holds 128 bytes (10 active + 118 cached credit on thread 1).
        // Requesting 2038 bytes must reclaim thread 1's unused 118 bytes and succeed!
        let large = registry
            .reserve(BreakerKind::Request, 2038)
            .expect("reclaim avoids false 429");
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 2048);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 2048);
        drop(large);
        barrier_done.wait();
        handle.join().expect("join thread 1");
        registry.flush_thread_local();
        for kind in BreakerKind::ALL {
            assert_eq!(registry.estimated_bytes(kind), 0);
        }
    }

    #[test]
    fn reservation_grow_shrink_split_stats_and_unwind_drop() {
        let registry = CircuitBreakerRegistry::from_limits(tight_limits(4096, 2048));
        let mut r = registry.reserve(BreakerKind::Knn, 100).expect("initial");
        assert_eq!(r.kind(), BreakerKind::Knn);
        assert_eq!(r.bytes(), 100);

        r.grow(0).expect("zero grow");
        assert_eq!(r.bytes(), 100);
        r.grow(50).expect("grow 50");
        assert_eq!(r.bytes(), 150);

        let err = r.grow(2000).expect_err("grow trip");
        assert_eq!(err.status_code(), 429);
        assert_eq!(r.bytes(), 150, "failed grow must not mutate reservation");

        let split_err = r.split(151).expect_err("split too large");
        assert_eq!(split_err.status_code(), 400);
        assert_eq!(r.bytes(), 150);

        let part = r.split(40).expect("split 40");
        assert_eq!(r.bytes(), 110);
        assert_eq!(part.bytes(), 40);
        drop(part);

        r.shrink(0);
        r.shrink(500); // saturates at remaining 110
        assert_eq!(r.bytes(), 0);
        drop(r);

        // Verify unwind drop frees bytes cleanly.
        let reg_unwind = registry.clone();
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            let _held = reg_unwind
                .reserve(BreakerKind::Script, 300)
                .expect("script reserve");
            panic!("simulated failure");
        }));
        assert!(panic_res.is_err());

        registry.flush_thread_local();
        let stats = registry.all_stats();
        assert_eq!(stats.len(), 6);
        for stat in stats {
            assert_eq!(
                stat.estimated_bytes, 0,
                "leak detected on breaker {}",
                stat.kind
            );
            assert_eq!(stat.overhead, 1.0);
        }
        assert_eq!(registry.stats(BreakerKind::Knn).tripped_count, 1);
    }

    #[test]
    fn miri_multithreaded_cross_thread_drop_and_unwind_no_leak() {
        let registry = CircuitBreakerRegistry::with_batch_size(tight_limits(8192, 4096), 256);
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let reg = registry.clone();
            handles.push(thread::spawn(move || {
                let kind = BreakerKind::CHILDREN[tid % BreakerKind::CHILDREN.len()];
                let mut sent = reg.reserve(kind, 32).expect("reserve");
                sent.grow(16).expect("grow");
                let child = sent.split(24).expect("split");

                let _ = catch_unwind(AssertUnwindSafe(|| {
                    let _tmp = reg.reserve(kind, 48).expect("unwind reserve");
                    if tid % 2 == 0 {
                        panic!("unwind");
                    }
                }));

                sent.shrink(8);
                drop(sent);
                reg.flush_thread_local();
                child
            }));
        }

        let transferred: Vec<MemoryReservation> = handles
            .into_iter()
            .map(|h| h.join().expect("worker join"))
            .collect();
        drop(transferred);
        registry.flush_all_cached_credits();

        for kind in BreakerKind::ALL {
            assert_eq!(registry.estimated_bytes(kind), 0, "leak on breaker {kind}");
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn stress_32_threads_zero_overcommit_and_zero_leak() {
        const THREADS: usize = 32;
        const ITERS: usize = 400;
        const PARENT_LIMIT: u64 = 64 * 1024;
        const CHILD_LIMIT: u64 = 32 * 1024;

        let registry =
            CircuitBreakerRegistry::with_batch_size(tight_limits(PARENT_LIMIT, CHILD_LIMIT), 512);
        let start = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);

        for tid in 0..THREADS {
            let reg = registry.clone();
            let barrier = Arc::clone(&start);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for iter in 0..ITERS {
                    let kind = BreakerKind::CHILDREN[(tid + iter) % BreakerKind::CHILDREN.len()];
                    let req = ((tid * 17 + iter * 31) % 3000) as u64 + 1;
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        let Ok(mut guard) = reg.reserve(kind, req) else {
                            return;
                        };
                        assert!(reg.estimated_bytes(kind) <= CHILD_LIMIT);
                        assert!(reg.estimated_bytes(BreakerKind::Parent) <= PARENT_LIMIT);

                        if iter % 3 == 0 {
                            let _ = guard.grow(128);
                        }
                        if iter % 5 == 0 {
                            let half = guard.bytes() / 2;
                            if let Ok(extra) = guard.split(half) {
                                drop(extra);
                            }
                        }
                        if iter % 7 == 0 {
                            guard.shrink(guard.bytes() / 4);
                        }
                        if iter % 29 == 0 {
                            panic!("synthetic unwind");
                        }
                    }));
                    let _ = res;
                }
                reg.flush_thread_local();
            }));
        }

        for handle in handles {
            handle.join().expect("stress worker join");
        }
        registry.flush_all_cached_credits();

        for kind in BreakerKind::ALL {
            assert_eq!(
                registry.estimated_bytes(kind),
                0,
                "leak detected on {kind} after 32-thread stress"
            );
        }
    }

    #[test]
    fn write_buffer_budget_scales_with_the_memory_ceiling() {
        let gib = 1024 * 1024 * 1024;
        let mib = 1024 * 1024;
        let at = |total: u64| {
            MemoryBudget::from_total_bytes(total, MemoryProfile::Balanced).write_buffer_bytes(None)
        };
        assert_eq!(at(3 * gib), 128 * mib);
        assert_eq!(at(2 * gib), 128 * mib);
        assert_eq!(at(gib), (gib / 10));
        assert!(at(gib) <= at(2 * gib) && at(2 * gib) <= at(3 * gib));
        // Large nodes stay under the upper clamp, tiny ones above the lower clamp.
        assert_eq!(at(64 * gib), MAX_WRITE_BUFFER_BYTES);
        assert_eq!(at(32 * mib), MIN_WRITE_BUFFER_BYTES);
        // The profile's indexing pool is an upper bound.
        let vector = MemoryBudget::from_total_bytes(3 * gib, MemoryProfile::VectorHeavy);
        assert_eq!(
            vector.write_buffer_bytes(None),
            (128 * mib).min(vector.indexing_buffer_bytes)
        );
    }

    #[test]
    fn explicit_index_buffer_size_is_honoured() {
        let gib = 1024 * 1024 * 1024;
        let mib = 1024 * 1024;
        let budget = MemoryBudget::from_total_bytes(3 * gib, MemoryProfile::Balanced);
        let pct = IndexBufferSetting::parse("10%").expect("percent");
        assert_eq!(pct, IndexBufferSetting::Percent { basis_points: 1000 });
        assert_eq!(budget.write_buffer_bytes(Some(pct)), 3 * gib / 10);
        let bytes = IndexBufferSetting::parse("512mb").expect("bytes");
        assert_eq!(bytes, IndexBufferSetting::Bytes(512 * mib));
        assert_eq!(budget.write_buffer_bytes(Some(bytes)), 512 * mib);
        // Bounded by half of the ceiling and at least 1 MiB.
        let huge = IndexBufferSetting::Bytes(100 * gib);
        assert_eq!(budget.write_buffer_bytes(Some(huge)), 3 * gib / 2);
        let tiny = IndexBufferSetting::Bytes(1);
        assert_eq!(budget.write_buffer_bytes(Some(tiny)), mib);
        assert_eq!(
            IndexBufferSetting::parse("12.5%"),
            Some(IndexBufferSetting::Percent { basis_points: 1250 })
        );
        for bad in ["", "0%", "101%", "-5%", "abc", "%", "0"] {
            assert_eq!(IndexBufferSetting::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn real_memory_pressure_thresholds_and_proc_cgroup_parsers() {
        let status =
            "Name:\tquorix\nVmRSS:\t  900000 kB\nRssAnon:\t  600000 kB\nRssFile:\t  300000 kB\n";
        assert_eq!(
            parse_proc_status_rss_anon_bytes(status),
            Some(600_000 * 1024)
        );
        assert_eq!(
            parse_proc_status_rss_anon_bytes("RssAnon: 42\n"),
            Some(42 * 1024)
        );
        assert_eq!(parse_proc_status_rss_anon_bytes("VmRSS: 100 kB\n"), None);
        assert_eq!(parse_proc_status_rss_anon_bytes("RssAnon: 10 mB\n"), None);

        assert_eq!(
            parse_cgroup_v1_memory_limit_bytes("1073741824\n", Some(16 * 1024 * 1024 * 1024)),
            Some(1024 * 1024 * 1024)
        );
        assert_eq!(
            parse_cgroup_v1_memory_limit_bytes("9223372036854771712\n", None),
            None
        );
        assert_eq!(
            parse_cgroup_v1_memory_limit_bytes("16000000000\n", Some(16_000_000_000)),
            None
        );
        assert_eq!(parse_cgroup_v1_memory_limit_bytes("0\n", None), None);

        let limit = 1_000u64;
        assert_eq!(
            CircuitBreakerRegistry::memory_pressure_from_sample(649, limit),
            MemoryPressureLevel::Normal
        );
        assert_eq!(
            CircuitBreakerRegistry::memory_pressure_from_sample(650, limit),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            CircuitBreakerRegistry::memory_pressure_from_sample(799, limit),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            CircuitBreakerRegistry::memory_pressure_from_sample(800, limit),
            MemoryPressureLevel::Hard
        );
    }
}
