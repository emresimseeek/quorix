//! S3-FIFO compiled script cache, sliding-window compilation rate limiter, and
//! Tier-0 -> Tier-1 cache entry lifecycle.
//!
//! * Cache keys are 64-bit XXH3 hashes over the canonical tuple
//!   `(source, context, param_schema)`.
//! * Eviction follows S3-FIFO: a small FIFO (~10% of capacity), a main FIFO
//!   with a 2-bit second-chance frequency counter, and a bounded ghost ring
//!   remembering recently evicted small-queue keys.
//! * Cache hits never touch the compilation rate limiter. Cache misses reserve
//!   one sliding-window token before compiling; when the window is full the
//!   caller receives [`ScriptCacheError::RateLimitExceeded`] mapped to HTTP
//!   `429 circuit_breaking_exception`.
//! * Each entry owns its Tier-0 [`CompiledBytecode`], [`InvocationTracker`], and
//!   optional promoted [`CompiledSlabScript`]. Cache eviction removes the dead
//!   Tier-1 script from the shared [`CodeSlabManager`] automatically.

#![deny(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_common::QuorixError;

use crate::bytecode::CompiledBytecode;
use crate::context::ScriptContext;
use crate::error::CompileError;
use crate::jit::{CompiledSlabScript, SlabTier1Engine};
use crate::promotion::{InvocationTracker, PromotionConfig};
use crate::runtime_error::ScriptError;
use crate::vm::{ExecutionOutput, Tier0Inputs, Tier0Vm};

/// Default `script.cache.max_size` in compiled script entries.
pub const DEFAULT_SCRIPT_CACHE_MAX_SIZE: usize = 100;
/// Default `script.max_compilations_rate` numerator.
pub const DEFAULT_MAX_COMPILATIONS: u32 = 150;
/// Default `script.max_compilations_rate` sliding window (`5m`).
pub const DEFAULT_COMPILATION_WINDOW: Duration = Duration::from_secs(300);

/// Maximum per-entry S3-FIFO frequency counter (2-bit counter `0..=3`).
const MAX_ENTRY_FREQ: u8 = 3;
/// Minimum ghost ring capacity regardless of cache size.
const MIN_GHOST_CAPACITY: usize = 16;

/// Source of monotonic millisecond timestamps for cache expiry and the
/// compilation rate limiter.
pub trait ScriptCacheClock: Send + Sync {
    /// Returns the current monotonic timestamp in milliseconds.
    fn now_millis(&self) -> u64;
}

/// Wall-clock [`ScriptCacheClock`] based on [`SystemTime`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemScriptCacheClock;

impl ScriptCacheClock for SystemScriptCacheClock {
    fn now_millis(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
}

/// Injectable manual clock for deterministic rate-limiter and TTL tests.
#[derive(Debug, Default)]
pub struct ManualScriptCacheClock {
    now_millis: AtomicU64,
}

impl ManualScriptCacheClock {
    /// Creates a manual clock positioned at `now_millis`.
    #[must_use]
    pub const fn new(now_millis: u64) -> Self {
        Self {
            now_millis: AtomicU64::new(now_millis),
        }
    }

    /// Returns the current timestamp in milliseconds.
    #[must_use]
    pub fn now_millis(&self) -> u64 {
        self.now_millis.load(Ordering::Acquire)
    }

    /// Advances the clock by `duration`.
    pub fn advance(&self, duration: Duration) {
        let delta = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
        let _ = self
            .now_millis
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(current.saturating_add(delta))
            });
    }

    /// Sets the clock to an absolute millisecond timestamp.
    pub fn set_now_millis(&self, now_millis: u64) {
        self.now_millis.store(now_millis, Ordering::Release);
    }
}

impl ScriptCacheClock for ManualScriptCacheClock {
    fn now_millis(&self) -> u64 {
        Self::now_millis(self)
    }
}

/// Resolved sliding-window compilation rate (`max_compilations` per `window`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompilationRateLimit {
    /// Maximum cache-miss compilations admitted in one sliding window.
    pub max_compilations: u32,
    /// Sliding window duration.
    pub window: Duration,
}

impl Default for CompilationRateLimit {
    fn default() -> Self {
        Self {
            max_compilations: DEFAULT_MAX_COMPILATIONS,
            window: DEFAULT_COMPILATION_WINDOW,
        }
    }
}

impl CompilationRateLimit {
    /// Creates a rate limit with explicit count and window.
    #[must_use]
    pub const fn new(max_compilations: u32, window: Duration) -> Self {
        Self {
            max_compilations,
            window,
        }
    }

    /// Window duration in milliseconds, saturating at `u64::MAX`.
    #[must_use]
    pub fn window_millis(&self) -> u64 {
        u64::try_from(self.window.as_millis()).unwrap_or(u64::MAX)
    }
}

/// Parsed `script.max_compilations_rate` cluster setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptCompilationRateSetting {
    /// Explicit `<count>/<window>` rate (e.g. `150/5m` or `10/1s`).
    Rate(CompilationRateLimit),
    /// OpenSearch `use-context`: defer to the per-context default policy,
    /// which resolves to [`CompilationRateLimit::default`] (`150/5m`) here.
    UseContext,
}

impl Default for ScriptCompilationRateSetting {
    fn default() -> Self {
        Self::Rate(CompilationRateLimit::default())
    }
}

impl ScriptCompilationRateSetting {
    /// Parses an OpenSearch compilation rate value (`<count>/<duration>` or
    /// `use-context`).
    ///
    /// # Errors
    /// Returns a diagnostic string when the value is malformed or zero.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim().trim_matches('"').trim();
        if trimmed.eq_ignore_ascii_case("use-context") {
            return Ok(Self::UseContext);
        }
        let Some((count_raw, window_raw)) = trimmed.split_once('/') else {
            return Err(format!(
                "failed to parse script.max_compilations_rate [{raw}]; expected <count>/<duration> or use-context"
            ));
        };
        let count = count_raw.trim().parse::<u32>().map_err(|_| {
            format!("failed to parse script.max_compilations_rate count [{count_raw}] in [{raw}]")
        })?;
        if count == 0 {
            return Err(format!(
                "script.max_compilations_rate count must be greater than 0 in [{raw}]"
            ));
        }
        let window_ms = parse_duration_millis(window_raw.trim(), raw)?;
        Ok(Self::Rate(CompilationRateLimit::new(
            count,
            Duration::from_millis(window_ms),
        )))
    }

    /// Resolves this setting to an effective sliding-window rate limit.
    #[must_use]
    pub const fn resolved_limit(self) -> CompilationRateLimit {
        match self {
            Self::Rate(limit) => limit,
            Self::UseContext => CompilationRateLimit {
                max_compilations: DEFAULT_MAX_COMPILATIONS,
                window: DEFAULT_COMPILATION_WINDOW,
            },
        }
    }
}

fn parse_duration_millis(raw: &str, full_setting: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "missing duration in script.max_compilations_rate [{full_setting}]"
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let (number_raw, multiplier): (&str, u64) = if let Some(s) = lower.strip_suffix("ms") {
        (s, 1)
    } else if let Some(s) = lower.strip_suffix('s') {
        (s, 1_000)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, 60_000)
    } else if let Some(s) = lower.strip_suffix('h') {
        (s, 3_600_000)
    } else if let Some(s) = lower.strip_suffix('d') {
        (s, 86_400_000)
    } else {
        (lower.as_str(), 1)
    };
    let value = number_raw.trim().parse::<u64>().map_err(|_| {
        format!("failed to parse duration [{raw}] in script.max_compilations_rate [{full_setting}]")
    })?;
    let millis = value.checked_mul(multiplier).ok_or_else(|| {
        format!("duration [{raw}] in script.max_compilations_rate [{full_setting}] overflows")
    })?;
    if millis == 0 {
        return Err(format!(
            "duration [{raw}] in script.max_compilations_rate [{full_setting}] must be greater than 0"
        ));
    }
    Ok(millis)
}

/// Configuration for [`ScriptCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptCacheConfig {
    /// Maximum cached compiled script entries (`script.cache.max_size`, default `100`).
    pub max_size: usize,
    /// Optional entry expiry TTL (`script.cache.expire`, default disabled).
    pub expire: Option<Duration>,
    /// Sliding-window compilation rate limit (`script.max_compilations_rate`).
    pub rate_limit: CompilationRateLimit,
    /// Tier-0 -> Tier-1 promotion thresholds.
    pub promotion: PromotionConfig,
}

impl Default for ScriptCacheConfig {
    fn default() -> Self {
        Self {
            max_size: DEFAULT_SCRIPT_CACHE_MAX_SIZE,
            expire: None,
            rate_limit: CompilationRateLimit::default(),
            promotion: PromotionConfig::default(),
        }
    }
}

impl ScriptCacheConfig {
    /// Creates the default script cache configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of cached compiled scripts (clamped to at least 1).
    #[must_use]
    pub const fn with_max_size(mut self, max_size: usize) -> Self {
        self.max_size = if max_size == 0 { 1 } else { max_size };
        self
    }

    /// Sets the optional entry expiry TTL.
    #[must_use]
    pub const fn with_expire(mut self, expire: Option<Duration>) -> Self {
        self.expire = expire;
        self
    }

    /// Sets the sliding-window compilation rate limit.
    #[must_use]
    pub const fn with_rate_limit(mut self, rate_limit: CompilationRateLimit) -> Self {
        self.rate_limit = rate_limit;
        self
    }

    /// Sets the Tier-0 -> Tier-1 promotion thresholds.
    #[must_use]
    pub const fn with_promotion(mut self, promotion: PromotionConfig) -> Self {
        self.promotion = promotion;
        self
    }
}

/// Telemetry snapshot for [`ScriptCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScriptCacheStats {
    /// Successful cache-miss script compilations.
    pub compilations: u64,
    /// Entries evicted by S3-FIFO, replacement, TTL expiry, or size shrink.
    pub cache_evictions: u64,
    /// Cache-miss compilations rejected by the rate limiter.
    pub compilation_limit_triggered: u64,
    /// Cache hits served without compilation.
    pub hits: u64,
    /// Cache lookups that missed.
    pub misses: u64,
    /// Current number of cached compiled script entries.
    pub entries: usize,
}

/// Errors returned by [`ScriptCache::get_or_compile`] and promotion helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptCacheError {
    /// Painless parse/typecheck/bytecode compilation failed.
    Compile(CompileError),
    /// The sliding-window compilation rate limit was exceeded.
    RateLimitExceeded {
        /// Configured maximum compilations in the window.
        limit: u32,
        /// Configured sliding window duration.
        window: Duration,
        /// Approximate duration until the next token becomes available.
        retry_after: Duration,
    },
    /// Tier-1 Cranelift/CodeSlab promotion failed (Tier-0 remains available).
    Tier1Compilation(String),
}

impl ScriptCacheError {
    /// Maps this cache error onto the closest OpenSearch [`QuorixError`].
    ///
    /// Rate-limit violations map to HTTP `429 circuit_breaking_exception`.
    #[must_use]
    pub fn to_quorix_error(&self) -> QuorixError {
        match self {
            Self::Compile(err) => err.to_script_exception(),
            Self::RateLimitExceeded {
                limit,
                window,
                retry_after,
            } => {
                let window_ms = u64::try_from(window.as_millis()).unwrap_or(u64::MAX);
                let retry_ms = u64::try_from(retry_after.as_millis()).unwrap_or(u64::MAX);
                QuorixError::CircuitBreaking {
                    reason: format!(
                        "Too many scripts compiled in a single time period. Configured compilation limit [{limit}] per [{window_ms} ms]; retry after [{retry_ms} ms]"
                    ),
                    bytes_wanted: 0,
                    bytes_limit: 0,
                    durability: None,
                }
            }
            Self::Tier1Compilation(reason) => QuorixError::Internal {
                reason: reason.clone(),
                caused_by: None,
            },
        }
    }
}

impl fmt::Display for ScriptCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(err) => write!(f, "{err}"),
            Self::RateLimitExceeded {
                limit,
                window,
                retry_after,
            } => write!(
                f,
                "too many scripts compiled: limit {limit} per {:?} (retry after {:?})",
                window, retry_after
            ),
            Self::Tier1Compilation(reason) => {
                write!(f, "Tier-1 script compilation failed: {reason}")
            }
        }
    }
}

impl Error for ScriptCacheError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Compile(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CompileError> for ScriptCacheError {
    fn from(value: CompileError) -> Self {
        Self::Compile(value)
    }
}

/// Canonical 64-bit XXH3 cache key over `(source, context, param_schema)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScriptCacheKey {
    hash: u64,
}

impl ScriptCacheKey {
    /// Computes the canonical XXH3 key for a compiled script identity.
    #[must_use]
    pub fn new(source: &str, context: ScriptContext, param_schema: &str) -> Self {
        let context_name = context.as_str();
        let mut canonical =
            Vec::with_capacity(source.len() + context_name.len() + param_schema.len() + 24);
        canonical.extend_from_slice(&(source.len() as u64).to_le_bytes());
        canonical.extend_from_slice(source.as_bytes());
        canonical.extend_from_slice(&(context_name.len() as u64).to_le_bytes());
        canonical.extend_from_slice(context_name.as_bytes());
        canonical.extend_from_slice(&(param_schema.len() as u64).to_le_bytes());
        canonical.extend_from_slice(param_schema.as_bytes());
        Self {
            hash: xxh3_64(&canonical),
        }
    }

    /// Returns the raw 64-bit XXH3 digest.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.hash
    }

    /// Reconstructs a key from a raw digest (used by deterministic tests).
    #[must_use]
    pub const fn from_hash(hash: u64) -> Self {
        Self { hash }
    }
}

/// Result of a cache lookup/compilation ([`ScriptCache::get_or_compile`]).
#[derive(Debug, Clone)]
pub struct ScriptCacheLookup {
    /// Cached compiled script handle.
    pub script: Arc<CachedScript>,
    /// `true` when served from the cache, `false` when freshly compiled.
    pub hit: bool,
}

/// A cached compiled script: Tier-0 bytecode, promotion tracker, and optional
/// promoted Tier-1 slab script.
pub struct CachedScript {
    key: ScriptCacheKey,
    source: Arc<str>,
    context: ScriptContext,
    param_schema: Arc<str>,
    bytecode: CompiledBytecode,
    tracker: InvocationTracker,
    tier1: Mutex<Option<Arc<CompiledSlabScript>>>,
}

impl fmt::Debug for CachedScript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedScript")
            .field("key", &format_args!("0x{:016x}", self.key.as_u64()))
            .field("context", &self.context)
            .field("source_bytes", &self.source.len())
            .field("param_schema", &self.param_schema)
            .field("promotion_state", &self.tracker.state())
            .field("tier1_ready", &self.tier1_script().is_some())
            .finish_non_exhaustive()
    }
}

impl CachedScript {
    fn new(
        key: ScriptCacheKey,
        source: &str,
        context: ScriptContext,
        param_schema: &str,
        bytecode: CompiledBytecode,
        promotion: PromotionConfig,
    ) -> Self {
        Self {
            key,
            source: Arc::from(source),
            context,
            param_schema: Arc::from(param_schema),
            bytecode,
            tracker: InvocationTracker::with_config(promotion),
            tier1: Mutex::new(None),
        }
    }

    /// Returns the canonical cache key.
    #[must_use]
    pub const fn key(&self) -> ScriptCacheKey {
        self.key
    }

    /// Returns the original Painless source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Returns the script context.
    #[must_use]
    pub const fn context(&self) -> ScriptContext {
        self.context
    }

    /// Returns the parameter schema component of the cache key.
    #[must_use]
    pub fn param_schema(&self) -> &str {
        &self.param_schema
    }

    /// Returns the compiled Tier-0 bytecode.
    #[must_use]
    pub const fn bytecode(&self) -> &CompiledBytecode {
        &self.bytecode
    }

    /// Returns the invocation/doc promotion tracker.
    #[must_use]
    pub const fn tracker(&self) -> &InvocationTracker {
        &self.tracker
    }

    /// Returns the promoted Tier-1 slab script, if any.
    #[must_use]
    pub fn tier1_script(&self) -> Option<Arc<CompiledSlabScript>> {
        self.tier1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns `true` when a live (non-evicted) Tier-1 script is attached.
    #[must_use]
    pub fn has_live_tier1(&self) -> bool {
        self.tier1_script()
            .is_some_and(|script| !script.is_evicted())
    }

    /// Executes the Tier-0 bytecode directly using the default VM limits.
    ///
    /// # Errors
    /// Returns a structured [`ScriptError`] from the interpreter.
    pub fn execute_tier0<'a>(
        &self,
        arena: &mut crate::arena::ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        Tier0Vm::new().execute(&self.bytecode, arena, inputs)
    }

    /// Eagerly compiles and attaches a Tier-1 sealed slab script.
    ///
    /// # Errors
    /// Returns [`ScriptCacheError::Tier1Compilation`] when Cranelift or the
    /// `CodeSlabManager` rejects the script. Tier-0 execution remains usable.
    pub fn promote_to_tier1(
        &self,
        slab_engine: &SlabTier1Engine,
    ) -> Result<Arc<CompiledSlabScript>, ScriptCacheError> {
        if let Some(existing) = self.tier1_script()
            && !existing.is_evicted()
        {
            return Ok(existing);
        }
        let compiled = slab_engine
            .compile(self.source.as_ref(), self.context)
            .map_err(|err| ScriptCacheError::Tier1Compilation(err.to_string()))?;
        let compiled = Arc::new(compiled);
        let mut guard = self
            .tier1
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.as_ref()
            && !existing.is_evicted()
        {
            // Another thread won the promotion race; drop our slab allocation.
            slab_engine.manager().remove_script(compiled.script_id());
            return Ok(Arc::clone(existing));
        }
        *guard = Some(Arc::clone(&compiled));
        drop(guard);
        if !self.tracker.mark_tier1_ready() {
            self.tracker.force_tier1_ready();
        }
        Ok(compiled)
    }

    /// Records one invocation, opportunistically promotes to Tier-1, and
    /// executes the fastest available tier.
    ///
    /// # Errors
    /// Returns a structured [`ScriptError`] from the active tier.
    pub fn execute<'a>(
        &self,
        slab_engine: &SlabTier1Engine,
        arena: &mut crate::arena::ScriptArena,
        inputs: &Tier0Inputs<'a>,
    ) -> Result<ExecutionOutput, ScriptError> {
        if self.tracker.record_call().should_promote() {
            let _ = self.promote_to_tier1(slab_engine);
        }
        if let Some(compiled) = self.tier1_script()
            && !compiled.is_evicted()
        {
            match compiled.execute(arena, inputs) {
                Ok(output) => return Ok(output),
                Err(err) => {
                    if !compiled.is_evicted() {
                        // Recover the bytecode error position for side-effect-free executions
                        // without adding any cost to the JIT success path.
                        if arena.error_offset().is_none()
                            && inputs.state.is_none()
                            && inputs.ctx.is_none()
                        {
                            let _ = Tier0Vm::new().execute(&self.bytecode, arena, inputs);
                        }
                        return Err(err);
                    }
                }
            }
        }
        Tier0Vm::new().execute(&self.bytecode, arena, inputs)
    }
}

struct CacheSlot {
    script: Arc<CachedScript>,
    freq: u8,
    inserted_at_ms: u64,
}

struct ScriptCacheState {
    config: ScriptCacheConfig,
    entries: HashMap<ScriptCacheKey, CacheSlot>,
    small: VecDeque<ScriptCacheKey>,
    main: VecDeque<ScriptCacheKey>,
    ghost: VecDeque<ScriptCacheKey>,
    ghost_set: HashSet<ScriptCacheKey>,
    timestamps: VecDeque<u64>,
    hits: u64,
    misses: u64,
    compilations: u64,
    cache_evictions: u64,
    compilation_limit_triggered: u64,
}

impl ScriptCacheState {
    fn new(config: ScriptCacheConfig) -> Self {
        let mut config = config;
        config.max_size = config.max_size.max(1);
        Self {
            config,
            entries: HashMap::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: HashSet::new(),
            timestamps: VecDeque::new(),
            hits: 0,
            misses: 0,
            compilations: 0,
            cache_evictions: 0,
            compilation_limit_triggered: 0,
        }
    }

    fn small_capacity(&self) -> usize {
        (self.config.max_size / 10).max(1)
    }

    fn ghost_capacity(&self) -> usize {
        self.config.max_size.max(MIN_GHOST_CAPACITY)
    }

    fn prune_timestamps(&mut self, now: u64, limit: CompilationRateLimit) {
        let window_ms = limit.window_millis();
        while let Some(&front) = self.timestamps.front() {
            if front.saturating_add(window_ms) <= now {
                self.timestamps.pop_front();
            } else {
                break;
            }
        }
    }

    fn cancel_reservation(&mut self, reserved_at: u64) {
        if let Some(pos) = self
            .timestamps
            .iter()
            .rposition(|&timestamp| timestamp == reserved_at)
        {
            self.timestamps.remove(pos);
        }
    }

    fn take_ghost(&mut self, key: &ScriptCacheKey) -> bool {
        if self.ghost_set.remove(key) {
            self.ghost.retain(|entry| entry != key);
            true
        } else {
            false
        }
    }

    fn push_ghost(&mut self, key: ScriptCacheKey) {
        let capacity = self.ghost_capacity();
        if capacity == 0 || self.ghost_set.contains(&key) {
            return;
        }
        while self.ghost.len() >= capacity {
            if let Some(oldest) = self.ghost.pop_front() {
                self.ghost_set.remove(&oldest);
            } else {
                break;
            }
        }
        self.ghost_set.insert(key);
        self.ghost.push_back(key);
    }

    fn prune_expired(&mut self, now: u64, slab_engine: &SlabTier1Engine) {
        let Some(expire) = self.config.expire else {
            return;
        };
        let ttl_ms = u64::try_from(expire.as_millis()).unwrap_or(u64::MAX);
        let expired: Vec<ScriptCacheKey> = self
            .entries
            .iter()
            .filter(|(_, slot)| now.saturating_sub(slot.inserted_at_ms) >= ttl_ms)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            self.remove_key(key, slab_engine);
        }
    }

    fn remove_key(&mut self, key: ScriptCacheKey, slab_engine: &SlabTier1Engine) {
        if let Some(slot) = self.entries.remove(&key) {
            evict_tier1_script(slab_engine, &slot.script);
            self.cache_evictions += 1;
        }
        self.small.retain(|entry| entry != &key);
        self.main.retain(|entry| entry != &key);
    }

    fn evict_overflow(&mut self, slab_engine: &SlabTier1Engine) {
        let max_size = self.config.max_size;
        while self.entries.len() > max_size {
            let small_cap = self.small_capacity();
            if !self.small.is_empty() && (self.small.len() > small_cap || self.main.is_empty()) {
                self.evict_small(slab_engine);
            } else if !self.main.is_empty() {
                self.evict_main(slab_engine);
            } else if !self.small.is_empty() {
                self.evict_small(slab_engine);
            } else {
                break;
            }
        }
    }

    fn evict_small(&mut self, slab_engine: &SlabTier1Engine) {
        let Some(key) = self.small.pop_front() else {
            return;
        };
        let Some(slot) = self.entries.remove(&key) else {
            return;
        };
        if slot.freq > 0 {
            self.main.push_back(key);
            self.entries.insert(
                key,
                CacheSlot {
                    script: slot.script,
                    freq: 0,
                    inserted_at_ms: slot.inserted_at_ms,
                },
            );
        } else {
            evict_tier1_script(slab_engine, &slot.script);
            self.cache_evictions += 1;
            self.push_ghost(key);
        }
    }

    fn evict_main(&mut self, slab_engine: &SlabTier1Engine) {
        loop {
            let Some(key) = self.main.pop_front() else {
                return;
            };
            let freq = match self.entries.get(&key) {
                Some(slot) => slot.freq,
                None => continue,
            };
            if freq > 0 {
                if let Some(slot) = self.entries.get_mut(&key) {
                    slot.freq -= 1;
                }
                self.main.push_back(key);
            } else {
                let Some(slot) = self.entries.remove(&key) else {
                    continue;
                };
                evict_tier1_script(slab_engine, &slot.script);
                self.cache_evictions += 1;
                return;
            }
        }
    }
}

fn evict_tier1_script(slab_engine: &SlabTier1Engine, script: &CachedScript) {
    let mut guard = script
        .tier1
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(tier1) = guard.take() {
        slab_engine.manager().remove_script(tier1.script_id());
    }
}

/// S3-FIFO compiled script cache with sliding-window compilation rate limiting
/// and Tier-1 `CodeSlabManager` eviction hook.
pub struct ScriptCache {
    inner: Mutex<ScriptCacheState>,
    slab_engine: SlabTier1Engine,
    clock: Arc<dyn ScriptCacheClock>,
}

impl fmt::Debug for ScriptCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock_state();
        f.debug_struct("ScriptCache")
            .field("config", &state.config)
            .field("entries", &state.entries.len())
            .finish_non_exhaustive()
    }
}

impl Default for ScriptCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptCache {
    /// Creates a cache with default configuration and the system clock.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(ScriptCacheConfig::default())
    }

    /// Creates a cache with explicit configuration and the system clock.
    #[must_use]
    pub fn with_config(config: ScriptCacheConfig) -> Self {
        Self::with_config_and_clock(config, Arc::new(SystemScriptCacheClock))
    }

    /// Creates a cache with explicit configuration and an injectable clock.
    #[must_use]
    pub fn with_config_and_clock(
        config: ScriptCacheConfig,
        clock: Arc<dyn ScriptCacheClock>,
    ) -> Self {
        Self {
            inner: Mutex::new(ScriptCacheState::new(config)),
            slab_engine: SlabTier1Engine::new(),
            clock,
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, ScriptCacheState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns the shared Tier-1 slab engine used for promoted scripts.
    #[must_use]
    pub const fn slab_engine(&self) -> &SlabTier1Engine {
        &self.slab_engine
    }

    /// Returns a snapshot of the active cache configuration.
    #[must_use]
    pub fn config(&self) -> ScriptCacheConfig {
        self.lock_state().config
    }

    /// Returns a snapshot of cache and rate-limiter telemetry.
    #[must_use]
    pub fn stats(&self) -> ScriptCacheStats {
        let state = self.lock_state();
        ScriptCacheStats {
            compilations: state.compilations,
            cache_evictions: state.cache_evictions,
            compilation_limit_triggered: state.compilation_limit_triggered,
            hits: state.hits,
            misses: state.misses,
            entries: state.entries.len(),
        }
    }

    /// Returns the number of cached compiled entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock_state().entries.len()
    }

    /// Returns `true` when the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Updates `script.cache.max_size` dynamically, immediately evicting
    /// overflow entries (and their Tier-1 slab scripts).
    pub fn set_max_size(&self, max_size: usize) {
        let mut state = self.lock_state();
        state.config.max_size = max_size.max(1);
        let ghost_capacity = state.ghost_capacity();
        while state.ghost.len() > ghost_capacity {
            if let Some(oldest) = state.ghost.pop_front() {
                state.ghost_set.remove(&oldest);
            } else {
                break;
            }
        }
        state.evict_overflow(&self.slab_engine);
    }

    /// Updates `script.cache.expire`.
    pub fn set_expire(&self, expire: Option<Duration>) {
        let mut state = self.lock_state();
        state.config.expire = expire;
        let now = self.clock.now_millis();
        state.prune_expired(now, &self.slab_engine);
    }

    /// Updates `script.max_compilations_rate` from a parsed setting.
    pub fn set_rate_limit_setting(&self, setting: ScriptCompilationRateSetting) {
        let mut state = self.lock_state();
        state.config.rate_limit = setting.resolved_limit();
    }

    /// Updates the resolved sliding-window compilation rate limit.
    pub fn set_rate_limit(&self, limit: CompilationRateLimit) {
        let mut state = self.lock_state();
        state.config.rate_limit = limit;
    }

    /// Returns the active resolved compilation rate limit.
    #[must_use]
    pub fn rate_limit(&self) -> CompilationRateLimit {
        self.lock_state().config.rate_limit
    }

    /// Removes every cached entry and evicts all attached Tier-1 scripts.
    pub fn clear(&self) {
        let keys: Vec<ScriptCacheKey> = self.lock_state().entries.keys().copied().collect();
        let mut state = self.lock_state();
        for key in keys {
            state.remove_key(key, &self.slab_engine);
        }
        state.small.clear();
        state.main.clear();
        state.ghost.clear();
        state.ghost_set.clear();
    }

    /// Looks up `(source, context, param_schema)` and compiles on a miss.
    ///
    /// Cache hits bypass the rate limiter entirely. Cache misses consume one
    /// sliding-window compilation token; the reservation is rolled back if
    /// Painless compilation fails with a [`CompileError`].
    ///
    /// # Errors
    /// Returns [`ScriptCacheError::RateLimitExceeded`] when the sliding window
    /// is full, or [`ScriptCacheError::Compile`] for invalid Painless source.
    pub fn get_or_compile(
        &self,
        source: &str,
        context: ScriptContext,
        param_schema: &str,
    ) -> Result<ScriptCacheLookup, ScriptCacheError> {
        let key = ScriptCacheKey::new(source, context, param_schema);
        let now = self.clock.now_millis();

        {
            let mut state = self.lock_state();
            state.prune_expired(now, &self.slab_engine);

            let hit_script = state.entries.get_mut(&key).and_then(|slot| {
                let identity_matches = slot.script.key == key
                    && slot.script.source() == source
                    && slot.script.context == context
                    && slot.script.param_schema() == param_schema;
                if identity_matches {
                    slot.freq = slot.freq.saturating_add(1).min(MAX_ENTRY_FREQ);
                    Some(Arc::clone(&slot.script))
                } else {
                    None
                }
            });
            if let Some(script) = hit_script {
                state.hits += 1;
                return Ok(ScriptCacheLookup { script, hit: true });
            }
            if state.entries.contains_key(&key) {
                // Hash collision with a distinct identity: drop the stale slot
                // and treat this lookup as a miss.
                state.remove_key(key, &self.slab_engine);
            }

            state.misses += 1;
            let limit = state.config.rate_limit;
            state.prune_timestamps(now, limit);
            if state.timestamps.len() >= limit.max_compilations as usize {
                state.compilation_limit_triggered += 1;
                let oldest = state.timestamps.front().copied().unwrap_or(now);
                let retry_ms = oldest
                    .saturating_add(limit.window_millis())
                    .saturating_sub(now);
                return Err(ScriptCacheError::RateLimitExceeded {
                    limit: limit.max_compilations,
                    window: limit.window,
                    retry_after: Duration::from_millis(retry_ms),
                });
            }
            state.timestamps.push_back(now);
        }

        let compiled = match CompiledBytecode::compile(source, context) {
            Ok(bytecode) => bytecode,
            Err(err) => {
                let mut state = self.lock_state();
                state.cancel_reservation(now);
                return Err(ScriptCacheError::Compile(err));
            }
        };

        let mut state = self.lock_state();
        state.compilations += 1;
        // A concurrent lookup may have inserted the same identity while we
        // compiled outside the lock; replace it cleanly (and evict its Tier-1).
        if state.entries.contains_key(&key) {
            state.remove_key(key, &self.slab_engine);
        }
        let promotion = state.config.promotion;
        let script = Arc::new(CachedScript::new(
            key,
            source,
            context,
            param_schema,
            compiled,
            promotion,
        ));
        let from_ghost = state.take_ghost(&key);
        if from_ghost {
            state.main.push_back(key);
        } else {
            state.small.push_back(key);
        }
        state.entries.insert(
            key,
            CacheSlot {
                script: Arc::clone(&script),
                freq: 0,
                inserted_at_ms: now,
            },
        );
        state.evict_overflow(&self.slab_engine);
        Ok(ScriptCacheLookup { script, hit: false })
    }
}

// ---------------------------------------------------------------------------------------------
// Pure-Rust safe XXH3-64 (default secret, zero seed)
// ---------------------------------------------------------------------------------------------

const XXH3_STRIPE_LEN: usize = 64;
const XXH3_SECRET_CONSUME_RATE: usize = 8;
const XXH3_ACC_NB: usize = 8;
const XXH3_SECRET_MERGEACCS_START: usize = 11;
const XXH3_SECRET_LASTACC_START: usize = 7;
const XXH3_SECRET_SIZE_MIN: usize = 136;
const XXH3_DEFAULT_SECRET_SIZE: usize = 192;

const PRIME32_1: u32 = 0x9E37_79B1;
const PRIME32_2: u32 = 0x85EB_CA77;
const PRIME32_3: u32 = 0xC2B2_AE3D;
const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

const XXH3_INITIAL_ACC: [u64; XXH3_ACC_NB] = [
    PRIME32_3 as u64,
    PRIME64_1,
    PRIME64_2,
    PRIME64_3,
    PRIME64_4,
    PRIME32_2 as u64,
    PRIME64_5,
    PRIME32_1 as u64,
];

const XXH3_DEFAULT_SECRET: [u8; XXH3_DEFAULT_SECRET_SIZE] = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
];

const fn xorshift64(value: u64, shift: u32) -> u64 {
    value ^ (value >> shift)
}

const fn xxh3_avalanche(mut value: u64) -> u64 {
    value = xorshift64(value, 37);
    value = value.wrapping_mul(0x1656_6791_9E37_79F9);
    xorshift64(value, 32)
}

const fn xxh64_avalanche(mut value: u64) -> u64 {
    value ^= value >> 33;
    value = value.wrapping_mul(PRIME64_2);
    value ^= value >> 29;
    value = value.wrapping_mul(PRIME64_3);
    value ^= value >> 32;
    value
}

const fn strong_avalanche(mut value: u64, len: u64) -> u64 {
    value ^= value.rotate_left(49) ^ value.rotate_left(24);
    value = value.wrapping_mul(0x9FB2_1C65_1E98_DF25);
    value ^= (value >> 35).wrapping_add(len);
    value = value.wrapping_mul(0x9FB2_1C65_1E98_DF25);
    xorshift64(value, 28)
}

const fn mul128_fold64(left: u64, right: u64) -> u64 {
    let product = (left as u128) * (right as u128);
    (product as u64) ^ ((product >> 64) as u64)
}

fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    if let Some(slice) = data.get(offset..offset + 4) {
        bytes.copy_from_slice(slice);
    }
    u32::from_le_bytes(bytes)
}

fn read_u64_le(data: &[u8], offset: usize) -> u64 {
    let mut bytes = [0u8; 8];
    if let Some(slice) = data.get(offset..offset + 8) {
        bytes.copy_from_slice(slice);
    }
    u64::from_le_bytes(bytes)
}

fn mix16_b(
    input: &[u8],
    input_offset: usize,
    secret: &[u8],
    secret_offset: usize,
    seed: u64,
) -> u64 {
    let input_lo =
        read_u64_le(input, input_offset) ^ read_u64_le(secret, secret_offset).wrapping_add(seed);
    let input_hi = read_u64_le(input, input_offset + 8)
        ^ read_u64_le(secret, secret_offset + 8).wrapping_sub(seed);
    mul128_fold64(input_lo, input_hi)
}

fn xxh3_64_len_1to3(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    let c1 = input.first().copied().unwrap_or(0) as u32;
    let c2 = input.get(input.len() >> 1).copied().unwrap_or(0) as u32;
    let c3 = input.last().copied().unwrap_or(0) as u32;
    let combo = (c1 << 16) | (c2 << 24) | c3 | ((input.len() as u32) << 8);
    let flip = ((read_u32_le(secret, 0) ^ read_u32_le(secret, 4)) as u64).wrapping_add(seed);
    xxh64_avalanche((combo as u64) ^ flip)
}

fn xxh3_64_len_4to8(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    let seed = seed ^ (((seed as u32).swap_bytes() as u64) << 32);
    let input1 = read_u32_le(input, 0);
    let input2 = read_u32_le(input, input.len() - 4);
    let flip = (read_u64_le(secret, 8) ^ read_u64_le(secret, 16)).wrapping_sub(seed);
    let input64 = (input2 as u64).wrapping_add((input1 as u64) << 32);
    let keyed = input64 ^ flip;
    strong_avalanche(keyed, input.len() as u64)
}

fn xxh3_64_len_9to16(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    let flip1 = (read_u64_le(secret, 24) ^ read_u64_le(secret, 32)).wrapping_add(seed);
    let flip2 = (read_u64_le(secret, 40) ^ read_u64_le(secret, 48)).wrapping_sub(seed);
    let input_lo = read_u64_le(input, 0) ^ flip1;
    let input_hi = read_u64_le(input, input.len() - 8) ^ flip2;
    let acc = (input.len() as u64)
        .wrapping_add(input_lo.swap_bytes())
        .wrapping_add(input_hi)
        .wrapping_add(mul128_fold64(input_lo, input_hi));
    xxh3_avalanche(acc)
}

fn xxh3_64_len_0to16(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    if input.len() > 8 {
        xxh3_64_len_9to16(input, seed, secret)
    } else if input.len() >= 4 {
        xxh3_64_len_4to8(input, seed, secret)
    } else if !input.is_empty() {
        xxh3_64_len_1to3(input, seed, secret)
    } else {
        xxh64_avalanche(seed ^ (read_u64_le(secret, 56) ^ read_u64_le(secret, 64)))
    }
}

fn xxh3_64_len_17to128(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    let mut acc = (input.len() as u64).wrapping_mul(PRIME64_1);
    if input.len() > 32 {
        if input.len() > 64 {
            if input.len() > 96 {
                acc = acc.wrapping_add(mix16_b(input, 48, secret, 96, seed));
                acc = acc.wrapping_add(mix16_b(input, input.len() - 64, secret, 112, seed));
            }
            acc = acc.wrapping_add(mix16_b(input, 32, secret, 64, seed));
            acc = acc.wrapping_add(mix16_b(input, input.len() - 48, secret, 80, seed));
        }
        acc = acc.wrapping_add(mix16_b(input, 16, secret, 32, seed));
        acc = acc.wrapping_add(mix16_b(input, input.len() - 32, secret, 48, seed));
    }
    acc = acc.wrapping_add(mix16_b(input, 0, secret, 0, seed));
    acc = acc.wrapping_add(mix16_b(input, input.len() - 16, secret, 16, seed));
    xxh3_avalanche(acc)
}

fn xxh3_64_len_129to240(input: &[u8], seed: u64, secret: &[u8]) -> u64 {
    const START_OFFSET: usize = 3;
    const LAST_OFFSET: usize = 17;
    let mut acc = (input.len() as u64).wrapping_mul(PRIME64_1);
    let nb_rounds = input.len() / 16;
    let mut idx = 0usize;
    while idx < 8 {
        acc = acc.wrapping_add(mix16_b(input, 16 * idx, secret, 16 * idx, seed));
        idx += 1;
    }
    acc = xxh3_avalanche(acc);
    while idx < nb_rounds {
        acc = acc.wrapping_add(mix16_b(
            input,
            16 * idx,
            secret,
            16 * (idx - 8) + START_OFFSET,
            seed,
        ));
        idx += 1;
    }
    acc = acc.wrapping_add(mix16_b(
        input,
        input.len() - 16,
        secret,
        XXH3_SECRET_SIZE_MIN - LAST_OFFSET,
        seed,
    ));
    xxh3_avalanche(acc)
}

fn xxh3_accumulate_512(
    acc: &mut [u64; XXH3_ACC_NB],
    input: &[u8],
    input_offset: usize,
    secret: &[u8],
    secret_offset: usize,
) {
    for idx in 0..XXH3_ACC_NB {
        let data_val = read_u64_le(input, input_offset + idx * 8);
        let secret_val = read_u64_le(secret, secret_offset + idx * 8);
        let data_key = data_val ^ secret_val;
        acc[idx ^ 1] = acc[idx ^ 1].wrapping_add(data_val);
        let lo = (data_key & 0xFFFF_FFFF) as u32;
        let hi = (data_key >> 32) as u32;
        acc[idx] = acc[idx].wrapping_add((lo as u64).wrapping_mul(hi as u64));
    }
}

fn xxh3_scramble_acc(acc: &mut [u64; XXH3_ACC_NB], secret: &[u8], secret_offset: usize) {
    for (idx, slot) in acc.iter_mut().enumerate() {
        let key = read_u64_le(secret, secret_offset + idx * 8);
        let acc_val = xorshift64(*slot, 47) ^ key;
        *slot = acc_val.wrapping_mul(PRIME32_1 as u64);
    }
}

fn xxh3_accumulate_loop(
    acc: &mut [u64; XXH3_ACC_NB],
    input: &[u8],
    input_offset: usize,
    secret: &[u8],
    nb_stripes: usize,
) {
    for idx in 0..nb_stripes {
        xxh3_accumulate_512(
            acc,
            input,
            input_offset + idx * XXH3_STRIPE_LEN,
            secret,
            idx * XXH3_SECRET_CONSUME_RATE,
        );
    }
}

fn xxh3_64_long(input: &[u8]) -> u64 {
    let secret: &[u8] = &XXH3_DEFAULT_SECRET;
    let mut acc = XXH3_INITIAL_ACC;
    let nb_stripes_per_block = (secret.len() - XXH3_STRIPE_LEN) / XXH3_SECRET_CONSUME_RATE;
    let block_len = XXH3_STRIPE_LEN * nb_stripes_per_block;
    let nb_blocks = (input.len() - 1) / block_len;

    for block_idx in 0..nb_blocks {
        xxh3_accumulate_loop(
            &mut acc,
            input,
            block_idx * block_len,
            secret,
            nb_stripes_per_block,
        );
        xxh3_scramble_acc(&mut acc, secret, secret.len() - XXH3_STRIPE_LEN);
    }

    let remaining = (input.len() - 1) - block_len * nb_blocks;
    let nb_stripes = remaining / XXH3_STRIPE_LEN;
    xxh3_accumulate_loop(&mut acc, input, nb_blocks * block_len, secret, nb_stripes);
    xxh3_accumulate_512(
        &mut acc,
        input,
        input.len() - XXH3_STRIPE_LEN,
        secret,
        secret.len() - XXH3_STRIPE_LEN - XXH3_SECRET_LASTACC_START,
    );

    let mut result = (input.len() as u64).wrapping_mul(PRIME64_1);
    for idx in 0..4 {
        let secret_offset = XXH3_SECRET_MERGEACCS_START + idx * 16;
        let lo = acc[idx * 2] ^ read_u64_le(secret, secret_offset);
        let hi = acc[idx * 2 + 1] ^ read_u64_le(secret, secret_offset + 8);
        result = result.wrapping_add(mul128_fold64(lo, hi));
    }
    xxh3_avalanche(result)
}

/// Computes the standard 64-bit XXH3 hash (default secret, seed `0`).
fn xxh3_64(input: &[u8]) -> u64 {
    let secret: &[u8] = &XXH3_DEFAULT_SECRET;
    if input.len() <= 16 {
        xxh3_64_len_0to16(input, 0, secret)
    } else if input.len() <= 128 {
        xxh3_64_len_17to128(input, 0, secret)
    } else if input.len() <= 240 {
        xxh3_64_len_129to240(input, 0, secret)
    } else {
        xxh3_64_long(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh3_64_matches_reference_vectors() {
        let cases: &[(&[u8], u64)] = &[
            (b"", 0x2d06_8005_38d3_94c2),
            (b"a", 0xe6c6_32b6_1e96_4e1f),
            (b"hello", 0x9555_e855_5c62_dcfd),
            (b"0123456789abcdef", 0x6443_9946_d8fa_212d),
            (
                b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                0x1e84_1dae_933e_a302,
            ),
            (&[b'x'; 200], 0x50ef_124f_b1e4_de53),
            (&[b'y'; 1024], 0xc0b7_ba9d_648c_ed5d),
            (&[b'z'; 2000], 0xc38c_8a2e_28e4_2925),
        ];
        for (input, expected) in cases {
            assert_eq!(xxh3_64(input), *expected, "input len {}", input.len());
        }
    }
}
