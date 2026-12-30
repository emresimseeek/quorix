//! Generation-keyed HMAC-SHA256 authentication cache.
//!
//! Plaintext passwords and plain hashes are never stored in memory. Each cache key is computed as:
//! `HMAC-SHA256(node_key, security_epoch || ":" || cache_gen || ":" || len(username) || username || ":" || len(password) || password || ":" || known_tag || stored_hash_digest)`
//! using a node-local ephemeral 256-bit key generated via `ring::rand::SystemRandom` and zeroized
//! on drop. Advancing `security_epoch` or `cache_gen` immediately invalidates every prior entry.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::QuorixClock;
use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};
use zeroize::Zeroizing;

/// Default HMAC auth cache TTL in milliseconds (60 seconds).
pub const DEFAULT_AUTH_CACHE_TTL_MS: u64 = 60_000;

/// Default `plugins.security.cache.ttl_minutes` value, matching OpenSearch Security 3.10.1.
pub const DEFAULT_AUTH_CACHE_TTL_MINUTES: u64 = 60;

/// Default maximum number of entries stored in [`HmacAuthCache`].
pub const DEFAULT_AUTH_CACHE_MAX_ENTRIES: usize = 10_000;

/// Configuration for [`HmacAuthCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmacAuthCacheConfig {
    /// Entry time-to-live in milliseconds (`0` disables caching).
    pub ttl_ms: u64,
    /// Maximum number of cached HMAC entries before FIFO eviction.
    pub max_entries: usize,
}

impl Default for HmacAuthCacheConfig {
    fn default() -> Self {
        Self {
            ttl_ms: DEFAULT_AUTH_CACHE_TTL_MS,
            max_entries: DEFAULT_AUTH_CACHE_MAX_ENTRIES,
        }
    }
}

/// Snapshot of [`HmacAuthCache`] occupancy and verification counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AuthCacheStats {
    /// Number of entries currently stored in the cache.
    pub size: usize,
    /// Positive cache hits served without running password hashing.
    pub hits: u64,
    /// Lookups that missed the cache.
    pub misses: u64,
    /// Entries evicted because `max_entries` was reached.
    pub evictions: u64,
    /// Password verifications executed on the slow path (including dummy checks).
    pub verifications: u64,
}

/// Cached positive authentication result (contains no password or hash material).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedAuthEntry {
    /// Authenticated username.
    pub username: String,
    /// Effective role names at the cached `security_epoch` (empty when roles are resolved fresh).
    pub roles: Vec<String>,
    /// The `security_epoch` under which this entry was verified.
    pub security_epoch: u64,
    /// Unix expiration timestamp in milliseconds.
    pub expires_at_ms: u64,
}

type CacheKey = [u8; 32];

struct CacheRecord {
    key: CacheKey,
    entry: CachedAuthEntry,
    cache_gen: u64,
    seq: u64,
}

struct CacheState {
    entries: HashMap<CacheKey, CacheRecord>,
    order: VecDeque<(CacheKey, u64)>,
    next_seq: u64,
}

/// Bounded, TTL-expiring, generation-keyed HMAC-SHA256 authentication cache.
pub struct HmacAuthCache {
    clock: Arc<dyn QuorixClock>,
    max_entries: usize,
    ttl_ms: AtomicU64,
    /// Raw ephemeral 256-bit key material zeroized automatically on drop.
    key_bytes: Zeroizing<[u8; 32]>,
    state: Mutex<CacheState>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    verifications: AtomicU64,
}

impl std::fmt::Debug for HmacAuthCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HmacAuthCache")
            .field("max_entries", &self.max_entries)
            .field("ttl_ms", &self.ttl_ms.load(Ordering::Relaxed))
            .field("len", &self.len())
            .finish()
    }
}

impl HmacAuthCache {
    /// Creates a new [`HmacAuthCache`] with a fresh ephemeral 256-bit HMAC key.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>, config: HmacAuthCacheConfig) -> Self {
        let mut raw_key = [0u8; 32];
        SystemRandom::new()
            .fill(&mut raw_key)
            .expect("system RNG failure while generating ephemeral HMAC auth cache key");

        let initial_cap = config.max_entries.min(1024);
        Self {
            clock,
            max_entries: config.max_entries,
            ttl_ms: AtomicU64::new(config.ttl_ms),
            key_bytes: Zeroizing::new(raw_key),
            state: Mutex::new(CacheState {
                entries: HashMap::with_capacity(initial_cap),
                order: VecDeque::with_capacity(initial_cap),
                next_seq: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            verifications: AtomicU64::new(0),
        }
    }

    /// Updates the cache TTL in milliseconds (`0` disables caching) and clears existing entries.
    pub fn set_ttl_ms(&self, ttl_ms: u64) {
        self.ttl_ms.store(ttl_ms, Ordering::Release);
        self.clear();
    }

    /// Monotonic timestamp in milliseconds from [`QuorixClock::monotonic_nanos`].
    #[inline]
    fn now_ms(&self) -> u64 {
        self.clock.monotonic_nanos() / 1_000_000
    }

    /// Returns the configured TTL in milliseconds.
    #[must_use]
    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms.load(Ordering::Acquire)
    }

    /// Removes every entry from the cache.
    pub fn clear(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.clear();
        guard.order.clear();
    }

    /// Increments the slow-path password verification counter.
    pub fn record_verification(&self) {
        self.verifications.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns occupancy and counter snapshots.
    #[must_use]
    pub fn cache_stats(&self) -> AuthCacheStats {
        AuthCacheStats {
            size: self.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            verifications: self.verifications.load(Ordering::Relaxed),
        }
    }

    /// Returns the number of entries currently in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Returns the current FIFO order queue length (used to assert bounded memory growth).
    #[must_use]
    pub fn queue_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .order
            .len()
    }

    /// Returns `true` if the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Computes the HMAC-SHA256 cache key bound to `security_epoch`, `username`, `password`,
    /// and the SHA-256 digest of the active stored password hash.
    #[must_use]
    pub fn derive_key(
        &self,
        security_epoch: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
    ) -> CacheKey {
        self.derive_key_for_gen(
            security_epoch,
            0,
            username,
            password,
            true,
            stored_hash_digest,
        )
    }

    /// Computes the HMAC-SHA256 cache key bound to `(security_epoch, cache_gen)`, `username`,
    /// `password`, whether the user record exists with a password hash, and the SHA-256 digest of
    /// that hash (or zeroes when `known_user` is `false`).
    #[must_use]
    pub fn derive_key_for_gen(
        &self,
        security_epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        known_user: bool,
        stored_hash_digest: &[u8; 32],
    ) -> CacheKey {
        let key = hmac::Key::new(hmac::HMAC_SHA256, self.key_bytes.as_ref());
        let mut ctx = hmac::Context::with_key(&key);
        ctx.update(&security_epoch.to_le_bytes());
        ctx.update(b":");
        ctx.update(&cache_gen.to_le_bytes());
        ctx.update(b":");
        ctx.update(&(username.len() as u64).to_le_bytes());
        ctx.update(username.as_bytes());
        ctx.update(b":");
        ctx.update(&(password.len() as u64).to_le_bytes());
        ctx.update(password.as_bytes());
        ctx.update(b":");
        ctx.update(&[u8::from(known_user)]);
        ctx.update(stored_hash_digest);
        let tag = ctx.sign();
        let mut out = [0u8; 32];
        out.copy_from_slice(tag.as_ref());
        out
    }

    /// Looks up a cached entry for the given epoch and credentials.
    #[must_use]
    pub fn get(
        &self,
        security_epoch: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
    ) -> Option<CachedAuthEntry> {
        self.get_for_gen(security_epoch, 0, username, password, stored_hash_digest)
    }

    /// Looks up a cached positive authentication record for `(security_epoch, cache_gen)`.
    #[must_use]
    pub fn get_for_gen(
        &self,
        security_epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
    ) -> Option<CachedAuthEntry> {
        let ttl_ms = self.ttl_ms.load(Ordering::Acquire);
        if self.max_entries == 0 || ttl_ms == 0 {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let cache_key = self.derive_key_for_gen(
            security_epoch,
            cache_gen,
            username,
            password,
            true,
            stored_hash_digest,
        );
        let now_ms = self.now_ms();

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(record) = guard.entries.get(&cache_key) {
            let mut diff = 0u8;
            for (&a, &b) in record.key.iter().zip(cache_key.iter()) {
                diff |= a ^ b;
            }
            let key_ok = diff == 0;
            if key_ok
                && now_ms < record.entry.expires_at_ms
                && record.entry.security_epoch == security_epoch
                && record.cache_gen == cache_gen
            {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(record.entry.clone());
            }
            guard.entries.remove(&cache_key);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Inserts a verified authentication entry into the cache.
    pub fn insert(
        &self,
        security_epoch: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
        roles: Vec<String>,
    ) {
        self.insert_for_gen(
            security_epoch,
            0,
            username,
            password,
            stored_hash_digest,
            roles,
        );
    }

    /// Inserts a verified positive authentication entry bound to `(security_epoch, cache_gen)`.
    pub fn insert_for_gen(
        &self,
        security_epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
        roles: Vec<String>,
    ) {
        let ttl_ms = self.ttl_ms.load(Ordering::Acquire);
        if self.max_entries == 0 || ttl_ms == 0 {
            return;
        }

        let cache_key = self.derive_key_for_gen(
            security_epoch,
            cache_gen,
            username,
            password,
            true,
            stored_hash_digest,
        );
        let now_ms = self.now_ms();
        let expires_at_ms = now_ms.saturating_add(ttl_ms);

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Prune stale/expired/superseded entries from the front so expired keys never accumulate
        // unboundedly or evict fresh entries.
        while let Some((front_key, front_seq)) = guard.order.front().copied() {
            let still_live = guard
                .entries
                .get(&front_key)
                .is_some_and(|rec| rec.seq == front_seq && now_ms < rec.entry.expires_at_ms);
            if still_live {
                break;
            }
            guard.order.pop_front();
            if guard
                .entries
                .get(&front_key)
                .is_some_and(|rec| rec.seq == front_seq && now_ms >= rec.entry.expires_at_ms)
            {
                guard.entries.remove(&front_key);
            }
        }

        let is_new = !guard.entries.contains_key(&cache_key);
        if is_new && guard.entries.len() >= self.max_entries {
            while let Some((oldest_key, oldest_seq)) = guard.order.pop_front() {
                let matches = guard
                    .entries
                    .get(&oldest_key)
                    .is_some_and(|rec| rec.seq == oldest_seq);
                if !matches {
                    continue;
                }
                if let Some(removed) = guard.entries.remove(&oldest_key)
                    && now_ms < removed.entry.expires_at_ms
                {
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }

        let seq = {
            guard.next_seq = guard.next_seq.wrapping_add(1);
            guard.next_seq
        };

        guard.entries.insert(
            cache_key,
            CacheRecord {
                key: cache_key,
                entry: CachedAuthEntry {
                    username: username.to_owned(),
                    roles,
                    security_epoch,
                    expires_at_ms,
                },
                cache_gen,
                seq,
            },
        );
        guard.order.push_back((cache_key, seq));

        // Compact stale/superseded/expired queue entries whenever the queue grows to 2x limit.
        let compact_threshold = self.max_entries.saturating_mul(2);
        if guard.order.len() >= compact_threshold {
            let mut kept = VecDeque::with_capacity(self.max_entries.min(guard.order.len()));
            while let Some((k, s)) = guard.order.pop_front() {
                let live = guard
                    .entries
                    .get(&k)
                    .is_some_and(|rec| rec.seq == s && now_ms < rec.entry.expires_at_ms);
                if live {
                    kept.push_back((k, s));
                }
            }
            guard.order = kept;
        }
    }
}
