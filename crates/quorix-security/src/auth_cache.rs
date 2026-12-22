//! `security_epoch`-keyed HMAC-SHA256 authentication cache and [`BasicAuthenticator`].
//!
//! Plaintext passwords are never stored in memory. Each cache key is computed as:
//! `HMAC-SHA256(node_key, security_epoch || ":" || username || ":" || password || ":" || stored_hash_digest)`
//! using a node-local ephemeral 256-bit key generated via `ring::rand::SystemRandom` and zeroized
//! on drop. Incrementing `security_epoch` instantly invalidates every prior cached entry.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::QuorixClock;
use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};
use zeroize::Zeroizing;

use crate::auth_pool::{AuthError, AuthThreadPool};
use crate::password::{sha256_digest, verify_dummy_password, verify_password};
use crate::rate_limit::IpAuthRateLimiter;

/// Default HMAC auth cache TTL in milliseconds (60 seconds).
pub const DEFAULT_AUTH_CACHE_TTL_MS: u64 = 60_000;

/// Default maximum number of entries stored in [`HmacAuthCache`].
pub const DEFAULT_AUTH_CACHE_MAX_ENTRIES: usize = 10_000;

/// Configuration for [`HmacAuthCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HmacAuthCacheConfig {
    /// Entry time-to-live in milliseconds.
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

/// Cached positive authentication result (contains no password or hash material).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedAuthEntry {
    /// Authenticated username.
    pub username: String,
    /// Effective role names at the cached `security_epoch`.
    pub roles: Vec<String>,
    /// The `security_epoch` under which this entry was verified.
    pub security_epoch: u64,
    /// Unix expiration timestamp in milliseconds.
    pub expires_at_ms: u64,
}

type CacheKey = [u8; 32];

struct CacheState {
    entries: HashMap<CacheKey, CachedAuthEntry>,
    order: VecDeque<CacheKey>,
}

/// Bounded, TTL-expiring, `security_epoch`-keyed HMAC-SHA256 authentication cache.
pub struct HmacAuthCache {
    clock: Arc<dyn QuorixClock>,
    config: HmacAuthCacheConfig,
    /// Raw ephemeral 256-bit key material zeroized automatically on drop.
    key_bytes: Zeroizing<[u8; 32]>,
    state: Mutex<CacheState>,
}

impl std::fmt::Debug for HmacAuthCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HmacAuthCache")
            .field("config", &self.config)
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
            config,
            key_bytes: Zeroizing::new(raw_key),
            state: Mutex::new(CacheState {
                entries: HashMap::with_capacity(initial_cap),
                order: VecDeque::with_capacity(initial_cap),
            }),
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
        let key = hmac::Key::new(hmac::HMAC_SHA256, self.key_bytes.as_ref());
        let mut ctx = hmac::Context::with_key(&key);
        ctx.update(&security_epoch.to_le_bytes());
        ctx.update(b":");
        ctx.update(&(username.len() as u64).to_le_bytes());
        ctx.update(username.as_bytes());
        ctx.update(b":");
        ctx.update(&(password.len() as u64).to_le_bytes());
        ctx.update(password.as_bytes());
        ctx.update(b":");
        ctx.update(stored_hash_digest);
        let tag = ctx.sign();
        let mut out = [0u8; 32];
        out.copy_from_slice(tag.as_ref());
        out
    }

    /// Looks up a cached entry for the given epoch and credentials.
    ///
    /// Expired entries are removed lazily and reported as a cache miss (`None`).
    #[must_use]
    pub fn get(
        &self,
        security_epoch: u64,
        username: &str,
        password: &str,
        stored_hash_digest: &[u8; 32],
    ) -> Option<CachedAuthEntry> {
        if self.config.max_entries == 0 || self.config.ttl_ms == 0 {
            return None;
        }

        let cache_key = self.derive_key(security_epoch, username, password, stored_hash_digest);
        let now_ms = self.clock.now_unix_ms();

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(entry) = guard.entries.get(&cache_key) {
            if now_ms < entry.expires_at_ms && entry.security_epoch == security_epoch {
                return Some(entry.clone());
            }
            guard.entries.remove(&cache_key);
        }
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
        if self.config.max_entries == 0 || self.config.ttl_ms == 0 {
            return;
        }

        let cache_key = self.derive_key(security_epoch, username, password, stored_hash_digest);
        let expires_at_ms = self.clock.now_unix_ms().saturating_add(self.config.ttl_ms);

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if !guard.entries.contains_key(&cache_key) && guard.entries.len() >= self.config.max_entries
        {
            while let Some(oldest) = guard.order.pop_front() {
                if guard.entries.remove(&oldest).is_some() {
                    break;
                }
            }
        }

        guard.entries.insert(
            cache_key,
            CachedAuthEntry {
                username: username.to_owned(),
                roles,
                security_epoch,
                expires_at_ms,
            },
        );
        guard.order.push_back(cache_key);
    }
}

/// Stored user record inside [`UserStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserRecord {
    /// Username identifier.
    pub username: String,
    /// Encoded password hash (BCrypt, PBKDF2-SHA256/512, or Argon2id).
    pub password_hash: String,
    /// Assigned role names.
    pub roles: Vec<String>,
    /// The `security_epoch` when this user record was last mutated.
    pub security_epoch: u64,
}

struct UserStoreInner {
    users: HashMap<String, UserRecord>,
    security_epoch: u64,
}

/// In-memory thread-safe user store whose mutations atomically advance `security_epoch`.
pub struct UserStore {
    inner: RwLock<UserStoreInner>,
}

impl std::fmt::Debug for UserStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("UserStore")
            .field("security_epoch", &guard.security_epoch)
            .field("user_count", &guard.users.len())
            .finish()
    }
}

impl Default for UserStore {
    fn default() -> Self {
        Self::new()
    }
}

impl UserStore {
    /// Creates an empty [`UserStore`] starting at `security_epoch = 1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(UserStoreInner {
                users: HashMap::new(),
                security_epoch: 1,
            }),
        }
    }

    /// Returns the current global `security_epoch`.
    #[must_use]
    pub fn current_epoch(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .security_epoch
    }

    /// Inserts or replaces a user and atomically increments `security_epoch`.
    pub fn upsert_user(
        &self,
        username: impl Into<String>,
        password_hash: impl Into<String>,
        roles: Vec<String>,
    ) -> u64 {
        let username = username.into();
        let password_hash = password_hash.into();
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.security_epoch = guard.security_epoch.saturating_add(1);
        let epoch = guard.security_epoch;
        guard.users.insert(
            username.clone(),
            UserRecord {
                username,
                password_hash,
                roles,
                security_epoch: epoch,
            },
        );
        epoch
    }

    /// Updates a user's stored password hash and atomically increments `security_epoch`.
    pub fn set_password(
        &self,
        username: &str,
        new_password_hash: impl Into<String>,
    ) -> Result<u64, AuthError> {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.users.contains_key(username) {
            return Err(AuthError::InvalidCredentials);
        }
        guard.security_epoch = guard.security_epoch.saturating_add(1);
        let epoch = guard.security_epoch;
        if let Some(record) = guard.users.get_mut(username) {
            record.password_hash = new_password_hash.into();
            record.security_epoch = epoch;
        }
        Ok(epoch)
    }

    /// Updates a user's roles and atomically increments `security_epoch`.
    pub fn update_roles(&self, username: &str, new_roles: Vec<String>) -> Result<u64, AuthError> {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.users.contains_key(username) {
            return Err(AuthError::InvalidCredentials);
        }
        guard.security_epoch = guard.security_epoch.saturating_add(1);
        let epoch = guard.security_epoch;
        if let Some(record) = guard.users.get_mut(username) {
            record.roles = new_roles;
            record.security_epoch = epoch;
        }
        Ok(epoch)
    }

    /// Looks up a user alongside the global `security_epoch` atomically under one read lock.
    #[must_use]
    pub fn snapshot_user(&self, username: &str) -> (u64, Option<UserRecord>) {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.security_epoch, guard.users.get(username).cloned())
    }
}

/// Snapshot of authentication metrics exposed by [`BasicAuthenticator::stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AuthStats {
    /// Successful O(1) hits served from [`HmacAuthCache`].
    pub cache_hits: u64,
    /// Requests that missed [`HmacAuthCache`] and fell through to the isolated pool.
    pub cache_misses: u64,
    /// Total password verifications executed inside [`AuthThreadPool`] (including dummy checks).
    pub pool_verifications: u64,
    /// Requests rejected fast-fail with [`AuthError::PoolSaturated`].
    pub pool_rejections: u64,
    /// Requests rejected in O(1) with [`AuthError::RateLimited`].
    pub rate_limited_rejections: u64,
    /// Failed authentication attempts resulting in [`AuthError::InvalidCredentials`].
    pub invalid_credentials: u64,
}

/// Authenticated user identity returned on successful [`BasicAuthenticator::authenticate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedUser {
    /// Verified username.
    pub username: String,
    /// Active role names at the verified `security_epoch`.
    pub roles: Vec<String>,
    /// Global `security_epoch` under which authentication succeeded.
    pub security_epoch: u64,
}

#[derive(Default)]
struct AtomicAuthStats {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    pool_verifications: AtomicU64,
    pool_rejections: AtomicU64,
    rate_limited_rejections: AtomicU64,
    invalid_credentials: AtomicU64,
}

/// Full HTTP Basic authentication pipeline combining:
/// 1. [`IpAuthRateLimiter`] (O(1) pre-pool lockout check)
/// 2. [`HmacAuthCache`] (O(1) `security_epoch`-keyed HMAC cache hit fast-path)
/// 3. [`AuthThreadPool`] (bounded isolated OS thread pool for BCrypt/PBKDF2/Argon2id verification)
/// 4. [`UserStore`] (atomic `security_epoch` bumps on password/role mutations)
pub struct BasicAuthenticator {
    users: Arc<UserStore>,
    rate_limiter: Arc<IpAuthRateLimiter>,
    cache: Arc<HmacAuthCache>,
    pool: Arc<AuthThreadPool>,
    stats: AtomicAuthStats,
}

impl std::fmt::Debug for BasicAuthenticator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasicAuthenticator")
            .field("stats", &self.stats())
            .finish()
    }
}

impl BasicAuthenticator {
    /// Creates a new [`BasicAuthenticator`].
    #[must_use]
    pub fn new(
        users: Arc<UserStore>,
        rate_limiter: Arc<IpAuthRateLimiter>,
        cache: Arc<HmacAuthCache>,
        pool: Arc<AuthThreadPool>,
    ) -> Self {
        Self {
            users,
            rate_limiter,
            cache,
            pool,
            stats: AtomicAuthStats::default(),
        }
    }

    /// Authenticates `(username, password)` from `client_ip` without blocking Tokio workers.
    pub async fn authenticate(
        &self,
        client_ip: IpAddr,
        username: &str,
        password: &str,
    ) -> Result<AuthenticatedUser, AuthError> {
        // Step 1: O(1) per-IP rate limit check before touching cache or CPU pool.
        if let Err(err) = self.rate_limiter.check(client_ip) {
            self.stats
                .rate_limited_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Err(err);
        }

        // Step 2: Atomic snapshot of current global security_epoch and user record.
        let (epoch, maybe_user) = self.users.snapshot_user(username);

        // Step 3: Fast-path HMAC cache lookup (never touches the auth CPU pool on hit).
        let hash_digest = maybe_user
            .as_ref()
            .map(|u| sha256_digest(u.password_hash.as_bytes()));

        if let (Some(_user), Some(digest)) = (&maybe_user, &hash_digest)
            && let Some(entry) = self.cache.get(epoch, username, password, digest)
        {
            self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(AuthenticatedUser {
                username: entry.username,
                roles: entry.roles,
                security_epoch: entry.security_epoch,
            });
        }

        self.stats.cache_misses.fetch_add(1, Ordering::Relaxed);

        // Step 4: Slow-path CPU verification on the isolated bounded auth pool.
        let pw_owned = Zeroizing::new(password.to_owned());
        let stored_hash_opt = maybe_user.as_ref().map(|u| u.password_hash.clone());
        let pool_fut = self.pool.submit(move || match stored_hash_opt {
            Some(stored_hash) => verify_password(&pw_owned, &stored_hash),
            None => Ok(verify_dummy_password(&pw_owned)),
        });

        let verify_result = match pool_fut.await {
            Ok(res) => res,
            Err(AuthError::PoolSaturated) => {
                self.stats.pool_rejections.fetch_add(1, Ordering::Relaxed);
                return Err(AuthError::PoolSaturated);
            }
            Err(err) => return Err(err),
        };

        self.stats
            .pool_verifications
            .fetch_add(1, Ordering::Relaxed);

        match verify_result {
            Ok(true) => {
                let user = maybe_user.ok_or(AuthError::InvalidCredentials)?;
                let digest = hash_digest.ok_or(AuthError::InvalidCredentials)?;

                // Only cache if security_epoch has not advanced while verifying on the worker.
                if self.users.current_epoch() == epoch {
                    self.cache
                        .insert(epoch, username, password, &digest, user.roles.clone());
                } else {
                    return Err(AuthError::InvalidCredentials);
                }

                self.rate_limiter.record_success(client_ip);
                Ok(AuthenticatedUser {
                    username: user.username,
                    roles: user.roles,
                    security_epoch: epoch,
                })
            }
            Ok(false) => {
                self.stats
                    .invalid_credentials
                    .fetch_add(1, Ordering::Relaxed);
                self.rate_limiter.record_failure(client_ip);
                Err(AuthError::InvalidCredentials)
            }
            Err(err) => {
                self.stats
                    .invalid_credentials
                    .fetch_add(1, Ordering::Relaxed);
                self.rate_limiter.record_failure(client_ip);
                Err(AuthError::Password(err))
            }
        }
    }

    /// Returns a snapshot of accumulated authentication statistics.
    #[must_use]
    pub fn stats(&self) -> AuthStats {
        AuthStats {
            cache_hits: self.stats.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.stats.cache_misses.load(Ordering::Relaxed),
            pool_verifications: self.stats.pool_verifications.load(Ordering::Relaxed),
            pool_rejections: self.stats.pool_rejections.load(Ordering::Relaxed),
            rate_limited_rejections: self.stats.rate_limited_rejections.load(Ordering::Relaxed),
            invalid_credentials: self.stats.invalid_credentials.load(Ordering::Relaxed),
        }
    }
}
