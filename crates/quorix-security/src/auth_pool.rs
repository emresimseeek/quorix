//! Bounded OS thread pool isolated from Tokio's async I/O runtime for password hashing.
//!
//! Under credential-stuffing or brute-force floods, password hash verification (BCrypt, PBKDF2,
//! Argon2id) runs strictly on these dedicated OS threads. When the bounded queue reaches
//! `max_queue_depth`, [`AuthThreadPool::submit`] fails fast with [`AuthError::PoolSaturated`]
//! (HTTP `429 Too Many Requests` / `circuit_breaking_exception`) without blocking Tokio workers.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use tokio::sync::oneshot;

use crate::password::PasswordError;

/// Default maximum number of dedicated auth worker threads.
pub const DEFAULT_AUTH_POOL_THREADS: usize = 4;

/// Default maximum bounded queue depth before fast-fail saturation.
pub const DEFAULT_AUTH_MAX_QUEUE_DEPTH: usize = 256;

/// Unified authentication error returned by the isolated pool, rate limiter, and authenticator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// The bounded `auth` worker queue is full (maps to HTTP 429 / `circuit_breaking_exception`).
    PoolSaturated,
    /// The `auth` thread pool is shutting down and cannot accept new jobs.
    PoolShutdown,
    /// The client IP exceeded its failed-attempt rate limit (maps to HTTP 429).
    RateLimited {
        /// Milliseconds until the IP lockout expires.
        retry_after_ms: u64,
    },
    /// Username or password is invalid (maps to HTTP 401).
    InvalidCredentials,
    /// Password hashing or format verification error.
    Password(PasswordError),
}

impl AuthError {
    /// Recommended HTTP status code for this error.
    #[must_use]
    pub const fn http_status_code(&self) -> u16 {
        match self {
            Self::PoolSaturated | Self::RateLimited { .. } => 429,
            Self::PoolShutdown => 503,
            Self::InvalidCredentials | Self::Password(_) => 401,
        }
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PoolSaturated => {
                f.write_str("authentication thread pool saturated (circuit_breaking_exception)")
            }
            Self::PoolShutdown => f.write_str("authentication thread pool is shutting down"),
            Self::RateLimited { retry_after_ms } => {
                write!(
                    f,
                    "too many failed authentication attempts; retry after {retry_after_ms}ms"
                )
            }
            Self::InvalidCredentials => f.write_str("invalid username or password"),
            Self::Password(err) => write!(f, "password verification error: {err}"),
        }
    }
}

impl std::error::Error for AuthError {}

impl From<PasswordError> for AuthError {
    fn from(value: PasswordError) -> Self {
        Self::Password(value)
    }
}

/// Configuration for [`AuthThreadPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthPoolConfig {
    /// Number of dedicated OS worker threads (`>= 1`).
    pub num_threads: usize,
    /// Maximum number of queued jobs waiting for a worker (`>= 0`).
    pub max_queue_depth: usize,
}

impl Default for AuthPoolConfig {
    fn default() -> Self {
        let cpus = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        Self {
            num_threads: cpus.clamp(1, DEFAULT_AUTH_POOL_THREADS),
            max_queue_depth: DEFAULT_AUTH_MAX_QUEUE_DEPTH,
        }
    }
}

type AuthJob = Box<dyn FnOnce() + Send + 'static>;

struct PoolQueue {
    jobs: VecDeque<AuthJob>,
    shutdown: bool,
}

struct PoolShared {
    queue: Mutex<PoolQueue>,
    available: Condvar,
    max_queue_depth: usize,
}

/// Bounded dedicated OS thread pool for CPU-intensive authentication verification.
///
/// Dropping the pool signals all workers to drain/exit and joins every spawned thread.
pub struct AuthThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl fmt::Debug for AuthThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthThreadPool")
            .field("num_threads", &self.num_threads)
            .field("max_queue_depth", &self.shared.max_queue_depth)
            .field("queue_len", &self.queue_len())
            .finish()
    }
}

impl AuthThreadPool {
    /// Creates and starts a new bounded [`AuthThreadPool`].
    #[must_use]
    pub fn new(config: AuthPoolConfig) -> Self {
        let num_threads = config.num_threads.max(1);
        let max_queue_depth = config.max_queue_depth;
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(PoolQueue {
                jobs: VecDeque::with_capacity(max_queue_depth.min(1024)),
                shutdown: false,
            }),
            available: Condvar::new(),
            max_queue_depth,
        });

        let mut workers = Vec::with_capacity(num_threads);
        for idx in 0..num_threads {
            let shared_ref = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("quorix-auth-{idx}"))
                .spawn(move || worker_loop(shared_ref))
                .expect("failed to spawn dedicated auth worker thread");
            workers.push(handle);
        }

        Self {
            shared,
            workers,
            num_threads,
        }
    }

    /// Returns the number of dedicated OS worker threads.
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Returns the configured maximum queue depth.
    #[must_use]
    pub fn max_queue_depth(&self) -> usize {
        self.shared.max_queue_depth
    }

    /// Returns the current number of queued jobs waiting for a worker.
    #[must_use]
    pub fn queue_len(&self) -> usize {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .len()
    }

    /// Submits a CPU-bound job to the isolated auth pool without blocking the caller thread.
    ///
    /// Enqueue and capacity checks happen synchronously before returning the future. If the
    /// bounded queue is already full, the returned future immediately resolves to
    /// [`AuthError::PoolSaturated`].
    pub fn submit<T, F>(
        &self,
        job: F,
    ) -> impl Future<Output = Result<T, AuthError>> + Send + 'static
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let enqueue_result = {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.shutdown {
                Err(AuthError::PoolShutdown)
            } else if guard.jobs.len() >= self.shared.max_queue_depth {
                Err(AuthError::PoolSaturated)
            } else {
                let (tx, rx) = oneshot::channel();
                guard.jobs.push_back(Box::new(move || {
                    let result = job();
                    let _ = tx.send(result);
                }));
                drop(guard);
                self.shared.available.notify_one();
                Ok(rx)
            }
        };

        async move {
            let rx = enqueue_result?;
            rx.await.map_err(|_| AuthError::PoolShutdown)
        }
    }
}

impl Drop for AuthThreadPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.shutdown = true;
            guard.jobs.clear();
        }
        self.shared.available.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    loop {
        let job = {
            let mut guard = shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.shutdown {
                    return;
                }
                if let Some(job) = guard.jobs.pop_front() {
                    break job;
                }
                guard = shared
                    .available
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };

        job();
    }
}
