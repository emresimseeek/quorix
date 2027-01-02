//! Crash-safe local append-only metadata WAL store backed by [`ArcSwap<ClusterState>`] and
//! pure-`std` `security_epoch` notifications.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::{self, Future};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
#[cfg(not(miri))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
#[cfg(not(miri))]
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use xxhash_rust::xxh3::Xxh3;

use crate::clock_rng::{QuorixClock, SimClock, SystemClock};
use crate::error::{QuorixError, QuorixResult};
use crate::ids::IndexUuid;

use super::state::{ApplyOutcome, ClusterState, ClusterStateDelta};
use super::{BoxFuture, MetadataStore};

const WAL_MAGIC: [u8; 4] = *b"QMWL";
const WAL_VERSION: u16 = 1;
const WAL_HEADER_LEN: usize = 20;
const MAX_WAL_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// Summary of startup replay and torn-tail truncation performed when opening a metadata WAL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WalRecoveryStats {
    /// Number of valid committed delta records replayed from disk.
    pub replayed_records: u64,
    /// Trailing incomplete or torn bytes truncated from the WAL tail.
    pub truncated_tail_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct WalRecord {
    seq: u64,
    delta: ClusterStateDelta,
}

enum WalBackend {
    Memory,
    File {
        file: File,
        path: PathBuf,
        offset: u64,
    },
}

struct EpochWaiter {
    target_epoch: u64,
    #[cfg_attr(miri, allow(dead_code))]
    deadline: Option<Instant>,
    waker: Waker,
}

struct EpochWaiterState {
    next_id: u64,
    shutdown: bool,
    waiters: BTreeMap<u64, EpochWaiter>,
}

struct EpochWaiterHub {
    state: Mutex<EpochWaiterState>,
    cv: Condvar,
}

impl EpochWaiterHub {
    fn new() -> Self {
        Self {
            state: Mutex::new(EpochWaiterState {
                next_id: 1,
                shutdown: false,
                waiters: BTreeMap::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn notify_epoch(&self, new_epoch: u64) {
        let mut to_wake = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.waiters.retain(|_, waiter| {
                if waiter.target_epoch <= new_epoch {
                    to_wake.push(waiter.waker.clone());
                    false
                } else {
                    true
                }
            });
        }
        for waker in to_wake {
            waker.wake();
        }
    }

    fn remove(&self, waiter_id: u64) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.waiters.remove(&waiter_id);
    }

    fn shutdown(&self) {
        let mut to_wake = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.shutdown = true;
            for (_, waiter) in std::mem::take(&mut guard.waiters) {
                to_wake.push(waiter.waker);
            }
            self.cv.notify_all();
        }
        for waker in to_wake {
            waker.wake();
        }
    }
}

/// Single-node [`MetadataStore`] implementation backed by lock-free
/// [`ArcSwap<ClusterState>`] and an optional append-only, XXH3-checksummed metadata WAL file.
///
/// Use [`Self::in_memory`] for unit/Miri tests without filesystem or OS clock syscalls, and
/// [`Self::open`] for durable crash-safe restart recovery.
pub struct LocalWalMetadataStore {
    state: ArcSwap<ClusterState>,
    commit_lock: Mutex<WalBackend>,
    wal_path: Option<PathBuf>,
    clock: Arc<dyn QuorixClock>,
    last_leader_contact_ms: AtomicU64,
    state_version_tx: watch::Sender<u64>,
    recovery_stats: WalRecoveryStats,
    epoch_waiters: Arc<EpochWaiterHub>,
    #[cfg(not(miri))]
    timer_started: AtomicBool,
    #[cfg(not(miri))]
    timer_thread: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for LocalWalMetadataStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.state.load();
        f.debug_struct("LocalWalMetadataStore")
            .field("cluster_name", &snapshot.cluster_name)
            .field("state_version", &snapshot.state_version)
            .field("security_epoch", &snapshot.security_epoch)
            .field("index_count", &snapshot.index_count())
            .field("wal_path", &self.wal_path)
            .field("recovery_stats", &self.recovery_stats)
            .finish()
    }
}

impl LocalWalMetadataStore {
    /// Creates an in-memory store with no WAL file and a deterministic [`SimClock`] (Miri-safe).
    #[must_use]
    pub fn in_memory(cluster_uuid: IndexUuid, cluster_name: impl Into<String>) -> Self {
        Self::in_memory_with_options(cluster_uuid, cluster_name, Arc::new(SimClock::default()))
    }

    /// Creates an in-memory store with an injected [`QuorixClock`].
    #[must_use]
    pub fn in_memory_with_options(
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        let initial = ClusterState::empty(cluster_uuid, cluster_name);
        let now_ms = clock.now_unix_ms();
        Self {
            state: ArcSwap::from_pointee(initial),
            commit_lock: Mutex::new(WalBackend::Memory),
            wal_path: None,
            clock,
            last_leader_contact_ms: AtomicU64::new(now_ms),
            state_version_tx: watch::channel(0).0,
            recovery_stats: WalRecoveryStats::default(),
            epoch_waiters: Arc::new(EpochWaiterHub::new()),
            #[cfg(not(miri))]
            timer_started: AtomicBool::new(false),
            #[cfg(not(miri))]
            timer_thread: Mutex::new(None),
        }
    }

    /// Opens or creates a crash-safe local metadata WAL file using [`SystemClock`].
    ///
    /// Newly created files are `sync_all()`ed and their parent directory is fsynced on Unix.
    /// Existing files are replayed record-by-record; incomplete trailing writes are truncated
    /// cleanly, while corruption inside an earlier committed record returns
    /// [`QuorixError::StorageCorruption`].
    pub fn open(
        wal_path: impl Into<PathBuf>,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
    ) -> QuorixResult<Self> {
        Self::open_with_options(
            wal_path,
            cluster_uuid,
            cluster_name,
            Arc::new(SystemClock::new()),
        )
    }

    /// Opens or creates a crash-safe local metadata WAL file with an explicit clock.
    pub fn open_with_options(
        wal_path: impl Into<PathBuf>,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
        clock: Arc<dyn QuorixClock>,
    ) -> QuorixResult<Self> {
        let path = wal_path.into();
        let (mut file, created) = open_or_create_wal_file(&path)?;

        let mut state = ClusterState::empty(cluster_uuid, cluster_name);
        let (offset, recovery_stats) = if created {
            crate::durability::sync_all(&file)?;
            fsync_parent_dir(&path)?;
            (0u64, WalRecoveryStats::default())
        } else {
            replay_wal(&path, &mut file, &mut state)?
        };

        let now_ms = clock.now_unix_ms();
        let state_version_tx = watch::channel(state.state_version).0;
        Ok(Self {
            state: ArcSwap::from_pointee(state),
            commit_lock: Mutex::new(WalBackend::File {
                file,
                path: path.clone(),
                offset,
            }),
            wal_path: Some(path),
            clock,
            last_leader_contact_ms: AtomicU64::new(now_ms),
            state_version_tx,
            recovery_stats,
            epoch_waiters: Arc::new(EpochWaiterHub::new()),
            #[cfg(not(miri))]
            timer_started: AtomicBool::new(false),
            #[cfg(not(miri))]
            timer_thread: Mutex::new(None),
        })
    }

    /// Returns startup WAL replay and torn-tail truncation statistics.
    #[must_use]
    pub const fn recovery_stats(&self) -> WalRecoveryStats {
        self.recovery_stats
    }

    /// Returns the backing WAL file path, or `None` for in-memory stores.
    #[must_use]
    pub fn wal_path(&self) -> Option<&Path> {
        self.wal_path.as_deref()
    }

    /// Synchronously validates, persists (if file-backed), and commits a [`ClusterStateDelta`].
    pub fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        let mut backend = self.commit_lock.lock().map_err(|_| QuorixError::Internal {
            reason: "metadata WAL commit mutex poisoned".to_owned(),
            caused_by: None,
        })?;

        let current = self.state.load_full();
        let old_epoch = current.security_epoch;
        let transition = current.apply_delta_pure(delta)?;
        if !transition.mutated {
            return Ok(transition.outcome);
        }

        if let WalBackend::File { file, path, offset } = &mut *backend {
            let record = WalRecord {
                seq: transition.next_state.state_version,
                delta: transition.canonical_delta,
            };
            let frame = encode_wal_frame(&record)?;
            let prev_offset = *offset;
            if let Err(err) = append_and_sync_frame(file, prev_offset, &frame) {
                // Roll back any partial write so in-memory state and WAL stay consistent.
                let _ = file.set_len(prev_offset);
                let _ = file.seek(SeekFrom::Start(prev_offset));
                return Err(QuorixError::Io {
                    reason: format!("failed to persist metadata WAL '{}': {err}", path.display()),
                    caused_by: None,
                });
            }
            *offset = prev_offset.saturating_add(frame.len() as u64);
        }

        let new_epoch = transition.next_state.security_epoch;
        let new_version = transition.next_state.state_version;
        self.state.store(Arc::new(transition.next_state));
        self.state_version_tx.send_replace(new_version);
        self.last_leader_contact_ms
            .store(self.clock.now_unix_ms(), Ordering::Release);

        if new_epoch > old_epoch {
            self.epoch_waiters.notify_epoch(new_epoch);
        }

        Ok(transition.outcome)
    }

    /// Atomically rewrites the WAL file replacing matching `PutCustom { kind, id, value }`
    /// payloads with `transform(value)`. Duplicate no-op frames created by scrubbing are dropped
    /// and sequence numbers stay contiguous so the rewritten file remains `WAL_VERSION = 1`.
    ///
    /// Returns the number of records whose payload changed.
    pub fn scrub_custom_records(
        &self,
        target_kind: &str,
        target_id: &str,
        mut transform: impl FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        let mut backend = self.commit_lock.lock().map_err(|_| QuorixError::Internal {
            reason: "metadata WAL commit mutex poisoned".to_owned(),
            caused_by: None,
        })?;
        let WalBackend::File { file, path, offset } = &mut *backend else {
            return Ok(0);
        };

        let mut records = read_wal_records(file, *offset)?;
        let mut changed = 0usize;
        for record in &mut records {
            if let ClusterStateDelta::PutCustom { kind, id, value } = &mut record.delta
                && kind == target_kind
                && id == target_id
                && let Some(scrubbed) = transform(value)
                && scrubbed != *value
            {
                *value = scrubbed;
                changed += 1;
            }
        }
        if changed == 0 {
            return Ok(0);
        }

        let current = self.state.load_full();
        let mut rebuilt = ClusterState::empty(current.cluster_uuid, current.cluster_name.clone());
        let tmp_path = path.with_extension("qwal.scrub.tmp");
        let mut tmp = open_new_restricted_file(&tmp_path)?;
        let mut new_offset = 0u64;
        for record in records {
            let transition = rebuilt.apply_delta_pure(record.delta)?;
            if !transition.mutated {
                continue;
            }
            let out_record = WalRecord {
                seq: transition.next_state.state_version,
                delta: transition.canonical_delta,
            };
            let frame = encode_wal_frame(&out_record)?;
            tmp.write_all(&frame)?;
            new_offset = new_offset.saturating_add(frame.len() as u64);
            rebuilt = transition.next_state;
        }
        crate::durability::sync_all(&tmp)?;
        drop(tmp);

        std::fs::rename(&tmp_path, &*path)?;
        fsync_parent_dir(path)?;
        let mut reopened = OpenOptions::new().read(true).write(true).open(&*path)?;
        #[cfg(unix)]
        restrict_wal_permissions(path, &reopened)?;
        reopened.seek(SeekFrom::Start(new_offset))?;
        *file = reopened;
        *offset = new_offset;

        let new_version = rebuilt.state_version;
        self.state.store(Arc::new(rebuilt));
        self.state_version_tx.send_replace(new_version);
        Ok(changed)
    }

    #[cfg(not(miri))]
    fn ensure_timer_started(&self) -> QuorixResult<()> {
        if self.timer_started.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut guard = self
            .timer_thread
            .lock()
            .map_err(|_| QuorixError::Internal {
                reason: "metadata epoch timer lock poisoned".to_owned(),
                caused_by: None,
            })?;
        if guard.is_none() {
            let hub = Arc::clone(&self.epoch_waiters);
            let handle = thread::Builder::new()
                .name("quorix-meta-timer".to_owned())
                .spawn(move || timer_loop(hub))
                .map_err(|err| QuorixError::Internal {
                    reason: format!("failed to spawn metadata epoch timer thread: {err}"),
                    caused_by: None,
                })?;
            *guard = Some(handle);
            self.timer_started.store(true, Ordering::Release);
        }
        Ok(())
    }

    #[cfg(miri)]
    fn ensure_timer_started(&self) -> QuorixResult<()> {
        Ok(())
    }
}

impl Drop for LocalWalMetadataStore {
    fn drop(&mut self) {
        self.epoch_waiters.shutdown();
        #[cfg(not(miri))]
        {
            let handle = self
                .timer_thread
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(handle) = handle {
                let _ = handle.join();
            }
        }
    }
}

impl MetadataStore for LocalWalMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.state.load_full()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        let now = self.clock.now_unix_ms();
        self.last_leader_contact_ms.store(now, Ordering::Release);
        now
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        let current_epoch = self.state.load().security_epoch;
        if current_epoch >= epoch {
            return Box::pin(future::ready(Ok(())));
        }
        if timeout.is_zero() {
            return Box::pin(future::ready(Err(epoch_timeout_error(
                epoch,
                current_epoch,
                timeout,
            ))));
        }

        #[cfg(not(miri))]
        let deadline = Instant::now().checked_add(timeout);
        #[cfg(miri)]
        let deadline = None;

        Box::pin(WaitForSecurityEpochFuture {
            store: self,
            target_epoch: epoch,
            timeout,
            deadline,
            waiter_id: None,
            finished: false,
        })
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        Box::pin(ApplyDeltaFuture {
            store: self,
            delta: Some(delta),
        })
    }

    fn subscribe(&self) -> watch::Receiver<u64> {
        self.state_version_tx.subscribe()
    }
}

struct ApplyDeltaFuture<'a> {
    store: &'a LocalWalMetadataStore,
    delta: Option<ClusterStateDelta>,
}

impl Future for ApplyDeltaFuture<'_> {
    type Output = QuorixResult<ApplyOutcome>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let delta = self
            .delta
            .take()
            .expect("ApplyDeltaFuture polled after completion");
        Poll::Ready(self.store.apply_delta_sync(delta))
    }
}

struct WaitForSecurityEpochFuture<'a> {
    store: &'a LocalWalMetadataStore,
    target_epoch: u64,
    timeout: Duration,
    deadline: Option<Instant>,
    waiter_id: Option<u64>,
    finished: bool,
}

impl Future for WaitForSecurityEpochFuture<'_> {
    type Output = QuorixResult<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.finished {
            return Poll::Ready(Ok(()));
        }

        let current_epoch = self.store.state.load().security_epoch;
        if current_epoch >= self.target_epoch {
            self.cleanup();
            self.finished = true;
            return Poll::Ready(Ok(()));
        }

        if self.deadline.is_some()
            && let Err(err) = self.store.ensure_timer_started()
        {
            self.cleanup();
            self.finished = true;
            return Poll::Ready(Err(err));
        }

        let mut guard = self
            .store
            .epoch_waiters
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        // Re-check under the waiter lock to prevent missed wakeups racing with notify_epoch().
        let current_epoch = self.store.state.load().security_epoch;
        if current_epoch >= self.target_epoch {
            if let Some(id) = self.waiter_id.take() {
                guard.waiters.remove(&id);
            }
            self.finished = true;
            return Poll::Ready(Ok(()));
        }

        if is_deadline_expired(self.deadline) {
            if let Some(id) = self.waiter_id.take() {
                guard.waiters.remove(&id);
            }
            self.finished = true;
            return Poll::Ready(Err(epoch_timeout_error(
                self.target_epoch,
                current_epoch,
                self.timeout,
            )));
        }

        if guard.shutdown {
            if let Some(id) = self.waiter_id.take() {
                guard.waiters.remove(&id);
            }
            self.finished = true;
            return Poll::Ready(Err(QuorixError::ServiceUnavailable {
                reason: "metadata store shut down while waiting for security_epoch".to_owned(),
            }));
        }

        let id = match self.waiter_id {
            Some(existing) => existing,
            None => {
                let assigned = guard.next_id;
                guard.next_id = guard.next_id.wrapping_add(1).max(1);
                self.waiter_id = Some(assigned);
                assigned
            }
        };
        guard.waiters.insert(
            id,
            EpochWaiter {
                target_epoch: self.target_epoch,
                deadline: self.deadline,
                waker: cx.waker().clone(),
            },
        );
        self.store.epoch_waiters.cv.notify_one();

        Poll::Pending
    }
}

impl WaitForSecurityEpochFuture<'_> {
    fn cleanup(&mut self) {
        if let Some(id) = self.waiter_id.take() {
            self.store.epoch_waiters.remove(id);
        }
    }
}

impl Drop for WaitForSecurityEpochFuture<'_> {
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[cfg(not(miri))]
fn is_deadline_expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

#[cfg(miri)]
fn is_deadline_expired(_deadline: Option<Instant>) -> bool {
    false
}

#[cfg(not(miri))]
fn timer_loop(hub: Arc<EpochWaiterHub>) {
    let mut guard = hub.state.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if guard.shutdown {
            break;
        }

        let now = Instant::now();
        let mut expired = Vec::new();
        let mut next_deadline: Option<Instant> = None;

        guard.waiters.retain(|_, waiter| {
            if let Some(deadline) = waiter.deadline {
                if deadline <= now {
                    expired.push(waiter.waker.clone());
                    return false;
                }
                next_deadline = Some(match next_deadline {
                    Some(cur) => cur.min(deadline),
                    None => deadline,
                });
            }
            true
        });

        if !expired.is_empty() {
            drop(guard);
            for waker in expired {
                waker.wake();
            }
            guard = hub.state.lock().unwrap_or_else(PoisonError::into_inner);
            continue;
        }

        guard = match next_deadline {
            Some(deadline) => {
                let wait_for = deadline.saturating_duration_since(now);
                let (g, _) = hub
                    .cv
                    .wait_timeout(guard, wait_for)
                    .unwrap_or_else(PoisonError::into_inner);
                g
            }
            None => hub.cv.wait(guard).unwrap_or_else(PoisonError::into_inner),
        };
    }
}

fn epoch_timeout_error(target_epoch: u64, current_epoch: u64, timeout: Duration) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!(
            "timed out after {timeout:?} waiting for security_epoch {target_epoch} (current: {current_epoch})"
        ),
    }
}

fn open_new_restricted_file(path: &Path) -> QuorixResult<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    Ok(opts.open(path)?)
}

fn read_wal_records(file: &mut File, valid_end: u64) -> QuorixResult<Vec<WalRecord>> {
    file.seek(SeekFrom::Start(0))?;
    let mut records = Vec::new();
    let mut offset = 0u64;
    while offset < valid_end {
        let mut header = [0u8; WAL_HEADER_LEN];
        file.read_exact(&mut header)?;
        if header[0..4] != WAL_MAGIC {
            return Err(QuorixError::StorageCorruption {
                reason: format!("invalid metadata WAL magic at offset {offset}"),
                caused_by: None,
            });
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        let flags = u16::from_le_bytes([header[6], header[7]]);
        if version != WAL_VERSION || flags != 0 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "unsupported metadata WAL header at offset {offset}: version={version}, flags={flags}"
                ),
                caused_by: None,
            });
        }
        let payload_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if payload_len as usize > MAX_WAL_RECORD_BYTES {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "metadata WAL payload_len {payload_len} at offset {offset} exceeds max {MAX_WAL_RECORD_BYTES}"
                ),
                caused_by: None,
            });
        }
        let mut payload = vec![0u8; payload_len as usize];
        file.read_exact(&mut payload)?;
        let expected_checksum = u64::from_le_bytes([
            header[12], header[13], header[14], header[15], header[16], header[17], header[18],
            header[19],
        ]);
        let actual_checksum = compute_frame_checksum(&header[0..12], &payload);
        if actual_checksum != expected_checksum {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "metadata WAL checksum mismatch at offset {offset}: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
                ),
                caused_by: None,
            });
        }
        let record: WalRecord =
            serde_json::from_slice(&payload).map_err(|err| QuorixError::StorageCorruption {
                reason: format!("corrupt metadata WAL record JSON at offset {offset}: {err}"),
                caused_by: None,
            })?;
        offset = offset
            .saturating_add(WAL_HEADER_LEN as u64)
            .saturating_add(u64::from(payload_len));
        records.push(record);
    }
    Ok(records)
}

fn open_or_create_wal_file(path: &Path) -> QuorixResult<(File, bool)> {
    let mut create = OpenOptions::new();
    create.read(true).write(true).create_new(true);
    // The WAL can hold password hashes and other secrets: keep it owner-only.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        create.mode(0o600);
    }
    match create.open(path) {
        Ok(file) => Ok((file, true)),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            let file = OpenOptions::new().read(true).write(true).open(path)?;
            #[cfg(unix)]
            restrict_wal_permissions(path, &file)?;
            Ok((file, false))
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(unix)]
fn restrict_wal_permissions(path: &Path, file: &File) -> QuorixResult<()> {
    use std::os::unix::fs::PermissionsExt;
    match file.set_permissions(std::fs::Permissions::from_mode(0o600)) {
        Ok(()) => Ok(()),
        // The file is already open read+write; under Kubernetes fsGroup or another UID owner,
        // `fchmod` fails with EPERM even though the process can legitimately read and write it.
        Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
            eprintln!(
                "level=warn component=metadata_wal event=chmod_skipped path={} mode=0600 error=\"{err}\"",
                path.display()
            );
            Ok(())
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(unix)]
fn fsync_parent_dir(path: &Path) -> QuorixResult<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    crate::durability::sync_dir(parent)?;
    Ok(())
}

#[cfg(not(unix))]
fn fsync_parent_dir(_path: &Path) -> QuorixResult<()> {
    Ok(())
}

fn compute_frame_checksum(header_prefix: &[u8], payload: &[u8]) -> u64 {
    let mut hasher = Xxh3::new();
    hasher.update(header_prefix);
    hasher.update(payload);
    hasher.digest()
}

fn encode_wal_frame(record: &WalRecord) -> QuorixResult<Vec<u8>> {
    let payload = serde_json::to_vec(record).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize metadata WAL record: {err}"),
        caused_by: None,
    })?;
    if payload.len() > MAX_WAL_RECORD_BYTES {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "metadata WAL record size {} exceeds maximum {}",
                payload.len(),
                MAX_WAL_RECORD_BYTES
            ),
        });
    }

    let payload_len = u32::try_from(payload.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: "metadata WAL record size exceeds u32::MAX".to_owned(),
    })?;

    let mut header = [0u8; WAL_HEADER_LEN];
    header[0..4].copy_from_slice(&WAL_MAGIC);
    header[4..6].copy_from_slice(&WAL_VERSION.to_le_bytes());
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..12].copy_from_slice(&payload_len.to_le_bytes());
    let checksum = compute_frame_checksum(&header[0..12], &payload);
    header[12..20].copy_from_slice(&checksum.to_le_bytes());

    let mut frame = Vec::with_capacity(WAL_HEADER_LEN + payload.len());
    frame.extend_from_slice(&header);
    frame.extend_from_slice(&payload);
    Ok(frame)
}

fn append_and_sync_frame(file: &mut File, offset: u64, frame: &[u8]) -> io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(frame)?;
    crate::durability::sync_all(file)
}

fn refused(path: &Path, why: String, behind: usize) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: format!(
            "{why}; whole records behind it: {behind}; [{}] is left as it is",
            path.display()
        ),
        caused_by: None,
    }
}

fn read_rest(file: &mut File, offset: u64) -> QuorixResult<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut rest = Vec::new();
    Read::by_ref(file)
        .take((WAL_HEADER_LEN + MAX_WAL_RECORD_BYTES) as u64)
        .read_to_end(&mut rest)?;
    Ok(rest)
}

/// The payload length of a record that could start at `at`: magic, version, flags and a length
/// that fits.
fn frame_at(bytes: &[u8], at: usize) -> Option<usize> {
    let header = bytes.get(at..at.checked_add(WAL_HEADER_LEN)?)?;
    if header[0..4] != WAL_MAGIC
        || u16::from_le_bytes([header[4], header[5]]) == 0
        || header[6..8] != [0, 0]
    {
        return None;
    }
    let length = u32::from_le_bytes(header[8..12].try_into().ok()?) as usize;
    (length <= bytes.len() - at - WAL_HEADER_LEN).then_some(length)
}

/// The length of the whole record at `at`, whose checksum matches.
fn record_at(bytes: &[u8], at: usize) -> Option<usize> {
    let length = frame_at(bytes, at)?;
    let header = &bytes[at..at + WAL_HEADER_LEN];
    let payload = &bytes[at + WAL_HEADER_LEN..at + WAL_HEADER_LEN + length];
    let stored = u64::from_le_bytes(header[12..20].try_into().ok()?);
    (compute_frame_checksum(&header[0..12], payload) == stored).then_some(WAL_HEADER_LEN + length)
}

/// The whole records that start after the first byte of `rest`. What is summed over is bounded:
/// a record is JSON and holds no header, so more than a few times the bytes means bytes made to
/// look like headers, and then nothing is cut.
fn records_behind(rest: &[u8]) -> usize {
    let mut budget = rest.len().saturating_mul(4);
    let mut found = 0;
    let mut at = 1;
    while at < rest.len() {
        let Some(length) = frame_at(rest, at) else {
            at += 1;
            continue;
        };
        let Some(left) = budget.checked_sub(WAL_HEADER_LEN + length) else {
            return found.max(1);
        };
        budget = left;
        match record_at(rest, at) {
            Some(record) => {
                found += 1;
                at += record;
            }
            None => at += 1,
        }
    }
    found
}

fn replay_wal(
    path: &Path,
    file: &mut File,
    state: &mut ClusterState,
) -> QuorixResult<(u64, WalRecoveryStats)> {
    let file_len = file.metadata()?.len();
    file.seek(SeekFrom::Start(0))?;

    let mut valid_offset = 0u64;
    let mut replayed_records = 0u64;
    // Why the bytes at `valid_offset` are no record.
    let mut broken: Option<String> = None;

    while valid_offset < file_len {
        let remaining = file_len - valid_offset;
        if remaining < WAL_HEADER_LEN as u64 {
            // Torn trailing header bytes.
            break;
        }

        let mut header = [0u8; WAL_HEADER_LEN];
        file.read_exact(&mut header)?;

        if header[0..4] != WAL_MAGIC {
            broken = Some(format!(
                "invalid metadata WAL magic at offset {valid_offset}"
            ));
            break;
        }

        let version = u16::from_le_bytes([header[4], header[5]]);
        let flags = u16::from_le_bytes([header[6], header[7]]);
        if version != WAL_VERSION || flags != 0 {
            broken = Some(format!(
                "unsupported metadata WAL header at offset {valid_offset}: version={version}, flags={flags}"
            ));
            // A whole record of a later format is no torn write: cutting it would lose what a
            // newer version wrote.
            if version > WAL_VERSION && record_at(&read_rest(file, valid_offset)?, 0).is_some() {
                return Err(refused(path, broken.take().unwrap_or_default(), 0));
            }
            break;
        }

        let payload_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if payload_len as usize > MAX_WAL_RECORD_BYTES {
            broken = Some(format!(
                "metadata WAL payload_len {payload_len} at offset {valid_offset} exceeds max {MAX_WAL_RECORD_BYTES}"
            ));
            break;
        }

        let Some(record_end) = valid_offset
            .checked_add(WAL_HEADER_LEN as u64)
            .and_then(|v| v.checked_add(u64::from(payload_len)))
        else {
            return Err(QuorixError::StorageCorruption {
                reason: format!("metadata WAL offset overflow at offset {valid_offset}"),
                caused_by: None,
            });
        };

        if record_end > file_len {
            broken = Some(format!(
                "metadata WAL record at offset {valid_offset} ends past the file"
            ));
            break;
        }

        let mut payload = vec![0u8; payload_len as usize];
        file.read_exact(&mut payload)?;

        let expected_checksum = u64::from_le_bytes([
            header[12], header[13], header[14], header[15], header[16], header[17], header[18],
            header[19],
        ]);
        let actual_checksum = compute_frame_checksum(&header[0..12], &payload);
        if actual_checksum != expected_checksum {
            broken = Some(format!(
                "metadata WAL checksum mismatch at offset {valid_offset}: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
            ));
            break;
        }

        let record: WalRecord =
            serde_json::from_slice(&payload).map_err(|err| QuorixError::StorageCorruption {
                reason: format!("corrupt metadata WAL record JSON at offset {valid_offset}: {err}"),
                caused_by: None,
            })?;

        let transition = state.apply_delta_pure(record.delta).map_err(|err| {
            QuorixError::StorageCorruption {
                reason: format!(
                    "failed to replay metadata WAL record seq {} at offset {valid_offset}: {err}",
                    record.seq
                ),
                caused_by: None,
            }
        })?;

        if !transition.mutated || record.seq != transition.next_state.state_version {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "metadata WAL sequence mismatch at offset {valid_offset}: record seq {}, expected {}",
                    record.seq, transition.next_state.state_version
                ),
                caused_by: None,
            });
        }

        *state = transition.next_state;
        valid_offset = record_end;
        replayed_records = replayed_records.saturating_add(1);
    }

    // One append is written and synced at a time, so a loss of power leaves at most the last
    // record in pieces, in any order of its sectors. A whole record further on was confirmed:
    // then what stands before it is damage, and cutting there would lose confirmed changes.
    if let Some(why) = broken {
        // More than one record can take is not the rest of one append.
        if file_len - valid_offset > (WAL_HEADER_LEN + MAX_WAL_RECORD_BYTES) as u64 {
            return Err(refused(path, why, 1));
        }
        let behind = records_behind(&read_rest(file, valid_offset)?);
        if behind > 0 {
            return Err(refused(path, why, behind));
        }
    }

    let truncated_tail_bytes = file_len.saturating_sub(valid_offset);
    if truncated_tail_bytes > 0 {
        file.set_len(valid_offset)?;
        crate::durability::sync_all(file)?;
    }
    file.seek(SeekFrom::Start(valid_offset))?;

    Ok((
        valid_offset,
        WalRecoveryStats {
            replayed_records,
            truncated_tail_bytes,
        },
    ))
}
