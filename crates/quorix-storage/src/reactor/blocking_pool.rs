#![allow(unsafe_code)]

//! Isolated blocking `pread`/`pwrite` thread-pool backend implementing [`StorageIo`] and
//! [`RandomReadWrite`] for Unix platforms.
//!
//! Serves two roles behind the exact same [`AlignedBuf`] ownership contract as Linux `io_uring`:
//! - **Linux `seccomp` fallback:** `O_DIRECT` (gracefully downgraded to buffered on `EINVAL` /
//!   `ENOTSUP` filesystems such as `tmpfs`) + `pread`/`pwrite` + `fdatasync` + `fsync(dir)`.
//! - **macOS `arm64` native backend:** `fcntl(F_NOCACHE, 1)` + `ftruncate` + `pread`/`pwrite` +
//!   `fcntl(F_FULLFSYNC)` for both durable file flushes and directory syncs.
//!
//! Worker threads retain exclusive ownership of each [`AlignedBuf`] and `Arc<OwnedFd>` until
//! the blocking syscall returns. If a caller `Future` drops mid-flight, `oneshot::Sender::send`
//! fails after syscall completion and the buffer is immediately returned to its pool and counted
//! in [`ReactorStats::orphan_reclaimed`] (zero UAF, zero leaked buffers).

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use quorix_common::{QuorixError, QuorixResult};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, oneshot};

use super::{ReactorConfig, ReactorStats, io_error_to_quorix, io_error_with_context};
use crate::aligned_buf::{AlignedBuf, PAGE_SIZE};
use crate::mmap_slice::{FileAdvice, MmapSlice, advise_raw_fd};
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};

/// Maximum chunk size (1 MiB) reused when preallocating zero-filled files.
const PREALLOC_CHUNK_BYTES: usize = 1024 * 1024;

type IoBufResult = (QuorixResult<usize>, AlignedBuf);
type BatchResults = Vec<IoBufResult>;

/// Unix blocking `pread`/`pwrite` [`StorageIo`] implementation running on isolated OS threads.
#[derive(Clone)]
pub struct BlockingStorageIo {
    inner: Arc<BlockingPoolInner>,
}

impl std::fmt::Debug for BlockingStorageIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockingStorageIo")
            .field("config", &self.inner.config)
            .field("stats", &self.inner.stats.snapshot())
            .finish()
    }
}

impl BlockingStorageIo {
    /// Spawns `config.worker_count` isolated blocking I/O worker threads.
    pub fn new(config: ReactorConfig) -> QuorixResult<Self> {
        let config = config.normalized();
        let inner = BlockingPoolInner::spawn(config)
            .map_err(|err| io_error_with_context("blocking storage pool init", err))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Returns the normalized [`ReactorConfig`] active on this storage backend.
    #[must_use]
    pub fn config(&self) -> ReactorConfig {
        self.inner.config
    }

    /// Returns the shared telemetry counters across all worker threads.
    #[must_use]
    pub fn stats(&self) -> &Arc<ReactorStats> {
        &self.inner.stats
    }

    /// Waits asynchronously until every queued and in-flight command (including orphaned
    /// buffers awaiting post-syscall reclamation) has completed.
    pub async fn wait_idle(&self) {
        self.inner.wait_idle().await;
    }

    /// Gracefully drains all already-queued operations and joins all worker threads.
    ///
    /// Safe to call multiple times; also invoked automatically when the last handle drops.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl StorageIo for BlockingStorageIo {
    type File = BlockingFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let path_owned = path.to_path_buf();
        let (fd, direct_io) =
            tokio::task::spawn_blocking(move || open_platform_file(&path_owned, flags, true))
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("open_direct worker panicked: {err}"),
                    caused_by: None,
                })?
                .map_err(|err| {
                    io_error_with_context(format!("open_direct '{}'", path.display()), err)
                })?;
        Ok(BlockingFile {
            fd: Arc::new(fd),
            direct_io,
            pool: Arc::clone(&self.inner),
        })
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let path_owned = path.to_path_buf();
        let (fd, direct_io) =
            tokio::task::spawn_blocking(move || open_platform_file(&path_owned, flags, false))
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("open_buffered worker panicked: {err}"),
                    caused_by: None,
                })?
                .map_err(|err| {
                    io_error_with_context(format!("open_buffered '{}'", path.display()), err)
                })?;
        Ok(BlockingFile {
            fd: Arc::new(fd),
            direct_io,
            pool: Arc::clone(&self.inner),
        })
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        let path_owned = path.to_path_buf();
        tokio::task::spawn_blocking(move || MmapSlice::map_read_only(&path_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("mmap_read_only worker panicked: {err}"),
                caused_by: None,
            })?
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        let mut buf = AlignedBuf::new_unpooled(PREALLOC_CHUNK_BYTES);
        let mut offset = 0u64;
        while offset < len {
            let remaining = (len - offset) as usize;
            let raw_len = remaining.min(PREALLOC_CHUNK_BYTES);
            let write_len = if file.direct_io {
                raw_len.next_multiple_of(PAGE_SIZE)
            } else {
                raw_len
            };
            buf.zero_all();
            buf.set_len(write_len);
            let (res, returned) = file.write_at(offset, buf, SyncMode::None).await;
            buf = returned;
            let written = res?;
            if written != write_len {
                return Err(QuorixError::Io {
                    reason: format!(
                        "short preallocate_zeroed write: expected {write_len}, wrote {written}"
                    ),
                    caused_by: None,
                });
            }
            offset += raw_len as u64;
        }
        drop(buf);

        let fd = Arc::clone(&file.fd);
        tokio::task::spawn_blocking(move || fd_truncate(&fd, len))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("preallocate_zeroed ftruncate worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context("preallocate_zeroed ftruncate", err))?;

        file.fsync().await
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        self.inner.fsync_dir(dir.to_path_buf()).await
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        let from_owned = from.to_path_buf();
        let to_owned = to.to_path_buf();
        tokio::task::spawn_blocking(move || std::fs::rename(&from_owned, &to_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("atomic_rename worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| {
                io_error_with_context(
                    format!("rename '{}' -> '{}'", from.display(), to.display()),
                    err,
                )
            })
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        let dir_owned = dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> io::Result<Vec<PathBuf>> {
            let mut entries = Vec::new();
            for entry in std::fs::read_dir(&dir_owned)? {
                entries.push(entry?.path());
            }
            entries.sort();
            Ok(entries)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("read_dir worker panicked: {err}"),
            caused_by: None,
        })?
        .map_err(|err| io_error_with_context(format!("read_dir '{}'", dir.display()), err))
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        let path_owned = path.to_path_buf();
        tokio::task::spawn_blocking(move || std::fs::remove_file(&path_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("remove_file worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context(format!("remove_file '{}'", path.display()), err))
    }
}

/// Cloneable file handle issued by [`BlockingStorageIo`].
#[derive(Clone)]
pub struct BlockingFile {
    fd: Arc<OwnedFd>,
    direct_io: bool,
    pool: Arc<BlockingPoolInner>,
}

impl std::fmt::Debug for BlockingFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockingFile")
            .field("fd", &self.fd.as_raw_fd())
            .field("direct_io", &self.direct_io)
            .finish()
    }
}

impl BlockingFile {
    /// Returns `true` if `O_DIRECT` (Linux) or `F_NOCACHE` (macOS) is active on this descriptor.
    #[must_use]
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    /// Returns the raw file descriptor owned by this handle.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl RandomReadWrite for BlockingFile {
    async fn read_at(&self, offset: u64, len: usize, mut buf: AlignedBuf) -> IoBufResult {
        if len > buf.cap() {
            buf.clear();
            return (
                Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "read len ({len}) exceeds AlignedBuf capacity ({})",
                        buf.cap()
                    ),
                }),
                buf,
            );
        }
        if len == 0 {
            buf.clear();
            return (Ok(0), buf);
        }
        self.pool
            .read_at(Arc::clone(&self.fd), offset, len, buf)
            .await
    }

    async fn read_batch(&self, ops: Vec<(u64, usize, AlignedBuf)>) -> BatchResults {
        if ops.is_empty() {
            return Vec::new();
        }
        let chunk_limit = self.pool.config.max_inflight_per_reactor;
        if ops.len() <= chunk_limit {
            return self.pool.read_batch(Arc::clone(&self.fd), ops).await;
        }

        let mut results = Vec::with_capacity(ops.len());
        let mut iter = ops.into_iter();
        loop {
            let chunk: Vec<(u64, usize, AlignedBuf)> = iter.by_ref().take(chunk_limit).collect();
            if chunk.is_empty() {
                break;
            }
            results.extend(self.pool.read_batch(Arc::clone(&self.fd), chunk).await);
        }
        results
    }

    async fn write_at(&self, offset: u64, buf: AlignedBuf, sync: SyncMode) -> IoBufResult {
        if buf.is_empty() {
            return match sync {
                SyncMode::None => (Ok(0), buf),
                SyncMode::Dsync => match self.fsync().await {
                    Ok(()) => (Ok(0), buf),
                    Err(err) => (Err(err), buf),
                },
            };
        }
        self.pool
            .write_at(Arc::clone(&self.fd), offset, buf, sync)
            .await
    }

    async fn fsync(&self) -> QuorixResult<()> {
        self.pool.sync_file(Arc::clone(&self.fd)).await
    }

    async fn len(&self) -> QuorixResult<u64> {
        let fd = Arc::clone(&self.fd);
        tokio::task::spawn_blocking(move || fd_len(&fd))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("len fstat worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context("fstat", err))
    }

    fn advise_read(&self, advice: FileAdvice, offset: u64, len: u64) -> QuorixResult<()> {
        if self.direct_io {
            return Ok(());
        }
        advise_raw_fd(self.fd.as_raw_fd(), advice, offset, len)
            .map_err(|err| io_error_with_context("advise_read", err))
    }
}

// ============================================================================
// Worker Pool Coordination & Orphan-Safe Dispatch
// ============================================================================

struct QueueState {
    /// Non-Dsync operations (reads, batch reads, unsynced writes, `fsync`, `fsync_dir`).
    other_items: VecDeque<WorkItem>,
    /// Durable `write_at(..., SyncMode::Dsync)` operations, bounded below `worker_count` when
    /// `worker_count >= 4` so at least one worker remains available for non-Dsync work.
    dsync_items: VecDeque<WorkItem>,
    active_dsyncs: usize,
    max_dsyncs: usize,
    closed: bool,
}

impl QueueState {
    fn new(capacity: usize, worker_count: usize) -> Self {
        Self {
            other_items: VecDeque::with_capacity(capacity.min(256)),
            dsync_items: VecDeque::with_capacity(capacity),
            active_dsyncs: 0,
            max_dsyncs: max_concurrent_dsyncs(worker_count),
            closed: false,
        }
    }

    fn is_empty(&self) -> bool {
        self.other_items.is_empty() && self.dsync_items.is_empty()
    }

    fn push(&mut self, item: WorkItem) -> bool {
        if is_dsync_write(&item) {
            self.dsync_items.push_back(item);
            self.active_dsyncs < self.max_dsyncs
        } else {
            self.other_items.push_back(item);
            true
        }
    }

    fn pop_next(&mut self) -> Option<(WorkItem, bool)> {
        if let Some(item) = self.other_items.pop_front() {
            return Some((item, false));
        }
        if self.active_dsyncs < self.max_dsyncs
            && let Some(item) = self.dsync_items.pop_front()
        {
            self.active_dsyncs += 1;
            return Some((item, true));
        }
        None
    }
}

const fn max_concurrent_dsyncs(worker_count: usize) -> usize {
    if worker_count >= 4 {
        worker_count - 1
    } else if worker_count == 0 {
        1
    } else {
        worker_count
    }
}

const fn is_dsync_write(item: &WorkItem) -> bool {
    matches!(
        item,
        WorkItem::Write {
            sync: SyncMode::Dsync,
            ..
        }
    )
}

struct BatchState {
    fd: Arc<OwnedFd>,
    remaining: AtomicUsize,
    results: Mutex<Vec<Option<IoBufResult>>>,
    tx: Mutex<Option<oneshot::Sender<BatchResults>>>,
    permit: Mutex<Option<OwnedSemaphorePermit>>,
}

enum WorkItem {
    Read {
        fd: Arc<OwnedFd>,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
        tx: oneshot::Sender<IoBufResult>,
        permit: OwnedSemaphorePermit,
    },
    BatchRead {
        offset: u64,
        len: usize,
        buf: AlignedBuf,
        idx: usize,
        batch: Arc<BatchState>,
    },
    Write {
        fd: Arc<OwnedFd>,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
        tx: oneshot::Sender<IoBufResult>,
        permit: OwnedSemaphorePermit,
    },
    SyncFile {
        fd: Arc<OwnedFd>,
        tx: oneshot::Sender<QuorixResult<()>>,
        permit: OwnedSemaphorePermit,
    },
    FsyncDir {
        dir_path: PathBuf,
        tx: oneshot::Sender<QuorixResult<()>>,
        permit: OwnedSemaphorePermit,
    },
}

struct BlockingPoolInner {
    config: ReactorConfig,
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    sem: Arc<Semaphore>,
    pending_commands: Arc<AtomicUsize>,
    idle_notify: Arc<Notify>,
    stats: Arc<ReactorStats>,
    inflight: Arc<AtomicUsize>,
    shutdown_flag: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl BlockingPoolInner {
    fn spawn(config: ReactorConfig) -> io::Result<Self> {
        let queue = Arc::new((
            Mutex::new(QueueState::new(
                config.max_inflight_per_reactor,
                config.worker_count,
            )),
            Condvar::new(),
        ));
        let pending_commands = Arc::new(AtomicUsize::new(0));
        let idle_notify = Arc::new(Notify::new());
        let stats = Arc::new(ReactorStats::new());
        let inflight = stats.inflight_counter();
        let mut handles = Vec::with_capacity(config.worker_count);

        for idx in 0..config.worker_count {
            let q = Arc::clone(&queue);
            let pending = Arc::clone(&pending_commands);
            let notify = Arc::clone(&idle_notify);
            let st = Arc::clone(&stats);
            let inf = Arc::clone(&inflight);
            let name = format!("{}-{idx}", worker_thread_prefix());
            let spawn_res = std::thread::Builder::new()
                .name(name)
                .spawn(move || worker_loop(q, pending, notify, st, inf));
            match spawn_res {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    // Cleanly close the queue and join any threads already spawned before returning.
                    {
                        let (lock, cv) = &*queue;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.closed = true;
                        cv.notify_all();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            config,
            queue,
            sem: Arc::new(Semaphore::new(config.max_inflight_per_reactor)),
            pending_commands,
            idle_notify,
            stats,
            inflight,
            shutdown_flag: AtomicBool::new(false),
            workers: Mutex::new(handles),
        })
    }

    fn enqueue_single(&self, item: WorkItem) -> Result<(), WorkItem> {
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Err(item);
        }
        self.stats.record_submission(1);
        self.inflight.fetch_add(1, Ordering::AcqRel);
        self.pending_commands.fetch_add(1, Ordering::SeqCst);
        if guard.push(item) {
            cv.notify_one();
        }
        Ok(())
    }

    fn enqueue_batch(&self, items: Vec<WorkItem>, valid_ops: usize) -> Result<(), Vec<WorkItem>> {
        let count = items.len();
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Err(items);
        }
        self.stats.record_submission(count as u64);
        if valid_ops > 0 {
            self.stats.record_batch_submission();
        }
        self.inflight.fetch_add(count, Ordering::AcqRel);
        self.pending_commands.fetch_add(1, Ordering::SeqCst);
        guard.other_items.extend(items);
        cv.notify_all();
        Ok(())
    }

    async fn read_at(
        &self,
        fd: Arc<OwnedFd>,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
    ) -> IoBufResult {
        let Ok(permit) = Arc::clone(&self.sem).acquire_owned().await else {
            return (Err(pool_closed_error()), buf);
        };
        let (tx, rx) = oneshot::channel();
        if let Err(WorkItem::Read { buf, .. }) = self.enqueue_single(WorkItem::Read {
            fd,
            offset,
            len,
            buf,
            tx,
            permit,
        }) {
            return (Err(pool_closed_error()), buf);
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(pool_exited_error()),
                AlignedBuf::new_unpooled(PAGE_SIZE),
            )
        })
    }

    async fn read_batch(
        &self,
        fd: Arc<OwnedFd>,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> BatchResults {
        let count = ops.len();
        let permit_count = u32::try_from(count).expect("batch size bounded by pool capacity");
        let Ok(permit) = Arc::clone(&self.sem).acquire_many_owned(permit_count).await else {
            return ops
                .into_iter()
                .map(|(_, _, buf)| (Err(pool_closed_error()), buf))
                .collect();
        };

        let valid_ops = ops
            .iter()
            .filter(|(_, len, buf)| *len > 0 && *len <= buf.cap())
            .count();

        let (tx, rx) = oneshot::channel();
        let mut results = Vec::with_capacity(count);
        results.resize_with(count, || None);

        let batch = Arc::new(BatchState {
            fd,
            remaining: AtomicUsize::new(count),
            results: Mutex::new(results),
            tx: Mutex::new(Some(tx)),
            permit: Mutex::new(Some(permit)),
        });

        let work_items: Vec<WorkItem> = ops
            .into_iter()
            .enumerate()
            .map(|(idx, (offset, len, buf))| WorkItem::BatchRead {
                offset,
                len,
                buf,
                idx,
                batch: Arc::clone(&batch),
            })
            .collect();

        if let Err(rejected) = self.enqueue_batch(work_items, valid_ops) {
            return rejected
                .into_iter()
                .map(|item| match item {
                    WorkItem::BatchRead { buf, .. } => (Err(pool_closed_error()), buf),
                    _ => unreachable!("enqueue_batch only receives BatchRead items"),
                })
                .collect();
        }

        rx.await.unwrap_or_default()
    }

    async fn write_at(
        &self,
        fd: Arc<OwnedFd>,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> IoBufResult {
        let Ok(permit) = Arc::clone(&self.sem).acquire_owned().await else {
            return (Err(pool_closed_error()), buf);
        };
        let (tx, rx) = oneshot::channel();
        if let Err(WorkItem::Write { buf, .. }) = self.enqueue_single(WorkItem::Write {
            fd,
            offset,
            buf,
            sync,
            tx,
            permit,
        }) {
            return (Err(pool_closed_error()), buf);
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(pool_exited_error()),
                AlignedBuf::new_unpooled(PAGE_SIZE),
            )
        })
    }

    async fn sync_file(&self, fd: Arc<OwnedFd>) -> QuorixResult<()> {
        let permit = Arc::clone(&self.sem)
            .acquire_owned()
            .await
            .map_err(|_| pool_closed_error())?;
        let (tx, rx) = oneshot::channel();
        if self
            .enqueue_single(WorkItem::SyncFile { fd, tx, permit })
            .is_err()
        {
            return Err(pool_closed_error());
        }
        rx.await.map_err(|_| pool_exited_error())?
    }

    async fn fsync_dir(&self, dir_path: PathBuf) -> QuorixResult<()> {
        let permit = Arc::clone(&self.sem)
            .acquire_owned()
            .await
            .map_err(|_| pool_closed_error())?;
        let (tx, rx) = oneshot::channel();
        if self
            .enqueue_single(WorkItem::FsyncDir {
                dir_path,
                tx,
                permit,
            })
            .is_err()
        {
            return Err(pool_closed_error());
        }
        rx.await.map_err(|_| pool_exited_error())?
    }

    async fn wait_idle(&self) {
        loop {
            let notified = self.idle_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.pending_commands.load(Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }

    fn shutdown(&self) {
        if self.shutdown_flag.swap(true, Ordering::SeqCst) {
            return;
        }
        self.sem.close();
        {
            let (lock, cv) = &*self.queue;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            cv.notify_all();
        }
        let handles = {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for BlockingPoolInner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    pending_commands: Arc<AtomicUsize>,
    idle_notify: Arc<Notify>,
    stats: Arc<ReactorStats>,
    inflight: Arc<AtomicUsize>,
) {
    let mut prev_was_dsync = false;
    loop {
        let item = {
            let (lock, cv) = &*queue;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if prev_was_dsync {
                guard.active_dsyncs = guard.active_dsyncs.saturating_sub(1);
                prev_was_dsync = false;
            }
            loop {
                if let Some((item, is_dsync)) = guard.pop_next() {
                    if prev_was_dsync && !is_dsync && !guard.dsync_items.is_empty() {
                        cv.notify_one();
                    }
                    prev_was_dsync = is_dsync;
                    break item;
                }
                if guard.closed && guard.is_empty() {
                    // Wake peers that may still be waiting on the dsync concurrency cap.
                    cv.notify_all();
                    return;
                }
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };

        match item {
            WorkItem::Read {
                fd,
                offset,
                len,
                mut buf,
                tx,
                permit,
            } => {
                let res = pread_buf(&fd, offset, &mut buf, len).map_err(io_error_to_quorix);
                stats.record_completion(1);
                if let Err(unsent) = tx.send((res, buf)) {
                    // Return the buffer strictly after the `pread` syscall completed.
                    drop(unsent);
                    stats.record_orphan_reclaimed(1);
                }
                drop(permit);
                inflight.fetch_sub(1, Ordering::AcqRel);
                decrement_pending(&pending_commands, &idle_notify);
            }
            WorkItem::BatchRead {
                offset,
                len,
                mut buf,
                idx,
                batch,
            } => {
                let res = if len > buf.cap() {
                    buf.clear();
                    Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "read len ({len}) exceeds AlignedBuf capacity ({})",
                            buf.cap()
                        ),
                    })
                } else if len == 0 {
                    buf.clear();
                    Ok(0)
                } else {
                    pread_buf(&batch.fd, offset, &mut buf, len).map_err(io_error_to_quorix)
                };

                {
                    let mut guard = batch.results.lock().unwrap_or_else(|e| e.into_inner());
                    guard[idx] = Some((res, buf));
                }

                stats.record_completion(1);
                inflight.fetch_sub(1, Ordering::AcqRel);

                if batch.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let collected: BatchResults = {
                        let mut guard = batch.results.lock().unwrap_or_else(|e| e.into_inner());
                        guard
                            .drain(..)
                            .map(|slot| slot.expect("batch slot populated"))
                            .collect()
                    };
                    let maybe_tx = batch.tx.lock().unwrap_or_else(|e| e.into_inner()).take();
                    let permit = batch
                        .permit
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    if let Some(tx) = maybe_tx
                        && let Err(unsent) = tx.send(collected)
                    {
                        let n = unsent.len() as u64;
                        drop(unsent);
                        stats.record_orphan_reclaimed(n);
                    }
                    drop(permit);
                    decrement_pending(&pending_commands, &idle_notify);
                }
            }
            WorkItem::Write {
                fd,
                offset,
                buf,
                sync,
                tx,
                permit,
            } => {
                let res =
                    pwrite_and_maybe_sync(&fd, offset, &buf, sync).map_err(io_error_to_quorix);
                stats.record_completion(1);
                if let Err(unsent) = tx.send((res, buf)) {
                    // Return the buffer strictly after the `pwrite` (and optional sync) returned.
                    drop(unsent);
                    stats.record_orphan_reclaimed(1);
                }
                drop(permit);
                inflight.fetch_sub(1, Ordering::AcqRel);
                decrement_pending(&pending_commands, &idle_notify);
            }
            WorkItem::SyncFile { fd, tx, permit } => {
                let res = sync_file_fd(fd.as_raw_fd()).map_err(io_error_to_quorix);
                stats.record_completion(1);
                let _ = tx.send(res);
                drop(permit);
                inflight.fetch_sub(1, Ordering::AcqRel);
                decrement_pending(&pending_commands, &idle_notify);
            }
            WorkItem::FsyncDir {
                dir_path,
                tx,
                permit,
            } => {
                let res = fsync_dir_sync(&dir_path).map_err(|err| {
                    io_error_with_context(format!("fsync_dir '{}'", dir_path.display()), err)
                });
                stats.record_completion(1);
                let _ = tx.send(res);
                drop(permit);
                inflight.fetch_sub(1, Ordering::AcqRel);
                decrement_pending(&pending_commands, &idle_notify);
            }
        }
    }
}

fn decrement_pending(pending: &AtomicUsize, idle_notify: &Notify) {
    if pending.fetch_sub(1, Ordering::SeqCst) == 1 {
        idle_notify.notify_waiters();
    }
}

fn worker_thread_prefix() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "quorix-macos-io"
    }
    #[cfg(target_os = "linux")]
    {
        "quorix-linux-fallback"
    }
    #[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
    {
        "quorix-blocking-io"
    }
}

fn pool_closed_error() -> QuorixError {
    QuorixError::Io {
        reason: "blocking storage pool is closed".to_owned(),
        caused_by: None,
    }
}

fn pool_exited_error() -> QuorixError {
    QuorixError::Io {
        reason: "blocking storage worker exited unexpectedly".to_owned(),
        caused_by: None,
    }
}

// ============================================================================
// Unix Syscall Helpers (at most ONE unsafe op per unsafe block)
// ============================================================================

#[cfg(target_os = "linux")]
fn open_platform_file(
    path: &Path,
    flags: OpenFlags,
    request_direct: bool,
) -> io::Result<(OwnedFd, bool)> {
    use std::os::unix::fs::OpenOptionsExt;

    let try_open = |open_flags: OpenFlags, direct: bool| -> io::Result<std::fs::File> {
        let mut opts = open_flags.to_std_open_options();
        if direct {
            opts.custom_flags(libc::O_DIRECT);
        }
        opts.open(path)
    };

    match try_open(flags, request_direct) {
        Ok(file) => Ok((OwnedFd::from(file), request_direct)),
        Err(err)
            if request_direct
                && matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) =>
        {
            match try_open(flags, false) {
                Ok(file) => Ok((OwnedFd::from(file), false)),
                // On Linux tmpfs, `O_CREAT | O_EXCL | O_DIRECT` may create the dentry inside VFS
                // `lookup_open` before `open_check_o_direct()` fails with `EINVAL`. If retrying
                // with `create_new` hits `AlreadyExists`, reopen the newly created file directly.
                Err(retry_err)
                    if flags.create_new && retry_err.kind() == io::ErrorKind::AlreadyExists =>
                {
                    let reopen_flags = flags.with_create_new(false).with_create(false);
                    let file = try_open(reopen_flags, false)?;
                    Ok((OwnedFd::from(file), false))
                }
                Err(retry_err) => Err(retry_err),
            }
        }
        Err(err) => Err(err),
    }
}

#[cfg(target_os = "macos")]
fn open_platform_file(
    path: &Path,
    flags: OpenFlags,
    request_direct: bool,
) -> io::Result<(OwnedFd, bool)> {
    let file = flags.to_std_open_options().open(path)?;
    let mut direct_io = false;
    if request_direct {
        let raw_fd = file.as_raw_fd();
        // SAFETY: `raw_fd` is a valid open descriptor owned by `file` for the duration of this
        // call, and `F_NOCACHE` accepts an `int` argument `1`.
        let rc = unsafe { libc::fcntl(raw_fd, libc::F_NOCACHE, 1) };
        if rc == -1 {
            let err = io::Error::last_os_error();
            if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) {
                direct_io = false;
            } else {
                return Err(err);
            }
        } else {
            direct_io = true;
        }
    }
    Ok((OwnedFd::from(file), direct_io))
}

#[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
fn open_platform_file(
    path: &Path,
    flags: OpenFlags,
    _request_direct: bool,
) -> io::Result<(OwnedFd, bool)> {
    let file = flags.to_std_open_options().open(path)?;
    Ok((OwnedFd::from(file), false))
}

#[cfg(target_os = "linux")]
fn sync_file_fd(fd: RawFd) -> io::Result<()> {
    loop {
        // SAFETY: `fd` is a valid open file descriptor kept alive by `Arc<OwnedFd>`.
        let rc = unsafe { libc::fdatasync(fd) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
}

#[cfg(target_os = "linux")]
fn fsync_dir_sync(dir_path: &Path) -> io::Result<()> {
    let dir_file = OpenOptions::new().read(true).open(dir_path)?;
    posix_fsync_fd(dir_file.as_raw_fd())
}

#[cfg(target_os = "macos")]
fn try_f_fullfsync_only(fd: RawFd) -> io::Result<()> {
    loop {
        // SAFETY: `fd` is a valid open file or directory descriptor kept alive by the caller.
        let rc = unsafe { libc::fcntl(fd, libc::F_FULLFSYNC) };
        if rc != -1 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
}

#[cfg(target_os = "macos")]
fn full_fsync_macos(fd: RawFd) -> io::Result<()> {
    match try_f_fullfsync_only(fd) {
        Ok(()) => Ok(()),
        // Synthetic or non-local filesystems may reject `F_FULLFSYNC` with `ENOTSUP`, `EINVAL`,
        // or `ENOTTY`; fall back to POSIX `fsync(2)` only in that case. Local APFS succeeds directly.
        Err(err)
            if matches!(
                err.raw_os_error(),
                Some(libc::ENOTSUP | libc::EINVAL | libc::ENOTTY)
            ) =>
        {
            posix_fsync_fd(fd)
        }
        Err(err) => Err(err),
    }
}

#[cfg(target_os = "macos")]
fn sync_file_fd(fd: RawFd) -> io::Result<()> {
    full_fsync_macos(fd)
}

#[cfg(target_os = "macos")]
fn fsync_dir_sync(dir_path: &Path) -> io::Result<()> {
    let dir_file = OpenOptions::new().read(true).open(dir_path)?;
    full_fsync_macos(dir_file.as_raw_fd())
}

#[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
fn sync_file_fd(fd: RawFd) -> io::Result<()> {
    posix_fsync_fd(fd)
}

#[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
fn fsync_dir_sync(dir_path: &Path) -> io::Result<()> {
    let dir_file = OpenOptions::new().read(true).open(dir_path)?;
    posix_fsync_fd(dir_file.as_raw_fd())
}

fn posix_fsync_fd(fd: RawFd) -> io::Result<()> {
    loop {
        // SAFETY: `fd` is a valid open file or directory descriptor kept alive by the caller.
        let rc = unsafe { libc::fsync(fd) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
}

fn pread_buf(fd: &OwnedFd, offset: u64, buf: &mut AlignedBuf, len: usize) -> io::Result<usize> {
    let off: libc::off_t = offset
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflows off_t"))?;
    let raw_fd = fd.as_raw_fd();
    let dst_ptr = buf.as_mut_ptr().cast::<libc::c_void>();

    let n = loop {
        // SAFETY: `raw_fd` is a valid open descriptor owned by `fd`, `dst_ptr` points to `buf`'s
        // uniquely owned allocation with `len <= buf.cap()`, and `off >= 0`.
        let rc = unsafe { libc::pread(raw_fd, dst_ptr, len, off) };
        if rc >= 0 {
            break rc as usize;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            buf.clear();
            return Err(err);
        }
    };
    buf.set_len(n);
    Ok(n)
}

fn pwrite_and_maybe_sync(
    fd: &OwnedFd,
    offset: u64,
    buf: &AlignedBuf,
    sync: SyncMode,
) -> io::Result<usize> {
    let raw_fd = fd.as_raw_fd();
    let total_len = buf.len();
    let mut written = 0usize;

    while written < total_len {
        let cur_offset = offset
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        let off: libc::off_t = cur_offset
            .try_into()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflows off_t"))?;
        let remaining = total_len - written;
        // SAFETY: `written < total_len <= buf.cap()`, keeping `src_byte_ptr` strictly inside the
        // uniquely owned `AlignedBuf` heap allocation.
        let src_byte_ptr = unsafe { buf.as_ptr().add(written) };
        let src_void = src_byte_ptr.cast::<libc::c_void>();

        // SAFETY: `raw_fd` is a valid open descriptor owned by `fd`, and `src_void` points to
        // `remaining` initialized bytes for the duration of the syscall.
        let rc = unsafe { libc::pwrite(raw_fd, src_void, remaining, off) };
        if rc > 0 {
            written += rc as usize;
        } else if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "pwrite returned 0 bytes",
            ));
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINTR) {
                return Err(err);
            }
        }
    }

    if sync == SyncMode::Dsync {
        sync_file_fd(raw_fd)?;
    }

    Ok(written)
}

fn fd_truncate(fd: &OwnedFd, len: u64) -> io::Result<()> {
    let off: libc::off_t = len.try_into().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "ftruncate length overflows off_t",
        )
    })?;
    let raw_fd = fd.as_raw_fd();
    loop {
        // SAFETY: `raw_fd` is a valid open file descriptor owned by `fd`, and `off >= 0`.
        let rc = unsafe { libc::ftruncate(raw_fd, off) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
}

fn fd_len(fd: &OwnedFd) -> io::Result<u64> {
    let raw_fd = fd.as_raw_fd();
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `raw_fd` is a valid open file descriptor owned by `fd`, and `stat.as_mut_ptr()`
    // points to properly aligned writable stack storage for `libc::stat`.
    let rc = unsafe { libc::fstat(raw_fd, stat.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `libc::fstat` returned `0`, so the kernel fully initialized `stat`.
    let stat = unsafe { stat.assume_init() };
    u64::try_from(stat.st_size).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "fstat reported negative file length",
        )
    })
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::aligned_buf::AlignedBufPool;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let pid = std::process::id();
            let path =
                std::env::temp_dir().join(format!("quorix_blocking_{name}_{pid}_{seq}_{nanos}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn child(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[cfg(target_os = "macos")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn macos_apfs_f_nocache_and_f_fullfsync_succeed_without_fallback() {
        let dir = TempDir::new("macos_apfs");
        let storage =
            BlockingStorageIo::new(ReactorConfig::default().with_worker_count(2)).expect("pool");
        let file = storage
            .open_direct(&dir.child("wal_0001.qwal"), OpenFlags::create_new())
            .await
            .expect("open_direct");
        assert!(
            file.is_direct_io(),
            "expected F_NOCACHE to be active on APFS"
        );

        let pool = AlignedBufPool::with_capacity(4);
        let mut buf = pool.acquire(PAGE_SIZE);
        buf.resize(PAGE_SIZE, 0xA7);
        let (res, _) = file.write_at(0, buf, SyncMode::Dsync).await;
        assert_eq!(res.expect("write_at dsync"), PAGE_SIZE);

        // Verify raw F_FULLFSYNC directly (no POSIX fsync fallback) for BOTH file and directory.
        try_f_fullfsync_only(file.as_raw_fd()).expect("F_FULLFSYNC on APFS file must succeed");
        let dir_file = OpenOptions::new()
            .read(true)
            .open(&dir.path)
            .expect("open APFS dir");
        try_f_fullfsync_only(dir_file.as_raw_fd())
            .expect("F_FULLFSYNC on APFS directory must succeed");
        storage.fsync_dir(&dir.path).await.expect("fsync_dir");

        storage.wait_idle().await;
        storage.shutdown();
        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
        eprintln!("[blocking_pool] macOS APFS F_NOCACHE + F_FULLFSYNC (file & dir) succeeded");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn linux_tmpfs_o_direct_falls_back_gracefully() {
        let shm_root = Path::new("/dev/shm");
        if !shm_root.is_dir() {
            eprintln!("[blocking_pool] /dev/shm not present; skipping tmpfs O_DIRECT test");
            return;
        }
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let tmpfs_dir = shm_root.join(format!("quorix_tmpfs_{pid}_{nanos}"));
        if let Err(err) = std::fs::create_dir(&tmpfs_dir) {
            eprintln!("[blocking_pool] /dev/shm not writable ({err}); skipping tmpfs test");
            return;
        }
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(tmpfs_dir.clone());

        let storage =
            BlockingStorageIo::new(ReactorConfig::default().with_worker_count(1)).expect("pool");
        let pool = AlignedBufPool::with_capacity(4);

        let mut saw_direct = Vec::new();
        for (name, flags) in [
            ("create_new.qwal", OpenFlags::create_new()),
            ("create_trunc.qwal", OpenFlags::create_truncate()),
        ] {
            let f = storage
                .open_direct(&tmpfs_dir.join(name), flags)
                .await
                .expect("tmpfs open_direct should succeed natively or fall back cleanly");
            // Linux 6.13+ tmpfs supports O_DIRECT natively; older kernels return EINVAL and
            // must transparently downgrade to buffered (`is_direct_io() == false`).
            saw_direct.push((name, f.is_direct_io()));
            let mut wbuf = pool.acquire(PAGE_SIZE);
            wbuf.resize(PAGE_SIZE, 0x3D);
            let (wr, _) = f.write_at(0, wbuf, SyncMode::Dsync).await;
            assert_eq!(wr.expect("tmpfs write"), PAGE_SIZE);
            let (rr, rbuf) = f.read_at(0, PAGE_SIZE, pool.acquire(PAGE_SIZE)).await;
            assert_eq!(rr.expect("tmpfs read"), PAGE_SIZE);
            assert!(rbuf.iter().all(|&b| b == 0x3D));
            drop(rbuf);
            f.fsync().await.expect("tmpfs fsync");
        }

        storage.wait_idle().await;
        storage.shutdown();
        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
        eprintln!("[blocking_pool] Linux tmpfs open_direct passed (direct_io={saw_direct:?})");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_pool_shutdown_rejects_new_ops_without_leaking_buffers() {
        let dir = TempDir::new("shutdown");
        let storage =
            BlockingStorageIo::new(ReactorConfig::default().with_worker_count(2)).expect("pool");
        let pool = AlignedBufPool::with_capacity(8);

        let file = storage
            .open_direct(&dir.child("data.bin"), OpenFlags::create_truncate())
            .await
            .expect("open_direct");
        let mut wbuf = pool.acquire(PAGE_SIZE);
        wbuf.resize(PAGE_SIZE, 0x55);
        let (wr, _) = file.write_at(0, wbuf, SyncMode::Dsync).await;
        assert_eq!(wr.expect("write"), PAGE_SIZE);

        // Shutdown must be idempotent.
        storage.shutdown();
        storage.shutdown();

        let (rres, rbuf) = file.read_at(0, PAGE_SIZE, pool.acquire(PAGE_SIZE)).await;
        assert!(matches!(rres, Err(QuorixError::Io { .. })));
        drop(rbuf);

        let mut wbuf2 = pool.acquire(PAGE_SIZE);
        wbuf2.resize(PAGE_SIZE, 0xAA);
        let (wres, wbuf2) = file.write_at(0, wbuf2, SyncMode::None).await;
        assert!(matches!(wres, Err(QuorixError::Io { .. })));
        drop(wbuf2);

        let batch = vec![
            (0u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)),
            (0u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)),
        ];
        let batch_out = file.read_batch(batch).await;
        assert_eq!(batch_out.len(), 2);
        for (res, buf) in batch_out {
            assert!(matches!(res, Err(QuorixError::Io { .. })));
            drop(buf);
        }

        assert!(matches!(file.fsync().await, Err(QuorixError::Io { .. })));
        assert!(matches!(
            storage.fsync_dir(&dir.path).await,
            Err(QuorixError::Io { .. })
        ));

        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_pool_large_read_batch_chunks_cleanly() {
        let dir = TempDir::new("large_batch");
        let cfg = ReactorConfig::default()
            .with_worker_count(2)
            .with_max_inflight_per_reactor(1024);
        let storage = BlockingStorageIo::new(cfg).expect("pool");
        let pool = AlignedBufPool::with_capacity(1100);

        let file = storage
            .open_direct(&dir.child("chunks.bin"), OpenFlags::create_truncate())
            .await
            .expect("open_direct");

        const BLOCKS: usize = 8;
        for idx in 0..BLOCKS {
            let mut buf = pool.acquire(PAGE_SIZE);
            buf.resize(PAGE_SIZE, (idx as u8) + 1);
            let (wr, _) = file
                .write_at((idx * PAGE_SIZE) as u64, buf, SyncMode::None)
                .await;
            assert_eq!(wr.expect("write"), PAGE_SIZE);
        }
        file.fsync().await.expect("fsync");

        const TOTAL_READS: usize = 1050;
        let ops: Vec<(u64, usize, AlignedBuf)> = (0..TOTAL_READS)
            .map(|i| {
                let b = i % BLOCKS;
                ((b * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
            })
            .collect();

        let results = file.read_batch(ops).await;
        assert_eq!(results.len(), TOTAL_READS);
        for (i, (res, buf)) in results.into_iter().enumerate() {
            let expected = ((i % BLOCKS) as u8) + 1;
            assert_eq!(res.expect("batch read"), PAGE_SIZE);
            assert!(buf.iter().all(|&b| b == expected));
        }

        storage.wait_idle().await;
        assert_eq!(storage.stats().inflight(), 0);
        assert_eq!(storage.stats().batch_submissions(), 2);
        storage.shutdown();
        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queue_state_bounds_dsync_and_reserves_worker_for_other_ops() {
        let dir = TempDir::new("queue_dsync_cap");
        let storage =
            BlockingStorageIo::new(ReactorConfig::default().with_worker_count(1)).expect("pool");
        let file = storage
            .open_direct(&dir.child("dummy.bin"), OpenFlags::create_truncate())
            .await
            .expect("open_direct");
        let fd = Arc::clone(&file.fd);
        let pool = AlignedBufPool::with_capacity(8);

        let make_dsync = || {
            let (tx, _rx) = oneshot::channel();
            let permit = Arc::clone(&storage.inner.sem)
                .try_acquire_owned()
                .expect("permit");
            WorkItem::Write {
                fd: Arc::clone(&fd),
                offset: 0,
                buf: pool.acquire(PAGE_SIZE),
                sync: SyncMode::Dsync,
                tx,
                permit,
            }
        };
        let make_sync_file = || {
            let (tx, _rx) = oneshot::channel();
            let permit = Arc::clone(&storage.inner.sem)
                .try_acquire_owned()
                .expect("permit");
            WorkItem::SyncFile {
                fd: Arc::clone(&fd),
                tx,
                permit,
            }
        };

        assert_eq!(max_concurrent_dsyncs(1), 1);
        assert_eq!(max_concurrent_dsyncs(2), 2);
        assert_eq!(max_concurrent_dsyncs(4), 3);
        assert_eq!(max_concurrent_dsyncs(8), 7);

        let mut q = QueueState::new(16, 4);
        assert!(q.push(make_dsync()));
        assert!(q.push(make_dsync()));
        assert!(q.push(make_dsync()));
        assert!(q.push(make_dsync()));

        // First 3 Dsync writes are dispatched concurrently; the 4th waits for a slot.
        for expected_active in 1..=3 {
            let (_, is_dsync) = q.pop_next().expect("dsync slot available");
            assert!(is_dsync);
            assert_eq!(q.active_dsyncs, expected_active);
        }
        assert!(q.pop_next().is_none());
        assert!(!q.push(make_dsync()));

        // A non-Dsync item still dispatches immediately on the reserved worker.
        assert!(q.push(make_sync_file()));
        let (_, is_dsync) = q
            .pop_next()
            .expect("non-dsync item runs on reserved worker");
        assert!(!is_dsync);
        assert_eq!(q.active_dsyncs, 3);

        // Completing one Dsync frees a slot for the next queued Dsync write.
        q.active_dsyncs -= 1;
        let (_, is_dsync) = q.pop_next().expect("queued dsync resumes");
        assert!(is_dsync);
        assert_eq!(q.active_dsyncs, 3);

        storage.shutdown();
    }
}
