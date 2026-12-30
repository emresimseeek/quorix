#![allow(unsafe_code)]

//! Dual-backed read-only byte slice (`memmap2::Mmap` in production, `Arc<[u8]>` in DST).
//!
//! Immutable `.qseg` segment files use [`MmapSlice::Mmap`] guarded by an OS advisory shared
//! lock (`File::lock_shared`) for the lifetime of the mapping. `SimStorageIo` (deterministic
//! simulation testing) and zero-byte files use [`MmapSlice::Memory`] with identical slice
//! semantics.

use std::fmt;
use std::fs::File;
use std::io;
use std::ops::Deref;
#[cfg(unix)]
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};

/// Page-access hint applied to an [`MmapSlice`] or a byte range inside it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReadAdvice {
    /// Default OS paging and readahead behavior (`MADV_NORMAL`).
    Normal,
    /// Expect scattered reads; suppress speculative readahead (`MADV_RANDOM`).
    Random,
    /// Expect sequential forward reads; allow aggressive readahead (`MADV_SEQUENTIAL`).
    Sequential,
    /// Expect reads in the near future; start asynchronous prefetch (`MADV_WILLNEED`).
    WillNeed,
}

impl ReadAdvice {
    #[cfg(unix)]
    const fn to_memmap2(self) -> memmap2::Advice {
        match self {
            Self::Normal => memmap2::Advice::Normal,
            Self::Random => memmap2::Advice::Random,
            Self::Sequential => memmap2::Advice::Sequential,
            Self::WillNeed => memmap2::Advice::WillNeed,
        }
    }
}

/// Access hint applied to an open buffered file descriptor (`posix_fadvise` on Linux,
/// `fcntl(F_RDAHEAD)` on macOS for `Random` / `Sequential`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FileAdvice {
    /// Default kernel readahead (`POSIX_FADV_NORMAL`).
    Normal,
    /// Scattered reads; disable kernel readahead (`POSIX_FADV_RANDOM` / `F_RDAHEAD 0`).
    Random,
    /// Sequential forward reads (`POSIX_FADV_SEQUENTIAL` / `F_RDAHEAD 1`).
    Sequential,
    /// Prefetch range into the page cache (`POSIX_FADV_WILLNEED`).
    WillNeed,
    /// Evict clean cached pages for the range (`POSIX_FADV_DONTNEED`).
    DontNeed,
}

/// Applies `advice` to `[offset, offset + len)` of a raw file descriptor (`len == 0` means to EOF).
#[cfg(unix)]
pub fn advise_raw_fd(fd: RawFd, advice: FileAdvice, offset: u64, len: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let off = libc::off_t::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflows off_t"))?;
        let length = libc::off_t::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "len overflows off_t"))?;
        let flag = match advice {
            FileAdvice::Normal => libc::POSIX_FADV_NORMAL,
            FileAdvice::Random => libc::POSIX_FADV_RANDOM,
            FileAdvice::Sequential => libc::POSIX_FADV_SEQUENTIAL,
            FileAdvice::WillNeed => libc::POSIX_FADV_WILLNEED,
            FileAdvice::DontNeed => libc::POSIX_FADV_DONTNEED,
        };
        // `posix_fadvise` returns 0 on success or a positive errno directly.
        // SAFETY: `fd` is supplied by the caller as an open descriptor and `off`/`length >= 0`.
        let rc = unsafe { libc::posix_fadvise(fd, off, length, flag) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(rc))
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (offset, len);
        let enable = match advice {
            FileAdvice::Random => 0,
            FileAdvice::Sequential => 1,
            FileAdvice::Normal | FileAdvice::WillNeed | FileAdvice::DontNeed => return Ok(()),
        };
        // SAFETY: `fd` is supplied by the caller as an open descriptor and `F_RDAHEAD` takes an int.
        let rc = unsafe { libc::fcntl(fd, libc::F_RDAHEAD, enable) };
        if rc == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
    #[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
    {
        let _ = (fd, advice, offset, len);
        Ok(())
    }
}

/// Applies `advice` to `[offset, offset + len)` of `file` (`len == 0` means to EOF).
#[cfg(unix)]
pub fn advise_fd_range(file: &File, advice: FileAdvice, offset: u64, len: u64) -> io::Result<()> {
    advise_raw_fd(file.as_raw_fd(), advice, offset, len)
}

/// Applies `advice` to `[offset, offset + len)` of `file` (no-op on non-Unix platforms).
#[cfg(not(unix))]
pub fn advise_fd_range(
    _file: &File,
    _advice: FileAdvice,
    _offset: u64,
    _len: u64,
) -> io::Result<()> {
    Ok(())
}

/// Dual-backed read-only slice over an immutable segment or in-memory simulation buffer.
pub enum MmapSlice {
    /// OS read-only file mapping guarded by an advisory shared lock held until unmap.
    Mmap {
        // IMPORTANT: `mmap` MUST be declared before `_lock_file` so Rust's declaration-order
        // drop always unmaps the mapping before releasing the advisory shared lock and fd.
        mmap: memmap2::Mmap,
        _lock_file: File,
    },
    /// Heap-backed slice used by `SimStorageIo` (DST) and zero-byte empty files.
    Memory(Arc<[u8]>),
    /// Heap-backed slice that owns its buffer without a shared-slice copy.
    Owned(Vec<u8>),
}

impl MmapSlice {
    /// Wraps a shared byte slice in [`MmapSlice::Memory`].
    #[must_use]
    pub fn from_memory(bytes: Arc<[u8]>) -> Self {
        Self::Memory(bytes)
    }

    /// Wraps an owned byte vector in [`MmapSlice::Owned`] without copying it.
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    /// Opens `path` read-only, acquires an advisory shared lock, and maps it into memory.
    ///
    /// Zero-byte files cleanly return [`MmapSlice::Memory`] with an empty slice without
    /// calling `mmap(2)`.
    pub fn map_read_only(path: &Path) -> QuorixResult<Self> {
        let file = File::open(path).map_err(|err| QuorixError::Io {
            reason: format!(
                "failed to open '{}' for read-only mmap: {err}",
                path.display()
            ),
            caused_by: None,
        })?;

        let meta = file.metadata().map_err(|err| QuorixError::Io {
            reason: format!(
                "failed to stat '{}' for read-only mmap: {err}",
                path.display()
            ),
            caused_by: None,
        })?;
        if meta.len() == 0 {
            return Ok(Self::Memory(Arc::from([])));
        }

        file.lock_shared().map_err(|err| QuorixError::Io {
            reason: format!(
                "failed to acquire shared lock on '{}': {err}",
                path.display()
            ),
            caused_by: None,
        })?;

        // Re-check length after locking to avoid passing 0-length mappings to `mmap`.
        let locked_meta = file.metadata().map_err(|err| QuorixError::Io {
            reason: format!("failed to stat locked '{}': {err}", path.display()),
            caused_by: None,
        })?;
        if locked_meta.len() == 0 {
            return Ok(Self::Memory(Arc::from([])));
        }

        // SAFETY:
        // 1. Target `.qseg` segment files are immutable after atomic commit (`fsync` + `rename`
        //    + `fsync_dir`) and are never modified or truncated while live.
        // 2. An OS advisory shared lock (`File::lock_shared`) has been acquired on `file` and
        //    remains held inside `_lock_file` for the full lifetime of `mmap`, and `mmap` is
        //    declared before `_lock_file` so unmapping always happens before lock release.
        // 3. Zero-byte files returned before calling `memmap2::Mmap::map`.
        let map_res = unsafe { memmap2::Mmap::map(&file) };
        let mmap = map_res.map_err(|err| QuorixError::Io {
            reason: format!("failed to mmap '{}': {err}", path.display()),
            caused_by: None,
        })?;

        Ok(Self::Mmap {
            mmap,
            _lock_file: file,
        })
    }

    /// Opens `path` read-only, acquires an advisory shared lock, maps it into memory, and applies
    /// `advice` across the whole mapping before callers fault pages in.
    ///
    /// Advice errors on filesystems that reject `madvise` (for example `EINVAL`/`ENOTSUP`) are
    /// ignored so segment opening never fails because of a kernel hint.
    pub fn map_read_only_with_advice(path: &Path, advice: ReadAdvice) -> QuorixResult<Self> {
        let slice = Self::map_read_only(path)?;
        if advice != ReadAdvice::Normal {
            let _ = slice.advise(advice);
        }
        Ok(slice)
    }

    /// Advises the OS how the whole mapping will be accessed. No-op for heap-backed slices.
    pub fn advise(&self, advice: ReadAdvice) -> io::Result<()> {
        #[cfg(unix)]
        if let Self::Mmap { mmap, .. } = self {
            return mmap.advise(advice.to_memmap2());
        }
        #[cfg(not(unix))]
        let _ = advice;
        Ok(())
    }

    /// Advises the OS how `[offset, offset + len)` of this mapping will be accessed.
    ///
    /// Rejects ranges exceeding the mapping length; no-op for heap-backed slices and zero length.
    pub fn advise_range(&self, advice: ReadAdvice, offset: usize, len: usize) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        #[cfg(unix)]
        if let Self::Mmap { mmap, .. } = self {
            let end = offset.checked_add(len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "advise range overflow")
            })?;
            if end > mmap.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "advise range exceeds mapping length",
                ));
            }
            return mmap.advise_range(advice.to_memmap2(), offset, len);
        }
        #[cfg(not(unix))]
        let _ = (advice, offset);
        Ok(())
    }

    /// Hints to the OS to drop clean cached pages for the backing file (`POSIX_FADV_DONTNEED` on
    /// Linux). Safe while read-only borrows exist because it never unmaps or alters virtual memory.
    pub fn drop_file_cache(&self) -> io::Result<()> {
        #[cfg(unix)]
        if let Self::Mmap { _lock_file, .. } = self {
            return advise_fd_range(_lock_file, FileAdvice::DontNeed, 0, 0);
        }
        Ok(())
    }

    /// Returns the mapped or in-memory bytes as an immutable slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap { mmap, .. } => mmap,
            Self::Memory(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }

    /// Returns the total byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when `self.len() == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Returns `true` if backed by an OS memory mapping ([`MmapSlice::Mmap`]).
    #[must_use]
    pub fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap { .. })
    }
}

impl Deref for MmapSlice {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for MmapSlice {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Arc<[u8]>> for MmapSlice {
    fn from(bytes: Arc<[u8]>) -> Self {
        Self::from_memory(bytes)
    }
}

impl From<Vec<u8>> for MmapSlice {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_bytes(bytes)
    }
}

impl PartialEq for MmapSlice {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for MmapSlice {}

impl fmt::Debug for MmapSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mmap { mmap, .. } => f
                .debug_struct("MmapSlice::Mmap")
                .field("len", &mmap.len())
                .finish(),
            Self::Memory(bytes) => f
                .debug_struct("MmapSlice::Memory")
                .field("len", &bytes.len())
                .finish(),
            Self::Owned(bytes) => f
                .debug_struct("MmapSlice::Owned")
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

/// Disk capacity and availability of a filesystem volume hosting a data path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpace {
    /// Total bytes on the volume.
    pub total_bytes: u64,
    /// Unallocated bytes including blocks reserved for root.
    pub free_bytes: u64,
    /// Free bytes available to non-root callers (`f_bavail`).
    pub available_bytes: u64,
    /// Filesystem device identifier (`st_dev`) used to deduplicate shared volumes.
    pub device_id: u64,
}

/// Returns capacity and availability for the filesystem containing `path`, or `None` when
/// unavailable on this platform or if `statvfs`/`stat` fails.
#[must_use]
pub fn disk_space(path: &Path) -> Option<DiskSpace> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::mem::MaybeUninit;
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stat = MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: `c_path` is a valid NUL-terminated string and `stat.as_mut_ptr()` points to
        // properly aligned writable stack storage for `libc::statvfs`.
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `libc::statvfs` returned `0`, so `stat` is fully initialized by the OS.
        let stat = unsafe { stat.assume_init() };
        let mut meta = MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `c_path` is NUL-terminated and `meta.as_mut_ptr()` is aligned writable storage.
        let device_id = if unsafe { libc::stat(c_path.as_ptr(), meta.as_mut_ptr()) } == 0 {
            // SAFETY: `libc::stat` returned `0`, so `meta` is fully initialized.
            let meta = unsafe { meta.assume_init() };
            #[allow(clippy::unnecessary_cast)]
            {
                meta.st_dev as u64
            }
        } else {
            0
        };
        let unit = if stat.f_frsize > 0 {
            u128::from(stat.f_frsize)
        } else {
            u128::from(stat.f_bsize)
        };
        let clamp = |blocks: u128| blocks.saturating_mul(unit).min(u128::from(u64::MAX)) as u64;
        Some(DiskSpace {
            total_bytes: clamp(u128::from(stat.f_blocks)),
            free_bytes: clamp(u128::from(stat.f_bfree)),
            available_bytes: clamp(u128::from(stat.f_bavail)),
            device_id,
        })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Returns free bytes available to non-root callers on the filesystem containing `path`, or `None`
/// when unavailable on this platform or if `statvfs` fails.
#[must_use]
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    disk_space(path).map(|d| d.available_bytes)
}

/// Samples every distinct volume backing `paths` (deduplicated by `device_id`).
///
/// Returns `None` if `paths` is empty or if probing any path fails (a failed path is treated as
/// unknown rather than skipped).
#[must_use]
pub fn sample_volume_disk_spaces(paths: &[std::path::PathBuf]) -> Option<Vec<DiskSpace>> {
    if paths.is_empty() {
        return None;
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut volumes = Vec::with_capacity(paths.len());
    for path in paths {
        let space = disk_space(path)?;
        if space.total_bytes == 0 {
            return None;
        }
        if space.device_id != 0 && !seen.insert(space.device_id) {
            continue;
        }
        volumes.push(space);
    }
    (!volumes.is_empty()).then_some(volumes)
}

/// Samples every distinct volume backing `paths` (deduplicated by `device_id`) and returns the
/// volume with the highest used fraction, matching OpenSearch's per-path watermark evaluation.
#[must_use]
pub fn fullest_volume_disk_space(paths: &[std::path::PathBuf]) -> Option<DiskSpace> {
    let mut seen = std::collections::BTreeSet::new();
    let mut worst: Option<DiskSpace> = None;
    for path in paths {
        let Some(space) = disk_space(path) else {
            continue;
        };
        if space.total_bytes == 0 {
            continue;
        }
        if space.device_id != 0 && !seen.insert(space.device_id) {
            continue;
        }
        let replace = match worst {
            None => true,
            Some(prev) => {
                // Compare used fraction `(total - avail) / total` exactly with u128 cross-product.
                let cur_used = u128::from(space.total_bytes.saturating_sub(space.available_bytes));
                let prev_used = u128::from(prev.total_bytes.saturating_sub(prev.available_bytes));
                cur_used.saturating_mul(u128::from(prev.total_bytes))
                    > prev_used.saturating_mul(u128::from(space.total_bytes))
            }
        };
        if replace {
            worst = Some(space);
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_constructors_and_slice_semantics() {
        let arc_bytes: Arc<[u8]> = Arc::from(&b"quorix-segment-header"[..]);
        let mem = MmapSlice::from_memory(Arc::clone(&arc_bytes));
        assert!(!mem.is_mmap());
        assert_eq!(mem.len(), arc_bytes.len());
        assert!(!mem.is_empty());
        assert_eq!(&*mem, b"quorix-segment-header");
        assert_eq!(mem.as_ref(), b"quorix-segment-header");
        assert_eq!(mem.as_slice(), b"quorix-segment-header");

        let from_vec = MmapSlice::from_bytes(b"quorix-segment-header".to_vec());
        assert!(!from_vec.is_mmap());
        assert_eq!(mem, from_vec);

        let from_trait: MmapSlice = vec![1u8, 2, 3].into();
        assert_eq!(&*from_trait, &[1, 2, 3]);

        let empty = MmapSlice::from_bytes(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_slice(), b"");
        assert!(!empty.is_mmap());
    }

    #[test]
    fn send_sync_and_shared_arc_reads() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<MmapSlice>();

        let slice = Arc::new(MmapSlice::from_bytes(b"concurrent-dst-read".to_vec()));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let s = Arc::clone(&slice);
                std::thread::spawn(move || {
                    assert_eq!(s.as_slice(), b"concurrent-dst-read");
                })
            })
            .collect();
        for h in handles {
            h.join().expect("reader thread panicked");
        }
    }

    #[cfg(not(miri))]
    mod file_tests {
        use super::*;
        use std::fs::TryLockError;
        use std::io::Write;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

        struct TempDir {
            path: PathBuf,
        }

        impl TempDir {
            fn new(name: &str) -> Self {
                let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("system clock after epoch")
                    .as_nanos();
                let pid = std::process::id();
                let path =
                    std::env::temp_dir().join(format!("quorix_mmap_{name}_{pid}_{seq}_{nanos}"));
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

        #[test]
        fn map_read_only_matches_memory_semantics() {
            let dir = TempDir::new("parity");
            let path = dir.child("seg_01.qseg");
            let payload: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
            {
                let mut f = File::create(&path).expect("create segment file");
                f.write_all(&payload).expect("write payload");
                f.sync_all().expect("sync segment file");
            }

            let mapped = MmapSlice::map_read_only(&path).expect("mmap read-only");
            let memory = MmapSlice::from_bytes(payload.clone());

            assert!(mapped.is_mmap());
            assert!(!memory.is_mmap());
            assert_eq!(mapped.len(), payload.len());
            assert!(!mapped.is_empty());
            assert_eq!(&*mapped, &*memory);
            assert_eq!(mapped.as_ref(), memory.as_ref());
            assert_eq!(mapped, memory);
        }

        #[test]
        fn map_read_only_handles_empty_file_cleanly() {
            let dir = TempDir::new("empty");
            let path = dir.child("empty.qseg");
            File::create(&path).expect("create empty file");

            let mapped = MmapSlice::map_read_only(&path).expect("empty file should map to memory");
            assert!(!mapped.is_mmap());
            assert!(mapped.is_empty());
            assert_eq!(mapped.len(), 0);
            assert_eq!(mapped.as_slice(), b"");
        }

        #[test]
        fn concurrent_shared_locks_succeed_and_block_exclusive_lock() {
            let dir = TempDir::new("flock");
            let path = dir.child("shared.qseg");
            let payload = b"immutable-segment-bytes-protected-by-shared-flock".to_vec();
            {
                let mut f = File::create(&path).expect("create file");
                f.write_all(&payload).expect("write payload");
                f.sync_all().expect("sync file");
            }

            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let p = path.clone();
                    let expected = payload.clone();
                    std::thread::spawn(move || {
                        let mapped = MmapSlice::map_read_only(&p).expect("concurrent shared mmap");
                        assert!(mapped.is_mmap());
                        assert_eq!(&*mapped, expected.as_slice());
                        mapped
                    })
                })
                .collect();

            let held: Vec<MmapSlice> = handles
                .into_iter()
                .map(|h| h.join().expect("mmap thread panicked"))
                .collect();

            // While shared advisory locks are held by `MmapSlice`, an exclusive lock attempt
            // on an independent file handle must not succeed.
            let probe = File::open(&path).expect("open probe handle");
            assert!(matches!(probe.try_lock(), Err(TryLockError::WouldBlock)));
            drop(probe);

            drop(held);

            let exclusive = File::open(&path).expect("open after unmap");
            exclusive
                .try_lock()
                .expect("exclusive lock succeeds after all MmapSlice handles drop");
        }

        #[test]
        fn map_read_only_nonexistent_returns_io_error() {
            let dir = TempDir::new("missing");
            let missing = dir.child("does_not_exist.qseg");
            let err = MmapSlice::map_read_only(&missing).expect_err("missing file must error");
            assert!(matches!(err, QuorixError::Io { .. }));
        }

        #[test]
        fn advise_helpers_validate_bounds_and_succeed_on_valid_ranges() {
            let dir = TempDir::new("advise");
            let path = dir.child("advise.qseg");
            let payload = vec![7u8; 64 * 1024];
            {
                let mut f = File::create(&path).expect("create file");
                f.write_all(&payload).expect("write payload");
                f.sync_all().expect("sync file");
            }
            let mapped =
                MmapSlice::map_read_only_with_advice(&path, ReadAdvice::Random).expect("mmap");
            mapped
                .advise_range(ReadAdvice::Normal, 0, 4096)
                .expect("advise range");
            mapped
                .advise_range(ReadAdvice::WillNeed, 0, payload.len())
                .expect("full range");
            assert!(
                mapped
                    .advise_range(ReadAdvice::Normal, payload.len(), 1)
                    .is_err()
            );
            assert!(
                mapped
                    .advise_range(ReadAdvice::Normal, usize::MAX, 2)
                    .is_err()
            );
            mapped.drop_file_cache().expect("drop file cache");
            assert_eq!(&*mapped, payload.as_slice());
        }

        #[test]
        fn sample_volume_disk_spaces_treats_failed_path_as_unknown() {
            let dir = TempDir::new("volumes");
            let valid = dir.child("");
            let missing = dir.child("does-not-exist-volume");
            let ok = sample_volume_disk_spaces(std::slice::from_ref(&valid));
            assert!(ok.is_some_and(|v| v.len() == 1 && v[0].total_bytes > 0));
            assert!(sample_volume_disk_spaces(&[valid, missing]).is_none());
            assert!(sample_volume_disk_spaces(&[]).is_none());
        }
    }
}
