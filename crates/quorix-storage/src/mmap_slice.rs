#![allow(unsafe_code)]

//! Dual-backed read-only byte slice (`memmap2::Mmap` in production, `Arc<[u8]>` in DST).
//!
//! Immutable `.qseg` segment files use [`MmapSlice::Mmap`] guarded by an OS advisory shared
//! lock (`File::lock_shared`) for the lifetime of the mapping. `SimStorageIo` (deterministic
//! simulation testing) and zero-byte files use [`MmapSlice::Memory`] with identical slice
//! semantics.

use std::fmt;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};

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
    }
}
