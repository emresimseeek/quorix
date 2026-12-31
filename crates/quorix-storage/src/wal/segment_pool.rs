//! Recycled 64 MiB zero-filled WAL segment pool and directory-level replay.
//!
//! Avoids unwritten-extent fragmentation and double-journaling locks by either:
//! - reusing retired `wal_recycle_<id:016x>.qwal` files via `atomic_rename` + `fsync_dir` without
//!   re-zeroing (contextual `frame_xxh3_64` invalidates prior-generation frames), or
//! - allocating fresh zero-filled `wal_alloc_<id:016x>.tmp` files (`preallocate_zeroed` + `fsync`)
//!   before atomically renaming them into place (`wal_<gen:016x>.qwal`) and syncing `wal_dir`.

use std::collections::VecDeque;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, QuorixResult};

use crate::aligned_buf::AlignedBufPool;
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};
use crate::wal::codec::{DEFAULT_WAL_SEGMENT_SIZE, WAL_BLOCK_SIZE};
use crate::wal::reader::{WalReplayOptions, WalReplayReader, WalReplayResult, WalTornTail};

/// Canonical prefix for active WAL segment filenames (`wal_<gen:016x>.qwal`).
pub const WAL_SEGMENT_PREFIX: &str = "wal_";

/// Canonical suffix for active and recycled WAL segment filenames (`.qwal`).
pub const WAL_SEGMENT_SUFFIX: &str = ".qwal";

/// Canonical prefix for recycled WAL segment filenames (`wal_recycle_<id:016x>.qwal`).
pub const WAL_RECYCLE_PREFIX: &str = "wal_recycle_";

/// Canonical prefix for temporary WAL allocation files (`wal_alloc_<id:016x>.tmp`).
pub const WAL_ALLOC_TEMP_PREFIX: &str = "wal_alloc_";

/// Canonical suffix for temporary WAL allocation files (`.tmp`).
pub const WAL_ALLOC_TEMP_SUFFIX: &str = ".tmp";

/// Default maximum number of retired WAL segments retained for recycling.
pub const DEFAULT_MAX_RECYCLED_SEGMENTS: usize = 4;

const HEX_U64_LEN: usize = 16;

/// Formats the canonical active WAL segment filename `wal_<gen:016x>.qwal`.
#[must_use]
pub fn wal_segment_filename(wal_gen: u64) -> String {
    format!("{WAL_SEGMENT_PREFIX}{wal_gen:016x}{WAL_SEGMENT_SUFFIX}")
}

/// Parses a canonical active WAL segment filename `wal_<gen:016x>.qwal` into its generation.
///
/// Requires exactly 16 lowercase ASCII hexadecimal digits and rejects recycled or temporary names.
#[must_use]
pub fn parse_wal_segment_filename(name: &str) -> Option<u64> {
    parse_prefixed_hex_u64(name, WAL_SEGMENT_PREFIX, WAL_SEGMENT_SUFFIX)
}

/// Formats a recycled WAL segment filename `wal_recycle_<id:016x>.qwal`.
#[must_use]
pub fn wal_recycle_filename(id: u64) -> String {
    format!("{WAL_RECYCLE_PREFIX}{id:016x}{WAL_SEGMENT_SUFFIX}")
}

/// Parses a recycled WAL segment filename `wal_recycle_<id:016x>.qwal` into its pool nonce ID.
#[must_use]
pub fn parse_wal_recycle_filename(name: &str) -> Option<u64> {
    parse_prefixed_hex_u64(name, WAL_RECYCLE_PREFIX, WAL_SEGMENT_SUFFIX)
}

/// Formats a temporary WAL allocation filename `wal_alloc_<id:016x>.tmp`.
#[must_use]
pub fn wal_alloc_temp_filename(id: u64) -> String {
    format!("{WAL_ALLOC_TEMP_PREFIX}{id:016x}{WAL_ALLOC_TEMP_SUFFIX}")
}

/// Returns `true` if `name` matches an orphan temporary allocation file (`wal_alloc_*.tmp`).
#[must_use]
pub fn is_wal_alloc_temp_filename(name: &str) -> bool {
    name.strip_prefix(WAL_ALLOC_TEMP_PREFIX)
        .and_then(|rest| rest.strip_suffix(WAL_ALLOC_TEMP_SUFFIX))
        .is_some_and(|mid| !mid.is_empty())
}

fn parse_prefixed_hex_u64(name: &str, prefix: &str, suffix: &str) -> Option<u64> {
    let hex = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    if hex.len() != HEX_U64_LEN
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

fn is_any_recycle_filename(name: &str) -> bool {
    name.strip_prefix(WAL_RECYCLE_PREFIX)
        .and_then(|rest| rest.strip_suffix(WAL_SEGMENT_SUFFIX))
        .is_some_and(|mid| !mid.is_empty())
}

/// Configuration for [`WalSegmentPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalSegmentPoolConfig {
    /// Fixed byte size of every preallocated/recycled WAL segment (multiple of [`WAL_BLOCK_SIZE`]).
    pub segment_size: u64,
    /// Maximum number of retired segments kept on disk for reuse before unlinking excess files.
    pub max_recycled_segments: usize,
}

impl Default for WalSegmentPoolConfig {
    fn default() -> Self {
        Self {
            segment_size: DEFAULT_WAL_SEGMENT_SIZE,
            max_recycled_segments: DEFAULT_MAX_RECYCLED_SEGMENTS,
        }
    }
}

impl WalSegmentPoolConfig {
    /// Overrides the fixed WAL segment size in bytes.
    #[must_use]
    pub const fn with_segment_size(mut self, segment_size: u64) -> Self {
        self.segment_size = segment_size;
        self
    }

    /// Overrides the maximum number of retained recycled segments.
    #[must_use]
    pub const fn with_max_recycled_segments(mut self, max_recycled_segments: usize) -> Self {
        self.max_recycled_segments = max_recycled_segments;
        self
    }

    /// Validates that `segment_size` is a positive multiple of [`WAL_BLOCK_SIZE`].
    pub fn validate(&self) -> QuorixResult<()> {
        if self.segment_size < WAL_BLOCK_SIZE as u64
            || !self.segment_size.is_multiple_of(WAL_BLOCK_SIZE as u64)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "WAL segment_size ({}) must be a positive multiple of {WAL_BLOCK_SIZE}",
                    self.segment_size
                ),
            });
        }
        Ok(())
    }
}

/// Point-in-time counters exposed by [`WalSegmentPool::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WalPoolStats {
    /// Total segments freshly allocated via `wal_alloc_*.tmp` zero-fill.
    pub allocated_fresh: u64,
    /// Total segments acquired by renaming a recycled `wal_recycle_*.qwal` file.
    pub reused_recycled: u64,
    /// Total obsolete segments renamed into the recycle pool.
    pub retired_recycled: u64,
    /// Total obsolete segments deleted because the recycle pool was at capacity.
    pub retired_deleted: u64,
    /// Number of recycled segment files currently available for reuse.
    pub recycled_available: usize,
    /// Total orphan `wal_alloc_*.tmp` files deleted by [`WalSegmentPool::cleanup_orphan_temps`].
    pub orphan_temps_cleaned: u64,
}

/// Counts of obsolete WAL segments processed by [`WalSegmentPool::retire_obsolete_segments`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RetireStats {
    /// Segments moved into the recycle pool via atomic rename.
    pub recycled: usize,
    /// Segments deleted because the recycle pool had reached `max_recycled_segments`.
    pub deleted: usize,
}

impl RetireStats {
    /// Returns the total number of retired segments (`recycled + deleted`).
    #[must_use]
    pub const fn total(&self) -> usize {
        self.recycled + self.deleted
    }
}

/// Active WAL segment opened and ready for sequential frame writes.
#[derive(Debug)]
pub struct AcquiredWalSegment<F> {
    /// Generation number (`wal_<wal_gen:016x>.qwal`).
    pub wal_gen: u64,
    /// Full filesystem path to the active WAL segment file.
    pub path: PathBuf,
    /// Direct-I/O file handle opened with [`OpenFlags::direct_wal_rw`].
    pub file: F,
    /// `true` if this segment reused a pre-existing recycled file without re-zeroing.
    pub reused: bool,
}

/// Recycled / zero-filled WAL segment allocator backed by a generic [`StorageIo`].
pub struct WalSegmentPool<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    wal_dir: PathBuf,
    config: WalSegmentPoolConfig,
    recycled: Mutex<VecDeque<PathBuf>>,
    next_nonce: AtomicU64,
    allocated_fresh: AtomicU64,
    reused_recycled: AtomicU64,
    retired_recycled: AtomicU64,
    retired_deleted: AtomicU64,
    orphan_temps_cleaned: AtomicU64,
}

impl<S: StorageIo> fmt::Debug for WalSegmentPool<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WalSegmentPool")
            .field("wal_dir", &self.wal_dir)
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish()
    }
}

impl<S: StorageIo> WalSegmentPool<S> {
    /// Constructs a new pool targeting `wal_dir` after validating `config`.
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        wal_dir: PathBuf,
        config: WalSegmentPoolConfig,
    ) -> QuorixResult<Self> {
        config.validate()?;
        Ok(Self {
            io,
            buf_pool,
            wal_dir,
            config,
            recycled: Mutex::new(VecDeque::new()),
            next_nonce: AtomicU64::new(1),
            allocated_fresh: AtomicU64::new(0),
            reused_recycled: AtomicU64::new(0),
            retired_recycled: AtomicU64::new(0),
            retired_deleted: AtomicU64::new(0),
            orphan_temps_cleaned: AtomicU64::new(0),
        })
    }

    /// Returns the underlying [`StorageIo`] backend handle.
    #[must_use]
    pub fn io(&self) -> &Arc<S> {
        &self.io
    }

    /// Returns the shared 4KB-aligned buffer pool.
    #[must_use]
    pub fn buf_pool(&self) -> &Arc<AlignedBufPool> {
        &self.buf_pool
    }

    /// Returns the managed WAL directory path.
    #[must_use]
    pub fn wal_dir(&self) -> &Path {
        &self.wal_dir
    }

    /// Returns the validated pool configuration.
    #[must_use]
    pub const fn config(&self) -> WalSegmentPoolConfig {
        self.config
    }

    /// Returns the canonical path `wal_dir/wal_<wal_gen:016x>.qwal`.
    #[must_use]
    pub fn segment_path(&self, wal_gen: u64) -> PathBuf {
        self.wal_dir.join(wal_segment_filename(wal_gen))
    }

    /// Removes stray `wal_alloc_*.tmp` files, reloads existing `wal_recycle_*.qwal` files up to
    /// `max_recycled_segments` (deleting any excess), and calls `fsync_dir` if any file was removed.
    pub async fn cleanup_orphan_temps(&self) -> QuorixResult<usize> {
        let entries = self.io.read_dir(&self.wal_dir).await?;
        let mut removed_temps = 0usize;
        let mut dir_dirty = false;

        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if is_wal_alloc_temp_filename(name) {
                self.io.remove_file(&path).await?;
                removed_temps += 1;
            } else if is_any_recycle_filename(name) {
                if let Some(id) = parse_wal_recycle_filename(name) {
                    self.next_nonce
                        .fetch_max(id.saturating_add(1), Ordering::Relaxed);
                }
                let should_remove = self.try_register_recycled_path(path.clone());
                if should_remove {
                    self.io.remove_file(&path).await?;
                    dir_dirty = true;
                }
            }
        }

        if removed_temps > 0 {
            self.orphan_temps_cleaned
                .fetch_add(removed_temps as u64, Ordering::Relaxed);
            dir_dirty = true;
        }
        if dir_dirty {
            self.io.fsync_dir(&self.wal_dir).await?;
        }

        Ok(removed_temps)
    }

    /// Removes the retired files that an earlier process left in `wal_dir`. A new pool does not
    /// know them, so they would stay forever. They are not reused: a log can start again at a
    /// lower sequence than the one an old file was written with.
    pub async fn remove_leftover_recycled(&self) -> QuorixResult<()> {
        let mut removed = false;
        for path in self.io.read_dir(&self.wal_dir).await? {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_any_recycle_filename)
            {
                self.io.remove_file(&path).await?;
                removed = true;
            }
        }
        if removed {
            self.io.fsync_dir(&self.wal_dir).await?;
        }
        Ok(())
    }

    /// Scans `wal_dir` and returns active `wal_<gen:016x>.qwal` entries sorted ascending by `wal_gen`.
    pub async fn list_active_segments(&self) -> QuorixResult<Vec<(u64, PathBuf)>> {
        list_active_segments_in_dir(self.io.as_ref(), &self.wal_dir).await
    }

    /// Acquires `wal_<wal_gen:016x>.qwal` either by recycling an existing retired segment without
    /// re-zeroing or by allocating and zero-filling a fresh temporary file and atomically renaming it.
    pub async fn acquire_segment(&self, wal_gen: u64) -> QuorixResult<AcquiredWalSegment<S::File>> {
        let target = self.segment_path(wal_gen);

        if let Some(recycled_path) = self.pop_recycled_path() {
            self.io.atomic_rename(&recycled_path, &target).await?;
            self.io.fsync_dir(&self.wal_dir).await?;
            let file = self
                .io
                .open_direct(&target, OpenFlags::direct_wal_rw())
                .await?;
            let len = file.len().await?;
            // Do not re-zero recycled bytes when the segment is already the expected size:
            // contextual `frame_xxh3_64` invalidates prior-generation frames during replay.
            if len != self.config.segment_size {
                self.io
                    .preallocate_zeroed(&file, self.config.segment_size)
                    .await?;
                file.fsync().await?;
            }
            self.reused_recycled.fetch_add(1, Ordering::Relaxed);
            return Ok(AcquiredWalSegment {
                wal_gen,
                path: target,
                file,
                reused: true,
            });
        }

        let nonce = self.next_nonce.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.wal_dir.join(wal_alloc_temp_filename(nonce));
        let tmp_file = self
            .io
            .open_direct(&tmp_path, OpenFlags::create_truncate())
            .await?;

        let prep_res = match self
            .io
            .preallocate_zeroed(&tmp_file, self.config.segment_size)
            .await
        {
            Ok(()) => tmp_file.fsync().await,
            Err(err) => Err(err),
        };
        drop(tmp_file);
        if let Err(err) = prep_res {
            let _ = self.io.remove_file(&tmp_path).await;
            return Err(err);
        }

        if let Err(err) = self.io.atomic_rename(&tmp_path, &target).await {
            let _ = self.io.remove_file(&tmp_path).await;
            return Err(err);
        }
        self.io.fsync_dir(&self.wal_dir).await?;

        let file = self
            .io
            .open_direct(&target, OpenFlags::direct_wal_rw())
            .await?;
        self.allocated_fresh.fetch_add(1, Ordering::Relaxed);
        Ok(AcquiredWalSegment {
            wal_gen,
            path: target,
            file,
            reused: false,
        })
    }

    /// Retires all active segments with `wal_gen < min_wal_gen`.
    ///
    /// Segments within `max_recycled_segments` are atomically renamed to
    /// `wal_recycle_<nonce:016x>.qwal` so crash recovery never mistakes them for active
    /// generations; excess segments are unlinked. Calls `fsync_dir` when any file changed.
    pub async fn retire_obsolete_segments(&self, min_wal_gen: u64) -> QuorixResult<RetireStats> {
        let active = self.list_active_segments().await?;
        let mut stats = RetireStats::default();

        for (wal_gen, path) in active {
            if wal_gen >= min_wal_gen {
                break;
            }
            if self.has_recycle_capacity() {
                let nonce = self.next_nonce.fetch_add(1, Ordering::Relaxed);
                let recycle_path = self.wal_dir.join(wal_recycle_filename(nonce));
                self.io.atomic_rename(&path, &recycle_path).await?;
                if self.push_recycled_if_room(recycle_path.clone()) {
                    self.retired_recycled.fetch_add(1, Ordering::Relaxed);
                    stats.recycled += 1;
                } else {
                    self.io.remove_file(&recycle_path).await?;
                    self.retired_deleted.fetch_add(1, Ordering::Relaxed);
                    stats.deleted += 1;
                }
            } else {
                self.io.remove_file(&path).await?;
                self.retired_deleted.fetch_add(1, Ordering::Relaxed);
                stats.deleted += 1;
            }
        }

        if stats.total() > 0 {
            self.io.fsync_dir(&self.wal_dir).await?;
        }
        Ok(stats)
    }

    /// Returns a point-in-time snapshot of pool allocation and recycle counters.
    #[must_use]
    pub fn stats(&self) -> WalPoolStats {
        let recycled_available = self.recycled.lock().expect("wal recycle mutex").len();
        WalPoolStats {
            allocated_fresh: self.allocated_fresh.load(Ordering::Relaxed),
            reused_recycled: self.reused_recycled.load(Ordering::Relaxed),
            retired_recycled: self.retired_recycled.load(Ordering::Relaxed),
            retired_deleted: self.retired_deleted.load(Ordering::Relaxed),
            recycled_available,
            orphan_temps_cleaned: self.orphan_temps_cleaned.load(Ordering::Relaxed),
        }
    }

    fn pop_recycled_path(&self) -> Option<PathBuf> {
        self.recycled.lock().expect("wal recycle mutex").pop_front()
    }

    fn has_recycle_capacity(&self) -> bool {
        self.recycled.lock().expect("wal recycle mutex").len() < self.config.max_recycled_segments
    }

    fn push_recycled_if_room(&self, path: PathBuf) -> bool {
        let mut guard = self.recycled.lock().expect("wal recycle mutex");
        if guard.len() < self.config.max_recycled_segments {
            guard.push_back(path);
            true
        } else {
            false
        }
    }

    /// Returns `true` when the caller should delete `path` because the pool is full.
    fn try_register_recycled_path(&self, path: PathBuf) -> bool {
        let mut guard = self.recycled.lock().expect("wal recycle mutex");
        if guard.iter().any(|existing| existing == &path) {
            return false;
        }
        if guard.len() < self.config.max_recycled_segments {
            guard.push_back(path);
            false
        } else {
            true
        }
    }
}

/// Scans `wal_dir` for active `wal_<gen:016x>.qwal` segments with `gen >= min_wal_gen` in
/// strictly ascending order and replays them through [`WalReplayReader::replay_segment_file`].
pub async fn replay_wal_dir<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    wal_dir: &Path,
    shard_uuid: [u8; 16],
    min_wal_gen: u64,
    options: WalReplayOptions,
) -> QuorixResult<WalReplayResult> {
    let active = list_active_segments_in_dir(io, wal_dir).await?;
    let mut reader = WalReplayReader::with_options(shard_uuid, options);

    for (wal_gen, path) in active {
        if wal_gen < min_wal_gen {
            continue;
        }
        let file = io.open_direct(&path, OpenFlags::read_only()).await?;
        reader
            .replay_segment_file(wal_gen, &file, buf_pool)
            .await
            .map_err(QuorixError::from)?;
    }

    Ok(reader.finish())
}

/// Durably zeroes every accepted torn tail range from `tail.offset` to the segment's end and
/// calls `fsync()` on each modified file, preserving preallocated segment sizes while ensuring
/// the same torn tail is never re-judged across later crashes.
pub async fn zero_torn_tails<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    wal_dir: &Path,
    torn_tails: &[WalTornTail],
) -> QuorixResult<()> {
    const ZERO_CHUNK_BYTES: usize = 1024 * 1024;
    // Zero highest generation first so a crash between files never leaves a later segment
    // starting with an orphan CONT_MID/CONT_END behind a zeroed earlier CONT_START.
    let mut ordered: Vec<&WalTornTail> = torn_tails.iter().collect();
    ordered.sort_unstable_by(|a, b| {
        b.wal_gen
            .cmp(&a.wal_gen)
            .then_with(|| a.offset.cmp(&b.offset))
    });
    for tail in ordered {
        let path = wal_dir.join(wal_segment_filename(tail.wal_gen));
        let file = match io.open_direct(&path, OpenFlags::read_write()).await {
            Ok(f) => f,
            Err(QuorixError::Io { reason, .. })
                if reason.to_ascii_lowercase().contains("no such file")
                    || reason.to_ascii_lowercase().contains("not found") =>
            {
                continue;
            }
            Err(err) => return Err(err),
        };
        let file_len = file.len().await?;
        if file_len <= tail.offset {
            continue;
        }
        let mut pos = tail.offset - (tail.offset % WAL_BLOCK_SIZE as u64);
        while pos < file_len {
            let rem = file_len - pos;
            let chunk = rem.min(ZERO_CHUNK_BYTES as u64) as usize;
            let aligned = chunk.next_multiple_of(WAL_BLOCK_SIZE);
            let mut buf = buf_pool.acquire(aligned);
            buf.zero_all();
            buf.set_len(aligned);
            let sync = if pos + aligned as u64 >= file_len {
                SyncMode::Dsync
            } else {
                SyncMode::None
            };
            let (res, returned) = file.write_at(pos, buf, sync).await;
            drop(returned);
            let written = res?;
            if written == 0 || !written.is_multiple_of(WAL_BLOCK_SIZE) {
                return Err(QuorixError::Io {
                    reason: format!(
                        "short or unaligned write in zero_torn_tails at gen {} offset {pos}: expected {aligned}, wrote {written}",
                        tail.wal_gen
                    ),
                    caused_by: None,
                });
            }
            pos = pos.saturating_add(written as u64);
        }
        file.fsync().await?;
    }
    Ok(())
}

async fn list_active_segments_in_dir<S: StorageIo>(
    io: &S,
    wal_dir: &Path,
) -> QuorixResult<Vec<(u64, PathBuf)>> {
    let entries = io.read_dir(wal_dir).await?;
    let mut active = Vec::new();
    for path in entries {
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && let Some(wal_gen) = parse_wal_segment_filename(name)
        {
            active.push((wal_gen, path));
        }
    }
    active.sort_unstable_by_key(|(wal_gen, _)| *wal_gen);
    Ok(active)
}

#[cfg(test)]
mod tests {
    use quorix_common::{PrimaryTerm, SeqNo};

    use super::*;
    use crate::traits::SyncMode;
    use crate::wal::codec::{WalRecord, WalWriteCursor};
    use crate::wal::test_io::{IoEvent, MemStorageIo};

    fn run_current_thread<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio current_thread runtime")
            .block_on(fut)
    }

    #[test]
    fn canonical_filename_format_and_strict_parsing() {
        assert_eq!(wal_segment_filename(0), "wal_0000000000000000.qwal");
        assert_eq!(wal_segment_filename(1), "wal_0000000000000001.qwal");
        assert_eq!(
            wal_segment_filename(0x01ab_cdef),
            "wal_0000000001abcdef.qwal"
        );
        assert_eq!(wal_segment_filename(u64::MAX), "wal_ffffffffffffffff.qwal");

        assert_eq!(
            parse_wal_segment_filename("wal_0000000000000000.qwal"),
            Some(0)
        );
        assert_eq!(
            parse_wal_segment_filename("wal_0000000001abcdef.qwal"),
            Some(0x01ab_cdef)
        );
        assert_eq!(
            parse_wal_segment_filename("wal_ffffffffffffffff.qwal"),
            Some(u64::MAX)
        );

        // Reject uppercase hex, wrong lengths, plus signs, recycle/temp names.
        for bad in [
            "wal_0000000001ABCDEF.qwal",
            "wal_000000000000001.qwal",
            "wal_00000000000000001.qwal",
            "wal_+000000000000001.qwal",
            "wal_recycle_0000000000000001.qwal",
            "wal_alloc_0000000000000001.tmp",
            "wal_0000000000000001.qwal.tmp",
            "wal_000000000000000g.qwal",
            "other.qwal",
        ] {
            assert_eq!(parse_wal_segment_filename(bad), None, "should reject {bad}");
        }

        assert_eq!(wal_recycle_filename(7), "wal_recycle_0000000000000007.qwal");
        assert_eq!(
            parse_wal_recycle_filename("wal_recycle_0000000000000007.qwal"),
            Some(7)
        );
        assert_eq!(
            parse_wal_recycle_filename("wal_recycle_000000000000000A.qwal"),
            None
        );

        assert_eq!(
            wal_alloc_temp_filename(42),
            "wal_alloc_000000000000002a.tmp"
        );
        assert!(is_wal_alloc_temp_filename("wal_alloc_000000000000002a.tmp"));
        assert!(is_wal_alloc_temp_filename("wal_alloc_custom.tmp"));
        assert!(!is_wal_alloc_temp_filename("wal_alloc_.tmp"));
        assert!(!is_wal_alloc_temp_filename("wal_0000000000000001.qwal"));
    }

    #[test]
    fn config_validation_rejects_zero_and_unaligned_sizes() {
        let defaults = WalSegmentPoolConfig::default();
        assert_eq!(defaults.segment_size, DEFAULT_WAL_SEGMENT_SIZE);
        assert_eq!(
            defaults.max_recycled_segments,
            DEFAULT_MAX_RECYCLED_SEGMENTS
        );
        defaults.validate().expect("default valid");

        for bad in [
            0u64,
            1,
            512,
            WAL_BLOCK_SIZE as u64 - 1,
            WAL_BLOCK_SIZE as u64 + 1,
        ] {
            let err = WalSegmentPoolConfig::default()
                .with_segment_size(bad)
                .validate()
                .expect_err("must reject invalid segment_size");
            assert!(matches!(err, QuorixError::IllegalArgument { .. }));
        }
    }

    #[test]
    fn allocate_retire_recycle_without_rezeroing_and_resize_on_mismatch() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal");
            let seg_size = (WAL_BLOCK_SIZE * 2) as u64;
            let pool = WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(seg_size)
                    .with_max_recycled_segments(2),
            )
            .expect("pool");

            // Fresh allocation zero-fills via temp file, fsyncs, renames, and fsyncs dir.
            let seg1 = pool.acquire_segment(1).await.expect("seg1");
            assert!(!seg1.reused);
            assert_eq!(seg1.path, wal_dir.join(wal_segment_filename(1)));
            assert_eq!(seg1.file.len().await.expect("len"), seg_size);

            // Stamp non-zero sentinel bytes into seg1.
            let mut dirty = buf_pool.acquire(WAL_BLOCK_SIZE);
            dirty.resize(WAL_BLOCK_SIZE, 0x5A);
            let (res, _) = seg1.file.write_at(0, dirty, SyncMode::Dsync).await;
            assert_eq!(res.expect("write"), WAL_BLOCK_SIZE);
            drop(seg1);

            let seg2 = pool.acquire_segment(2).await.expect("seg2");
            let seg3 = pool.acquire_segment(3).await.expect("seg3");
            let seg4 = pool.acquire_segment(4).await.expect("seg4");
            drop((seg2, seg3, seg4));

            let active = pool.list_active_segments().await.expect("list");
            assert_eq!(
                active.iter().map(|(g, _)| *g).collect::<Vec<_>>(),
                vec![1, 2, 3, 4]
            );

            // Retire gens 1, 2, 3 with max_recycled_segments=2 -> 2 recycled, 1 deleted.
            io.clear_events();
            let retired = pool.retire_obsolete_segments(4).await.expect("retire");
            assert_eq!(
                retired,
                RetireStats {
                    recycled: 2,
                    deleted: 1
                }
            );
            assert_eq!(retired.total(), 3);
            let events = io.take_events();
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, IoEvent::FsyncDir { dir } if dir == &wal_dir))
            );
            let active_after = pool.list_active_segments().await.expect("list after");
            assert_eq!(
                active_after.iter().map(|(g, _)| *g).collect::<Vec<_>>(),
                vec![4]
            );

            // Reusing gen 1's recycled file must NOT re-zero its bytes.
            io.clear_events();
            let seg5 = pool.acquire_segment(5).await.expect("seg5");
            assert!(seg5.reused);
            let reuse_events = io.take_events();
            assert!(
                !reuse_events
                    .iter()
                    .any(|e| matches!(e, IoEvent::PreallocateZeroed { .. })),
                "recycle fast path must not re-zero equal-sized segments"
            );
            let raw = io.file_bytes(&seg5.path).expect("seg5 bytes");
            assert_eq!(raw[0], 0x5A);
            drop(seg5);

            // Seed a wrongly sized recycled file and ensure acquire_segment repairs it.
            let bad_recycled = wal_dir.join(wal_recycle_filename(99));
            io.seed_file(bad_recycled, vec![0xEE; WAL_BLOCK_SIZE]);
            // Drain the one remaining normal recycled file first.
            let _seg6 = pool.acquire_segment(6).await.expect("seg6");
            pool.cleanup_orphan_temps().await.expect("reload");

            io.clear_events();
            let seg7 = pool.acquire_segment(7).await.expect("seg7");
            assert!(seg7.reused);
            assert_eq!(seg7.file.len().await.expect("seg7 len"), seg_size);
            let repair_events = io.take_events();
            assert!(
                repair_events.iter().any(
                    |e| matches!(e, IoEvent::PreallocateZeroed { len, .. } if *len == seg_size)
                )
            );
            assert!(
                repair_events
                    .iter()
                    .any(|e| matches!(e, IoEvent::Fsync { .. }))
            );

            let stats = pool.stats();
            assert_eq!(stats.allocated_fresh, 4);
            assert_eq!(stats.reused_recycled, 3);
            assert_eq!(stats.retired_recycled, 2);
            assert_eq!(stats.retired_deleted, 1);
            assert_eq!(stats.recycled_available, 0);

            // Failure during fresh preallocation cleans up temp file.
            io.fail_next_preallocate(QuorixError::Io {
                reason: "injected ENOSPC".to_owned(),
                caused_by: None,
            });
            assert!(pool.acquire_segment(8).await.is_err());
            let entries = io.read_dir(&wal_dir).await.expect("read_dir");
            assert!(!entries.iter().any(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(is_wal_alloc_temp_filename)
            }));
        });
    }

    #[test]
    fn cleanup_orphan_temps_reloads_recycled_and_advances_nonce() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(2);
            let wal_dir = PathBuf::from("/wal");
            let seg_size = WAL_BLOCK_SIZE as u64;

            io.seed_file(wal_dir.join("wal_alloc_0000000000000001.tmp"), vec![0; 128]);
            io.seed_file(wal_dir.join("wal_alloc_stray.tmp"), vec![0; 64]);
            io.seed_file(
                wal_dir.join(wal_recycle_filename(10)),
                vec![0; seg_size as usize],
            );
            io.seed_file(
                wal_dir.join(wal_recycle_filename(50)),
                vec![0; seg_size as usize],
            );
            io.seed_file(
                wal_dir.join(wal_recycle_filename(70)),
                vec![0; seg_size as usize],
            );

            let pool = WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size(seg_size)
                    .with_max_recycled_segments(2),
            )
            .expect("pool");

            let cleaned = pool.cleanup_orphan_temps().await.expect("cleanup");
            assert_eq!(cleaned, 2);
            let stats = pool.stats();
            assert_eq!(stats.orphan_temps_cleaned, 2);
            assert_eq!(stats.recycled_available, 2);

            // Second cleanup with nothing removed does not call fsync_dir.
            io.clear_events();
            assert_eq!(pool.cleanup_orphan_temps().await.expect("cleanup 2"), 0);
            assert!(
                !io.take_events()
                    .iter()
                    .any(|e| matches!(e, IoEvent::FsyncDir { .. }))
            );

            // Retiring an active segment after reload uses a nonce > 70 (no collision).
            let active = pool.acquire_segment(1).await.expect("reuse 10");
            assert!(active.reused);
            drop(active);
            let active2 = pool.acquire_segment(2).await.expect("reuse 50");
            assert!(active2.reused);
            drop(active2);

            let retired = pool.retire_obsolete_segments(2).await.expect("retire 1");
            assert_eq!(
                retired,
                RetireStats {
                    recycled: 1,
                    deleted: 0
                }
            );
            let entries = io.read_dir(&wal_dir).await.expect("read_dir");
            let recycled_ids: Vec<u64> = entries
                .iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                .filter_map(parse_wal_recycle_filename)
                .collect();
            assert_eq!(recycled_ids.len(), 1);
            assert!(recycled_ids[0] > 70);
        });
    }

    #[test]
    fn replay_wal_dir_filters_min_gen_and_ignores_non_active_files() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(2);
            let wal_dir = PathBuf::from("/wal");
            let shard = [0x91; 16];
            let seg_size = WAL_BLOCK_SIZE as u64;

            let mut cursor = WalWriteCursor::new(shard, 1, 1, seg_size).expect("cursor");
            let rec1 = WalRecord::index(
                SeqNo::new(1).expect("seq 1"),
                PrimaryTerm::INITIAL,
                1,
                None,
                "d1",
                b"{}".to_vec(),
            );
            let rec2 = WalRecord::index(
                SeqNo::new(2).expect("seq 2"),
                PrimaryTerm::INITIAL,
                1,
                None,
                "d2",
                b"{}".to_vec(),
            );
            let f1 = cursor
                .encode_records(1, std::slice::from_ref(&rec1))
                .expect("f1");
            let f2 = cursor
                .encode_records(1, std::slice::from_ref(&rec2))
                .expect("f2");

            io.seed_file(wal_dir.join(wal_segment_filename(1)), f1[0].bytes.clone());
            io.seed_file(wal_dir.join(wal_segment_filename(2)), f2[0].bytes.clone());
            io.seed_file(
                wal_dir.join(wal_recycle_filename(9)),
                vec![0xFF; WAL_BLOCK_SIZE],
            );
            io.seed_file(
                wal_dir.join("wal_alloc_0000000000000009.tmp"),
                vec![0xFF; 64],
            );

            let replay_all = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay all");
            assert!(replay_all.is_clean());
            assert_eq!(replay_all.into_records(), vec![rec1, rec2.clone()]);

            let replay_from_2 = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                2,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay from 2");
            assert!(replay_from_2.is_clean());
            assert_eq!(replay_from_2.into_records(), vec![rec2]);
        });
    }

    #[test]
    fn zero_torn_tails_retries_aligned_short_writes_and_rejects_zero_or_unaligned() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::aligned_buf::AlignedBuf;
        use crate::wal::reader::TruncationReason;
        use crate::wal::test_io::MemFile;

        #[derive(Clone)]
        enum WriteMode {
            ShortAligned(usize),
            Zero,
            Unaligned(usize),
        }

        struct ShortWriteFile {
            inner: MemFile,
            buf_pool: Arc<AlignedBufPool>,
            mode: WriteMode,
            calls: Arc<AtomicUsize>,
        }

        impl RandomReadWrite for ShortWriteFile {
            async fn read_at(
                &self,
                offset: u64,
                len: usize,
                buf: AlignedBuf,
            ) -> (QuorixResult<usize>, AlignedBuf) {
                self.inner.read_at(offset, len, buf).await
            }

            async fn read_batch(
                &self,
                ops: Vec<(u64, usize, AlignedBuf)>,
            ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
                self.inner.read_batch(ops).await
            }

            async fn write_at(
                &self,
                offset: u64,
                mut buf: AlignedBuf,
                sync: SyncMode,
            ) -> (QuorixResult<usize>, AlignedBuf) {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                match self.mode {
                    WriteMode::ShortAligned(limit) => {
                        let take = buf.len().min(limit);
                        let mut partial = self.buf_pool.acquire(take);
                        partial.copy_from_slice(&buf.as_slice()[..take]);
                        let (res, _) = self.inner.write_at(offset, partial, sync).await;
                        buf.clear();
                        (res, buf)
                    }
                    WriteMode::Zero => (Ok(0), buf),
                    WriteMode::Unaligned(limit) => {
                        let want = if n == 0 { limit } else { buf.len() };
                        (Ok(want), buf)
                    }
                }
            }

            async fn fsync(&self) -> QuorixResult<()> {
                self.inner.fsync().await
            }

            async fn len(&self) -> QuorixResult<u64> {
                self.inner.len().await
            }
        }

        struct ShortWriteIo {
            inner: Arc<MemStorageIo>,
            buf_pool: Arc<AlignedBufPool>,
            mode: WriteMode,
            calls: Arc<AtomicUsize>,
        }

        impl StorageIo for ShortWriteIo {
            type File = ShortWriteFile;

            async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
                let inner = self.inner.open_direct(path, flags).await?;
                Ok(ShortWriteFile {
                    inner,
                    buf_pool: Arc::clone(&self.buf_pool),
                    mode: self.mode.clone(),
                    calls: Arc::clone(&self.calls),
                })
            }

            async fn open_buffered(
                &self,
                path: &Path,
                flags: OpenFlags,
            ) -> QuorixResult<Self::File> {
                let inner = self.inner.open_buffered(path, flags).await?;
                Ok(ShortWriteFile {
                    inner,
                    buf_pool: Arc::clone(&self.buf_pool),
                    mode: self.mode.clone(),
                    calls: Arc::clone(&self.calls),
                })
            }

            async fn mmap_read_only(
                &self,
                path: &Path,
            ) -> QuorixResult<crate::mmap_slice::MmapSlice> {
                self.inner.mmap_read_only(path).await
            }

            async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
                self.inner.preallocate_zeroed(&file.inner, len).await
            }

            async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
                self.inner.atomic_rename(from, to).await
            }

            async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
                self.inner.fsync_dir(dir).await
            }

            async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
                self.inner.remove_file(path).await
            }

            async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
                self.inner.read_dir(dir).await
            }
        }

        run_current_thread(async {
            let wal_dir = PathBuf::from("/wal");
            let seg_path = wal_dir.join(wal_segment_filename(1));
            let buf_pool = AlignedBufPool::with_capacity(2);
            let tails = [WalTornTail {
                wal_gen: 1,
                offset: WAL_BLOCK_SIZE as u64,
                dropped_bytes: (WAL_BLOCK_SIZE * 2) as u64,
                reason: TruncationReason::BadMagic { found: [0; 4] },
            }];

            // 1. Aligned short write (4 KB at a time for an 8 KB tail) retries to completion.
            let mem = Arc::new(MemStorageIo::new());
            mem.seed_file(seg_path.clone(), vec![0xAB; WAL_BLOCK_SIZE * 3]);
            let calls = Arc::new(AtomicUsize::new(0));
            let short_io = ShortWriteIo {
                inner: Arc::clone(&mem),
                buf_pool: Arc::clone(&buf_pool),
                mode: WriteMode::ShortAligned(WAL_BLOCK_SIZE),
                calls: Arc::clone(&calls),
            };
            zero_torn_tails(&short_io, &buf_pool, &wal_dir, &tails)
                .await
                .expect("aligned short writes must retry to completion");
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            let bytes = mem.file_bytes(&seg_path).expect("bytes");
            assert!(bytes[..WAL_BLOCK_SIZE].iter().all(|&b| b == 0xAB));
            assert!(bytes[WAL_BLOCK_SIZE..].iter().all(|&b| b == 0));

            // 2. Zero-byte write fails loudly instead of looping forever.
            let mem_zero = Arc::new(MemStorageIo::new());
            mem_zero.seed_file(seg_path.clone(), vec![0xCD; WAL_BLOCK_SIZE * 2]);
            let zero_io = ShortWriteIo {
                inner: Arc::clone(&mem_zero),
                buf_pool: Arc::clone(&buf_pool),
                mode: WriteMode::Zero,
                calls: Arc::new(AtomicUsize::new(0)),
            };
            let err = zero_torn_tails(&zero_io, &buf_pool, &wal_dir, &tails)
                .await
                .expect_err("0-byte write must fail");
            assert!(matches!(err, QuorixError::Io { .. }));

            // 3. Unaligned short write fails loudly.
            let mem_unaligned = Arc::new(MemStorageIo::new());
            mem_unaligned.seed_file(seg_path.clone(), vec![0xEF; WAL_BLOCK_SIZE * 2]);
            let unaligned_io = ShortWriteIo {
                inner: Arc::clone(&mem_unaligned),
                buf_pool: Arc::clone(&buf_pool),
                mode: WriteMode::Unaligned(512),
                calls: Arc::new(AtomicUsize::new(0)),
            };
            let err = zero_torn_tails(&unaligned_io, &buf_pool, &wal_dir, &tails)
                .await
                .expect_err("unaligned short write must fail");
            assert!(matches!(err, QuorixError::Io { .. }));
        });
    }
}
