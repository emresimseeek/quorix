//! Deterministic [`WalWriter`] and lock-free MPSC [`GroupCommitWal`].
//!
//! Single-frame writes execute in strictly ONE `write_at(..., SyncMode::Dsync)` round-trip with
//! zero preceding `fsync()` calls. Multi-frame `CONTINUATION` chains enforce strict durability
//! ordering: prior fragments are `fsync()`'d before rotating to a new segment, and same-segment
//! `CONT_END` commits the whole segment via `SyncMode::Dsync` (incomplete or reordered chains are
//! discarded by CRC/XXH3/LSN checks during replay).

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use tokio::sync::{Notify, oneshot};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};
use crate::wal::codec::{
    DEFAULT_WAL_SEGMENT_SIZE, WAL_BLOCK_SIZE, WAL_FRAME_HEADER_LEN, WAL_TRAILER_LEN,
    WalFrameLayout, WalRecord, WalWriteCursor, encode_records,
};
use crate::wal::segment_pool::{RetireStats, WalSegmentPool};

/// Default maximum encoded frame size (`1 MiB`), matching `AlignedBufPool`'s largest size class.
pub const DEFAULT_MAX_FRAME_BYTES: usize = 1024 * 1024;

/// Default maximum number of logical [`WalRecord`] entries coalesced into one group-commit batch.
pub const DEFAULT_MAX_BATCH_OPS: usize = 8192;

/// Default maximum payload bytes coalesced into one single-frame group-commit batch (`1 MiB - 48`).
pub const DEFAULT_MAX_BATCH_PAYLOAD_BYTES: usize =
    DEFAULT_MAX_FRAME_BYTES - (WAL_FRAME_HEADER_LEN + WAL_TRAILER_LEN);

/// Default bounded capacity of the lock-free MPSC submission queue.
pub const DEFAULT_QUEUE_CAPACITY: usize = 4096;

/// Configuration for [`WalWriter`] and [`GroupCommitWal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupCommitConfig {
    /// Owning shard UUID bound into every frame's contextual `XXH3-64` trailer.
    pub shard_uuid: [u8; 16],
    /// Initial or resumed WAL segment generation (`wal_<gen:016x>.qwal`).
    pub initial_wal_gen: u64,
    /// Next frame LSN to assign.
    pub initial_lsn: u64,
    /// Initial 4KB-aligned write offset inside `initial_wal_gen` (`0` allocates a new segment).
    pub initial_offset: u64,
    /// Fixed segment size in bytes (must match [`WalSegmentPoolConfig::segment_size`]).
    pub segment_size: u64,
    /// Maximum single frame size in bytes (positive 4KB multiple `<= segment_size`).
    pub max_frame_bytes: usize,
    /// Maximum number of [`WalRecord`] entries packed into one coalesced batch.
    pub max_batch_ops: usize,
    /// Maximum combined encoded payload bytes packed into one coalesced single-frame batch.
    pub max_batch_payload_bytes: usize,
    /// Bounded capacity of the lock-free `ArrayQueue` connecting producers to the writer task.
    pub queue_capacity: usize,
    /// Optional linger window to gather additional writers before flushing a partial batch.
    pub max_linger: Duration,
}

impl GroupCommitConfig {
    /// Constructs defaults targeting `shard_uuid` (`64 MiB` segments, `1 MiB` frames, zero linger).
    #[must_use]
    pub const fn new(shard_uuid: [u8; 16]) -> Self {
        Self {
            shard_uuid,
            initial_wal_gen: 1,
            initial_lsn: 1,
            initial_offset: 0,
            segment_size: DEFAULT_WAL_SEGMENT_SIZE,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            max_batch_ops: DEFAULT_MAX_BATCH_OPS,
            max_batch_payload_bytes: DEFAULT_MAX_BATCH_PAYLOAD_BYTES,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
            max_linger: Duration::ZERO,
        }
    }

    /// Overrides `initial_wal_gen`.
    #[must_use]
    pub const fn with_initial_wal_gen(mut self, initial_wal_gen: u64) -> Self {
        self.initial_wal_gen = initial_wal_gen;
        self
    }

    /// Overrides `initial_lsn`.
    #[must_use]
    pub const fn with_initial_lsn(mut self, initial_lsn: u64) -> Self {
        self.initial_lsn = initial_lsn;
        self
    }

    /// Overrides `initial_offset` (must be aligned to [`WAL_BLOCK_SIZE`] and `<= segment_size`).
    #[must_use]
    pub const fn with_initial_offset(mut self, initial_offset: u64) -> Self {
        self.initial_offset = initial_offset;
        self
    }

    /// Overrides `segment_size`.
    #[must_use]
    pub const fn with_segment_size(mut self, segment_size: u64) -> Self {
        self.segment_size = segment_size;
        self
    }

    /// Overrides `max_frame_bytes`.
    #[must_use]
    pub const fn with_max_frame_bytes(mut self, max_frame_bytes: usize) -> Self {
        self.max_frame_bytes = max_frame_bytes;
        self
    }

    /// Overrides `max_batch_ops`.
    #[must_use]
    pub const fn with_max_batch_ops(mut self, max_batch_ops: usize) -> Self {
        self.max_batch_ops = max_batch_ops;
        self
    }

    /// Overrides `max_batch_payload_bytes`.
    #[must_use]
    pub const fn with_max_batch_payload_bytes(mut self, max_batch_payload_bytes: usize) -> Self {
        self.max_batch_payload_bytes = max_batch_payload_bytes;
        self
    }

    /// Overrides `queue_capacity`.
    #[must_use]
    pub const fn with_queue_capacity(mut self, queue_capacity: usize) -> Self {
        self.queue_capacity = queue_capacity;
        self
    }

    /// Overrides `max_linger`.
    #[must_use]
    pub const fn with_max_linger(mut self, max_linger: Duration) -> Self {
        self.max_linger = max_linger;
        self
    }

    /// Validates all alignment, sizing, and capacity invariants.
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
        if self.max_frame_bytes < WAL_BLOCK_SIZE
            || !self.max_frame_bytes.is_multiple_of(WAL_BLOCK_SIZE)
            || (self.max_frame_bytes as u64) > self.segment_size
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "WAL max_frame_bytes ({}) must be a positive multiple of {WAL_BLOCK_SIZE} and <= segment_size ({})",
                    self.max_frame_bytes, self.segment_size
                ),
            });
        }
        if !self.initial_offset.is_multiple_of(WAL_BLOCK_SIZE as u64)
            || self.initial_offset > self.segment_size
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "WAL initial_offset ({}) must be a multiple of {WAL_BLOCK_SIZE} and <= segment_size ({})",
                    self.initial_offset, self.segment_size
                ),
            });
        }
        if self.max_batch_ops == 0 || u32::try_from(self.max_batch_ops).is_err() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "WAL max_batch_ops ({}) must be in 1..={}",
                    self.max_batch_ops,
                    u32::MAX
                ),
            });
        }
        if self.max_batch_payload_bytes == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "WAL max_batch_payload_bytes must be >= 1".to_owned(),
            });
        }
        if self.queue_capacity == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "WAL queue_capacity must be >= 1".to_owned(),
            });
        }
        Ok(())
    }

    fn effective_max_batch_payload_bytes(&self) -> QuorixResult<usize> {
        let frame_max = WalFrameLayout::max_payload_for_frame_bytes(self.max_frame_bytes)
            .map_err(QuorixError::from)?;
        Ok(self.max_batch_payload_bytes.min(frame_max))
    }
}

/// Durable completion receipt returned after a WAL commit succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalCommitReceipt {
    /// Generation holding the first frame of this commit.
    pub start_wal_gen: u64,
    /// Byte offset of the first frame inside `start_wal_gen`.
    pub start_frame_offset: u64,
    /// Generation holding the final frame of this commit.
    pub end_wal_gen: u64,
    /// Byte offset of the final frame inside `end_wal_gen`.
    pub end_frame_offset: u64,
    /// LSN assigned to the first frame of this commit.
    pub start_lsn: u64,
    /// LSN assigned to the final frame of this commit.
    pub end_lsn: u64,
    /// Primary term stamped into the frame header(s).
    pub term: u64,
    /// Total physical frames written (`1` for standalone, `>= 2` for `CONTINUATION`).
    pub frame_count: usize,
    /// Total 4KB-aligned bytes written across all frames in this commit.
    pub bytes_written: u64,
    /// Number of producer requests coalesced into the batch that wrote this commit.
    pub coalesced_requests: usize,
}

/// Point-in-time telemetry snapshot exposed by [`GroupCommitWal::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GroupCommitStats {
    /// Total durable write batches committed (standalone frames or continuation chains).
    pub batches_committed: u64,
    /// Total producer requests acknowledged.
    pub requests_committed: u64,
    /// Total logical [`WalRecord`] entries acknowledged.
    pub records_committed: u64,
    /// Total physical 4KB-aligned frames written.
    pub frames_written: u64,
    /// Total unpadded record payload bytes written.
    pub payload_bytes_written: u64,
    /// Total 4KB-aligned bytes written to storage.
    pub aligned_bytes_written: u64,
    /// Total WAL segment rotations performed after open/resume.
    pub segment_rotations: u64,
    /// Total non-blocking `try_append*` submissions rejected with `429`.
    pub rejected_requests: u64,
    /// Total multi-frame `CONTINUATION` chains committed.
    pub continuation_chains: u64,
}

/// Low-level deterministic WAL writer backed by [`WalSegmentPool`] and [`WalWriteCursor`].
///
/// Designed for direct unit tests and deterministic simulation testing (`SimStorageIo`)
/// without spawning background tasks.
pub struct WalWriter<S: StorageIo> {
    pool: Arc<WalSegmentPool<S>>,
    cursor: WalWriteCursor,
    active_wal_gen: u64,
    active_file: Option<S::File>,
    active_reused: bool,
    last_committed_lsn: Option<u64>,
    segment_rotations: u64,
    frames_written: u64,
    payload_bytes_written: u64,
    aligned_bytes_written: u64,
    continuation_chains: u64,
    poisoned: bool,
}

impl<S: StorageIo> fmt::Debug for WalWriter<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WalWriter")
            .field("active_wal_gen", &self.active_wal_gen)
            .field("has_active_file", &self.active_file.is_some())
            .field("frame_offset", &self.cursor.frame_offset())
            .field("next_lsn", &self.cursor.next_lsn())
            .field("last_committed_lsn", &self.last_committed_lsn)
            .field("active_reused", &self.active_reused)
            .field("segment_rotations", &self.segment_rotations)
            .field("frames_written", &self.frames_written)
            .field("continuation_chains", &self.continuation_chains)
            .finish()
    }
}

impl<S: StorageIo> WalWriter<S> {
    /// Opens a writer at `(config.initial_wal_gen, config.initial_offset, config.initial_lsn)`.
    ///
    /// When `initial_offset == 0`, segment creation is deferred until the first write so idle or
    /// restarted shards leave no empty `.qwal` files behind. When `initial_offset > 0`, opens the
    /// existing segment in-place without preallocating or zeroing existing prefix bytes
    /// `0..initial_offset`.
    pub async fn open(
        pool: Arc<WalSegmentPool<S>>,
        config: GroupCommitConfig,
    ) -> QuorixResult<Self> {
        config.validate()?;
        if pool.config().segment_size != config.segment_size {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "GroupCommitConfig segment_size ({}) does not match WalSegmentPool segment_size ({})",
                    config.segment_size,
                    pool.config().segment_size
                ),
            });
        }

        let cursor = WalWriteCursor::new(
            config.shard_uuid,
            config.initial_wal_gen,
            config.initial_lsn,
            config.segment_size,
        )
        .map_err(QuorixError::from)?
        .with_max_frame_bytes(config.max_frame_bytes)
        .map_err(QuorixError::from)?
        .with_frame_offset(config.initial_offset)
        .map_err(QuorixError::from)?;

        let (active_file, active_reused) = if config.initial_offset == 0 {
            (None, false)
        } else {
            let path = pool.segment_path(config.initial_wal_gen);
            let file = pool
                .io()
                .open_direct(&path, OpenFlags::read_write())
                .await?;
            let len = file.len().await?;
            if len < config.initial_offset {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "cannot resume WAL gen {} at offset {} beyond file length {}",
                        config.initial_wal_gen, config.initial_offset, len
                    ),
                    caused_by: None,
                });
            }
            if len > config.segment_size {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "WAL gen {} length {} exceeds configured segment_size {}",
                        config.initial_wal_gen, len, config.segment_size
                    ),
                    caused_by: None,
                });
            }
            (Some(file), false)
        };

        let last_committed_lsn = (config.initial_lsn > 1).then_some(config.initial_lsn - 1);

        Ok(Self {
            pool,
            cursor,
            active_wal_gen: config.initial_wal_gen,
            active_file,
            active_reused,
            last_committed_lsn,
            segment_rotations: 0,
            frames_written: 0,
            payload_bytes_written: 0,
            aligned_bytes_written: 0,
            continuation_chains: 0,
            poisoned: false,
        })
    }

    /// Returns `true` after a failed append whose partial frames could not be durably zeroed.
    /// Once poisoned, all further appends fail with `ServiceUnavailable` (`503`) until reopen.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    async fn cleanup_failed_append(
        &self,
        touched_spans: &[(u64, u64, u64)],
        staged_segments: &[(u64, S::File, bool)],
    ) -> QuorixResult<()> {
        const ZERO_CHUNK_BYTES: usize = 1024 * 1024;
        let mut ordered = touched_spans.to_vec();
        ordered.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for (wal_gen, start_off, end_off) in ordered {
            let file = staged_segments
                .iter()
                .find(|(g, _, _)| *g == wal_gen)
                .map(|(_, f, _)| f)
                .or_else(|| {
                    (wal_gen == self.active_wal_gen).then_some(self.active_file.as_ref())?
                })
                .ok_or_else(|| QuorixError::Io {
                    reason: format!(
                        "missing open file handle while cleaning failed WAL append at gen {wal_gen}"
                    ),
                    caused_by: None,
                })?;
            let aligned_start = start_off - (start_off % WAL_BLOCK_SIZE as u64);
            let file_len = file.len().await?;
            let target_end = end_off
                .next_multiple_of(WAL_BLOCK_SIZE as u64)
                .min(file_len);
            let mut pos = aligned_start;
            while pos < target_end {
                let rem = target_end - pos;
                let chunk = rem.min(ZERO_CHUNK_BYTES as u64) as usize;
                let aligned = chunk.next_multiple_of(WAL_BLOCK_SIZE);
                let mut buf = self.pool.buf_pool().acquire(aligned);
                buf.zero_all();
                buf.set_len(aligned);
                let sync = if pos + aligned as u64 >= target_end {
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
                            "short or unaligned write while cleaning failed WAL append at gen {wal_gen} offset {pos}: expected {aligned}, wrote {written}"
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

    async fn remove_staged_after_cleanup(
        &self,
        staged_segments: Vec<(u64, S::File, bool)>,
    ) -> QuorixResult<()> {
        let mut to_remove: Vec<u64> = staged_segments
            .iter()
            .filter(|(g, _, _)| *g != self.active_wal_gen || self.active_file.is_none())
            .map(|(g, _, _)| *g)
            .collect();
        drop(staged_segments);
        if to_remove.is_empty() {
            return Ok(());
        }
        to_remove.sort_unstable_by(|a, b| b.cmp(a));
        for wal_gen in to_remove {
            let path = self.pool.segment_path(wal_gen);
            if let Err(err) = self.pool.io().remove_file(&path).await {
                let low = err.to_string().to_ascii_lowercase();
                if !low.contains("no such file") && !low.contains("not found") {
                    return Err(err);
                }
            }
        }
        self.pool.io().fsync_dir(self.pool.wal_dir()).await?;
        Ok(())
    }

    /// Resumes writing at `(wal_gen, frame_offset)` with the next frame assigned `next_lsn`.
    pub async fn resume(
        pool: Arc<WalSegmentPool<S>>,
        config: GroupCommitConfig,
        wal_gen: u64,
        frame_offset: u64,
        next_lsn: u64,
    ) -> QuorixResult<Self> {
        Self::open(
            pool,
            config
                .with_initial_wal_gen(wal_gen)
                .with_initial_offset(frame_offset)
                .with_initial_lsn(next_lsn),
        )
        .await
    }

    /// Appends one pre-encoded payload atomically at the cursor level.
    ///
    /// Planning runs on a cloned [`WalWriteCursor`] and segment switches remain staged until all
    /// frames complete, ensuring failed writes never corrupt cursor state.
    pub async fn append_encoded_payload(
        &mut self,
        term: u64,
        record_count: u32,
        payload: &[u8],
    ) -> QuorixResult<WalCommitReceipt> {
        if self.poisoned {
            return Err(QuorixError::ServiceUnavailable {
                reason: "WAL writer is poisoned after failed append cleanup; reopen shard"
                    .to_owned(),
            });
        }

        let mut planned_cursor = self.cursor;
        let plans = planned_cursor
            .plan_payload_frames(term, record_count, payload.len())
            .map_err(QuorixError::from)?;
        let (Some(first), Some(last)) = (plans.first(), plans.last()) else {
            return Err(QuorixError::Internal {
                reason: "WalWriteCursor planned zero frames".to_owned(),
                caused_by: None,
            });
        };

        let mut staged_segments: Vec<(u64, S::File, bool)> = Vec::new();
        let mut touched_spans: Vec<(u64, u64, u64)> = Vec::new();
        let mut staged_rotations = 0u64;
        let mut current_seg_unsynced = false;
        let mut total_bytes_written = 0u64;
        let mut append_err: Option<QuorixError> = None;

        for (idx, plan) in plans.iter().enumerate() {
            let is_last = idx + 1 == plans.len();
            let cur_gen = staged_segments
                .last()
                .map_or(self.active_wal_gen, |(g, _, _)| *g);
            let needs_acquire = plan.ctx.wal_gen != cur_gen
                || (staged_segments.is_empty() && self.active_file.is_none());

            if needs_acquire {
                if current_seg_unsynced {
                    let prev_file = staged_segments
                        .last()
                        .map(|(_, f, _)| f)
                        .or(self.active_file.as_ref())
                        .expect("unsynced fragment implies an open WAL file");
                    if let Err(err) = prev_file.fsync().await {
                        append_err = Some(err);
                        break;
                    }
                }
                match self.pool.acquire_segment(plan.ctx.wal_gen).await {
                    Ok(acquired) => {
                        staged_segments.push((acquired.wal_gen, acquired.file, acquired.reused));
                        // Materializing the initial lazy segment is not a rotation.
                        if plan.ctx.wal_gen != cur_gen {
                            staged_rotations += 1;
                        }
                        current_seg_unsynced = false;
                    }
                    Err(err) => {
                        append_err = Some(err);
                        break;
                    }
                }
            }

            let mut buf = self.pool.buf_pool().acquire(plan.layout.frame_bytes);
            if let Err(err) = plan.encode_into_aligned_buf(&mut buf, payload) {
                append_err = Some(QuorixError::from(err));
                break;
            }
            let sync_mode = if is_last {
                SyncMode::Dsync
            } else {
                SyncMode::None
            };

            let end_off = plan
                .ctx
                .frame_offset
                .saturating_add(plan.layout.frame_bytes as u64);
            if let Some((g, _, prev_end)) = touched_spans.last_mut()
                && *g == plan.ctx.wal_gen
            {
                *prev_end = (*prev_end).max(end_off);
            } else {
                touched_spans.push((plan.ctx.wal_gen, plan.ctx.frame_offset, end_off));
            }

            let target_file = staged_segments
                .last()
                .map(|(_, f, _)| f)
                .or(self.active_file.as_ref())
                .expect("segment acquired or already open before write");
            let (res, returned_buf) = target_file
                .write_at(plan.ctx.frame_offset, buf, sync_mode)
                .await;
            drop(returned_buf);

            let written = match res {
                Ok(n) => n,
                Err(err) => {
                    append_err = Some(err);
                    break;
                }
            };
            if written != plan.layout.frame_bytes {
                append_err = Some(QuorixError::Io {
                    reason: format!(
                        "WAL short write at gen {} offset {}: expected {} bytes, wrote {written}",
                        plan.ctx.wal_gen, plan.ctx.frame_offset, plan.layout.frame_bytes
                    ),
                    caused_by: None,
                });
                break;
            }
            total_bytes_written += written as u64;
            if !is_last {
                current_seg_unsynced = true;
            }
        }

        if let Some(err) = append_err {
            if !touched_spans.is_empty()
                && let Err(clean_err) = self
                    .cleanup_failed_append(&touched_spans, &staged_segments)
                    .await
            {
                self.poisoned = true;
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "WAL append failed ({err}) and failed-frame cleanup failed ({clean_err}); shard WAL closed until reopen"
                    ),
                });
            }
            if !staged_segments.is_empty()
                && let Err(clean_err) = self.remove_staged_after_cleanup(staged_segments).await
            {
                self.poisoned = true;
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "WAL append failed ({err}) and staged segment removal failed ({clean_err}); shard WAL closed until reopen"
                    ),
                });
            }
            return Err(err);
        }

        if let Some((wal_gen, file, reused)) = staged_segments.pop() {
            self.active_wal_gen = wal_gen;
            self.active_file = Some(file);
            self.active_reused = reused;
        }
        self.segment_rotations += staged_rotations;
        self.cursor = planned_cursor;
        self.last_committed_lsn = Some(last.meta.lsn);
        self.frames_written += plans.len() as u64;
        self.payload_bytes_written += payload.len() as u64;
        self.aligned_bytes_written += total_bytes_written;
        if plans.len() > 1 {
            self.continuation_chains += 1;
        }

        Ok(WalCommitReceipt {
            start_wal_gen: first.ctx.wal_gen,
            start_frame_offset: first.ctx.frame_offset,
            end_wal_gen: last.ctx.wal_gen,
            end_frame_offset: last.ctx.frame_offset,
            start_lsn: first.meta.lsn,
            end_lsn: last.meta.lsn,
            term,
            frame_count: plans.len(),
            bytes_written: total_bytes_written,
            coalesced_requests: 1,
        })
    }

    /// Encodes `records` and commits them durably as one standalone frame or `CONTINUATION` chain.
    pub async fn append_records(
        &mut self,
        term: u64,
        records: &[WalRecord],
    ) -> QuorixResult<WalCommitReceipt> {
        let count = u32::try_from(records.len()).map_err(|_| QuorixError::IllegalArgument {
            reason: format!("WAL record count {} exceeds u32::MAX", records.len()),
        })?;
        let payload = encode_records(records).map_err(QuorixError::from)?;
        self.append_encoded_payload(term, count, &payload).await
    }

    /// Retires obsolete WAL segments strictly older than `min_wal_gen`.
    ///
    /// Rejects `min_wal_gen > self.current_wal_gen()` so the active segment can never be retired.
    pub async fn retire_before(&self, min_wal_gen: u64) -> QuorixResult<RetireStats> {
        if min_wal_gen > self.active_wal_gen {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot retire WAL segments before {min_wal_gen} while active wal_gen is {}",
                    self.active_wal_gen
                ),
            });
        }
        self.pool.retire_obsolete_segments(min_wal_gen).await
    }

    /// Returns a copy of the underlying [`WalWriteCursor`].
    #[must_use]
    pub const fn cursor(&self) -> WalWriteCursor {
        self.cursor
    }

    /// Returns the currently open active WAL segment generation.
    #[must_use]
    pub const fn current_wal_gen(&self) -> u64 {
        self.active_wal_gen
    }

    /// Returns the next 4KB-aligned frame offset inside the cursor's active segment.
    #[must_use]
    pub const fn current_offset(&self) -> u64 {
        self.cursor.frame_offset()
    }

    /// Returns the next LSN that will be assigned.
    #[must_use]
    pub const fn next_lsn(&self) -> u64 {
        self.cursor.next_lsn()
    }

    /// Returns the highest durably committed LSN, if any.
    #[must_use]
    pub const fn last_committed_lsn(&self) -> Option<u64> {
        self.last_committed_lsn
    }

    /// Returns `true` if the currently active segment was reused from the recycle pool.
    ///
    /// Returns `false` before the first write has materialized a segment file.
    #[must_use]
    pub const fn active_segment_reused(&self) -> bool {
        self.active_reused
    }

    /// Returns the number of segment rotations performed since open/resume.
    #[must_use]
    pub const fn segment_rotations(&self) -> u64 {
        self.segment_rotations
    }

    /// Returns the number of multi-frame `CONTINUATION` chains committed.
    #[must_use]
    pub const fn continuation_chains(&self) -> u64 {
        self.continuation_chains
    }

    /// Returns the underlying [`WalSegmentPool`].
    #[must_use]
    pub fn pool(&self) -> &Arc<WalSegmentPool<S>> {
        &self.pool
    }

    /// Issues an explicit `fsync()` on the currently active segment handle, if materialized.
    pub async fn sync_active(&self) -> QuorixResult<()> {
        if let Some(file) = &self.active_file {
            file.fsync().await?;
        }
        Ok(())
    }
}

struct AppendRequest {
    term: u64,
    record_count: u32,
    payload: Vec<u8>,
    reply: oneshot::Sender<QuorixResult<WalCommitReceipt>>,
}

struct GroupCommitShared<S: StorageIo> {
    pool: Arc<WalSegmentPool<S>>,
    /// Bounded growable queue so idle shards hold zero heap bytes instead of preallocating
    /// `queue_capacity` slots up front.
    queue: Mutex<VecDeque<AppendRequest>>,
    queue_capacity: usize,
    writer_notify: Notify,
    space_notify: Notify,
    closed: AtomicBool,
    /// The writer task is over: nobody takes a request from the queue any more.
    ended: AtomicBool,
    active_wal_gen: AtomicU64,
    last_committed_lsn: AtomicU64,
    has_committed_lsn: AtomicBool,
    batches_committed: AtomicU64,
    requests_committed: AtomicU64,
    records_committed: AtomicU64,
    frames_written: AtomicU64,
    payload_bytes_written: AtomicU64,
    aligned_bytes_written: AtomicU64,
    segment_rotations: AtomicU64,
    rejected_requests: AtomicU64,
    continuation_chains: AtomicU64,
}

impl<S: StorageIo> GroupCommitShared<S> {
    /// Queues a request for the writer task; gives it back when the queue is full.
    fn submit(&self, req: AppendRequest) -> Result<(), AppendRequest> {
        {
            let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            if q.len() >= self.queue_capacity {
                return Err(req);
            }
            q.push_back(req);
        }
        self.writer_notify.notify_one();
        // The end of the task sets the flag before it empties the queue, and here the push comes
        // before the look at the flag. So one of the two sees the request in every order.
        if self.ended.load(Ordering::SeqCst) {
            self.refuse_queued();
        }
        Ok(())
    }

    fn pop(&self) -> Option<AppendRequest> {
        let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        let item = q.pop_front();
        if q.is_empty() && q.capacity() > 64 {
            q.shrink_to(0);
        }
        item
    }

    /// Drops the queued requests, which answers their senders with the closed error.
    fn refuse_queued(&self) {
        let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        q.clear();
        q.shrink_to(0);
    }

    fn stats(&self) -> GroupCommitStats {
        GroupCommitStats {
            batches_committed: self.batches_committed.load(Ordering::Relaxed),
            requests_committed: self.requests_committed.load(Ordering::Relaxed),
            records_committed: self.records_committed.load(Ordering::Relaxed),
            frames_written: self.frames_written.load(Ordering::Relaxed),
            payload_bytes_written: self.payload_bytes_written.load(Ordering::Relaxed),
            aligned_bytes_written: self.aligned_bytes_written.load(Ordering::Relaxed),
            segment_rotations: self.segment_rotations.load(Ordering::Relaxed),
            rejected_requests: self.rejected_requests.load(Ordering::Relaxed),
            continuation_chains: self.continuation_chains.load(Ordering::Relaxed),
        }
    }

    fn current_wal_gen(&self) -> u64 {
        self.active_wal_gen.load(Ordering::Acquire)
    }

    fn last_committed_lsn(&self) -> Option<u64> {
        if self.has_committed_lsn.load(Ordering::Acquire) {
            Some(self.last_committed_lsn.load(Ordering::Relaxed))
        } else {
            None
        }
    }
}

/// Handle to a queued WAL append waiting for its durable commit receipt.
#[derive(Debug)]
pub struct WalCommitWaiter {
    rx: oneshot::Receiver<QuorixResult<WalCommitReceipt>>,
}

impl WalCommitWaiter {
    /// Awaits the durable commit receipt (or error) of the queued WAL append.
    pub async fn wait(self) -> QuorixResult<WalCommitReceipt> {
        self.rx.await.unwrap_or_else(|_| Err(closed_error()))
    }
}

/// Lock-free multi-producer, single-consumer group-commit WAL writer.
///
/// Producers enqueue pre-encoded records onto a bounded [`ArrayQueue`] and await per-request
/// `oneshot` receipts while a single background Tokio task coalesces consecutive same-term
/// batches into one 4KB `AlignedBuf` and one `write_at(..., SyncMode::Dsync)` round-trip.
pub struct GroupCommitWal<S: StorageIo + 'static> {
    shared: Arc<GroupCommitShared<S>>,
    writer_handle: Option<JoinHandle<()>>,
}

impl<S: StorageIo + 'static> fmt::Debug for GroupCommitWal<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroupCommitWal")
            .field("active_wal_gen", &self.current_wal_gen())
            .field("last_committed_lsn", &self.last_committed_lsn())
            .field("stats", &self.stats())
            .field("closed", &self.shared.closed.load(Ordering::Acquire))
            .finish()
    }
}

impl<S: StorageIo + 'static> Drop for GroupCommitWal<S> {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Release);
        self.shared.writer_notify.notify_one();
        self.shared.space_notify.notify_waiters();
    }
}

impl<S: StorageIo + 'static> GroupCommitWal<S> {
    /// Opens a [`WalWriter`] and spawns the background group-commit writer task.
    pub async fn open(
        pool: Arc<WalSegmentPool<S>>,
        config: GroupCommitConfig,
    ) -> QuorixResult<Self> {
        let writer = WalWriter::open(pool, config).await?;
        Self::from_writer(writer, config)
    }

    /// Spawns the background group-commit writer task over an already-opened [`WalWriter`].
    pub fn from_writer(writer: WalWriter<S>, config: GroupCommitConfig) -> QuorixResult<Self> {
        config.validate()?;
        let effective_max_payload = config.effective_max_batch_payload_bytes()?;
        if writer.pool().config().segment_size != config.segment_size {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "GroupCommitConfig segment_size ({}) does not match WalSegmentPool segment_size ({})",
                    config.segment_size,
                    writer.pool().config().segment_size
                ),
            });
        }

        let initial_lsn = writer.last_committed_lsn();
        let shared = Arc::new(GroupCommitShared {
            pool: Arc::clone(writer.pool()),
            queue: Mutex::new(VecDeque::new()),
            queue_capacity: config.queue_capacity,
            writer_notify: Notify::new(),
            space_notify: Notify::new(),
            closed: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            active_wal_gen: AtomicU64::new(writer.current_wal_gen()),
            last_committed_lsn: AtomicU64::new(initial_lsn.unwrap_or(0)),
            has_committed_lsn: AtomicBool::new(initial_lsn.is_some()),
            batches_committed: AtomicU64::new(0),
            requests_committed: AtomicU64::new(0),
            records_committed: AtomicU64::new(0),
            frames_written: AtomicU64::new(0),
            payload_bytes_written: AtomicU64::new(0),
            aligned_bytes_written: AtomicU64::new(0),
            segment_rotations: AtomicU64::new(writer.segment_rotations()),
            rejected_requests: AtomicU64::new(0),
            continuation_chains: AtomicU64::new(writer.continuation_chains()),
        });

        let task_shared = Arc::clone(&shared);
        let end = WriterEnd(Arc::clone(&shared));
        let writer_handle = tokio::spawn(async move {
            let _end = end;
            run_group_commit_loop(
                writer,
                task_shared,
                config.max_batch_ops,
                effective_max_payload,
                config.max_linger,
            )
            .await;
        });

        Ok(Self {
            shared,
            writer_handle: Some(writer_handle),
        })
    }

    /// Submits a single [`WalRecord`], awaiting queue space cleanly if saturated.
    pub async fn append(&self, term: u64, record: WalRecord) -> QuorixResult<WalCommitReceipt> {
        self.append_batch(term, vec![record]).await
    }

    /// Submits a non-empty batch of [`WalRecord`] entries, awaiting queue space cleanly if full.
    pub async fn append_batch(
        &self,
        term: u64,
        records: Vec<WalRecord>,
    ) -> QuorixResult<WalCommitReceipt> {
        self.submit_batch(term, records).await?.wait().await
    }

    /// Pre-encodes and enqueues a non-empty batch of [`WalRecord`] entries without awaiting the
    /// disk sync. Call [`WalCommitWaiter::wait`] before acknowledging any record in the batch.
    pub async fn submit_batch(
        &self,
        term: u64,
        records: Vec<WalRecord>,
    ) -> QuorixResult<WalCommitWaiter> {
        let (record_count, payload) = encode_batch(&records)?;
        let (reply, rx) = oneshot::channel();
        let mut req = AppendRequest {
            term,
            record_count,
            payload,
            reply,
        };

        loop {
            if self.shared.closed.load(Ordering::Acquire) {
                return Err(closed_error());
            }
            match self.shared.submit(req) {
                Ok(()) => break,
                Err(returned) => {
                    req = returned;
                }
            }

            let notified = self.shared.space_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            if self.shared.closed.load(Ordering::Acquire) {
                return Err(closed_error());
            }
            match self.shared.submit(req) {
                Ok(()) => break,
                Err(returned) => {
                    req = returned;
                    notified.await;
                }
            }
        }

        Ok(WalCommitWaiter { rx })
    }

    /// Attempts to submit a single [`WalRecord`] without waiting for queue capacity.
    ///
    /// Returns [`QuorixError::RejectedExecution`] (`429`) immediately when the queue is full.
    pub async fn try_append(&self, term: u64, record: WalRecord) -> QuorixResult<WalCommitReceipt> {
        self.try_append_batch(term, vec![record]).await
    }

    /// Attempts to submit a batch of [`WalRecord`] entries without waiting for queue capacity.
    ///
    /// Returns [`QuorixError::RejectedExecution`] (`429`) immediately when the queue is full.
    pub async fn try_append_batch(
        &self,
        term: u64,
        records: Vec<WalRecord>,
    ) -> QuorixResult<WalCommitReceipt> {
        let (record_count, payload) = encode_batch(&records)?;
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(closed_error());
        }
        let (reply, rx) = oneshot::channel();
        let req = AppendRequest {
            term,
            record_count,
            payload,
            reply,
        };
        if self.shared.submit(req).is_err() {
            self.shared
                .rejected_requests
                .fetch_add(1, Ordering::Relaxed);
            return Err(QuorixError::RejectedExecution {
                reason: "WAL group-commit queue is full".to_owned(),
            });
        }
        rx.await.unwrap_or_else(|_| Err(closed_error()))
    }

    /// Retires obsolete WAL segments strictly older than `min_wal_gen`.
    ///
    /// Rejects `min_wal_gen > self.current_wal_gen()` so the active segment cannot be retired.
    pub async fn retire_before(&self, min_wal_gen: u64) -> QuorixResult<RetireStats> {
        let active = self.current_wal_gen();
        if min_wal_gen > active {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot retire WAL segments before {min_wal_gen} while active wal_gen is {active}"
                ),
            });
        }
        self.shared.pool.retire_obsolete_segments(min_wal_gen).await
    }

    /// Returns the currently active WAL segment generation.
    #[must_use]
    pub fn current_wal_gen(&self) -> u64 {
        self.shared.current_wal_gen()
    }

    /// Returns the highest durably committed LSN observed so far.
    #[must_use]
    pub fn last_committed_lsn(&self) -> Option<u64> {
        self.shared.last_committed_lsn()
    }

    /// Returns a point-in-time snapshot of group-commit telemetry counters.
    #[must_use]
    pub fn stats(&self) -> GroupCommitStats {
        self.shared.stats()
    }

    /// Returns the underlying [`WalSegmentPool`].
    #[must_use]
    pub fn pool(&self) -> &Arc<WalSegmentPool<S>> {
        &self.shared.pool
    }

    /// Closes admission, drains all queued writes durably, and awaits writer task termination.
    pub async fn shutdown(mut self) -> QuorixResult<()> {
        self.shared.closed.store(true, Ordering::Release);
        self.shared.writer_notify.notify_one();
        self.shared.space_notify.notify_waiters();
        if let Some(handle) = self.writer_handle.take() {
            handle.await.map_err(|err| QuorixError::Internal {
                reason: format!("WAL group-commit writer task panicked: {err}"),
                caused_by: None,
            })?;
        }
        Ok(())
    }
}

fn encode_batch(records: &[WalRecord]) -> QuorixResult<(u32, Vec<u8>)> {
    if records.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "WAL append batch must contain at least one record".to_owned(),
        });
    }
    let count = u32::try_from(records.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("WAL record count {} exceeds u32::MAX", records.len()),
    })?;
    let payload = encode_records(records).map_err(QuorixError::from)?;
    Ok((count, payload))
}

fn closed_error() -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: "WAL group-commit writer is closed".to_owned(),
    }
}

fn can_coalesce(
    batch_term: u64,
    batch_records: usize,
    batch_payload_len: usize,
    next: &AppendRequest,
    max_batch_ops: usize,
    max_batch_payload: usize,
) -> bool {
    if next.term != batch_term {
        return false;
    }
    if next.payload.len() > max_batch_payload || (next.record_count as usize) > max_batch_ops {
        return false;
    }
    batch_records
        .checked_add(next.record_count as usize)
        .is_some_and(|total| total <= max_batch_ops)
        && batch_payload_len
            .checked_add(next.payload.len())
            .is_some_and(|total| total <= max_batch_payload)
}

/// Marks the end of the writer task, also when the task is aborted or panics: the requests that it
/// leaves behind are refused, else their senders would wait for ever.
struct WriterEnd<S: StorageIo>(Arc<GroupCommitShared<S>>);

impl<S: StorageIo> Drop for WriterEnd<S> {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Release);
        self.0.ended.store(true, Ordering::SeqCst);
        self.0.refuse_queued();
        self.0.space_notify.notify_waiters();
    }
}

async fn run_group_commit_loop<S: StorageIo + 'static>(
    mut writer: WalWriter<S>,
    shared: Arc<GroupCommitShared<S>>,
    max_batch_ops: usize,
    max_batch_payload: usize,
    max_linger: Duration,
) {
    let mut carried: Option<AppendRequest> = None;

    loop {
        let first = if let Some(req) = carried.take() {
            req
        } else if let Some(req) = shared.pop() {
            req
        } else {
            let notified = shared.writer_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            if let Some(req) = shared.pop() {
                req
            } else if shared.closed.load(Ordering::Acquire) {
                break;
            } else {
                notified.await;
                continue;
            }
        };

        let batch_term = first.term;
        let mut batch_records = first.record_count as usize;
        let mut batch_payload = first.payload;
        let mut waiters = vec![first.reply];
        let is_oversized = batch_payload.len() > max_batch_payload || batch_records > max_batch_ops;

        if !is_oversized {
            while let Some(next) = shared.pop() {
                if can_coalesce(
                    batch_term,
                    batch_records,
                    batch_payload.len(),
                    &next,
                    max_batch_ops,
                    max_batch_payload,
                ) {
                    batch_records += next.record_count as usize;
                    batch_payload.extend_from_slice(&next.payload);
                    waiters.push(next.reply);
                } else {
                    carried = Some(next);
                    break;
                }
            }

            if !max_linger.is_zero()
                && carried.is_none()
                && batch_payload.len() < max_batch_payload
                && batch_records < max_batch_ops
                && !shared.closed.load(Ordering::Acquire)
            {
                let deadline = Instant::now() + max_linger;
                while carried.is_none()
                    && batch_payload.len() < max_batch_payload
                    && batch_records < max_batch_ops
                    && !shared.closed.load(Ordering::Acquire)
                {
                    let notified = shared.writer_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();

                    while let Some(next) = shared.pop() {
                        if can_coalesce(
                            batch_term,
                            batch_records,
                            batch_payload.len(),
                            &next,
                            max_batch_ops,
                            max_batch_payload,
                        ) {
                            batch_records += next.record_count as usize;
                            batch_payload.extend_from_slice(&next.payload);
                            waiters.push(next.reply);
                        } else {
                            carried = Some(next);
                            break;
                        }
                    }

                    if carried.is_some()
                        || batch_payload.len() >= max_batch_payload
                        || batch_records >= max_batch_ops
                        || shared.closed.load(Ordering::Acquire)
                    {
                        break;
                    }
                    if tokio::time::timeout_at(deadline, notified).await.is_err() {
                        break;
                    }
                }
            }
        }

        // Release blocked producers before awaiting disk Dsync so enqueues pipeline with I/O.
        shared.space_notify.notify_waiters();

        let req_count = waiters.len();
        let record_count_u32 = u32::try_from(batch_records).expect("batch_records fits in u32");
        let payload_len = batch_payload.len() as u64;

        match writer
            .append_encoded_payload(batch_term, record_count_u32, &batch_payload)
            .await
        {
            Ok(mut receipt) => {
                receipt.coalesced_requests = req_count;
                shared
                    .active_wal_gen
                    .store(writer.current_wal_gen(), Ordering::Release);
                shared
                    .last_committed_lsn
                    .store(receipt.end_lsn, Ordering::Relaxed);
                shared.has_committed_lsn.store(true, Ordering::Release);
                shared.batches_committed.fetch_add(1, Ordering::Relaxed);
                shared
                    .requests_committed
                    .fetch_add(req_count as u64, Ordering::Relaxed);
                shared
                    .records_committed
                    .fetch_add(batch_records as u64, Ordering::Relaxed);
                shared
                    .frames_written
                    .fetch_add(receipt.frame_count as u64, Ordering::Relaxed);
                shared
                    .payload_bytes_written
                    .fetch_add(payload_len, Ordering::Relaxed);
                shared
                    .aligned_bytes_written
                    .fetch_add(receipt.bytes_written, Ordering::Relaxed);
                shared
                    .segment_rotations
                    .store(writer.segment_rotations(), Ordering::Relaxed);
                shared
                    .continuation_chains
                    .store(writer.continuation_chains(), Ordering::Relaxed);

                for waiter in waiters {
                    let _ = waiter.send(Ok(receipt));
                }
            }
            Err(err) => {
                for waiter in waiters {
                    let _ = waiter.send(Err(err.clone()));
                }
                if writer.is_poisoned() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use quorix_common::{PrimaryTerm, SeqNo};

    use super::*;
    use crate::aligned_buf::AlignedBufPool;
    use crate::wal::reader::{TruncationReason, WalReplayOptions};
    use crate::wal::segment_pool::{WalSegmentPoolConfig, replay_wal_dir, wal_segment_filename};
    use crate::wal::test_io::{IoEvent, MemStorageIo};

    fn run_current_thread<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio current_thread runtime")
            .block_on(fut)
    }

    fn make_record(seq: u64, term: u64, id: &str, source: Vec<u8>) -> WalRecord {
        WalRecord::index(
            SeqNo::new(seq).expect("valid seq_no"),
            PrimaryTerm::new(term),
            1,
            None,
            id,
            source,
        )
    }

    #[test]
    fn group_commit_config_validation() {
        let shard = [0x11; 16];
        let defaults = GroupCommitConfig::new(shard);
        defaults.validate().expect("default config valid");
        assert_eq!(
            defaults.effective_max_batch_payload_bytes().expect("max"),
            DEFAULT_MAX_BATCH_PAYLOAD_BYTES
        );

        let bad_cases = [
            defaults.with_segment_size(0),
            defaults.with_segment_size(512),
            defaults
                .with_segment_size(8192)
                .with_max_frame_bytes(16 * 1024),
            defaults.with_max_frame_bytes(4095),
            defaults.with_initial_offset(128),
            defaults
                .with_segment_size(8192)
                .with_initial_offset(12 * 1024),
            defaults.with_max_batch_ops(0),
            defaults.with_max_batch_payload_bytes(0),
            defaults.with_queue_capacity(0),
        ];
        for cfg in bad_cases {
            let err = cfg.validate().expect_err("invalid config must fail");
            assert!(matches!(err, QuorixError::IllegalArgument { .. }));
        }
    }

    #[test]
    fn wal_writer_single_dsync_rotation_error_isolation_and_retire_guard() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal");
            let shard = [0x22; 16];
            let seg_size = (WAL_BLOCK_SIZE * 3) as u64; // 12 KiB

            let seg_pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );

            // Segment size mismatch rejected.
            let mismatch = WalWriter::open(
                Arc::clone(&seg_pool),
                GroupCommitConfig::new(shard)
                    .with_segment_size(seg_size * 2)
                    .with_max_frame_bytes(WAL_BLOCK_SIZE),
            )
            .await
            .expect_err("segment size mismatch");
            assert!(matches!(mismatch, QuorixError::IllegalArgument { .. }));

            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(seg_size as usize);
            let mut writer = WalWriter::open(Arc::clone(&seg_pool), cfg)
                .await
                .expect("writer");

            // Opening with initial_offset == 0 must not create any WAL segment file.
            assert!(
                seg_pool
                    .list_active_segments()
                    .await
                    .expect("list empty")
                    .is_empty()
            );
            assert_eq!(seg_pool.stats().allocated_fresh, 0);

            // First write lazily allocates, fsyncs, renames, fsyncs dir, then writes with Dsync.
            io.clear_events();
            let r1 = make_record(0, 1, "d0", vec![b'a'; 100]);
            let receipt1 = writer
                .append_records(1, std::slice::from_ref(&r1))
                .await
                .expect("append r1");
            assert_eq!(receipt1.frame_count, 1);
            assert_eq!(receipt1.start_wal_gen, 1);
            assert_eq!(receipt1.start_frame_offset, 0);
            assert_eq!(receipt1.start_lsn, 1);
            assert_eq!(receipt1.end_lsn, 1);
            assert_eq!(receipt1.bytes_written, WAL_BLOCK_SIZE as u64);
            assert_eq!(writer.segment_rotations(), 0);
            let first_events = io.take_events();
            assert!(
                first_events
                    .iter()
                    .any(|e| matches!(e, IoEvent::FsyncDir { dir } if dir == &wal_dir))
            );
            assert!(first_events.iter().any(|e| matches!(
                e,
                IoEvent::WriteAt {
                    sync: SyncMode::Dsync,
                    ..
                }
            )));

            // Subsequent single-frame commit issues strictly ONE write_at(..., Dsync) and zero fsync calls.
            io.clear_events();
            let r1b = make_record(1, 1, "d0b", vec![b'c'; 100]);
            let receipt1b = writer
                .append_records(1, std::slice::from_ref(&r1b))
                .await
                .expect("append r1b");
            assert_eq!(receipt1b.start_wal_gen, 1);
            assert_eq!(receipt1b.start_frame_offset, WAL_BLOCK_SIZE as u64);
            assert_eq!(receipt1b.start_lsn, 2);
            let events = io.take_events();
            assert_eq!(
                events,
                vec![IoEvent::WriteAt {
                    path: wal_dir.join(wal_segment_filename(1)),
                    offset: WAL_BLOCK_SIZE as u64,
                    len: WAL_BLOCK_SIZE,
                    sync: SyncMode::Dsync,
                }]
            );

            // Failed write must NOT advance cursor or last_committed_lsn.
            let cursor_before = writer.cursor();
            io.fail_next_write(QuorixError::Io {
                reason: "injected EIO".to_owned(),
                caused_by: None,
            });
            let r2 = make_record(2, 1, "d1", vec![b'b'; 9_000]);
            assert!(
                writer
                    .append_records(1, std::slice::from_ref(&r2))
                    .await
                    .is_err()
            );
            assert_eq!(writer.cursor(), cursor_before);
            assert_eq!(writer.last_committed_lsn(), Some(2));
            assert_eq!(writer.segment_rotations(), 0);

            // Single 12 KiB frame cannot fit in remaining 4 KiB -> rotates without splitting.
            let receipt2 = writer
                .append_records(1, std::slice::from_ref(&r2))
                .await
                .expect("append r2");
            assert_eq!(receipt2.frame_count, 1);
            assert_eq!(receipt2.start_wal_gen, 2);
            assert_eq!(receipt2.start_frame_offset, 0);
            assert_eq!(receipt2.start_lsn, 3);
            assert_eq!(receipt2.bytes_written, seg_size);
            assert_eq!(writer.segment_rotations(), 1);

            // retire_before rejects retiring active/future generations.
            let err = writer
                .retire_before(3)
                .await
                .expect_err("must reject > active gen");
            assert!(matches!(err, QuorixError::IllegalArgument { .. }));
            let retired = writer.retire_before(2).await.expect("retire gen 1");
            assert_eq!(retired.recycled, 1);

            let replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                2,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay");
            assert!(replay.is_clean());
            assert_eq!(replay.into_records(), vec![r2]);
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn wal_writer_recycled_stale_frames_rejected_and_resume_preserves_prefix() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal");
            let shard = [0x33; 16];
            let seg_size = (WAL_BLOCK_SIZE * 2) as u64; // 8 KiB

            let seg_pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(Arc::clone(&seg_pool), cfg)
                .await
                .expect("writer");

            let g1_a = make_record(0, 1, "g1-a", b"old-1".to_vec());
            let g1_b = make_record(1, 1, "g1-b", b"old-2".to_vec());
            let g2_a = make_record(2, 1, "g2-a", b"mid-1".to_vec());
            let g2_b = make_record(3, 1, "g2-b", b"mid-2".to_vec());
            for rec in [&g1_a, &g1_b, &g2_a, &g2_b] {
                writer
                    .append_records(1, std::slice::from_ref(rec))
                    .await
                    .expect("append");
            }
            assert_eq!(writer.current_wal_gen(), 2);
            writer.retire_before(2).await.expect("retire gen 1");

            // Write 1 frame into recycled gen 3 (reusing gen 1's file without zeroing offset 4096).
            let g3_a = make_record(4, 1, "g3-a", b"new-1".to_vec());
            let receipt = writer
                .append_records(1, std::slice::from_ref(&g3_a))
                .await
                .expect("append g3");
            assert_eq!(receipt.start_wal_gen, 3);
            assert_eq!(receipt.start_frame_offset, 0);
            assert!(writer.active_segment_reused());

            // Replay from gen 3 must recover ONLY g3_a and stop cleanly at offset 4096.
            let replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                3,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay gen 3");
            let trunc = replay.truncation.as_ref().expect("stale tail mismatch");
            assert_eq!(trunc.wal_gen, 3);
            assert_eq!(trunc.offset, WAL_BLOCK_SIZE as u64);
            assert!(matches!(
                trunc.reason,
                TruncationReason::TrailerChecksumMismatch { .. }
            ));
            let tail = replay.valid_tail_offset(3).expect("tail offset");
            let next_lsn = replay.last_lsn.expect("last_lsn") + 1;
            assert_eq!(tail, WAL_BLOCK_SIZE as u64);
            assert_eq!(next_lsn, 6);
            assert_eq!(replay.into_records(), vec![g3_a.clone()]);

            // Resume writer at (3, 4096, 6) and overwrite stale offset 4096 without clearing offset 0.
            let mut resumed = WalWriter::resume(Arc::clone(&seg_pool), cfg, 3, tail, next_lsn)
                .await
                .expect("resume");
            let g3_b = make_record(5, 1, "g3-b", b"new-2".to_vec());
            resumed
                .append_records(1, std::slice::from_ref(&g3_b))
                .await
                .expect("append g3_b");

            let replay_after = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                3,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay after resume");
            assert!(replay_after.is_clean());
            assert_eq!(replay_after.into_records(), vec![g3_a, g3_b]);
        });
    }

    #[test]
    fn wal_writer_continuation_fsyncs_before_rotation_and_recovers_cleanly() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal");
            let shard = [0x44; 16];
            let seg_size = WAL_BLOCK_SIZE as u64; // 4 KiB forces 1 frame per segment

            let seg_pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let mut writer = WalWriter::open(
                Arc::clone(&seg_pool),
                GroupCommitConfig::new(shard)
                    .with_segment_size(seg_size)
                    .with_max_frame_bytes(WAL_BLOCK_SIZE),
            )
            .await
            .expect("writer");

            let big_source: Vec<u8> = (0..10_000usize)
                .map(|i| (i.wrapping_mul(19)) as u8)
                .collect();
            let big = make_record(0, 2, "big", big_source);

            io.clear_events();
            let receipt = writer
                .append_records(2, std::slice::from_ref(&big))
                .await
                .expect("append continuation");
            assert!(receipt.frame_count >= 3);
            assert_eq!(receipt.start_wal_gen, 1);
            assert!(receipt.end_wal_gen >= 3);
            assert_eq!(writer.continuation_chains(), 1);

            let events = io.take_events();
            let gen1_path = wal_dir.join(wal_segment_filename(1));
            let gen2_path = wal_dir.join(wal_segment_filename(2));
            let gen3_path = wal_dir.join(wal_segment_filename(3));

            let fsync1_pos = events
                .iter()
                .position(|e| matches!(e, IoEvent::Fsync { path } if path == &gen1_path))
                .expect("gen 1 fsynced before rotation");
            let write2_pos = events
                .iter()
                .position(|e| matches!(e, IoEvent::WriteAt { path, .. } if path == &gen2_path))
                .expect("gen 2 write");
            let fsync2_pos = events
                .iter()
                .position(|e| matches!(e, IoEvent::Fsync { path } if path == &gen2_path))
                .expect("gen 2 fsynced before rotation");
            let write3_pos = events
                .iter()
                .position(|e| matches!(e, IoEvent::WriteAt { path, sync: SyncMode::Dsync, .. } if path == &gen3_path))
                .expect("gen 3 Dsync write");
            assert!(fsync1_pos < write2_pos);
            assert!(fsync2_pos < write3_pos);

            let replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay continuation");
            assert!(replay.is_clean());
            assert_eq!(replay.entries.len(), 1);
            assert_eq!(replay.entries[0].frame_count, receipt.frame_count);
            assert_eq!(replay.into_records(), vec![big]);
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    async fn small_wal(io: &Arc<MemStorageIo>) -> Arc<GroupCommitWal<MemStorageIo>> {
        let pool = WalSegmentPool::new(
            Arc::clone(io),
            AlignedBufPool::with_capacity(4),
            PathBuf::from("/wal"),
            WalSegmentPoolConfig::default().with_segment_size((WAL_BLOCK_SIZE * 4) as u64),
        )
        .expect("pool");
        let config = GroupCommitConfig::new([0x66; 16])
            .with_segment_size((WAL_BLOCK_SIZE * 4) as u64)
            .with_max_frame_bytes(WAL_BLOCK_SIZE)
            .with_queue_capacity(1)
            .with_max_linger(Duration::ZERO);
        Arc::new(
            GroupCommitWal::open(Arc::new(pool), config)
                .await
                .expect("wal"),
        )
    }

    #[test]
    fn an_aborted_writer_answers_running_queued_and_blocked_requests() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let wal = small_wal(&io).await;
            let gate = io.arm_next_write_pause();
            let append = |seq| {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(1, make_record(seq, 1, "doc", b"{}".to_vec()))
                        .await
                })
            };
            let running = append(0);
            gate.wait_paused().await;
            let queued = append(1);
            while wal
                .shared
                .queue
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
            // The queue holds one request, so this one waits for space.
            let blocked = append(2);
            tokio::task::yield_now().await;

            wal.writer_handle.as_ref().expect("writer").abort();
            for request in [running, queued, blocked] {
                assert!(request.await.expect("task").is_err());
            }
        });
    }

    #[test]
    fn a_request_that_is_queued_after_the_writer_ended_is_refused() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let wal = small_wal(&io).await;
            wal.writer_handle.as_ref().expect("writer").abort();
            while !wal.shared.ended.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
            // A sender that looked at `closed` before the end pushes now.
            let (record_count, payload) =
                encode_batch(&[make_record(0, 1, "doc", b"{}".to_vec())]).expect("encode");
            let (reply, rx) = oneshot::channel();
            let request = AppendRequest {
                term: 1,
                record_count,
                payload,
                reply,
            };
            assert!(wal.shared.submit(request).is_ok());
            assert!(rx.await.is_err(), "the request is dropped, not kept");
        });
    }

    #[test]
    fn group_commit_coalescing_term_split_oversized_rejection_and_shutdown() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal");
            let shard = [0x55; 16];
            let seg_size = (WAL_BLOCK_SIZE * 4) as u64; // 16 KiB

            let seg_pool = Arc::new(
                WalSegmentPool::new(
                    Arc::clone(&io),
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let wal = Arc::new(
                GroupCommitWal::open(
                    Arc::clone(&seg_pool),
                    GroupCommitConfig::new(shard)
                        .with_segment_size(seg_size)
                        .with_max_frame_bytes(WAL_BLOCK_SIZE)
                        .with_max_batch_ops(3)
                        .with_queue_capacity(4)
                        .with_max_linger(Duration::ZERO),
                )
                .await
                .expect("wal"),
            );

            // Pause the first write_at so queued requests deterministically pile up.
            let gate = io.arm_next_write_pause();
            let w0 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(1, make_record(0, 1, "blocker", b"b0".to_vec()))
                        .await
                })
            };
            gate.wait_paused().await;

            // Fill the 4-slot queue: two term-1 records (coalesced), one term-2 record (splits),
            // one oversized term-2 record (flushes term-2 batch first, then writes as CONTINUATION).
            let w1 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(1, make_record(1, 1, "t1-a", b"a".to_vec()))
                        .await
                })
            };
            let w2 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(1, make_record(2, 1, "t1-b", b"b".to_vec()))
                        .await
                })
            };
            let w3 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(2, make_record(3, 2, "t2-a", b"c".to_vec()))
                        .await
                })
            };
            let big_src: Vec<u8> = (0..5_000usize).map(|i| (i % 251) as u8).collect();
            let big_rec = make_record(4, 2, "t2-big", big_src);
            let big_rec_spawn = big_rec.clone();
            let w4 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move { wal.append(2, big_rec_spawn).await })
            };

            // Yield until all four spawned tasks have enqueued into the bounded ArrayQueue.
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }

            // Queue is now full -> try_append must reject immediately with RejectedExecution (429).
            let rejected = wal
                .try_append(2, make_record(99, 2, "drop", b"x".to_vec()))
                .await
                .expect_err("queue full must return 429");
            assert!(matches!(rejected, QuorixError::RejectedExecution { .. }));
            assert_eq!(rejected.status_code(), 429);

            // Release the blocker and await all receipts.
            gate.release();
            let r0 = w0.await.expect("join w0").expect("r0");
            let r1 = w1.await.expect("join w1").expect("r1");
            let r2 = w2.await.expect("join w2").expect("r2");
            let r3 = w3.await.expect("join w3").expect("r3");
            let r4 = w4.await.expect("join w4").expect("r4");

            assert_eq!(r0.coalesced_requests, 1);
            assert_eq!(r1.start_lsn, r2.start_lsn);
            assert_eq!(r1.coalesced_requests, 2);
            assert_eq!(r2.coalesced_requests, 2);
            assert_eq!(r3.term, 2);
            assert_eq!(r3.coalesced_requests, 1);
            assert_eq!(r4.term, 2);
            assert!(r4.frame_count >= 2);
            assert_eq!(r4.coalesced_requests, 1);

            let stats = wal.stats();
            assert_eq!(stats.rejected_requests, 1);
            assert_eq!(stats.requests_committed, 5);
            assert_eq!(stats.records_committed, 5);
            assert_eq!(stats.batches_committed, 4);
            assert_eq!(stats.continuation_chains, 1);
            assert!(stats.batches_committed < stats.records_committed);
            assert_eq!(wal.last_committed_lsn(), Some(r4.end_lsn));

            // retire_before clamps/rejects active/future generations.
            let bad_retire = wal
                .retire_before(wal.current_wal_gen() + 1)
                .await
                .expect_err("must reject future wal_gen");
            assert!(matches!(bad_retire, QuorixError::IllegalArgument { .. }));

            // Submit one last record and immediately call shutdown(self) to verify full drain.
            let owned = Arc::try_unwrap(wal).expect("single Arc owner");
            let last_rec = make_record(5, 2, "final", b"tail".to_vec());
            let _ = owned
                .append(2, last_rec.clone())
                .await
                .expect("append final");
            owned.shutdown().await.expect("shutdown");

            let replay = replay_wal_dir(
                io.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default(),
            )
            .await
            .expect("replay");
            assert!(replay.is_clean());
            let recovered_ids: Vec<String> = replay.records().map(|r| r.id.clone()).collect();
            assert_eq!(
                recovered_ids,
                vec!["blocker", "t1-a", "t1-b", "t2-a", "t2-big", "final"]
            );
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn group_commit_answers_only_after_dsync_write_completes_or_fails() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let pool = WalSegmentPool::new(
                Arc::clone(&io),
                AlignedBufPool::with_capacity(4),
                PathBuf::from("/wal"),
                WalSegmentPoolConfig::default().with_segment_size((WAL_BLOCK_SIZE * 4) as u64),
            )
            .expect("pool");
            let config = GroupCommitConfig::new([0x66; 16])
                .with_segment_size((WAL_BLOCK_SIZE * 4) as u64)
                .with_max_frame_bytes(WAL_BLOCK_SIZE)
                .with_queue_capacity(4)
                .with_max_linger(Duration::ZERO);
            let wal = Arc::new(
                GroupCommitWal::open(Arc::new(pool), config)
                    .await
                    .expect("wal"),
            );

            // First append initializes the segment; clear setup events before asserting write order.
            wal.append(1, make_record(0, 1, "warmup", b"w".to_vec()))
                .await
                .expect("warmup");
            io.clear_events();

            let ok_gate = io.arm_next_write_pause();
            let w0 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append_batch(
                        1,
                        vec![
                            make_record(1, 1, "a", b"1".to_vec()),
                            make_record(2, 1, "b", b"2".to_vec()),
                        ],
                    )
                    .await
                })
            };
            ok_gate.wait_paused().await;
            let w1 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append_batch(1, vec![make_record(3, 1, "c", b"3".to_vec())])
                        .await
                })
            };
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(!w0.is_finished(), "caller answered before Dsync write");
            assert!(
                !w1.is_finished(),
                "queued caller answered before Dsync write"
            );
            assert!(
                io.take_events().is_empty(),
                "write event recorded before pause released"
            );

            ok_gate.release();
            let r0 = w0.await.expect("join w0").expect("r0");
            let r1 = w1.await.expect("join w1").expect("r1");
            assert_eq!(r0.frame_count, 1);
            assert_eq!(r1.start_lsn, r0.end_lsn + 1);
            assert_eq!(
                io.take_events(),
                vec![
                    IoEvent::WriteAt {
                        path: PathBuf::from("/wal").join(wal_segment_filename(1)),
                        offset: WAL_BLOCK_SIZE as u64,
                        len: WAL_BLOCK_SIZE,
                        sync: SyncMode::Dsync,
                    },
                    IoEvent::WriteAt {
                        path: PathBuf::from("/wal").join(wal_segment_filename(1)),
                        offset: (WAL_BLOCK_SIZE * 2) as u64,
                        len: WAL_BLOCK_SIZE,
                        sync: SyncMode::Dsync,
                    },
                ]
            );

            // Pause the leader so two requests coalesce into one failing Dsync write.
            let hold_gate = io.arm_next_write_pause();
            let blocker = {
                let wal = Arc::clone(&wal);
                tokio::spawn(async move {
                    wal.append(1, make_record(4, 1, "hold", b"h".to_vec()))
                        .await
                })
            };
            hold_gate.wait_paused().await;
            let f0 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(
                    async move { wal.append(1, make_record(5, 1, "f0", b"x".to_vec())).await },
                )
            };
            let f1 = {
                let wal = Arc::clone(&wal);
                tokio::spawn(
                    async move { wal.append(1, make_record(6, 1, "f1", b"y".to_vec())).await },
                )
            };
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            let fail_gate = io.arm_next_write_pause();
            hold_gate.release();
            assert!(blocker.await.expect("join blocker").is_ok());
            fail_gate.wait_paused().await;
            assert!(!f0.is_finished() && !f1.is_finished());
            io.fail_next_write(QuorixError::Io {
                reason: "injected dsync error".to_owned(),
                caused_by: None,
            });
            fail_gate.release();
            assert!(
                f0.await.expect("join f0").is_err() && f1.await.expect("join f1").is_err(),
                "every coalesced waiter must receive the Dsync write error"
            );

            let owned = Arc::try_unwrap(wal).expect("single Arc owner");
            owned.shutdown().await.expect("shutdown");
        });
    }

    #[test]
    fn submit_batch_overlaps_two_shards_and_isolates_failure() {
        run_current_thread(async {
            let io0 = Arc::new(MemStorageIo::new());
            let io1 = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(8);
            let seg_size = (WAL_BLOCK_SIZE * 4) as u64;

            let open_shard = |io: Arc<MemStorageIo>, shard_byte: u8, dir: &'static str| {
                let buf_pool = Arc::clone(&buf_pool);
                async move {
                    let seg_pool = Arc::new(
                        WalSegmentPool::new(
                            io,
                            buf_pool,
                            PathBuf::from(dir),
                            WalSegmentPoolConfig::default()
                                .with_segment_size(seg_size)
                                .with_max_recycled_segments(1),
                        )
                        .expect("pool"),
                    );
                    GroupCommitWal::open(
                        seg_pool,
                        GroupCommitConfig::new([shard_byte; 16])
                            .with_segment_size(seg_size)
                            .with_max_frame_bytes(WAL_BLOCK_SIZE),
                    )
                    .await
                    .expect("open wal")
                }
            };

            let wal0 = open_shard(Arc::clone(&io0), 0xA0, "/wal-s0").await;
            let wal1 = open_shard(Arc::clone(&io1), 0xA1, "/wal-s1").await;

            // Materialize segment files so the pause gates below trap the actual Dsync writes.
            wal0.append(1, make_record(0, 1, "w0", b"w".to_vec()))
                .await
                .expect("warmup wal0");
            wal1.append(1, make_record(0, 1, "w1", b"w".to_vec()))
                .await
                .expect("warmup wal1");

            let gate0 = io0.arm_next_write_pause();
            let gate1 = io1.arm_next_write_pause();

            // Submit both shards before awaiting either completion.
            let w0 = wal0
                .submit_batch(1, vec![make_record(1, 1, "s0", b"ok".to_vec())])
                .await
                .expect("submit s0");
            let w1 = wal1
                .submit_batch(1, vec![make_record(1, 1, "s1", b"fail".to_vec())])
                .await
                .expect("submit s1");

            // Both Dsync writes must be in flight at the same time before either gate is released.
            gate0.wait_paused().await;
            gate1.wait_paused().await;

            io1.fail_next_write(QuorixError::Io {
                reason: "injected shard 1 sync failure".to_owned(),
                caused_by: None,
            });
            gate0.release();
            gate1.release();

            assert!(w0.wait().await.is_ok());
            assert!(w1.wait().await.is_err());

            wal0.shutdown().await.expect("shutdown wal0");
            wal1.shutdown().await.expect("shutdown wal1");
        });
    }

    #[test]
    fn review3_failed_multi_frame_append_cleans_written_frames_before_smaller_retry() {
        use std::path::Path;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::aligned_buf::AlignedBuf;
        use crate::wal::test_io::MemFile;

        struct FailNthWriteFile {
            inner: MemFile,
            writes: Arc<AtomicUsize>,
            fail_on: Option<usize>,
        }

        impl RandomReadWrite for FailNthWriteFile {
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
                buf: AlignedBuf,
                sync: SyncMode,
            ) -> (QuorixResult<usize>, AlignedBuf) {
                let n = self.writes.fetch_add(1, Ordering::SeqCst);
                if self.fail_on == Some(n) {
                    return (
                        Err(QuorixError::Io {
                            reason: "simulated ENOSPC on END frame".to_owned(),
                            caused_by: None,
                        }),
                        buf,
                    );
                }
                self.inner.write_at(offset, buf, sync).await
            }
            async fn fsync(&self) -> QuorixResult<()> {
                self.inner.fsync().await
            }
            async fn len(&self) -> QuorixResult<u64> {
                self.inner.len().await
            }
        }

        struct FailNthWriteIo {
            inner: Arc<MemStorageIo>,
            writes: Arc<AtomicUsize>,
            fail_on: Option<usize>,
        }

        impl StorageIo for FailNthWriteIo {
            type File = FailNthWriteFile;
            async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
                Ok(FailNthWriteFile {
                    inner: self.inner.open_direct(path, flags).await?,
                    writes: Arc::clone(&self.writes),
                    fail_on: self.fail_on,
                })
            }
            async fn open_buffered(
                &self,
                path: &Path,
                flags: OpenFlags,
            ) -> QuorixResult<Self::File> {
                Ok(FailNthWriteFile {
                    inner: self.inner.open_buffered(path, flags).await?,
                    writes: Arc::clone(&self.writes),
                    fail_on: self.fail_on,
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
            async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
                self.inner.fsync_dir(dir).await
            }
            async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
                self.inner.atomic_rename(from, to).await
            }
            async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
                self.inner.read_dir(dir).await
            }
            async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
                self.inner.remove_file(path).await
            }
        }

        run_current_thread(async {
            let mem = Arc::new(MemStorageIo::new());
            let writes = Arc::new(AtomicUsize::new(0));
            // Write 0 = warmup, write 1 = START, write 2 = MID, write 3 = END (fails with ENOSPC).
            let io = Arc::new(FailNthWriteIo {
                inner: Arc::clone(&mem),
                writes,
                fail_on: Some(3),
            });
            let buf_pool = AlignedBufPool::with_capacity(4);
            let wal_dir = PathBuf::from("/wal-fail-mid");
            let shard = [0x72; 16];
            let seg_size = (WAL_BLOCK_SIZE * 8) as u64;
            let pool = Arc::new(
                WalSegmentPool::new(
                    io,
                    Arc::clone(&buf_pool),
                    wal_dir.clone(),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let mut writer = WalWriter::open(pool, cfg).await.expect("open");

            let warmup = make_record(0, 1, "warmup", b"w".to_vec());
            writer
                .append_records(1, std::slice::from_ref(&warmup))
                .await
                .expect("warmup");

            let big = make_record(1, 1, "big-fail", vec![b'x'; 9 * 1024]);
            assert!(writer.append_records(1, &[big]).await.is_err());

            // Retry with a smaller 1-frame append at the exact same cursor.
            let small = make_record(1, 1, "small-ok", b"ok".to_vec());
            writer
                .append_records(1, std::slice::from_ref(&small))
                .await
                .expect("small retry must succeed");
            drop(writer);

            let replay = replay_wal_dir(
                mem.as_ref(),
                &buf_pool,
                &wal_dir,
                shard,
                1,
                WalReplayOptions::default().with_max_frame_bytes(WAL_BLOCK_SIZE),
            )
            .await
            .expect("replay");
            assert!(
                replay.is_clean(),
                "stale MID behind failed append must be cleaned: {:?}",
                replay.truncation
            );
            assert_eq!(replay.into_records(), vec![warmup, small]);
        });
    }

    #[test]
    fn review3_failed_cleanup_poisons_writer_and_returns_503() {
        use std::path::Path;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::aligned_buf::AlignedBuf;
        use crate::wal::test_io::MemFile;

        struct StickyFailFile {
            inner: MemFile,
            writes: Arc<AtomicUsize>,
            fail_from: Arc<AtomicBool>,
        }

        impl RandomReadWrite for StickyFailFile {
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
                buf: AlignedBuf,
                sync: SyncMode,
            ) -> (QuorixResult<usize>, AlignedBuf) {
                let n = self.writes.fetch_add(1, Ordering::SeqCst);
                if n >= 2 || self.fail_from.load(Ordering::SeqCst) {
                    self.fail_from.store(true, Ordering::SeqCst);
                    return (
                        Err(QuorixError::Io {
                            reason: "simulated persistent ENOSPC".to_owned(),
                            caused_by: None,
                        }),
                        buf,
                    );
                }
                self.inner.write_at(offset, buf, sync).await
            }
            async fn fsync(&self) -> QuorixResult<()> {
                self.inner.fsync().await
            }
            async fn len(&self) -> QuorixResult<u64> {
                self.inner.len().await
            }
        }

        struct StickyFailIo {
            inner: Arc<MemStorageIo>,
            writes: Arc<AtomicUsize>,
            fail_from: Arc<AtomicBool>,
        }

        impl StorageIo for StickyFailIo {
            type File = StickyFailFile;
            async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
                Ok(StickyFailFile {
                    inner: self.inner.open_direct(path, flags).await?,
                    writes: Arc::clone(&self.writes),
                    fail_from: Arc::clone(&self.fail_from),
                })
            }
            async fn open_buffered(
                &self,
                path: &Path,
                flags: OpenFlags,
            ) -> QuorixResult<Self::File> {
                Ok(StickyFailFile {
                    inner: self.inner.open_buffered(path, flags).await?,
                    writes: Arc::clone(&self.writes),
                    fail_from: Arc::clone(&self.fail_from),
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
            async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
                self.inner.fsync_dir(dir).await
            }
            async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
                self.inner.atomic_rename(from, to).await
            }
            async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
                self.inner.read_dir(dir).await
            }
            async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
                self.inner.remove_file(path).await
            }
        }

        run_current_thread(async {
            let mem = Arc::new(MemStorageIo::new());
            let io = Arc::new(StickyFailIo {
                inner: Arc::clone(&mem),
                writes: Arc::new(AtomicUsize::new(0)),
                fail_from: Arc::new(AtomicBool::new(false)),
            });
            let buf_pool = AlignedBufPool::with_capacity(4);
            let seg_size = (WAL_BLOCK_SIZE * 8) as u64;
            let pool = Arc::new(
                WalSegmentPool::new(
                    io,
                    buf_pool,
                    PathBuf::from("/wal-poison"),
                    WalSegmentPoolConfig::default().with_segment_size(seg_size),
                )
                .expect("pool"),
            );
            let cfg = GroupCommitConfig::new([0x73; 16])
                .with_segment_size(seg_size)
                .with_max_frame_bytes(WAL_BLOCK_SIZE);
            let wal = GroupCommitWal::open(pool, cfg).await.expect("open");

            wal.append(1, make_record(0, 1, "warmup", b"w".to_vec()))
                .await
                .expect("warmup");
            let err1 = wal
                .append(1, make_record(1, 1, "big", vec![b'y'; 9 * 1024]))
                .await
                .expect_err("append + cleanup must fail");
            assert!(
                matches!(err1, QuorixError::ServiceUnavailable { .. }) && err1.status_code() == 503,
                "expected 503 ServiceUnavailable, got {err1:?}"
            );
            let err2 = wal
                .append(1, make_record(1, 1, "after", b"z".to_vec()))
                .await
                .expect_err("poisoned WAL must refuse subsequent writes");
            assert!(
                matches!(err2, QuorixError::ServiceUnavailable { .. }) && err2.status_code() == 503,
                "expected 503 ServiceUnavailable after poison, got {err2:?}"
            );
        });
    }
}
