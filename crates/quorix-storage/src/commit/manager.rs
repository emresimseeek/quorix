//! Atomic `commit_<gen:016x>.qmeta` writer enforcing the 6-step crash-safe commit protocol
//!:
//! 1–2. `fsync` every newly created immutable `.qseg`/`.qvec`/`.del` file.
//! 3. Write encoded `CommitMeta` to `commit_<gen>.qmeta.tmp` and `fsync()`.
//! 4. `atomic_rename` `.qmeta.tmp` -> `.qmeta`.
//! 5. `fsync_dir(shard_dir)` (*fsyncgate* durability).
//! 6. Remove obsolete unpinned artifacts and retired older commits (followed by `fsync_dir`),
//!    and retire obsolete WAL segments `< min_wal_gen` when a [`WalSegmentPool`] is supplied.

use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, QuorixResult};

use crate::aligned_buf::AlignedBufPool;
use crate::commit::schema::{
    CommitMeta, MAX_COMMIT_META_FILE_BYTES, commit_meta_filename, commit_meta_temp_filename,
    decode_commit_meta, encode_commit_meta, is_segment_artifact_filename,
    parse_commit_meta_filename, segment_sidecar_owner,
};
use crate::commit::{read_all_bounded_buffered, write_all_buffered};
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo};
use crate::wal::segment_pool::{RetireStats, WalSegmentPool};

/// Default number of previous valid `commit_<gen>.qmeta` files retained after a new commit.
pub const DEFAULT_RETAIN_PREVIOUS_COMMITS: usize = 1;

/// Read-only view of segment filenames pinned by active Primary Segment Pinning Leases.
///
/// Pinned `.qseg`/`.qvec`/`.del` files are never deleted during post-commit cleanup.
pub trait SegmentPinSet: Send + Sync {
    /// Returns `true` if `filename` (relative to `shard_dir`) is currently pinned.
    fn is_pinned(&self, filename: &str) -> bool;
}

/// Default [`SegmentPinSet`] indicating no segment files are currently pinned.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoPinnedSegments;

impl SegmentPinSet for NoPinnedSegments {
    fn is_pinned(&self, _filename: &str) -> bool {
        false
    }
}

impl SegmentPinSet for HashSet<String> {
    fn is_pinned(&self, filename: &str) -> bool {
        self.contains(filename)
    }
}

impl SegmentPinSet for BTreeSet<String> {
    fn is_pinned(&self, filename: &str) -> bool {
        self.contains(filename)
    }
}

impl<T: SegmentPinSet + ?Sized> SegmentPinSet for &T {
    fn is_pinned(&self, filename: &str) -> bool {
        (**self).is_pinned(filename)
    }
}

/// Error returned by [`ShardCommitManager::commit_next_detailed`], distinguishing failures
/// before `atomic_rename` from a failure in the directory sync immediately after it.
#[derive(Debug)]
pub enum CommitError {
    /// Failed before `atomic_rename`; the new manifest was never placed at its final name.
    BeforeCommit(QuorixError),
    /// `atomic_rename` succeeded, then `fsync_dir` failed; the new manifest is already visible on
    /// disk, so callers must keep its referenced segments instead of discarding them.
    AfterRename(QuorixError),
}

impl CommitError {
    /// Extracts the underlying [`QuorixError`].
    #[must_use]
    pub fn into_error(self) -> QuorixError {
        match self {
            Self::BeforeCommit(err) | Self::AfterRename(err) => err,
        }
    }
}

/// Summary returned by [`ShardCommitManager::commit_next`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitReport {
    /// Newly durable commit generation.
    pub commit_gen: u64,
    /// Full path to `commit_<commit_gen:016x>.qmeta`.
    pub commit_path: PathBuf,
    /// New data files explicitly `fsync`ed before staging the commit file.
    pub fsynced_data_files: Vec<PathBuf>,
    /// Obsolete commits and unpinned segment files removed in step 6.
    pub removed_obsolete_files: Vec<PathBuf>,
    /// Unreferenced segment artifacts retained because `pins.is_pinned` returned `true`.
    pub skipped_pinned_files: Vec<PathBuf>,
    /// Optional WAL segment retirement statistics when a [`WalSegmentPool`] was supplied.
    pub retired_wal_segments: Option<RetireStats>,
    /// Error from step 6 (obsolete file cleanup or WAL retirement) after the manifest became
    /// durable. The commit succeeded; callers must keep it and retry cleanup later.
    pub post_commit_error: Option<String>,
}

/// Serialized atomic commit coordinator for a single shard directory.
pub struct ShardCommitManager<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    shard_uuid: [u8; 16],
    retain_previous_commits: usize,
    commit_lock: tokio::sync::Mutex<()>,
    current_gen: Mutex<Option<u64>>,
}

impl<S: StorageIo> fmt::Debug for ShardCommitManager<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardCommitManager")
            .field("shard_dir", &self.shard_dir)
            .field("current_gen", &self.current_gen())
            .field("retain_previous_commits", &self.retain_previous_commits)
            .finish()
    }
}

impl<S: StorageIo> ShardCommitManager<S> {
    /// Constructs a commit manager anchored at `shard_dir` with optional recovered `initial_commit_gen`.
    #[must_use]
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: PathBuf,
        shard_uuid: [u8; 16],
        initial_commit_gen: Option<u64>,
    ) -> Self {
        Self {
            io,
            buf_pool,
            shard_dir,
            shard_uuid,
            retain_previous_commits: DEFAULT_RETAIN_PREVIOUS_COMMITS,
            commit_lock: tokio::sync::Mutex::new(()),
            current_gen: Mutex::new(initial_commit_gen),
        }
    }

    /// Configures how many previous valid `commit_<old>.qmeta` snapshots are kept as a fallback belt.
    #[must_use]
    pub const fn with_retain_previous_commits(mut self, count: usize) -> Self {
        self.retain_previous_commits = count;
        self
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

    /// Returns the managed shard directory path.
    #[must_use]
    pub fn shard_dir(&self) -> &Path {
        &self.shard_dir
    }

    /// Returns the shard UUID enforced on every commit.
    #[must_use]
    pub const fn shard_uuid(&self) -> [u8; 16] {
        self.shard_uuid
    }

    /// Returns the latest durable commit generation recorded by this manager, if any.
    #[must_use]
    pub fn current_gen(&self) -> Option<u64> {
        *self.current_gen.lock().expect("current_gen mutex")
    }

    /// Returns the configured retention count for previous valid commits.
    #[must_use]
    pub const fn retain_previous_commits(&self) -> usize {
        self.retain_previous_commits
    }

    /// Executes the 6-step crash-safe atomic commit protocol for `next_meta`.
    pub async fn commit_next(
        &self,
        next_meta: &CommitMeta,
        new_data_files: &[PathBuf],
        wal_pool: Option<&WalSegmentPool<S>>,
        pins: &dyn SegmentPinSet,
    ) -> QuorixResult<CommitReport> {
        self.commit_next_detailed(next_meta, new_data_files, wal_pool, pins)
            .await
            .map_err(CommitError::into_error)
    }

    /// Executes the 6-step crash-safe atomic commit protocol, reporting whether any error
    /// happened before or after `atomic_rename` exposed `commit_<gen>.qmeta`.
    ///
    /// Failures in step 6 (obsolete file cleanup or WAL retirement) occur after the manifest is
    /// durable and are returned in [`CommitReport::post_commit_error`] instead of `Err`.
    pub async fn commit_next_detailed(
        &self,
        next_meta: &CommitMeta,
        new_data_files: &[PathBuf],
        wal_pool: Option<&WalSegmentPool<S>>,
        pins: &dyn SegmentPinSet,
    ) -> Result<CommitReport, CommitError> {
        let _guard = self.commit_lock.lock().await;

        if next_meta.shard_uuid != self.shard_uuid {
            return Err(CommitError::BeforeCommit(QuorixError::IllegalArgument {
                reason: "commit metadata shard_uuid does not match ShardCommitManager shard_uuid"
                    .to_owned(),
            }));
        }
        if let Some(cur) = self.current_gen()
            && next_meta.commit_gen <= cur
        {
            return Err(CommitError::BeforeCommit(QuorixError::IllegalArgument {
                reason: format!(
                    "commit_gen must strictly increase: current {cur}, requested {}",
                    next_meta.commit_gen
                ),
            }));
        }

        let encoded = encode_commit_meta(next_meta).map_err(CommitError::BeforeCommit)?;

        // Steps 1–2: fsync every newly created immutable data file before staging commit metadata.
        let mut fsynced_data_files = Vec::with_capacity(new_data_files.len());
        for path in new_data_files {
            let file = self
                .io
                .open_buffered(path, OpenFlags::read_write())
                .await
                .map_err(CommitError::BeforeCommit)?;
            file.fsync().await.map_err(CommitError::BeforeCommit)?;
            drop(file);
            fsynced_data_files.push(path.clone());
        }

        // Step 3: Write commit_<gen>.qmeta.tmp and fsync it. Leave `.tmp` on failure so crash
        // simulations observe orphan temp files for startup cleanup.
        let tmp_path = self
            .shard_dir
            .join(commit_meta_temp_filename(next_meta.commit_gen));
        let final_path = self
            .shard_dir
            .join(commit_meta_filename(next_meta.commit_gen));

        let tmp_file = self
            .io
            .open_buffered(&tmp_path, OpenFlags::create_truncate())
            .await
            .map_err(CommitError::BeforeCommit)?;
        write_all_buffered(&tmp_file, &self.buf_pool, &encoded)
            .await
            .map_err(CommitError::BeforeCommit)?;
        tmp_file.fsync().await.map_err(CommitError::BeforeCommit)?;
        drop(tmp_file);

        // Step 4: Atomically rename .qmeta.tmp -> .qmeta.
        self.io
            .atomic_rename(&tmp_path, &final_path)
            .await
            .map_err(CommitError::BeforeCommit)?;

        // Step 5: fsync(shard_dir) to make the directory entry crash-durable (fsyncgate).
        // Past step 4 the manifest is already visible under its final name, so classify an
        // fsync_dir failure separately so callers keep its referenced segments.
        self.io
            .fsync_dir(&self.shard_dir)
            .await
            .map_err(CommitError::AfterRename)?;
        *self.current_gen.lock().expect("current_gen mutex") = Some(next_meta.commit_gen);

        // Step 6: Cleanup obsolete commits and unpinned segment files, then retire obsolete WAL.
        // The manifest is already durable; record any failure here on the report instead of
        // turning the commit into an error that callers might roll back.
        let mut post_commit_error = None;
        let (removed_obsolete_files, skipped_pinned_files) =
            match self.cleanup_obsolete_files(next_meta, pins).await {
                Ok(res) => res,
                Err(err) => {
                    post_commit_error = Some(err.to_string());
                    (Vec::new(), Vec::new())
                }
            };

        let retired_wal_segments = match wal_pool {
            Some(pool) => match pool.retire_obsolete_segments(next_meta.min_wal_gen).await {
                Ok(stats) => Some(stats),
                Err(err) => {
                    if post_commit_error.is_none() {
                        post_commit_error = Some(err.to_string());
                    }
                    None
                }
            },
            None => None,
        };

        Ok(CommitReport {
            commit_gen: next_meta.commit_gen,
            commit_path: final_path,
            fsynced_data_files,
            removed_obsolete_files,
            skipped_pinned_files,
            retired_wal_segments,
            post_commit_error,
        })
    }

    async fn cleanup_obsolete_files(
        &self,
        next_meta: &CommitMeta,
        pins: &dyn SegmentPinSet,
    ) -> QuorixResult<(Vec<PathBuf>, Vec<PathBuf>)> {
        let entries = self.io.read_dir(&self.shard_dir).await?;
        let mut older_commits: Vec<(u64, PathBuf)> = Vec::new();

        for path in &entries {
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && let Some(commit_gen) = parse_commit_meta_filename(name)
                && commit_gen < next_meta.commit_gen
            {
                older_commits.push((commit_gen, path.clone()));
            }
        }
        older_commits.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        let mut referenced_files = next_meta.referenced_filenames();
        let mut obsolete_paths = Vec::new();
        let mut retained_count = 0usize;

        for (commit_gen, path) in older_commits {
            if retained_count < self.retain_previous_commits
                && let Some(prev_meta) = self.try_load_valid_commit(&path, commit_gen).await
            {
                referenced_files.extend(prev_meta.referenced_filenames());
                retained_count += 1;
                continue;
            }
            obsolete_paths.push(path);
        }

        let mut skipped_pinned_files = Vec::new();
        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let owner = if is_segment_artifact_filename(name) {
                name
            } else if let Some(owner) = segment_sidecar_owner(name) {
                owner
            } else {
                continue;
            };
            if referenced_files.contains(owner) {
                continue;
            }
            if pins.is_pinned(owner) {
                skipped_pinned_files.push(path);
            } else {
                obsolete_paths.push(path);
            }
        }

        obsolete_paths.sort();
        skipped_pinned_files.sort();

        let mut removed_obsolete_files = Vec::with_capacity(obsolete_paths.len());
        for path in obsolete_paths {
            self.io.remove_file(&path).await?;
            removed_obsolete_files.push(path);
        }
        if !removed_obsolete_files.is_empty() {
            self.io.fsync_dir(&self.shard_dir).await?;
        }

        Ok((removed_obsolete_files, skipped_pinned_files))
    }

    async fn try_load_valid_commit(&self, path: &Path, expected_gen: u64) -> Option<CommitMeta> {
        let file = self
            .io
            .open_buffered(path, OpenFlags::read_only())
            .await
            .ok()?;
        let bytes = read_all_bounded_buffered(&file, &self.buf_pool, MAX_COMMIT_META_FILE_BYTES)
            .await
            .ok()?
            .ok()?;
        let meta = decode_commit_meta(&bytes).ok()?;
        if meta.commit_gen == expected_gen && meta.shard_uuid == self.shard_uuid {
            Some(meta)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{PrimaryTerm, SegmentUlid, SeqNo};

    use super::*;
    use crate::commit::schema::SegmentFileRef;
    use crate::wal::codec::WAL_BLOCK_SIZE;
    use crate::wal::segment_pool::{WalSegmentPoolConfig, wal_segment_filename};
    use crate::wal::test_io::{IoEvent, MemStorageIo};

    fn run_current_thread<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio current_thread runtime")
            .block_on(fut)
    }

    fn seg_ref(seed: u8, name: &str) -> SegmentFileRef {
        SegmentFileRef::new(SegmentUlid::from_bytes([seed; 16]), name, 10, 10, 8192)
    }

    fn make_meta(
        shard_uuid: [u8; 16],
        commit_gen: u64,
        min_wal_gen: u64,
        segs: Vec<SegmentFileRef>,
    ) -> CommitMeta {
        CommitMeta::new(
            commit_gen,
            shard_uuid,
            PrimaryTerm::new(1),
            SeqNo::new(commit_gen * 10).expect("seq"),
            SeqNo::new(commit_gen * 10).expect("max_seq"),
            min_wal_gen,
            segs,
        )
    }

    #[test]
    fn commit_next_strict_durability_order_pins_retention_and_wal_retire() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(8);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0x33; 16];

            let wal_pool = WalSegmentPool::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                wal_dir.clone(),
                WalSegmentPoolConfig::default()
                    .with_segment_size((WAL_BLOCK_SIZE * 2) as u64)
                    .with_max_recycled_segments(2),
            )
            .expect("wal pool");
            let _w0 = wal_pool.acquire_segment(0).await.expect("w0");
            let _w1 = wal_pool.acquire_segment(1).await.expect("w1");
            let _w2 = wal_pool.acquire_segment(2).await.expect("w2");

            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );

            // Commit gen 1 referencing seg_1.qseg (+ qvec/del).
            let s1 = shard_dir.join("seg_1.qseg");
            let s1_v = shard_dir.join("seg_1.qvec");
            let s1_d = shard_dir.join("seg_1_1.del");
            io.seed_file(s1.clone(), vec![1u8; 8192]);
            io.seed_file(s1_v.clone(), vec![2u8; 256]);
            io.seed_file(s1_d.clone(), vec![3u8; 64]);

            let seg1 = seg_ref(1, "seg_1.qseg")
                .with_qvec_filename("seg_1.qvec")
                .with_del_filename("seg_1_1.del", 1);
            let meta1 = make_meta(shard_uuid, 1, 0, vec![seg1]);

            io.clear_events();
            let report1 = mgr
                .commit_next(
                    &meta1,
                    &[s1.clone(), s1_v.clone(), s1_d.clone()],
                    Some(&wal_pool),
                    &NoPinnedSegments,
                )
                .await
                .expect("commit 1");
            assert_eq!(report1.commit_gen, 1);
            assert_eq!(report1.commit_path, shard_dir.join(commit_meta_filename(1)));
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(report1.removed_obsolete_files.is_empty());
            assert_eq!(report1.retired_wal_segments, Some(RetireStats::default()));

            // Verify exact step ordering: data fsyncs -> tmp write -> tmp fsync -> rename -> fsync_dir.
            let events = io.take_events();
            let tmp1 = shard_dir.join(commit_meta_temp_filename(1));
            let final1 = shard_dir.join(commit_meta_filename(1));
            let pos_data = events
                .iter()
                .position(|e| matches!(e, IoEvent::Fsync { path } if path == &s1_d))
                .expect("data fsync");
            let pos_tmp_write = events
                .iter()
                .position(|e| matches!(e, IoEvent::WriteAt { path, .. } if path == &tmp1))
                .expect("tmp write");
            let pos_tmp_fsync = events
                .iter()
                .position(|e| matches!(e, IoEvent::Fsync { path } if path == &tmp1))
                .expect("tmp fsync");
            let pos_rename = events
                .iter()
                .position(|e| {
                    matches!(e, IoEvent::AtomicRename { from, to } if from == &tmp1 && to == &final1)
                })
                .expect("rename");
            let pos_dir_sync = events
                .iter()
                .position(|e| matches!(e, IoEvent::FsyncDir { dir } if dir == &shard_dir))
                .expect("fsync_dir");
            assert!(pos_data < pos_tmp_write);
            assert!(pos_tmp_write < pos_tmp_fsync);
            assert!(pos_tmp_fsync < pos_rename);
            assert!(pos_rename < pos_dir_sync);

            // Commit gen 2 keeps gen 1 retained (default retain_previous_commits = 1),
            // so seg_1.* stay alive.
            let s2 = shard_dir.join("seg_2.qseg");
            io.seed_file(s2.clone(), vec![4u8; 8192]);
            let meta2 = make_meta(shard_uuid, 2, 1, vec![seg_ref(2, "seg_2.qseg")]);
            let report2 = mgr
                .commit_next(
                    &meta2,
                    std::slice::from_ref(&s2),
                    Some(&wal_pool),
                    &NoPinnedSegments,
                )
                .await
                .expect("commit 2");
            assert!(report2.removed_obsolete_files.is_empty());
            assert_eq!(
                report2.retired_wal_segments,
                Some(RetireStats {
                    recycled: 1,
                    deleted: 0
                })
            );
            assert!(
                io.file_bytes(&wal_dir.join(wal_segment_filename(0)))
                    .is_none()
            );

            // Commit gen 3 replaces gen 2 as retained previous commit; gen 1 becomes obsolete.
            // Pin seg_1.qseg so it is preserved while seg_1.qvec, seg_1_1.del, and commit_1 are removed.
            let s3 = shard_dir.join("seg_3.qseg");
            io.seed_file(s3.clone(), vec![5u8; 8192]);
            let meta3 = make_meta(shard_uuid, 3, 2, vec![seg_ref(3, "seg_3.qseg")]);
            let mut pins = HashSet::new();
            pins.insert("seg_1.qseg".to_owned());

            io.clear_events();
            let report3 = mgr
                .commit_next(&meta3, std::slice::from_ref(&s3), Some(&wal_pool), &pins)
                .await
                .expect("commit 3");
            assert_eq!(report3.skipped_pinned_files, vec![s1.clone()]);
            assert_eq!(
                report3.removed_obsolete_files,
                vec![final1.clone(), s1_v.clone(), s1_d.clone()]
            );
            assert_eq!(
                report3.retired_wal_segments,
                Some(RetireStats {
                    recycled: 1,
                    deleted: 0
                })
            );
            assert!(io.file_bytes(&s1).is_some());
            assert!(io.file_bytes(&s1_v).is_none());
            assert!(io.file_bytes(&s1_d).is_none());
            assert!(io.file_bytes(&final1).is_none());

            // Ensure fsync_dir ran BOTH after rename AND after cleanup removals.
            let events3 = io.take_events();
            let dir_syncs_shard = events3
                .iter()
                .filter(|e| matches!(e, IoEvent::FsyncDir { dir } if dir == &shard_dir))
                .count();
            assert_eq!(dir_syncs_shard, 2);

            // Commit gen 4 without pin removes previously pinned seg_1.qseg and obsolete commit_2.
            let s4 = shard_dir.join("seg_4.qseg");
            io.seed_file(s4.clone(), vec![6u8; 8192]);
            let meta4 = make_meta(shard_uuid, 4, 2, vec![seg_ref(4, "seg_4.qseg")]);
            let report4 = mgr
                .commit_next(&meta4, &[s4], None, &NoPinnedSegments)
                .await
                .expect("commit 4");
            assert!(
                report4
                    .removed_obsolete_files
                    .contains(&shard_dir.join(commit_meta_filename(2)))
            );
            assert!(report4.removed_obsolete_files.contains(&s1));
            assert!(report4.retired_wal_segments.is_none());
            assert!(io.file_bytes(&s1).is_none());
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn commit_next_rejects_non_monotonic_gen_and_mismatched_uuid() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let shard_uuid = [0x44; 16];
            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir,
                shard_uuid,
                Some(5),
            );

            let same_gen = make_meta(shard_uuid, 5, 0, Vec::new());
            assert!(matches!(
                mgr.commit_next(&same_gen, &[], None, &NoPinnedSegments)
                    .await,
                Err(QuorixError::IllegalArgument { .. })
            ));

            let lower_gen = make_meta(shard_uuid, 4, 0, Vec::new());
            assert!(matches!(
                mgr.commit_next(&lower_gen, &[], None, &NoPinnedSegments)
                    .await,
                Err(QuorixError::IllegalArgument { .. })
            ));

            let wrong_uuid = make_meta([0x55; 16], 6, 0, Vec::new());
            assert!(matches!(
                mgr.commit_next(&wrong_uuid, &[], None, &NoPinnedSegments)
                    .await,
                Err(QuorixError::IllegalArgument { .. })
            ));
            assert_eq!(mgr.current_gen(), Some(5));
        });
    }

    #[test]
    fn commit_next_handles_multi_chunk_payload_over_4kib() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let shard_uuid = [0x66; 16];
            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );

            let mut segs = Vec::with_capacity(140);
            for i in 0..140u16 {
                let mut ulid = [0u8; 16];
                ulid[14..16].copy_from_slice(&i.to_be_bytes());
                segs.push(
                    SegmentFileRef::new(
                        SegmentUlid::from_bytes(ulid),
                        format!("seg_{i:04}.qseg"),
                        10,
                        10,
                        8192,
                    )
                    .with_qvec_filename(format!("seg_{i:04}.qvec"))
                    .with_del_filename(format!("seg_{i:04}_1.del"), 1)
                    .with_qseg_file_xxh3_128([i as u8; 16]),
                );
            }
            let meta = make_meta(shard_uuid, 1, 0, segs);
            let encoded_len = encode_commit_meta(&meta).expect("encode").len();
            assert!(
                encoded_len > 8192,
                "expected > 8 KiB commit payload, got {encoded_len}"
            );

            let report = mgr
                .commit_next(&meta, &[], None, &NoPinnedSegments)
                .await
                .expect("commit large");
            let persisted = io.file_bytes(&report.commit_path).expect("persisted bytes");
            assert_eq!(decode_commit_meta(&persisted).expect("decode large"), meta);
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn commit_next_crash_points_preserve_previous_gen_and_leave_orphan_tmp() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let shard_uuid = [0x77; 16];
            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );

            let meta1 = make_meta(shard_uuid, 1, 0, Vec::new());
            mgr.commit_next(&meta1, &[], None, &NoPinnedSegments)
                .await
                .expect("commit 1");

            // Crash point 1: failure before `.tmp` fsync completes.
            let meta2 = make_meta(shard_uuid, 2, 0, Vec::new());
            io.fail_next_file_fsync(
                Some(".qmeta.tmp"),
                QuorixError::Io {
                    reason: "crash before tmp fsync".to_owned(),
                    caused_by: None,
                },
            );
            assert!(
                mgr.commit_next(&meta2, &[], None, &NoPinnedSegments)
                    .await
                    .is_err()
            );
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_temp_filename(2)))
                    .is_some()
            );
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(2)))
                    .is_none()
            );

            // Crash point 2: failure after `.tmp` fsync, before atomic_rename.
            io.fail_next_rename(QuorixError::Io {
                reason: "crash before rename".to_owned(),
                caused_by: None,
            });
            assert!(
                mgr.commit_next(&meta2, &[], None, &NoPinnedSegments)
                    .await
                    .is_err()
            );
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_temp_filename(2)))
                    .is_some()
            );
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(2)))
                    .is_none()
            );

            // Crash point 3: failure after rename, before fsync_dir (current_gen must NOT advance).
            io.fail_next_fsync_dir(QuorixError::Io {
                reason: "crash before fsync_dir".to_owned(),
                caused_by: None,
            });
            assert!(
                mgr.commit_next(&meta2, &[], None, &NoPinnedSegments)
                    .await
                    .is_err()
            );
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(2)))
                    .is_some()
            );
        });
    }

    #[test]
    fn commit_next_detailed_distinguishes_before_commit_after_rename_and_post_commit_errors() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/detailed");
            let shard_uuid = [0x55; 16];
            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            )
            .with_retain_previous_commits(1);

            let meta1 = make_meta(shard_uuid, 1, 0, Vec::new());
            let r1 = mgr
                .commit_next_detailed(&meta1, &[], None, &NoPinnedSegments)
                .await
                .expect("commit 1");
            assert_eq!(r1.post_commit_error, None);

            let meta2 = make_meta(shard_uuid, 2, 1, Vec::new());
            io.fail_next_rename(QuorixError::Io {
                reason: "injected rename failure".to_owned(),
                caused_by: None,
            });
            assert!(matches!(
                mgr.commit_next_detailed(&meta2, &[], None, &NoPinnedSegments)
                    .await,
                Err(CommitError::BeforeCommit(_))
            ));
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(2)))
                    .is_none()
            );

            io.fail_next_fsync_dir(QuorixError::Io {
                reason: "injected fsync_dir failure".to_owned(),
                caused_by: None,
            });
            assert!(matches!(
                mgr.commit_next_detailed(&meta2, &[], None, &NoPinnedSegments)
                    .await,
                Err(CommitError::AfterRename(_))
            ));
            assert_eq!(mgr.current_gen(), Some(1));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(2)))
                    .is_some()
            );

            // Commit 3 with retention=1 wants to remove obsolete commit 1; fail that cleanup.
            let meta3 = make_meta(shard_uuid, 3, 2, Vec::new());
            io.fail_next_remove_file(QuorixError::Io {
                reason: "injected cleanup failure".to_owned(),
                caused_by: None,
            });
            let r3 = mgr
                .commit_next_detailed(&meta3, &[], None, &NoPinnedSegments)
                .await
                .expect("manifest 3 became durable despite cleanup failure");
            assert!(
                r3.post_commit_error
                    .as_deref()
                    .is_some_and(|m| m.contains("injected cleanup failure"))
            );
            assert_eq!(mgr.current_gen(), Some(3));
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(1)))
                    .is_some(),
                "failed cleanup left obsolete commit 1"
            );

            // Next commit retries obsolete-file cleanup and removes commit 1.
            let meta4 = make_meta(shard_uuid, 4, 3, Vec::new());
            let r4 = mgr
                .commit_next_detailed(&meta4, &[], None, &NoPinnedSegments)
                .await
                .expect("commit 4");
            assert_eq!(r4.post_commit_error, None);
            assert!(
                io.file_bytes(&shard_dir.join(commit_meta_filename(1)))
                    .is_none(),
                "subsequent commit removed obsolete commit 1"
            );
        });
    }
}
