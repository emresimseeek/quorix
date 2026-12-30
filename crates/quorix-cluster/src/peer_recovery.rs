//! Shard peer recovery state machine and local corruption quarantine.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`). All file reads, checksum verification,
//! quarantine cleanup, and tail WAL replay use [`StorageIo`] and [`AlignedBufPool`]; mutable
//! files are never `mmap`'d.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult, SystemClock};
use quorix_storage::{
    AlignedBufPool, CommitMeta, OpenFlags, RandomReadWrite, StorageIo, WalRecord,
    decode_commit_meta, find_seq_hole, parse_commit_meta_filename, replay_options_for_commit,
    replay_wal_dir,
};
use serde::{Deserialize, Serialize};

use crate::failover::ShardAllocationState;
use crate::pinning_lease::SegmentPinningLeaseManager;
use crate::replica_pull::{ReplicaPullCoordinator, ReplicaPullOutcome};
use crate::segment_repl::{ReplicationCheckpoint, SegmentFileKind, compute_segment_file_spec};

/// Ordered stages traversed by [`PeerRecoveryCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PeerRecoveryStage {
    /// Initial recovery handshake.
    Init,
    /// Local `commit_<gen>.qmeta` and referenced segment `XXH3-128` verification.
    VerifyLocalIntegrity,
    /// Local shard contained missing or corrupted files and was quarantined/cleared.
    QuarantineCorrupt,
    /// Discarded local segments belonging to a stale or divergent primary term.
    DiscardStaleTermSegments,
    /// Acquiring a pinning lease and pulling missing immutable segment files from primary.
    FetchSegments,
    /// Replaying tail WAL records above the pulled checkpoint up to primary `max_seq_no`.
    ReplayTailWal,
    /// Verified `local_checkpoint == primary.max_seq_no` and joined `in_sync_allocation`.
    FinalizeInSync,
}

/// Diagnostic record produced when [`ShardIntegrityVerifier`] quarantines a corrupted shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    /// Human-readable reason describing the integrity failure.
    pub reason: String,
    /// Name of the missing or corrupted file relative to `shard_dir`.
    pub corrupted_file: String,
    /// Expected `XXH3-128` digest when known.
    pub expected_hash: Option<u128>,
    /// Observed `XXH3-128` digest when the file was readable.
    pub actual_hash: Option<u128>,
}

/// Outcome returned by [`ShardIntegrityVerifier::verify_and_quarantine_if_corrupt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalIntegrityOutcome {
    /// Local metadata and all verified segment files passed `XXH3-128` checks.
    Clean {
        /// Latest valid commit metadata, if any commit exists on disk.
        commit_meta: Option<CommitMeta>,
        /// Verified segment filenames (`.qseg`, `.qvec`, `.del`).
        verified_files: Vec<String>,
    },
    /// At least one file was missing or corrupted; corrupt local files were cleared.
    Quarantined {
        /// Detailed quarantine diagnostics.
        record: QuarantineRecord,
        /// Corrupt local files removed to allow clean full peer recovery.
        cleared_files: Vec<String>,
    },
}

/// Verifies local `commit_<gen>.qmeta` and referenced `.qseg`/`.qvec`/`.del` `XXH3-128`
/// checksums on restart, quarantining and clearing corrupted local shard files so peer recovery
/// can rebuild cleanly from a healthy primary copy.
#[derive(Debug, Default, Clone)]
pub struct ShardIntegrityVerifier {
    /// Optional expected `XXH3-128` digests for auxiliary files (`.qvec`, `.del`) or overrides.
    expected_hashes: BTreeMap<String, u128>,
}

impl ShardIntegrityVerifier {
    /// Creates a new [`ShardIntegrityVerifier`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an explicit expected `XXH3-128` digest for `file_name` (useful for `.qvec` and
    /// `.del` files whose hashes are carried in replication checkpoints).
    #[must_use]
    pub fn with_expected_hash(mut self, file_name: impl Into<String>, hash: u128) -> Self {
        self.expected_hashes.insert(file_name.into(), hash);
        self
    }

    /// Verifies the latest local `commit_<gen>.qmeta` and every referenced `.qseg`/`.qvec`/`.del`
    /// file in `shard_dir`.
    ///
    /// If any file is missing, unreadable, truncated, or fails `XXH3-128` verification, all local
    /// segment and `.qmeta` files in `shard_dir` are cleared and `LocalIntegrityOutcome::Quarantined`
    /// is returned.
    pub async fn verify_and_quarantine_if_corrupt<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        shard_dir: &Path,
    ) -> QuorixResult<LocalIntegrityOutcome> {
        let entries = match io.read_dir(shard_dir).await {
            Ok(list) => list,
            Err(_) => {
                return Ok(LocalIntegrityOutcome::Clean {
                    commit_meta: None,
                    verified_files: Vec::new(),
                });
            }
        };

        let mut present_names = BTreeSet::new();
        let mut latest_qmeta: Option<(u64, String)> = None;
        for path in &entries {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                present_names.insert(name.to_owned());
                if let Some(commit_gen) = parse_commit_meta_filename(name) {
                    match latest_qmeta {
                        Some((best_gen, _)) if best_gen >= commit_gen => {}
                        _ => latest_qmeta = Some((commit_gen, name.to_owned())),
                    }
                }
            }
        }

        let Some((_gen, qmeta_name)) = latest_qmeta else {
            return Ok(LocalIntegrityOutcome::Clean {
                commit_meta: None,
                verified_files: Vec::new(),
            });
        };

        let qmeta_path = shard_dir.join(&qmeta_name);
        let qmeta_bytes = match read_entire_file(io, buf_pool, &qmeta_path).await {
            Ok(bytes) => bytes,
            Err(err) => {
                let record = QuarantineRecord {
                    reason: format!("failed to read commit metadata '{qmeta_name}': {err}"),
                    corrupted_file: qmeta_name,
                    expected_hash: None,
                    actual_hash: None,
                };
                let cleared_files = clear_corrupt_shard_files(io, shard_dir, &entries).await?;
                return Ok(LocalIntegrityOutcome::Quarantined {
                    record,
                    cleared_files,
                });
            }
        };

        let commit_meta = match decode_commit_meta(&qmeta_bytes) {
            Ok(meta) => meta,
            Err(err) => {
                let record = QuarantineRecord {
                    reason: format!("corrupt commit metadata '{qmeta_name}': {err}"),
                    corrupted_file: qmeta_name,
                    expected_hash: None,
                    actual_hash: None,
                };
                let cleared_files = clear_corrupt_shard_files(io, shard_dir, &entries).await?;
                return Ok(LocalIntegrityOutcome::Quarantined {
                    record,
                    cleared_files,
                });
            }
        };

        let mut verified_files = Vec::new();
        for seg in &commit_meta.segments {
            // Check `.qseg`
            let expected_qseg_hash = if seg.qseg_file_xxh3_128.len() == 16 {
                let mut arr = [0u8; 16];
                arr.copy_from_slice(&seg.qseg_file_xxh3_128);
                Some(u128::from_le_bytes(arr))
            } else {
                self.expected_hashes.get(&seg.qseg_filename).copied()
            };
            let expected_len = if seg.qseg_size_bytes > 0 {
                Some(seg.qseg_size_bytes)
            } else {
                None
            };
            if let Some(record) = self
                .verify_one_file(
                    io,
                    buf_pool,
                    shard_dir,
                    &present_names,
                    &seg.qseg_filename,
                    expected_qseg_hash,
                    expected_len,
                )
                .await
            {
                let cleared_files = clear_corrupt_shard_files(io, shard_dir, &entries).await?;
                return Ok(LocalIntegrityOutcome::Quarantined {
                    record,
                    cleared_files,
                });
            }
            verified_files.push(seg.qseg_filename.clone());

            // Check optional `.qvec`
            if let Some(ref qvec_name) = seg.qvec_filename {
                let expected = self.expected_hashes.get(qvec_name).copied();
                if let Some(record) = self
                    .verify_one_file(
                        io,
                        buf_pool,
                        shard_dir,
                        &present_names,
                        qvec_name,
                        expected,
                        None,
                    )
                    .await
                {
                    let cleared_files = clear_corrupt_shard_files(io, shard_dir, &entries).await?;
                    return Ok(LocalIntegrityOutcome::Quarantined {
                        record,
                        cleared_files,
                    });
                }
                verified_files.push(qvec_name.clone());
            }

            // Check optional `.del`
            if let Some(ref del_name) = seg.del_filename {
                let expected = self.expected_hashes.get(del_name).copied();
                if let Some(record) = self
                    .verify_one_file(
                        io,
                        buf_pool,
                        shard_dir,
                        &present_names,
                        del_name,
                        expected,
                        None,
                    )
                    .await
                {
                    let cleared_files = clear_corrupt_shard_files(io, shard_dir, &entries).await?;
                    return Ok(LocalIntegrityOutcome::Quarantined {
                        record,
                        cleared_files,
                    });
                }
                verified_files.push(del_name.clone());
            }
        }

        Ok(LocalIntegrityOutcome::Clean {
            commit_meta: Some(commit_meta),
            verified_files,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-file verifier takes explicit path, kind, and expectation params"
    )]
    async fn verify_one_file<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        shard_dir: &Path,
        present_names: &BTreeSet<String>,
        file_name: &str,
        expected_hash: Option<u128>,
        expected_len: Option<u64>,
    ) -> Option<QuarantineRecord> {
        if !present_names.contains(file_name) {
            return Some(QuarantineRecord {
                reason: format!("referenced segment file '{file_name}' is missing"),
                corrupted_file: file_name.to_owned(),
                expected_hash,
                actual_hash: None,
            });
        }

        let spec = match compute_segment_file_spec(io, buf_pool, shard_dir, file_name).await {
            Ok(spec) => spec,
            Err(err) => {
                return Some(QuarantineRecord {
                    reason: format!("failed to checksum '{file_name}': {err}"),
                    corrupted_file: file_name.to_owned(),
                    expected_hash,
                    actual_hash: None,
                });
            }
        };

        if let Some(exp_len) = expected_len
            && spec.length_bytes != exp_len
        {
            return Some(QuarantineRecord {
                reason: format!(
                    "length mismatch for '{file_name}': expected {exp_len}, found {}",
                    spec.length_bytes
                ),
                corrupted_file: file_name.to_owned(),
                expected_hash,
                actual_hash: Some(spec.file_xxh3_128),
            });
        }

        if let Some(exp_hash) = expected_hash
            && spec.file_xxh3_128 != exp_hash
        {
            return Some(QuarantineRecord {
                reason: format!(
                    "XXH3-128 checksum mismatch for '{file_name}': expected {exp_hash:#034x}, found {:#034x}",
                    spec.file_xxh3_128
                ),
                corrupted_file: file_name.to_owned(),
                expected_hash: Some(exp_hash),
                actual_hash: Some(spec.file_xxh3_128),
            });
        }

        None
    }
}

/// Complete report emitted by [`PeerRecoveryCoordinator::recover`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerRecoveryReport {
    /// Exact sequence of stages executed during recovery.
    pub stage_history: Vec<PeerRecoveryStage>,
    /// `true` if local integrity verification detected corruption and quarantined the shard.
    pub quarantined: bool,
    /// Detailed corruption record when `quarantined == true`.
    pub quarantine_record: Option<QuarantineRecord>,
    /// Local files removed because they belonged to a stale/divergent primary term.
    pub discarded_stale_files: Vec<String>,
    /// Immutable segment files fetched from the primary (or verified present locally).
    pub fetched_files: Vec<String>,
    /// Number of tail WAL operations replayed above the pulled checkpoint.
    pub replayed_wal_ops: usize,
    /// Final shard allocation state after recovery completes (`Started`).
    pub final_state: ShardAllocationState,
    /// Final primary term synchronized with the primary.
    pub final_term: u64,
    /// Final verified contiguous sequence number (`== primary_max_seq_no`).
    pub final_seq_no: i64,
}

/// Parameters for executing a single [`PeerRecoveryCoordinator::recover`] run.
pub struct PeerRecoveryParams<'a> {
    /// Recovering replica node identifier.
    pub replica_node_id: NodeId,
    /// Shard UUID matching WAL frame checksums.
    pub shard_uuid: [u8; 16],
    /// Replica's local primary term prior to recovery (`0` if newly allocated).
    pub local_term: u64,
    /// Local filenames known to belong to a stale/divergent term that must be discarded.
    pub stale_term_files: Vec<String>,
    /// Authoritative checkpoint published by the primary.
    pub primary_checkpoint: ReplicationCheckpoint,
    /// Primary's highest durably assigned sequence number (tail WAL target).
    pub primary_max_seq_no: i64,
    /// Optional directory containing the primary/replica tail WAL `.qwal` files to replay.
    pub tail_wal_dir: Option<&'a Path>,
    /// Minimum WAL generation to replay when `tail_wal_dir` is provided.
    pub min_wal_gen: u64,
}

/// Orchestrates shard peer recovery: local integrity verification & quarantine, stale-term
/// segment discard, lease-pinned segment pull via [`ReplicaPullCoordinator`], tail WAL replay,
/// checkpoint equality verification, and `Initializing -> Started` promotion.
pub struct PeerRecoveryCoordinator<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: std::path::PathBuf,
    verifier: ShardIntegrityVerifier,
    pinning_leases: Arc<SegmentPinningLeaseManager>,
    pull_coordinator: Arc<ReplicaPullCoordinator<S>>,
    clock: Arc<dyn QuorixClock>,
}

impl<S: StorageIo> PeerRecoveryCoordinator<S> {
    /// Creates a new [`PeerRecoveryCoordinator`].
    #[must_use]
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: std::path::PathBuf,
        verifier: ShardIntegrityVerifier,
        pinning_leases: Arc<SegmentPinningLeaseManager>,
        pull_coordinator: Arc<ReplicaPullCoordinator<S>>,
    ) -> Self {
        Self {
            io,
            buf_pool,
            shard_dir,
            verifier,
            pinning_leases,
            pull_coordinator,
            clock: Arc::new(SystemClock::new()),
        }
    }

    /// Overrides the clock used for pinning lease acquisition timestamps.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn QuorixClock>) -> Self {
        self.clock = clock;
        self
    }

    /// Executes the full peer recovery state machine from `Init` through `FinalizeInSync`.
    ///
    /// On success, invokes `finalize_in_sync` after verifying `local_checkpoint == primary_max_seq_no`
    /// so callers can atomically add `replica_node_id` to `in_sync_allocation`.
    pub async fn recover<F, G>(
        &self,
        params: PeerRecoveryParams<'_>,
        mut apply_wal_op: F,
        mut finalize_in_sync: G,
    ) -> QuorixResult<PeerRecoveryReport>
    where
        F: FnMut(&WalRecord) -> QuorixResult<()>,
        G: FnMut(&NodeId, u64, i64) -> QuorixResult<()>,
    {
        let mut stage_history = vec![PeerRecoveryStage::Init];
        let mut quarantined = false;
        let mut quarantine_record = None;
        let mut discarded_stale_files = Vec::new();

        // 1. Verify local integrity and quarantine/clear corrupt shard files.
        stage_history.push(PeerRecoveryStage::VerifyLocalIntegrity);
        let integrity = self
            .verifier
            .verify_and_quarantine_if_corrupt(self.io.as_ref(), &self.buf_pool, &self.shard_dir)
            .await?;

        if let LocalIntegrityOutcome::Quarantined {
            record,
            cleared_files: _,
        } = integrity
        {
            stage_history.push(PeerRecoveryStage::QuarantineCorrupt);
            quarantined = true;
            quarantine_record = Some(record);
        }

        // 2. Discard any local segments from a stale/divergent primary term.
        if params.local_term < params.primary_checkpoint.primary_term
            && !params.stale_term_files.is_empty()
        {
            stage_history.push(PeerRecoveryStage::DiscardStaleTermSegments);
            for file_name in &params.stale_term_files {
                let path = self.shard_dir.join(file_name);
                if self.io.remove_file(&path).await.is_ok() {
                    discarded_stale_files.push(file_name.clone());
                }
            }
            let _ = self.io.fsync_dir(&self.shard_dir).await;
        }

        // 3. Acquire a SegmentPinningLease on the primary, pull missing files, always release lease.
        stage_history.push(PeerRecoveryStage::FetchSegments);
        let file_names: Vec<String> = params
            .primary_checkpoint
            .files
            .iter()
            .map(|f| f.file_name.clone())
            .collect();
        let now_ms = self.clock.now_unix_ms();
        let lease_id = self.pinning_leases.acquire_lease(
            params.replica_node_id.clone(),
            params.primary_checkpoint.segment_gen,
            file_names,
            now_ms,
        )?;

        let pull_result = self
            .pull_coordinator
            .pull_and_apply(&params.primary_checkpoint)
            .await;

        // Always release the pinning lease once the pull attempt concludes.
        let _ = self.pinning_leases.release_lease(lease_id);

        let pull_outcome = pull_result?;
        let (fetched_files, checkpoint_seq_no) = match pull_outcome {
            ReplicaPullOutcome::Applied {
                fetched_files,
                max_seq_no,
                ..
            } => (fetched_files, i64::try_from(max_seq_no).unwrap_or(i64::MAX)),
            ReplicaPullOutcome::IgnoredStale { .. } => (
                Vec::new(),
                i64::try_from(params.primary_checkpoint.max_seq_no).unwrap_or(i64::MAX),
            ),
        };

        // 4. Replay tail WAL operations (seq_no > checkpoint.max_seq_no) up to primary_max_seq_no.
        stage_history.push(PeerRecoveryStage::ReplayTailWal);
        let mut replayed_wal_ops = 0usize;
        let mut local_checkpoint = checkpoint_seq_no;

        if let Some(wal_dir) = params.tail_wal_dir {
            let replay = replay_wal_dir(
                self.io.as_ref(),
                &self.buf_pool,
                wal_dir,
                params.shard_uuid,
                params.min_wal_gen,
                replay_options_for_commit(params.min_wal_gen),
            )
            .await?;
            if let Some(ref trunc) = replay.truncation
                && trunc.is_interior_corruption
            {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "WAL corruption during peer recovery file [wal_{:016x}.qwal] offset [{}] lsn_range [{:?}..{:?}]: {}",
                        trunc.wal_gen,
                        trunc.offset,
                        trunc.last_valid_lsn,
                        trunc.next_valid_lsn,
                        trunc.reason
                    ),
                    caused_by: None,
                });
            }

            let mut by_seq: BTreeMap<i64, &WalRecord> = BTreeMap::new();
            for rec in replay.records() {
                let seq = rec.seq_no.as_i64();
                if seq <= checkpoint_seq_no {
                    continue;
                }
                if params.primary_max_seq_no >= 0 && seq > params.primary_max_seq_no {
                    continue;
                }
                if rec.primary_term.as_u64() > params.primary_checkpoint.primary_term {
                    continue;
                }
                match by_seq.get(&seq) {
                    Some(existing)
                        if existing.primary_term.as_u64() >= rec.primary_term.as_u64() => {}
                    _ => {
                        by_seq.insert(seq, rec);
                    }
                }
            }

            if let Some((missing_lo, missing_hi)) =
                find_seq_hole(checkpoint_seq_no, by_seq.keys().copied())
            {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "peer recovery WAL gap after checkpoint {checkpoint_seq_no}: missing seq_no [{missing_lo}..={missing_hi}]"
                    ),
                    caused_by: None,
                });
            }

            for (seq, rec) in by_seq {
                apply_wal_op(rec)?;
                local_checkpoint = seq;
                replayed_wal_ops = replayed_wal_ops.saturating_add(1);
            }
        }

        // 5. Verify local_checkpoint == primary_max_seq_no and transition Initializing -> Started.
        if local_checkpoint != params.primary_max_seq_no {
            return Err(QuorixError::Internal {
                reason: format!(
                    "peer recovery checkpoint mismatch: local_checkpoint={local_checkpoint}, primary_max_seq_no={}",
                    params.primary_max_seq_no
                ),
                caused_by: None,
            });
        }

        stage_history.push(PeerRecoveryStage::FinalizeInSync);
        finalize_in_sync(
            &params.replica_node_id,
            params.primary_checkpoint.primary_term,
            local_checkpoint,
        )?;

        Ok(PeerRecoveryReport {
            stage_history,
            quarantined,
            quarantine_record,
            discarded_stale_files,
            fetched_files,
            replayed_wal_ops,
            final_state: ShardAllocationState::Started,
            final_term: params.primary_checkpoint.primary_term,
            final_seq_no: local_checkpoint,
        })
    }
}

async fn read_entire_file<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
) -> QuorixResult<Vec<u8>> {
    let file = io.open_buffered(path, OpenFlags::read_only()).await?;
    let total_len = usize::try_from(file.len().await?).map_err(|_| QuorixError::Io {
        reason: format!("file '{}' exceeds addressable memory", path.display()),
        caused_by: None,
    })?;
    let mut out = Vec::with_capacity(total_len);
    let mut offset = 0u64;
    while (offset as usize) < total_len {
        let remaining = total_len - offset as usize;
        let to_read = remaining.min(64 * 1024);
        let buf = buf_pool.acquire(to_read);
        let (res, buf) = file.read_at(offset, to_read, buf).await;
        let n = res?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
        offset = offset.saturating_add(n as u64);
    }
    Ok(out)
}

async fn clear_corrupt_shard_files<S: StorageIo>(
    io: &S,
    shard_dir: &Path,
    entries: &[std::path::PathBuf],
) -> QuorixResult<Vec<String>> {
    let mut cleared = Vec::new();
    for path in entries {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let is_shard_artifact = SegmentFileKind::from_file_name(name).is_some()
                || parse_commit_meta_filename(name).is_some()
                || name.ends_with(".repl.tmp");
            if is_shard_artifact && io.remove_file(path).await.is_ok() {
                cleared.push(name.to_owned());
            }
        }
    }
    let _ = io.fsync_dir(shard_dir).await;
    Ok(cleared)
}
