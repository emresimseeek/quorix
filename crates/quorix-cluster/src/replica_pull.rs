//! Replica pull pipeline with mapping version barrier, incremental file diff,
//! per-chunk/whole-file `XXH3-128` verification, retry, and atomic `commit_<gen>.qmeta` commit.
//!
//! Strictly 100% safe Rust. Never `mmap`s mutable staging or `.qmeta` files; all writes go
//! through [`StorageIo`] (`write_at` + `fsync` + `atomic_rename` + `fsync_dir`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    NodeId, PrimaryTerm, QuorixClock, QuorixError, QuorixResult, SegmentUlid, SeqNo, SystemClock,
};
use quorix_raft::MappingVersionBarrier;
use quorix_storage::{
    AlignedBufPool, CommitMeta, NoPinnedSegments, OpenFlags, PAGE_SIZE, RandomReadWrite,
    SegmentFileRef, ShardCommitManager, StorageIo, SyncMode,
};
use quorix_transport::{QuorixNetwork, SEGMENT_CHUNK_BYTES, SegmentFetchRequest};
use xxhash_rust::xxh3::{Xxh3, xxh3_64, xxh3_128};

use crate::pinning_lease::is_lease_evicted_error;
use crate::repl_stats::{ReplicationStage, SegmentReplicationStats};
use crate::segment_repl::{
    ReplicationCheckpoint, SegmentFileKind, SegmentFileSpec, compute_segment_file_spec,
};

const DEFAULT_MAPPING_BARRIER_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAX_RETRIES: u32 = 3;
const REPL_TEMP_SUFFIX: &str = ".repl.tmp";

/// Configuration governing a [`ReplicaPullCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaPullConfig {
    /// Maximum time to wait for `quorix_raft::MappingVersionBarrier` before failing the pull.
    pub mapping_barrier_timeout: Duration,
    /// Maximum number of retry attempts after a corrupted chunk, truncation, or digest mismatch.
    pub max_retries: u32,
    /// Expected maximum payload size per streamed chunk (defaults to `SEGMENT_CHUNK_BYTES`).
    pub max_chunk_bytes: usize,
    /// Whether obsolete unreferenced segment files should be pruned after atomic commit.
    pub prune_obsolete_files: bool,
}

impl Default for ReplicaPullConfig {
    fn default() -> Self {
        Self {
            mapping_barrier_timeout: DEFAULT_MAPPING_BARRIER_TIMEOUT,
            max_retries: DEFAULT_MAX_RETRIES,
            max_chunk_bytes: SEGMENT_CHUNK_BYTES,
            prune_obsolete_files: true,
        }
    }
}

/// Outcome returned by [`ReplicaPullCoordinator::pull_and_apply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplicaPullOutcome {
    /// Checkpoint was newer, passed the mapping barrier, verified, and atomically committed.
    Applied {
        /// Primary term committed.
        primary_term: u64,
        /// Segment generation committed.
        segment_gen: u64,
        /// Max sequence number reflected in the commit.
        max_seq_no: u64,
        /// Local committed mapping version observed when applying.
        mapping_version: u64,
        /// Files fetched from the primary during this sync.
        fetched_files: Vec<String>,
        /// Files already present locally with matching `XXH3-128` digests (not re-fetched).
        skipped_files: Vec<String>,
        /// Obsolete unreferenced segment files removed after commit.
        pruned_files: Vec<String>,
        /// Total verified bytes fetched from the primary during this sync.
        bytes_fetched: u64,
        /// Number of corrupted-chunk / verification retries required during this sync.
        corrupted_chunk_retries: u64,
        /// Path to the newly durable `commit_<gen:016x>.qmeta` file.
        commit_path: PathBuf,
    },
    /// Checkpoint was stale relative to the replica's live `(term, gen)` and cleanly ignored.
    IgnoredStale {
        /// Replica's current live primary term.
        local_term: u64,
        /// Replica's current live segment generation.
        local_gen: u64,
        /// Rejected checkpoint primary term.
        checkpoint_term: u64,
        /// Rejected checkpoint segment generation.
        checkpoint_gen: u64,
    },
}

#[derive(Debug, Default)]
struct ReplicaState {
    local_term: u64,
    local_gen: u64,
    local_max_seq_no: u64,
    local_global_checkpoint: u64,
    local_files: BTreeMap<String, SegmentFileSpec>,
    local_checkpoint: Option<ReplicationCheckpoint>,
}

/// Pulls, verifies, and atomically commits primary [`ReplicationCheckpoint`] manifests on a
/// replica shard without executing any document indexing (`replica_indexing_ops == 0`).
pub struct ReplicaPullCoordinator<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    index_name: String,
    shard_id: u32,
    shard_uuid: [u8; 16],
    primary_node: NodeId,
    network: Arc<dyn QuorixNetwork>,
    mapping_barrier: MappingVersionBarrier,
    config: ReplicaPullConfig,
    stats: Arc<SegmentReplicationStats>,
    clock: Arc<dyn QuorixClock>,
    commit_manager: ShardCommitManager<S>,
    pull_lock: tokio::sync::Mutex<()>,
    state: std::sync::Mutex<ReplicaState>,
}

impl<S: StorageIo> std::fmt::Debug for ReplicaPullCoordinator<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplicaPullCoordinator")
            .field("index_name", &self.index_name)
            .field("shard_id", &self.shard_id)
            .field("primary_node", &self.primary_node)
            .field("shard_dir", &self.shard_dir)
            .finish()
    }
}

impl<S: StorageIo> ReplicaPullCoordinator<S> {
    /// Constructs a new [`ReplicaPullCoordinator`].
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinator wires explicit storage, network, barrier, and shard identity boundaries"
    )]
    #[must_use]
    pub fn new(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: PathBuf,
        index_name: impl Into<String>,
        shard_id: u32,
        shard_uuid: [u8; 16],
        primary_node: NodeId,
        network: Arc<dyn QuorixNetwork>,
        mapping_barrier: MappingVersionBarrier,
        config: ReplicaPullConfig,
    ) -> Self {
        let index_name = index_name.into();
        let stats = Arc::new(SegmentReplicationStats::new(index_name.clone(), shard_id));
        let commit_manager = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            shard_uuid,
            None,
        );
        Self {
            io,
            buf_pool,
            shard_dir,
            index_name,
            shard_id,
            shard_uuid,
            primary_node,
            network,
            mapping_barrier,
            config,
            stats,
            clock: Arc::new(SystemClock::new()),
            commit_manager,
            pull_lock: tokio::sync::Mutex::new(()),
            state: std::sync::Mutex::new(ReplicaState::default()),
        }
    }

    /// Overrides the clock used to compute `time_lag_ms`.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn QuorixClock>) -> Self {
        self.clock = clock;
        self
    }

    /// Returns the shared [`SegmentReplicationStats`] tracker for this replica shard.
    #[must_use]
    pub fn stats(&self) -> Arc<SegmentReplicationStats> {
        Arc::clone(&self.stats)
    }

    /// Returns the latest live [`ReplicationCheckpoint`] committed on this replica, if any.
    pub async fn live_checkpoint(&self) -> Option<ReplicationCheckpoint> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .local_checkpoint
            .clone()
    }

    /// Returns the replica's current live `(primary_term, segment_gen)`.
    pub async fn live_term_gen(&self) -> (u64, u64) {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.local_term, guard.local_gen)
    }

    /// Returns the replica shard directory path.
    #[must_use]
    pub fn shard_dir(&self) -> &Path {
        &self.shard_dir
    }

    /// Pulls and applies `initial_checkpoint`, automatically refreshing to the latest primary
    /// checkpoint via `fetch_latest_checkpoint` if the primary evicts the active pinning lease
    /// mid-transfer (`LeaseEvicted`).
    pub async fn pull_and_apply_with_refresh<F, Fut>(
        &self,
        initial_checkpoint: &ReplicationCheckpoint,
        mut fetch_latest_checkpoint: F,
    ) -> QuorixResult<ReplicaPullOutcome>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = QuorixResult<ReplicationCheckpoint>>,
    {
        let mut current = initial_checkpoint.clone();
        let max_attempts = u64::from(self.config.max_retries) + 1;
        for attempt in 0..max_attempts {
            match self.pull_and_apply(&current).await {
                Ok(outcome) => return Ok(outcome),
                Err(err) if is_lease_evicted_error(&err) && attempt + 1 < max_attempts => {
                    current = fetch_latest_checkpoint().await?;
                }
                Err(err) => return Err(err),
            }
        }
        Err(QuorixError::ServiceUnavailable {
            reason: format!(
                "exhausted {max_attempts} checkpoint refreshes after LeaseEvicted for {}[{}]",
                self.index_name, self.shard_id
            ),
        })
    }

    /// Pulls and atomically applies `checkpoint`:
    /// 1. Rejects stale `(primary_term, segment_gen)` checkpoints.
    /// 2. Waits for `MappingVersionBarrier >= checkpoint.mapping_version`.
    /// 3. Diffs missing/changed immutable files against local state & disk `XXH3-128`.
    /// 4. Fetches missing files in 64 KiB chunks with per-chunk + whole-file `XXH3-128` verification
    ///    and clean `.repl.tmp` discard + retry on corruption/truncation.
    /// 5. Fsyncs files, atomically renames into place, commits `commit_<gen:016x>.qmeta`
    ///    (`fsync` + `atomic_rename` + `fsync_dir`), updates stats, and prunes obsolete files.
    pub async fn pull_and_apply(
        &self,
        checkpoint: &ReplicationCheckpoint,
    ) -> QuorixResult<ReplicaPullOutcome> {
        checkpoint.validate()?;
        if checkpoint.index_name != self.index_name || checkpoint.shard_id != self.shard_id {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "checkpoint target ({}, shard {}) does not match replica ({}, shard {})",
                    checkpoint.index_name, checkpoint.shard_id, self.index_name, self.shard_id
                ),
            });
        }

        let _pull_guard = self.pull_lock.lock().await;

        let (local_term, local_gen, local_files_snapshot) = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (state.local_term, state.local_gen, state.local_files.clone())
        };

        // 1. Reject stale checkpoints without mutating live replica state or lag metrics.
        if checkpoint.is_stale_for(local_term, local_gen) {
            return Ok(ReplicaPullOutcome::IgnoredStale {
                local_term,
                local_gen,
                checkpoint_term: checkpoint.primary_term,
                checkpoint_gen: checkpoint.segment_gen,
            });
        }

        // Compute initial lag view for observability while waiting on mapping barrier / fetching.
        let (missing_specs, skipped_files) = self
            .diff_missing_files(checkpoint, &local_files_snapshot)
            .await;
        let bytes_behind = missing_specs
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.length_bytes));
        let files_behind = missing_specs.len() as u64;
        let checkpoints_behind = checkpoint.segment_gen.saturating_sub(local_gen).max(1);
        let now_ms = self.clock.now_unix_ms();
        let time_lag_ms = now_ms.saturating_sub(checkpoint.published_at_ms);

        self.stats.on_checkpoint_received(
            checkpoint.segment_gen,
            bytes_behind,
            files_behind,
            checkpoints_behind,
            time_lag_ms,
        );

        // 2. Wait for Raft-committed mapping_version BEFORE fetching/committing.
        self.stats.set_stage(ReplicationStage::WaitingForMapping);
        let applied_mapping_version = match self
            .mapping_barrier
            .wait_for_version(
                &checkpoint.index_name,
                checkpoint.mapping_version,
                self.config.mapping_barrier_timeout,
            )
            .await
        {
            Ok(v) => v,
            Err(err) => {
                self.stats.set_stage(ReplicationStage::Failed);
                return Err(err);
            }
        };

        // 3 & 4. Fetch ONLY missing files in 64 KiB chunks with integrity verification & retry.
        self.stats.set_stage(ReplicationStage::FetchingSegments);
        let mut fetched_files = Vec::with_capacity(missing_specs.len());
        let mut downloaded_paths = Vec::with_capacity(missing_specs.len());
        let mut bytes_fetched = 0u64;
        let mut total_retries = 0u64;

        for spec in &missing_specs {
            match self.fetch_verify_and_stage_file(spec).await {
                Ok((final_path, retries)) => {
                    fetched_files.push(spec.file_name.clone());
                    downloaded_paths.push(final_path);
                    bytes_fetched = bytes_fetched.saturating_add(spec.length_bytes);
                    total_retries = total_retries.saturating_add(retries);
                    self.stats.on_file_staged(spec.length_bytes);
                    self.stats.record_bytes_fetched(spec.length_bytes);
                    self.stats.record_file_fetched();
                }
                Err(err) => {
                    self.stats.set_stage(ReplicationStage::Failed);
                    return Err(err);
                }
            }
        }

        // 5. Atomic commit (`fsync` files + `commit_<gen>.qmeta.tmp` + `fsync` + `atomic_rename` + `fsync_dir`).
        self.stats.set_stage(ReplicationStage::Committing);
        let commit_gen = match self.commit_manager.current_gen() {
            Some(prev) if checkpoint.segment_gen <= prev => prev.saturating_add(1),
            _ => checkpoint.segment_gen,
        };
        let commit_meta = build_commit_meta(commit_gen, self.shard_uuid, checkpoint);

        let report = match self
            .commit_manager
            .commit_next(&commit_meta, &downloaded_paths, None, &NoPinnedSegments)
            .await
        {
            Ok(r) => r,
            Err(err) => {
                self.stats.set_stage(ReplicationStage::Failed);
                return Err(err);
            }
        };

        let mut pruned_files: Vec<String> = report
            .removed_obsolete_files
            .iter()
            .filter_map(|p| {
                let name = p.file_name()?.to_str()?;
                if name.ends_with(".qmeta") {
                    None
                } else {
                    Some(name.to_owned())
                }
            })
            .collect();
        if self.config.prune_obsolete_files {
            // Also prune any obsolete unreferenced `.qseg`/`.qvec`/`.del` that might remain if
            // the commit manager retention kept an older `.qmeta`.
            let keep: BTreeSet<&str> = checkpoint
                .files
                .iter()
                .map(|f| f.file_name.as_str())
                .collect();
            let extra = self.prune_unreferenced(&keep).await?;
            for name in extra {
                if !pruned_files.contains(&name) {
                    pruned_files.push(name);
                }
            }
        }
        pruned_files.sort();

        // Update live replica state strictly after durable commit succeeds.
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.local_term = checkpoint.primary_term;
            state.local_gen = checkpoint.segment_gen;
            state.local_max_seq_no = checkpoint.max_seq_no;
            state.local_global_checkpoint = checkpoint.global_checkpoint;
            state.local_files = checkpoint
                .files
                .iter()
                .filter(|f| f.file_kind != SegmentFileKind::Qmeta)
                .map(|f| (f.file_name.clone(), f.clone()))
                .collect();
            state.local_checkpoint = Some(checkpoint.clone());
        }

        self.stats.on_checkpoint_committed(checkpoint.segment_gen);

        Ok(ReplicaPullOutcome::Applied {
            primary_term: checkpoint.primary_term,
            segment_gen: checkpoint.segment_gen,
            max_seq_no: checkpoint.max_seq_no,
            mapping_version: applied_mapping_version,
            fetched_files,
            skipped_files,
            pruned_files,
            bytes_fetched,
            corrupted_chunk_retries: total_retries,
            commit_path: report.commit_path,
        })
    }

    async fn diff_missing_files(
        &self,
        checkpoint: &ReplicationCheckpoint,
        local_files: &BTreeMap<String, SegmentFileSpec>,
    ) -> (Vec<SegmentFileSpec>, Vec<String>) {
        let mut missing = Vec::new();
        let mut skipped = Vec::new();

        for spec in &checkpoint.files {
            if spec.file_kind == SegmentFileKind::Qmeta {
                continue;
            }
            if let Some(existing) = local_files.get(&spec.file_name)
                && existing.file_xxh3_128 == spec.file_xxh3_128
                && existing.length_bytes == spec.length_bytes
            {
                skipped.push(spec.file_name.clone());
                continue;
            }
            // Fallback check in case the file already exists on disk (e.g. post-restart).
            if let Ok(disk_spec) = compute_segment_file_spec(
                &*self.io,
                &self.buf_pool,
                &self.shard_dir,
                &spec.file_name,
            )
            .await
                && disk_spec.file_xxh3_128 == spec.file_xxh3_128
                && disk_spec.length_bytes == spec.length_bytes
            {
                skipped.push(spec.file_name.clone());
                continue;
            }
            missing.push(spec.clone());
        }

        (missing, skipped)
    }

    async fn fetch_verify_and_stage_file(
        &self,
        spec: &SegmentFileSpec,
    ) -> QuorixResult<(PathBuf, u64)> {
        let tmp_path = self
            .shard_dir
            .join(format!("{}{REPL_TEMP_SUFFIX}", spec.file_name));
        let final_path = self.shard_dir.join(&spec.file_name);
        let segment_id = spec
            .file_name
            .strip_suffix(spec.file_kind.extension())
            .unwrap_or(&spec.file_name)
            .to_owned();

        let mut retries = 0u64;
        let max_attempts = u64::from(self.config.max_retries) + 1;

        for attempt in 0..max_attempts {
            let result = self
                .fetch_single_attempt(spec, &segment_id, &tmp_path, &final_path)
                .await;
            match result {
                Ok(()) => return Ok((final_path, retries)),
                Err(err) => {
                    // Best-effort cleanup of corrupted/partial staging file before retrying.
                    let _ = self.io.remove_file(&tmp_path).await;
                    if is_lease_evicted_error(&err) {
                        return Err(err);
                    }
                    let is_last = attempt + 1 >= max_attempts;
                    if is_last {
                        return Err(err);
                    }
                    retries = retries.saturating_add(1);
                    self.stats.record_corrupted_chunk_retry();
                    self.stats.set_stage(ReplicationStage::FetchingSegments);
                }
            }
        }

        Err(QuorixError::StorageCorruption {
            reason: format!(
                "exhausted {max_attempts} attempts fetching segment file '{}'",
                spec.file_name
            ),
            caused_by: None,
        })
    }

    async fn fetch_single_attempt(
        &self,
        spec: &SegmentFileSpec,
        segment_id: &str,
        tmp_path: &Path,
        final_path: &Path,
    ) -> QuorixResult<()> {
        let req = SegmentFetchRequest {
            index: self.index_name.clone(),
            shard_id: self.shard_id,
            segment_id: segment_id.to_owned(),
            file_name: spec.file_name.clone(),
            offset: 0,
            // 0 signals "stream until EOF" in PrimaryCheckpointPublisher::serve_segment_fetch.
            length: u32::try_from(spec.length_bytes).unwrap_or(0),
        };

        let mut stream = self
            .network
            .fetch_segment_chunks(self.primary_node.clone(), req)
            .await?;

        let tmp_file = self
            .io
            .open_buffered(tmp_path, OpenFlags::create_truncate())
            .await?;

        let chunk_cap = self.config.max_chunk_bytes.max(PAGE_SIZE);
        let mut buf = self.buf_pool.acquire(chunk_cap);
        let mut hasher = Xxh3::new();
        let mut written = 0u64;

        while let Some(item) = stream.recv().await {
            let chunk = item?;
            if chunk.payload.len() > self.config.max_chunk_bytes {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "chunk for '{}' exceeds max size ({} > {})",
                        spec.file_name,
                        chunk.payload.len(),
                        self.config.max_chunk_bytes
                    ),
                    caused_by: None,
                });
            }
            if chunk.offset != written {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "chunk offset mismatch for '{}': expected {written}, got {}",
                        spec.file_name, chunk.offset
                    ),
                    caused_by: None,
                });
            }
            let actual_chunk_xxh3 = xxh3_64(&chunk.payload);
            if actual_chunk_xxh3 != chunk.checksum_xxh3 {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "chunk XXH3 mismatch for '{}' at offset {} (expected {:#018x}, got {:#018x})",
                        spec.file_name, chunk.offset, chunk.checksum_xxh3, actual_chunk_xxh3
                    ),
                    caused_by: None,
                });
            }

            if !chunk.payload.is_empty() {
                let mut pos = 0usize;
                while pos < chunk.payload.len() {
                    let take = (chunk.payload.len() - pos).min(buf.cap());
                    buf.copy_from_slice(&chunk.payload[pos..pos + take]);
                    let (res, returned) = tmp_file
                        .write_at(written + pos as u64, buf, SyncMode::None)
                        .await;
                    buf = returned;
                    let wrote = res?;
                    if wrote == 0 {
                        return Err(QuorixError::Io {
                            reason: format!(
                                "zero-byte write staging '{}' at offset {}",
                                tmp_path.display(),
                                written + pos as u64
                            ),
                            caused_by: None,
                        });
                    }
                    pos += wrote;
                }
                hasher.update(&chunk.payload);
                written = written.saturating_add(chunk.payload.len() as u64);
            }
        }

        drop(buf);

        self.stats.set_stage(ReplicationStage::Verifying);
        if written != spec.length_bytes {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "truncated segment file '{}': expected {} bytes, received {written} bytes",
                    spec.file_name, spec.length_bytes
                ),
                caused_by: None,
            });
        }
        let actual_file_xxh3 = hasher.digest128();
        if actual_file_xxh3 != spec.file_xxh3_128 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "whole-file XXH3-128 mismatch for '{}': expected {:#034x}, got {:#034x}",
                    spec.file_name, spec.file_xxh3_128, actual_file_xxh3
                ),
                caused_by: None,
            });
        }

        tmp_file.fsync().await?;
        drop(tmp_file);
        self.io.atomic_rename(tmp_path, final_path).await?;
        Ok(())
    }

    async fn prune_unreferenced(&self, keep: &BTreeSet<&str>) -> QuorixResult<Vec<String>> {
        let mut removed = Vec::new();
        let entries = self.io.read_dir(&self.shard_dir).await?;
        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(kind) = SegmentFileKind::from_file_name(name) else {
                continue;
            };
            if kind == SegmentFileKind::Qmeta || keep.contains(name) {
                continue;
            }
            if self.io.remove_file(&path).await.is_ok() {
                removed.push(name.to_owned());
            }
        }
        if !removed.is_empty() {
            self.io.fsync_dir(&self.shard_dir).await?;
        }
        Ok(removed)
    }
}

/// The ULID in a canonical segment file name (`seg_<ULID>.qseg`), or `None` for any other name.
fn canonical_segment_ulid(file_name: &str) -> Option<SegmentUlid> {
    let text = file_name
        .strip_prefix(quorix_index::DEL_FILENAME_PREFIX)?
        .strip_suffix(".qseg")?;
    let ulid = text.parse::<SegmentUlid>().ok()?;
    (ulid.to_string() == text).then_some(ulid)
}

fn build_commit_meta(
    commit_gen: u64,
    shard_uuid: [u8; 16],
    checkpoint: &ReplicationCheckpoint,
) -> CommitMeta {
    let mut by_stem_qvec: BTreeMap<&str, &SegmentFileSpec> = BTreeMap::new();
    let mut by_stem_del: BTreeMap<&str, &SegmentFileSpec> = BTreeMap::new();
    // Canonical live-docs files (`seg_<ulid>_<gen>.del`) by the stem of their segment; the
    // newest generation of a segment wins.
    let mut by_segment_del: BTreeMap<String, (u64, &SegmentFileSpec)> = BTreeMap::new();
    let mut qsegs: Vec<&SegmentFileSpec> = Vec::new();

    for spec in &checkpoint.files {
        match spec.file_kind {
            SegmentFileKind::Qseg => qsegs.push(spec),
            SegmentFileKind::Qvec => {
                if let Some(stem) = spec.file_name.strip_suffix(".qvec") {
                    by_stem_qvec.insert(stem, spec);
                }
            }
            SegmentFileKind::Del => {
                if let Some((ulid, del_gen)) = quorix_index::parse_del_filename(&spec.file_name) {
                    let stem = format!("seg_{ulid}");
                    if by_segment_del
                        .get(&stem)
                        .is_none_or(|(newest, _)| del_gen > *newest)
                    {
                        by_segment_del.insert(stem, (del_gen, spec));
                    }
                } else if let Some(stem) = spec.file_name.strip_suffix(".del") {
                    by_stem_del.insert(stem, spec);
                }
            }
            SegmentFileKind::Qmeta => {}
        }
    }

    let segments = qsegs
        .into_iter()
        .map(|qseg| {
            let stem = qseg
                .file_name
                .strip_suffix(".qseg")
                .unwrap_or(&qseg.file_name);
            // The canonical file name carries the segment's ULID, which its `.del` files name
            // too, so recovery of the pulled directory matches them. Other names get a stable
            // derived one.
            let ulid = canonical_segment_ulid(&qseg.file_name).unwrap_or_else(|| {
                SegmentUlid::from_bytes(xxh3_128(qseg.file_name.as_bytes()).to_le_bytes())
            });
            let mut seg_ref =
                SegmentFileRef::new(ulid, qseg.file_name.clone(), 0, 0, qseg.length_bytes);
            seg_ref.qseg_file_xxh3_128 = qseg.file_xxh3_128.to_le_bytes().to_vec();
            if let Some(qvec) = by_stem_qvec.get(stem) {
                seg_ref.qvec_filename = Some(qvec.file_name.clone());
            }
            if let Some((del_gen, del)) = by_segment_del.get(stem) {
                seg_ref.del_filename = Some(del.file_name.clone());
                seg_ref.del_gen = *del_gen;
            } else if let Some(del) = by_stem_del.get(stem) {
                seg_ref.del_filename = Some(del.file_name.clone());
                seg_ref.del_gen = checkpoint.segment_gen;
            }
            seg_ref
        })
        .collect();

    let max_seq = i64::try_from(checkpoint.max_seq_no).unwrap_or(i64::MAX);
    let global_cp = i64::try_from(checkpoint.global_checkpoint)
        .unwrap_or(i64::MAX)
        .min(max_seq);

    CommitMeta::new(
        commit_gen,
        shard_uuid,
        PrimaryTerm::new(checkpoint.primary_term),
        SeqNo::from_raw(global_cp).unwrap_or(SeqNo::UNASSIGNED),
        SeqNo::from_raw(max_seq).unwrap_or(SeqNo::UNASSIGNED),
        0,
        segments,
    )
}

#[cfg(test)]
mod build_commit_meta_tests {
    use super::*;

    fn spec(file_name: &str, file_kind: SegmentFileKind) -> SegmentFileSpec {
        SegmentFileSpec {
            file_name: file_name.to_owned(),
            file_kind,
            length_bytes: 1,
            file_xxh3_128: 0,
        }
    }

    #[test]
    fn commit_references_the_newest_canonical_live_docs_of_each_segment() {
        let ulid = SegmentUlid::from_bytes([4u8; 16]);
        let other = SegmentUlid::from_bytes([5u8; 16]);
        let checkpoint = ReplicationCheckpoint {
            index_name: "logs".to_owned(),
            shard_id: 0,
            primary_term: 1,
            segment_gen: 9,
            max_seq_no: 10,
            global_checkpoint: 10,
            mapping_version: 1,
            files: vec![
                spec(&format!("seg_{ulid}.qseg"), SegmentFileKind::Qseg),
                spec(&format!("seg_{other}.qseg"), SegmentFileKind::Qseg),
                spec(&quorix_index::del_filename(ulid, 1), SegmentFileKind::Del),
                spec(&quorix_index::del_filename(ulid, 3), SegmentFileKind::Del),
                spec(&quorix_index::del_filename(ulid, 2), SegmentFileKind::Del),
            ],
            published_at_ms: 0,
        };
        let meta = build_commit_meta(1, [0u8; 16], &checkpoint);
        let by_name = |name: String| {
            meta.segments
                .iter()
                .find(|s| s.qseg_filename == name)
                .expect("segment ref")
        };
        let with_del = by_name(format!("seg_{ulid}.qseg"));
        assert_eq!(
            with_del.del_filename.as_deref(),
            Some(quorix_index::del_filename(ulid, 3).as_str())
        );
        assert_eq!(with_del.del_gen, 3);
        let without = by_name(format!("seg_{other}.qseg"));
        assert!(without.del_filename.is_none());
    }

    #[test]
    fn segment_ref_carries_the_ulid_of_the_canonical_file_names() {
        let ulid = SegmentUlid::from_bytes([4u8; 16]);
        let del_name = quorix_index::del_filename(ulid, 2);
        let checkpoint = ReplicationCheckpoint {
            index_name: "logs".to_owned(),
            shard_id: 0,
            primary_term: 1,
            segment_gen: 1,
            max_seq_no: 1,
            global_checkpoint: 1,
            mapping_version: 1,
            files: vec![
                spec(&format!("seg_{ulid}.qseg"), SegmentFileKind::Qseg),
                spec("custom.qseg", SegmentFileKind::Qseg),
                spec(&del_name, SegmentFileKind::Del),
            ],
            published_at_ms: 0,
        };
        let meta = build_commit_meta(1, [0u8; 16], &checkpoint);
        let canonical = meta
            .segments
            .iter()
            .find(|s| s.qseg_filename == format!("seg_{ulid}.qseg"))
            .expect("canonical segment");
        assert_eq!(
            canonical.segment_ulid.as_slice(),
            ulid.as_bytes().as_slice()
        );
        // The live-docs file belongs to the same segment, so recovery accepts it.
        assert_eq!(canonical.del_filename.as_deref(), Some(del_name.as_str()));
        let custom = meta
            .segments
            .iter()
            .find(|s| s.qseg_filename == "custom.qseg")
            .expect("custom segment");
        assert_ne!(custom.segment_ulid.as_slice(), ulid.as_bytes().as_slice());
        assert_eq!(canonical_segment_ulid("seg_not-a-ulid.qseg"), None);
    }
}
