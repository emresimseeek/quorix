//! Crash-safe node-local splitting of one index copy (`<uuid>/0`) into `<uuid>/0..N`.
//!
//! Builds staged `<uuid>/<n>.tmp` directories with hard links of immutable `.qseg`/`.qvec`
//! files (falling back to fsynced copies when hard links are rejected), per-shard `.del` files
//! preserving all existing tombstones plus foreign-shard documents (whole nested blocks move
//! with their root parent), commits preserving `max_seq_no`/`global_checkpoint`/`primary_term`,
//! and empty `wal/` directories. A single atomic `SPLIT_COMPLETE` marker commits the switch;
//! [`finish_or_undo_split`] safely rolls back before the marker or completes renames after it.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use quorix_common::{
    BitsetView, FieldId, FixedBitset, IndexUuid, QuorixError, QuorixResult, SegmentUlid, ShardMath,
};
use quorix_index::qseg::{QsegReader, SectionKind};
use quorix_index::{
    BlockJoinReader, DocValuesError, DocValuesSectionReader, IdPrimaryIndexReader, LiveDocs,
    MAX_DEL_FILE_BYTES, SortedKeywordColumnReader, decode_doc_values_bytes, del_filename,
    parse_del_filename,
};
use quorix_storage::{
    CommitMeta, SegmentFileRef, WalOpType, WalReplayReader, commit_meta_filename,
    decode_commit_meta, encode_commit_meta, is_wal_alloc_temp_filename, parse_commit_meta_filename,
    parse_wal_segment_filename,
};

/// Marker file written atomically inside `<uuid>/` once all `<n>.tmp` directories are durable.
pub const SPLIT_COMPLETE_MARKER: &str = "SPLIT_COMPLETE";

/// Temporary file atomically renamed to [`SPLIT_COMPLETE_MARKER`].
pub const SPLIT_COMPLETE_TEMP: &str = "SPLIT_COMPLETE.tmp";

/// Marker file written inside every shard directory created for a split index so startup can
/// tell a split shard `0` apart from an unconverted whole `<uuid>/0` even after other units move.
pub const SPLIT_UNIT_MARKER: &str = "SPLIT_UNIT";

/// Temporary file atomically renamed to [`SPLIT_UNIT_MARKER`].
const SPLIT_UNIT_MARKER_TEMP: &str = "SPLIT_UNIT.tmp";

/// Observed shard layout under `<uuid>/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskShardLayout {
    /// No shard directory exists under `<uuid>/`.
    Absent,
    /// Only `<uuid>/0` exists and it has no [`SPLIT_UNIT_MARKER`].
    Whole,
    /// `<uuid>/0` carries [`SPLIT_UNIT_MARKER`], or shard directories `> 0` exist.
    Split {
        /// Shard count recorded in `<uuid>/0/SPLIT_UNIT` when present.
        recorded_shards: Option<u32>,
        /// Highest numeric shard directory observed under `<uuid>/`.
        highest_shard: u32,
    },
}

/// Decision for reconciling an index's on-disk layout with its committed cluster metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutAction {
    /// No shard directory exists on disk.
    Absent,
    /// Layout matches `meta`; open units normally.
    Open,
    /// `meta` is split, disk holds the old whole `<uuid>/0`, and `me` is listed as both
    /// `in_sync` and `converting` on every unit: split `<uuid>/0` in place before opening.
    ConvertLocal,
    /// `meta` is split, disk holds the old whole `<uuid>/0`, and `me` is no longer converting on
    /// every unit: remove `<uuid>/0` and recover units from the primary.
    DiscardAndRecover,
    /// `meta` is whole while disk already holds a split layout; fail closed.
    RefuseSplitOnWhole,
    /// `meta` is split, disk holds a whole `<uuid>/0` without `converting`, and `me` is still
    /// in `in_sync` or `primary` of unit `0`: keep the files and refuse only this index.
    RefuseMissingSplitMarker,
    /// Recorded or observed shard count on disk disagrees with `meta.settings.number_of_shards`.
    RefuseCountMismatch {
        /// Shard count inferred from disk.
        disk_shards: u32,
        /// Shard count stored in cluster state.
        state_shards: u32,
    },
}

/// Hidden keyword column storing custom document routing (`quorix_agg::ROUTING_COLUMN`).
const ROUTING_COLUMN: &str = "_quorix_routing";

/// Options for splitting one local index copy `<uuid>/0` into `number_of_shards` directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitOptions {
    /// Target shard count (`>= 2`).
    pub number_of_shards: u32,
    /// OpenSearch-compatible shard routing math (`routing_num_shards`, `routing_factor`, `partition_size`).
    pub math: ShardMath,
    /// Precondition confirmed by the caller that no writer holds `<uuid>/0` open.
    pub source_closed: bool,
    /// Optional UUID guard matched against the source commit's `shard_uuid`.
    pub expected_uuid: Option<IndexUuid>,
}

/// Summary returned after [`split_shard_files`] finishes successfully.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitReport {
    /// Target shard count.
    pub number_of_shards: u32,
    /// Number of segments referenced by the source commit.
    pub source_segments: usize,
    /// Number of segments kept by each shard (`0..number_of_shards`).
    pub shard_segments: Vec<usize>,
    /// Live document count (including live nested docs) kept by each shard.
    pub shard_live_docs: Vec<u64>,
    /// Count of artifact files hard-linked from `<uuid>/0`.
    pub hard_linked_files: u64,
    /// Count of artifact files copied because hard-linking was unavailable or refused.
    pub copied_files: u64,
    /// Count of new `.del` files written.
    pub written_del_files: u64,
}

/// Outcome returned by [`finish_or_undo_split`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitRecoveryOutcome {
    /// Neither a marker nor temporary split directories were present.
    NothingToDo,
    /// No marker existed; temporary split directories were removed and `<uuid>/0` kept intact.
    Undone,
    /// Marker existed; all renames completed and old shard 0 plus the marker were removed.
    Finished {
        /// Number of shards recorded in [`SPLIT_COMPLETE_MARKER`].
        number_of_shards: u32,
    },
}

/// Discrete filesystem steps observed by internal crash-injection tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitStep {
    CreateTmpDir(u32),
    CreateTmpWalDir(u32),
    LinkOrCopyArtifact(u32),
    WriteDelTemp(u32),
    SyncDelTemp(u32),
    RenameDel(u32),
    WriteCommitTemp(u32),
    SyncCommitTemp(u32),
    RenameCommit(u32),
    SyncTmpWalDir(u32),
    SyncTmpDir(u32),
    SyncParentBeforeMarker,
    WriteMarkerTemp,
    SyncMarkerTemp,
    RenameMarker,
    SyncParentAfterMarker,
    RenameTargetShard(u32),
    SyncParentAfterTargetShard(u32),
    MoveOldShard0Aside,
    SyncParentAfterMoveOld0,
    RenameShard0IntoPlace,
    SyncParentAfterShard0,
    RemoveOldShard0,
    SyncParentAfterRemoveOld0,
    RemoveMarker,
    SyncParentAfterRemoveMarker,
    UndoRestoreShard0,
    UndoRemoveTemp,
    UndoSyncParent,
}

/// Splits `<uuid>/0` into `<uuid>/0..opts.number_of_shards` on disk using hard links where
/// supported and per-shard `.del` files.
///
/// Refuses to run when preconditions fail (open writer, missing commit, unflushed or corrupt WAL,
/// invalid routing math, or an already-present split layout).
pub fn split_shard_files(source_dir: &Path, opts: SplitOptions) -> QuorixResult<SplitReport> {
    let mut noop = |_step: SplitStep| Ok(());
    split_shard_files_with_hook(source_dir, opts, false, &mut noop)
}

/// Internal entry point exposing deterministic fault injection and forced copy fallback for tests.
pub fn split_shard_files_with_hook(
    source_dir: &Path,
    opts: SplitOptions,
    force_copy_links: bool,
    on_step: &mut impl FnMut(SplitStep) -> QuorixResult<()>,
) -> QuorixResult<SplitReport> {
    validate_options(source_dir, &opts)?;
    let parent = source_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| illegal("source directory has no parent <uuid> directory"))?;
    check_parent_layout_ready(parent, opts.number_of_shards)?;

    let source_commit = load_latest_commit(source_dir, opts.expected_uuid)?
        .ok_or_else(|| illegal("source shard has no valid commit; flush it before splitting"))?;
    verify_source_wal_flushed(source_dir, &source_commit)?;

    let n_shards = opts.number_of_shards as usize;
    let mut stage_and_commit = || -> QuorixResult<SplitReport> {
        let mut hard_linked_files = 0u64;
        let mut copied_files = 0u64;
        let mut written_del_files = 0u64;
        let mut per_shard_segments: Vec<Vec<SegmentFileRef>> = vec![Vec::new(); n_shards];
        let mut shard_live_docs = vec![0u64; n_shards];

        // Stage empty directories and WAL subdirs for every shard before copying artifacts.
        for n in 0..opts.number_of_shards {
            let tmp_dir = shard_tmp_dir(parent, n);
            fs::create_dir(&tmp_dir)?;
            on_step(SplitStep::CreateTmpDir(n))?;
            fs::create_dir(tmp_dir.join("wal"))?;
            on_step(SplitStep::CreateTmpWalDir(n))?;
        }

        // Process one segment at a time so memory stays bounded to per-segment bitsets and metadata.
        for seg_ref in &source_commit.segments {
            let stats = split_one_segment(
                source_dir,
                parent,
                seg_ref,
                &opts,
                force_copy_links,
                &mut per_shard_segments,
                &mut shard_live_docs,
                on_step,
            )?;
            hard_linked_files += stats.hard_linked;
            copied_files += stats.copied;
            written_del_files += stats.written_del;
        }

        // Write and fsync each shard's commit manifest, empty WAL dir, and staging dir.
        for (idx, segments) in per_shard_segments.iter().enumerate() {
            let n = idx as u32;
            let tmp_dir = shard_tmp_dir(parent, n);
            let meta = build_shard_commit(&source_commit, segments.clone());
            let encoded = encode_commit_meta(&meta)?;
            let commit_path = tmp_dir.join(commit_meta_filename(meta.commit_gen));
            let commit_tmp = sibling(&commit_path, ".tmp");
            write_bytes(&commit_tmp, &encoded)?;
            on_step(SplitStep::WriteCommitTemp(n))?;
            sync_file(&commit_tmp)?;
            on_step(SplitStep::SyncCommitTemp(n))?;
            fs::rename(&commit_tmp, &commit_path)?;
            on_step(SplitStep::RenameCommit(n))?;
            write_split_unit_marker(&tmp_dir, opts.number_of_shards)?;

            sync_dir(&tmp_dir.join("wal"))?;
            on_step(SplitStep::SyncTmpWalDir(n))?;
            sync_dir(&tmp_dir)?;
            on_step(SplitStep::SyncTmpDir(n))?;
        }

        // Ensure every staged directory and entry is durable before publishing the commit marker.
        sync_dir(parent)?;
        on_step(SplitStep::SyncParentBeforeMarker)?;

        let marker_tmp = parent.join(SPLIT_COMPLETE_TEMP);
        let marker = parent.join(SPLIT_COMPLETE_MARKER);
        write_bytes(
            &marker_tmp,
            format!("{}\n", opts.number_of_shards).as_bytes(),
        )?;
        on_step(SplitStep::WriteMarkerTemp)?;
        sync_file(&marker_tmp)?;
        on_step(SplitStep::SyncMarkerTemp)?;
        fs::rename(&marker_tmp, &marker)?;
        on_step(SplitStep::RenameMarker)?;
        sync_dir(parent)?;
        on_step(SplitStep::SyncParentAfterMarker)?;

        // Execute the exact same forward-completion path used during startup crash recovery.
        finish_committed_split(parent, opts.number_of_shards, on_step)?;

        let shard_segments = per_shard_segments.iter().map(Vec::len).collect();
        Ok(SplitReport {
            number_of_shards: opts.number_of_shards,
            source_segments: source_commit.segments.len(),
            shard_segments,
            shard_live_docs,
            hard_linked_files,
            copied_files,
            written_del_files,
        })
    };
    let result = stage_and_commit();
    // Free staging space immediately on failures before SPLIT_COMPLETE commits the split.
    if result.is_err() && matches!(path_present(&parent.join(SPLIT_COMPLETE_MARKER)), Ok(None)) {
        let _ = undo_uncommitted_split(parent, &mut |_| Ok(()));
    }
    result
}

/// Runs at startup for an `<uuid>` index directory to recover an interrupted split.
///
/// - Without [`SPLIT_COMPLETE_MARKER`]: restores `0.old` if `0` is missing, removes `*.tmp`
///   split directories and `SPLIT_COMPLETE.tmp`, keeping `<uuid>/0` intact.
/// - With [`SPLIT_COMPLETE_MARKER`]: finishes renaming `1..N` and swapping `0`, verifies every
///   shard directory exists, removes `0.old`, and deletes the marker last.
pub fn finish_or_undo_split(index_dir: &Path) -> QuorixResult<SplitRecoveryOutcome> {
    let mut noop = |_step: SplitStep| Ok(());
    finish_or_undo_split_with_hook(index_dir, &mut noop)
}

/// Runs [`finish_or_undo_split`] on every `<disk>/nodes/0/indices/<uuid>` directory across
/// `path_data`, including directories absent from cluster state.
pub fn recover_split_dirs(path_data: &[PathBuf]) -> QuorixResult<usize> {
    let mut recovered = 0usize;
    for disk in path_data {
        let indices_dir = disk.join("nodes").join("0").join("indices");
        let entries = match fs::read_dir(&indices_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        };
        for entry in entries {
            let entry = entry?;
            let ft = entry.file_type()?;
            if !ft.is_dir() && !ft.is_symlink() {
                continue;
            }
            match finish_or_undo_split(&entry.path())? {
                SplitRecoveryOutcome::NothingToDo => {}
                SplitRecoveryOutcome::Undone | SplitRecoveryOutcome::Finished { .. } => {
                    recovered += 1;
                }
            }
        }
    }
    Ok(recovered)
}

/// Internal entry point for [`finish_or_undo_split`] with deterministic step hooks for tests.
///
/// With no leftovers, returns [`SplitRecoveryOutcome::NothingToDo`] after a single `read_dir`.
pub fn finish_or_undo_split_with_hook(
    index_dir: &Path,
    on_step: &mut impl FnMut(SplitStep) -> QuorixResult<()>,
) -> QuorixResult<SplitRecoveryOutcome> {
    if !optional_real_dir(index_dir, "index directory")? {
        return Ok(SplitRecoveryOutcome::NothingToDo);
    }
    let mut has_marker = false;
    let mut has_marker_tmp = false;
    let mut has_shard0_old = false;
    let mut has_numeric_tmp = false;
    for entry in fs::read_dir(index_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == SPLIT_COMPLETE_MARKER {
            let ft = entry.file_type()?;
            if !ft.is_file() {
                let _ = optional_regular_file(&entry.path(), SPLIT_COMPLETE_MARKER)?;
            }
            has_marker = true;
        } else if name_str == SPLIT_COMPLETE_TEMP {
            let ft = entry.file_type()?;
            if !ft.is_file() {
                let _ = optional_regular_file(&entry.path(), SPLIT_COMPLETE_TEMP)?;
            }
            has_marker_tmp = true;
        } else if name_str == "0.old" {
            let ft = entry.file_type()?;
            if !ft.is_dir() {
                let _ = optional_real_dir(&entry.path(), "old shard 0 directory")?;
            }
            has_shard0_old = true;
        } else if is_numeric_tmp_dir_name(name_str) {
            let ft = entry.file_type()?;
            if !ft.is_dir() {
                let _ = optional_real_dir(&entry.path(), "temporary split directory")?;
            }
            has_numeric_tmp = true;
        }
    }
    if has_marker {
        let marker = index_dir.join(SPLIT_COMPLETE_MARKER);
        let count = parse_marker(&marker)?;
        finish_committed_split(index_dir, count, on_step)?;
        return Ok(SplitRecoveryOutcome::Finished {
            number_of_shards: count,
        });
    }
    if !has_marker_tmp && !has_shard0_old && !has_numeric_tmp {
        return Ok(SplitRecoveryOutcome::NothingToDo);
    }
    undo_uncommitted_split(index_dir, on_step)
}

fn finish_committed_split(
    index_dir: &Path,
    number_of_shards: u32,
    on_step: &mut impl FnMut(SplitStep) -> QuorixResult<()>,
) -> QuorixResult<()> {
    // Move shards 1..N into place first so `<uuid>/0` stays untouched until the end.
    for n in 1..number_of_shards {
        let tmp = shard_tmp_dir(index_dir, n);
        let target = index_dir.join(n.to_string());
        if optional_real_dir(&tmp, "temporary shard directory")? {
            if optional_real_dir(&target, "target shard directory")? {
                return Err(corruption(format!(
                    "both [{}] and [{}] exist during split completion",
                    tmp.display(),
                    target.display()
                )));
            }
            fs::rename(&tmp, &target)?;
            on_step(SplitStep::RenameTargetShard(n))?;
            sync_dir(index_dir)?;
            on_step(SplitStep::SyncParentAfterTargetShard(n))?;
        }
    }

    // Swap shard 0 via `<uuid>/0.old` so old shard 0 survives until `<uuid>/0.tmp` takes its place.
    let shard0 = index_dir.join("0");
    let shard0_tmp = shard_tmp_dir(index_dir, 0);
    let shard0_old = shard0_old_dir(index_dir);
    if optional_real_dir(&shard0_tmp, "temporary shard 0 directory")? {
        if optional_real_dir(&shard0, "shard 0 directory")? {
            if optional_real_dir(&shard0_old, "old shard 0 directory")? {
                fs::remove_dir_all(&shard0_old)?;
            }
            fs::rename(&shard0, &shard0_old)?;
            on_step(SplitStep::MoveOldShard0Aside)?;
            sync_dir(index_dir)?;
            on_step(SplitStep::SyncParentAfterMoveOld0)?;
        }
        fs::rename(&shard0_tmp, &shard0)?;
        on_step(SplitStep::RenameShard0IntoPlace)?;
        sync_dir(index_dir)?;
        on_step(SplitStep::SyncParentAfterShard0)?;
    }

    // Fail closed before deleting `0.old` or the marker if any target shard is missing.
    for n in 0..number_of_shards {
        let dir = index_dir.join(n.to_string());
        if !optional_real_dir(&dir, "target shard directory")? {
            return Err(corruption(format!(
                "missing shard directory [{}] while finishing committed split",
                dir.display()
            )));
        }
    }

    if optional_real_dir(&shard0_old, "old shard 0 directory")? {
        fs::remove_dir_all(&shard0_old)?;
        on_step(SplitStep::RemoveOldShard0)?;
        sync_dir(index_dir)?;
        on_step(SplitStep::SyncParentAfterRemoveOld0)?;
    }

    let marker_tmp = index_dir.join(SPLIT_COMPLETE_TEMP);
    if optional_regular_file(&marker_tmp, SPLIT_COMPLETE_TEMP)? {
        remove_file_if_exists(&marker_tmp)?;
    }
    remove_file_if_exists(&index_dir.join(SPLIT_COMPLETE_MARKER))?;
    on_step(SplitStep::RemoveMarker)?;
    sync_dir(index_dir)?;
    on_step(SplitStep::SyncParentAfterRemoveMarker)?;
    Ok(())
}

fn undo_uncommitted_split(
    index_dir: &Path,
    on_step: &mut impl FnMut(SplitStep) -> QuorixResult<()>,
) -> QuorixResult<SplitRecoveryOutcome> {
    let mut changed = false;
    let shard0 = index_dir.join("0");
    let shard0_old = shard0_old_dir(index_dir);
    let has_old = optional_real_dir(&shard0_old, "old shard 0 directory")?;
    let has_shard0 = optional_real_dir(&shard0, "shard 0 directory")?;
    if has_old && !has_shard0 {
        fs::rename(&shard0_old, &shard0)?;
        sync_dir(index_dir)?;
        on_step(SplitStep::UndoRestoreShard0)?;
        changed = true;
    }

    let marker_tmp = index_dir.join(SPLIT_COMPLETE_TEMP);
    if optional_regular_file(&marker_tmp, SPLIT_COMPLETE_TEMP)? {
        remove_file_if_exists(&marker_tmp)?;
        on_step(SplitStep::UndoRemoveTemp)?;
        changed = true;
    }

    for entry in fs::read_dir(index_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let is_split_tmp = name.to_str().is_some_and(is_numeric_tmp_dir_name);
        if is_split_tmp {
            let ft = entry.file_type()?;
            if !ft.is_dir() {
                return Err(corruption(format!(
                    "temporary split entry [{}] must be a real directory",
                    entry.path().display()
                )));
            }
            fs::remove_dir_all(entry.path())?;
            on_step(SplitStep::UndoRemoveTemp)?;
            changed = true;
        }
    }

    if has_old && has_shard0 {
        fs::remove_dir_all(&shard0_old)?;
        on_step(SplitStep::UndoRemoveTemp)?;
        changed = true;
    }

    if changed {
        sync_dir(index_dir)?;
        on_step(SplitStep::UndoSyncParent)?;
        Ok(SplitRecoveryOutcome::Undone)
    } else {
        Ok(SplitRecoveryOutcome::NothingToDo)
    }
}

struct SegmentCopyStats {
    hard_linked: u64,
    copied: u64,
    written_del: u64,
}

#[allow(clippy::too_many_arguments)]
fn split_one_segment(
    source_dir: &Path,
    parent: &Path,
    seg_ref: &SegmentFileRef,
    opts: &SplitOptions,
    force_copy_links: bool,
    per_shard_segments: &mut [Vec<SegmentFileRef>],
    shard_live_docs: &mut [u64],
    on_step: &mut impl FnMut(SplitStep) -> QuorixResult<()>,
) -> QuorixResult<SegmentCopyStats> {
    let ulid = seg_ref
        .ulid()
        .map_err(|err| corruption(format!("invalid segment ULID in source commit: {err}")))?;
    let qseg_path = source_dir.join(&seg_ref.qseg_filename);
    if !optional_regular_file(&qseg_path, "source segment")? {
        return Err(corruption(format!(
            "referenced segment file [{}] missing for segment [{ulid}]",
            seg_ref.qseg_filename
        )));
    }
    let qseg = QsegReader::open_path_mmap(&qseg_path)
        .map_err(|err| corruption(format!("failed to open [{}]: {err}", qseg_path.display())))?;
    let doc_count = qseg.doc_count();
    if seg_ref.doc_count != 0 && seg_ref.doc_count != doc_count {
        return Err(corruption(format!(
            "segment [{}] doc_count mismatch: commit={}, qseg={doc_count}",
            seg_ref.qseg_filename, seg_ref.doc_count
        )));
    }
    if let Some(qvec_name) = &seg_ref.qvec_filename
        && !optional_regular_file(&source_dir.join(qvec_name), "source vector file")?
    {
        return Err(corruption(format!(
            "referenced vector file [{qvec_name}] missing for segment [{ulid}]"
        )));
    }

    let source_live = load_source_live_docs(source_dir, seg_ref, ulid, doc_count)?;
    let n_shards = opts.number_of_shards as usize;
    let mut shard_live: Vec<LiveDocs> = (0..n_shards).map(|_| source_live.clone()).collect();

    if doc_count > 0 {
        let bj_reader = if qseg.section_entry(SectionKind::BlockJoinMeta).is_some() {
            let bj_bytes = qseg
                .verify_section(SectionKind::BlockJoinMeta)
                .map_err(|err| corruption(format!("corrupt BlockJoinMeta in [{ulid}]: {err}")))?;
            Some(
                BlockJoinReader::open(bj_bytes).map_err(|err| {
                    corruption(format!("invalid BlockJoinMeta in [{ulid}]: {err}"))
                })?,
            )
        } else {
            None
        };
        let level0 = bj_reader.as_ref().and_then(|bj| bj.parent_bitset(0));
        if bj_reader.is_some() && level0.is_none() {
            return Err(corruption(format!(
                "segment [{ulid}] has BlockJoinMeta without level-0 parent bitset"
            )));
        }

        let id_bytes = qseg
            .verify_section(SectionKind::IdPrimaryIndex)
            .map_err(|err| {
                corruption(format!(
                    "segment [{ulid}] missing or corrupt IdPrimaryIndex: {err}"
                ))
            })?;
        let id_reader = IdPrimaryIndexReader::open(id_bytes)
            .map_err(|err| corruption(format!("invalid IdPrimaryIndex in [{ulid}]: {err}")))?;

        let dv_bytes = read_doc_values_bytes(&qseg, ulid)?;
        let dv_reader = open_doc_values_reader(dv_bytes.as_deref(), qseg.doc_count(), ulid)?;
        let routing_col = open_routing_column(&qseg, dv_reader.as_ref(), ulid)?;
        let mut ords = Vec::new();
        let mut term_buf = Vec::new();
        let mut assigned = FixedBitset::new_empty(doc_count);

        for item in id_reader.iter() {
            let (id, entry) = item.map_err(|err| {
                corruption(format!("corrupt IdPrimaryIndex entry in [{ulid}]: {err}"))
            })?;
            let parent_doc = entry.doc_id;
            if parent_doc >= doc_count {
                return Err(corruption(format!(
                    "IdPrimaryIndex doc_id {parent_doc} >= doc_count {doc_count} in [{ulid}]"
                )));
            }
            let block_range = match &level0 {
                Some(pb) => pb.block_range(parent_doc).ok_or_else(|| {
                    corruption(format!(
                        "doc_id {parent_doc} in [{ulid}] is not a level-0 root parent"
                    ))
                })?,
                None => parent_doc..=parent_doc,
            };
            let mut any_live = false;
            for d in block_range.clone() {
                assigned.set(d);
                if source_live.is_live(d) {
                    any_live = true;
                }
            }
            if !any_live {
                continue;
            }
            let routing =
                read_routing_value(routing_col.as_ref(), parent_doc, &mut ords, &mut term_buf)?;
            let owner = opts.math.doc_shard(id, routing);
            if owner >= opts.number_of_shards {
                return Err(illegal(format!(
                    "computed shard {owner} >= number_of_shards {} for doc [{id}]",
                    opts.number_of_shards
                )));
            }
            for (shard_idx, live) in shard_live.iter_mut().enumerate() {
                if shard_idx as u32 != owner {
                    for d in block_range.clone() {
                        let _ = live
                            .delete(d)
                            .map_err(|err| corruption(format!("delete bit failed: {err}")))?;
                    }
                }
            }
        }

        // Refuse to drop or duplicate any live doc that is not owned by a routed root block.
        for d in 0..doc_count {
            if source_live.is_live(d) && !assigned.contains(d) {
                return Err(corruption(format!(
                    "live doc {d} in segment [{ulid}] has no owning IdPrimaryIndex entry"
                )));
            }
        }
    }

    let file_hash = seg_ref
        .file_xxh3_128()
        .map_err(|err| corruption(format!("invalid qseg hash in [{ulid}]: {err}")))?;

    let mut stats = SegmentCopyStats {
        hard_linked: 0,
        copied: 0,
        written_del: 0,
    };

    for (shard_idx, live_n) in shard_live.iter_mut().enumerate() {
        let live_count = live_n.live_doc_count();
        if live_count == 0 {
            continue;
        }
        let n = shard_idx as u32;
        let tmp_dir = shard_tmp_dir(parent, n);

        // Link (or copy) immutable .qseg and optional .qvec files; never mutate them in place.
        if link_or_copy_file(
            &source_dir.join(&seg_ref.qseg_filename),
            &tmp_dir.join(&seg_ref.qseg_filename),
            force_copy_links,
        )? {
            stats.hard_linked += 1;
        } else {
            stats.copied += 1;
        }
        on_step(SplitStep::LinkOrCopyArtifact(n))?;

        let mut shard_ref = SegmentFileRef::new(
            ulid,
            seg_ref.qseg_filename.clone(),
            doc_count,
            live_count,
            seg_ref.qseg_size_bytes,
        );
        if let Some(hash) = file_hash {
            shard_ref = shard_ref.with_qseg_file_xxh3_128(hash);
        }
        if let Some(qvec_name) = &seg_ref.qvec_filename {
            if link_or_copy_file(
                &source_dir.join(qvec_name),
                &tmp_dir.join(qvec_name),
                force_copy_links,
            )? {
                stats.hard_linked += 1;
            } else {
                stats.copied += 1;
            }
            on_step(SplitStep::LinkOrCopyArtifact(n))?;
            shard_ref = shard_ref.with_qvec_filename(qvec_name.clone());
        }

        if live_n.deleted_count() == 0 {
            // No tombstones needed for this shard in this segment.
        } else if live_n.deleted_count() == source_live.deleted_count()
            && let Some(src_del) = &seg_ref.del_filename
        {
            if link_or_copy_file(
                &source_dir.join(src_del),
                &tmp_dir.join(src_del),
                force_copy_links,
            )? {
                stats.hard_linked += 1;
            } else {
                stats.copied += 1;
            }
            on_step(SplitStep::LinkOrCopyArtifact(n))?;
            shard_ref = shard_ref.with_del_filename(src_del.clone(), seg_ref.del_gen);
        } else {
            let new_del_gen = source_live
                .del_gen()
                .checked_add(1)
                .ok_or_else(|| corruption(format!("del_gen overflow for segment [{ulid}]")))?;
            live_n.set_del_gen(new_del_gen);
            let (bytes, _hdr) = live_n
                .encode_bytes()
                .map_err(|err| corruption(format!("failed to encode .del for [{ulid}]: {err}")))?;
            if bytes.len() > MAX_DEL_FILE_BYTES {
                return Err(corruption(format!(
                    ".del file for [{ulid}] exceeds MAX_DEL_FILE_BYTES ({} bytes)",
                    bytes.len()
                )));
            }
            let del_name = del_filename(ulid, new_del_gen);
            let del_path = tmp_dir.join(&del_name);
            let del_tmp = sibling(&del_path, ".tmp");
            write_bytes(&del_tmp, &bytes)?;
            on_step(SplitStep::WriteDelTemp(n))?;
            sync_file(&del_tmp)?;
            on_step(SplitStep::SyncDelTemp(n))?;
            fs::rename(&del_tmp, &del_path)?;
            on_step(SplitStep::RenameDel(n))?;
            stats.written_del += 1;
            shard_ref = shard_ref.with_del_filename(del_name, new_del_gen);
        }

        per_shard_segments[shard_idx].push(shard_ref);
        shard_live_docs[shard_idx] += u64::from(live_count);
    }

    Ok(stats)
}

fn validate_options(source_dir: &Path, opts: &SplitOptions) -> QuorixResult<()> {
    if !opts.source_closed {
        return Err(illegal(
            "source shard writer must be closed before splitting files",
        ));
    }
    if opts.number_of_shards < 2 {
        return Err(illegal(format!(
            "number_of_shards must be >= 2 to split, got {}",
            opts.number_of_shards
        )));
    }
    if !optional_real_dir(source_dir, "source directory")? {
        return Err(illegal(format!(
            "source directory [{}] does not exist",
            source_dir.display()
        )));
    }
    if source_dir.file_name().and_then(|n| n.to_str()) != Some("0") {
        return Err(illegal(format!(
            "source directory [{}] must be shard [0]",
            source_dir.display()
        )));
    }
    let m = opts.math;
    if m.routing_num_shards == 0
        || m.routing_factor == 0
        || !m.routing_num_shards.is_multiple_of(m.routing_factor)
        || m.routing_num_shards / m.routing_factor != opts.number_of_shards
    {
        return Err(illegal(format!(
            "routing math ({}/{}) does not match number_of_shards {}",
            m.routing_num_shards, m.routing_factor, opts.number_of_shards
        )));
    }
    if m.partition_size == 0 || m.partition_size > opts.number_of_shards {
        return Err(illegal(format!(
            "routing_partition_size ({}) must be in 1..={}",
            m.partition_size, opts.number_of_shards
        )));
    }
    Ok(())
}

fn check_parent_layout_ready(parent: &Path, number_of_shards: u32) -> QuorixResult<()> {
    if !optional_real_dir(parent, "parent index directory")? {
        return Err(illegal(format!(
            "parent index directory [{}] does not exist",
            parent.display()
        )));
    }
    if path_present(&parent.join(SPLIT_COMPLETE_MARKER))?.is_some()
        || path_present(&shard0_old_dir(parent))?.is_some()
    {
        return Err(illegal(
            "an unfinished split exists; run finish_or_undo_split first",
        ));
    }
    for n in 1..number_of_shards {
        let dir = parent.join(n.to_string());
        if path_present(&dir)?.is_some() {
            return Err(illegal(format!(
                "target shard directory [{}] already exists",
                dir.display()
            )));
        }
    }
    // Remove leftover uncommitted staging directories from a prior aborted run.
    let _ = undo_uncommitted_split(parent, &mut |_| Ok(()))?;
    Ok(())
}

fn load_latest_commit(
    source_dir: &Path,
    expected_uuid: Option<IndexUuid>,
) -> QuorixResult<Option<CommitMeta>> {
    let mut newest = None;
    for entry in fs::read_dir(source_dir)? {
        newest = newest.max(
            entry?
                .file_name()
                .to_str()
                .and_then(parse_commit_meta_filename),
        );
    }
    if let Some(gen_no) = newest {
        let path = source_dir.join(commit_meta_filename(gen_no));
        if !optional_regular_file(&path, "source commit metadata")? {
            return Err(corruption(format!(
                "source commit metadata [{}] is missing",
                path.display()
            )));
        }
        let bytes = fs::read(&path)?;
        let meta = decode_commit_meta(&bytes).map_err(|err| {
            corruption(format!(
                "invalid source commit metadata gen {gen_no}: {err}"
            ))
        })?;
        if meta.commit_gen != gen_no {
            return Err(corruption(format!(
                "source commit gen mismatch: filename={gen_no}, meta={}",
                meta.commit_gen
            )));
        }
        if let Some(uuid) = expected_uuid
            && meta.shard_uuid != *uuid.as_bytes()
        {
            return Err(corruption(
                "source commit shard_uuid does not match expected index UUID".to_owned(),
            ));
        }
        return Ok(Some(meta));
    }
    Ok(None)
}

fn verify_source_wal_flushed(source_dir: &Path, commit: &CommitMeta) -> QuorixResult<()> {
    let wal_dir = source_dir.join("wal");
    if !optional_real_dir(&wal_dir, "source WAL directory")? {
        return Ok(());
    }
    let mut active: BTreeMap<u64, PathBuf> = BTreeMap::new();
    for entry in fs::read_dir(&wal_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_symlink() {
            return Err(corruption(format!(
                "source WAL entry [{}] must not be a symbolic link",
                entry.path().display()
            )));
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_wal_alloc_temp_filename(&name) {
            return Err(illegal(format!(
                "source WAL contains temporary allocation file [{name}]"
            )));
        }
        if let Some(wal_gen) = parse_wal_segment_filename(&name)
            && wal_gen >= commit.min_wal_gen
        {
            active.insert(wal_gen, entry.path());
        }
    }
    if active.is_empty() {
        return Ok(());
    }
    let mut reader = WalReplayReader::with_options(
        commit.shard_uuid,
        quorix_storage::replay_options_for_commit(commit.min_wal_gen),
    );
    for (wal_gen, path) in active {
        let mut file = File::open(&path)?;
        reader.replay_segment_reader(wal_gen, &mut file)?;
    }
    let replay = reader.finish();
    if !replay.is_clean_or_recycled_eof() {
        let detail = replay
            .truncation
            .as_ref()
            .map(|t| format!(" (gen {} offset {}: {})", t.wal_gen, t.offset, t.reason))
            .unwrap_or_default();
        return Err(corruption(format!(
            "source WAL is truncated or has an incomplete continuation chain{detail}"
        )));
    }
    for rec in replay.records() {
        if rec.op_type != WalOpType::Mapping && rec.seq_no.as_i64() > commit.max_seq_no.as_i64() {
            return Err(illegal(format!(
                "source WAL holds unflushed record seq_no {} above commit max_seq_no {}",
                rec.seq_no.as_i64(),
                commit.max_seq_no.as_i64()
            )));
        }
    }
    Ok(())
}

fn load_source_live_docs(
    source_dir: &Path,
    seg_ref: &SegmentFileRef,
    ulid: SegmentUlid,
    doc_count: u32,
) -> QuorixResult<LiveDocs> {
    let Some(del_name) = seg_ref.del_filename.as_deref() else {
        return LiveDocs::new_all_live(ulid, doc_count)
            .map_err(|err| corruption(format!("invalid doc_count for [{ulid}]: {err}")));
    };
    let path = source_dir.join(del_name);
    if !optional_regular_file(&path, "source live-docs file")? {
        return Err(corruption(format!(
            "live-docs file [{del_name}] is missing for segment [{ulid}]"
        )));
    }
    let len = fs::symlink_metadata(&path)?.len();
    if len > MAX_DEL_FILE_BYTES as u64 {
        return Err(corruption(format!(
            "live-docs file [{del_name}] exceeds MAX_DEL_FILE_BYTES ({len} bytes)"
        )));
    }
    let bytes = fs::read(&path)?;
    let name_gen = match parse_del_filename(del_name) {
        Some((name_ulid, gen_no)) if name_ulid == ulid => Some(gen_no),
        Some(_) => {
            return Err(corruption(format!(
                "live-docs file [{del_name}] does not belong to segment [{ulid}]"
            )));
        }
        None => None,
    };
    let (live, _hdr) = LiveDocs::decode_bytes(&bytes)
        .map_err(|err| corruption(format!("invalid live-docs file [{del_name}]: {err}")))?;
    if live.segment_ulid() != ulid
        || live.doc_count() != doc_count
        || name_gen.is_some_and(|g| g != live.del_gen())
    {
        return Err(corruption(format!(
            "live-docs file [{del_name}] metadata mismatch for segment [{ulid}]"
        )));
    }
    Ok(live)
}

fn read_doc_values_bytes(
    qseg: &QsegReader,
    ulid: SegmentUlid,
) -> QuorixResult<Option<Cow<'_, [u8]>>> {
    let Some(raw) = qseg.section_bytes(SectionKind::DocValues) else {
        return Ok(None);
    };
    decode_doc_values_bytes(raw)
        .map(Some)
        .map_err(|err| corruption(format!("invalid DocValues section in [{ulid}]: {err}")))
}

fn open_doc_values_reader<'a>(
    bytes: Option<&'a [u8]>,
    doc_count: u32,
    ulid: SegmentUlid,
) -> QuorixResult<Option<DocValuesSectionReader<'a>>> {
    let Some(bytes) = bytes else {
        return Ok(None);
    };
    let dv = DocValuesSectionReader::open(bytes)
        .map_err(|err| corruption(format!("invalid DocValues section in [{ulid}]: {err}")))?;
    if dv.doc_count() != doc_count {
        return Err(corruption(format!(
            "invalid DocValues section in [{ulid}]: doc_count mismatch ({} != {doc_count})",
            dv.doc_count()
        )));
    }
    Ok(Some(dv))
}

fn open_routing_column<'a>(
    qseg: &'a QsegReader,
    dv_reader: Option<&DocValuesSectionReader<'a>>,
    ulid: SegmentUlid,
) -> QuorixResult<Option<SortedKeywordColumnReader<'a>>> {
    let Some(dv) = dv_reader else {
        return Ok(None);
    };
    let Some(infos) = qseg
        .read_field_infos()
        .map_err(|err| corruption(format!("invalid FieldInfos in [{ulid}]: {err}")))?
    else {
        return Ok(None);
    };
    let Some(entry) = infos.field_by_name(ROUTING_COLUMN) else {
        return Ok(None);
    };
    match dv.sorted_keyword_column(FieldId::new(entry.field_id)) {
        Ok(col) => Ok(Some(col)),
        Err(DocValuesError::FieldNotFound { .. }) => Ok(None),
        Err(err) => Err(corruption(format!(
            "invalid routing column in [{ulid}]: {err}"
        ))),
    }
}

fn read_routing_value<'a>(
    routing_col: Option<&SortedKeywordColumnReader<'_>>,
    doc_id: u32,
    ords: &mut Vec<u32>,
    term_buf: &'a mut Vec<u8>,
) -> QuorixResult<Option<&'a str>> {
    let Some(col) = routing_col else {
        return Ok(None);
    };
    col.doc_ordinals(doc_id, ords).map_err(|err| {
        corruption(format!(
            "failed to read routing ordinal for doc {doc_id}: {err}"
        ))
    })?;
    let Some(&ord) = ords.first() else {
        return Ok(None);
    };
    col.dict().decode_ord_into(ord, term_buf).map_err(|err| {
        corruption(format!(
            "failed to decode routing value for doc {doc_id}: {err}"
        ))
    })?;
    let s = std::str::from_utf8(term_buf).map_err(|err| {
        corruption(format!(
            "routing value for doc {doc_id} is not UTF-8: {err}"
        ))
    })?;
    Ok(Some(s))
}

/// Hard-links `src` to `dst`, or writes an fsynced copy via a temporary file if linking fails.
/// Returns `true` when a hard link was created and `false` when copied.
fn link_or_copy_file(src: &Path, dst: &Path, force_copy: bool) -> QuorixResult<bool> {
    if !force_copy && fs::hard_link(src, dst).is_ok() {
        return Ok(true);
    }
    let tmp = sibling(dst, ".tmp");
    let res = (|| -> io::Result<()> {
        fs::copy(src, &tmp)?;
        sync_file(&tmp)?;
        fs::rename(&tmp, dst)
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(false)
}

fn parse_marker(marker: &Path) -> QuorixResult<u32> {
    parse_shard_count_file(marker, SPLIT_COMPLETE_MARKER)
}

fn parse_shard_count_file(path: &Path, label: &str) -> QuorixResult<u32> {
    let raw = fs::read_to_string(path)?;
    let count = raw
        .trim()
        .parse::<u32>()
        .map_err(|_| corruption(format!("invalid {label} contents: {:?}", raw.trim())))?;
    if count < 2 {
        return Err(corruption(format!(
            "{label} shard count must be >= 2, got {count}"
        )));
    }
    Ok(count)
}

/// Atomically writes [`SPLIT_UNIT_MARKER`] inside `shard_dir` for a split shard unit.
pub fn write_split_unit_marker(shard_dir: &Path, number_of_shards: u32) -> QuorixResult<()> {
    if number_of_shards < 2 {
        return Err(illegal(format!(
            "split unit marker requires number_of_shards >= 2, got {number_of_shards}"
        )));
    }
    if !optional_real_dir(shard_dir, "shard directory")? {
        return Err(illegal(format!(
            "shard directory [{}] does not exist",
            shard_dir.display()
        )));
    }
    let tmp = shard_dir.join(SPLIT_UNIT_MARKER_TEMP);
    let marker = shard_dir.join(SPLIT_UNIT_MARKER);
    let _ = optional_regular_file(&tmp, SPLIT_UNIT_MARKER_TEMP)?;
    let _ = optional_regular_file(&marker, SPLIT_UNIT_MARKER)?;
    let written = (|| -> io::Result<()> {
        write_bytes(&tmp, format!("{number_of_shards}\n").as_bytes())?;
        sync_file(&tmp)?;
        fs::rename(&tmp, &marker)?;
        sync_dir(shard_dir)
    })();
    if let Err(err) = written {
        let _ = remove_file_if_exists(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Inspects `<index_dir>` and reports its on-disk shard layout without opening any segment.
///
/// Refuses unfinished splits, symbolic links, and non-directory entries at numeric shard paths.
pub fn inspect_index_layout(index_dir: &Path) -> QuorixResult<DiskShardLayout> {
    if !optional_real_dir(index_dir, "index directory")? {
        return Ok(DiskShardLayout::Absent);
    }
    if path_present(&index_dir.join(SPLIT_COMPLETE_MARKER))?.is_some()
        || path_present(&shard0_old_dir(index_dir))?.is_some()
    {
        return Err(illegal(format!(
            "index directory [{}] has an unfinished split; run finish_or_undo_split first",
            index_dir.display()
        )));
    }
    let mut highest_shard: Option<u32> = None;
    let mut has_shard0 = false;
    for entry in fs::read_dir(index_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(text) = name.to_str() else {
            continue;
        };
        if is_numeric_tmp_dir_name(text) {
            return Err(illegal(format!(
                "index directory [{}] has temporary split directory [{text}]; run finish_or_undo_split first",
                index_dir.display()
            )));
        }
        if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
            let shard: u32 = text.parse().map_err(|_| {
                corruption(format!(
                    "shard directory name [{text}] in [{}] overflows u32",
                    index_dir.display()
                ))
            })?;
            let ft = entry.file_type()?;
            if ft.is_symlink() || !ft.is_dir() {
                return Err(corruption(format!(
                    "shard path [{}] must be a real directory",
                    entry.path().display()
                )));
            }
            if shard == 0 {
                has_shard0 = true;
            }
            highest_shard = Some(highest_shard.map_or(shard, |prev| prev.max(shard)));
        }
    }
    let Some(highest_shard) = highest_shard else {
        return Ok(DiskShardLayout::Absent);
    };
    let recorded_shards = if has_shard0 {
        let marker = index_dir.join("0").join(SPLIT_UNIT_MARKER);
        if optional_regular_file(&marker, SPLIT_UNIT_MARKER)? {
            Some(parse_shard_count_file(&marker, SPLIT_UNIT_MARKER)?)
        } else {
            None
        }
    } else {
        None
    };
    if highest_shard > 0 || recorded_shards.is_some() {
        Ok(DiskShardLayout::Split {
            recorded_shards,
            highest_shard,
        })
    } else {
        Ok(DiskShardLayout::Whole)
    }
}

/// Compares `layout` on disk against `meta` for node `me`.
#[must_use]
pub fn reconcile_disk_layout(
    layout: DiskShardLayout,
    meta: &quorix_common::IndexMetadata,
    me: &quorix_common::NodeId,
) -> LayoutAction {
    match layout {
        DiskShardLayout::Absent => LayoutAction::Absent,
        DiskShardLayout::Whole if !meta.is_split() => LayoutAction::Open,
        DiskShardLayout::Whole => {
            let all_converting = meta
                .unit_allocations()
                .all(|(_, alloc)| alloc.in_sync.contains(me) && alloc.converting.contains(me));
            if all_converting {
                LayoutAction::ConvertLocal
            } else if meta
                .unit_allocations()
                .all(|(_, alloc)| !alloc.in_sync.contains(me) && alloc.primary.as_ref() != Some(me))
            {
                // Deleting requires proof that this node holds no authoritative copy of any unit.
                LayoutAction::DiscardAndRecover
            } else {
                LayoutAction::RefuseMissingSplitMarker
            }
        }
        DiskShardLayout::Split { .. } if !meta.is_split() => LayoutAction::RefuseSplitOnWhole,
        DiskShardLayout::Split {
            recorded_shards,
            highest_shard,
        } => {
            let state_shards = meta.settings.number_of_shards;
            if let Some(disk_shards) = recorded_shards
                && disk_shards != state_shards
            {
                LayoutAction::RefuseCountMismatch {
                    disk_shards,
                    state_shards,
                }
            } else if highest_shard >= state_shards {
                LayoutAction::RefuseCountMismatch {
                    disk_shards: highest_shard.saturating_add(1),
                    state_shards,
                }
            } else {
                LayoutAction::Open
            }
        }
    }
}

/// Removes an obsolete whole `<index_dir>/0` directory after confirming no split marker or higher
/// shard directory exists.
pub fn discard_whole_dir(index_dir: &Path) -> QuorixResult<()> {
    match inspect_index_layout(index_dir)? {
        DiskShardLayout::Absent => Ok(()),
        DiskShardLayout::Split { .. } => Err(illegal(format!(
            "refusing to discard split index directory [{}] as a whole copy",
            index_dir.display()
        ))),
        DiskShardLayout::Whole => {
            let shard0 = index_dir.join("0");
            if optional_real_dir(&shard0, "whole shard 0 directory")? {
                fs::remove_dir_all(&shard0)?;
                sync_dir(index_dir)?;
            }
            Ok(())
        }
    }
}

fn is_numeric_tmp_dir_name(name: &str) -> bool {
    name.strip_suffix(".tmp")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn shard_tmp_dir(parent: &Path, shard: u32) -> PathBuf {
    parent.join(format!("{shard}.tmp"))
}

fn shard0_old_dir(parent: &Path) -> PathBuf {
    parent.join("0.old")
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.write_all(bytes)
}

fn sync_file(path: &Path) -> io::Result<()> {
    quorix_common::durability::sync_all(&File::open(path)?)
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    quorix_common::durability::sync_dir(dir)
}

fn remove_file_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn path_present(path: &Path) -> io::Result<Option<fs::FileType>> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(Some(meta.file_type())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

fn optional_real_dir(path: &Path, label: &str) -> QuorixResult<bool> {
    match path_present(path)? {
        None => Ok(false),
        Some(ft) if ft.is_dir() => Ok(true),
        Some(ft) if ft.is_symlink() => Err(corruption(format!(
            "{label} [{}] must not be a symbolic link",
            path.display()
        ))),
        Some(_) => Err(corruption(format!(
            "{label} [{}] must be a directory",
            path.display()
        ))),
    }
}

fn optional_regular_file(path: &Path, label: &str) -> QuorixResult<bool> {
    match path_present(path)? {
        None => Ok(false),
        Some(ft) if ft.is_file() => Ok(true),
        Some(ft) if ft.is_symlink() => Err(corruption(format!(
            "{label} [{}] must not be a symbolic link",
            path.display()
        ))),
        Some(_) => Err(corruption(format!(
            "{label} [{}] must be a regular file",
            path.display()
        ))),
    }
}

fn build_shard_commit(source_commit: &CommitMeta, segments: Vec<SegmentFileRef>) -> CommitMeta {
    let mut meta = CommitMeta::new(
        source_commit.commit_gen,
        source_commit.shard_uuid,
        source_commit.primary_term,
        source_commit.local_checkpoint,
        source_commit.max_seq_no,
        1,
        segments,
    );
    if let Some(global) = source_commit.global_checkpoint {
        meta = meta.with_global_checkpoint(global);
    }
    meta
}

fn corruption(reason: String) -> QuorixError {
    QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{PrimaryTerm, SeqNo};

    use super::*;

    #[test]
    fn shard_commit_preserves_local_checkpoint_and_max_seq_no_when_source_has_gaps() {
        let source = CommitMeta::new(
            4,
            [0x11; 16],
            PrimaryTerm::new(3),
            SeqNo::new(7).expect("local"),
            SeqNo::new(10).expect("max"),
            9,
            Vec::new(),
        )
        .with_global_checkpoint(SeqNo::new(6).expect("global"));
        let built = build_shard_commit(&source, Vec::new());
        built.validate().expect("valid commit");
        assert_eq!(built.commit_gen, 4);
        assert_eq!(built.primary_term, PrimaryTerm::new(3));
        assert_eq!(built.local_checkpoint.as_i64(), 7);
        assert_eq!(built.max_seq_no.as_i64(), 10);
        assert_eq!(built.global_checkpoint.map(SeqNo::as_i64), Some(6));
        assert_eq!(built.min_wal_gen, 1);
    }

    #[cfg(unix)]
    #[test]
    fn split_and_recovery_refuse_symlinks_and_unexpected_entry_types() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct TempDir(PathBuf);
        impl TempDir {
            fn new(tag: &str) -> Self {
                static SEQ: AtomicU64 = AtomicU64::new(0);
                let path = std::env::temp_dir().join(format!(
                    "quorix-split-symlink-{tag}-{}-{}",
                    std::process::id(),
                    SEQ.fetch_add(1, Ordering::Relaxed)
                ));
                let _ = fs::remove_dir_all(&path);
                fs::create_dir_all(&path).expect("create temp dir");
                Self(path)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        // Symlink SPLIT_COMPLETE is refused instead of reading outside the index directory.
        let tmp = TempDir::new("marker");
        let outside = tmp.0.join("outside");
        fs::write(&outside, "2\n").expect("write outside");
        let index_dir = tmp.0.join("idx");
        fs::create_dir_all(&index_dir).expect("index dir");
        symlink(&outside, index_dir.join(SPLIT_COMPLETE_MARKER)).expect("symlink marker");
        assert!(matches!(
            finish_or_undo_split(&index_dir),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Symlink temporary split entry is refused instead of left behind or followed.
        let tmp = TempDir::new("tmp-entry");
        let index_dir = tmp.0.join("idx");
        let target_dir = tmp.0.join("target");
        fs::create_dir_all(&index_dir).expect("index dir");
        fs::create_dir_all(&target_dir).expect("target dir");
        symlink(&target_dir, index_dir.join("0.tmp")).expect("symlink 0.tmp");
        assert!(matches!(
            finish_or_undo_split(&index_dir),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Dangling symlink and foreign file at target shard path block splitting.
        let tmp = TempDir::new("target-entry");
        let index_dir = tmp.0.join("idx");
        fs::create_dir_all(index_dir.join("0")).expect("shard 0");
        symlink(index_dir.join("missing"), index_dir.join("1")).expect("dangling symlink");
        assert!(check_parent_layout_ready(&index_dir, 2).is_err());

        let _ = fs::remove_file(index_dir.join("1"));
        fs::write(index_dir.join("1"), b"foreign").expect("foreign file");
        assert!(check_parent_layout_ready(&index_dir, 2).is_err());

        // Symlink source shard directory is refused.
        let tmp = TempDir::new("source");
        let real = tmp.0.join("real");
        let index_dir = tmp.0.join("idx");
        fs::create_dir_all(&real).expect("real");
        fs::create_dir_all(&index_dir).expect("index dir");
        symlink(&real, index_dir.join("0")).expect("symlink source");
        let opts = SplitOptions {
            number_of_shards: 2,
            math: ShardMath {
                routing_num_shards: 4,
                routing_factor: 2,
                partition_size: 1,
            },
            source_closed: true,
            expected_uuid: None,
        };
        assert!(matches!(
            split_shard_files(&index_dir.join("0"), opts),
            Err(QuorixError::StorageCorruption { .. })
        ));
    }

    #[test]
    fn reconcile_keeps_whole_copy_when_node_holds_only_non_zero_split_unit() {
        let uuid = IndexUuid::from_bytes([0x51; 16]);
        let a = quorix_common::NodeId::new("a").expect("id");
        let b = quorix_common::NodeId::new("b").expect("id");
        let meta = quorix_common::IndexMetadata {
            uuid,
            name: "s".to_owned(),
            settings: quorix_common::IndexSettings::new(2, 0),
            mapping: Default::default(),
            shards: std::sync::Arc::from([]),
            allocation: quorix_common::IndexAllocation {
                primary_term: 1,
                primary: Some(a.clone()),
                in_sync: vec![a.clone()],
                ..Default::default()
            },
            shard_allocations: vec![quorix_common::IndexAllocation {
                primary_term: 1,
                primary: Some(b.clone()),
                in_sync: vec![b.clone()],
                ..Default::default()
            }],
        };
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &meta, &b),
            LayoutAction::RefuseMissingSplitMarker
        );
        let c = quorix_common::NodeId::new("c").expect("id");
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &meta, &c),
            LayoutAction::DiscardAndRecover
        );
    }

    #[test]
    fn split_failure_before_marker_removes_tmp_directories() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "quorix-split-cleanup-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let idx_dir = root.join("idx");
        let src = idx_dir.join("0");
        fs::create_dir_all(src.join("wal")).expect("dirs");
        let commit = CommitMeta::new(
            1,
            [0x22; 16],
            PrimaryTerm::new(1),
            SeqNo::new(0).expect("seq"),
            SeqNo::new(0).expect("seq"),
            1,
            Vec::new(),
        );
        let encoded = encode_commit_meta(&commit).expect("encode");
        fs::write(src.join(commit_meta_filename(1)), encoded).expect("write commit");
        let opts = SplitOptions {
            number_of_shards: 2,
            math: ShardMath {
                routing_num_shards: 4,
                routing_factor: 2,
                partition_size: 1,
            },
            source_closed: true,
            expected_uuid: None,
        };
        let err = split_shard_files_with_hook(&src, opts, false, &mut |step| {
            if step == SplitStep::WriteMarkerTemp {
                Err(std::io::Error::other("simulated disk full").into())
            } else {
                Ok(())
            }
        })
        .expect_err("simulated failure");
        assert!(err.to_string().contains("simulated disk full"));
        assert!(src.is_dir());
        assert!(!idx_dir.join("0.tmp").exists());
        assert!(!idx_dir.join("1.tmp").exists());
        assert!(!idx_dir.join(SPLIT_COMPLETE_TEMP).exists());
        assert!(!idx_dir.join(SPLIT_COMPLETE_MARKER).exists());
        let _ = fs::remove_dir_all(&root);
    }
}
