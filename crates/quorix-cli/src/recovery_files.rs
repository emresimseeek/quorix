//! Files of a commit on disk for the recovery of an index copy: pinning a commit on the serving
//! node, and the new directory on the receiving node together with the swap that replaces the
//! live directory.

use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, QuorixResult, ShardKey};
use quorix_http::{Bytes, CommitPin, RecoveryFile, RecoveryStore};
use quorix_storage::{
    CommitMeta, SegmentPinSet, WAL_FRAME_HEADER_LEN, WalCodecError, WalFrameHeader,
    commit_meta_filename, decode_commit_meta, encode_commit_meta, is_segment_artifact_filename,
    parse_commit_meta_filename, parse_wal_segment_filename,
};
use xxhash_rust::xxh3::Xxh3;

/// Marks a new directory whose files and commit are complete and durable.
const SEALED_MARKER: &str = "RECOVERY_SEALED";

/// Files of the live copy that a recovery serves, pinned against cleanup. A name is pinned as
/// long as some [`DiskCommitPin`] holds it.
#[derive(Debug, Clone, Default)]
pub(crate) struct RecoveryPins(Arc<Mutex<PinState>>);

#[derive(Debug, Default)]
struct PinState {
    refs: HashMap<String, usize>,
    /// Hashes of files that were hashed before. A file name is never reused for other content.
    hashes: HashMap<(String, u64), u128>,
}

impl RecoveryPins {
    fn state(&self) -> std::sync::MutexGuard<'_, PinState> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn acquire(&self, names: &[String]) {
        let mut state = self.state();
        for name in names {
            *state.refs.entry(name.clone()).or_insert(0) += 1;
        }
    }

    fn release(&self, names: &[String]) {
        let mut state = self.state();
        for name in names {
            if let Some(count) = state.refs.get_mut(name) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    state.refs.remove(name);
                }
            }
        }
        let PinState { refs, hashes } = &mut *state;
        hashes.retain(|(name, _), _| refs.contains_key(name));
    }
}

impl SegmentPinSet for RecoveryPins {
    fn is_pinned(&self, filename: &str) -> bool {
        self.state().refs.contains_key(filename)
    }
}

/// Pins of files that wait for a commit, and of files that a recovery serves.
pub(crate) struct BothPins<'a>(
    pub(crate) &'a dyn SegmentPinSet,
    pub(crate) &'a dyn SegmentPinSet,
);

impl SegmentPinSet for BothPins<'_> {
    fn is_pinned(&self, filename: &str) -> bool {
        self.0.is_pinned(filename) || self.1.is_pinned(filename)
    }
}

fn corruption(reason: String) -> QuorixError {
    QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    }
}

fn sibling(live: &Path, suffix: &str) -> PathBuf {
    let mut name = live.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    live.with_file_name(name)
}

/// Marker file recording the lineage id of a shard copy created or recovered after a forced
/// primary allocation. Absent on older/initial copies (lineage `0`).
pub(crate) const HISTORY_ID_MARKER: &str = "HISTORY_ID";
const HISTORY_ID_MARKER_TEMP: &str = "HISTORY_ID.tmp";

/// Reads [`HISTORY_ID_MARKER`] inside `shard_dir`: `None` when `shard_dir` does not exist,
/// `Some(0)` when the marker is absent, or `Some(id)`. Fails closed on symlinks or corrupt text.
pub(crate) fn read_history_id(shard_dir: &Path) -> QuorixResult<Option<u64>> {
    match std::fs::symlink_metadata(shard_dir) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            return Err(corruption(format!(
                "shard directory [{}] is not a regular directory",
                shard_dir.display()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    }
    let marker = shard_dir.join(HISTORY_ID_MARKER);
    match std::fs::symlink_metadata(&marker) {
        Ok(meta) if meta.file_type().is_file() => {}
        Ok(_) => {
            return Err(corruption(format!(
                "history marker [{}] is not a regular file",
                marker.display()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Some(0)),
        Err(err) => return Err(err.into()),
    }
    let raw = std::fs::read_to_string(&marker)?;
    let parsed = raw.trim().parse::<u64>().map_err(|err| {
        corruption(format!(
            "history marker [{}] is corrupt: {err}",
            marker.display()
        ))
    })?;
    Ok(Some(parsed))
}

/// Returns `true` when `dir` contains any `commit_*.qmeta` file.
pub(crate) fn has_commit_file(dir: &Path) -> QuorixResult<bool> {
    match std::fs::read_dir(dir) {
        Ok(entries) => {
            for entry in entries {
                if entry?
                    .file_name()
                    .to_str()
                    .and_then(parse_commit_meta_filename)
                    .is_some()
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

/// Checks whether `shard_dir` holds openable state for `shard_uuid`:
/// - `Ok((false, None))` when `shard_dir` does not exist;
/// - `Ok((true, Some(history_id)))` when a valid `commit_*.qmeta` for `shard_uuid` exists, or
///   (with no commit present) a `wal_*.qwal` segment starts with a valid frame header;
/// - `Ok((false, Some(history_id)))` for a bare directory (or zero-filled WAL segments only);
/// - `Err(StorageCorruption)` when `shard_dir`, `HISTORY_ID`, any `commit_*.qmeta`, `wal/`, or a
///   non-zero WAL segment header is unreadable, mismatched, truncated, or a non-regular file.
pub(crate) fn probe_shard_openable(
    shard_dir: &Path,
    shard_uuid: [u8; 16],
) -> QuorixResult<(bool, Option<u64>)> {
    let Some(history_id) = read_history_id(shard_dir)? else {
        return Ok((false, None));
    };

    let mut commit_gens = Vec::new();
    for entry in std::fs::read_dir(shard_dir)? {
        let entry = entry?;
        if let Some(gen_no) = entry
            .file_name()
            .to_str()
            .and_then(parse_commit_meta_filename)
        {
            commit_gens.push(gen_no);
        }
    }
    commit_gens.sort_unstable_by(|a, b| b.cmp(a));
    if !commit_gens.is_empty() {
        for gen_no in commit_gens {
            let path = shard_dir.join(commit_meta_filename(gen_no));
            let meta_fs = std::fs::symlink_metadata(&path)?;
            if !meta_fs.file_type().is_file() {
                return Err(corruption(format!(
                    "commit metadata [{}] is not a regular file",
                    path.display()
                )));
            }
            let bytes = std::fs::read(&path)?;
            let meta = decode_commit_meta(&bytes).map_err(|err| {
                corruption(format!(
                    "commit metadata [{}] is unreadable: {err}",
                    path.display()
                ))
            })?;
            if meta.commit_gen != gen_no || meta.shard_uuid != shard_uuid {
                return Err(corruption(format!(
                    "commit metadata [{}] does not match shard generation or uuid",
                    path.display()
                )));
            }
        }
        return Ok((true, Some(history_id)));
    }

    let wal_dir = shard_dir.join("wal");
    match std::fs::symlink_metadata(&wal_dir) {
        Ok(meta) if meta.file_type().is_dir() => {}
        Ok(_) => {
            return Err(corruption(format!(
                "WAL directory [{}] is not a regular directory",
                wal_dir.display()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok((false, Some(history_id)));
        }
        Err(err) => return Err(err.into()),
    }

    let mut wal_files = Vec::new();
    for entry in std::fs::read_dir(&wal_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if let Some(wal_gen) = name.to_str().and_then(parse_wal_segment_filename) {
            wal_files.push((wal_gen, entry.path()));
        }
    }
    wal_files.sort_unstable_by_key(|(wal_gen, _)| *wal_gen);
    for (_, path) in wal_files {
        let meta_fs = std::fs::symlink_metadata(&path)?;
        if !meta_fs.file_type().is_file() {
            return Err(corruption(format!(
                "WAL segment [{}] is not a regular file",
                path.display()
            )));
        }
        let mut file = std::fs::File::open(&path)?;
        let mut header = [0u8; WAL_FRAME_HEADER_LEN];
        let mut read = 0usize;
        while read < header.len() {
            let n = file.read(&mut header[read..])?;
            if n == 0 {
                break;
            }
            read += n;
        }
        match WalFrameHeader::from_bytes(&header[..read]) {
            Ok(_) => return Ok((true, Some(history_id))),
            Err(WalCodecError::ZeroTail) => continue,
            Err(err) => {
                return Err(corruption(format!(
                    "WAL segment [{}] header is unreadable: {err}",
                    path.display()
                )));
            }
        }
    }
    Ok((false, Some(history_id)))
}

/// Atomically writes [`HISTORY_ID_MARKER`] inside `shard_dir` and syncs the file and directory.
pub(crate) fn write_history_id(shard_dir: &Path, history_id: u64) -> QuorixResult<()> {
    let tmp = shard_dir.join(HISTORY_ID_MARKER_TEMP);
    let marker = shard_dir.join(HISTORY_ID_MARKER);
    let data = format!("{history_id}\n");
    std::fs::write(&tmp, data.as_bytes())?;
    quorix_common::durability::sync_all(&std::fs::File::open(&tmp)?)?;
    std::fs::rename(&tmp, &marker)?;
    sync_dir(shard_dir)?;
    Ok(())
}

/// Removes the live, `.recovering`, and `.replaced` directories of a shard copy and syncs the
/// parent directory when present.
pub(crate) fn remove_shard_dirs(live: &Path) -> QuorixResult<()> {
    for path in [recovering_dir(live), replaced_dir(live), live.to_path_buf()] {
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                std::fs::remove_file(&path)?;
            }
            Ok(meta) if meta.file_type().is_dir() => {
                std::fs::remove_dir_all(&path)?;
            }
            Ok(_) => {
                std::fs::remove_file(&path)?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
    }
    if let Some(parent) = live.parent()
        && real_dir_exists(parent)?
    {
        sync_dir(parent)?;
    }
    Ok(())
}

/// New directory of a recovery, next to the live one.
pub(crate) fn recovering_dir(live: &Path) -> PathBuf {
    sibling(live, ".recovering")
}

fn replaced_dir(live: &Path) -> PathBuf {
    sibling(live, ".replaced")
}

fn sync_dir(dir: &Path) -> std::io::Result<()> {
    quorix_common::durability::sync_dir(dir)
}

fn hash_file(path: &Path) -> QuorixResult<(u64, u128)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Xxh3::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut len = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        len += n as u64;
    }
    Ok((len, hasher.digest128()))
}

/// The newest commit of `dir` that decodes and belongs to `shard_uuid`, with its bytes.
fn latest_commit(dir: &Path, shard_uuid: [u8; 16]) -> QuorixResult<Option<(Vec<u8>, CommitMeta)>> {
    let mut gens: Vec<u64> = Vec::new();
    match std::fs::read_dir(dir) {
        Ok(entries) => {
            for entry in entries {
                if let Some(gen_no) = entry?
                    .file_name()
                    .to_str()
                    .and_then(parse_commit_meta_filename)
                {
                    gens.push(gen_no);
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    }
    gens.sort_unstable_by(|a, b| b.cmp(a));
    for gen_no in gens {
        let Ok(bytes) = std::fs::read(dir.join(commit_meta_filename(gen_no))) else {
            continue;
        };
        if let Ok(meta) = decode_commit_meta(&bytes)
            && meta.commit_gen == gen_no
            && meta.shard_uuid == shard_uuid
        {
            return Ok(Some((bytes, meta)));
        }
    }
    Ok(None)
}

/// Primary term of the newest valid commit in `dir`, or `0` when there is none.
pub(crate) fn latest_commit_primary_term(dir: &Path, shard_uuid: [u8; 16]) -> u64 {
    latest_commit(dir, shard_uuid)
        .ok()
        .flatten()
        .map_or(0, |(_, meta)| meta.primary_term.as_u64())
}

/// A pinned commit of a live copy.
pub(crate) struct DiskCommitPin {
    dir: PathBuf,
    pins: RecoveryPins,
    names: Vec<String>,
    commit: Bytes,
    committed_seq_no: i64,
    files: Vec<RecoveryFile>,
}

impl Drop for DiskCommitPin {
    fn drop(&mut self) {
        self.pins.release(&self.names);
    }
}

impl CommitPin for DiskCommitPin {
    fn commit(&self) -> &Bytes {
        &self.commit
    }

    fn committed_seq_no(&self) -> i64 {
        self.committed_seq_no
    }

    fn files(&self) -> &[RecoveryFile] {
        &self.files
    }

    fn read(&self, name: &str, offset: u64, len: usize) -> QuorixResult<Bytes> {
        let Some(file) = self.files.iter().find(|f| f.name == name) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("file [{name}] is not part of the pinned commit"),
            });
        };
        if offset > file.len {
            return Err(QuorixError::IllegalArgument {
                reason: format!("offset {offset} is past the end of [{name}]"),
            });
        }
        let want = usize::try_from(file.len - offset).map_or(len, |rest| rest.min(len));
        let mut buf = vec![0u8; want];
        let file = std::fs::File::open(self.dir.join(name))?;
        let _ = quorix_storage::advise_fd_range(
            &file,
            quorix_storage::FileAdvice::Sequential,
            offset,
            want as u64,
        );
        file.read_exact_at(&mut buf, offset)?;
        Ok(Bytes::from(buf))
    }
}

/// Pins the files of the newest commit of `dir`. `None` when the directory has no commit.
pub(crate) fn pin_latest_commit(
    dir: &Path,
    shard_uuid: [u8; 16],
    pins: &RecoveryPins,
) -> QuorixResult<Option<DiskCommitPin>> {
    // A newer commit can remove the files of the one that was read before they are pinned;
    // then the newer commit is read.
    for _ in 0..8 {
        let Some((bytes, meta)) = latest_commit(dir, shard_uuid)? else {
            return Ok(None);
        };
        let names: Vec<String> = meta.referenced_filenames().into_iter().collect();
        pins.acquire(&names);
        let mut files = Vec::with_capacity(names.len());
        let mut complete = true;
        for name in &names {
            let Ok(len) = std::fs::metadata(dir.join(name)).map(|m| m.len()) else {
                complete = false;
                break;
            };
            let cached = pins.state().hashes.get(&(name.clone(), len)).copied();
            let xxh3 = match cached {
                Some(hash) => hash,
                None => {
                    let Ok((read_len, hash)) = hash_file(&dir.join(name)) else {
                        complete = false;
                        break;
                    };
                    if read_len != len {
                        complete = false;
                        break;
                    }
                    pins.state().hashes.insert((name.clone(), len), hash);
                    hash
                }
            };
            files.push(RecoveryFile {
                name: name.clone(),
                len,
                xxh3,
            });
        }
        if complete {
            return Ok(Some(DiskCommitPin {
                dir: dir.to_path_buf(),
                pins: pins.clone(),
                names,
                commit: Bytes::from(bytes),
                committed_seq_no: meta.max_seq_no.as_i64(),
                files,
            }));
        }
        pins.release(&names);
    }
    Err(QuorixError::Internal {
        reason: "the commit changed too often to pin its files".to_owned(),
        caused_by: None,
    })
}

/// The recoveries that run on this node. While one runs it owns the directories of its copy, so
/// nobody else completes a swap or removes the directory it fills.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunningRecoveries(Arc<Mutex<BTreeSet<ShardKey>>>);

impl RunningRecoveries {
    fn set(&self) -> std::sync::MutexGuard<'_, BTreeSet<ShardKey>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn contains(&self, key: &ShardKey) -> bool {
        self.set().contains(key)
    }

    /// Exclusively reserves `key` against concurrent recovery begin or disk removal until dropped.
    pub(crate) fn try_hold(&self, key: ShardKey) -> Option<RecoveryHold> {
        self.set().insert(key).then(|| RecoveryHold {
            running: self.clone(),
            key,
        })
    }
}

/// Guard keeping a shard reserved in [`RunningRecoveries`] while destructive disk work runs.
pub(crate) struct RecoveryHold {
    running: RunningRecoveries,
    key: ShardKey,
}

impl Drop for RecoveryHold {
    fn drop(&mut self) {
        self.running.set().remove(&self.key);
    }
}

/// The new directory of a recovery.
pub(crate) struct DiskRecoveryStore {
    running: RunningRecoveries,
    live: PathBuf,
    new: PathBuf,
    key: ShardKey,
    shard_uuid: [u8; 16],
    split_shard_count: Option<u32>,
    history_id: u64,
}

impl DiskRecoveryStore {
    pub(crate) fn begin(
        live: PathBuf,
        key: ShardKey,
        running: &RunningRecoveries,
        split_shard_count: Option<u32>,
        history_id: u64,
    ) -> QuorixResult<Self> {
        if !running.set().insert(key) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "recovery of shard [{}:{}] is already running on this node",
                    key.uuid, key.shard
                ),
            });
        }
        let new = recovering_dir(&live);
        let prepared = (|| -> QuorixResult<()> {
            match std::fs::symlink_metadata(&new) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(corruption(format!(
                        "recovery directory [{}] must not be a symbolic link",
                        new.display()
                    )));
                }
                Ok(meta) if !meta.file_type().is_dir() => {
                    return Err(corruption(format!(
                        "recovery path [{}] must be a directory",
                        new.display()
                    )));
                }
                Ok(_) => std::fs::remove_dir_all(&new)?,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            std::fs::create_dir_all(&new)?;
            Ok(())
        })();
        if let Err(err) = prepared {
            running.set().remove(&key);
            return Err(err);
        }
        Ok(Self {
            running: running.clone(),
            live,
            new,
            key,
            shard_uuid: *key.uuid.as_bytes(),
            split_shard_count,
            history_id,
        })
    }
}

/// Files of the newest commit of `live` whose content can still be read.
/// When `history_id > 0` and `live` belongs to a different lineage, returns no reusable files.
fn existing_files_of(
    live: &Path,
    shard_uuid: [u8; 16],
    history_id: u64,
) -> QuorixResult<Vec<RecoveryFile>> {
    if history_id > 0 && !matches!(read_history_id(live), Ok(Some(h)) if h == history_id) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some((_, meta)) = latest_commit(live, shard_uuid)? {
        for name in meta.referenced_filenames() {
            // A file that vanished (a merge of the old copy) is simply not reusable.
            if let Ok((len, xxh3)) = hash_file(&live.join(&name)) {
                out.push(RecoveryFile { name, len, xxh3 });
            }
        }
    }
    Ok(out)
}

fn check_file_name(name: &str) -> QuorixResult<()> {
    if !is_segment_artifact_filename(name)
        || name.contains(['/', '\\', '\0'])
        || name.starts_with('.')
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("[{name}] is not a file of a commit"),
        });
    }
    Ok(())
}

impl RecoveryStore for DiskRecoveryStore {
    fn existing_files(&self) -> QuorixResult<Vec<RecoveryFile>> {
        existing_files_of(&self.live, self.shard_uuid, self.history_id)
    }

    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> QuorixResult<()> {
        check_file_name(name)?;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.new.join(name))?;
        file.write_all_at(data, offset)?;
        Ok(())
    }

    fn seal(&mut self, commit: &[u8], files: &[RecoveryFile]) -> QuorixResult<()> {
        self.seal_commit(commit, files, false)
    }

    fn seal_restored(&mut self, commit: &[u8], files: &[RecoveryFile]) -> QuorixResult<()> {
        self.seal_commit(commit, files, true)
    }
}

impl DiskRecoveryStore {
    /// Checks the files against `files` and writes the commit; `rebind` takes a commit of
    /// another index (a restored snapshot) and binds it to this copy.
    fn seal_commit(
        &mut self,
        commit: &[u8],
        files: &[RecoveryFile],
        rebind: bool,
    ) -> QuorixResult<()> {
        let meta = decode_commit_meta(commit)
            .map_err(|err| corruption(format!("the commit of the recovery is invalid: {err}")))?;
        if meta.shard_uuid != self.shard_uuid && !rebind {
            return Err(corruption(
                "the commit of the recovery belongs to another index".to_owned(),
            ));
        }
        let referenced = meta.referenced_filenames();
        let listed: BTreeSet<&str> = files.iter().map(|f| f.name.as_str()).collect();
        if listed.len() != files.len()
            || referenced
                .iter()
                .any(|name| !listed.contains(name.as_str()))
            || files.iter().any(|f| !referenced.contains(&f.name))
        {
            return Err(corruption(
                "the files of the recovery do not match its commit".to_owned(),
            ));
        }
        let existing: HashMap<String, RecoveryFile> =
            existing_files_of(&self.live, self.shard_uuid, self.history_id)?
                .into_iter()
                .map(|f| (f.name.clone(), f))
                .collect();
        for file in files {
            check_file_name(&file.name)?;
            let target = self.new.join(&file.name);
            if target.exists() {
                let (len, xxh3) = hash_file(&target)?;
                if len != file.len || xxh3 != file.xxh3 {
                    return Err(corruption(format!(
                        "received file [{}] differs from the source (length {len} of {}, hash {})",
                        file.name,
                        file.len,
                        if xxh3 == file.xxh3 {
                            "equal"
                        } else {
                            "different"
                        }
                    )));
                }
                quorix_common::durability::sync_all(&std::fs::File::open(&target)?)?;
            } else {
                match existing.get(&file.name) {
                    Some(old) if old == file => {}
                    _ => {
                        return Err(corruption(format!(
                            "file [{}] was neither received nor reusable",
                            file.name
                        )));
                    }
                }
                let source = self.live.join(&file.name);
                if std::fs::hard_link(&source, &target).is_err() {
                    std::fs::copy(&source, &target)?;
                    quorix_common::durability::sync_all(&std::fs::File::open(&target)?)?;
                }
            }
        }
        // Stray files of an earlier attempt do not belong to the new copy.
        for entry in std::fs::read_dir(&self.new)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_str().is_none_or(|n| !referenced.contains(n)) {
                if entry.file_type()?.is_dir() {
                    std::fs::remove_dir_all(entry.path())?;
                } else {
                    std::fs::remove_file(entry.path())?;
                }
            }
        }
        // The log of the new copy starts empty, so keep only the checkpoint proven by the
        // committed files (contiguous commits with no holes) instead of forcing restarts to drop
        // an equal copy with `OpsNotRetained`.
        let mut meta = meta;
        meta.shard_uuid = self.shard_uuid;
        meta.min_wal_gen = 1;
        meta.global_checkpoint =
            if meta.local_checkpoint.is_assigned() && meta.local_checkpoint == meta.max_seq_no {
                Some(meta.local_checkpoint)
            } else {
                meta.global_checkpoint
                    .filter(|g| g.is_assigned() && *g <= meta.local_checkpoint)
            };
        let encoded = encode_commit_meta(&meta)?;
        let commit_path = self.new.join(commit_meta_filename(meta.commit_gen));
        let tmp_path = sibling(&commit_path, ".tmp");
        std::fs::write(&tmp_path, &encoded)?;
        quorix_common::durability::sync_all(&std::fs::File::open(&tmp_path)?)?;
        std::fs::rename(&tmp_path, &commit_path)?;
        std::fs::create_dir_all(self.new.join("wal"))?;
        sync_dir(&self.new.join("wal"))?;
        // Write `SPLIT_UNIT` and `HISTORY_ID` before `RECOVERY_SEALED` so the directory never
        // becomes visible without its markers, regardless of where a crash happens during the swap.
        if let Some(number_of_shards) = self.split_shard_count {
            crate::split_files::write_split_unit_marker(&self.new, number_of_shards)?;
        }
        if self.history_id > 0 {
            write_history_id(&self.new, self.history_id)?;
        }
        sync_dir(&self.new)?;
        let marker = self.new.join(SEALED_MARKER);
        std::fs::write(&marker, b"")?;
        quorix_common::durability::sync_all(&std::fs::File::open(&marker)?)?;
        sync_dir(&self.new)?;
        if let Some(parent) = self.new.parent() {
            sync_dir(parent)?;
        }
        Ok(())
    }
}

impl Drop for DiskRecoveryStore {
    fn drop(&mut self) {
        // Nothing is left after a swap; an abandoned recovery leaves nothing behind.
        let _ = std::fs::remove_dir_all(&self.new);
        self.running.set().remove(&self.key);
    }
}

fn real_dir_exists(path: &Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => Ok(true),
        Ok(meta) if meta.file_type().is_symlink() => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("path [{}] must not be a symbolic link", path.display()),
        )),
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("path [{}] must be a directory", path.display()),
        )),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn regular_file_exists(path: &Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => Ok(true),
        Ok(meta) if meta.file_type().is_symlink() => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("marker [{}] must not be a symbolic link", path.display()),
        )),
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("marker [{}] must be a regular file", path.display()),
        )),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

/// Completes or undoes a swap of directories that a crash interrupted, and, when a sealed new
/// directory exists, makes it the live one. Returns `true` when a new directory was installed.
///
/// A crash at any step leaves the old or the new directory: the new one only counts once its
/// marker is durable; the old one is moved aside before the new one takes its place, and
/// comes back when the new one is missing.
pub(crate) fn complete_swap(live: &Path) -> std::io::Result<bool> {
    let new = recovering_dir(live);
    let old = replaced_dir(live);
    let mut installed = false;
    if real_dir_exists(&new)? {
        if regular_file_exists(&new.join(SEALED_MARKER))? {
            if real_dir_exists(live)? {
                if real_dir_exists(&old)? {
                    std::fs::remove_dir_all(&old)?;
                }
                std::fs::rename(live, &old)?;
            }
            std::fs::rename(&new, live)?;
            installed = true;
        } else {
            std::fs::remove_dir_all(&new)?;
        }
    }
    if !real_dir_exists(live)? && real_dir_exists(&old)? {
        std::fs::rename(&old, live)?;
    }
    if let Some(parent) = live.parent()
        && real_dir_exists(parent)?
    {
        sync_dir(parent)?;
    }
    if real_dir_exists(live)? && real_dir_exists(&old)? {
        std::fs::remove_dir_all(&old)?;
    }
    if regular_file_exists(&live.join(SEALED_MARKER))? {
        match std::fs::remove_file(live.join(SEALED_MARKER)) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(installed)
}

/// Returns `true` when `dir` holds a sealed new copy that [`complete_swap`] would install.
pub(crate) fn has_sealed_copy(live: &Path) -> bool {
    let new = recovering_dir(live);
    match real_dir_exists(&new) {
        Ok(true) => !matches!(regular_file_exists(&new.join(SEALED_MARKER)), Ok(false)),
        Ok(false) => false,
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir_with(path: &Path, content: &str, sealed: bool) {
        std::fs::create_dir_all(path).expect("dir");
        std::fs::write(path.join("id"), content).expect("id");
        if sealed {
            std::fs::write(path.join(SEALED_MARKER), b"").expect("marker");
        }
    }

    fn content(path: &Path) -> Option<String> {
        std::fs::read_to_string(path.join("id")).ok()
    }

    fn base(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("quorix-swap-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("root");
        root.join("0")
    }

    #[test]
    fn a_crash_at_any_step_of_the_swap_leaves_the_old_or_the_new_copy() {
        // The new copy is not sealed: the old one stays and the new one goes.
        let live = base("unsealed");
        dir_with(&live, "old", false);
        dir_with(&recovering_dir(&live), "new", false);
        assert!(!complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("old"));
        assert!(!recovering_dir(&live).exists());

        // Sealed: the new copy replaces the old one, which is removed.
        let live = base("sealed");
        dir_with(&live, "old", false);
        dir_with(&recovering_dir(&live), "new", true);
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert!(!replaced_dir(&live).exists() && !recovering_dir(&live).exists());
        assert!(!live.join(SEALED_MARKER).exists());

        // Crash after the old copy moved aside and before the new one took its place.
        let live = base("moved-aside");
        dir_with(&replaced_dir(&live), "old", false);
        dir_with(&recovering_dir(&live), "new", true);
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert!(!replaced_dir(&live).exists());

        // Crash after the old copy moved aside, with a new copy that was never sealed.
        let live = base("moved-aside-unsealed");
        dir_with(&replaced_dir(&live), "old", false);
        dir_with(&recovering_dir(&live), "new", false);
        assert!(!complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("old"));

        // Crash after the new copy took its place: only the old copy is left to remove.
        let live = base("left-over");
        dir_with(&live, "new", false);
        dir_with(&replaced_dir(&live), "old", false);
        assert!(!complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert!(!replaced_dir(&live).exists());

        // Nothing to do, also when the index has no directory at all.
        let live = base("nothing");
        assert!(!complete_swap(&live).expect("swap"));
        assert!(!live.exists());
    }

    #[test]
    fn split_unit_marker_is_durable_before_seal_and_survives_every_swap_crash_point() {
        use crate::split_files::{DiskShardLayout, SPLIT_UNIT_MARKER, inspect_index_layout};

        let make_live = |tag: &str| {
            let root = std::env::temp_dir()
                .join(format!("quorix-split-swap-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("root");
            root
        };
        let put_split_dir = |path: &Path, id: &str, sealed: bool| {
            std::fs::create_dir_all(path).expect("dir");
            std::fs::write(path.join("id"), id).expect("id");
            std::fs::write(path.join(SPLIT_UNIT_MARKER), b"3\n").expect("split marker");
            if sealed {
                std::fs::write(path.join(SEALED_MARKER), b"").expect("sealed");
            }
        };

        // 1. Crash after SPLIT_UNIT written in .recovering, before RECOVERY_SEALED: old stays.
        let root = make_live("before-seal");
        let live = root.join("0");
        dir_with(&live, "old", false);
        put_split_dir(&recovering_dir(&live), "new", false);
        assert!(!complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("old"));
        assert!(!recovering_dir(&live).exists());
        let _ = std::fs::remove_dir_all(&root);

        // 2. Crash after RECOVERY_SEALED, before moving live aside: new replaces live with marker.
        let root = make_live("after-seal");
        let live = root.join("0");
        dir_with(&live, "old", false);
        put_split_dir(&recovering_dir(&live), "new", true);
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert_eq!(
            inspect_index_layout(&root).expect("layout"),
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 0
            }
        );
        let _ = std::fs::remove_dir_all(&root);

        // 3. Crash after moving live to .replaced, before moving .recovering to live.
        let root = make_live("after-move-old");
        let live = root.join("0");
        dir_with(&replaced_dir(&live), "old", false);
        put_split_dir(&recovering_dir(&live), "new", true);
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert_eq!(
            inspect_index_layout(&root).expect("layout"),
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 0
            }
        );
        let _ = std::fs::remove_dir_all(&root);

        // 4. Crash after moving .recovering to live, before removing .replaced.
        let root = make_live("after-move-new");
        let live = root.join("0");
        put_split_dir(&live, "new", true);
        dir_with(&replaced_dir(&live), "old", false);
        assert!(!complete_swap(&live).expect("swap"));
        assert_eq!(content(&live).as_deref(), Some("new"));
        assert!(!replaced_dir(&live).exists());
        assert_eq!(
            inspect_index_layout(&root).expect("layout"),
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 0
            }
        );
        let _ = std::fs::remove_dir_all(&root);

        // 5. Crash after removing .replaced, before removing RECOVERY_SEALED.
        let root = make_live("before-unseal");
        let live = root.join("0");
        put_split_dir(&live, "new", true);
        assert!(!complete_swap(&live).expect("swap"));
        assert!(!live.join(SEALED_MARKER).exists());
        assert_eq!(
            inspect_index_layout(&root).expect("layout"),
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 0
            }
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn begin_rejects_concurrent_recovery_without_removing_staged_files() {
        let live = base("concurrent-begin");
        let root = live.parent().expect("parent").to_path_buf();
        let running = RunningRecoveries::default();
        let key = ShardKey::whole(quorix_common::IndexUuid::from_bytes([0x22; 16]));
        let first = DiskRecoveryStore::begin(live.clone(), key, &running, None, 0).expect("first");
        let staged = recovering_dir(&live).join("seg_keep.qseg");
        std::fs::write(&staged, b"data").expect("write staged");
        assert!(matches!(
            DiskRecoveryStore::begin(live.clone(), key, &running, None, 0),
            Err(QuorixError::IllegalState { .. })
        ));
        assert!(running.contains(&key));
        assert!(staged.exists());
        drop(first);
        assert!(!running.contains(&key));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn begin_and_complete_swap_refuse_symlinks() {
        use std::os::unix::fs::symlink;

        let live = base("symlink-begin");
        let root = live.parent().expect("parent").to_path_buf();
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).expect("outside");
        symlink(&outside, recovering_dir(&live)).expect("symlink recovering");
        let running = RunningRecoveries::default();
        let key = ShardKey::whole(quorix_common::IndexUuid::from_bytes([0x33; 16]));
        assert!(matches!(
            DiskRecoveryStore::begin(live.clone(), key, &running, None, 0),
            Err(QuorixError::StorageCorruption { .. })
        ));
        assert!(!running.contains(&key));
        assert!(outside.is_dir());
        assert_eq!(
            complete_swap(&live)
                .expect_err("symlink swap refused")
                .kind(),
            std::io::ErrorKind::InvalidData
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_marker_prevents_reusing_old_lineage_files_and_stamps_sealed_copy() {
        let live = base("history-marker");
        let root = live.parent().expect("parent").to_path_buf();
        std::fs::create_dir_all(&live).expect("live dir");
        assert_eq!(read_history_id(&live).expect("absent marker"), Some(0));

        let shard_uuid = [0x44; 16];
        let seg_name = "01J00000000000000000000001.qseg";
        std::fs::write(live.join(seg_name), b"old-segment").expect("write old seg");
        let (len, xxh3) = hash_file(&live.join(seg_name)).expect("hash");
        let commit = encode_commit_meta(&CommitMeta {
            shard_uuid,
            commit_gen: 1,
            primary_term: quorix_common::PrimaryTerm::new(1),
            local_checkpoint: quorix_common::SeqNo::new(5).expect("seq"),
            max_seq_no: quorix_common::SeqNo::new(5).expect("seq"),
            min_wal_gen: 1,
            segments: vec![quorix_storage::SegmentFileRef {
                segment_ulid: [1; 16].to_vec(),
                qseg_filename: seg_name.to_owned(),
                qvec_filename: None,
                del_filename: None,
                del_gen: 0,
                doc_count: 1,
                live_doc_count: 1,
                qseg_size_bytes: len,
                qseg_file_xxh3_128: xxh3.to_le_bytes().to_vec(),
            }],
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("encode commit");
        std::fs::write(live.join(commit_meta_filename(1)), &commit).expect("write commit");

        write_history_id(&live, 7).expect("write history");
        assert_eq!(read_history_id(&live).expect("read history"), Some(7));
        assert!(
            existing_files_of(&live, shard_uuid, 9)
                .expect("mismatch")
                .is_empty()
        );
        assert_eq!(
            existing_files_of(&live, shard_uuid, 7)
                .expect("same history")
                .len(),
            1
        );

        let running = RunningRecoveries::default();
        let key = ShardKey::whole(quorix_common::IndexUuid::from_bytes(shard_uuid));
        let mut store =
            DiskRecoveryStore::begin(live.clone(), key, &running, None, 9).expect("begin");
        let empty_commit = encode_commit_meta(&CommitMeta {
            shard_uuid,
            commit_gen: 2,
            primary_term: quorix_common::PrimaryTerm::new(3),
            local_checkpoint: quorix_common::SeqNo::NO_OPS_PERFORMED,
            max_seq_no: quorix_common::SeqNo::NO_OPS_PERFORMED,
            min_wal_gen: 1,
            segments: Vec::new(),
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("encode empty");
        store.seal(&empty_commit, &[]).expect("seal");
        assert_eq!(
            read_history_id(&recovering_dir(&live)).expect("staged history"),
            Some(9)
        );
        assert!(complete_swap(&live).expect("swap"));
        assert_eq!(read_history_id(&live).expect("live history"), Some(9));
        assert!(!live.join(seg_name).exists());
        drop(store);
        remove_shard_dirs(&live).expect("remove");
        assert_eq!(read_history_id(&live).expect("removed"), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn probe_shard_openable_rejects_bare_and_corrupt_dirs_and_accepts_commit_or_wal_header() {
        let live = base("probe-openable");
        let root = live.parent().expect("parent").to_path_buf();
        let shard_uuid = [0x61; 16];

        // Missing directory.
        assert_eq!(
            probe_shard_openable(&live, shard_uuid).expect("missing"),
            (false, None)
        );

        // Bare directory (and empty wal/ subdir) must NOT count as openable data.
        std::fs::create_dir_all(live.join("wal")).expect("bare wal dir");
        assert_eq!(
            probe_shard_openable(&live, shard_uuid).expect("bare dir"),
            (false, Some(0))
        );

        // Pre-allocated zero-filled WAL segment does not count as openable data either.
        let wal_path = live
            .join("wal")
            .join(quorix_storage::wal_segment_filename(1));
        std::fs::write(&wal_path, vec![0u8; WAL_FRAME_HEADER_LEN]).expect("zero wal");
        assert_eq!(
            probe_shard_openable(&live, shard_uuid).expect("zero wal"),
            (false, Some(0))
        );

        // Corrupt WAL header refuses fail-closed.
        std::fs::write(&wal_path, b"not-a-valid-wal-header").expect("corrupt wal");
        assert!(matches!(
            probe_shard_openable(&live, shard_uuid),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Valid WAL frame header counts as openable data even without a commit file.
        let hdr = quorix_storage::WalFrameHeader::new(0, 1, 1, 1, 1).expect("hdr");
        std::fs::write(&wal_path, hdr.to_bytes()).expect("valid wal header");
        assert_eq!(
            probe_shard_openable(&live, shard_uuid).expect("valid wal"),
            (true, Some(0))
        );
        let _ = std::fs::remove_file(&wal_path);

        // Unreadable commit refuses fail-closed.
        let commit_path = live.join(commit_meta_filename(1));
        std::fs::write(&commit_path, b"corrupt-commit").expect("corrupt commit");
        assert!(matches!(
            probe_shard_openable(&live, shard_uuid),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Mismatched shard_uuid commit refuses fail-closed.
        let wrong_commit = encode_commit_meta(&CommitMeta {
            shard_uuid: [0x99; 16],
            commit_gen: 1,
            primary_term: quorix_common::PrimaryTerm::new(1),
            local_checkpoint: quorix_common::SeqNo::NO_OPS_PERFORMED,
            max_seq_no: quorix_common::SeqNo::NO_OPS_PERFORMED,
            min_wal_gen: 1,
            segments: Vec::new(),
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("wrong commit");
        std::fs::write(&commit_path, wrong_commit).expect("write wrong commit");
        assert!(matches!(
            probe_shard_openable(&live, shard_uuid),
            Err(QuorixError::StorageCorruption { .. })
        ));

        // Valid empty commit (0 documents) matching shard_uuid counts as openable data.
        let empty_commit = encode_commit_meta(&CommitMeta {
            shard_uuid,
            commit_gen: 1,
            primary_term: quorix_common::PrimaryTerm::new(1),
            local_checkpoint: quorix_common::SeqNo::NO_OPS_PERFORMED,
            max_seq_no: quorix_common::SeqNo::NO_OPS_PERFORMED,
            min_wal_gen: 1,
            segments: Vec::new(),
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("empty commit");
        std::fs::write(&commit_path, empty_commit).expect("write empty commit");
        assert_eq!(
            probe_shard_openable(&live, shard_uuid).expect("empty valid commit"),
            (true, Some(0))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn seal_preserves_local_checkpoint_only_without_holes() {
        let root = std::env::temp_dir().join(format!(
            "quorix-recovery-cp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let shard_uuid = [0x44; 16];
        let running = RunningRecoveries::default();

        let live_ok = root.join("ok");
        let key_ok = ShardKey::whole(quorix_common::IndexUuid::from_bytes(shard_uuid));
        let mut store_ok =
            DiskRecoveryStore::begin(live_ok.clone(), key_ok, &running, None, 3).expect("begin ok");
        let commit_ok = encode_commit_meta(&CommitMeta {
            shard_uuid,
            commit_gen: 1,
            primary_term: quorix_common::PrimaryTerm::new(1),
            local_checkpoint: quorix_common::SeqNo::new(5).expect("seq"),
            max_seq_no: quorix_common::SeqNo::new(5).expect("seq"),
            min_wal_gen: 1,
            segments: Vec::new(),
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("encode ok");
        store_ok.seal(&commit_ok, &[]).expect("seal ok");
        let saved_ok = decode_commit_meta(
            &std::fs::read(recovering_dir(&live_ok).join(commit_meta_filename(1)))
                .expect("read ok"),
        )
        .expect("decode ok");
        assert_eq!(
            saved_ok.global_checkpoint.map(quorix_common::SeqNo::as_i64),
            Some(5)
        );
        drop(store_ok);

        let shard_uuid_hole = [0x45; 16];
        let live_hole = root.join("hole");
        let key_hole = ShardKey::whole(quorix_common::IndexUuid::from_bytes(shard_uuid_hole));
        let mut store_hole =
            DiskRecoveryStore::begin(live_hole.clone(), key_hole, &running, None, 3)
                .expect("begin hole");
        let commit_hole = encode_commit_meta(&CommitMeta {
            shard_uuid: shard_uuid_hole,
            commit_gen: 1,
            primary_term: quorix_common::PrimaryTerm::new(1),
            local_checkpoint: quorix_common::SeqNo::new(4).expect("seq"),
            max_seq_no: quorix_common::SeqNo::new(6).expect("seq"),
            min_wal_gen: 1,
            segments: Vec::new(),
            format_version: quorix_storage::COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        })
        .expect("encode hole");
        store_hole.seal(&commit_hole, &[]).expect("seal hole");
        let saved_hole = decode_commit_meta(
            &std::fs::read(recovering_dir(&live_hole).join(commit_meta_filename(1)))
                .expect("read hole"),
        )
        .expect("decode hole");
        assert_eq!(saved_hole.global_checkpoint, None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
