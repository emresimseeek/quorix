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
    CommitMeta, SegmentPinSet, commit_meta_filename, decode_commit_meta, encode_commit_meta,
    is_segment_artifact_filename, parse_commit_meta_filename,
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

/// New directory of a recovery, next to the live one.
pub(crate) fn recovering_dir(live: &Path) -> PathBuf {
    sibling(live, ".recovering")
}

fn replaced_dir(live: &Path) -> PathBuf {
    sibling(live, ".replaced")
}

fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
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
        std::fs::File::open(self.dir.join(name))?.read_exact_at(&mut buf, offset)?;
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
}

/// The new directory of a recovery.
pub(crate) struct DiskRecoveryStore {
    running: RunningRecoveries,
    live: PathBuf,
    new: PathBuf,
    key: ShardKey,
    shard_uuid: [u8; 16],
    split_shard_count: Option<u32>,
}

impl DiskRecoveryStore {
    pub(crate) fn begin(
        live: PathBuf,
        key: ShardKey,
        running: &RunningRecoveries,
        split_shard_count: Option<u32>,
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
        })
    }
}

/// Files of the newest commit of `live` whose content can still be read.
fn existing_files_of(live: &Path, shard_uuid: [u8; 16]) -> QuorixResult<Vec<RecoveryFile>> {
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
        existing_files_of(&self.live, self.shard_uuid)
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
            existing_files_of(&self.live, self.shard_uuid)?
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
                std::fs::File::open(&target)?.sync_all()?;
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
                    std::fs::File::open(&target)?.sync_all()?;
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
        // The log of the new copy starts empty, and what it keeps for other copies cannot be
        // known from the files: its operations above the commit come from the primary.
        let mut meta = meta;
        meta.shard_uuid = self.shard_uuid;
        meta.min_wal_gen = 1;
        meta.global_checkpoint = None;
        let encoded = encode_commit_meta(&meta)?;
        let commit_path = self.new.join(commit_meta_filename(meta.commit_gen));
        let tmp_path = sibling(&commit_path, ".tmp");
        std::fs::write(&tmp_path, &encoded)?;
        std::fs::File::open(&tmp_path)?.sync_all()?;
        std::fs::rename(&tmp_path, &commit_path)?;
        std::fs::create_dir_all(self.new.join("wal"))?;
        sync_dir(&self.new.join("wal"))?;
        // Write `SPLIT_UNIT` before `RECOVERY_SEALED` so the directory never becomes visible as
        // a split shard without its marker, regardless of where a crash happens during the swap.
        if let Some(number_of_shards) = self.split_shard_count {
            crate::split_files::write_split_unit_marker(&self.new, number_of_shards)?;
        }
        sync_dir(&self.new)?;
        let marker = self.new.join(SEALED_MARKER);
        std::fs::write(&marker, b"")?;
        std::fs::File::open(&marker)?.sync_all()?;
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
        let first = DiskRecoveryStore::begin(live.clone(), key, &running, None).expect("first");
        let staged = recovering_dir(&live).join("seg_keep.qseg");
        std::fs::write(&staged, b"data").expect("write staged");
        assert!(matches!(
            DiskRecoveryStore::begin(live.clone(), key, &running, None),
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
            DiskRecoveryStore::begin(live.clone(), key, &running, None),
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
}
