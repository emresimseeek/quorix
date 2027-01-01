//! What of a node's directory survives a loss of power, and the faults of its disk.
//!
//! The model sees every sync of the server. A file is durable with the content it had at its last
//! sync, a name once its directory was synced. A directory itself is taken as durable as soon as it
//! exists. A loss of power leaves each directory either as it was last synced or as it is, and of
//! every block written since the last sync of a file any part or nothing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use quorix_common::durability::Observer;

const BLOCK: usize = 4096;
const SECTOR: usize = 512;

#[derive(Clone, Copy)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound.max(1)
    }

    pub fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

/// A node's directory as a crash leaves it.
pub struct Image {
    /// The directory it was taken from.
    root: PathBuf,
    /// The files of the tree, each with its content; `None` marks a directory.
    tree: BTreeMap<PathBuf, Option<Vec<u8>>>,
    /// What of it survives a later loss of power, for a killed process; all of it when `None`.
    durable: Option<Durable>,
}

/// The durable state in terms of the inodes the image was taken from.
struct Durable {
    /// The inode behind each file of the tree.
    inodes: HashMap<PathBuf, u64>,
    files: HashMap<u64, Vec<u8>>,
    /// Current content of the files that only a durable name still leads to.
    unlinked: HashMap<u64, Vec<u8>>,
    dirs: HashMap<PathBuf, BTreeMap<String, u64>>,
}

impl Image {
    /// The files with this extension and their sizes.
    pub fn files_with_extension(&self, extension: &str) -> Vec<(String, usize)> {
        self.tree
            .iter()
            .filter(|(p, _)| p.extension().is_some_and(|e| e == extension))
            .map(|(p, content)| {
                let name = p.strip_prefix(&self.root).unwrap_or(p);
                (
                    name.display().to_string(),
                    content.as_ref().map_or(0, Vec::len),
                )
            })
            .collect()
    }
}

#[derive(Default)]
pub struct Counters(pub BTreeMap<&'static str, u64>);

impl Counters {
    pub fn count(&mut self, name: &'static str) {
        *self.0.entry(name).or_default() += 1;
    }

    pub fn add(&mut self, other: &Counters) {
        for (name, n) in &other.0 {
            *self.0.entry(name).or_default() += n;
        }
    }
}

#[derive(Default)]
struct State {
    /// The node's directory: another one after every crash, so that a thread the old node left
    /// behind cannot touch what the new node reads.
    root: PathBuf,
    restores: u64,
    /// Durable content by inode.
    files: HashMap<u64, Vec<u8>>,
    /// Open handles that keep the inodes above and below from being used again.
    held: HashMap<u64, File>,
    /// The durable names of each synced directory, without its subdirectories.
    dirs: HashMap<PathBuf, BTreeMap<String, u64>>,
    /// Syncs since the node's directory was last written by the model.
    syncs: u64,
    cut_at: Option<u64>,
    fail_at: Option<u64>,
    /// Cuts the power once the next commit of a background merge is durable.
    cut_after_merge: bool,
    /// The background merge has synced its commit file; its directory is next.
    merge_committing: bool,
    full: bool,
    /// The directory as the loss of power leaves it; set from the moment the power is off.
    after_cut: Option<Image>,
    rng: u64,
    /// What the client is doing, for the counters of the cuts.
    doing: &'static str,
    counters: Counters,
    trace: Vec<String>,
}

/// One sync that waits until it is released, so that requests can run while its caller is in
/// the middle of its work.
#[derive(Default)]
pub struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    armed: bool,
    held: bool,
    ran_out: bool,
    /// The held sync is let go with an error.
    failed: bool,
}

impl Gate {
    fn state(&self) -> MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Makes the next sync wait for [`Self::release`].
    pub fn hold(&self) {
        *self.state() = GateState {
            armed: true,
            ..GateState::default()
        };
    }

    /// Whether a sync waits now.
    pub fn holds(&self) -> bool {
        self.state().held
    }

    pub fn release(&self) {
        let ran_out = self.state().ran_out;
        *self.state() = GateState {
            ran_out,
            ..GateState::default()
        };
        self.changed.notify_all();
    }

    /// Lets the held sync fail.
    pub fn release_failing(&self) {
        let mut state = self.state();
        *state = GateState {
            ran_out: state.ran_out,
            failed: true,
            ..GateState::default()
        };
        drop(state);
        self.changed.notify_all();
    }

    /// Whether a held sync was let go by its own limit, since the last [`Self::hold`]: what
    /// was to run meanwhile waited for it.
    pub fn ran_out(&self) -> bool {
        self.state().ran_out
    }

    /// Waits here when the gate is armed. The limit is a guard against a hang only, and shorter
    /// than that of a request, so that the gate is named and not the request behind it.
    fn pass(&self) -> io::Result<()> {
        let mut state = self.state();
        if !state.armed {
            return Ok(());
        }
        state.armed = false;
        state.held = true;
        let (mut state, ended) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(10), |state| state.held)
            .unwrap_or_else(PoisonError::into_inner);
        if ended.timed_out() {
            state.ran_out = true;
        }
        if std::mem::take(&mut state.failed) {
            return Err(io::Error::other("injected failure of a held sync"));
        }
        Ok(())
    }
}

pub struct Disk {
    /// Holds the new segment of a background merge.
    pub merge_segment: Gate,
    /// Holds any other new segment: of a refresh, a flush or a force merge.
    pub segment: Gate,
    /// Holds a commit file.
    pub commit: Gate,
    base: PathBuf,
    wal_segment_bytes: u64,
    state: Mutex<State>,
}

fn walk(dir: &Path, out: &mut Vec<(PathBuf, fs::Metadata)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        out.push((path.clone(), meta));
        if is_dir {
            walk(&path, out);
        }
    }
}

/// The files under a directory, with the content and the inode of each.
#[derive(PartialEq, Eq)]
struct Tree {
    files: BTreeMap<PathBuf, Option<Vec<u8>>>,
    inodes: HashMap<PathBuf, u64>,
}

/// One pass over `dir`; `NotFound` when the node removed or renamed something meanwhile.
fn read_tree(dir: &Path, tree: &mut Tree) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.is_dir() {
            tree.files.insert(path.clone(), None);
            read_tree(&path, tree)?;
        } else {
            tree.inodes.insert(path.clone(), meta.ino());
            tree.files.insert(path.clone(), Some(fs::read(&path)?));
        }
    }
    Ok(())
}

/// The tree under `root` as it was at one moment, which is what a killed process leaves. The
/// node goes on while it is read, and it writes, renames and removes files without asking the
/// disk: the tree counts once two passes in a row found the same names, files and contents.
fn tree_at_rest(root: &Path) -> Tree {
    let mut last = None;
    for _ in 0..2000 {
        let mut tree = Tree {
            files: BTreeMap::new(),
            inodes: HashMap::new(),
        };
        match read_tree(root, &mut tree) {
            Ok(()) if last.as_ref() == Some(&tree) => return tree,
            Ok(()) => last = Some(tree),
            Err(err) if err.kind() == io::ErrorKind::NotFound => last = None,
            Err(err) => panic!("the directory of the node cannot be read: {err}"),
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the directory of the node does not come to rest");
}

fn class(path: &Path) -> &'static str {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if name.ends_with(".qwal") {
        "wal"
    } else if name.ends_with(".qseg") || name.ends_with(".qseg.tmp") {
        "segment"
    } else if name.contains(".del") {
        "deletes"
    } else if name.starts_with("commit_") {
        "commit"
    } else if path.to_string_lossy().contains("repos") {
        "snapshot"
    } else {
        "other"
    }
}

impl Disk {
    pub fn new(base: PathBuf, seed: u64, wal_segment_bytes: u64) -> Self {
        let root = base.join("0");
        fs::create_dir_all(&root).expect("node dir");
        Self {
            merge_segment: Gate::default(),
            segment: Gate::default(),
            commit: Gate::default(),
            base,
            wal_segment_bytes,
            state: Mutex::new(State {
                root,
                rng: seed,
                doing: "start",
                ..State::default()
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Makes the next sync of a segment file wait for [`Self::release`].
    pub fn root(&self) -> PathBuf {
        self.lock().root.clone()
    }

    pub fn doing(&self, what: &'static str) {
        self.lock().doing = what;
    }

    /// Cuts the power at the `n`th sync from now.
    pub fn cut_in(&self, n: u64) {
        let mut s = self.lock();
        s.cut_at = Some(s.syncs + n);
    }

    /// Fails the `n`th sync from now with an I/O error.
    pub fn fail_in(&self, n: u64) {
        let mut s = self.lock();
        s.fail_at = Some(s.syncs + n);
    }

    /// Cuts the power right after the next commit of a background merge is durable.
    pub fn cut_after_merge_commit(&self) {
        let mut s = self.lock();
        s.cut_after_merge = true;
        s.merge_committing = false;
    }

    /// Whether a cut after a merge commit is still to come.
    pub fn cuts_after_merge(&self) -> bool {
        self.lock().cut_after_merge
    }

    pub fn set_full(&self, full: bool) {
        self.lock().full = full;
    }

    /// Takes back the faults that have not happened yet.
    pub fn heal(&self) {
        let mut s = self.lock();
        s.cut_at = None;
        s.fail_at = None;
        s.cut_after_merge = false;
        s.merge_committing = false;
        s.full = false;
    }

    pub fn power_is_off(&self) -> bool {
        self.lock().after_cut.is_some()
    }

    pub fn take_after_cut(&self) -> Option<Image> {
        self.lock().after_cut.take()
    }

    pub fn counters(&self) -> Counters {
        Counters(self.lock().counters.0.clone())
    }

    pub fn count(&self, name: &'static str) {
        self.lock().counters.count(name);
    }

    pub fn trace(&self) -> Vec<String> {
        self.lock().trace.clone()
    }

    /// Whether `file` lies in the node's directory.
    pub fn owns(&self, file: &File) -> bool {
        let Ok(ino) = file.metadata().map(|meta| meta.ino()) else {
            return false;
        };
        let mut all = Vec::new();
        walk(&self.root(), &mut all);
        all.iter().any(|(_, meta)| meta.ino() == ino)
    }

    /// Cuts the power now and returns what is left of the directory.
    pub fn cut_now(&self) -> Image {
        let mut s = self.lock();
        let image = self.after_power_loss(&mut s);
        s.after_cut = None;
        image
    }

    /// The directory as it is now: what a killed process leaves behind.
    pub fn image(&self) -> Image {
        let s = self.lock();
        let Tree {
            files: tree,
            inodes,
        } = tree_at_rest(&s.root);
        let linked: HashSet<u64> = inodes.values().copied().collect();
        let unlinked = s
            .dirs
            .values()
            .flat_map(BTreeMap::values)
            .filter(|ino| !linked.contains(ino))
            .filter_map(|ino| Some((*ino, read_all(s.held.get(ino)?))))
            .collect();
        Image {
            root: s.root.clone(),
            tree,
            durable: Some(Durable {
                inodes,
                files: s.files.clone(),
                unlinked,
                dirs: s.dirs.clone(),
            }),
        }
    }

    /// Puts `image` in place of the directory.
    pub fn restore(&self, image: &Image) {
        // The node starts on a disk without faults: nothing that was armed or struck before
        // reaches it.
        self.merge_segment.release();
        self.segment.release();
        let mut s = self.lock();
        s.files.clear();
        s.held.clear();
        s.dirs.clear();
        s.cut_at = None;
        s.fail_at = None;
        s.cut_after_merge = false;
        s.merge_committing = false;
        s.full = false;
        s.after_cut = None;
        let _ = fs::remove_dir_all(&s.root);
        s.restores += 1;
        s.root = self.base.join(s.restores.to_string());
        let root = s.root.clone();
        let moved =
            |path: &Path| root.join(path.strip_prefix(&image.root).expect("below the node dir"));
        fs::create_dir_all(&root).expect("node dir");
        for (path, content) in &image.tree {
            let path = moved(path);
            match content {
                None => fs::create_dir_all(path).expect("dir"),
                Some(bytes) => fs::write(path, bytes).expect("file"),
            }
        }
        let mut all = Vec::new();
        walk(&root, &mut all);
        // Old inode to new one.
        let mut renumbered = HashMap::new();
        for (path, meta) in &all {
            if meta.is_dir() {
                continue;
            }
            let ino = meta.ino();
            if let Ok(file) = File::open(path) {
                s.held.insert(ino, file);
            }
            match &image.durable {
                Some(durable) => {
                    let before = image
                        .root
                        .join(path.strip_prefix(&root).expect("below the node dir"));
                    if let Some(old) = durable.inodes.get(&before) {
                        renumbered.insert(*old, ino);
                    }
                }
                None => {
                    let Some(parent) = path.parent() else {
                        continue;
                    };
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    s.dirs
                        .entry(parent.to_path_buf())
                        .or_default()
                        .insert(name.into_owned(), ino);
                    s.files.insert(ino, fs::read(path).unwrap_or_default());
                }
            }
        }
        let Some(durable) = &image.durable else {
            return;
        };
        // A file without a name keeps its content through an open handle.
        let spare = self.base.join("unlinked");
        for (old, bytes) in &durable.unlinked {
            fs::write(&spare, bytes).expect("spare file");
            let file = File::open(&spare).expect("spare file");
            let ino = file.metadata().expect("spare file").ino();
            fs::remove_file(&spare).expect("spare file");
            s.held.insert(ino, file);
            renumbered.insert(*old, ino);
        }
        for (old, bytes) in &durable.files {
            if let Some(ino) = renumbered.get(old) {
                s.files.insert(*ino, bytes.clone());
            }
        }
        for (dir, names) in &durable.dirs {
            let names = names
                .iter()
                .filter_map(|(name, old)| Some((name.clone(), *renumbered.get(old)?)))
                .collect();
            s.dirs.insert(moved(dir), names);
        }
    }

    /// Counts a sync and says whether it may happen.
    fn admit(&self, s: &mut State, class: &'static str, path: &Path) -> io::Result<()> {
        if s.after_cut.is_some() {
            return Err(io::Error::from_raw_os_error(5));
        }
        s.syncs += 1;
        let name = path.strip_prefix(&s.root).unwrap_or(path).display();
        let line = format!("{} {} {class} {name}", s.syncs, s.doing);
        s.trace.push(line);
        if s.cut_at == Some(s.syncs) {
            s.counters.count(cut_counter(class));
            match s.doing {
                "merge" => s.counters.count("cut_during_merge"),
                "flush" => s.counters.count("cut_during_flush"),
                "start" => s.counters.count("cut_during_recovery"),
                _ => {}
            }
            let image = self.after_power_loss(s);
            s.after_cut = Some(image);
            return Err(io::Error::from_raw_os_error(5));
        }
        if s.fail_at == Some(s.syncs) {
            s.counters.count("failed_sync");
            return Err(io::Error::from_raw_os_error(5));
        }
        if s.full {
            s.counters.count(match s.doing {
                "merge" => "full_disk_during_merge",
                "flush" => "full_disk_during_flush",
                "snapshot" => "full_disk_during_snapshot",
                "start" => "full_disk_at_start",
                _ => "full_disk_during_write",
            });
            return Err(io::Error::from(io::ErrorKind::StorageFull));
        }
        Ok(())
    }

    fn after_power_loss(&self, s: &mut State) -> Image {
        let mut rng = Rng(s.rng);
        let at_rest = tree_at_rest(&s.root);
        let mut current: BTreeMap<PathBuf, BTreeMap<String, (u64, PathBuf)>> = BTreeMap::new();
        current.insert(s.root.clone(), BTreeMap::new());
        let mut tree = BTreeMap::new();
        for (path, content) in &at_rest.files {
            if content.is_none() {
                current.entry(path.clone()).or_default();
                tree.insert(path.clone(), None);
            } else if let Some(parent) = path.parent() {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                current
                    .entry(parent.to_path_buf())
                    .or_default()
                    .insert(name.into_owned(), (at_rest.inodes[path], path.clone()));
            }
        }
        for (dir, entries) in &current {
            let empty = BTreeMap::new();
            let durable = s.dirs.get(dir).unwrap_or(&empty);
            let kept_names = rng.one_in(2);
            if !kept_names {
                for name in entries.keys().filter(|n| !durable.contains_key(*n)) {
                    let line = format!("power loss drops the name {name} in {}", dir.display());
                    s.trace.push(line);
                }
            }
            let names: Vec<(String, u64)> = if kept_names {
                entries
                    .iter()
                    .map(|(name, (ino, _))| (name.clone(), *ino))
                    .collect()
            } else {
                durable.iter().map(|(n, i)| (n.clone(), *i)).collect()
            };
            if names.len() != entries.len() || names.len() != durable.len() {
                s.counters.count(if kept_names {
                    "unsynced_names_kept"
                } else {
                    "unsynced_names_lost"
                });
            }
            for (name, ino) in names {
                let now = match entries.get(&name) {
                    Some((now_ino, path)) if *now_ino == ino => {
                        at_rest.files[path].clone().unwrap_or_default()
                    }
                    // Removed since its name became durable; without a handle it never had a
                    // durable content, and nothing of it is left.
                    _ => s.held.get(&ino).map(read_all).unwrap_or_default(),
                };
                let synced = s.files.get(&ino).map(Vec::as_slice).unwrap_or_default();
                let content = tear(synced, &now, &mut rng, &mut s.counters);
                if content != now {
                    let path = dir.join(&name);
                    let shown = path.strip_prefix(&s.root).unwrap_or(&path).display();
                    let line = format!(
                        "power loss leaves {shown}: {} of {} bytes, {} synced",
                        content.len(),
                        now.len(),
                        synced.len()
                    );
                    s.trace.push(line);
                }
                tree.insert(dir.join(name), Some(content));
            }
        }
        s.rng = rng.0;
        Image {
            root: s.root.clone(),
            tree,
            durable: None,
        }
    }
}

fn on_merge_thread() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|name| name.starts_with("quorix-compact"))
}

fn read_all(file: &File) -> Vec<u8> {
    let mut file = file;
    let mut bytes = Vec::new();
    file.rewind()
        .and_then(|()| file.read_to_end(&mut bytes))
        .expect("a held file is read");
    bytes
}

fn cut_counter(class: &str) -> &'static str {
    match class {
        "wal" => "cut_at_wal_sync",
        "segment" => "cut_at_segment_sync",
        "deletes" => "cut_at_deletes_sync",
        "commit" => "cut_at_commit_sync",
        "snapshot" => "cut_at_snapshot_sync",
        "directory" => "cut_at_directory_sync",
        _ => "cut_at_other_sync",
    }
}

/// `synced` with any part of what was written since.
fn tear(synced: &[u8], now: &[u8], rng: &mut Rng, counters: &mut Counters) -> Vec<u8> {
    if synced == now {
        return now.to_vec();
    }
    let len = if rng.one_in(2) {
        synced.len()
    } else {
        now.len()
    };
    let byte = |from: &[u8], i: usize| from.get(i).copied().unwrap_or(0);
    let mut out = vec![0_u8; len];
    for block in (0..len).step_by(BLOCK) {
        let end = (block + BLOCK).min(len);
        if (block..end).all(|i| byte(synced, i) == byte(now, i)) {
            for (i, b) in out[block..end].iter_mut().enumerate() {
                *b = byte(now, block + i);
            }
            continue;
        }
        let fate = rng.below(4);
        counters.count(match fate {
            0 => "unsynced_block_kept",
            1 | 2 => "unsynced_block_lost",
            _ => "unsynced_block_torn",
        });
        for sector in (block..end).step_by(SECTOR) {
            let from = match fate {
                0 => now,
                1 | 2 => synced,
                _ if rng.one_in(2) => now,
                _ => synced,
            };
            for (i, b) in out[sector..(sector + SECTOR).min(end)]
                .iter_mut()
                .enumerate()
            {
                *b = byte(from, sector + i);
            }
        }
    }
    out
}

impl Observer for Disk {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        let ino = file.metadata()?.ino();
        let synced = {
            let root = self.root();
            let mut all = Vec::new();
            walk(&root, &mut all);
            all.into_iter().find(|(_, meta)| meta.ino() == ino)
        };
        if let Some((path, _)) = synced {
            match class(&path) {
                "segment" if on_merge_thread() => self.merge_segment.pass()?,
                "segment" => self.segment.pass()?,
                "commit" => self.commit.pass()?,
                _ => {}
            }
        }
        let mut s = self.lock();
        let mut all = Vec::new();
        walk(&s.root, &mut all);
        let Some((path, _)) = all.into_iter().find(|(_, meta)| meta.ino() == ino) else {
            return file.sync_all();
        };
        let content = match fs::read(&path) {
            Ok(content) => content,
            // Renamed or removed by another thread since it was found.
            Err(err) if err.kind() == io::ErrorKind::NotFound => return file.sync_all(),
            Err(err) => return Err(err),
        };
        let class = class(&path);
        // A repository file is synced before it gets its name, so it never shows with a part of
        // its content, whatever happens to this report of the sync.
        if class == "snapshot" && s.after_cut.is_none() {
            s.files.insert(ino, content.clone());
        }
        self.admit(&mut s, class, &path)?;
        s.files.insert(ino, content);
        if let Ok(handle) = File::open(&path) {
            s.held.insert(ino, handle);
        }
        if class == "commit" && s.cut_after_merge && on_merge_thread() {
            s.merge_committing = true;
        }
        Ok(())
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        let mut s = self.lock();
        if !dir.starts_with(&s.root) {
            drop(s);
            return File::open(dir)?.sync_all();
        }
        self.admit(&mut s, "directory", dir)?;
        let mut names = BTreeMap::new();
        for entry in fs::read_dir(dir)?.flatten() {
            let meta = match entry.metadata() {
                Ok(meta) => meta,
                // Renamed or removed by another thread since it was listed.
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err),
            };
            if meta.is_dir() {
                continue;
            }
            names.insert(entry.file_name().to_string_lossy().into_owned(), meta.ino());
            if let Ok(handle) = File::open(entry.path()) {
                s.held.entry(meta.ino()).or_insert(handle);
            }
        }
        s.dirs.insert(dir.to_path_buf(), names);
        if s.merge_committing && on_merge_thread() {
            s.cut_after_merge = false;
            s.merge_committing = false;
            s.counters.count("cut_after_merge_commit");
            let image = self.after_power_loss(&mut s);
            s.after_cut = Some(image);
        }
        Ok(())
    }

    fn wal_segment_bytes(&self) -> u64 {
        self.wal_segment_bytes
    }
}
