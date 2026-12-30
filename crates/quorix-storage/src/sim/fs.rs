//! 2-layer deterministic in-memory filesystem backing [`SimStorageIo`] and [`SimFile`].

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use quorix_common::{QuorixError, QuorixResult, QuorixRng, SimRng};

use crate::aligned_buf::AlignedBuf;
use crate::mmap_slice::MmapSlice;
use crate::sim::{
    InodeId, PPM_SCALE, PowerLossReport, SIM_PAGE_SIZE, SIM_SECTOR_SIZE, SIM_SECTORS_PER_PAGE,
    SimFaultConfig, SimFaultKind, SimFaultOp, SimFaultRule, SimStorageStats,
};
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};

#[derive(Debug, Clone, PartialEq, Eq)]
enum DirEntry {
    File(InodeId),
    Dir(PathBuf),
}

#[derive(Debug)]
struct SimDir {
    durable: bool,
    durable_entries: BTreeMap<OsString, DirEntry>,
    dirty_entries: BTreeMap<OsString, DirEntry>,
}

impl SimDir {
    fn new(durable: bool) -> Self {
        Self {
            durable,
            durable_entries: BTreeMap::new(),
            dirty_entries: BTreeMap::new(),
        }
    }
}

#[derive(Debug)]
struct SimInode {
    debug_path: PathBuf,
    durable_pages: BTreeMap<u64, Box<[u8; SIM_PAGE_SIZE]>>,
    durable_len: u64,
    dirty_pages: BTreeMap<u64, Box<[u8; SIM_PAGE_SIZE]>>,
    dirty_sector_masks: BTreeMap<u64, u8>,
    dirty_len: u64,
    has_dirty_meta: bool,
    open_handles: Weak<()>,
}

impl SimInode {
    fn new(debug_path: PathBuf) -> Self {
        Self {
            debug_path,
            durable_pages: BTreeMap::new(),
            durable_len: 0,
            dirty_pages: BTreeMap::new(),
            dirty_sector_masks: BTreeMap::new(),
            dirty_len: 0,
            has_dirty_meta: false,
            open_handles: Weak::new(),
        }
    }

    fn acquire_handle_token(&mut self) -> Arc<()> {
        if let Some(existing) = self.open_handles.upgrade() {
            existing
        } else {
            let token = Arc::new(());
            self.open_handles = Arc::downgrade(&token);
            token
        }
    }

    fn is_dirty(&self) -> bool {
        !self.dirty_sector_masks.is_empty()
            || !self.dirty_pages.is_empty()
            || self.dirty_len != self.durable_len
            || self.has_dirty_meta
    }

    fn write_bytes(&mut self, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut cursor = offset;
        let mut remaining = data;
        while !remaining.is_empty() {
            let page_idx = cursor / (SIM_PAGE_SIZE as u64);
            let page_off = (cursor % (SIM_PAGE_SIZE as u64)) as usize;
            let chunk_len = remaining.len().min(SIM_PAGE_SIZE - page_off);

            let page = self.dirty_pages.entry(page_idx).or_insert_with(|| {
                self.durable_pages
                    .get(&page_idx)
                    .cloned()
                    .unwrap_or_else(zero_page)
            });
            page[page_off..page_off + chunk_len].copy_from_slice(&remaining[..chunk_len]);

            let first_sector = page_off / SIM_SECTOR_SIZE;
            let last_sector = (page_off + chunk_len - 1) / SIM_SECTOR_SIZE;
            let mask_entry = self.dirty_sector_masks.entry(page_idx).or_insert(0);
            for sector in first_sector..=last_sector {
                *mask_entry |= 1u8 << sector;
            }

            cursor += chunk_len as u64;
            remaining = &remaining[chunk_len..];
        }

        if cursor > self.dirty_len {
            self.dirty_len = cursor;
        }
        self.has_dirty_meta = true;
    }

    fn overlay_zero_and_set_len(&mut self, new_len: u64) {
        self.dirty_pages.clear();
        self.dirty_sector_masks.clear();
        for &page_idx in self.durable_pages.keys() {
            self.dirty_pages.insert(page_idx, zero_page());
            self.dirty_sector_masks.insert(page_idx, 0xFF);
        }
        self.dirty_len = new_len;
        self.has_dirty_meta = true;
    }

    fn read_into(&self, offset: u64, dst: &mut [u8]) -> usize {
        if dst.is_empty() || offset >= self.dirty_len {
            return 0;
        }
        let max_avail = (self.dirty_len - offset) as usize;
        let to_read = dst.len().min(max_avail);
        let mut cursor = offset;
        let mut written = 0usize;

        while written < to_read {
            let page_idx = cursor / (SIM_PAGE_SIZE as u64);
            let page_off = (cursor % (SIM_PAGE_SIZE as u64)) as usize;
            let chunk_len = (to_read - written).min(SIM_PAGE_SIZE - page_off);

            let src_page = self
                .dirty_pages
                .get(&page_idx)
                .or_else(|| self.durable_pages.get(&page_idx));
            match src_page {
                Some(page) => {
                    dst[written..written + chunk_len]
                        .copy_from_slice(&page[page_off..page_off + chunk_len]);
                }
                None => {
                    dst[written..written + chunk_len].fill(0);
                }
            }

            cursor += chunk_len as u64;
            written += chunk_len;
        }

        to_read
    }

    fn materialize_bytes(&self, use_durable: bool) -> Vec<u8> {
        let len = if use_durable {
            self.durable_len
        } else {
            self.dirty_len
        } as usize;
        let mut out = vec![0u8; len];
        let mut cursor = 0u64;
        let mut written = 0usize;

        while written < len {
            let page_idx = cursor / (SIM_PAGE_SIZE as u64);
            let chunk_len = (len - written).min(SIM_PAGE_SIZE);
            let src_page = if use_durable {
                self.durable_pages.get(&page_idx)
            } else {
                self.dirty_pages
                    .get(&page_idx)
                    .or_else(|| self.durable_pages.get(&page_idx))
            };
            if let Some(page) = src_page {
                out[written..written + chunk_len].copy_from_slice(&page[..chunk_len]);
            }
            cursor += chunk_len as u64;
            written += chunk_len;
        }

        out
    }

    fn flush_to_durable(&mut self) {
        let dirty_pages = std::mem::take(&mut self.dirty_pages);
        for (page_idx, page) in dirty_pages {
            self.durable_pages.insert(page_idx, page);
        }
        self.dirty_sector_masks.clear();
        self.durable_len = self.dirty_len;
        self.has_dirty_meta = false;
        self.canonicalize_durable_pages();
    }

    fn canonicalize_durable_pages(&mut self) {
        let durable_len = self.durable_len;
        let last_full_count = durable_len.div_ceil(SIM_PAGE_SIZE as u64);
        self.durable_pages
            .retain(|&page_idx, _| page_idx < last_full_count);

        let tail = (durable_len % (SIM_PAGE_SIZE as u64)) as usize;
        if tail != 0 {
            let last_page_idx = durable_len / (SIM_PAGE_SIZE as u64);
            if let Some(page) = self.durable_pages.get_mut(&last_page_idx) {
                page[tail..].fill(0);
            }
        }

        self.durable_pages.retain(|_, page| !is_page_all_zero(page));
    }

    fn apply_power_loss(&mut self, rng: &mut SimRng, report: &mut PowerLossReport) {
        if !self.is_dirty() {
            return;
        }
        report.dirty_inodes_affected += 1;

        let prev_durable_len = self.durable_len;
        let target_dirty_len = self.dirty_len;
        let mut highest_persisted_end = prev_durable_len;

        let dirty_masks = std::mem::take(&mut self.dirty_sector_masks);
        let mut dirty_pages = std::mem::take(&mut self.dirty_pages);

        for (page_idx, dirty_mask) in dirty_masks {
            let Some(dirty_page) = dirty_pages.remove(&page_idx) else {
                continue;
            };
            if dirty_mask == 0 {
                continue;
            }

            let dirty_count = dirty_mask.count_ones();
            let roll = rng.gen_range_u64(100);

            if dirty_count >= 2 && roll < 40 {
                // 512B sub-sector torn write: persist a strict non-empty proper subset of dirty
                // sectors and leave the remaining dirty sectors with their prior durable bytes.
                let tear_mask = choose_proper_subset_mask(dirty_mask, rng);
                let target = self.durable_pages.entry(page_idx).or_insert_with(zero_page);
                for sector in 0..SIM_SECTORS_PER_PAGE {
                    if (tear_mask & (1u8 << sector)) != 0 {
                        let start = sector * SIM_SECTOR_SIZE;
                        let end = start + SIM_SECTOR_SIZE;
                        target[start..end].copy_from_slice(&dirty_page[start..end]);
                        let abs_end = (page_idx * (SIM_PAGE_SIZE as u64) + end as u64)
                            .min(target_dirty_len.max(prev_durable_len));
                        if abs_end > highest_persisted_end {
                            highest_persisted_end = abs_end;
                        }
                    }
                }
                report.torn_pages += 1;
                report.torn_sectors += (dirty_mask & !tear_mask).count_ones() as usize;
            } else if (dirty_count >= 2 && roll < 75) || (dirty_count == 1 && roll < 50) {
                // Drop the entire dirty 4KB block.
                report.dropped_dirty_pages += 1;
            } else {
                // Persist all dirty sectors in this 4KB block.
                let target = self.durable_pages.entry(page_idx).or_insert_with(zero_page);
                for sector in 0..SIM_SECTORS_PER_PAGE {
                    if (dirty_mask & (1u8 << sector)) != 0 {
                        let start = sector * SIM_SECTOR_SIZE;
                        let end = start + SIM_SECTOR_SIZE;
                        target[start..end].copy_from_slice(&dirty_page[start..end]);
                        let abs_end = (page_idx * (SIM_PAGE_SIZE as u64) + end as u64)
                            .min(target_dirty_len.max(prev_durable_len));
                        if abs_end > highest_persisted_end {
                            highest_persisted_end = abs_end;
                        }
                    }
                }
                report.persisted_dirty_pages += 1;
            }
        }

        // Resolve durable length consistently with persisted sectors/pages.
        if target_dirty_len > prev_durable_len {
            match rng.gen_range_u64(3) {
                0 => {
                    self.durable_len = prev_durable_len;
                    report.length_reverted_inodes += 1;
                }
                1 => {
                    let partial = highest_persisted_end.clamp(prev_durable_len, target_dirty_len);
                    self.durable_len = partial;
                    if partial < target_dirty_len {
                        report.length_reverted_inodes += 1;
                    }
                }
                _ => {
                    self.durable_len = target_dirty_len;
                }
            }
        } else if target_dirty_len < prev_durable_len {
            if rng.gen_range_u64(2) == 0 {
                self.durable_len = prev_durable_len;
                report.length_reverted_inodes += 1;
            } else {
                self.durable_len = target_dirty_len;
            }
        }

        self.canonicalize_durable_pages();
        self.dirty_pages.clear();
        self.dirty_sector_masks.clear();
        self.dirty_len = self.durable_len;
        self.has_dirty_meta = false;
    }
}

struct SimFsState {
    next_inode_id: u64,
    dirs: BTreeMap<PathBuf, SimDir>,
    inodes: BTreeMap<InodeId, SimInode>,
    fault_rules: Vec<SimFaultRule>,
    fault_config: SimFaultConfig,
    fault_rng: SimRng,
    stats: SimStorageStats,
}

impl SimFsState {
    fn new(fault_config: SimFaultConfig) -> Self {
        let mut dirs = BTreeMap::new();
        dirs.insert(PathBuf::from("/"), SimDir::new(true));
        dirs.insert(PathBuf::new(), SimDir::new(true));
        let fault_rng = SimRng::from_seed(fault_config.seed);
        Self {
            next_inode_id: 1,
            dirs,
            inodes: BTreeMap::new(),
            fault_rules: Vec::new(),
            fault_config,
            fault_rng,
            stats: SimStorageStats::default(),
        }
    }

    fn check_fault(
        &mut self,
        op: SimFaultOp,
        path_a: &str,
        path_b: Option<&str>,
    ) -> QuorixResult<()> {
        // 1. Queued targeted rules take precedence over probabilistic config.
        let match_idx = self.fault_rules.iter().position(|rule| {
            if rule.op != op {
                return false;
            }
            if rule.remaining == Some(0) {
                return false;
            }
            match rule.path_contains.as_deref() {
                None => true,
                Some(pat) => path_a.contains(pat) || path_b.is_some_and(|b| b.contains(pat)),
            }
        });

        if let Some(idx) = match_idx {
            let kind = self.fault_rules[idx].kind;
            if let Some(rem) = self.fault_rules[idx].remaining.as_mut() {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.fault_rules.remove(idx);
                }
            }
            self.stats.faults_injected += 1;
            let label = match path_b {
                Some(b) => format!("{path_a} -> {b}"),
                None => path_a.to_owned(),
            };
            return Err(kind.to_error(op, &label));
        }

        // 2. Seeded probabilistic fault injection (parts-per-million, zero floats).
        let (enospc_ppm, eio_ppm) = match op {
            SimFaultOp::ReadAt => (0, self.fault_config.read_eio_ppm),
            SimFaultOp::WriteAt | SimFaultOp::PreallocateZeroed => (
                self.fault_config.write_enospc_ppm,
                self.fault_config.write_eio_ppm,
            ),
            SimFaultOp::Fsync => (0, self.fault_config.fsync_eio_ppm),
            SimFaultOp::FsyncDir => (0, self.fault_config.fsync_dir_eio_ppm),
            SimFaultOp::AtomicRename => (
                self.fault_config.rename_enospc_ppm,
                self.fault_config.rename_eio_ppm,
            ),
        };
        if enospc_ppm == 0 && eio_ppm == 0 {
            return Ok(());
        }

        let roll = self.fault_rng.gen_range_u64(u64::from(PPM_SCALE)) as u32;
        let kind = if roll < enospc_ppm {
            Some(SimFaultKind::NoSpace)
        } else if roll < enospc_ppm.saturating_add(eio_ppm) {
            Some(SimFaultKind::Io)
        } else {
            None
        };
        if let Some(kind) = kind {
            self.stats.faults_injected += 1;
            let label = match path_b {
                Some(b) => format!("{path_a} -> {b}"),
                None => path_a.to_owned(),
            };
            return Err(kind.to_error(op, &label));
        }

        Ok(())
    }

    fn alloc_inode(&mut self, debug_path: PathBuf) -> InodeId {
        let id = InodeId(self.next_inode_id);
        self.next_inode_id = self
            .next_inode_id
            .checked_add(1)
            .expect("SimStorageIo inode counter overflow");
        self.inodes.insert(id, SimInode::new(debug_path));
        id
    }

    fn prune_unreferenced_closed_inodes(&mut self) {
        let mut live = BTreeSet::new();
        for dir in self.dirs.values() {
            for entry in dir
                .durable_entries
                .values()
                .chain(dir.dirty_entries.values())
            {
                if let DirEntry::File(id) = entry {
                    live.insert(*id);
                }
            }
        }
        self.inodes
            .retain(|id, inode| live.contains(id) || inode.open_handles.strong_count() > 0);
    }

    fn collect_snapshot(&self, use_durable: bool) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut out = BTreeMap::new();
        for (dir_path, dir) in &self.dirs {
            if use_durable && !dir.durable {
                continue;
            }
            let entries = if use_durable {
                &dir.durable_entries
            } else {
                &dir.dirty_entries
            };
            for (name, entry) in entries {
                if let DirEntry::File(id) = entry
                    && let Some(inode) = self.inodes.get(id)
                {
                    let full_path = join_dir_entry(dir_path, name);
                    out.insert(full_path, inode.materialize_bytes(use_durable));
                }
            }
        }
        out
    }
}

/// Deterministic 2-layer in-memory [`StorageIo`] implementation for crash-consistency DST.
#[derive(Clone)]
pub struct SimStorageIo {
    state: Arc<Mutex<SimFsState>>,
}

impl Default for SimStorageIo {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SimStorageIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock().expect("sim storage mutex");
        f.debug_struct("SimStorageIo")
            .field("dirs", &state.dirs.len())
            .field("inodes", &state.inodes.len())
            .field("fault_rules", &state.fault_rules.len())
            .field("stats", &state.stats)
            .finish()
    }
}

impl SimStorageIo {
    /// Creates an empty [`SimStorageIo`] with durable root directories and faults disabled.
    #[must_use]
    pub fn new() -> Self {
        Self::with_fault_config(SimFaultConfig::disabled())
    }

    /// Creates an empty [`SimStorageIo`] initialized with a seeded [`SimFaultConfig`].
    #[must_use]
    pub fn with_fault_config(config: SimFaultConfig) -> Self {
        Self {
            state: Arc::new(Mutex::new(SimFsState::new(config))),
        }
    }

    /// Replaces the active probabilistic [`SimFaultConfig`] and re-seeds the fault PRNG.
    pub fn set_fault_config(&self, config: SimFaultConfig) {
        let mut state = self.state.lock().expect("sim storage mutex");
        state.fault_config = config;
        state.fault_rng = SimRng::from_seed(config.seed);
    }

    /// Appends a targeted one-shot, counted, or persistent [`SimFaultRule`].
    pub fn inject_fault(&self, rule: SimFaultRule) {
        let mut state = self.state.lock().expect("sim storage mutex");
        state.fault_rules.push(rule);
    }

    /// Clears all queued [`SimFaultRule`] entries and disables probabilistic fault injection.
    pub fn clear_faults(&self) {
        let mut state = self.state.lock().expect("sim storage mutex");
        state.fault_rules.clear();
        state.fault_config = SimFaultConfig::disabled();
    }

    /// Returns a point-in-time snapshot of I/O and fault counters.
    #[must_use]
    pub fn stats(&self) -> SimStorageStats {
        self.state.lock().expect("sim storage mutex").stats
    }

    /// Creates `dir` and all missing ancestors **durably** (linked in both `dirty_entries` and
    /// `durable_entries`).
    pub fn create_dir_all(&self, dir: &Path) -> QuorixResult<()> {
        let norm = normalize_path(dir);
        if norm.as_os_str().is_empty() || norm == Path::new("/") {
            return Ok(());
        }

        let mut state = self.state.lock().expect("sim storage mutex");
        let mut current = if norm.is_absolute() {
            PathBuf::from("/")
        } else {
            PathBuf::new()
        };

        for component in norm.components() {
            let name = match component {
                Component::RootDir | Component::CurDir => continue,
                Component::Normal(seg) => seg.to_os_string(),
                Component::ParentDir | Component::Prefix(_) => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("unsupported directory component in '{}'", dir.display()),
                    });
                }
            };
            let next = join_dir_entry(&current, &name);

            {
                let parent_dir = state.dirs.get(&current).ok_or_else(|| {
                    not_found_error(format!("parent dir missing for '{}'", next.display()))
                })?;
                if let Some(DirEntry::File(_)) = parent_dir.dirty_entries.get(&name) {
                    return Err(io_error(format!(
                        "cannot create directory '{}': path exists as a file",
                        next.display()
                    )));
                }
                if let Some(DirEntry::File(_)) = parent_dir.durable_entries.get(&name) {
                    return Err(io_error(format!(
                        "cannot create directory '{}': durable path exists as a file",
                        next.display()
                    )));
                }
            }

            let child_dir = state
                .dirs
                .entry(next.clone())
                .or_insert_with(|| SimDir::new(true));
            child_dir.durable = true;

            let parent_dir = state
                .dirs
                .get_mut(&current)
                .expect("parent directory exists");
            parent_dir
                .dirty_entries
                .insert(name.clone(), DirEntry::Dir(next.clone()));
            parent_dir
                .durable_entries
                .insert(name, DirEntry::Dir(next.clone()));
            current = next;
        }

        Ok(())
    }

    /// Creates a single non-durable directory (inserted only in `parent.dirty_entries` until
    /// `fsync_dir` is called on the directory or its parent).
    pub fn create_dir(&self, dir: &Path) -> QuorixResult<()> {
        let (parent, name) = split_parent_and_name(dir)?;
        let mut state = self.state.lock().expect("sim storage mutex");
        let full = join_dir_entry(&parent, &name);
        {
            let parent_dir = state.dirs.get(&parent).ok_or_else(|| {
                not_found_error(format!("no such file or directory: '{}'", parent.display()))
            })?;
            if parent_dir.dirty_entries.contains_key(&name) {
                return Err(io_error(format!(
                    "directory or file already exists: '{}'",
                    full.display()
                )));
            }
        }
        state.dirs.insert(full.clone(), SimDir::new(false));
        state
            .dirs
            .get_mut(&parent)
            .expect("parent dir checked")
            .dirty_entries
            .insert(name, DirEntry::Dir(full));
        Ok(())
    }

    /// Returns a deterministic snapshot of all currently visible (dirty-layer) files and bytes.
    #[must_use]
    pub fn snapshot_files(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        self.state
            .lock()
            .expect("sim storage mutex")
            .collect_snapshot(false)
    }

    /// Returns a deterministic snapshot of all durable-layer files and bytes.
    #[must_use]
    pub fn snapshot_durable_files(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        self.state
            .lock()
            .expect("sim storage mutex")
            .collect_snapshot(true)
    }

    /// Returns `true` if any directory or inode has un-fsynced dirty state.
    #[must_use]
    pub fn has_dirty_state(&self) -> bool {
        let state = self.state.lock().expect("sim storage mutex");
        state
            .dirs
            .values()
            .any(|d| !d.durable || d.dirty_entries != d.durable_entries)
            || state.inodes.values().any(SimInode::is_dirty)
    }

    /// Deterministically simulates an abrupt power loss:
    /// 1. Drops non-durable directories and reverts every surviving directory's `dirty_entries`
    ///    back to `durable_entries`.
    /// 2. Garbage-collects inodes unreachable from any surviving directory's `durable_entries`.
    /// 3. For every surviving dirty inode, randomly drops 4KB blocks, injects 512B sub-sector torn
    ///    writes, or persists dirty blocks, resolves `durable_len`, and resets `dirty = durable`.
    #[must_use]
    pub fn simulate_power_loss(&self, seed: u64) -> PowerLossReport {
        let mut state = self.state.lock().expect("sim storage mutex");
        let mut rng = SimRng::from_seed(seed);
        let mut report = PowerLossReport {
            seed,
            ..PowerLossReport::default()
        };

        // Step A: drop non-durable directories and revert surviving directories.
        state.dirs.retain(|_, dir| dir.durable);
        for dir in state.dirs.values_mut() {
            if dir.dirty_entries != dir.durable_entries {
                report.reverted_dir_entries +=
                    count_dir_entry_diffs(&dir.durable_entries, &dir.dirty_entries);
                dir.dirty_entries = dir.durable_entries.clone();
            }
        }

        // Step B: collect surviving reachable inodes and drop unreachable ones.
        let mut reachable = BTreeSet::new();
        for dir in state.dirs.values() {
            for entry in dir.durable_entries.values() {
                if let DirEntry::File(id) = entry {
                    reachable.insert(*id);
                }
            }
        }
        let before_inodes = state.inodes.len();
        state.inodes.retain(|id, _| reachable.contains(id));
        report.dropped_unlinked_inodes = before_inodes - state.inodes.len();
        report.surviving_inodes = state.inodes.len();

        // Step C: apply block reordering + 512B sub-sector torn writes on surviving dirty inodes.
        for inode in state.inodes.values_mut() {
            inode.apply_power_loss(&mut rng, &mut report);
        }

        state.stats.power_losses += 1;
        report
    }

    fn open_with_flags(&self, path: &Path, flags: OpenFlags) -> QuorixResult<SimFile> {
        if !flags.read && !flags.write {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "OpenFlags must enable read or write for '{}'",
                    path.display()
                ),
            });
        }
        let (parent, name) = split_parent_and_name(path)?;
        let norm_path = join_dir_entry(&parent, &name);

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.opens += 1;

        let existing_entry = state
            .dirs
            .get(&parent)
            .ok_or_else(|| {
                not_found_error(format!("no such file or directory: '{}'", parent.display()))
            })?
            .dirty_entries
            .get(&name)
            .cloned();

        let inode_id = match existing_entry {
            Some(DirEntry::Dir(_)) => {
                return Err(io_error(format!(
                    "is a directory: '{}'",
                    norm_path.display()
                )));
            }
            Some(DirEntry::File(id)) => {
                if flags.create_new {
                    return Err(io_error(format!(
                        "file already exists: '{}'",
                        norm_path.display()
                    )));
                }
                id
            }
            None => {
                if !flags.create && !flags.create_new {
                    return Err(not_found_error(format!(
                        "no such file or directory: '{}'",
                        norm_path.display()
                    )));
                }
                let id = state.alloc_inode(norm_path.clone());
                state
                    .dirs
                    .get_mut(&parent)
                    .expect("parent dir checked")
                    .dirty_entries
                    .insert(name, DirEntry::File(id));
                id
            }
        };

        let inode = state.inodes.get_mut(&inode_id).ok_or_else(|| {
            not_found_error(format!(
                "no such file or directory: '{}'",
                norm_path.display()
            ))
        })?;
        inode.debug_path = norm_path;
        if flags.truncate && flags.write {
            inode.overlay_zero_and_set_len(0);
        }
        let handle_token = inode.acquire_handle_token();

        Ok(SimFile {
            state: Arc::clone(&self.state),
            inode_id,
            readable: flags.read,
            writable: flags.write,
            direct: false,
            _handle_token: handle_token,
        })
    }
}

/// Cloneable file handle issued by [`SimStorageIo`].
#[derive(Clone)]
pub struct SimFile {
    state: Arc<Mutex<SimFsState>>,
    inode_id: InodeId,
    readable: bool,
    writable: bool,
    /// Opened for direct I/O: offsets and lengths have to be whole blocks, as Linux demands it.
    direct: bool,
    _handle_token: Arc<()>,
}

impl fmt::Debug for SimFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SimFile")
            .field("inode_id", &self.inode_id)
            .field("readable", &self.readable)
            .field("writable", &self.writable)
            .finish()
    }
}

impl SimFile {
    fn check_blocks(&self, offset: u64, len: usize) -> QuorixResult<()> {
        let block = crate::aligned_buf::PAGE_SIZE;
        if self.direct && !(offset.is_multiple_of(block as u64) && len.is_multiple_of(block)) {
            return Err(io_error(format!(
                "Invalid argument (os error 22): direct I/O at offset {offset} with length {len}"
            )));
        }
        Ok(())
    }

    /// Returns the stable internal [`InodeId`] backing this file handle.
    #[must_use]
    pub const fn inode_id(&self) -> InodeId {
        self.inode_id
    }
}

impl RandomReadWrite for SimFile {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        mut buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        if len > buf.cap() {
            buf.clear();
            return (
                Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "read len ({len}) exceeds AlignedBuf capacity ({})",
                        buf.cap()
                    ),
                }),
                buf,
            );
        }
        if !self.readable {
            buf.clear();
            return (Err(io_error("file handle was not opened for reading")), buf);
        }
        if let Err(err) = self.check_blocks(offset, len) {
            buf.clear();
            return (Err(err), buf);
        }

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.reads += 1;

        let path_str = match state.inodes.get(&self.inode_id) {
            Some(inode) => inode.debug_path.to_string_lossy().into_owned(),
            None => {
                buf.clear();
                return (
                    Err(io_error("inode no longer exists after power loss")),
                    buf,
                );
            }
        };

        if let Err(err) = state.check_fault(SimFaultOp::ReadAt, &path_str, None) {
            buf.clear();
            return (Err(err), buf);
        }

        if len == 0 {
            buf.clear();
            return (Ok(0), buf);
        }

        let read_len = {
            let inode = state.inodes.get(&self.inode_id).expect("inode checked");
            inode.read_into(offset, &mut buf.as_full_mut_slice()[..len])
        };
        buf.set_len(read_len);
        state.stats.bytes_read += read_len as u64;
        (Ok(read_len), buf)
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        {
            let mut state = self.state.lock().expect("sim storage mutex");
            state.stats.read_batches += 1;
        }
        let mut out = Vec::with_capacity(ops.len());
        for (offset, len, buf) in ops {
            out.push(self.read_at(offset, len, buf).await);
        }
        out
    }

    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        if !self.writable {
            return (Err(io_error("file handle was not opened for writing")), buf);
        }
        if let Err(err) = self.check_blocks(offset, buf.len()) {
            return (Err(err), buf);
        }

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.writes += 1;
        if sync == SyncMode::Dsync {
            state.stats.dsync_writes += 1;
        }

        let path_str = match state.inodes.get(&self.inode_id) {
            Some(inode) => inode.debug_path.to_string_lossy().into_owned(),
            None => {
                return (
                    Err(io_error("inode no longer exists after power loss")),
                    buf,
                );
            }
        };

        if let Err(err) = state.check_fault(SimFaultOp::WriteAt, &path_str, None) {
            return (Err(err), buf);
        }

        let write_len = buf.len();
        if write_len > 0 {
            let inode = state.inodes.get_mut(&self.inode_id).expect("inode checked");
            inode.write_bytes(offset, buf.as_slice());
            state.stats.bytes_written += write_len as u64;
        }

        if sync == SyncMode::Dsync {
            if let Err(err) = state.check_fault(SimFaultOp::Fsync, &path_str, None) {
                return (Err(err), buf);
            }
            let inode = state.inodes.get_mut(&self.inode_id).expect("inode checked");
            inode.flush_to_durable();
        }

        (Ok(write_len), buf)
    }

    async fn fsync(&self) -> QuorixResult<()> {
        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.fsyncs += 1;

        let path_str = state
            .inodes
            .get(&self.inode_id)
            .ok_or_else(|| io_error("inode no longer exists after power loss"))?
            .debug_path
            .to_string_lossy()
            .into_owned();

        state.check_fault(SimFaultOp::Fsync, &path_str, None)?;
        let inode = state.inodes.get_mut(&self.inode_id).expect("inode checked");
        inode.flush_to_durable();
        Ok(())
    }

    async fn len(&self) -> QuorixResult<u64> {
        let state = self.state.lock().expect("sim storage mutex");
        let inode = state
            .inodes
            .get(&self.inode_id)
            .ok_or_else(|| io_error("inode no longer exists after power loss"))?;
        Ok(inode.dirty_len)
    }
}

impl StorageIo for SimStorageIo {
    type File = SimFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let mut file = self.open_with_flags(path, flags)?;
        file.direct = true;
        Ok(file)
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.open_with_flags(path, flags)
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        let (parent, name) = split_parent_and_name(path)?;
        let norm_path = join_dir_entry(&parent, &name);

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.mmaps += 1;

        let entry = state
            .dirs
            .get(&parent)
            .ok_or_else(|| {
                not_found_error(format!(
                    "no such file or directory: '{}'",
                    norm_path.display()
                ))
            })?
            .dirty_entries
            .get(&name)
            .cloned()
            .ok_or_else(|| {
                not_found_error(format!(
                    "no such file or directory: '{}'",
                    norm_path.display()
                ))
            })?;

        let inode_id = match entry {
            DirEntry::File(id) => id,
            DirEntry::Dir(_) => {
                return Err(io_error(format!(
                    "cannot mmap directory '{}'",
                    norm_path.display()
                )));
            }
        };

        let bytes = state
            .inodes
            .get(&inode_id)
            .ok_or_else(|| {
                not_found_error(format!(
                    "no such file or directory: '{}'",
                    norm_path.display()
                ))
            })?
            .materialize_bytes(false);
        Ok(MmapSlice::from_bytes(bytes))
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        if !file.writable {
            return Err(io_error("file handle was not opened for writing"));
        }

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.preallocates += 1;

        let path_str = state
            .inodes
            .get(&file.inode_id)
            .ok_or_else(|| io_error("inode no longer exists after power loss"))?
            .debug_path
            .to_string_lossy()
            .into_owned();

        state.check_fault(SimFaultOp::PreallocateZeroed, &path_str, None)?;
        let inode = state.inodes.get_mut(&file.inode_id).expect("inode checked");
        // Keep preallocate strictly in the dirty layer until explicit fsync().
        inode.overlay_zero_and_set_len(len);
        Ok(())
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        let norm_dir = normalize_path(dir);
        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.fsync_dirs += 1;

        if !state.dirs.contains_key(&norm_dir) {
            return Err(not_found_error(format!(
                "no such file or directory: '{}'",
                dir.display()
            )));
        }

        let dir_str = norm_dir.to_string_lossy().into_owned();
        state.check_fault(SimFaultOp::FsyncDir, &dir_str, None)?;

        {
            let target = state.dirs.get_mut(&norm_dir).expect("dir checked");
            target.durable_entries = target.dirty_entries.clone();
            target.durable = true;
        }

        if let Ok((parent, name)) = split_parent_and_name(&norm_dir)
            && let Some(parent_dir) = state.dirs.get_mut(&parent)
            && let Some(entry @ DirEntry::Dir(_)) = parent_dir.dirty_entries.get(&name).cloned()
        {
            parent_dir.durable_entries.insert(name, entry);
        }

        state.prune_unreferenced_closed_inodes();
        Ok(())
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        let (from_parent, from_name) = split_parent_and_name(from)?;
        let (to_parent, to_name) = split_parent_and_name(to)?;
        let from_norm = join_dir_entry(&from_parent, &from_name);
        let to_norm = join_dir_entry(&to_parent, &to_name);

        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.renames += 1;

        let from_str = from_norm.to_string_lossy().into_owned();
        let to_str = to_norm.to_string_lossy().into_owned();
        state.check_fault(SimFaultOp::AtomicRename, &from_str, Some(&to_str))?;

        let src_entry = state
            .dirs
            .get(&from_parent)
            .ok_or_else(|| {
                not_found_error(format!("no such file or directory: '{}'", from.display()))
            })?
            .dirty_entries
            .get(&from_name)
            .cloned()
            .ok_or_else(|| {
                not_found_error(format!("no such file or directory: '{}'", from.display()))
            })?;

        let inode_id = match src_entry {
            DirEntry::File(id) => id,
            DirEntry::Dir(_) => {
                return Err(io_error(format!(
                    "directory rename not supported: '{}'",
                    from.display()
                )));
            }
        };

        let dst_existing = state
            .dirs
            .get(&to_parent)
            .ok_or_else(|| {
                not_found_error(format!(
                    "no such file or directory: '{}'",
                    to_parent.display()
                ))
            })?
            .dirty_entries
            .get(&to_name)
            .cloned();

        if matches!(dst_existing, Some(DirEntry::Dir(_))) {
            return Err(io_error(format!(
                "cannot overwrite directory '{}'",
                to.display()
            )));
        }

        if from_norm == to_norm {
            return Ok(());
        }

        state
            .dirs
            .get_mut(&from_parent)
            .expect("from_parent checked")
            .dirty_entries
            .remove(&from_name);
        state
            .dirs
            .get_mut(&to_parent)
            .expect("to_parent checked")
            .dirty_entries
            .insert(to_name, DirEntry::File(inode_id));

        if let Some(inode) = state.inodes.get_mut(&inode_id) {
            inode.debug_path = to_norm;
        }
        Ok(())
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        let norm_dir = normalize_path(dir);
        let state = self.state.lock().expect("sim storage mutex");
        let sim_dir = state.dirs.get(&norm_dir).ok_or_else(|| {
            not_found_error(format!("no such file or directory: '{}'", dir.display()))
        })?;
        Ok(sim_dir
            .dirty_entries
            .keys()
            .map(|name| join_dir_entry(&norm_dir, name))
            .collect())
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        let (parent, name) = split_parent_and_name(path)?;
        let mut state = self.state.lock().expect("sim storage mutex");
        state.stats.removes += 1;

        let parent_dir = state.dirs.get_mut(&parent).ok_or_else(|| {
            not_found_error(format!("no such file or directory: '{}'", path.display()))
        })?;

        match parent_dir.dirty_entries.get(&name) {
            Some(DirEntry::Dir(_)) => Err(io_error(format!(
                "cannot remove directory as file: '{}'",
                path.display()
            ))),
            Some(DirEntry::File(_)) => {
                parent_dir.dirty_entries.remove(&name);
                Ok(())
            }
            None => Err(not_found_error(format!(
                "no such file or directory: '{}'",
                path.display()
            ))),
        }
    }
}

fn zero_page() -> Box<[u8; SIM_PAGE_SIZE]> {
    Box::new([0u8; SIM_PAGE_SIZE])
}

fn is_page_all_zero(page: &[u8; SIM_PAGE_SIZE]) -> bool {
    page.as_chunks::<8>()
        .0
        .iter()
        .all(|chunk| *chunk == [0u8; 8])
}

fn choose_proper_subset_mask(dirty_mask: u8, rng: &mut SimRng) -> u8 {
    debug_assert!(dirty_mask.count_ones() >= 2);
    let mut set_bits = [0u8; SIM_SECTORS_PER_PAGE];
    let mut count = 0usize;
    for sector in 0..SIM_SECTORS_PER_PAGE {
        let bit = 1u8 << sector;
        if (dirty_mask & bit) != 0 {
            set_bits[count] = bit;
            count += 1;
        }
    }
    let choices = (1u64 << count) - 2; // excludes empty (0) and full (all bits set)
    let pick = (rng.gen_range_u64(choices) + 1) as u8;
    let mut mask = 0u8;
    for (idx, &bit) in set_bits[..count].iter().enumerate() {
        if (pick & (1u8 << idx)) != 0 {
            mask |= bit;
        }
    }
    mask
}

fn count_dir_entry_diffs(
    durable: &BTreeMap<OsString, DirEntry>,
    dirty: &BTreeMap<OsString, DirEntry>,
) -> usize {
    let mut diffs = 0usize;
    for (k, v) in durable {
        if dirty.get(k) != Some(v) {
            diffs += 1;
        }
    }
    for k in dirty.keys() {
        if !durable.contains_key(k) {
            diffs += 1;
        }
    }
    diffs
}

fn normalize_path(path: &Path) -> PathBuf {
    let is_abs = path.is_absolute();
    let mut segments: Vec<OsString> = Vec::new();

    for component in path.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                let _ = segments.pop();
            }
            Component::Normal(seg) => segments.push(seg.to_os_string()),
            Component::Prefix(prefix) => segments.push(prefix.as_os_str().to_os_string()),
        }
    }

    let mut out = if is_abs {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for seg in segments {
        out.push(seg);
    }
    out
}

fn split_parent_and_name(path: &Path) -> QuorixResult<(PathBuf, OsString)> {
    let norm = normalize_path(path);
    let name =
        norm.file_name()
            .map(OsStr::to_os_string)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("path '{}' has no filename component", path.display()),
            })?;
    let parent = norm.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok((parent, name))
}

fn join_dir_entry(dir: &Path, name: &OsStr) -> PathBuf {
    if dir.as_os_str().is_empty() {
        PathBuf::from(name)
    } else {
        dir.join(name)
    }
}

fn io_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
    }
}

fn not_found_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::aligned_buf::AlignedBufPool;

    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("SimStorageIo futures always complete immediately"),
        }
    }

    #[test]
    fn path_normalization_preserves_abs_and_rel_roots() {
        assert_eq!(normalize_path(Path::new("/")), PathBuf::from("/"));
        assert_eq!(
            normalize_path(Path::new("///a/./b/../c/")),
            PathBuf::from("/a/c")
        );
        assert_eq!(normalize_path(Path::new("")), PathBuf::new());
        assert_eq!(normalize_path(Path::new(".")), PathBuf::new());
        assert_eq!(
            normalize_path(Path::new("shard/./0/wal/")),
            PathBuf::from("shard/0/wal")
        );
        assert_eq!(normalize_path(Path::new("a/b/../c")), PathBuf::from("a/c"));

        let (p, n) = split_parent_and_name(Path::new("/shard/0/file.qseg")).expect("split");
        assert_eq!(p, PathBuf::from("/shard/0"));
        assert_eq!(n, OsString::from("file.qseg"));

        let (rp, rn) = split_parent_and_name(Path::new("file.qseg")).expect("rel split");
        assert_eq!(rp, PathBuf::new());
        assert_eq!(rn, OsString::from("file.qseg"));

        assert!(split_parent_and_name(Path::new("/")).is_err());
    }

    #[test]
    fn directory_durability_create_dir_vs_create_dir_all_and_fsync_dir() {
        let io = SimStorageIo::new();
        let base = Path::new("/shard/0");
        io.create_dir_all(base).expect("create_dir_all");
        let tmp_sub = base.join("unfsynced_sub");
        io.create_dir(&tmp_sub).expect("create_dir");
        let file_in_sub = tmp_sub.join("a.bin");
        let f = block_on(io.open_buffered(&file_in_sub, OpenFlags::create_new())).expect("open");
        block_on(f.fsync()).expect("fsync");
        drop(f);

        assert!(block_on(io.read_dir(&tmp_sub)).is_ok());
        let report = io.simulate_power_loss(42);
        assert_eq!(report.reverted_dir_entries, 1);
        assert_eq!(report.dropped_unlinked_inodes, 1);
        assert!(block_on(io.read_dir(&tmp_sub)).is_err());
        assert!(
            block_on(io.read_dir(base))
                .expect("base survived")
                .is_empty()
        );

        // Now create_dir + fsync_dir persists across power loss.
        io.create_dir(&tmp_sub).expect("recreate");
        block_on(io.fsync_dir(&tmp_sub)).expect("fsync_dir links into parent");
        let report2 = io.simulate_power_loss(43);
        assert_eq!(report2.reverted_dir_entries, 0);
        assert!(block_on(io.read_dir(&tmp_sub)).is_ok());
    }

    #[test]
    fn two_layer_page_overlay_write_truncate_prealloc_and_fsync() {
        let io = SimStorageIo::new();
        let pool = AlignedBufPool::with_capacity(4);
        let dir = Path::new("/data");
        io.create_dir_all(dir).expect("mkdir");
        let path = dir.join("test.bin");

        let file = block_on(io.open_direct(&path, OpenFlags::create_new())).expect("create");
        block_on(io.fsync_dir(dir)).expect("fsync_dir");

        let mut wbuf = pool.acquire(SIM_PAGE_SIZE);
        wbuf.resize(SIM_PAGE_SIZE, 0xAB);
        let (res, _) = block_on(file.write_at(0, wbuf, SyncMode::Dsync));
        assert_eq!(res.expect("dsync write"), SIM_PAGE_SIZE);
        assert_eq!(
            io.snapshot_durable_files()[&path],
            vec![0xAB; SIM_PAGE_SIZE]
        );

        // Un-fsynced preallocate_zeroed overlays zeros on dirty layer only.
        block_on(io.preallocate_zeroed(&file, (SIM_PAGE_SIZE * 2) as u64)).expect("prealloc");
        assert!(io.has_dirty_state());
        assert_eq!(io.snapshot_files()[&path], vec![0u8; SIM_PAGE_SIZE * 2]);
        assert_eq!(
            io.snapshot_durable_files()[&path],
            vec![0xAB; SIM_PAGE_SIZE]
        );

        // Truncate reopen also stays in dirty layer until fsync.
        let truncated =
            block_on(io.open_buffered(&path, OpenFlags::create_truncate())).expect("truncate");
        assert_eq!(block_on(truncated.len()).expect("len"), 0);
        assert_eq!(
            io.snapshot_durable_files()[&path],
            vec![0xAB; SIM_PAGE_SIZE]
        );
        block_on(truncated.fsync()).expect("fsync truncate");
        assert!(io.snapshot_durable_files()[&path].is_empty());
        assert!(!io.has_dirty_state());
    }

    #[test]
    fn file_flag_checks_and_missing_parent_dir_errors() {
        let io = SimStorageIo::new();
        let pool = AlignedBufPool::with_capacity(2);
        let missing = Path::new("/missing/file.bin");
        assert!(block_on(io.open_direct(missing, OpenFlags::create_new())).is_err());

        io.create_dir_all(Path::new("/d")).expect("mkdir");
        let p = Path::new("/d/f.bin");
        let bad_flags = OpenFlags::read_only().with_read(false);
        assert!(matches!(
            block_on(io.open_buffered(p, bad_flags)),
            Err(QuorixError::IllegalArgument { .. })
        ));

        let rw = block_on(io.open_buffered(p, OpenFlags::create_new())).expect("create");
        drop(rw);
        let ro = block_on(io.open_buffered(p, OpenFlags::read_only())).expect("ro");
        let mut buf = pool.acquire(SIM_PAGE_SIZE);
        buf.resize(8, 1);
        let (wres, _) = block_on(ro.write_at(0, buf, SyncMode::None));
        assert!(matches!(wres, Err(QuorixError::Io { .. })));
        assert!(matches!(
            block_on(io.preallocate_zeroed(&ro, 4096)),
            Err(QuorixError::Io { .. })
        ));
    }
}
