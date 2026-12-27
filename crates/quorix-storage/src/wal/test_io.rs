//! Shared in-memory [`StorageIo`] mock for Miri-compatible WAL unit tests.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, QuorixResult};
use tokio::sync::Notify;

use crate::aligned_buf::AlignedBuf;
use crate::mmap_slice::MmapSlice;
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};

/// Recorded storage event emitted by [`MemStorageIo`] for strict durability-order assertions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum IoEvent {
    WriteAt {
        path: PathBuf,
        offset: u64,
        len: usize,
        sync: SyncMode,
    },
    Fsync {
        path: PathBuf,
    },
    PreallocateZeroed {
        path: PathBuf,
        len: u64,
    },
    FsyncDir {
        dir: PathBuf,
    },
    AtomicRename {
        from: PathBuf,
        to: PathBuf,
    },
    RemoveFile {
        path: PathBuf,
    },
}

#[derive(Clone)]
struct WriteGate {
    paused: Arc<Notify>,
    release: Arc<Notify>,
    armed: Arc<Mutex<bool>>,
    entered: Arc<Mutex<bool>>,
}

struct MemFileState {
    path: PathBuf,
    data: Vec<u8>,
}

#[derive(Clone)]
pub(crate) struct MemFile {
    state: Arc<Mutex<MemFileState>>,
    io: Arc<MemIoState>,
}

impl RandomReadWrite for MemFile {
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
                    reason: "read len exceeds buffer capacity".to_owned(),
                }),
                buf,
            );
        }
        let guard = self.state.lock().expect("mem file mutex");
        let start = offset as usize;
        if start >= guard.data.len() {
            buf.clear();
            return (Ok(0), buf);
        }
        let n = len.min(guard.data.len() - start);
        buf.copy_from_slice(&guard.data[start..start + n]);
        (Ok(n), buf)
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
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
        let gate = self.io.take_write_gate();
        if let Some(gate) = gate {
            let release_notified = gate.release.notified();
            tokio::pin!(release_notified);
            release_notified.as_mut().enable();
            *gate.entered.lock().expect("gate entered mutex") = true;
            gate.paused.notify_waiters();
            release_notified.await;
        }

        if let Some(err) = self.io.take_next_write_error() {
            return (Err(err), buf);
        }

        let path = {
            let mut guard = self.state.lock().expect("mem file mutex");
            let start = offset as usize;
            let end = start + buf.len();
            if end > guard.data.len() {
                guard.data.resize(end, 0);
            }
            guard.data[start..end].copy_from_slice(buf.as_slice());
            guard.path.clone()
        };

        self.io.push_event(IoEvent::WriteAt {
            path,
            offset,
            len: buf.len(),
            sync,
        });
        (Ok(buf.len()), buf)
    }

    async fn fsync(&self) -> QuorixResult<()> {
        let path = self.state.lock().expect("mem file mutex").path.clone();
        if let Some(err) = self.io.take_next_file_fsync_error(&path) {
            return Err(err);
        }
        self.io.push_event(IoEvent::Fsync { path });
        Ok(())
    }

    async fn len(&self) -> QuorixResult<u64> {
        let guard = self.state.lock().expect("mem file mutex");
        Ok(guard.data.len() as u64)
    }
}

struct MemIoState {
    files: Mutex<BTreeMap<PathBuf, Arc<Mutex<MemFileState>>>>,
    synced_dirs: Mutex<BTreeSet<PathBuf>>,
    events: Mutex<Vec<IoEvent>>,
    next_write_error: Mutex<Option<QuorixError>>,
    next_prealloc_error: Mutex<Option<QuorixError>>,
    next_fsync_error: Mutex<Option<QuorixError>>,
    next_file_fsync_error: Mutex<Option<(Option<String>, QuorixError)>>,
    next_rename_error: Mutex<Option<QuorixError>>,
    next_remove_error: Mutex<Option<QuorixError>>,
    write_gate: Mutex<Option<WriteGate>>,
}

impl MemIoState {
    fn push_event(&self, event: IoEvent) {
        self.events.lock().expect("events mutex").push(event);
    }

    fn take_next_write_error(&self) -> Option<QuorixError> {
        self.next_write_error
            .lock()
            .expect("write error mutex")
            .take()
    }

    fn take_next_prealloc_error(&self) -> Option<QuorixError> {
        self.next_prealloc_error
            .lock()
            .expect("prealloc error mutex")
            .take()
    }

    fn take_next_file_fsync_error(&self, path: &Path) -> Option<QuorixError> {
        let mut guard = self
            .next_file_fsync_error
            .lock()
            .expect("file fsync error mutex");
        let matches = match guard.as_ref() {
            Some((None, _)) => true,
            Some((Some(suffix), _)) => path.to_string_lossy().ends_with(suffix.as_str()),
            None => false,
        };
        if matches {
            guard.take().map(|(_, err)| err)
        } else {
            None
        }
    }

    fn take_next_rename_error(&self) -> Option<QuorixError> {
        self.next_rename_error
            .lock()
            .expect("rename error mutex")
            .take()
    }

    fn take_write_gate(&self) -> Option<WriteGate> {
        let mut guard = self.write_gate.lock().expect("write gate mutex");
        if let Some(gate) = guard.as_ref()
            && *gate.armed.lock().expect("gate armed mutex")
        {
            *gate.armed.lock().expect("gate armed mutex") = false;
            return guard.take();
        }
        None
    }
}

/// Handle allowing tests to pause the next `write_at` call deterministically until released.
pub(crate) struct WritePauseHandle {
    gate: WriteGate,
}

impl WritePauseHandle {
    pub(crate) async fn wait_paused(&self) {
        let notified = self.gate.paused.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if *self.gate.entered.lock().expect("gate entered mutex") {
            return;
        }
        notified.await;
    }

    pub(crate) fn release(&self) {
        self.gate.release.notify_waiters();
    }
}

pub(crate) struct MemStorageIo {
    state: Arc<MemIoState>,
}

impl Default for MemStorageIo {
    fn default() -> Self {
        Self::new()
    }
}

impl MemStorageIo {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(MemIoState {
                files: Mutex::new(BTreeMap::new()),
                synced_dirs: Mutex::new(BTreeSet::new()),
                events: Mutex::new(Vec::new()),
                next_write_error: Mutex::new(None),
                next_prealloc_error: Mutex::new(None),
                next_fsync_error: Mutex::new(None),
                next_file_fsync_error: Mutex::new(None),
                next_rename_error: Mutex::new(None),
                next_remove_error: Mutex::new(None),
                write_gate: Mutex::new(None),
            }),
        }
    }

    pub(crate) fn take_events(&self) -> Vec<IoEvent> {
        std::mem::take(&mut *self.state.events.lock().expect("events mutex"))
    }

    pub(crate) fn clear_events(&self) {
        self.state.events.lock().expect("events mutex").clear();
    }

    pub(crate) fn file_bytes(&self, path: &Path) -> Option<Vec<u8>> {
        let files = self.state.files.lock().expect("files mutex");
        files
            .get(path)
            .map(|st| st.lock().expect("mem file mutex").data.clone())
    }

    pub(crate) fn seed_file(&self, path: PathBuf, data: Vec<u8>) {
        let mut files = self.state.files.lock().expect("files mutex");
        files.insert(
            path.clone(),
            Arc::new(Mutex::new(MemFileState { path, data })),
        );
    }

    pub(crate) fn fail_next_write(&self, err: QuorixError) {
        *self.state.next_write_error.lock().expect("write err") = Some(err);
    }

    pub(crate) fn fail_next_preallocate(&self, err: QuorixError) {
        *self.state.next_prealloc_error.lock().expect("prealloc err") = Some(err);
    }

    pub(crate) fn fail_next_file_fsync(&self, path_suffix: Option<&str>, err: QuorixError) {
        *self
            .state
            .next_file_fsync_error
            .lock()
            .expect("file fsync err") = Some((path_suffix.map(str::to_owned), err));
    }

    pub(crate) fn fail_next_rename(&self, err: QuorixError) {
        *self.state.next_rename_error.lock().expect("rename err") = Some(err);
    }

    pub(crate) fn fail_next_fsync_dir(&self, err: QuorixError) {
        *self.state.next_fsync_error.lock().expect("fsync dir err") = Some(err);
    }

    pub(crate) fn fail_next_remove_file(&self, err: QuorixError) {
        *self.state.next_remove_error.lock().expect("remove err") = Some(err);
    }

    pub(crate) fn mutate_file_bytes(&self, path: &Path, f: impl FnOnce(&mut Vec<u8>)) -> bool {
        let files = self.state.files.lock().expect("files mutex");
        let Some(state) = files.get(path) else {
            return false;
        };
        let mut guard = state.lock().expect("mem file mutex");
        f(&mut guard.data);
        true
    }

    pub(crate) fn remove_file_silent(&self, path: &Path) -> bool {
        let mut files = self.state.files.lock().expect("files mutex");
        files.remove(path).is_some()
    }

    pub(crate) fn arm_next_write_pause(&self) -> WritePauseHandle {
        let gate = WriteGate {
            paused: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            armed: Arc::new(Mutex::new(true)),
            entered: Arc::new(Mutex::new(false)),
        };
        *self.state.write_gate.lock().expect("write gate mutex") = Some(gate.clone());
        WritePauseHandle { gate }
    }

    fn open_with_flags(&self, path: &Path, flags: OpenFlags) -> QuorixResult<MemFile> {
        let mut map = self.state.files.lock().expect("files mutex");
        if flags.create_new && map.contains_key(path) {
            return Err(QuorixError::Io {
                reason: format!("file already exists: {}", path.display()),
                caused_by: None,
            });
        }
        if let Some(existing) = map.get(path) {
            if flags.truncate && flags.write {
                existing.lock().expect("mem file mutex").data.clear();
            }
            return Ok(MemFile {
                state: Arc::clone(existing),
                io: Arc::clone(&self.state),
            });
        }
        if flags.create || flags.create_new {
            let file_state = Arc::new(Mutex::new(MemFileState {
                path: path.to_path_buf(),
                data: Vec::new(),
            }));
            map.insert(path.to_path_buf(), Arc::clone(&file_state));
            return Ok(MemFile {
                state: file_state,
                io: Arc::clone(&self.state),
            });
        }
        Err(QuorixError::Io {
            reason: format!("file not found: {}", path.display()),
            caused_by: None,
        })
    }
}

impl StorageIo for MemStorageIo {
    type File = MemFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.open_with_flags(path, flags)
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.open_with_flags(path, flags)
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        let map = self.state.files.lock().expect("files mutex");
        let file = map.get(path).ok_or_else(|| QuorixError::Io {
            reason: format!("missing file for mmap: {}", path.display()),
            caused_by: None,
        })?;
        let bytes = file.lock().expect("mem file mutex").data.clone();
        Ok(MmapSlice::from_bytes(bytes))
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        if let Some(err) = self.state.take_next_prealloc_error() {
            return Err(err);
        }
        let path = {
            let mut guard = file.state.lock().expect("mem file mutex");
            guard.data.resize(len as usize, 0);
            guard.path.clone()
        };
        self.state
            .push_event(IoEvent::PreallocateZeroed { path, len });
        Ok(())
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        if let Some(err) = self
            .state
            .next_fsync_error
            .lock()
            .expect("fsync err mutex")
            .take()
        {
            return Err(err);
        }
        self.state
            .synced_dirs
            .lock()
            .expect("synced dirs")
            .insert(dir.to_path_buf());
        self.state.push_event(IoEvent::FsyncDir {
            dir: dir.to_path_buf(),
        });
        Ok(())
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        if let Some(err) = self.state.take_next_rename_error() {
            return Err(err);
        }
        let mut map = self.state.files.lock().expect("files mutex");
        let file = map.remove(from).ok_or_else(|| QuorixError::Io {
            reason: format!("rename source missing: {}", from.display()),
            caused_by: None,
        })?;
        file.lock().expect("mem file mutex").path = to.to_path_buf();
        map.insert(to.to_path_buf(), file);
        drop(map);
        self.state.push_event(IoEvent::AtomicRename {
            from: from.to_path_buf(),
            to: to.to_path_buf(),
        });
        Ok(())
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        let map = self.state.files.lock().expect("files mutex");
        Ok(map
            .keys()
            .filter(|p| p.parent() == Some(dir))
            .cloned()
            .collect())
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        if let Some(err) = self
            .state
            .next_remove_error
            .lock()
            .expect("remove err mutex")
            .take()
        {
            return Err(err);
        }
        let mut map = self.state.files.lock().expect("files mutex");
        map.remove(path).ok_or_else(|| QuorixError::Io {
            reason: format!("remove target missing: {}", path.display()),
            caused_by: None,
        })?;
        drop(map);
        self.state.push_event(IoEvent::RemoveFile {
            path: path.to_path_buf(),
        });
        Ok(())
    }
}
