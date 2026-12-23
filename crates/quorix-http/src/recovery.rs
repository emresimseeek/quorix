//! Recovery of a whole index copy: the files of a commit that a source node pins and serves, the
//! target that receives them, and the data a restart or a finished recovery hands to the engine.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use hyper::body::Bytes;
use quorix_common::{IndexUuid, QuorixError, QuorixResult, ReplicationFault, SegmentUlid};
use quorix_index::LiveDocs;

use crate::SingleNodeEngine;
use crate::engine::RecoveryStage;
use crate::replication::ReplicatedOp;

/// Operations that a copy in recovery keeps for itself while its files are transferred.
pub const MAX_RECOVERY_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// Largest piece that [`RecoverySource::read`] returns at once.
pub const MAX_RECOVERY_READ_BYTES: usize = 64 * 1024 * 1024;

/// A file of a commit. `xxh3` is the XXH3-128 of the whole file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryFile {
    /// Name in the shard directory.
    pub name: String,
    /// Length in bytes.
    pub len: u64,
    /// XXH3-128 of the file content.
    pub xxh3: u128,
}

/// The files of one commit, kept against merge and deletion until the value is dropped.
pub trait CommitPin: Send + Sync {
    /// Content of the `commit_<gen>.qmeta` file.
    fn commit(&self) -> &Bytes;
    /// Highest sequence number the commit covers (`-1` for none).
    fn committed_seq_no(&self) -> i64;
    /// The files the commit references.
    fn files(&self) -> &[RecoveryFile];
    /// Reads a piece of one of [`Self::files`]; fails for any other name or past its end.
    fn read(&self, name: &str, offset: u64, len: usize) -> QuorixResult<Bytes>;
}

/// The pinned commit of a copy that serves a recovery, with the checkpoints at that moment.
pub struct RecoverySource {
    pin: Box<dyn CommitPin>,
    /// Content of the commit file.
    pub commit: Bytes,
    /// The files of the commit.
    pub files: Vec<RecoveryFile>,
    /// Highest sequence number the commit covers; the operations above it are not in the files.
    pub committed_seq_no: i64,
    /// Highest sequence number of the copy.
    pub max_seq_no: i64,
    /// Local checkpoint of the copy.
    pub local_checkpoint: i64,
    /// Primary term of the copy.
    pub primary_term: u64,
}

impl RecoverySource {
    pub(crate) fn new(
        pin: Box<dyn CommitPin>,
        max_seq_no: i64,
        local_checkpoint: i64,
        primary_term: u64,
    ) -> Self {
        Self {
            commit: pin.commit().clone(),
            files: pin.files().to_vec(),
            committed_seq_no: pin.committed_seq_no(),
            pin,
            max_seq_no,
            local_checkpoint,
            primary_term,
        }
    }

    /// Reads at most `len` bytes of file `name` from `offset` (fewer at the end of the file).
    pub fn read(&self, name: &str, offset: u64, len: usize) -> QuorixResult<Bytes> {
        self.pin
            .read(name, offset, len.min(MAX_RECOVERY_READ_BYTES))
    }
}

/// The new directory of a copy that is recovered. It is a different place than the live
/// directory, so a crash or a failed transfer leaves the old copy as it was.
pub trait RecoveryStore: Send {
    /// Files of the commit of the copy that exists now, which the transfer may leave out.
    fn existing_files(&self) -> QuorixResult<Vec<RecoveryFile>>;
    /// Writes a piece of a file of the new copy.
    fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> QuorixResult<()>;
    /// Checks lengths and hashes of `files` (files that were not written must be reusable
    /// files of the existing copy), writes the commit, and makes the new directory durable and
    /// complete. The live directory is replaced by [`crate::NodePersistence::install_recovered`].
    fn seal(&mut self, commit: &[u8], files: &[RecoveryFile]) -> QuorixResult<()>;
    /// Like [`Self::seal`] for the files of another index (a restored snapshot): the commit is
    /// bound to this copy before it is written. The files are checked the same way.
    fn seal_restored(&mut self, _commit: &[u8], _files: &[RecoveryFile]) -> QuorixResult<()> {
        Err(QuorixError::IllegalState {
            reason: "this store cannot take the files of another index".to_owned(),
        })
    }
}

/// Recovered on-disk state of an index copy.
#[derive(Debug)]
pub struct RecoveredIndexData {
    /// Index name.
    pub name: String,
    /// Index UUID.
    pub uuid: IndexUuid,
    /// Shard directory chosen via `path.data` striping.
    pub shard_dir: PathBuf,
    /// Flushed `.qseg` segments `(ulid, path, byte_len, file_xxh3_128)` for zero-copy mmap recovery.
    pub segment_paths: Vec<(SegmentUlid, PathBuf, u64, u128)>,
    /// Live docs (`.del` files) that the latest commit references, by segment. Every file was
    /// read and validated (checksum, segment, document count, generation).
    pub live_docs: BTreeMap<SegmentUlid, LiveDocs>,
    /// Highest `max_seq_no` committed in the latest `commit_<gen>.qmeta` (`-1` when none).
    pub committed_max_seq_no: i64,
    /// Primary term of the latest commit (`1` when there is none).
    pub primary_term: u64,
    /// Global checkpoint of the latest commit of a replicated index.
    pub global_checkpoint: Option<i64>,
    /// WAL records in log order: the ones above the commit, which are replayed, and, for a
    /// replicated index, the ones above its global checkpoint, which are kept for the copies.
    pub wal_records: Vec<ReplicatedOp>,
}

/// Receives the files of a copy that is recovered. While it exists the copy is not searched,
/// and the operations that reach the copy are kept by [`Self::buffer_ops`]. Dropping it before
/// [`Self::finish`] succeeded abandons the new directory and brings the old copy back.
pub struct RecoveryTarget {
    engine: Arc<SingleNodeEngine>,
    name: String,
    uuid: IndexUuid,
    store: Option<Box<dyn RecoveryStore>>,
    stage: RecoveryStage,
    refresh: bool,
}

impl RecoveryTarget {
    pub(crate) fn new(
        engine: Arc<SingleNodeEngine>,
        name: String,
        uuid: IndexUuid,
        store: Box<dyn RecoveryStore>,
    ) -> Self {
        Self {
            engine,
            name,
            uuid,
            store: Some(store),
            stage: RecoveryStage::Receiving,
            refresh: false,
        }
    }

    fn store(&mut self) -> QuorixResult<&mut dyn RecoveryStore> {
        match self.store.as_mut() {
            Some(store) if self.stage == RecoveryStage::Receiving => Ok(store.as_mut()),
            _ => Err(QuorixError::IllegalState {
                reason: "the files of this recovery are sealed already".to_owned(),
            }),
        }
    }

    /// Files of the copy that exists now (name, length, hash); the source need not send them.
    pub fn existing_files(&mut self) -> QuorixResult<Vec<RecoveryFile>> {
        self.store()?.existing_files()
    }

    /// Writes a piece of a file.
    pub fn write(&mut self, name: &str, offset: u64, data: &[u8]) -> QuorixResult<()> {
        self.store()?.write(name, offset, data)
    }

    /// Keeps operations that reached this copy while it is recovered; [`Self::finish`] applies
    /// them. Fails when more than [`MAX_RECOVERY_BUFFER_BYTES`] would be kept: the recovery
    /// then has to start again.
    pub fn buffer_ops(&self, ops: Vec<ReplicatedOp>) -> QuorixResult<()> {
        let term = ops.iter().map(|op| op.primary_term).max().unwrap_or(0);
        self.engine
            .buffer_recovery_ops(&self.uuid, term, ops, false)
    }

    /// Checks and seals the files, replaces the old copy, opens the index and applies the
    /// buffered operations. When an error is returned after the files were installed (a field
    /// that the mapping lacks, for example), calling it again continues with the buffered
    /// operations; `commit` and `files` are then not used.
    pub fn finish(&mut self, commit: &[u8], files: &[RecoveryFile]) -> QuorixResult<()> {
        self.finish_with(commit, files, false)
    }

    /// Like [`Self::finish`] for the files of another index: a restored snapshot. The commit is
    /// bound to this copy.
    pub fn finish_restored(&mut self, commit: &[u8], files: &[RecoveryFile]) -> QuorixResult<()> {
        self.finish_with(commit, files, true)
    }

    fn finish_with(
        &mut self,
        commit: &[u8],
        files: &[RecoveryFile],
        restored: bool,
    ) -> QuorixResult<()> {
        if self.stage == RecoveryStage::Receiving {
            self.engine.check_recovery_buffer(&self.uuid)?;
            if restored {
                self.store()?.seal_restored(commit, files)?;
            } else {
                self.store()?.seal(commit, files)?;
            }
            self.stage = RecoveryStage::Sealed;
        }
        if self.stage == RecoveryStage::Sealed {
            self.engine.install_recovered_copy(&self.name, &self.uuid)?;
            // The new directory is the live one now; nothing is left for the store to clean.
            self.store = None;
            self.stage = RecoveryStage::Open;
        }
        self.engine
            .drain_recovery_buffer(&self.name, &self.uuid, &mut self.refresh)?;
        self.stage = RecoveryStage::Done;
        Ok(())
    }
}

impl Drop for RecoveryTarget {
    fn drop(&mut self) {
        match self.stage {
            RecoveryStage::Done => {}
            // The files are in place: the engine keeps the new copy and drops what was buffered.
            RecoveryStage::Open => self.engine.abandon_recovery(&self.uuid, false),
            RecoveryStage::Receiving | RecoveryStage::Sealed => {
                // The store removes the new directory when it goes.
                self.store = None;
                self.engine.abandon_recovery(&self.uuid, true);
            }
        }
    }
}

pub(crate) fn buffer_full_error(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::RecoveryBufferFull,
        reason: format!(
            "the copy of [{index}] that is recovered holds more than {MAX_RECOVERY_BUFFER_BYTES} bytes of operations"
        ),
    }
}
