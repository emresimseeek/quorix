//! Crash-safe OpenRaft [`RaftLogStorage`] and [`RaftLogReader`] backed strictly by [`StorageIo`].
//!
//! Durability invariants:
//! - `vote.bin`: written atomically via `vote.bin.tmp` -> `fsync(file)` -> `atomic_rename` ->
//!   `fsync_dir(dir)` before `save_vote` returns.
//! - `committed.bin` & `purged.bin`: same atomic temp-file + `fsync` + rename + `fsync_dir` flow.
//! - `raft_log.bin`: append-only framed Protobuf log with `QLOG` magic, length prefix, and
//!   64-bit XXH3 checksum per entry. `append` flushes with `fsync(file)` (and `fsync_dir` when
//!   creating the log file) strictly before invoking `callback.io_completed(Ok(()))`.
//! - `purge` persists `purged.bin` **before** compacting `raft_log.bin` so a crash between the
//!   two never creates a hole in the log.
//! - `truncate_after` rewrites the remaining valid prefix atomically via `raft_log.bin.tmp`.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::io;
use std::ops::RangeBounds;
use std::path::PathBuf;
use std::sync::Arc;

use openraft::OptionalSend;
use openraft::storage::{IOFlushed, LogState, RaftLogReader, RaftLogStorage};
use openraft::type_config::alias::{EntryOf, LeaderIdOf, LogIdOf, VoteOf};
use openraft::vote::RaftLeaderId;
use prost::Message;
use quorix_storage::{OpenFlags, RandomReadWrite, StorageIo};
use tokio::sync::Mutex;
use xxhash_rust::xxh3::xxh3_64;

use crate::codec::{
    decode_envelope, encode_envelope, file_exists, read_optional_file, to_io_error, write_all_at,
    write_atomic_file,
};
use crate::types::QuorixRaftTypeConfig;

type QEntry = EntryOf<QuorixRaftTypeConfig>;
type QLeaderId = LeaderIdOf<QuorixRaftTypeConfig>;
type QLogId = LogIdOf<QuorixRaftTypeConfig>;
type QVote = VoteOf<QuorixRaftTypeConfig>;

/// File name for durable Raft vote state.
pub const VOTE_FILENAME: &str = "vote.bin";
const VOTE_TMP_FILENAME: &str = "vote.bin.tmp";
const VOTE_MAGIC: [u8; 4] = *b"QVOT";

/// File name for durable committed log pointer.
pub const COMMITTED_FILENAME: &str = "committed.bin";
const COMMITTED_TMP_FILENAME: &str = "committed.bin.tmp";
const COMMITTED_MAGIC: [u8; 4] = *b"QCMT";

/// File name for durable last-purged log pointer.
pub const PURGED_FILENAME: &str = "purged.bin";
const PURGED_TMP_FILENAME: &str = "purged.bin.tmp";
const PURGED_MAGIC: [u8; 4] = *b"QPRG";

/// File name for durable framed Raft log.
pub const LOG_FILENAME: &str = "raft_log.bin";
const LOG_TMP_FILENAME: &str = "raft_log.bin.tmp";
const LOG_FRAME_MAGIC: [u8; 4] = *b"QLOG";
const LOG_FRAME_HEADER_LEN: usize = 8;
const LOG_FRAME_TRAILER_LEN: usize = 8;

/// Protobuf wire format for a Raft `Vote`.
#[derive(Clone, PartialEq, Eq, Message)]
struct VoteProto {
    #[prost(uint64, tag = "1")]
    term: u64,
    #[prost(uint64, tag = "2")]
    node_id: u64,
    #[prost(bool, tag = "3")]
    committed: bool,
}

/// Protobuf wire format for an optional Raft `LogId`.
#[derive(Clone, PartialEq, Eq, Message)]
struct OptionalLogIdProto {
    #[prost(bool, tag = "1")]
    present: bool,
    #[prost(uint64, tag = "2")]
    term: u64,
    #[prost(uint64, tag = "3")]
    node_id: u64,
    #[prost(uint64, tag = "4")]
    index: u64,
}

/// Protobuf wire format for one Raft log entry.
#[derive(Clone, PartialEq, Eq, Message)]
struct LogEntryProto {
    #[prost(uint64, tag = "1")]
    term: u64,
    #[prost(uint64, tag = "2")]
    leader_node_id: u64,
    #[prost(uint64, tag = "3")]
    index: u64,
    /// JSON-encoded `openraft::EntryPayload` for lossless round-trip across OpenRaft versions.
    #[prost(bytes = "vec", tag = "4")]
    payload_json: Vec<u8>,
}

/// Diagnostic summary produced by [`inspect_log_file`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LogScanReport {
    /// Number of valid, checksum-verified log entries decoded.
    pub valid_entries: usize,
    /// Number of trailing bytes ignored/truncated after the last valid frame.
    pub torn_tail_bytes: usize,
    /// Byte offset where a checksum mismatch occurred, if any.
    pub checksum_mismatch_offset: Option<u64>,
}

fn encode_vote(vote: &QVote) -> io::Result<Vec<u8>> {
    let msg = VoteProto {
        term: vote.leader_id.term,
        node_id: vote.leader_id.node_id,
        committed: vote.committed,
    };
    encode_envelope(&VOTE_MAGIC, &msg.encode_to_vec())
}

fn decode_vote(bytes: &[u8]) -> io::Result<QVote> {
    let payload = decode_envelope(&VOTE_MAGIC, bytes)?;
    let msg = VoteProto::decode(payload.as_slice()).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid vote protobuf: {err}"),
        )
    })?;
    if msg.committed {
        Ok(QVote::new_committed(msg.term, msg.node_id))
    } else {
        Ok(QVote::new(msg.term, msg.node_id))
    }
}

fn encode_optional_log_id(magic: &[u8; 4], log_id: &Option<QLogId>) -> io::Result<Vec<u8>> {
    let msg = match log_id {
        Some(id) => OptionalLogIdProto {
            present: true,
            term: id.leader_id.term,
            node_id: id.leader_id.node_id,
            index: id.index,
        },
        None => OptionalLogIdProto {
            present: false,
            term: 0,
            node_id: 0,
            index: 0,
        },
    };
    encode_envelope(magic, &msg.encode_to_vec())
}

fn decode_optional_log_id(magic: &[u8; 4], bytes: &[u8]) -> io::Result<Option<QLogId>> {
    let payload = decode_envelope(magic, bytes)?;
    let msg = OptionalLogIdProto::decode(payload.as_slice()).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid log_id protobuf: {err}"),
        )
    })?;
    if msg.present {
        Ok(Some(QLogId::new(
            QLeaderId::new(msg.term, msg.node_id).to_committed(),
            msg.index,
        )))
    } else {
        Ok(None)
    }
}

fn encode_log_frame(entry: &QEntry) -> io::Result<Vec<u8>> {
    let payload_json = serde_json::to_vec(&entry.payload).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to serialize entry payload: {err}"),
        )
    })?;
    let proto = LogEntryProto {
        term: entry.log_id.leader_id.term,
        leader_node_id: entry.log_id.leader_id.node_id,
        index: entry.log_id.index,
        payload_json,
    };
    let payload = proto.encode_to_vec();
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("log entry frame too large: {} bytes", payload.len()),
        )
    })?;
    let mut frame =
        Vec::with_capacity(LOG_FRAME_HEADER_LEN + payload.len() + LOG_FRAME_TRAILER_LEN);
    frame.extend_from_slice(&LOG_FRAME_MAGIC);
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(&payload);
    let checksum = xxh3_64(&frame);
    frame.extend_from_slice(&checksum.to_le_bytes());
    Ok(frame)
}

fn scan_log_bytes(bytes: &[u8]) -> (Vec<QEntry>, usize, LogScanReport) {
    let mut entries = Vec::new();
    let mut offset = 0usize;
    let mut report = LogScanReport::default();

    while offset < bytes.len() {
        let remaining = bytes.len() - offset;
        if remaining < LOG_FRAME_HEADER_LEN + LOG_FRAME_TRAILER_LEN {
            report.torn_tail_bytes = remaining;
            break;
        }
        if bytes[offset..offset + 4] != LOG_FRAME_MAGIC {
            report.torn_tail_bytes = remaining;
            break;
        }
        let payload_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(frame_len) = LOG_FRAME_HEADER_LEN
            .checked_add(payload_len)
            .and_then(|n| n.checked_add(LOG_FRAME_TRAILER_LEN))
        else {
            report.torn_tail_bytes = remaining;
            break;
        };
        if frame_len > remaining {
            report.torn_tail_bytes = remaining;
            break;
        }

        let payload_start = offset + LOG_FRAME_HEADER_LEN;
        let checksum_start = payload_start + payload_len;
        let expected_checksum = u64::from_le_bytes(
            bytes[checksum_start..checksum_start + LOG_FRAME_TRAILER_LEN]
                .try_into()
                .expect("trailer slice length is 8"),
        );
        let actual_checksum = xxh3_64(&bytes[offset..checksum_start]);
        if actual_checksum != expected_checksum {
            report.checksum_mismatch_offset = Some(offset as u64);
            report.torn_tail_bytes = remaining;
            break;
        }

        let Ok(proto) = LogEntryProto::decode(&bytes[payload_start..checksum_start]) else {
            report.checksum_mismatch_offset = Some(offset as u64);
            report.torn_tail_bytes = remaining;
            break;
        };
        let Ok(payload) = serde_json::from_slice(&proto.payload_json) else {
            report.checksum_mismatch_offset = Some(offset as u64);
            report.torn_tail_bytes = remaining;
            break;
        };

        entries.push(QEntry {
            log_id: QLogId::new(
                QLeaderId::new(proto.term, proto.leader_node_id).to_committed(),
                proto.index,
            ),
            payload,
        });
        offset += frame_len;
        report.valid_entries += 1;
    }

    (entries, offset, report)
}

/// Inspects `raft_log.bin` inside `dir` and verifies every frame checksum without mutating disk.
pub async fn inspect_log_file<S: StorageIo>(
    storage: &S,
    dir: &std::path::Path,
) -> io::Result<LogScanReport> {
    let Some(bytes) = read_optional_file(storage, dir, LOG_FILENAME).await? else {
        return Ok(LogScanReport::default());
    };
    let (_entries, _valid_end, report) = scan_log_bytes(&bytes);
    Ok(report)
}

struct LogStorageInner<S: StorageIo> {
    storage: Arc<S>,
    dir: PathBuf,
    vote: Option<QVote>,
    committed: Option<QLogId>,
    last_purged_log_id: Option<QLogId>,
    entries: BTreeMap<u64, QEntry>,
    log_end_offset: u64,
    log_file_exists: bool,
    last_recovery_torn_bytes: usize,
}

impl<S: StorageIo> LogStorageInner<S> {
    async fn rewrite_log_atomically(&mut self) -> io::Result<()> {
        let mut raw = Vec::new();
        for entry in self.entries.values() {
            let frame = encode_log_frame(entry)?;
            raw.extend_from_slice(&frame);
        }
        write_atomic_file(
            self.storage.as_ref(),
            &self.dir,
            LOG_FILENAME,
            LOG_TMP_FILENAME,
            &raw,
        )
        .await?;
        self.log_end_offset = raw.len() as u64;
        self.log_file_exists = true;
        Ok(())
    }

    fn read_entries_range<RB>(&self, range: RB) -> Vec<QEntry>
    where
        RB: RangeBounds<u64> + Clone + Debug + OptionalSend,
    {
        self.entries
            .range(range)
            .map(|(_, entry)| entry.clone())
            .collect()
    }
}

/// Crash-safe [`RaftLogStorage`] implementation backed by [`StorageIo`].
pub struct QuorixRaftLogStorage<S: StorageIo> {
    inner: Arc<Mutex<LogStorageInner<S>>>,
}

impl<S: StorageIo> Clone for QuorixRaftLogStorage<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<S: StorageIo> QuorixRaftLogStorage<S> {
    /// Opens or recovers Raft log storage in `dir` using `storage`.
    ///
    /// Rejects corrupted `vote.bin`, `committed.bin`, or `purged.bin` files with
    /// [`io::ErrorKind::InvalidData`]. Truncates any torn/unflushed tail frames in
    /// `raft_log.bin` atomically while preserving every checksum-verified entry above
    /// `last_purged_log_id`.
    pub async fn open(storage: Arc<S>, dir: PathBuf) -> io::Result<Self> {
        let vote = match read_optional_file(storage.as_ref(), &dir, VOTE_FILENAME).await? {
            Some(bytes) => Some(decode_vote(&bytes)?),
            None => None,
        };
        let committed = match read_optional_file(storage.as_ref(), &dir, COMMITTED_FILENAME).await?
        {
            Some(bytes) => decode_optional_log_id(&COMMITTED_MAGIC, &bytes)?,
            None => None,
        };
        let last_purged_log_id =
            match read_optional_file(storage.as_ref(), &dir, PURGED_FILENAME).await? {
                Some(bytes) => decode_optional_log_id(&PURGED_MAGIC, &bytes)?,
                None => None,
            };

        let log_file_exists = file_exists(storage.as_ref(), &dir, LOG_FILENAME).await?;
        let mut entries = BTreeMap::new();
        let mut log_end_offset = 0u64;
        let mut needs_rewrite = false;
        let mut last_recovery_torn_bytes = 0usize;

        if log_file_exists {
            let raw = read_optional_file(storage.as_ref(), &dir, LOG_FILENAME)
                .await?
                .unwrap_or_default();
            let (decoded, valid_end, report) = scan_log_bytes(&raw);
            last_recovery_torn_bytes = report.torn_tail_bytes;
            if report.torn_tail_bytes > 0 {
                needs_rewrite = true;
            }
            for entry in decoded {
                let idx = entry.log_id.index;
                if let Some(purged) = last_purged_log_id
                    && idx <= purged.index
                {
                    needs_rewrite = true;
                    continue;
                }
                entries.insert(idx, entry);
            }
            log_end_offset = valid_end as u64;
        }

        let mut inner = LogStorageInner {
            storage,
            dir,
            vote,
            committed,
            last_purged_log_id,
            entries,
            log_end_offset,
            log_file_exists,
            last_recovery_torn_bytes,
        };

        if needs_rewrite {
            inner.rewrite_log_atomically().await?;
        }

        Ok(Self {
            inner: Arc::new(Mutex::new(inner)),
        })
    }

    /// Returns the number of torn tail bytes truncated during the most recent [`Self::open`].
    pub async fn last_recovery_torn_bytes(&self) -> usize {
        self.inner.lock().await.last_recovery_torn_bytes
    }
}

/// Read-only log reader sharing synchronized state with [`QuorixRaftLogStorage`].
pub struct QuorixRaftLogReader<S: StorageIo> {
    inner: Arc<Mutex<LogStorageInner<S>>>,
}

impl<S: StorageIo> Clone for QuorixRaftLogReader<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<S: StorageIo> RaftLogReader<QuorixRaftTypeConfig> for QuorixRaftLogReader<S> {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + Debug + OptionalSend>(
        &mut self,
        range: RB,
    ) -> Result<Vec<QEntry>, io::Error> {
        let guard = self.inner.lock().await;
        Ok(guard.read_entries_range(range))
    }

    async fn read_vote(&mut self) -> Result<Option<QVote>, io::Error> {
        let guard = self.inner.lock().await;
        Ok(guard.vote)
    }
}

impl<S: StorageIo> RaftLogStorage<QuorixRaftTypeConfig> for QuorixRaftLogStorage<S> {
    type LogReader = QuorixRaftLogReader<S>;

    async fn get_log_state(&mut self) -> Result<LogState<QuorixRaftTypeConfig>, io::Error> {
        let guard = self.inner.lock().await;
        let last_purged_log_id = guard.last_purged_log_id;
        let last_log_id = guard
            .entries
            .last_key_value()
            .map(|(_, entry)| entry.log_id)
            .or(last_purged_log_id);
        Ok(LogState {
            last_purged_log_id,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        QuorixRaftLogReader {
            inner: Arc::clone(&self.inner),
        }
    }

    async fn save_vote(&mut self, vote: &QVote) -> Result<(), io::Error> {
        let mut guard = self.inner.lock().await;
        let encoded = encode_vote(vote)?;
        write_atomic_file(
            guard.storage.as_ref(),
            &guard.dir,
            VOTE_FILENAME,
            VOTE_TMP_FILENAME,
            &encoded,
        )
        .await?;
        guard.vote = Some(*vote);
        Ok(())
    }

    async fn save_committed(&mut self, committed: Option<QLogId>) -> Result<(), io::Error> {
        let mut guard = self.inner.lock().await;
        let encoded = encode_optional_log_id(&COMMITTED_MAGIC, &committed)?;
        write_atomic_file(
            guard.storage.as_ref(),
            &guard.dir,
            COMMITTED_FILENAME,
            COMMITTED_TMP_FILENAME,
            &encoded,
        )
        .await?;
        guard.committed = committed;
        Ok(())
    }

    async fn read_committed(&mut self) -> Result<Option<QLogId>, io::Error> {
        let guard = self.inner.lock().await;
        Ok(guard.committed)
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: IOFlushed<QuorixRaftTypeConfig>,
    ) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = QEntry> + OptionalSend,
        I::IntoIter: OptionalSend,
    {
        let mut guard = self.inner.lock().await;
        let collected: Vec<QEntry> = entries.into_iter().collect();
        if collected.is_empty() {
            callback.io_completed(Ok(()));
            return Ok(());
        }

        let mut encoded_batch = Vec::new();
        for entry in &collected {
            let frame = encode_log_frame(entry)?;
            encoded_batch.extend_from_slice(&frame);
        }

        let log_path = guard.dir.join(LOG_FILENAME);
        let created_new = !guard.log_file_exists;
        let file = guard
            .storage
            .open_buffered(&log_path, OpenFlags::read_write_create())
            .await
            .map_err(to_io_error)?;

        let write_offset = guard.log_end_offset;
        write_all_at(&file, write_offset, &encoded_batch).await?;
        file.fsync().await.map_err(to_io_error)?;
        if created_new {
            guard
                .storage
                .fsync_dir(&guard.dir)
                .await
                .map_err(to_io_error)?;
            guard.log_file_exists = true;
        }

        guard.log_end_offset = write_offset + encoded_batch.len() as u64;
        for entry in collected {
            guard.entries.insert(entry.log_id.index, entry);
        }
        callback.io_completed(Ok(()));
        Ok(())
    }

    async fn truncate_after(&mut self, last_log_id: Option<QLogId>) -> Result<(), io::Error> {
        let mut guard = self.inner.lock().await;
        match last_log_id {
            Some(id) => {
                guard.entries.split_off(&(id.index + 1));
            }
            None => {
                guard.entries.clear();
            }
        }
        guard.rewrite_log_atomically().await
    }

    async fn purge(&mut self, log_id: QLogId) -> Result<(), io::Error> {
        let mut guard = self.inner.lock().await;
        // Persist the purged pointer BEFORE compacting the log file so a crash in between
        // never creates a hole in the durable log.
        let encoded_purged = encode_optional_log_id(&PURGED_MAGIC, &Some(log_id))?;
        write_atomic_file(
            guard.storage.as_ref(),
            &guard.dir,
            PURGED_FILENAME,
            PURGED_TMP_FILENAME,
            &encoded_purged,
        )
        .await?;
        guard.last_purged_log_id = Some(log_id);

        let keep_from = log_id.index + 1;
        let remaining = guard.entries.split_off(&keep_from);
        guard.entries = remaining;
        guard.rewrite_log_atomically().await
    }
}
