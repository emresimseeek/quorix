//! Messages and method names of the calls between copies of an index: replication of
//! operations, the questions of a promotion, recovery, and writes sent to the primary.
//!
//! Messages are Protobuf (`prost` derive, no code generation). A refusal that the caller has to
//! tell apart (an old term, a missing mapping, operations that are no longer kept) travels in
//! the answer as a [`Fault`]; anything else is an error of the call.

use quorix_common::{
    IndexUuid, NodeId, QuorixError, QuorixResult, ReplicationFault, SHARD_PLACEMENT_VERSION,
    ShardKey,
};
use quorix_http::{Bytes, OpKind, ReplicatedOp};
use quorix_transport::NodeCallError;

/// Operations of the primary for a copy (batch of one write, or a part of it).
pub const METHOD_REPLICA_APPLY: &str = "replica.apply";
/// Promotion: asks a copy for its checkpoints and raises its term.
pub const METHOD_REPLICA_CHECKPOINTS: &str = "replica.checkpoints";
/// Promotion: asks a copy for the operations it holds above a sequence number.
pub const METHOD_REPLICA_OPS: &str = "replica.ops";
/// A copy asks the primary to start serving its recovery.
pub const METHOD_RECOVERY_START: &str = "recovery.start";
/// A copy reads a piece of a file of the pinned commit.
pub const METHOD_RECOVERY_READ: &str = "recovery.read";
/// A copy has everything; the primary checks the checkpoints and commits `CopyStarted`.
pub const METHOD_RECOVERY_FINALIZE: &str = "recovery.finalize";
/// A copy gives the pinned commit back (success, failure or cancel).
pub const METHOD_RECOVERY_RELEASE: &str = "recovery.release";
/// A node that is not the primary sends an engine-level write to the primary.
pub const METHOD_WRITE_OPS: &str = "write.ops";

/// Prefix of the methods that [`super::replica::ReplicaService`] answers.
pub const PREFIX_REPLICA: &str = "replica.";
/// Prefix of the methods that [`super::recovery::RecoveryService`] answers.
pub const PREFIX_RECOVERY: &str = "recovery.";
/// Prefix of the methods that [`super::replicator::WriteForwardService`] answers.
pub const PREFIX_WRITE: &str = "write.";

/// Operations that one `replica.apply` call carries at most (by size); larger batches are
/// sent in several calls, in sequence order.
pub const MAX_APPLY_BYTES: usize = 4 * 1024 * 1024;
/// Largest `replica.apply` or `write.ops` request a node accepts from the network.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
/// Largest answer of `replica.ops` (a bit more than the operations a copy keeps).
pub const MAX_OPS_ANSWER_BYTES: usize = 160 * 1024 * 1024;
/// Largest piece of a file that one `recovery.read` returns.
pub const MAX_READ_BYTES: u32 = 4 * 1024 * 1024;
/// Largest answer of the small calls (checkpoints, start, finalize, release).
pub const MAX_SMALL_ANSWER_BYTES: usize = 8 * 1024 * 1024;

/// Which index (and shard unit) a message is about.
#[derive(Clone, PartialEq, prost::Message)]
pub struct IndexRef {
    /// 16 bytes of the index uuid.
    #[prost(bytes = "vec", tag = "1")]
    pub uuid: Vec<u8>,
    /// Index name, for messages and logs; the uuid decides.
    #[prost(string, tag = "2")]
    pub name: String,
    /// Shard unit within the index (`0` for a whole index; omitted on the wire when `0`).
    #[prost(uint32, tag = "3")]
    pub shard: u32,
}

impl IndexRef {
    /// The reference to a whole index (shard `0`).
    #[must_use]
    pub fn new(uuid: &IndexUuid, name: &str) -> Self {
        Self::for_shard(ShardKey::whole(*uuid), name)
    }

    /// The reference to one shard unit of an index.
    #[must_use]
    pub fn for_shard(key: ShardKey, name: &str) -> Self {
        Self {
            uuid: key.uuid.as_bytes().to_vec(),
            name: name.to_owned(),
            shard: key.shard,
        }
    }

    /// The uuid, or a 400 error for a message that is not one.
    pub fn uuid(&self) -> Result<IndexUuid, NodeCallError> {
        <[u8; 16]>::try_from(self.uuid.as_slice())
            .map(IndexUuid::from_bytes)
            .map_err(|_| bad_message("an index uuid must have 16 bytes"))
    }

    /// The shard key, or a 400 error for a malformed index uuid.
    pub fn shard_key(&self) -> Result<ShardKey, NodeCallError> {
        Ok(ShardKey::new(self.uuid()?, self.shard))
    }
}

/// Builds an [`IndexRef`] for `key`, refusing shard > 0 below placement version 2 so an older
/// node that ignores tag 3 can never receive a message meant for another shard.
pub fn index_ref_for_placement(
    key: ShardKey,
    name: &str,
    placement_version: u32,
) -> QuorixResult<IndexRef> {
    if key.shard > 0 && placement_version < SHARD_PLACEMENT_VERSION {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "cannot address shard [{}] of [{name}] below placement version [{SHARD_PLACEMENT_VERSION}]",
                key.shard
            ),
        });
    }
    Ok(IndexRef::for_shard(key, name))
}

/// Refuses messages naming shard > 0 when the cluster has not switched to placement version 2.
pub fn require_shard_for_placement(
    key: ShardKey,
    name: &str,
    placement_version: u32,
) -> QuorixResult<()> {
    if key.shard > 0 && placement_version < SHARD_PLACEMENT_VERSION {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "shard [{}] of [{name}] requires placement version [{SHARD_PLACEMENT_VERSION}]",
                key.shard
            ),
        });
    }
    Ok(())
}

/// Kind of an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
pub enum OpKindProto {
    /// Index or create a document.
    Index = 0,
    /// Delete a document.
    Delete = 1,
    /// A sequence number without an operation.
    NoOp = 2,
}

/// One replicated operation.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Op {
    /// Sequence number of the primary.
    #[prost(uint64, tag = "1")]
    pub seq_no: u64,
    /// Primary term that assigned it.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Document version after the operation.
    #[prost(uint64, tag = "3")]
    pub version: u64,
    /// Document id.
    #[prost(string, tag = "4")]
    pub id: String,
    /// [`OpKindProto`].
    #[prost(enumeration = "OpKindProto", tag = "5")]
    pub kind: i32,
    /// Canonical source of an index operation.
    #[prost(bytes = "bytes", tag = "6")]
    pub source: Bytes,
    /// Routing of an index operation.
    #[prost(string, optional, tag = "7")]
    pub routing: Option<String>,
}

impl From<&ReplicatedOp> for Op {
    fn from(op: &ReplicatedOp) -> Self {
        let (kind, source, routing) = match &op.kind {
            OpKind::Index { source, routing } => {
                (OpKindProto::Index, source.clone(), routing.clone())
            }
            OpKind::Delete => (OpKindProto::Delete, Bytes::new(), None),
            OpKind::NoOp => (OpKindProto::NoOp, Bytes::new(), None),
        };
        Self {
            seq_no: op.seq_no,
            primary_term: op.primary_term,
            version: op.version,
            id: op.id.clone(),
            kind: kind as i32,
            source,
            routing,
        }
    }
}

impl TryFrom<Op> for ReplicatedOp {
    type Error = NodeCallError;

    fn try_from(op: Op) -> Result<Self, Self::Error> {
        let kind = match OpKindProto::try_from(op.kind) {
            Ok(OpKindProto::Index) => OpKind::Index {
                source: op.source,
                routing: op.routing,
            },
            Ok(OpKindProto::Delete) => OpKind::Delete,
            Ok(OpKindProto::NoOp) => OpKind::NoOp,
            Err(_) => return Err(bad_message("unknown operation kind")),
        };
        Ok(Self {
            seq_no: op.seq_no,
            primary_term: op.primary_term,
            version: op.version,
            id: op.id,
            kind,
        })
    }
}

/// Converts the operations of a message; the first bad one fails the whole message.
pub fn ops_from_wire(ops: Vec<Op>) -> Result<Vec<ReplicatedOp>, NodeCallError> {
    ops.into_iter().map(ReplicatedOp::try_from).collect()
}

/// Converts operations for a message.
#[must_use]
pub fn ops_to_wire(ops: &[ReplicatedOp]) -> Vec<Op> {
    ops.iter().map(Op::from).collect()
}

/// What went wrong on a copy, in a form the caller can act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
pub enum FaultKind {
    /// Not set.
    Unspecified = 0,
    /// The operations carry a term below the one the copy knows (`known_term`, `got_term`).
    StalePrimaryTerm = 1,
    /// A field of the operations is not in the mapping of the copy yet.
    MappingMissing = 2,
    /// The node holds no copy of the index.
    NoLocalCopy = 3,
    /// The operations that were asked for are no longer kept.
    OpsNotRetained = 4,
    /// The node is not the active primary.
    NotPrimary = 5,
    /// The copy in recovery holds too many buffered operations.
    RecoveryBufferFull = 6,
}

/// A refusal that travels inside an answer.
#[derive(Clone, PartialEq, prost::Message)]
pub struct Fault {
    /// [`FaultKind`].
    #[prost(enumeration = "FaultKind", tag = "1")]
    pub kind: i32,
    /// Term the copy knows (for `StalePrimaryTerm`).
    #[prost(uint64, tag = "2")]
    pub known_term: u64,
    /// Term of the refused operations (for `StalePrimaryTerm`).
    #[prost(uint64, tag = "3")]
    pub got_term: u64,
    /// Text for the error.
    #[prost(string, tag = "4")]
    pub reason: String,
}

impl Fault {
    /// The fault that `err` stands for, `None` for an error that is no replication fault.
    #[must_use]
    pub fn from_error(err: &QuorixError) -> Option<Self> {
        let (kind, known_term, got_term, reason) = match err {
            QuorixError::Replication { fault, reason } => match fault {
                ReplicationFault::StalePrimaryTerm { known, got } => {
                    (FaultKind::StalePrimaryTerm, *known, *got, reason.clone())
                }
                ReplicationFault::MappingMissing => {
                    (FaultKind::MappingMissing, 0, 0, reason.clone())
                }
                ReplicationFault::OpsNotRetained => {
                    (FaultKind::OpsNotRetained, 0, 0, reason.clone())
                }
                ReplicationFault::NotPrimary => (FaultKind::NotPrimary, 0, 0, reason.clone()),
                ReplicationFault::RecoveryBufferFull => {
                    (FaultKind::RecoveryBufferFull, 0, 0, reason.clone())
                }
            },
            QuorixError::NoLocalCopy { index } => (FaultKind::NoLocalCopy, 0, 0, index.clone()),
            _ => return None,
        };
        Some(Self {
            kind: kind as i32,
            known_term,
            got_term,
            reason,
        })
    }

    /// The error the fault stands for on the calling node.
    #[must_use]
    pub fn into_error(self) -> QuorixError {
        let fault = match self.kind() {
            FaultKind::StalePrimaryTerm => ReplicationFault::StalePrimaryTerm {
                known: self.known_term,
                got: self.got_term,
            },
            FaultKind::MappingMissing => ReplicationFault::MappingMissing,
            FaultKind::OpsNotRetained => ReplicationFault::OpsNotRetained,
            FaultKind::NotPrimary => ReplicationFault::NotPrimary,
            FaultKind::RecoveryBufferFull => ReplicationFault::RecoveryBufferFull,
            FaultKind::NoLocalCopy => {
                return QuorixError::NoLocalCopy { index: self.reason };
            }
            FaultKind::Unspecified => {
                return QuorixError::ServiceUnavailable {
                    reason: self.reason,
                };
            }
        };
        QuorixError::Replication {
            fault,
            reason: self.reason,
        }
    }
}

/// An answer that can carry a [`Fault`] instead of its content.
pub trait Answer: prost::Message + Default + Sized {
    /// The fault of the answer, if it carries one.
    fn fault(&self) -> Option<&Fault>;
    /// An answer that carries only `fault`.
    fn faulted(fault: Fault) -> Self;
}

macro_rules! answer_with_fault {
    ($name:ident) => {
        impl Answer for $name {
            fn fault(&self) -> Option<&Fault> {
                self.fault.as_ref()
            }

            fn faulted(fault: Fault) -> Self {
                Self {
                    fault: Some(fault),
                    ..Self::default()
                }
            }
        }
    };
}

/// `replica.apply`: operations of one write, for a copy.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ApplyRequest {
    /// The index.
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// Primary term of the sending primary.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Version of the cluster state the primary has applied; the copy waits for it.
    #[prost(uint64, tag = "3")]
    pub state_version: u64,
    /// Global checkpoint of the primary, `-1` for none.
    #[prost(int64, tag = "4")]
    pub global_checkpoint: i64,
    /// Refresh before answering.
    #[prost(bool, tag = "5")]
    pub refresh: bool,
    /// The operations in sequence order.
    #[prost(message, repeated, tag = "6")]
    pub ops: Vec<Op>,
    /// Node id of the sender.
    #[prost(string, tag = "7")]
    pub sender: String,
    /// `true` for promotion resend / resync batches, which are exempt from the replica's
    /// reused-sequence-number guard across primary terms.
    #[prost(bool, tag = "8")]
    pub resync: bool,
}

/// Answer of `replica.apply`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ApplyReply {
    /// Local checkpoint of the copy after the apply (`-1` when it only buffered).
    #[prost(int64, tag = "1")]
    pub local_checkpoint: i64,
    /// Highest sequence number the copy has seen.
    #[prost(int64, tag = "2")]
    pub max_seq_no: i64,
    /// `true` when the copy is in recovery and only buffered the operations: this is no
    /// acknowledgement of an in-sync copy.
    #[prost(bool, tag = "3")]
    pub buffered: bool,
    /// Primary term the copy knows after the call.
    #[prost(uint64, tag = "4")]
    pub known_term: u64,
    /// Why nothing was applied.
    #[prost(message, optional, tag = "5")]
    pub fault: Option<Fault>,
}
answer_with_fault!(ApplyReply);

/// `replica.checkpoints`: the first question of a promotion.
#[derive(Clone, PartialEq, prost::Message)]
pub struct CheckpointsRequest {
    /// The index.
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// Term of the new primary; the copy raises its term to it and refuses older primaries.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Version of the state in which the sender became primary.
    #[prost(uint64, tag = "3")]
    pub state_version: u64,
    /// Node id of the sender.
    #[prost(string, tag = "4")]
    pub sender: String,
}

/// Answer of `replica.checkpoints`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct CheckpointsReply {
    /// Local checkpoint.
    #[prost(int64, tag = "1")]
    pub local_checkpoint: i64,
    /// Global checkpoint (`-1` for none).
    #[prost(int64, tag = "2")]
    pub global_checkpoint: i64,
    /// Highest sequence number seen.
    #[prost(int64, tag = "3")]
    pub max_seq_no: i64,
    /// Term the copy knows after the call.
    #[prost(uint64, tag = "4")]
    pub known_term: u64,
    /// Why there is no answer.
    #[prost(message, optional, tag = "5")]
    pub fault: Option<Fault>,
    /// Lineage history id of this copy (`0` when unknown).
    #[prost(uint64, tag = "6")]
    pub history_id: u64,
}
answer_with_fault!(CheckpointsReply);

/// `replica.ops`: the operations a copy holds above a sequence number.
#[derive(Clone, PartialEq, prost::Message)]
pub struct OpsRequest {
    /// The index.
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// Term of the asking primary; an older term is refused.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Operations above this sequence number are wanted (`-1` for all that are kept).
    #[prost(int64, tag = "3")]
    pub above_seq_no: i64,
    /// Most bytes of operations in one answer.
    #[prost(uint64, tag = "4")]
    pub max_bytes: u64,
}

/// Answer of `replica.ops`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct OpsReply {
    /// The operations in sequence order.
    #[prost(message, repeated, tag = "1")]
    pub ops: Vec<Op>,
    /// More operations follow above the last one of this answer.
    #[prost(bool, tag = "2")]
    pub more: bool,
    /// Why there is no answer (`OpsNotRetained`, `StalePrimaryTerm`).
    #[prost(message, optional, tag = "3")]
    pub fault: Option<Fault>,
}
answer_with_fault!(OpsReply);

/// A file of a commit; the 128-bit hash is split in two halves.
#[derive(Clone, PartialEq, prost::Message)]
pub struct FileRef {
    /// Name in the shard directory.
    #[prost(string, tag = "1")]
    pub name: String,
    /// Length in bytes.
    #[prost(uint64, tag = "2")]
    pub len: u64,
    /// High half of the XXH3-128 hash.
    #[prost(uint64, tag = "3")]
    pub xxh3_high: u64,
    /// Low half of the XXH3-128 hash.
    #[prost(uint64, tag = "4")]
    pub xxh3_low: u64,
}

impl From<&quorix_http::RecoveryFile> for FileRef {
    fn from(file: &quorix_http::RecoveryFile) -> Self {
        Self {
            name: file.name.clone(),
            len: file.len,
            xxh3_high: (file.xxh3 >> 64) as u64,
            xxh3_low: file.xxh3 as u64,
        }
    }
}

impl From<FileRef> for quorix_http::RecoveryFile {
    fn from(file: FileRef) -> Self {
        Self {
            name: file.name,
            len: file.len,
            xxh3: (u128::from(file.xxh3_high) << 64) | u128::from(file.xxh3_low),
        }
    }
}

/// `recovery.start`: a copy asks the primary to serve its recovery.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryStartRequest {
    /// The index.
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// Term the copy read in the cluster state.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
    /// Node id of the copy.
    #[prost(string, tag = "3")]
    pub target: String,
    /// Files the copy has already (name, length, hash); the primary need not send them.
    #[prost(message, repeated, tag = "4")]
    pub existing_files: Vec<FileRef>,
    /// Version of the state the copy has applied.
    #[prost(uint64, tag = "5")]
    pub state_version: u64,
}

/// Answer of `recovery.start`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryStartReply {
    /// Handle of the pinned commit, 16 random bytes; every later call carries it.
    #[prost(bytes = "vec", tag = "1")]
    pub recovery_id: Vec<u8>,
    /// Content of the commit file.
    #[prost(bytes = "bytes", tag = "2")]
    pub commit: Bytes,
    /// The files of the commit.
    #[prost(message, repeated, tag = "3")]
    pub files: Vec<FileRef>,
    /// Highest sequence number the commit covers (`-1` for none).
    #[prost(int64, tag = "4")]
    pub committed_seq_no: i64,
    /// Highest sequence number of the primary at that moment.
    #[prost(int64, tag = "5")]
    pub max_seq_no: i64,
    /// Local checkpoint of the primary at that moment.
    #[prost(int64, tag = "6")]
    pub local_checkpoint: i64,
    /// Primary term of the primary.
    #[prost(uint64, tag = "7")]
    pub primary_term: u64,
    /// Why the recovery cannot start (`NotPrimary`, `StalePrimaryTerm`).
    #[prost(message, optional, tag = "8")]
    pub fault: Option<Fault>,
}
answer_with_fault!(RecoveryStartReply);

/// `recovery.read`: a piece of one file of the pinned commit.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryReadRequest {
    /// Handle from `recovery.start`.
    #[prost(bytes = "vec", tag = "1")]
    pub recovery_id: Vec<u8>,
    /// File name.
    #[prost(string, tag = "2")]
    pub name: String,
    /// Offset of the first byte.
    #[prost(uint64, tag = "3")]
    pub offset: u64,
    /// Most bytes, at most [`MAX_READ_BYTES`].
    #[prost(uint32, tag = "4")]
    pub len: u32,
}

/// Answer of `recovery.read`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryReadReply {
    /// The bytes (fewer than asked at the end of the file).
    #[prost(bytes = "bytes", tag = "1")]
    pub data: Bytes,
    /// Why there is no data (the handle is gone: `NotPrimary`).
    #[prost(message, optional, tag = "2")]
    pub fault: Option<Fault>,
}
answer_with_fault!(RecoveryReadReply);

/// `recovery.finalize`: the copy has the files and the operations it buffered.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryFinalizeRequest {
    /// Handle from `recovery.start`.
    #[prost(bytes = "vec", tag = "1")]
    pub recovery_id: Vec<u8>,
    /// Local checkpoint of the copy.
    #[prost(int64, tag = "2")]
    pub local_checkpoint: i64,
    /// Primary term of the copy's recovery.
    #[prost(uint64, tag = "3")]
    pub primary_term: u64,
}

/// Answer of `recovery.finalize`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryFinalizeReply {
    /// `true` when the primary committed `CopyStarted`; the copy is in sync.
    #[prost(bool, tag = "1")]
    pub started: bool,
    /// Global checkpoint of the primary after the check.
    #[prost(int64, tag = "2")]
    pub global_checkpoint: i64,
    /// When `started` is false: the checkpoint the copy has to reach, so it can fetch more.
    #[prost(int64, tag = "3")]
    pub needed_checkpoint: i64,
    /// Why the recovery failed.
    #[prost(message, optional, tag = "4")]
    pub fault: Option<Fault>,
}
answer_with_fault!(RecoveryFinalizeReply);

/// `recovery.release`: the copy gives the pinned commit back.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryReleaseRequest {
    /// Handle from `recovery.start`.
    #[prost(bytes = "vec", tag = "1")]
    pub recovery_id: Vec<u8>,
    /// `true` when the recovery failed and the copy leaves the replicate set.
    #[prost(bool, tag = "2")]
    pub failed: bool,
}

/// Answer of `recovery.release`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecoveryReleaseReply {
    /// Never set; present so that every answer has the same shape.
    #[prost(message, optional, tag = "1")]
    pub fault: Option<Fault>,
}
impl Answer for RecoveryReleaseReply {
    fn fault(&self) -> Option<&Fault> {
        self.fault.as_ref()
    }

    fn faulted(fault: Fault) -> Self {
        Self { fault: Some(fault) }
    }
}

/// What a write sent to the primary does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
pub enum WriteKind {
    /// Index a document (creates or replaces).
    Index = 0,
    /// Index a document that must not exist.
    Create = 1,
    /// Delete a document.
    Delete = 2,
}

/// `write.ops`: an engine-level write of by-query, reindex or a node without the primary.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WriteOpsRequest {
    /// The index (name; an alias is resolved by the sender).
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// [`WriteKind`].
    #[prost(enumeration = "WriteKind", tag = "2")]
    pub kind: i32,
    /// Document id; empty for a generated one.
    #[prost(string, tag = "3")]
    pub id: String,
    /// Canonical source of an index or create.
    #[prost(bytes = "bytes", tag = "4")]
    pub source: Bytes,
    /// Routing.
    #[prost(string, optional, tag = "5")]
    pub routing: Option<String>,
    /// `if_seq_no` precondition.
    #[prost(int64, optional, tag = "6")]
    pub if_seq_no: Option<i64>,
    /// `if_primary_term` precondition.
    #[prost(uint64, optional, tag = "7")]
    pub if_primary_term: Option<u64>,
    /// Explicit version.
    #[prost(uint64, optional, tag = "8")]
    pub version: Option<u64>,
    /// `internal`, `external` or `external_gte`.
    #[prost(string, optional, tag = "9")]
    pub version_type: Option<String>,
    /// `wait_for_active_shards` of the request.
    #[prost(string, optional, tag = "10")]
    pub wait_for_active_shards: Option<String>,
    /// Refresh policy of the request: `false`, `true` or `wait_for`.
    #[prost(string, tag = "11")]
    pub refresh: String,
    /// Longest time the primary may take, in milliseconds.
    #[prost(uint64, tag = "12")]
    pub timeout_ms: u64,
    /// `true` when `id` was generated before routing so the primary keeps the auto-id fast path.
    #[prost(bool, tag = "13")]
    pub generated_id: bool,
}

/// Answer of `write.ops`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WriteOpsReply {
    /// Document id.
    #[prost(string, tag = "1")]
    pub id: String,
    /// `created`, `updated`, `deleted` or `not_found`.
    #[prost(string, tag = "2")]
    pub result: String,
    /// Sequence number.
    #[prost(int64, tag = "3")]
    pub seq_no: i64,
    /// Primary term.
    #[prost(uint64, tag = "4")]
    pub primary_term: u64,
    /// Version after the write.
    #[prost(uint64, tag = "5")]
    pub version: u64,
    /// Copies the write was meant for.
    #[prost(uint32, tag = "6")]
    pub shards_total: u32,
    /// Copies that confirmed it.
    #[prost(uint32, tag = "7")]
    pub shards_successful: u32,
    /// Copies that failed, as `node: reason` texts.
    #[prost(string, repeated, tag = "8")]
    pub shards_failed: Vec<String>,
    /// `true` when a refresh ran as part of the write.
    #[prost(bool, tag = "9")]
    pub forced_refresh: bool,
    /// Why there is no result: this node is not the primary (the caller routes again; the write
    /// was not executed).
    #[prost(message, optional, tag = "10")]
    pub fault: Option<Fault>,
}
answer_with_fault!(WriteOpsReply);

/// The error of a call that is the sender's fault: a message that does not decode or hold.
#[must_use]
pub fn bad_message(reason: &str) -> NodeCallError {
    NodeCallError::new(
        400,
        "illegal_argument_exception",
        format!("unreadable replication message: {reason}"),
        false,
    )
}

/// The error of a part of the replication that is not written yet.
#[must_use]
pub fn not_implemented(what: &str) -> QuorixError {
    QuorixError::IllegalState {
        reason: format!("{what} is not implemented yet"),
    }
}

/// Decodes a request that came from the network.
pub fn decode_message<M: prost::Message + Default>(bytes: &[u8]) -> Result<M, NodeCallError> {
    M::decode(bytes).map_err(|err| bad_message(&err.to_string()))
}

/// Encodes a message.
#[must_use]
pub fn encode_message<M: prost::Message>(message: &M) -> Vec<u8> {
    message.encode_to_vec()
}

/// A node id from a message; empty or blank ids are refused.
pub fn node_id_of(text: &str) -> Result<NodeId, NodeCallError> {
    NodeId::new(text).map_err(|_| bad_message("a node id must not be empty"))
}

/// Converts the failure of a handler to the error of the call.
#[must_use]
pub fn handler_failure(err: &QuorixError) -> NodeCallError {
    NodeCallError::from_quorix(err, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operations_round_trip_through_the_wire() {
        let ops = vec![
            ReplicatedOp {
                seq_no: 7,
                primary_term: 3,
                version: 2,
                id: "a".to_owned(),
                kind: OpKind::Index {
                    source: Bytes::from_static(b"{}"),
                    routing: Some("r".to_owned()),
                },
            },
            ReplicatedOp {
                seq_no: 8,
                primary_term: 3,
                version: 3,
                id: "a".to_owned(),
                kind: OpKind::Delete,
            },
            ReplicatedOp::no_op(9, 3),
        ];
        let message = ApplyRequest {
            ops: ops_to_wire(&ops),
            ..ApplyRequest::default()
        };
        let decoded: ApplyRequest = decode_message(&encode_message(&message)).expect("decode");
        assert_eq!(ops_from_wire(decoded.ops).expect("ops"), ops);
    }

    #[test]
    fn an_unknown_operation_kind_is_refused() {
        let op = Op {
            kind: 99,
            ..Op::default()
        };
        assert!(ReplicatedOp::try_from(op).is_err());
    }

    #[test]
    fn faults_keep_their_type_and_numbers() {
        let stale = QuorixError::Replication {
            fault: ReplicationFault::StalePrimaryTerm { known: 5, got: 3 },
            reason: "old".to_owned(),
        };
        let back = Fault::from_error(&stale).expect("fault").into_error();
        assert_eq!(back, stale);
        let missing = QuorixError::NoLocalCopy {
            index: "logs".to_owned(),
        };
        assert_eq!(
            Fault::from_error(&missing).expect("fault").into_error(),
            missing
        );
        assert!(
            Fault::from_error(&QuorixError::IllegalArgument {
                reason: "x".to_owned()
            })
            .is_none()
        );
    }

    #[test]
    fn file_hashes_survive_the_split() {
        let file = quorix_http::RecoveryFile {
            name: "a.qseg".to_owned(),
            len: 9,
            xxh3: (0xfeed_u128 << 64) | 0xbeef,
        };
        let back: quorix_http::RecoveryFile = FileRef::from(&file).into();
        assert_eq!(back, file);
    }

    #[test]
    fn a_short_index_uuid_is_refused() {
        let reference = IndexRef {
            uuid: vec![1, 2, 3],
            name: "x".to_owned(),
            shard: 0,
        };
        assert!(reference.uuid().is_err());
    }

    #[test]
    fn index_ref_omits_shard_zero_and_decodes_legacy_messages_as_shard_zero() {
        #[derive(Clone, PartialEq, prost::Message)]
        struct OldIndexRef {
            #[prost(bytes = "vec", tag = "1")]
            uuid: Vec<u8>,
            #[prost(string, tag = "2")]
            name: String,
        }

        let uuid = IndexUuid::from_bytes([9; 16]);
        let old = OldIndexRef {
            uuid: uuid.as_bytes().to_vec(),
            name: "logs".to_owned(),
        };
        let old_bytes = encode_message(&old);

        let whole = IndexRef::new(&uuid, "logs");
        assert_eq!(encode_message(&whole), old_bytes);
        let decoded_whole: IndexRef = decode_message(&old_bytes).expect("decode old");
        assert_eq!(
            decoded_whole.shard_key().expect("key"),
            ShardKey::whole(uuid)
        );

        let split = IndexRef::for_shard(ShardKey::new(uuid, 2), "logs");
        let split_bytes = encode_message(&split);
        assert_ne!(split_bytes, old_bytes);
        let decoded_split: IndexRef = decode_message(&split_bytes).expect("decode split");
        assert_eq!(
            decoded_split.shard_key().expect("key"),
            ShardKey::new(uuid, 2)
        );
        // An older node reading a message with tag 3 ignores the unknown field.
        let as_old: OldIndexRef = decode_message(&split_bytes).expect("old ignores tag 3");
        assert_eq!(as_old, old);

        // Sending shard > 0 is refused below placement version 2.
        assert!(index_ref_for_placement(ShardKey::new(uuid, 1), "logs", 1).is_err());
        assert!(index_ref_for_placement(ShardKey::whole(uuid), "logs", 1).is_ok());
        assert!(index_ref_for_placement(ShardKey::new(uuid, 1), "logs", 2).is_ok());
    }
}
