//! Raft messages over a small byte transport.
//!
//! [`RaftTransport`] is the only thing the real network has to provide: send some bytes to a
//! node and get bytes back before a deadline. [`TransportNetworkFactory`] turns every OpenRaft
//! call into such a message with a compact binary encoding, and [`RaftRpcServer::handle`] is
//! the function a receiving node calls with the bytes: it decodes the message, drives the local
//! Raft and encodes the answer. Snapshots travel in bounded chunks and are assembled on the
//! receiving side before they are installed.

use std::future::Future;
use std::io::{self, Cursor};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use openraft::error::{RPCError, ReplicationClosed, StreamingError, Unreachable};
use openraft::network::{RPCOption, RaftNetworkFactory, RaftNetworkV2};
use openraft::raft::{
    AppendEntriesRequest, AppendError, AppendResult, ConflictHint, SnapshotResponse,
    TransferLeaderError, TransferLeaderRequest, TransferLeaderResponse, VoteRequest, VoteResponse,
};
use openraft::storage::Snapshot;
use openraft::type_config::alias::{
    EntryOf, LeaderIdOf, LogIdOf, SnapshotMetaOf, SnapshotOf, StoredMembershipOf, VoteOf,
};
use openraft::vote::RaftLeaderId;
use openraft::{EntryPayload, OptionalSend};
use prost::Message;
use quorix_common::BoxFuture;
use quorix_storage::StorageIo;
use tokio::sync::Mutex;

use crate::metadata_store::QuorixRaftHandle;
use crate::state_machine::now_unix_ms;
use crate::types::{QuorixRaftNode, QuorixRaftTypeConfig, RaftCommand};

type QLogId = LogIdOf<QuorixRaftTypeConfig>;
type QLeaderId = LeaderIdOf<QuorixRaftTypeConfig>;
type QVote = VoteOf<QuorixRaftTypeConfig>;
type QEntry = EntryOf<QuorixRaftTypeConfig>;
type QMembership = StoredMembershipOf<QuorixRaftTypeConfig>;
type QSnapshotMeta = SnapshotMetaOf<QuorixRaftTypeConfig>;

/// Largest snapshot a node accepts (a bound on memory while a snapshot is assembled).
pub const MAX_SNAPSHOT_BYTES: u64 = 1 << 30;
/// Default size of one snapshot chunk on the wire.
pub const DEFAULT_SNAPSHOT_CHUNK_BYTES: usize = 1 << 20;
/// Largest snapshot chunk a node accepts.
pub const MAX_SNAPSHOT_CHUNK_BYTES: usize = 8 << 20;
/// How long a half-received snapshot is kept without a new chunk.
const SNAPSHOT_ASSEMBLY_TTL: Duration = Duration::from_secs(120);
/// Largest Raft message a node decodes.
pub const MAX_RPC_BYTES: usize = 64 << 20;

/// Kind of a Raft message; the transport carries it next to the bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RaftRpcKind {
    /// Replication or heartbeat.
    AppendEntries,
    /// Election vote.
    Vote,
    /// Election pre-vote.
    PreVote,
    /// One chunk of a snapshot.
    SnapshotChunk,
    /// Leadership hand-off.
    TransferLeader,
}

impl RaftRpcKind {
    /// Stable one-byte code for the wire.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::AppendEntries => 1,
            Self::Vote => 2,
            Self::PreVote => 3,
            Self::SnapshotChunk => 4,
            Self::TransferLeader => 5,
        }
    }

    /// Inverse of [`Self::code`].
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::AppendEntries),
            2 => Some(Self::Vote),
            3 => Some(Self::PreVote),
            4 => Some(Self::SnapshotChunk),
            5 => Some(Self::TransferLeader),
            _ => None,
        }
    }
}

/// What the real network provides to Raft.
///
/// `send` delivers `body` to `target` and returns the answer of
/// [`RaftRpcServer::handle`] on that node. It must give up at `deadline`. Errors of kind
/// `TimedOut`, `ConnectionRefused`, `NotConnected` and the like make Raft back off;
/// `InvalidData` marks a message the other side could not read.
pub trait RaftTransport: Send + Sync + 'static {
    /// Sends one request and waits for its answer.
    fn send<'a>(
        &'a self,
        target: &'a QuorixRaftNode,
        kind: RaftRpcKind,
        body: Vec<u8>,
        deadline: Instant,
    ) -> BoxFuture<'a, io::Result<Vec<u8>>>;
}

// ---------------------------------------------------------------------------------------------
// Wire messages
// ---------------------------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Message)]
struct LogIdMsg {
    #[prost(uint64, tag = "1")]
    term: u64,
    #[prost(uint64, tag = "2")]
    node_id: u64,
    #[prost(uint64, tag = "3")]
    index: u64,
}

#[derive(Clone, PartialEq, Eq, Message)]
struct VoteMsg {
    #[prost(uint64, tag = "1")]
    term: u64,
    #[prost(uint64, tag = "2")]
    node_id: u64,
    #[prost(bool, tag = "3")]
    committed: bool,
}

#[derive(Clone, PartialEq, Message)]
struct EntryMsg {
    #[prost(message, optional, tag = "1")]
    log_id: Option<LogIdMsg>,
    /// `0` blank, `1` normal command, `2` membership.
    #[prost(uint32, tag = "2")]
    kind: u32,
    #[prost(bytes = "vec", tag = "3")]
    command: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    membership_json: Vec<u8>,
}

#[derive(Clone, PartialEq, Message)]
struct AppendRequestMsg {
    #[prost(message, optional, tag = "1")]
    vote: Option<VoteMsg>,
    #[prost(message, optional, tag = "2")]
    prev_log_id: Option<LogIdMsg>,
    #[prost(message, repeated, tag = "3")]
    entries: Vec<EntryMsg>,
    #[prost(message, optional, tag = "4")]
    leader_commit: Option<LogIdMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct AppendResponseMsg {
    /// `0` accepted, `1` conflict, `2` higher vote.
    #[prost(uint32, tag = "1")]
    kind: u32,
    #[prost(message, optional, tag = "2")]
    log_id: Option<LogIdMsg>,
    #[prost(bool, tag = "3")]
    has_hint: bool,
    #[prost(message, repeated, tag = "4")]
    hint: Vec<LogIdMsg>,
    #[prost(message, optional, tag = "5")]
    vote: Option<VoteMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct VoteRequestMsg {
    #[prost(message, optional, tag = "1")]
    vote: Option<VoteMsg>,
    #[prost(message, optional, tag = "2")]
    last_log_id: Option<LogIdMsg>,
    #[prost(message, optional, tag = "3")]
    leadership_transfer_from: Option<VoteMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct VoteResponseMsg {
    #[prost(message, optional, tag = "1")]
    vote: Option<VoteMsg>,
    #[prost(bool, tag = "2")]
    granted: bool,
    #[prost(message, optional, tag = "3")]
    last_log_id: Option<LogIdMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct TransferRequestMsg {
    #[prost(message, optional, tag = "1")]
    from_leader: Option<VoteMsg>,
    #[prost(uint64, tag = "2")]
    to_node_id: u64,
    #[prost(message, optional, tag = "3")]
    last_log_id: Option<LogIdMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct TransferResponseMsg {
    /// `0` accepted, `1` vote changed, `2` log not flushed.
    #[prost(uint32, tag = "1")]
    kind: u32,
    #[prost(message, optional, tag = "2")]
    expected_vote: Option<VoteMsg>,
    #[prost(message, optional, tag = "3")]
    actual_vote: Option<VoteMsg>,
    #[prost(message, optional, tag = "4")]
    expected_log_id: Option<LogIdMsg>,
    #[prost(message, optional, tag = "5")]
    actual_log_id: Option<LogIdMsg>,
}

#[derive(Clone, PartialEq, Message)]
struct SnapshotChunkMsg {
    #[prost(message, optional, tag = "1")]
    vote: Option<VoteMsg>,
    #[prost(message, optional, tag = "2")]
    last_log_id: Option<LogIdMsg>,
    #[prost(bytes = "vec", tag = "3")]
    membership_json: Vec<u8>,
    #[prost(uint64, tag = "4")]
    total_len: u64,
    #[prost(uint64, tag = "5")]
    offset: u64,
    #[prost(bytes = "vec", tag = "6")]
    data: Vec<u8>,
    #[prost(bool, tag = "7")]
    last: bool,
}

#[derive(Clone, PartialEq, Message)]
struct SnapshotReplyMsg {
    /// Offset the receiver expects next.
    #[prost(uint64, tag = "1")]
    next_offset: u64,
    /// `true` once the snapshot is installed (or refused by a higher vote).
    #[prost(bool, tag = "2")]
    done: bool,
    #[prost(message, optional, tag = "3")]
    vote: Option<VoteMsg>,
}

fn bad_data(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn decode_msg<M: Message + Default>(bytes: &[u8]) -> io::Result<M> {
    if bytes.len() > MAX_RPC_BYTES {
        return Err(bad_data(format!(
            "raft message of {} bytes is too large",
            bytes.len()
        )));
    }
    M::decode(bytes).map_err(|err| bad_data(format!("invalid raft message: {err}")))
}

fn log_id_msg(id: &QLogId) -> LogIdMsg {
    LogIdMsg {
        term: id.leader_id.term,
        node_id: id.leader_id.node_id,
        index: id.index,
    }
}

fn log_id_from(msg: &LogIdMsg) -> QLogId {
    QLogId::new(
        QLeaderId::new(msg.term, msg.node_id).to_committed(),
        msg.index,
    )
}

fn opt_log_id_msg(id: &Option<QLogId>) -> Option<LogIdMsg> {
    id.as_ref().map(log_id_msg)
}

fn opt_log_id_from(msg: &Option<LogIdMsg>) -> Option<QLogId> {
    msg.as_ref().map(log_id_from)
}

fn vote_msg(vote: &QVote) -> VoteMsg {
    VoteMsg {
        term: vote.leader_id.term,
        node_id: vote.leader_id.node_id,
        committed: vote.committed,
    }
}

fn vote_from(msg: &VoteMsg) -> QVote {
    if msg.committed {
        QVote::new_committed(msg.term, msg.node_id)
    } else {
        QVote::new(msg.term, msg.node_id)
    }
}

fn required_vote(msg: &Option<VoteMsg>) -> io::Result<QVote> {
    msg.as_ref()
        .map(vote_from)
        .ok_or_else(|| bad_data("raft message without a vote"))
}

fn entry_msg(entry: &QEntry) -> io::Result<EntryMsg> {
    let (kind, command, membership_json) = match &entry.payload {
        EntryPayload::Blank => (0, Vec::new(), Vec::new()),
        EntryPayload::Normal(cmd) => (1, cmd.encode_proto(), Vec::new()),
        EntryPayload::Membership(membership) => (
            2,
            Vec::new(),
            serde_json::to_vec(membership)
                .map_err(|err| bad_data(format!("cannot encode membership: {err}")))?,
        ),
    };
    Ok(EntryMsg {
        log_id: Some(log_id_msg(&entry.log_id)),
        kind,
        command,
        membership_json,
    })
}

fn entry_from(msg: EntryMsg) -> io::Result<QEntry> {
    let log_id = msg
        .log_id
        .as_ref()
        .map(log_id_from)
        .ok_or_else(|| bad_data("raft entry without a log id"))?;
    let payload = match msg.kind {
        0 => EntryPayload::Blank,
        1 => EntryPayload::Normal(RaftCommand::decode_proto(&msg.command)?),
        2 => EntryPayload::Membership(
            serde_json::from_slice(&msg.membership_json)
                .map_err(|err| bad_data(format!("invalid membership in raft entry: {err}")))?,
        ),
        other => return Err(bad_data(format!("unknown raft entry kind {other}"))),
    };
    Ok(QEntry { log_id, payload })
}

fn encode_append_request(rpc: &AppendEntriesRequest<QuorixRaftTypeConfig>) -> io::Result<Vec<u8>> {
    let entries = rpc
        .entries
        .iter()
        .map(entry_msg)
        .collect::<io::Result<Vec<_>>>()?;
    Ok(AppendRequestMsg {
        vote: Some(vote_msg(&rpc.vote)),
        prev_log_id: opt_log_id_msg(&rpc.prev_log_id),
        entries,
        leader_commit: opt_log_id_msg(&rpc.leader_commit),
    }
    .encode_to_vec())
}

fn decode_append_request(bytes: &[u8]) -> io::Result<AppendEntriesRequest<QuorixRaftTypeConfig>> {
    let msg: AppendRequestMsg = decode_msg(bytes)?;
    let entries = msg
        .entries
        .into_iter()
        .map(entry_from)
        .collect::<io::Result<Vec<_>>>()?;
    Ok(AppendEntriesRequest {
        vote: required_vote(&msg.vote)?,
        prev_log_id: opt_log_id_from(&msg.prev_log_id),
        entries,
        leader_commit: opt_log_id_from(&msg.leader_commit),
    })
}

fn encode_append_result(result: &AppendResult<QuorixRaftTypeConfig>) -> Vec<u8> {
    match result {
        Ok(log_id) => AppendResponseMsg {
            kind: 0,
            log_id: opt_log_id_msg(log_id),
            ..AppendResponseMsg::default()
        },
        Err(AppendError::Conflict { log_id, hint }) => AppendResponseMsg {
            kind: 1,
            log_id: Some(log_id_msg(log_id)),
            has_hint: hint.is_some(),
            hint: hint
                .as_ref()
                .map(|h| h.log_ids.iter().map(log_id_msg).collect())
                .unwrap_or_default(),
            vote: None,
        },
        Err(AppendError::HigherVote(vote)) => AppendResponseMsg {
            kind: 2,
            vote: Some(vote_msg(vote)),
            ..AppendResponseMsg::default()
        },
    }
    .encode_to_vec()
}

fn decode_append_result(bytes: &[u8]) -> io::Result<AppendResult<QuorixRaftTypeConfig>> {
    let msg: AppendResponseMsg = decode_msg(bytes)?;
    Ok(match msg.kind {
        0 => Ok(opt_log_id_from(&msg.log_id)),
        1 => Err(AppendError::Conflict {
            log_id: opt_log_id_from(&msg.log_id)
                .ok_or_else(|| bad_data("append conflict without a log id"))?,
            hint: msg
                .has_hint
                .then(|| ConflictHint::new(msg.hint.iter().map(log_id_from).collect())),
        }),
        2 => Err(AppendError::HigherVote(required_vote(&msg.vote)?)),
        other => return Err(bad_data(format!("unknown append response kind {other}"))),
    })
}

fn encode_vote_request(rpc: &VoteRequest<QuorixRaftTypeConfig>) -> Vec<u8> {
    VoteRequestMsg {
        vote: Some(vote_msg(&rpc.vote)),
        last_log_id: opt_log_id_msg(&rpc.last_log_id),
        leadership_transfer_from: rpc.leadership_transfer_from.as_ref().map(vote_msg),
    }
    .encode_to_vec()
}

fn decode_vote_request(bytes: &[u8]) -> io::Result<VoteRequest<QuorixRaftTypeConfig>> {
    let msg: VoteRequestMsg = decode_msg(bytes)?;
    let mut rpc = VoteRequest::new(required_vote(&msg.vote)?, opt_log_id_from(&msg.last_log_id));
    rpc.leadership_transfer_from = msg.leadership_transfer_from.as_ref().map(vote_from);
    Ok(rpc)
}

fn encode_vote_response(resp: &VoteResponse<QuorixRaftTypeConfig>) -> Vec<u8> {
    VoteResponseMsg {
        vote: Some(vote_msg(&resp.vote)),
        granted: resp.vote_granted,
        last_log_id: opt_log_id_msg(&resp.last_log_id),
    }
    .encode_to_vec()
}

fn decode_vote_response(bytes: &[u8]) -> io::Result<VoteResponse<QuorixRaftTypeConfig>> {
    let msg: VoteResponseMsg = decode_msg(bytes)?;
    Ok(VoteResponse::new(
        required_vote(&msg.vote)?,
        opt_log_id_from(&msg.last_log_id),
        msg.granted,
    ))
}

fn encode_transfer_request(req: &TransferLeaderRequest<QuorixRaftTypeConfig>) -> Vec<u8> {
    TransferRequestMsg {
        from_leader: Some(vote_msg(req.from_leader())),
        to_node_id: *req.to_node_id(),
        last_log_id: req.last_log_id().map(log_id_msg),
    }
    .encode_to_vec()
}

fn decode_transfer_request(
    bytes: &[u8],
) -> io::Result<TransferLeaderRequest<QuorixRaftTypeConfig>> {
    let msg: TransferRequestMsg = decode_msg(bytes)?;
    Ok(TransferLeaderRequest::new(
        required_vote(&msg.from_leader)?,
        msg.to_node_id,
        opt_log_id_from(&msg.last_log_id),
    ))
}

fn encode_transfer_response(resp: &TransferLeaderResponse<QuorixRaftTypeConfig>) -> Vec<u8> {
    match resp {
        Ok(()) => TransferResponseMsg::default(),
        Err(TransferLeaderError::VoteChanged { expected, actual }) => TransferResponseMsg {
            kind: 1,
            expected_vote: Some(vote_msg(expected)),
            actual_vote: Some(vote_msg(actual)),
            ..TransferResponseMsg::default()
        },
        Err(TransferLeaderError::LogNotFlushed { expected, actual }) => TransferResponseMsg {
            kind: 2,
            expected_log_id: opt_log_id_msg(expected),
            actual_log_id: opt_log_id_msg(actual),
            ..TransferResponseMsg::default()
        },
    }
    .encode_to_vec()
}

fn decode_transfer_response(
    bytes: &[u8],
) -> io::Result<TransferLeaderResponse<QuorixRaftTypeConfig>> {
    let msg: TransferResponseMsg = decode_msg(bytes)?;
    Ok(match msg.kind {
        0 => Ok(()),
        1 => Err(TransferLeaderError::VoteChanged {
            expected: required_vote(&msg.expected_vote)?,
            actual: required_vote(&msg.actual_vote)?,
        }),
        2 => Err(TransferLeaderError::LogNotFlushed {
            expected: opt_log_id_from(&msg.expected_log_id),
            actual: opt_log_id_from(&msg.actual_log_id),
        }),
        other => return Err(bad_data(format!("unknown transfer response kind {other}"))),
    })
}

// ---------------------------------------------------------------------------------------------
// Client side
// ---------------------------------------------------------------------------------------------

/// Builds one [`TransportNetwork`] per target node on top of a [`RaftTransport`].
#[derive(Clone)]
pub struct TransportNetworkFactory {
    transport: Arc<dyn RaftTransport>,
    snapshot_chunk_bytes: usize,
}

impl TransportNetworkFactory {
    /// Creates a factory with the default snapshot chunk size.
    #[must_use]
    pub fn new(transport: Arc<dyn RaftTransport>) -> Self {
        Self {
            transport,
            snapshot_chunk_bytes: DEFAULT_SNAPSHOT_CHUNK_BYTES,
        }
    }

    /// Sets the snapshot chunk size (clamped to `1 KiB ..= MAX_SNAPSHOT_CHUNK_BYTES`).
    #[must_use]
    pub fn with_snapshot_chunk_bytes(mut self, bytes: usize) -> Self {
        self.snapshot_chunk_bytes = bytes.clamp(1024, MAX_SNAPSHOT_CHUNK_BYTES);
        self
    }
}

impl RaftNetworkFactory<QuorixRaftTypeConfig> for TransportNetworkFactory {
    type Network = TransportNetwork;

    async fn new_client(&mut self, _target: u64, node: &QuorixRaftNode) -> Self::Network {
        TransportNetwork {
            transport: Arc::clone(&self.transport),
            node: node.clone(),
            snapshot_chunk_bytes: self.snapshot_chunk_bytes,
        }
    }
}

/// Raft client of one target node.
pub struct TransportNetwork {
    transport: Arc<dyn RaftTransport>,
    node: QuorixRaftNode,
    snapshot_chunk_bytes: usize,
}

fn rpc_error(err: &io::Error) -> RPCError<QuorixRaftTypeConfig> {
    match err.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput => {
            RPCError::Network(openraft::error::NetworkError::new(err))
        }
        _ => RPCError::Unreachable(Unreachable::new(err)),
    }
}

impl TransportNetwork {
    async fn call(
        &self,
        kind: RaftRpcKind,
        body: Vec<u8>,
        option: &RPCOption,
    ) -> Result<Vec<u8>, RPCError<QuorixRaftTypeConfig>> {
        let timeout = option.soft_ttl().max(Duration::from_millis(1));
        self.transport
            .send(&self.node, kind, body, Instant::now() + timeout)
            .await
            .map_err(|err| rpc_error(&err))
    }
}

impl RaftNetworkV2<QuorixRaftTypeConfig> for TransportNetwork {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<QuorixRaftTypeConfig>,
        option: RPCOption,
    ) -> Result<AppendResult<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let body = encode_append_request(&rpc).map_err(|err| rpc_error(&err))?;
        let answer = self.call(RaftRpcKind::AppendEntries, body, &option).await?;
        decode_append_result(&answer).map_err(|err| rpc_error(&err))
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let answer = self
            .call(RaftRpcKind::Vote, encode_vote_request(&rpc), &option)
            .await?;
        decode_vote_response(&answer).map_err(|err| rpc_error(&err))
    }

    async fn pre_vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let answer = self
            .call(RaftRpcKind::PreVote, encode_vote_request(&rpc), &option)
            .await?;
        decode_vote_response(&answer).map_err(|err| rpc_error(&err))
    }

    async fn transfer_leader(
        &mut self,
        req: TransferLeaderRequest<QuorixRaftTypeConfig>,
        option: RPCOption,
    ) -> Result<TransferLeaderResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let answer = self
            .call(
                RaftRpcKind::TransferLeader,
                encode_transfer_request(&req),
                &option,
            )
            .await?;
        decode_transfer_response(&answer).map_err(|err| rpc_error(&err))
    }

    async fn full_snapshot(
        &mut self,
        vote: QVote,
        snapshot: SnapshotOf<QuorixRaftTypeConfig, Self::SnapshotData>,
        cancel: impl Future<Output = ReplicationClosed> + OptionalSend + 'static,
        option: RPCOption,
    ) -> Result<SnapshotResponse<QuorixRaftTypeConfig>, StreamingError<QuorixRaftTypeConfig>> {
        let send = self.send_snapshot(vote, snapshot, option);
        tokio::pin!(send);
        tokio::pin!(cancel);
        tokio::select! {
            result = &mut send => result,
            closed = &mut cancel => Err(StreamingError::Closed(closed)),
        }
    }
}

impl TransportNetwork {
    async fn send_snapshot(
        &self,
        vote: QVote,
        snapshot: SnapshotOf<QuorixRaftTypeConfig, Cursor<Vec<u8>>>,
        option: RPCOption,
    ) -> Result<SnapshotResponse<QuorixRaftTypeConfig>, StreamingError<QuorixRaftTypeConfig>> {
        let data = snapshot.snapshot.into_inner();
        let total_len = data.len() as u64;
        let membership_json =
            serde_json::to_vec(&snapshot.meta.last_membership).map_err(|err| {
                StreamingError::Network(openraft::error::NetworkError::new(&bad_data(format!(
                    "cannot encode snapshot membership: {err}"
                ))))
            })?;
        let chunk_bytes = self.snapshot_chunk_bytes;
        let mut offset = 0usize;
        loop {
            let end = (offset + chunk_bytes).min(data.len());
            let last = end == data.len();
            let msg = SnapshotChunkMsg {
                vote: Some(vote_msg(&vote)),
                last_log_id: opt_log_id_msg(&snapshot.meta.last_log_id),
                membership_json: membership_json.clone(),
                total_len,
                offset: offset as u64,
                data: data[offset..end].to_vec(),
                last,
            };
            let answer = self
                .call(RaftRpcKind::SnapshotChunk, msg.encode_to_vec(), &option)
                .await?;
            let reply: SnapshotReplyMsg = decode_msg(&answer).map_err(|err| rpc_error(&err))?;
            if last {
                if !reply.done {
                    return Err(StreamingError::Network(
                        openraft::error::NetworkError::from_string(
                            "snapshot receiver did not confirm the installation",
                        ),
                    ));
                }
                return Ok(SnapshotResponse::new(
                    reply.vote.as_ref().map_or(vote, vote_from),
                ));
            }
            if reply.done {
                // The receiver refused the snapshot (higher vote) before the last chunk.
                return Ok(SnapshotResponse::new(
                    reply.vote.as_ref().map_or(vote, vote_from),
                ));
            }
            if reply.next_offset != end as u64 {
                return Err(StreamingError::Network(
                    openraft::error::NetworkError::from_string(format!(
                        "snapshot receiver expected offset {} but {end} was sent",
                        reply.next_offset
                    )),
                ));
            }
            offset = end;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Server side
// ---------------------------------------------------------------------------------------------

struct Assembly {
    touched: Instant,
    vote: QVote,
    last_log_id: Option<QLogId>,
    membership_json: Vec<u8>,
    total_len: u64,
    buf: Vec<u8>,
}

/// Receives Raft messages for one node and drives its local Raft.
pub struct RaftRpcServer<S: StorageIo> {
    raft: QuorixRaftHandle<S>,
    leader_contact_ms: Arc<AtomicU64>,
    assembly: Mutex<Option<Assembly>>,
}

impl<S: StorageIo> RaftRpcServer<S> {
    /// Creates the server of a node; `leader_contact_ms` is stamped whenever the leader reaches
    /// this node.
    #[must_use]
    pub fn new(raft: QuorixRaftHandle<S>, leader_contact_ms: Arc<AtomicU64>) -> Self {
        Self {
            raft,
            leader_contact_ms,
            assembly: Mutex::new(None),
        }
    }

    /// Handles one message and returns the encoded answer.
    ///
    /// Malformed bytes give an `InvalidData` error and change nothing.
    pub async fn handle(&self, kind: RaftRpcKind, body: &[u8]) -> io::Result<Vec<u8>> {
        match kind {
            RaftRpcKind::AppendEntries => {
                let rpc = decode_append_request(body)?;
                self.drop_stale_assembly();
                let result = self
                    .raft
                    .append_entries(rpc)
                    .await
                    .map_err(io::Error::other)?;
                // A leader with an outdated vote is not a leader this node has contact with.
                if !matches!(result, Err(AppendError::HigherVote(_))) {
                    self.touch();
                }
                Ok(encode_append_result(&result))
            }
            RaftRpcKind::Vote => {
                let rpc = decode_vote_request(body)?;
                let resp = self.raft.vote(rpc).await.map_err(io::Error::other)?;
                Ok(encode_vote_response(&resp))
            }
            RaftRpcKind::PreVote => {
                let rpc = decode_vote_request(body)?;
                let resp = self.raft.pre_vote(rpc).await.map_err(io::Error::other)?;
                Ok(encode_vote_response(&resp))
            }
            RaftRpcKind::TransferLeader => {
                let req = decode_transfer_request(body)?;
                let resp = self
                    .raft
                    .handle_transfer_leader(req)
                    .await
                    .map_err(io::Error::other)?;
                Ok(encode_transfer_response(&resp))
            }
            RaftRpcKind::SnapshotChunk => self.handle_snapshot_chunk(body).await,
        }
    }

    /// Forgets a half-received snapshot whose sender went quiet, so it cannot pin memory.
    fn drop_stale_assembly(&self) {
        if let Ok(mut slot) = self.assembly.try_lock()
            && slot
                .as_ref()
                .is_some_and(|a| a.touched.elapsed() > SNAPSHOT_ASSEMBLY_TTL)
        {
            *slot = None;
        }
    }

    fn touch(&self) {
        self.leader_contact_ms
            .store(now_unix_ms(), Ordering::Release);
    }

    async fn handle_snapshot_chunk(&self, body: &[u8]) -> io::Result<Vec<u8>> {
        let msg: SnapshotChunkMsg = decode_msg(body)?;
        if msg.total_len > MAX_SNAPSHOT_BYTES {
            return Err(bad_data(format!(
                "snapshot of {} bytes exceeds the limit of {MAX_SNAPSHOT_BYTES}",
                msg.total_len
            )));
        }
        if msg.data.len() > MAX_SNAPSHOT_CHUNK_BYTES {
            return Err(bad_data("snapshot chunk is too large"));
        }
        let vote = required_vote(&msg.vote)?;
        let last_log_id = opt_log_id_from(&msg.last_log_id);
        self.touch();

        let mut slot = self.assembly.lock().await;
        if msg.offset == 0 {
            *slot = Some(Assembly {
                touched: Instant::now(),
                vote,
                last_log_id,
                membership_json: msg.membership_json.clone(),
                total_len: msg.total_len,
                buf: Vec::with_capacity(usize::try_from(msg.total_len.min(64 << 20)).unwrap_or(0)),
            });
        }
        let Some(assembly) = slot.as_mut() else {
            return Err(bad_data("snapshot chunk without a start"));
        };
        if assembly.vote != vote
            || assembly.last_log_id != last_log_id
            || assembly.total_len != msg.total_len
            || assembly.buf.len() as u64 != msg.offset
        {
            // Out of order or from another transfer: the sender starts again.
            let expected = assembly.buf.len() as u64;
            *slot = None;
            return Err(bad_data(format!(
                "unexpected snapshot chunk at offset {} (receiver is at {expected})",
                msg.offset
            )));
        }
        let new_len = assembly.buf.len() as u64 + msg.data.len() as u64;
        if new_len > assembly.total_len {
            *slot = None;
            return Err(bad_data("snapshot chunk exceeds the announced length"));
        }
        assembly.buf.extend_from_slice(&msg.data);
        assembly.touched = Instant::now();

        if !msg.last {
            return Ok(SnapshotReplyMsg {
                next_offset: new_len,
                done: false,
                vote: None,
            }
            .encode_to_vec());
        }
        if new_len != assembly.total_len {
            *slot = None;
            return Err(bad_data("snapshot ended before the announced length"));
        }
        let Some(done) = slot.take() else {
            return Err(bad_data("snapshot assembly vanished"));
        };
        drop(slot);

        let last_membership: QMembership = serde_json::from_slice(&done.membership_json)
            .map_err(|err| bad_data(format!("invalid snapshot membership: {err}")))?;
        let snapshot = Snapshot {
            meta: QSnapshotMeta {
                last_log_id: done.last_log_id,
                last_membership,
            },
            snapshot: Cursor::new(done.buf),
        };
        let resp = self
            .raft
            .install_full_snapshot(done.vote, snapshot)
            .await
            .map_err(io::Error::other)?;
        Ok(SnapshotReplyMsg {
            next_offset: new_len,
            done: true,
            vote: Some(vote_msg(&resp.vote)),
        }
        .encode_to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_id(term: u64, node: u64, index: u64) -> QLogId {
        QLogId::new(QLeaderId::new(term, node).to_committed(), index)
    }

    #[test]
    fn append_request_round_trips_with_every_entry_kind() {
        let entries = vec![
            QEntry {
                log_id: log_id(2, 7, 10),
                payload: EntryPayload::Blank,
            },
            QEntry {
                log_id: log_id(2, 7, 11),
                payload: EntryPayload::Normal(RaftCommand::Put {
                    key: "k".to_owned(),
                    value: vec![0, 1, 2, 255],
                }),
            },
            QEntry {
                log_id: log_id(2, 7, 12),
                payload: EntryPayload::Normal(RaftCommand::RawMetadata {
                    op: "op".to_owned(),
                    payload: b"{}".to_vec(),
                }),
            },
        ];
        let rpc = AppendEntriesRequest::<QuorixRaftTypeConfig> {
            vote: QVote::new_committed(2, 7),
            prev_log_id: Some(log_id(2, 7, 9)),
            entries,
            leader_commit: Some(log_id(2, 7, 8)),
        };
        let bytes = encode_append_request(&rpc).expect("encode");
        let back = decode_append_request(&bytes).expect("decode");
        assert_eq!(back.vote, rpc.vote);
        assert_eq!(back.prev_log_id, rpc.prev_log_id);
        assert_eq!(back.leader_commit, rpc.leader_commit);
        assert_eq!(back.entries.len(), 3);
        for (a, b) in back.entries.iter().zip(&rpc.entries) {
            assert_eq!(a.log_id, b.log_id);
            assert_eq!(a.payload, b.payload);
        }
        assert!(decode_append_request(&bytes[..bytes.len() - 3]).is_err());
        assert!(decode_append_request(&[0xFF, 0xFF, 0xFF]).is_err());
    }

    #[test]
    fn append_results_and_votes_round_trip() {
        let cases: Vec<AppendResult<QuorixRaftTypeConfig>> = vec![
            Ok(None),
            Ok(Some(log_id(1, 2, 3))),
            Err(AppendError::Conflict {
                log_id: log_id(1, 2, 3),
                hint: None,
            }),
            Err(AppendError::Conflict {
                log_id: log_id(1, 2, 3),
                hint: Some(ConflictHint::new(vec![log_id(1, 2, 1), log_id(1, 2, 2)])),
            }),
            Err(AppendError::HigherVote(QVote::new(9, 4))),
        ];
        for case in cases {
            let back = decode_append_result(&encode_append_result(&case)).expect("decode");
            assert_eq!(back, case);
        }

        let mut vote =
            VoteRequest::<QuorixRaftTypeConfig>::new(QVote::new(3, 1), Some(log_id(2, 1, 5)));
        vote.leadership_transfer_from = Some(QVote::new_committed(2, 9));
        let back = decode_vote_request(&encode_vote_request(&vote)).expect("vote request");
        assert_eq!(back.vote, vote.vote);
        assert_eq!(back.last_log_id, vote.last_log_id);
        assert_eq!(back.leadership_transfer_from, vote.leadership_transfer_from);

        let resp = VoteResponse::<QuorixRaftTypeConfig>::new(QVote::new(3, 1), None, true);
        let back = decode_vote_response(&encode_vote_response(&resp)).expect("vote response");
        assert_eq!(back, resp);
    }

    #[test]
    fn transfer_leader_messages_round_trip() {
        let req = TransferLeaderRequest::<QuorixRaftTypeConfig>::new(
            QVote::new_committed(4, 2),
            8,
            Some(log_id(4, 2, 77)),
        );
        let back = decode_transfer_request(&encode_transfer_request(&req)).expect("request");
        assert_eq!(back, req);
        let answers: Vec<TransferLeaderResponse<QuorixRaftTypeConfig>> = vec![
            Ok(()),
            Err(TransferLeaderError::VoteChanged {
                expected: QVote::new(1, 1),
                actual: QVote::new(2, 3),
            }),
            Err(TransferLeaderError::LogNotFlushed {
                expected: Some(log_id(1, 1, 4)),
                actual: None,
            }),
        ];
        for answer in answers {
            let back =
                decode_transfer_response(&encode_transfer_response(&answer)).expect("answer");
            assert_eq!(back, answer);
        }
    }
}
