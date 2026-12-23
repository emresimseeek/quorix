//! Sends an engine-level write to the primary of its index (`write.ops`).

use std::sync::{Arc, Weak};
use std::time::Duration;

use quorix_common::{
    ClusterState, MetadataStore, NodeId, QuorixError, QuorixResult, ReplicationFault,
};
use quorix_http::remote_write::{RemoteWrite, RemoteWriter};
use quorix_http::{Bytes, WriteOutcome};
use tokio::runtime::Handle;
use tokio::time::Instant;

use super::blocking::block_on;
use super::core::ClusterCore;
use super::forward::placement::{WriteTarget, write_target};
use super::repl_calls::{CopyCallError, call_write_ops};
use super::repl_wire::{FaultKind, IndexRef, WriteKind, WriteOpsReply, WriteOpsRequest};
use super::settings::WRITE_TIMEOUT;
use super::write_forward::{WriteForwardService, refresh_text, result_of, shards_of};

/// Longest pause before the target of a write is looked at again when no new state came.
const RETRY_SLICE: Duration = Duration::from_millis(250);

/// The writer of the engine of a clustered node.
pub struct RemoteWrites {
    core: Arc<ClusterCore>,
    /// Runs a write on this node; weak, because it holds the engine that holds this writer.
    here: Weak<WriteForwardService>,
    runtime: Handle,
    timeout: Duration,
}

impl RemoteWrites {
    /// Creates the writer; a write is tried for the default write timeout.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        here: &Arc<WriteForwardService>,
        runtime: Handle,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            here: Arc::downgrade(here),
            runtime,
            timeout: WRITE_TIMEOUT,
        })
    }

    async fn send(&self, write: &RemoteWrite<'_>) -> QuorixResult<WriteOutcome> {
        let deadline = Instant::now() + write.opts.timeout.unwrap_or(self.timeout);
        let mut versions = self.core.raft.subscribe();
        loop {
            let state = self.core.state();
            let (index, node, uuid) = self.target_of(&state, write.index)?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            let refused = if node == self.core.node_id {
                // The state says this node is the primary, but its engine refused the write: it
                // was behind the state. The write runs here as soon as the engine follows.
                self.core.wait_primaries_applied(deadline).await;
                let Some(here) = self.here.upgrade() else {
                    return Err(not_primary(&index));
                };
                let request = request_of(write, &index, uuid, remaining);
                match here.write_ops(request, deadline).await {
                    Ok(reply) => return outcome_of(&reply, &index),
                    Err(err) if refused_here(&err) => err,
                    Err(err) => return Err(err),
                }
            } else {
                let request = request_of(write, &index, uuid, remaining);
                match call_write_ops(&self.core.network, &node, &request, remaining).await {
                    Ok(reply) => return outcome_of(&reply, &index),
                    Err(err) if not_executed(&err) => err.into_error(),
                    Err(err) => return Err(err.into_error()),
                }
            };
            let slice = deadline.min(Instant::now() + RETRY_SLICE);
            let _ = tokio::time::timeout_at(slice, versions.changed()).await;
            if Instant::now() >= deadline {
                return Err(refused);
            }
        }
    }

    /// Concrete index, the node of its primary and the uuid of the index that `name` leads to.
    fn target_of(
        &self,
        state: &ClusterState,
        name: &str,
    ) -> QuorixResult<(String, NodeId, quorix_common::IndexUuid)> {
        let usable = |node: &NodeId| state.node(node).is_some_and(|n| n.present);
        match write_target(state, name, usable) {
            WriteTarget::Primary { index, node } => {
                let uuid = state
                    .index_by_name(&index)
                    .map(|meta| meta.uuid)
                    .ok_or_else(|| QuorixError::IndexNotFound {
                        index: index.clone(),
                        index_uuid: None,
                    })?;
                Ok((index, node, uuid))
            }
            WriteTarget::Unassigned { index } => Err(QuorixError::UnavailableShards {
                index,
                index_uuid: None,
                shard: None,
                reason: "primary shard is not active".to_owned(),
            }),
            WriteTarget::Missing => Err(QuorixError::IndexNotFound {
                index: name.to_owned(),
                index_uuid: None,
            }),
            WriteTarget::Ambiguous => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "no write index is defined for alias [{name}]; the write index may be explicitly disabled using is_write_index=false or the alias points to multiple indices without one being designated as a write index"
                ),
            }),
        }
    }
}

impl RemoteWriter for RemoteWrites {
    fn write(&self, write: &RemoteWrite<'_>) -> QuorixResult<WriteOutcome> {
        block_on(&self.runtime, self.send(write))
    }
}

fn not_primary(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::NotPrimary,
        reason: format!("this node is not the primary of [{index}] yet"),
    }
}

/// `true` when the engine of this node refused the write before it ran.
fn refused_here(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            ..
        } | QuorixError::NoLocalCopy { .. }
    )
}

/// `true` when the answer says that nothing was executed, so the write may be sent again.
fn not_executed(err: &CopyCallError) -> bool {
    match err {
        CopyCallError::Fault(_) => matches!(
            err.fault_kind(),
            Some(FaultKind::NotPrimary | FaultKind::NoLocalCopy)
        ),
        CopyCallError::Transport(_) => !err.may_have_executed(),
    }
}

fn request_of(
    write: &RemoteWrite<'_>,
    index: &str,
    uuid: quorix_common::IndexUuid,
    remaining: Duration,
) -> WriteOpsRequest {
    let kind = match write.source {
        None => WriteKind::Delete,
        Some(_) if write.opts.create_only || write.id.is_none() => WriteKind::Create,
        Some(_) => WriteKind::Index,
    };
    WriteOpsRequest {
        index: Some(IndexRef::new(&uuid, index)),
        kind: kind as i32,
        id: write.id.unwrap_or_default().to_owned(),
        source: Bytes::copy_from_slice(write.source.unwrap_or_default()),
        routing: write.opts.routing.clone(),
        if_seq_no: write.opts.if_seq_no,
        if_primary_term: write.opts.if_primary_term,
        version: write.opts.version,
        version_type: write.opts.version_type.clone(),
        wait_for_active_shards: write.opts.wait_for_active_shards.clone(),
        refresh: refresh_text(write.opts.refresh).to_owned(),
        timeout_ms: u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX),
    }
}

fn outcome_of(reply: &WriteOpsReply, index: &str) -> QuorixResult<WriteOutcome> {
    Ok(WriteOutcome {
        index: index.to_owned(),
        id: reply.id.clone(),
        version: reply.version,
        result: result_of(&reply.result)?,
        seq_no: reply.seq_no,
        primary_term: reply.primary_term,
        forced_refresh: reply.forced_refresh,
        shards: shards_of(reply),
    })
}

#[cfg(test)]
mod tests {
    use quorix_common::IndexUuid;
    use quorix_http::{RefreshPolicy, WriteOptions, WriteResult};
    use quorix_transport::NodeCallError;

    use super::*;
    use crate::cluster::repl_wire::Fault;

    fn uuid() -> IndexUuid {
        IndexUuid::from_bytes([3; 16])
    }

    #[test]
    fn the_request_keeps_the_original_preconditions_and_picks_the_kind() {
        let opts = WriteOptions {
            if_seq_no: Some(3),
            if_primary_term: Some(1),
            refresh: RefreshPolicy::Immediate,
            routing: Some("r".to_owned()),
            ..WriteOptions::default()
        };
        let write = RemoteWrite {
            index: "logs",
            id: Some("a"),
            source: Some(b"{}"),
            opts: &opts,
        };
        let request = request_of(&write, "logs-1", uuid(), Duration::from_secs(5));
        assert_eq!(request.kind, WriteKind::Index as i32);
        assert_eq!(request.if_seq_no, Some(3));
        assert_eq!(request.refresh, "true");
        assert_eq!(request.index.as_ref().unwrap().name, "logs-1");
        assert_eq!(request.timeout_ms, 5000);
        let generated = RemoteWrite { id: None, ..write };
        assert_eq!(
            request_of(&generated, "logs", uuid(), Duration::ZERO).kind,
            WriteKind::Create as i32
        );
        let delete = RemoteWrite {
            source: None,
            ..write
        };
        assert_eq!(
            request_of(&delete, "logs", uuid(), Duration::ZERO).kind,
            WriteKind::Delete as i32
        );
    }

    #[test]
    fn only_answers_that_say_nothing_ran_allow_another_try() {
        let fault = |kind: FaultKind| {
            CopyCallError::Fault(Fault {
                kind: kind as i32,
                known_term: 0,
                got_term: 0,
                reason: String::new(),
            })
        };
        assert!(not_executed(&fault(FaultKind::NotPrimary)));
        assert!(not_executed(&fault(FaultKind::NoLocalCopy)));
        assert!(!not_executed(&fault(FaultKind::StalePrimaryTerm)));
        assert!(not_executed(&CopyCallError::Transport(
            NodeCallError::unreachable("down")
        )));
        assert!(!not_executed(&CopyCallError::Transport(
            NodeCallError::timed_out(true)
        )));
    }

    #[test]
    fn the_answer_becomes_the_outcome_of_the_write() {
        let reply = WriteOpsReply {
            id: "a".to_owned(),
            result: "created".to_owned(),
            seq_no: 4,
            primary_term: 2,
            version: 1,
            shards_total: 2,
            shards_successful: 2,
            ..WriteOpsReply::default()
        };
        let outcome = outcome_of(&reply, "logs").unwrap();
        assert_eq!(outcome.result, WriteResult::Created);
        assert_eq!((outcome.seq_no, outcome.primary_term), (4, 2));
        assert_eq!(outcome.shards.successful, 2);
        let bad = WriteOpsReply {
            result: "lost".to_owned(),
            ..reply
        };
        assert!(outcome_of(&bad, "logs").is_err());
    }
}
