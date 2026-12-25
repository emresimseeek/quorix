//! Sends an engine-level write to the primary of its index (`write.ops`).

use std::sync::{Arc, Weak};
use std::time::Duration;

use quorix_common::{
    ClusterState, MetadataStore, NodeId, OsRng, QuorixError, QuorixResult, ReplicationFault,
    ShardKey, SystemClock,
};
use quorix_http::remote_write::{RemoteWrite, RemoteWriter};
use quorix_http::{Bytes, WriteOutcome};
use quorix_index::FlakeIdGenerator;
use tokio::runtime::Handle;
use tokio::time::Instant;

use super::blocking::block_on;
use super::core::ClusterCore;
use super::forward::placement::{UnitWriteTarget, write_index, write_target_unit};
use super::forward::repeat::check_split_write_routing;
use super::repl_calls::{CopyCallError, call_write_ops};
use super::repl_wire::{
    FaultKind, WriteKind, WriteOpsReply, WriteOpsRequest, index_ref_for_placement,
};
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
    ids: FlakeIdGenerator<SystemClock, OsRng>,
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
            ids: FlakeIdGenerator::system(),
        })
    }

    async fn send(&self, write: &RemoteWrite<'_>) -> QuorixResult<WriteOutcome> {
        let deadline = Instant::now() + write.opts.timeout.unwrap_or(self.timeout);
        let mut versions = self.core.raft.subscribe();
        let mut generated_id: Option<String> = None;
        loop {
            let state = self.core.state();
            let resolved_id = match write.id {
                Some(id) => Some(id),
                None => generated_id.as_deref(),
            };
            let (index, node, key, split, generated) =
                self.target_of(&state, write, resolved_id, &mut generated_id)?;
            let id_for_wire = match (write.id, generated_id.as_deref()) {
                (Some(id), _) => Some(id),
                (None, Some(id)) => Some(id),
                (None, None) => None,
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            let index_ref = index_ref_for_placement(key, &index, state.placement_version)?;
            let refused = if node == self.core.node_id {
                // The state says this node is the primary, but its engine refused the write: it
                // was behind the state. The write runs here as soon as the engine follows.
                self.core.wait_primaries_applied(deadline).await;
                let Some(here) = self.here.upgrade() else {
                    return Err(not_primary(&index));
                };
                let request =
                    request_of_with_ref(write, id_for_wire, generated, index_ref, remaining, split);
                match here.write_ops(request, deadline).await {
                    Ok(reply) => return outcome_of(&reply, &index, key.shard),
                    Err(err) if refused_here(&err) => err,
                    Err(err) => return Err(err),
                }
            } else {
                let request =
                    request_of_with_ref(write, id_for_wire, generated, index_ref, remaining, split);
                match call_write_ops(&self.core.network, &node, &request, remaining).await {
                    Ok(reply) => return outcome_of(&reply, &index, key.shard),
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

    /// Concrete index, primary node, shard key, whether the index is split, and whether an auto id
    /// was generated before routing.
    fn target_of(
        &self,
        state: &ClusterState,
        write: &RemoteWrite<'_>,
        existing_id: Option<&str>,
        generated_id: &mut Option<String>,
    ) -> QuorixResult<(String, NodeId, ShardKey, bool, bool)> {
        let name = write.index;
        let index = match write_index(state, name) {
            None => {
                return Err(QuorixError::IndexNotFound {
                    index: name.to_owned(),
                    index_uuid: None,
                });
            }
            Some(Err(())) => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "no write index is defined for alias [{name}]; the write index may be explicitly disabled using is_write_index=false or the alias points to multiple indices without one being designated as a write index"
                    ),
                });
            }
            Some(Ok(index)) => index,
        };
        let meta = state
            .index_by_name(&index)
            .ok_or_else(|| QuorixError::IndexNotFound {
                index: index.clone(),
                index_uuid: None,
            })?;
        let split = meta.is_split();
        let (unit, generated) = if split {
            let routing = write.opts.routing.as_deref();
            let id = match existing_id {
                Some(id) => id,
                None if write.source.is_some() => {
                    let id = self.ids.next_id().to_string();
                    generated_id.insert(id).as_str()
                }
                None => "",
            };
            check_split_write_routing(meta, id, routing)?;
            (meta.unit_of(id, routing), generated_id.is_some())
        } else {
            (0, false)
        };
        let usable = |node: &NodeId| state.node(node).is_some_and(|n| n.present);
        match write_target_unit(state, name, unit, usable) {
            UnitWriteTarget::Primary {
                index,
                uuid,
                unit,
                node,
            } => Ok((index, node, ShardKey::new(uuid, unit), split, generated)),
            UnitWriteTarget::Unassigned { index, unit } => Err(QuorixError::UnavailableShards {
                index,
                index_uuid: None,
                shard: split.then_some(unit),
                reason: "primary shard is not active".to_owned(),
            }),
            UnitWriteTarget::Missing => Err(QuorixError::IndexNotFound {
                index: name.to_owned(),
                index_uuid: None,
            }),
            UnitWriteTarget::Ambiguous => Err(QuorixError::IllegalArgument {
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

fn request_of_with_ref(
    write: &RemoteWrite<'_>,
    id: Option<&str>,
    generated_id: bool,
    index: super::repl_wire::IndexRef,
    remaining: Duration,
    _split: bool,
) -> WriteOpsRequest {
    let kind = match write.source {
        None => WriteKind::Delete,
        Some(_) if write.opts.create_only || write.id.is_none() || generated_id => {
            WriteKind::Create
        }
        Some(_) => WriteKind::Index,
    };
    WriteOpsRequest {
        index: Some(index),
        kind: kind as i32,
        id: id.unwrap_or_default().to_owned(),
        source: Bytes::copy_from_slice(write.source.unwrap_or_default()),
        routing: write.opts.routing.clone(),
        if_seq_no: write.opts.if_seq_no,
        if_primary_term: write.opts.if_primary_term,
        version: write.opts.version,
        version_type: write.opts.version_type.clone(),
        wait_for_active_shards: write.opts.wait_for_active_shards.clone(),
        refresh: refresh_text(write.opts.refresh).to_owned(),
        timeout_ms: u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX),
        generated_id,
    }
}

#[cfg(test)]
fn request_of(
    write: &RemoteWrite<'_>,
    index: &str,
    uuid: quorix_common::IndexUuid,
    remaining: Duration,
) -> WriteOpsRequest {
    request_of_with_ref(
        write,
        write.id,
        false,
        super::repl_wire::IndexRef::new(&uuid, index),
        remaining,
        false,
    )
}

fn outcome_of(reply: &WriteOpsReply, index: &str, shard: u32) -> QuorixResult<WriteOutcome> {
    Ok(WriteOutcome {
        index: index.to_owned(),
        shard,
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
        let outcome = outcome_of(&reply, "logs", 2).unwrap();
        assert_eq!(outcome.shard, 2);
        assert_eq!(outcome.result, WriteResult::Created);
        assert_eq!((outcome.seq_no, outcome.primary_term), (4, 2));
        assert_eq!(outcome.shards.successful, 2);
        let bad = WriteOpsReply {
            result: "lost".to_owned(),
            ..reply
        };
        assert!(outcome_of(&bad, "logs", 0).is_err());
    }
}
