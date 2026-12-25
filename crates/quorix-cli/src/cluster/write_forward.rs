//! Answers `write.ops`: an engine-level write that another node sends because it is not the
//! primary of the index (by-query, reindex, a single write of the engine).

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult, ReplicationFault};
use quorix_http::{
    RefreshPolicy, ShardAck, SingleNodeEngine, WriteOptions, WriteOutcome, WriteResult,
};
use tokio::time::Instant;

use super::engine_port::ShardEngineOps;
use super::repl_wire::{WriteKind, WriteOpsReply, WriteOpsRequest};
use super::tracker::{Phase, Trackers};

/// Answers `write.ops` on the primary.
///
/// Runs the operation with the original preconditions on the engine of this node and answers
/// with seq_no, term, version and `_shards`. When this node is not the primary the answer is
/// a `FaultKind::NotPrimary` fault: nothing was executed, the sender routes again. Any other
/// error comes after the write may have run, so the call reports it as one that may have
/// executed. The engine call that runs here never hands the write on to a third node.
pub struct WriteForwardService {
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
}

impl WriteForwardService {
    /// Creates the service.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, trackers: Arc<Trackers>) -> Arc<Self> {
        Arc::new(Self { engine, trackers })
    }

    /// Runs the write.
    pub async fn write_ops(
        &self,
        request: WriteOpsRequest,
        deadline: Instant,
    ) -> QuorixResult<WriteOpsReply> {
        let index = request
            .index
            .as_ref()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "a write needs an index".to_owned(),
            })?;
        let key = index
            .shard_key()
            .map_err(|err| QuorixError::IllegalArgument { reason: err.reason })?;
        let name = index.name.clone();
        match self.trackers.get(&key) {
            Some(tracker) if tracker.phase() != Phase::Idle => {}
            _ => return Err(not_primary(&name)),
        }
        let kind = WriteKind::try_from(request.kind).map_err(|_| QuorixError::IllegalArgument {
            reason: format!("unknown write kind [{}]", request.kind),
        })?;
        let opts = options_of(&request, kind)?;
        let engine = Arc::clone(&self.engine);
        let id = (!request.id.is_empty()).then(|| request.id.clone());
        let source = request.source;
        let work = tokio::task::spawn_blocking(move || match kind {
            WriteKind::Delete => {
                engine.shard_delete_doc_here(key, &name, id.as_deref().unwrap_or(""), &opts)
            }
            WriteKind::Index | WriteKind::Create => {
                engine.shard_index_doc_here(key, &name, id.as_deref(), &source, &opts)
            }
        });
        let outcome = match tokio::time::timeout_at(deadline, work).await {
            Ok(Ok(result)) => result?,
            Ok(Err(joined)) => {
                return Err(QuorixError::Internal {
                    reason: format!("the write task failed: {joined}"),
                    caused_by: None,
                });
            }
            Err(_) => {
                return Err(QuorixError::Timeout {
                    reason: "the write did not end before its deadline; its outcome is unknown"
                        .to_owned(),
                });
            }
        };
        Ok(reply_of(&outcome))
    }
}

fn not_primary(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::NotPrimary,
        reason: format!("this node is not the primary of [{index}]"),
    }
}

/// The options of the engine write that a request stands for.
pub fn options_of(request: &WriteOpsRequest, kind: WriteKind) -> QuorixResult<WriteOptions> {
    let refresh = if request.refresh.is_empty() {
        RefreshPolicy::None
    } else {
        RefreshPolicy::parse(Some(&request.refresh))?
    };
    Ok(WriteOptions {
        create_only: kind == WriteKind::Create,
        if_seq_no: request.if_seq_no,
        if_primary_term: request.if_primary_term,
        version: request.version,
        version_type: request.version_type.clone(),
        refresh,
        routing: request.routing.clone(),
        pipeline: None,
        user: None,
        wait_for_active_shards: request.wait_for_active_shards.clone(),
        timeout: (request.timeout_ms > 0).then(|| Duration::from_millis(request.timeout_ms)),
        generated_id: request.generated_id,
        ..Default::default()
    })
}

/// The text of the `refresh` field for a policy.
#[must_use]
pub fn refresh_text(policy: RefreshPolicy) -> &'static str {
    match policy {
        RefreshPolicy::None => "false",
        RefreshPolicy::Immediate => "true",
        RefreshPolicy::WaitFor => "wait_for",
    }
}

/// The text of the `result` field for a result.
#[must_use]
pub fn result_text(result: &WriteResult) -> &'static str {
    match result {
        WriteResult::Created => "created",
        WriteResult::Updated => "updated",
        WriteResult::Deleted => "deleted",
        WriteResult::NotFound => "not_found",
        WriteResult::Noop => "noop",
    }
}

/// The result a `result` field stands for.
pub fn result_of(text: &str) -> QuorixResult<WriteResult> {
    Ok(match text {
        "created" => WriteResult::Created,
        "updated" => WriteResult::Updated,
        "deleted" => WriteResult::Deleted,
        "not_found" => WriteResult::NotFound,
        "noop" => WriteResult::Noop,
        other => {
            return Err(QuorixError::Internal {
                reason: format!("the primary answered with an unknown write result [{other}]"),
                caused_by: None,
            });
        }
    })
}

fn reply_of(outcome: &WriteOutcome) -> WriteOpsReply {
    WriteOpsReply {
        id: outcome.id.clone(),
        result: result_text(&outcome.result).to_owned(),
        seq_no: outcome.seq_no,
        primary_term: outcome.primary_term,
        version: outcome.version,
        shards_total: outcome.shards.total,
        shards_successful: outcome.shards.successful,
        shards_failed: outcome
            .shards
            .failed
            .iter()
            .map(|failure| format!("{}: {}", failure.node, failure.error))
            .collect(),
        forced_refresh: outcome.forced_refresh,
        fault: None,
    }
}

/// The `_shards` of an answer.
#[must_use]
pub fn shards_of(reply: &WriteOpsReply) -> ShardAck {
    use quorix_http::CopyFailure;
    ShardAck {
        total: reply.shards_total,
        successful: reply.shards_successful,
        failed: reply
            .shards_failed
            .iter()
            .map(|text| {
                let (node, reason) = text.split_once(": ").unwrap_or((text.as_str(), ""));
                CopyFailure {
                    node: node.to_owned(),
                    error: QuorixError::ServiceUnavailable {
                        reason: reason.to_owned(),
                    },
                    primary: false,
                }
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(kind: WriteKind) -> WriteOpsRequest {
        WriteOpsRequest {
            kind: kind as i32,
            if_seq_no: Some(4),
            if_primary_term: Some(2),
            version: Some(9),
            version_type: Some("external".to_owned()),
            routing: Some("r".to_owned()),
            refresh: "wait_for".to_owned(),
            ..WriteOpsRequest::default()
        }
    }

    #[test]
    fn the_preconditions_of_the_original_write_reach_the_engine() {
        let opts = options_of(&request(WriteKind::Create), WriteKind::Create).unwrap();
        assert!(opts.create_only);
        assert_eq!(opts.if_seq_no, Some(4));
        assert_eq!(opts.if_primary_term, Some(2));
        assert_eq!(opts.version, Some(9));
        assert_eq!(opts.version_type.as_deref(), Some("external"));
        assert_eq!(opts.routing.as_deref(), Some("r"));
        assert!(matches!(opts.refresh, RefreshPolicy::WaitFor));
        let opts = options_of(&request(WriteKind::Index), WriteKind::Index).unwrap();
        assert!(!opts.generated_id);
        let mut gen_req = request(WriteKind::Create);
        gen_req.generated_id = true;
        let gen_opts = options_of(&gen_req, WriteKind::Create).unwrap();
        assert!(gen_opts.generated_id);
        assert!(!opts.create_only);
    }

    #[test]
    fn an_empty_refresh_is_no_refresh_and_a_bad_one_is_refused() {
        let mut empty = request(WriteKind::Index);
        empty.refresh = String::new();
        assert!(matches!(
            options_of(&empty, WriteKind::Index).unwrap().refresh,
            RefreshPolicy::None
        ));
        empty.refresh = "sometimes".to_owned();
        assert!(options_of(&empty, WriteKind::Index).is_err());
    }

    #[test]
    fn results_and_refresh_policies_survive_the_text_form() {
        for result in [
            WriteResult::Created,
            WriteResult::Updated,
            WriteResult::Deleted,
            WriteResult::NotFound,
            WriteResult::Noop,
        ] {
            assert_eq!(result_of(result_text(&result)).unwrap(), result);
        }
        assert!(result_of("lost").is_err());
        for policy in [
            RefreshPolicy::None,
            RefreshPolicy::Immediate,
            RefreshPolicy::WaitFor,
        ] {
            let parsed = RefreshPolicy::parse(Some(refresh_text(policy))).unwrap();
            assert_eq!(refresh_text(parsed), refresh_text(policy));
        }
    }

    #[test]
    fn the_failed_copies_of_an_answer_come_back_as_node_and_reason() {
        let reply = WriteOpsReply {
            shards_total: 3,
            shards_successful: 2,
            shards_failed: vec!["n3: gone".to_owned()],
            ..WriteOpsReply::default()
        };
        let ack = shards_of(&reply);
        assert_eq!((ack.total, ack.successful), (3, 2));
        assert_eq!(ack.failed[0].node, "n3");
    }
}
