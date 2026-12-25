//! Which errors of a search come from the shards and which from the request.
//!
//! OpenSearch reads the request on the node that received it: unreadable bodies, unknown names,
//! missing indices, security and admission fail there and are reported as they are
//! (`parsing_exception`, `x_content_parse_exception`, `index_not_found_exception`, ...). What a
//! shard does with the request while it builds the query, builds the aggregations, checks the
//! index limits, reads fields and formats or fetches the hits fails the shard: with every shard
//! failed the answer is `search_phase_execution_exception` ("all shards failed") with the error
//! of the shard as root cause and in `failed_shards`; with some shards left it is a failure in
//! `_shards.failures`. This function is the one place that tells the two apart.

use quorix_common::QuorixError;

use crate::engine::SingleNodeEngine;

/// Whether `err` is a failure of the shard that ran a request, which other shards can survive.
/// Security, admission and cancellation errors fail the whole request.
pub(crate) fn is_shard_error(err: &QuorixError) -> bool {
    // Pipeline aggregations run when the answers of the shards are put together.
    if let QuorixError::AggregationExecution { reason } = err
        && reason.starts_with("buckets_path must reference")
    {
        return false;
    }
    // A shape that a query refers to is fetched before the shards run.
    if let QuorixError::Typed {
        error_type, reason, ..
    } = err
        && (reason.starts_with("Shape with ")
            || reason.starts_with("Failed to find model with the provided model id:")
            || reason.starts_with("Failed to fetch model [")
            || reason.starts_with("Error from remote service:")
            || reason.starts_with("Fail to execute PREDICT")
            || reason.starts_with("remote connector [")
            || error_type == "m_l_exception"
            || (error_type == "null_pointer_exception" && reason.contains("tensorsList")))
    {
        return false;
    }
    // Coordinator-level neural query validation and provider checks run before shards execute.
    if let QuorixError::IllegalArgument { reason } = err
        && (reason.starts_with("Invalid neural query:")
            || reason.starts_with("[neural] query requires a configured EmbeddingProvider"))
    {
        return false;
    }
    !matches!(
        err,
        QuorixError::Unauthorized { .. }
            | QuorixError::Forbidden { .. }
            | QuorixError::CircuitBreaking { .. }
            | QuorixError::TaskCancelled { .. }
            | QuorixError::Timeout { .. }
            | QuorixError::RejectedExecution { .. }
            | QuorixError::ClusterBlock { .. }
            | QuorixError::IndexNotFound { .. }
            | QuorixError::UnavailableShards { .. }
            | QuorixError::ClusterManagerNotDiscovered { .. }
            | QuorixError::ServiceUnavailable { .. }
            | QuorixError::ActionRequestValidation { .. }
            | QuorixError::StaleWriteIndex { .. }
            | QuorixError::ShardFailed { .. }
            | QuorixError::SearchPhase { .. }
    )
}

/// Whether a shard meets `err` only when it looks for the documents, after it has given its
/// statistics for `dfs_query_then_fetch`.
pub(crate) fn fails_after_statistics(err: &QuorixError) -> bool {
    matches!(err, QuorixError::IllegalState { reason }
        if reason.contains("indexed without position data; cannot run SpanTermQuery"))
}

/// The failure of the shards of `indices` that a request met with `err`: `err` itself when it
/// comes from the request and not from a shard.
pub(crate) fn as_shard_failure(
    engine: &SingleNodeEngine,
    indices: &[String],
    err: QuorixError,
) -> QuorixError {
    if indices.is_empty() || !is_shard_error(&err) {
        return err;
    }
    let failures = indices
        .iter()
        .map(|index| engine.shard_failure(index, err.clone()))
        .collect();
    crate::engine::failed_phase(indices.len(), failures)
}
