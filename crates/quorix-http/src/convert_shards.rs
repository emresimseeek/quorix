//! In-place conversion of a whole index into one physical shard unit per logical shard.
//!
//! # REST endpoint
//!
//! `POST /{index}/_convert_shards?wait_for_completion=true|false`
//!
//! - **Authorization:** `indices:admin/resize` on `{index}` (same role permission as `_split`,
//!   `_shrink`, and `_clone`), plus the index rule checks applied to resize operations.
//! - **Feature gate:** enabled when `quorix_common::SPLIT_INDICES_ENABLED` is `true` (default).
//!   Returns `400 illegal_argument_exception` if compiled with it disabled.
//! - **Query parameters:**
//!   - `wait_for_completion` (boolean, default `true`): when `false`, returns
//!     `{"task":"<node>:<id>"}` immediately and runs the conversion in the background.
//! - **Progress:** registers a transport task with action `indices:admin/resize` visible under
//!   `GET /_tasks` and `GET /_tasks/<id>`. `status.total` is the unit/step count,
//!   `status.batches` is the completed count, and `status.message` names the current phase.
//! - **Response (`200 OK`):** matches `_split`:
//!   `{"acknowledged":true,"shards_acknowledged":<bool>,"index":"<name>"}`.
//!   `shards_acknowledged` is `true` when every original in-sync copy converted cleanly, and
//!   `false` if a copy had to be failed out to finish.
//! - **Errors:** standard OpenSearch error envelope:
//!   - `400` when placement version 2 is not committed, the index is closed, has
//!     `number_of_shards == 1`, is already split, or has a moving, recovering, or converting copy.
//!   - `404` when the index does not exist.
//!   - `409` when the unit-0 primary term changed during preparation.
//!   - `503` when draining writes, flushing copies, or waiting for conversions times out.
//! - **Open readers:** open scroll and point-in-time contexts hold `Arc<QsegSegmentReader>` over
//!   read-only immutable `.qseg` mappings directly, so they keep reading the pre-conversion
//!   snapshot until closed or expired.
//! - **Recent deletes (`index.gc_deletes`):** `LiveVersionMap` delete tombstones are in memory
//!   only; a normal flush followed by a restart drops versions of deletes covered by
//!   `committed_max_seq_no` (`engine.rs:4713,6596`, `storage_backend.rs:489-510`,
//!   `engine/replica.rs:974`). In-place conversion clears the WAL just like a flush and restart
//!   and therefore matches that exact behavior.

#![deny(unsafe_code)]

use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult, SPLIT_INDICES_ENABLED};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

const CONVERT_ACTION: &str = "indices:admin/resize";

/// Handles `POST /{index}/_convert_shards?wait_for_completion=true|false`.
pub(crate) async fn op_convert_shards(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    if !SPLIT_INDICES_ENABLED {
        return Err(QuorixError::IllegalArgument {
            reason: "in-place shard conversion is disabled while SPLIT_INDICES_ENABLED is false"
                .to_owned(),
        });
    }
    let index = ctx
        .matched
        .param("index")
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "index name is required".to_owned(),
        })?;
    let wait = crate::core_handler::param_bool(&ctx.query.extra, "wait_for_completion", true)?;
    let description = format!("convert_shards [{index}]");
    if !wait {
        let eng = Arc::clone(engine);
        let idx = index.clone();
        let id = crate::admin_task::start_async_with_progress(
            &ctx.security_context,
            CONVERT_ACTION,
            description,
            vec![index],
            move |progress| async move {
                let shards_ack = eng.cluster().convert_shards(&idx, progress).await?;
                Ok(serde_json::json!({
                    "acknowledged": true,
                    "shards_acknowledged": shards_ack,
                    "index": idx,
                }))
            },
        );
        let body = serde_json::to_vec(&crate::admin_task::started(&id)).unwrap_or_default();
        return Ok(json_response(StatusCode::OK, Bytes::from(body)));
    }
    let (guard, progress) = crate::admin_task::register_progress_guard(
        &ctx.security_context,
        CONVERT_ACTION,
        description,
        vec![index.clone()],
    );
    let shards_ack = engine.cluster().convert_shards(&index, progress).await;
    drop(guard);
    let shards_ack = shards_ack?;
    let body = serde_json::to_vec(&serde_json::json!({
        "acknowledged": true,
        "shards_acknowledged": shards_ack,
        "index": index,
    }))
    .unwrap_or_default();
    Ok(json_response(StatusCode::OK, Bytes::from(body)))
}
