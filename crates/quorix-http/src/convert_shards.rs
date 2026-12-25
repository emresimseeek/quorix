//! In-place conversion of a whole index into one physical shard unit per logical shard.
//!
//! # REST endpoint
//!
//! `POST /{index}/_convert_shards?wait_for_completion=true|false`
//!
//! - **Authorization:** `indices:admin/resize` on `{index}` (same role permission as `_split`,
//!   `_shrink`, and `_clone`), plus the index rule checks applied to resize operations.
//! - **Feature gate:** returns `400 illegal_argument_exception` while
//!   `quorix_common::SPLIT_INDICES_ENABLED` is `false`.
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
//!   - `400` when `SPLIT_INDICES_ENABLED` is `false`, placement version 2 is not committed, the
//!     index is closed, has `number_of_shards == 1`, is already split, or has a moving, recovering,
//!     or converting copy.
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
use quorix_common::{IndexUuid, QuorixError, QuorixResult, SPLIT_INDICES_ENABLED};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

const CONVERT_ACTION: &str = "indices:admin/resize";

impl SingleNodeEngine {
    /// Stops background merges on unit `0` of `uuid` and detaches it from the live index table
    /// without deleting any on-disk files or disturbing open search scopes (scroll / PIT).
    ///
    /// Returns the index name if unit `0` was detached, or `Ok(None)` if the index is absent.
    /// Fails if more than one unit is already open for `uuid`.
    pub fn detach_unit_zero(&self, uuid: IndexUuid) -> QuorixResult<Option<String>> {
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let found = indices
            .iter()
            .find(|(_, units)| units.first().is_some_and(|s| s.uuid == uuid))
            .map(|(name, units)| (name.clone(), units.len(), units.clone()));
        let Some((name, len, units)) = found else {
            return Ok(None);
        };
        if len != 1 || units[0].key.shard != 0 {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "index [{name}] already holds [{len}] open shard units; cannot detach unit 0"
                ),
            });
        }
        units[0].stop_merges();
        indices.remove(&name);
        drop(indices);
        self.index_analyzers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&name);
        Ok(Some(name))
    }

    /// Returns `true` when `self.indices` holds unit `unit` for `uuid`.
    #[must_use]
    pub fn is_unit_open(&self, uuid: IndexUuid, unit: u32) -> bool {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .any(|units| {
                units.first().is_some_and(|s| s.uuid == uuid)
                    && units.iter().any(|s| s.key.shard == unit)
            })
    }

    /// Returns `true` when `self.indices` holds units `0..expected_units` for `uuid`.
    #[must_use]
    pub fn all_units_open(&self, uuid: IndexUuid, expected_units: u32) -> bool {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        indices.values().any(|units| {
            units.first().is_some_and(|s| s.uuid == uuid)
                && u32::try_from(units.len()).ok() == Some(expected_units)
                && units
                    .iter()
                    .enumerate()
                    .all(|(i, s)| u32::try_from(i).ok() == Some(s.key.shard))
        })
    }
}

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
