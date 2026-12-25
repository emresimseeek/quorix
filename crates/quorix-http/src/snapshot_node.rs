//! The calls between nodes for the data path of a snapshot. They are ordinary snapshot requests
//! with a marker query parameter that only another node of the cluster may send: the node that
//! holds the index copies its files into the repository, or writes the files of a restored
//! index, with its own engine and its own view of the repository.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use hyper::{Response, StatusCode};
use quorix_common::{IndexUuid, ShardKey};
use quorix_plugins::{SnapshotError, SnapshotFileRef};
use serde_json::Value;

use crate::cluster_service::NODE_CALL_HEADER;
use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext};
use crate::snapshot_backend::{copy_local_unit, restore_local_unit};
use crate::snapshot_handler::{json_resp, snap_err_resp};

/// How long a node waits for the new index of a restore to appear in its engine.
const COPY_WAIT: Duration = Duration::from_secs(60);
const COPY_POLL: Duration = Duration::from_millis(100);

/// Percent-encodes one path segment.
pub(crate) fn encode_path(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for b in segment.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn is_node_call(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> bool {
    engine.cluster().is_node_call(
        ctx.headers
            .get(NODE_CALL_HEADER)
            .and_then(|v| v.to_str().ok()),
    )
}

fn refused() -> Response<FullBytesBody> {
    let mut resp = snap_err_resp(&SnapshotError::Invalid(
        "this request is only accepted from another node of the cluster".to_owned(),
    ));
    *resp.status_mut() = StatusCode::FORBIDDEN;
    resp
}

/// Answers the calls of other nodes; `None` for any other request.
pub(crate) async fn dispatch_node_call(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<Response<FullBytesBody>> {
    if ctx.matched.route.operation_group != "snapshot.create" {
        return None;
    }
    let copy = ctx.query.extra.get("quorix_node_copy");
    let restore = ctx.query.extra.get("quorix_node_restore");
    if copy.is_none() && restore.is_none() {
        return None;
    }
    if !is_node_call(engine, ctx) {
        return Some(refused());
    }
    let repo_name = ctx.matched.param("repository")?;
    let repo = match engine.snapshot_engine().repositories().get(repo_name) {
        Ok(repo) => repo,
        Err(err) => return Some(snap_err_resp(&SnapshotError::from(err))),
    };
    let shard = match ctx.query.extra.get("shard") {
        None => 0,
        Some(raw) => match raw.parse::<u32>() {
            Ok(n) => n,
            Err(_) => {
                return Some(snap_err_resp(&SnapshotError::Invalid(
                    "invalid shard number".to_owned(),
                )));
            }
        },
    };
    if let Some(text) = copy {
        let Ok(uuid) = text.parse::<IndexUuid>() else {
            return Some(snap_err_resp(&SnapshotError::Invalid(
                "invalid index uuid".to_owned(),
            )));
        };
        let name = engine
            .store
            .current_state()
            .index_by_uuid(&uuid)
            .map(|m| m.name.clone())
            .unwrap_or_default();
        return Some(
            match copy_local_unit(engine, &repo, ShardKey::new(uuid, shard), &name).await {
                Ok(up) => json_resp(200, up.to_value().to_string()),
                Err(err) => snap_err_resp(&err),
            },
        );
    }
    let text = restore?;
    let Ok(uuid) = text.parse::<IndexUuid>() else {
        return Some(snap_err_resp(&SnapshotError::Invalid(
            "invalid index uuid".to_owned(),
        )));
    };
    Some(
        match restore_call(
            engine,
            &repo,
            ShardKey::new(uuid, shard),
            &ctx.effective_body,
        )
        .await
        {
            Ok(()) => json_resp(200, "{\"acknowledged\":true}".to_owned()),
            Err(err) => snap_err_resp(&err),
        },
    )
}

async fn restore_call(
    engine: &Arc<SingleNodeEngine>,
    repo: &quorix_plugins::SnapshotRepository,
    key: ShardKey,
    body: &[u8],
) -> Result<(), SnapshotError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|e| SnapshotError::Invalid(format!("invalid restore call: {e}")))?;
    let name = value
        .get("index")
        .and_then(Value::as_str)
        .ok_or_else(|| SnapshotError::Invalid("restore call: index".to_owned()))?;
    let shard = match value.get("shard") {
        None | Some(Value::Null) => key.shard,
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| SnapshotError::Invalid("restore call: shard".to_owned()))?,
    };
    let target_key = ShardKey::new(key.uuid, shard);
    let commit = value
        .get("commit")
        .and_then(Value::as_str)
        .and_then(quorix_plugins::snapshot::data::from_hex)
        .ok_or_else(|| SnapshotError::Invalid("restore call: commit".to_owned()))?;
    let mut files = Vec::new();
    for f in value
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| SnapshotError::Invalid("restore call: files".to_owned()))?
    {
        files.push(SnapshotFileRef::from_value(f)?);
    }
    // The node learns of the new index from the cluster state; a restored index with term > 1
    // has no empty local unit created beforehand, so wait for cluster state rather than the shard.
    let mut waited = Duration::ZERO;
    while engine
        .store
        .current_state()
        .index_by_uuid(&target_key.uuid)
        .is_none()
    {
        if waited >= COPY_WAIT {
            return Err(SnapshotError::Store(format!(
                "index [{name}] shard [{shard}] did not appear on this node"
            )));
        }
        tokio::time::sleep(COPY_POLL).await;
        waited += COPY_POLL;
    }
    restore_local_unit(engine, repo, name, shard, &commit, &files).await
}
